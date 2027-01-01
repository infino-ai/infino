// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! FTS blob reader. Multi-column BM25 search.
//!
//! Opens the byte layout produced by [`crate::superfile::fts::builder::FtsBuilder::finish`]
//! and exposes BM25 search per-column or weighted across columns.
//!
//! See `docs/architecture/superfile.md` for the on-disk layout.
//!
//! ## Threading
//!
//! `FtsReader` is `Send + Sync` and immutable after `open()` — concurrent
//! `search` calls share the underlying `Bytes`. The term dictionary view
//! is constructed per call (cheap; opening it reads only its footer, and
//! then it's a borrowed view).

#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    mem,
    num::NonZeroUsize,
    ops::Range,
    ptr, slice,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak,
        atomic::{AtomicU64, Ordering},
    },
    thread::available_parallelism,
};

use bytes::Bytes;
use futures::future::try_join_all;
use rayon::ThreadPool;
use rustc_hash::FxHashMap;
use tokio::sync::{Mutex as AsyncMutex, OnceCell, Semaphore};
use tracing::debug;

use super::{
    cursor::{BlockTableCache, CursorUse, TermCursor, TermMeta},
    filter::ExcludeFilter,
    kept_ranges::KeptRangesHandle,
    metadata::{
        ColumnLengthStats, ColumnMeta, ColumnNorms, FewNorms, FtsColumnConfig, LENGTH_ARRAY,
        OpenOptions, StoredNorms, build_lut,
    },
    phrase::{AnyCursor, PhraseCursor, distinct_members},
    scorers::{count_and_planned, cursors_max_doc, df_total},
    search::{FetchedTermMemo, TermLookup},
    sink::{LiveFloor, TopKEntry, drain_top_k_desc},
    work::{term_cursor_bytes, term_cursor_ranges},
};
use crate::{
    memory::{ConnectionMemoryBudget, Reclaim, Reservation},
    runtime_bridge::{run_on_pool_unless_blocking, run_on_pool_while_awaited},
    superfile::{
        ReadError,
        error::FtsError,
        format::{
            self, KEY_SEPARATOR,
            checksum::crc32c,
            fts::{
                DOC_LENGTH_STORED_MAX, HEADER_SIZE, MAGIC_BYTES, U32_BYTES, U64_BYTES, VERSION_MIN,
                hdr, term_meta,
            },
        },
        fts::{
            analysis::{chain_tokenizer, check_chain, check_recorded_tokenizer},
            bm25,
            builder::doc_lengths_entry_size,
            positions::GroupIndex,
            posting::{BLOCK_LEN, ENCODING_BITSET, ENCODING_RUN, decode_block_doc_ids},
            short::{SHORT_MAX_DF, decode_short, short_df},
            tokenize::{Phrase, Tokenizer},
        },
        id_space::{Admitted, DocMap, FtsDocId, RowId},
        lazy_source::{LazyByteSource, PrefetchedSource, RangeCoalescePlan, Source},
        load_watch::{LoadListener, LoadWatch},
    },
    supertable::{
        query::read_ahead::BUDGET_SHARE_PERCENT as READ_AHEAD_SHARE_PERCENT,
        reader_cache::disk::{HeapBudget, HeapReservation},
        schema::FieldId,
    },
    utils::terms::{DictEntry, TermBlocks, make_key},
};

/// Most of the connection's memory budget, in percent, that kept dictionaries may bring it to: half
/// of read-ahead's share, so read-ahead always keeps room beside them.
pub(crate) const QUERY_DICT_SHARE_PERCENT: usize = READ_AHEAD_SHARE_PERCENT / 2;

/// Fewest postings, summed over a kernel's terms, for which an unranked kernel runs on the reader
/// pool instead of inline on the runtime's worker. Measured masses split bimodal: cheap matches
/// stay under 4,000, real scans start past 60,000, so this sits in the gap. Below it the hop to a
/// pool thread and back costs more than the kernel.
pub(crate) const POOL_MIN_POSTING_MASS: u64 = 20_000;

/// Largest gap worth overfetching when adjacent term postings share a request.
const TERM_RANGE_COALESCE_MAX_GAP: usize = 64 * 1024;
/// Maximum total gap bytes tolerated in one coalesced postings request.
const TERM_RANGE_COALESCE_MAX_OVERFETCH: usize = 512 * 1024;

/// The most doc-id map pages a reader keeps (1 MiB): room for the top hits of a few searches,
/// small next to the whole map, which only a dense read keeps.
pub(super) const DOC_MAP_KEPT_PAGES_MAX: usize = if cfg!(test) { 4 } else { 16 };

/// What a query scores a superfile at in place of what its columns
/// declare. The default changes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ScoringView<'a> {
    /// The BM25 parameters for every column.
    pub params: Option<bm25::Bm25Params>,
    /// The average document length for the one column named, as this file
    /// labels it.
    pub avgdl: Option<(&'a str, f32)>,
    /// Norms that stand in for one column's own for this query alone, never
    /// cached (see [`FtsReader::candidate_norms`]).
    pub norms: Option<CandidateNorms<'a>>,
}

impl ScoringView<'_> {
    /// The BM25 parameters and average length `col` is scored at under
    /// this view.
    pub(super) fn target(&self, col: &ColumnMeta) -> (bm25::Bm25Params, f32) {
        let params = self.params.unwrap_or(col.params);
        let avgdl = match self.avgdl {
            Some((column, avgdl)) if column == col.name => avgdl,
            _ => col.score_avgdl,
        };
        (params, avgdl)
    }
}

/// One query's candidate norms for one column, as this file labels it.
/// Equal only to themselves.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CandidateNorms<'a> {
    pub column: &'a str,
    pub norms: &'a ColumnNorms,
}

impl PartialEq for CandidateNorms<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.column == other.column && std::ptr::eq(self.norms, other.norms)
    }
}

/// Per-term table-wide BM25 idf, keyed by term.
pub(crate) type GlobalTermIdf = std::collections::HashMap<String, f32>;

/// The corpus a query's terms are weighted against.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum QueryIdf<'a> {
    /// The whole table's: the map holds every scored term.
    Table(&'a GlobalTermIdf),
    /// This superfile's own statistics, for a superfile searched by itself,
    /// which is then the whole corpus.
    #[default]
    ThisFile,
}

impl QueryIdf<'_> {
    /// The idf source for one `term`.
    pub(crate) fn term(self, term: &str) -> TermIdf {
        match self {
            QueryIdf::Table(map) => map
                .get(term)
                .copied()
                .map_or(TermIdf::Absent, TermIdf::Table),
            QueryIdf::ThisFile => TermIdf::ThisFile,
        }
    }
}

/// The idf one term is weighted with.
#[derive(Clone, Copy, Debug)]
pub(crate) enum TermIdf {
    /// The table-wide value.
    Table(f32),
    /// This superfile's own, from its document frequency here.
    ThisFile,
    /// None was supplied: fine for a cursor that never scores, an error for
    /// one that does.
    Absent,
}

impl TermIdf {
    /// The idf to score with, given the term's document frequency `df` in
    /// this superfile's column `col`.
    pub(super) fn resolve(self, col: &ColumnMeta, df: u64) -> Result<f32, FtsError> {
        match self {
            TermIdf::Table(idf) => Ok(idf),
            TermIdf::ThisFile => Ok(bm25::file_idf(col.scored_doc_count(), df)),
            TermIdf::Absent => Err(FtsError::MissingIdf),
        }
    }
}

/// A query's parsed clause lists, borrowed for one search call —
/// terms and phrases per polarity, with the default operator already
/// resolved (see `ParsedQuery::into_clauses`). Grouped so the search
/// entry points don't take nine parallel parameters.
#[derive(Default)]
pub(crate) struct ClauseLists<'a> {
    pub musts: &'a [&'a str],
    pub shoulds: &'a [&'a str],
    pub negatives: &'a [&'a str],
    pub must_phrases: &'a [Phrase<String>],
    pub should_phrases: &'a [Phrase<String>],
    pub negative_phrases: &'a [Phrase<String>],
    /// The corpus the scored terms are weighted against.
    pub idf: QueryIdf<'a>,
    /// Open-wave fetches for the scored terms (global stats): the
    /// cursor builds serve these terms from the memo instead of
    /// re-reading the dictionary and postings ranges the df gather
    /// already fetched. `None` on the single-pass path.
    pub prefetched: Option<&'a FetchedTermMemo>,
    /// The query fan-out's live cross-segment floor (see [`LiveFloor`]):
    /// the atom walks re-read it per candidate — pruning phrase verify
    /// work against every segment's published kth-best, not just the
    /// snapshot taken at segment start — and publish their own local
    /// kth into it as their heaps fill. `None` on single-superfile
    /// entry points, where there is no fan-out to share with.
    pub live_floor: Option<&'a LiveFloor>,
    /// The documents this search may rank, from a SQL `WHERE` pushed into it, as
    /// an [`Admitted`] set. A kernel adds a doc to its heap only if the set holds
    /// it, so the top-k fills from allowed docs instead of coming up short like a
    /// post-filtered top-k. `None` ranks every match. Owned, so the prepared
    /// clauses can carry it into a `'static` kernel.
    pub allow: Option<Admitted>,
    /// Score every match in one pass and count them, instead of pruning
    /// to the top-k. Set by the exact-count entry points, which pair it
    /// with `run_prepared_with_count`.
    pub exact_count: bool,
    /// How many of `shoulds` a match must hold, a repeat counted each time;
    /// `0` or `1` is a plain union. The table refuses one beside a must, a
    /// negation or a phrase.
    pub min_should_match: u32,
}

impl ClauseLists<'_> {
    /// Any phrase atom anywhere routes the query to the atom walks.
    pub(super) fn has_phrases(&self) -> bool {
        !self.must_phrases.is_empty()
            || !self.should_phrases.is_empty()
            || !self.negative_phrases.is_empty()
    }

    /// Nothing to rank or match on the positive side.
    pub(super) fn no_positive_atoms(&self) -> bool {
        self.musts.is_empty()
            && self.shoulds.is_empty()
            && self.must_phrases.is_empty()
            && self.should_phrases.is_empty()
    }

    /// Nothing negated either.
    pub(super) fn no_negative_atoms(&self) -> bool {
        self.negatives.is_empty() && self.negative_phrases.is_empty()
    }
}

/// Output of [`FtsReader::prepare_clauses`], consumed by
/// [`FtsReader::run_prepared`]. Either an already-final result or the
/// cursors for one clause shape still to score. Owns its `ExcludeFilter`
/// rather than borrowing it, so it can move into a `'static` closure.
pub(crate) enum PreparedClauses {
    /// Already final — nothing left for `run_prepared` to do. Carries
    /// the posting (and phrase-position) bytes the inline walk indexed
    /// into, so the fast paths report work like the cursor-carrying
    /// shapes do.
    Done {
        hits: Vec<(FtsDocId, f32)>,
        /// Exact match count when the inline walk ran under
        /// `ClauseLists::exact_count`; 0 otherwise.
        count: u64,
        /// Whether the clauses were prepared for the exact-count walk.
        exact_count: bool,
        postings_bytes: u64,
        /// Byte-source ranges the inline walk requested (0 for the df=1
        /// inline-entry and empty-resolution paths).
        planned_ranges: u64,
        /// On-CPU nanoseconds of the walk that produced `hits` inside
        /// `prepare_clauses` (single-term BMW, atoms search) — the
        /// kernel time `run_prepared` never sees for already-final
        /// shapes. 0 for the trivial early returns.
        kernel_cpu_ns: u64,
    },
    /// AND-only: intersect `must_cursors`.
    Must {
        column_id: u32,
        must_cursors: Vec<TermCursor>,
        filter: Option<ExcludeFilter>,
        k: usize,
        floor_eff: f32,
        /// term-dictionary ranges the builds requested (one per
        /// `build_term_cursors` call — must / should / negation lists).
        dict_ranges: u64,
        /// See [`PreparedClauses::Done::exact_count`].
        exact_count: bool,
    },
    /// AND with should-boosted scoring.
    MustShould {
        column_id: u32,
        must_cursors: Vec<TermCursor>,
        should_cursors: Vec<TermCursor>,
        filter: Option<ExcludeFilter>,
        k: usize,
        floor_eff: f32,
        /// See [`PreparedClauses::Must::dict_ranges`].
        dict_ranges: u64,
        /// See [`PreparedClauses::Done::exact_count`].
        exact_count: bool,
    },
    /// Plain multi-term OR (no musts) — algorithm choice resolved in
    /// `run_prepared`.
    Or {
        column_id: u32,
        cursors: Vec<TermCursor>,
        filter: Option<ExcludeFilter>,
        k: usize,
        floor_eff: f32,
        /// See [`PreparedClauses::Must::dict_ranges`].
        dict_ranges: u64,
        /// See [`PreparedClauses::Done::exact_count`].
        exact_count: bool,
        /// The words a match must hold; `None` admits any document a
        /// cursor holds.
        at_least: Option<WordCount>,
    },
}

impl PreparedClauses {
    /// Whether the clauses were prepared for the exact-count walk.
    pub(crate) fn exact_count(&self) -> bool {
        match self {
            PreparedClauses::Done { exact_count, .. }
            | PreparedClauses::Must { exact_count, .. }
            | PreparedClauses::MustShould { exact_count, .. }
            | PreparedClauses::Or { exact_count, .. } => *exact_count,
        }
    }

    /// Scan-cost proxy callers gate reader-pool dispatch on: the driving
    /// (smallest) posting list for the AND-intersect shapes, the full
    /// union for OR. `Done` has nothing left to scan, so it's zero.
    pub(crate) fn posting_mass(&self) -> u64 {
        match self {
            PreparedClauses::Done { .. } => 0,
            PreparedClauses::Must { must_cursors, .. } => {
                must_cursors.iter().map(|c| c.df).min().unwrap_or(0)
            }
            PreparedClauses::MustShould { must_cursors, .. } => {
                must_cursors.iter().map(|c| c.df).min().unwrap_or(0)
            }
            PreparedClauses::Or { cursors, .. } => df_total(cursors),
        }
    }

    /// Posting-list bytes resident for this prepared query — what the
    /// kernels index into across musts, shoulds, OR terms, and negation
    /// filters (plus phrase position runs on the inline `Done` path).
    /// Deterministic for a given query against a given superfile (cache
    /// temperature never changes it) — the per-query work stats flush
    /// this once per superfile.
    pub(crate) fn postings_bytes(&self) -> u64 {
        let filter_bytes =
            |filter: &Option<ExcludeFilter>| filter.as_ref().map_or(0, |f| f.postings_bytes());
        match self {
            PreparedClauses::Done { postings_bytes, .. } => *postings_bytes,
            PreparedClauses::Must {
                must_cursors,
                filter,
                ..
            } => term_cursor_bytes(must_cursors) + filter_bytes(filter),
            PreparedClauses::MustShould {
                must_cursors,
                should_cursors,
                filter,
                ..
            } => {
                term_cursor_bytes(must_cursors)
                    + term_cursor_bytes(should_cursors)
                    + filter_bytes(filter)
            }
            PreparedClauses::Or {
                cursors, filter, ..
            } => term_cursor_bytes(cursors) + filter_bytes(filter),
        }
    }

    /// On-CPU nanoseconds already spent producing an inline `Done`
    /// result (0 for the cursor-carrying shapes, whose kernels are
    /// bracketed at `run_prepared`).
    pub(crate) fn inline_kernel_cpu_ns(&self) -> u64 {
        match self {
            PreparedClauses::Done { kernel_cpu_ns, .. } => *kernel_cpu_ns,
            _ => 0,
        }
    }

    /// Byte-source ranges this prepared query requested — one per term
    /// posting range across every clause list (see
    /// [`Self::postings_bytes`] for the byte-volume counterpart).
    pub(crate) fn planned_ranges(&self) -> u64 {
        let filter_ranges = |filter: &Option<ExcludeFilter>| {
            filter.as_ref().map_or(0, ExcludeFilter::planned_ranges)
        };
        match self {
            PreparedClauses::Done { planned_ranges, .. } => *planned_ranges,
            PreparedClauses::Must {
                must_cursors,
                filter,
                dict_ranges,
                ..
            } => term_cursor_ranges(must_cursors) + filter_ranges(filter) + dict_ranges,
            PreparedClauses::MustShould {
                must_cursors,
                should_cursors,
                filter,
                dict_ranges,
                ..
            } => {
                term_cursor_ranges(must_cursors)
                    + term_cursor_ranges(should_cursors)
                    + filter_ranges(filter)
                    + dict_ranges
            }
            PreparedClauses::Or {
                cursors,
                filter,
                dict_ranges,
                ..
            } => term_cursor_ranges(cursors) + filter_ranges(filter) + dict_ranges,
        }
    }
}

/// Multi-term OR algorithm selector for the bench harness's
/// `search_with_algo_for_bench` entry point, so head-to-head bench runs can
/// compare the kernels under identical inputs. Production code routes through
/// `FtsReader::dispatch_or_algo`: the rare-led walks for a union with a rare
/// term at small `k`, else `WindowedMaxscore`.
#[doc(hidden)]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum OrAlgo {
    /// Per-candidate Block-Max MaxScore. Superseded on the production path by
    /// `WindowedMaxscore`; retained as a bench baseline and the correctness
    /// oracle the windowed kernels are checked against.
    Bmm,
    /// WAND + Block-Max-WAND. In production, the fallback for a 2-term
    /// rare+common OR the rare-led walk declines (it pivots on the rare term to
    /// skip the common term's long list); a bench baseline otherwise.
    WandBmw,
    /// Exhaustive union walk with SIMD scoring + top-K heap: the unpruned
    /// baseline. Nothing on a query path routes here.
    Exhaustive,
    /// Windowed union: accumulate each term's contribution into a fixed doc-id
    /// window (presence bitset + score array), then drain in doc order into the
    /// top-k heap. Superseded by `WindowedMaxscore` (which adds the
    /// essential/non-essential split); bench-only.
    Windowed,
    /// Windowed MaxScore: **the production union kernel.** The windowed OR-sum
    /// with a per-window essential/non-essential split recomputed from the live
    /// threshold, so one kernel covers both the dense (all-essential OR-sum)
    /// and selective (pruned-leader) regimes without an a-priori route.
    WindowedMaxscore,
}

/// Doc-id window for the windowed union scorer. Power of two so the
/// window base is a cheap mask. At 8192 the per-window state — an
/// `8192 × f32` score accumulator (32 KiB) plus an `8192`-bit presence
/// bitset (1 KiB) — stays L1/L2-resident across the accumulate + drain
/// passes, while a union of common terms pays its per-window costs (the
/// smallest-doc scan, a cursor's step into and out of the window, the
/// drain's pass over the presence words) seldom.
pub(super) const OR_WINDOW: u32 = 8192;
/// How many query words each cursor of a union stands for (a repeated word
/// once per repeat) and how many a document must hold to match.
#[derive(Clone, Debug)]
pub(crate) struct WordCount {
    pub(super) per_cursor: Vec<u32>,
    pub(super) at_least: u32,
}

impl WordCount {
    /// `per_word` words for each query word in order, `at_least` of them to
    /// match.
    pub(crate) fn new(per_word: Vec<u32>, at_least: u32) -> Self {
        Self {
            per_cursor: per_word,
            at_least,
        }
    }

    /// This count over the words a superfile holds, `held` marking each of
    /// [`Self::per_cursor`]'s words in order.
    pub(super) fn over_held(&self, held: impl IntoIterator<Item = bool>) -> WordGate {
        let per_cursor: Vec<u32> = self
            .per_cursor
            .iter()
            .zip(held)
            .filter_map(|(&words, held)| held.then_some(words))
            .collect();
        if per_cursor.iter().sum::<u32>() < self.at_least {
            return WordGate::Nothing;
        }
        if per_cursor.iter().all(|&words| words >= self.at_least) {
            return WordGate::AnyWord;
        }
        WordGate::Count(Self {
            per_cursor,
            at_least: self.at_least,
        })
    }
}

/// What a word count asks of one superfile's union.
pub(super) enum WordGate {
    /// Its words together are too few: no document matches.
    Nothing,
    /// Each of its words alone is enough: the plain union.
    AnyWord,
    /// Its documents are counted.
    Count(WordCount),
}

/// The words each document of one union window holds, so the drain admits
/// only those holding [`WordCount::at_least`].
pub(super) struct WordTally<'a> {
    count: &'a WordCount,
    held: Vec<u32>,
}

impl<'a> WordTally<'a> {
    pub(super) fn new(count: &'a WordCount) -> Self {
        Self {
            count,
            held: vec![0; OR_WINDOW as usize],
        }
    }

    /// Credits cursor `i`'s words to the documents the next scoring step on
    /// `c` adds below `window_end`: the rest of a whole decoded block, or the
    /// one document a lazily held block shows.
    #[inline]
    pub(super) fn add_segment(&mut self, i: usize, c: &TermCursor, base: u32, window_end: u32) {
        let words = self.count.per_cursor[i];
        if !c.holds_whole_block() {
            self.held[(c.current_doc_id() - base) as usize] += words;
            return;
        }
        let docs = &c.block_doc_ids[c.pos..c.block_n];
        let take = docs.partition_point(|&d| d < window_end);
        for &d in &docs[..take] {
            self.held[(d - base) as usize] += words;
        }
    }

    /// Whether the document at window slot `local` holds enough words; the
    /// slot is cleared for the next window either way.
    #[inline]
    pub(super) fn admits(&mut self, local: usize) -> bool {
        mem::take(&mut self.held[local]) >= self.count.at_least
    }
}

/// The documents holding at least [`WordCount::at_least`] of the words the
/// cursors stand for, ascending. One window of [`OR_WINDOW`] documents at a
/// time: every cursor adds its words to each of its documents there, then
/// the window is read off in order and cleared.
pub(super) fn or_merge_at_least(mut cursors: Vec<TermCursor>, count: &WordCount) -> Vec<u32> {
    let mut held = vec![0u32; OR_WINDOW as usize];
    let mut out = Vec::new();
    // `u32::MAX` ends a list, as in `or_walk_unranked`; a window there would never move a cursor.
    while let Some(min_doc) = cursors
        .iter()
        .filter(|c| !c.is_exhausted())
        .map(TermCursor::current_doc_id)
        .min()
        .filter(|&doc| doc < u32::MAX)
    {
        let base = min_doc & !(OR_WINDOW - 1);
        let window_end = base.saturating_add(OR_WINDOW);
        for (c, &words) in cursors.iter_mut().zip(&count.per_cursor) {
            while !c.is_exhausted() {
                let docs = &c.block_doc_ids[c.pos..c.block_n];
                let take = docs.partition_point(|&d| d < window_end);
                for &d in &docs[..take] {
                    held[(d - base) as usize] += words;
                }
                if take == 0 {
                    break;
                }
                let rest = docs.len() - take;
                c.advance_by(take);
                if rest > 0 {
                    break;
                }
            }
        }
        for (local, words) in held.iter_mut().enumerate() {
            if mem::take(words) >= count.at_least {
                out.push(base + local as u32);
            }
        }
    }
    out
}

/// Number of 64-bit words in the window presence bitset.
pub(super) const OR_WINDOW_WORDS: usize = (OR_WINDOW as usize).div_ceil(64);

/// Terms from which an unranked union may walk its cursors through a heap
/// keyed by current doc rather than rescanning every cursor per emitted
/// doc. A rescan costs the term count n per doc; the heap costs log n
/// per posting, so a doc matched by m of the terms costs m·log n. The
/// heap therefore loses when the average doc matches more than about
/// n / log n of the terms, which a few overlapping common terms do and a
/// long list of rare ones does not; a union of n sparse terms (an `IN`
/// list of ids, say) costs n² under the rescan and n·log n under the
/// heap. From this many terms on, each walk compares the two by its
/// postings and its rescans ([`or_walk_prefers_heap`],
/// [`or_count_prefers_heap`]); below it the rescan is kept outright.
pub(super) const OR_HEAP_MIN_TERMS: usize = 8;

/// Dominance threshold for the df-anchored union count. When one term's
/// document frequency is at least this multiple of *all the other terms'
/// dfs combined*, a disjunction count is cheaper computed as
/// `df(dominant) + |others \ dominant|` — the dominant term's df is read
/// from its header (no decode) and its skip table is traversed once to
/// membership-test the rarer docs — than by walking every posting of
/// every term.
///
/// The anchored path does one skip-probe per doc in the *others* union,
/// and a skip-probe costs several times what the windowed walk's linear
/// `next()` does. So it only pays when the dominant list — the postings
/// the anchor avoids decoding — is larger than the others' combined df by
/// more than that per-probe penalty. Measurement puts the crossover
/// between ~6× (where the probe cost still loses) and ~130× (a clear
/// win); this threshold sits above the loss region so only a decisively
/// dominant term takes the anchored path. Balanced unions keep the
/// windowed bitset, which is already faster when no term dominates.
pub(super) const OR_COUNT_ANCHOR_DOMINANCE: u64 = 8;

/// Density gate for the full-bitset union count. When the terms' combined
/// postings reach `1/N` of the doc-id space, OR them all into one
/// doc-space bitset and popcount, instead of the per-window walk — a dense
/// union (several common terms, e.g. a 3-4 word title) touches most of the
/// corpus, so the bitset streams the doc ids into memory with no per-doc
/// window bookkeeping. Below the gate the union is sparse and the windowed
/// bitset — whose state stays L1-resident and needs no full-corpus alloc +
/// popcount — is cheaper. Expressed as the divisor `N`: bitset when
/// `total_df >= max_doc / N`.
pub(super) const OR_COUNT_BITSET_DENSITY_DIVISOR: u64 = 16;

/// Multi-term OR dispatch floor. A 2-term OR is already sub-millisecond
/// on MaxScore, so the window's per-window bookkeeping isn't worth it
/// below this many terms. `pub(crate)`: the supertable fan-out reuses
/// this same boundary to decide when a ranged kernel is heavy enough to
/// ship to the reader pool (see `RANGED_KERNEL_POOL_MIN_TERMS`).
pub(crate) const OR_WINDOW_MIN_TERMS: usize = 3;

/// Largest `k` for which a 2-term OR routes to WAND+BMW instead of
/// MaxScore. WAND's pivot pruning needs a high top-k threshold to skip
/// blocks: at small `k` the threshold is high and it clears MaxScore
/// decisively on two comparable terms, but as `k` grows the threshold
/// falls until WAND can no longer prune and its per-iteration cursor
/// re-sort becomes pure overhead — so above this `k` MaxScore wins. The
/// cutoff sits between the common small-`k` page sizes and the rare deep
/// `k`; large-`k` 2-term ORs stay on MaxScore. The same small-`k` cut gates
/// the two-term split queries (`+a b`, and a union of two comparable terms),
/// which likewise pay only while the `k`-th score stays high.
pub(super) const WAND_BMW_2TERM_MAX_K: usize = 128;

/// Route a 2-term OR to WAND+BMW only when one term's posting list is at
/// least this many times shorter than the other's (df ratio). That rare
/// "anchor" term is what lets WAND pivot and skip the common term's long
/// list — the source of its win. Two comparable-length lists (e.g. two
/// common words) give WAND nothing to skip, so it loses to MaxScore and
/// stays there. A *score* upper-bound ratio is the wrong test here: a
/// term can dominate the BM25 UB (higher idf) while still being common
/// (long list), which WAND can't skip — only df separates the cases.
pub(super) const WAND_BMW_2TERM_DF_RATIO: u64 = 16;

/// Largest rare-term document frequency the rare-led pair pass ranks in
/// full before falling back. Ranking those documents is the walk the
/// two-term WAND ends in anyway, so the pass costs extra only when it has to
/// fall back; the cap bounds that waste for a "rare" term that is merely
/// less common.
pub(super) const RARE_LED_MAX_DF: u64 = 1 << 17;

/// Postings-equivalent cost of testing one document against one term in a
/// count: a block locate and, on a packed block, a decode. Weighs probing a
/// rare term's documents against folding every term into a bitset.
pub(super) const COUNT_PROBE_POSTINGS: u64 = 40;

/// Initial capacity for a scan's top-k heap, in [`TopKEntry`] slots.
///
/// `docs_in_scope` bounds the distinct doc_ids that can ever enter the
/// heap. It exists because callers may pass `k = usize::MAX`
/// (`search_multi` gathers every match before weighting across
/// columns), and `usize::MAX * size_of::<TopKEntry>()` is not an
/// allocation any machine will serve; the heap still grows on demand.
///
/// `range` is the doc-id window the scan will visit; `None` is a
/// whole-superfile scan, whose scope is `n_docs`. **Every ranged kernel
/// must pass its own `Some((start, end))`** — a slice can only rank the
/// docs inside its window, so sizing it by `n_docs` instead makes a
/// sliced fan-out preallocate `slices × min(k, n_docs)` slots for a doc
/// space its slices collectively walk exactly once. That is a
/// pool-sized multiple on a compacted table, where doc-mass allocation
/// hands one merged superfile the entire reader pool: measured at 1M
/// docs × 8 threads as 61 MiB requested against 7.6 MiB rankable.
/// Guarded by `ranged_slice_heaps_are_sized_by_their_own_range`.
///
/// An un-ranged caller that still has a window handy may pass it — the
/// `min` against `n_docs` makes `Some((0, u32::MAX))` and `None`
/// equivalent.
pub(crate) fn top_k_initial_capacity(k: usize, n_docs: u64, range: Option<(u32, u32)>) -> usize {
    let docs_in_scope = match range {
        Some((start, end)) => (end.saturating_sub(start) as usize).min(n_docs as usize),
        None => n_docs as usize,
    };
    k.min(docs_in_scope).max(1)
}

/// True for a 2-term cursor set where one term's posting list is at least
/// [`WAND_BMW_2TERM_DF_RATIO`]× shorter than the other's — a rare anchor
/// WAND+BMW can pivot on to skip the common term's long list. The whole
/// reason to prefer WAND over MaxScore on a 2-term OR.
pub(super) fn two_term_has_rare_anchor(cursors: &[TermCursor]) -> bool {
    if cursors.len() != 2 {
        return false;
    }
    let lo = cursors[0].df.min(cursors[1].df);
    let hi = cursors[0].df.max(cursors[1].df);
    lo > 0 && hi >= lo.saturating_mul(WAND_BMW_2TERM_DF_RATIO)
}

/// One file's term dictionary, kept across that file's predicate steps so they read it once. Kept
/// only under a budget with a limit and room ([`QUERY_DICT_SHARE_PERCENT`]), and given back when a
/// reservation that asks for memory back needs the room; `default()` keeps nothing.
#[derive(Default)]
pub(crate) struct QueryDict {
    /// The slot a kept dictionary lives in and the budget it is reserved from; `None` keeps nothing.
    keeping: Option<(Arc<KeptDict>, Arc<ConnectionMemoryBudget>)>,
}

impl QueryDict {
    /// Keeps the dictionary while `budget` has room for it. A budget with no limit keeps nothing: it
    /// never asks for memory back, so kept copies would grow with every file and statement.
    pub(crate) fn with_budget(budget: &Arc<ConnectionMemoryBudget>) -> Self {
        if budget.remaining().is_none() {
            return Self::default();
        }
        Self {
            keeping: Some((Arc::default(), Arc::clone(budget))),
        }
    }

    /// Whether this can keep a dictionary at all.
    pub(crate) fn keeps(&self) -> bool {
        self.keeping.is_some()
    }

    /// Whether a dictionary of `bytes` read through this next would be
    /// kept, as things stand: it keeps one, has kept none yet, and the
    /// budget has room for it within the share a kept dictionary may take.
    fn would_keep(&self, bytes: usize) -> bool {
        self.keeping.as_ref().is_some_and(|(kept, budget)| {
            matches!(&*kept.lock(), Kept::Nothing)
                && budget.fits_share(bytes, QUERY_DICT_SHARE_PERCENT)
        })
    }

    /// The dictionary kept for the reader whose identity is `reader`, if
    /// that reader's is the one kept.
    pub(super) fn held_by(&self, reader: usize) -> Option<Bytes> {
        self.kept()
            .and_then(|(bytes, kept_by)| (kept_by == reader).then_some(bytes))
    }

    /// The kept dictionary and the reader that kept it, if one is kept.
    fn kept(&self) -> Option<(Bytes, usize)> {
        let (kept, _) = self.keeping.as_ref()?;
        match &*kept.lock() {
            Kept::Dict { bytes, reader, .. } => Some((bytes.clone(), *reader)),
            Kept::Nothing | Kept::GivenBack => None,
        }
    }

    /// Gives a kept dictionary back now; nothing more is kept.
    pub(crate) fn give_back(&self) {
        if let Some((kept, _)) = &self.keeping {
            kept.reclaim();
        }
    }

    /// Keeps `bytes`, `reader`'s dictionary, if nothing was kept yet and the budget has room; never
    /// waits or asks others to free memory.
    fn keep(&self, bytes: &Bytes, reader: usize) {
        let Some((slot, budget)) = &self.keeping else {
            return;
        };
        // Registered before anything is reserved, so a reservation refused because of this one
        // always finds it to give back. Once, and only for a file whose dictionary is downloaded.
        slot.registered.get_or_init(|| {
            let holder: Weak<KeptDict> = Arc::downgrade(slot);
            budget.register_reclaim(holder);
        });
        let mut kept = slot.lock();
        if !matches!(*kept, Kept::Nothing) {
            return;
        }
        let Some(reservation) =
            budget.try_reserve_within_share(bytes.len(), QUERY_DICT_SHARE_PERCENT)
        else {
            return;
        };
        *kept = Kept::Dict {
            bytes: bytes.clone(),
            reader,
            _reservation: reservation,
        };
    }
}

/// What a [`QueryDict`] holds.
#[derive(Default)]
enum Kept {
    #[default]
    Nothing,
    /// The dictionary, the reader it belongs to ([`FtsReader::identity`]) and its reservation.
    Dict {
        bytes: Bytes,
        reader: usize,
        _reservation: Reservation,
    },
    /// Given back to the budget; nothing more is kept.
    GivenBack,
}

#[derive(Default)]
struct KeptDict {
    kept: Mutex<Kept>,
    /// Set once this slot is registered with the budget.
    registered: OnceLock<()>,
}

impl KeptDict {
    fn lock(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Reclaim for KeptDict {
    /// Gives the dictionary back; a step already reading it keeps its own handle until it finishes,
    /// no longer counted against the budget.
    fn reclaim(&self) {
        let _given_back = mem::replace(&mut *self.lock(), Kept::GivenBack);
    }
}

/// One column's gate around reading its length array into its norms ([`FtsReader::ensure_norms`]):
/// the lock a read holds, how many reads have failed, and the last failure.
#[derive(Debug, Default)]
pub(super) struct NormsGate {
    lock: tokio::sync::Mutex<()>,
    failures: AtomicU64,
    last_error: Mutex<Option<FtsError>>,
}

/// `error`, a failed read of a length array, again for a caller that waited on the read: a
/// failed fetch with its storage error's class and object, so a refused credential still reads
/// as one, and an array that read malformed as malformed.
fn norms_failure_again(error: &FtsError) -> FtsError {
    match error {
        FtsError::RangeFetch { what, source } => FtsError::RangeFetch {
            what,
            source: source.duplicate(),
        },
        other => FtsError::Read(ReadError::Malformed(other.to_string())),
    }
}

/// FTS blob reader. Self-contained — owns its `Bytes` (which the storage
/// layer assembled from mmap / range-fetch / full-read).
#[derive(Debug, Clone)]
pub struct FtsReader {
    pub(super) source: Source,
    pub(super) n_docs: u32,
    pub(super) n_terms_total: u32,
    pub(super) dict_range: Range<usize>,
    /// Where the side dictionary's body lies (CRC stripped), on a blob that has one (see
    /// [`format::fts::VERSION_V12`]).
    pub(super) side_dict_range: Option<Range<usize>>,
    /// Where the term dictionary's key area starts, so its index reads without its blocks; the
    /// dictionary's end on a blob without a side dictionary.
    pub(super) dict_keys_at: usize,
    /// The term dictionary's index: its key area, block table and footer, read once by the
    /// first word pattern that needs it, with the side dictionary. Shared by every view cloned
    /// from this reader.
    pub(super) dict_index: Arc<OnceCell<Bytes>>,
    /// The side dictionary's body, read once with the dictionary's index by the first word
    /// pattern that needs it. Shared by every view cloned from this reader.
    pub(super) side_dict: Arc<OnceCell<Bytes>>,
    /// Held across a read of the dictionary's index or the side dictionary, so the first word
    /// patterns on a cold reader wait on one read rather than each making their own. Shared by
    /// every view cloned from this reader.
    pub(super) word_index_read: Arc<AsyncMutex<()>>,
    /// One gate per column around reading its length array into its norms: concurrent scored
    /// queries (or one query's cursors) on a cold column wait on the read in flight, not issue
    /// their own. Held across the read's `await`, never across a thread: a waiter parks a task.
    /// Shared by every view cloned from this reader.
    pub(super) norms_reads: Arc<[NormsGate]>,
    pub(super) postings_range: Range<usize>,
    /// Byte range of the positions region (CRC stripped). Phrase queries
    /// fetch per-term group ranges out of it via
    /// [`Self::fetch_term_positions`].
    pub(super) positions_range: Range<usize>,
    /// The blob version from the header, kept verbatim: `V7` and `V8`
    /// decode alike, but a migration reports and plans on which one a file
    /// actually is.
    pub(super) version: u32,
    /// Long terms' decoded block tables, shared by every clone of this
    /// reader (see [`BlockTableCache`]).
    pub(super) block_tables: Arc<BlockTableCache>,
    pub(super) columns: Vec<ColumnMeta>,
    pub(super) column_id_by_name: HashMap<String, u32>,
    /// The Parquet row each doc id in this blob stands for. The
    /// identity on a `V7` blob, where a doc id already is a row.
    ///
    /// The kernels never consult it: they walk, score and prune in the
    /// blob's own id space from end to end, and the ids they return are
    /// translated once here. That is what lets the writer group
    /// documents by the terms they share without a Parquet row moving.
    ///
    /// Set at open when the blob is in memory or keeps row order. Otherwise it stays empty until a
    /// query keeps it (4 bytes a document, hundreds of megabytes on a large file); a translation
    /// that can't keep it reads only the pages it needs. Shared by every view cloned from this
    /// reader.
    pub(super) doc_map: Arc<OnceCell<DocMap>>,
    /// Doc-id map pages a ranked search's top hits fell in, kept so a later search whose pages are
    /// all kept reads nothing. Empty once the whole map is kept. Shared by every view cloned from this reader.
    pub(super) kept_pages: Arc<KeptPages>,
    /// Where the map's body lies, with its CRC right after it; `None` on a
    /// blob in row order.
    pub(super) doc_map_region: Option<Range<usize>>,
    /// Whether a read after open checks its CRC, as the open's reads did.
    pub(super) verify_crc: bool,
    /// Told when a read loads the doc-id map or its pages, a column's norms or a block table.
    /// Shared with `block_tables` and with every view cloned from this reader.
    pub(super) loads: LoadWatch,
    /// The heap budget a kept doc-id map or its kept pages are reserved against: the process one,
    /// or a test's own.
    pub(super) heap_budget: &'static HeapBudget,
    /// Where this reader keeps the postings, positions and dictionary it fetches between queries: its table's
    /// kept ranges, once the table keeps the reader itself (see [`Self::keep_ranges_in`]); unset
    /// for a reader over local or cached bytes, which reads them again for nothing. Shared by
    /// every view cloned from this reader.
    pub(super) kept_ranges: Arc<OnceLock<KeptRangesHandle>>,
    /// Page reads of the map from the source, shared with this reader's views.
    #[cfg(test)]
    doc_map_reads: Arc<AtomicUsize>,
}

/// The error for a short-form term body the decoder refuses.
pub(super) fn short_body_malformed() -> FtsError {
    FtsError::Read(ReadError::Malformed(
        "short-form term body does not decode".into(),
    ))
}

/// Most postings a term may have for its documents' buckets to be read
/// one by one instead of with the whole array: the most a short body
/// holds, the longest list the single-term scorer decodes for them.
pub(crate) const FEW_NORMS_MAX_DOCS: usize = SHORT_MAX_DF;

/// Documents whose buckets lie at most this many bytes apart are read
/// together: one storage page.
pub(super) const FEW_NORMS_GAP_BYTES: usize = 4096;

/// Most postings [`FtsReader::candidate_norms`] decodes in one superfile:
/// all of a query's terms, or a lone phrase's rarest word. Past this the
/// superfile reads its whole array, as it would have anyway.
pub(crate) const CANDIDATE_MAX_POSTINGS: u64 = 1 << 16;

/// Held terms a walk of [`CANDIDATE_MAX_POSTINGS`] postings may count.
const CANDIDATE_TERMS_AT_MAX_POSTINGS: u64 = 64;

/// Most (posting, held term) cells one superfile's candidate walk may fill:
/// each decoded document keeps a count per held term, so a prefix's hundreds
/// of rare expansions fit where many terms over many postings do not.
pub(crate) const CANDIDATE_MAX_CELLS: u64 =
    CANDIDATE_MAX_POSTINGS * CANDIDATE_TERMS_AT_MAX_POSTINGS;

/// Most candidates one superfile may have for its buckets to be read alone.
const CANDIDATE_MAX_DOCS: usize = 8192;

/// Most bucket reads one superfile's candidates may take: past this, the
/// whole array costs less than the requests.
pub(super) const CANDIDATE_MAX_RANGES: usize = 64;

/// A candidate's bound is a sum of a few terms added in another order than
/// the kernel adds them: widened so a rounding never drops a tie.
pub(super) const CANDIDATE_BOUND_SLACK: f32 = 1.0 + 1e-4;

/// The documents of `cursors` (a query's held terms) whose score, bounded
/// at the shortest length each can have, reaches `floor`, sorted; `None`
/// when there are too many postings to walk or too many candidates. CPU
/// over up to [`CANDIDATE_MAX_POSTINGS`] postings, run on the reader pool by
/// [`FtsReader::candidate_norms`].
fn candidate_docs(
    mut cursors: Vec<TermCursor>,
    weights: &[f32],
    phrase_parts: &[(Vec<usize>, f32)],
    lut: &[f32; 256],
    floor: f32,
) -> Option<Vec<u32>> {
    let nt = cursors.len();
    let df: Vec<u64> = cursors.iter().map(|c| c.df).collect();
    let mut tfs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    let lone_phrase = weights.iter().all(|w| *w == 0.0) && phrase_parts.len() == 1;
    if lone_phrase {
        // A match holds every word of the phrase: its documents are the
        // rarest word's, each looked up in the others, so a stopword's
        // millions of postings are skipped over rather than decoded.
        let members = &phrase_parts[0].0;
        let &lead = members.iter().min_by_key(|&&t| df[t])?;
        if df[lead] > CANDIDATE_MAX_POSTINGS {
            return None;
        }
        let mut lead_docs: Vec<(u32, u32)> = Vec::with_capacity(df[lead] as usize);
        let cursor = &mut cursors[lead];
        while !cursor.is_exhausted() {
            lead_docs.push((cursor.current_doc_id(), cursor.current_tf()));
            cursor.next();
        }
        for (doc, tf) in lead_docs {
            let mut row = vec![0; nt];
            row[lead] = tf;
            for &m in members.iter().filter(|&&m| m != lead) {
                let cursor = &mut cursors[m];
                cursor.skip_to(doc);
                if !cursor.is_exhausted() && cursor.current_doc_id() == doc {
                    row[m] = cursor.current_tf();
                }
            }
            tfs.insert(doc, row);
        }
    } else {
        let postings = df.iter().sum::<u64>();
        if postings > CANDIDATE_MAX_POSTINGS
            || postings.saturating_mul(nt as u64) > CANDIDATE_MAX_CELLS
        {
            return None;
        }
        for (t, cursor) in cursors.iter_mut().enumerate() {
            while !cursor.is_exhausted() {
                tfs.entry(cursor.current_doc_id())
                    .or_insert_with(|| vec![0; nt])[t] = cursor.current_tf();
                cursor.next();
            }
        }
    }
    let mut docs: Vec<u32> = tfs
        .iter()
        .filter_map(|(&doc, tf)| {
            let norm = shortest_norm(tf, lut);
            let mut bound = 0.0f32;
            for (t, &w) in weights.iter().enumerate() {
                if w > 0.0 && tf[t] > 0 {
                    bound += bm25::score_with_dl_norm_k1(w, tf[t], norm);
                }
            }
            for (members, w) in phrase_parts {
                let occurrences = members.iter().map(|&m| tf[m]).min().unwrap_or(0);
                if occurrences > 0 {
                    bound += bm25::score_with_dl_norm_k1(*w, occurrences, norm);
                }
            }
            (bound * CANDIDATE_BOUND_SLACK >= floor).then_some(doc)
        })
        .collect();
    if docs.len() > CANDIDATE_MAX_DOCS {
        return None;
    }
    docs.sort_unstable();
    Some(docs)
}

/// The length norm in `lut` of the shortest document holding `tfs`, a
/// document's frequencies in a query's terms: a document holds at least
/// the query's occurrences, and its length is scored capped as the writer
/// stores it. No document holding them scores higher at its own length.
pub(super) fn shortest_norm(tfs: &[u32], lut: &[f32; 256]) -> f32 {
    let tokens = tfs
        .iter()
        .fold(0u32, |sum, &t| sum.saturating_add(t))
        .clamp(1, DOC_LENGTH_STORED_MAX);
    lut[usize::from(bm25::quantize_len(tokens))]
}

/// The one-byte reads of the bucket array at `buckets` holding the buckets
/// of `docs` (sorted, distinct). A document past the array is malformed.
fn doc_bucket_reads(
    col: &ColumnMeta,
    buckets: &Range<usize>,
    docs: &[u32],
) -> Result<Vec<Range<usize>>, FtsError> {
    docs.iter()
        .map(|&doc| {
            let at = buckets.start + doc as usize;
            match at < buckets.end {
                true => Ok(at..at + 1),
                false => Err(FtsError::Read(ReadError::Malformed(format!(
                    "doc {doc} past the bucket array of column '{}'",
                    col.name
                )))),
            }
        })
        .collect()
}

/// `reads` (ascending, disjoint) with those at most `gap` bytes apart read
/// together; `None` when that takes more than `max_ranges` reads.
fn joined_reads(
    reads: &[Range<usize>],
    gap: usize,
    max_ranges: usize,
) -> Option<Vec<Range<usize>>> {
    let mut joined: Vec<Range<usize>> = Vec::new();
    for read in reads {
        match joined.last_mut() {
            Some(r) if read.start < r.end + gap => r.end = r.end.max(read.end),
            _ => joined.push(read.clone()),
        }
        if joined.len() > max_ranges {
            return None;
        }
    }
    Some(joined)
}

/// [`joined_reads`] joining reads further apart, the gap doubling from
/// `gap`, until `reads` take at most `max_ranges`; `None` when those reads
/// then span more than `max_bytes`.
pub(super) fn joined_reads_within(
    reads: &[Range<usize>],
    gap: usize,
    max_ranges: usize,
    max_bytes: usize,
) -> Option<Vec<Range<usize>>> {
    let span = match (reads.first(), reads.last()) {
        (Some(first), Some(last)) => last.end - first.start,
        _ => 0,
    };
    let mut gap = gap.max(1);
    let joined = loop {
        if let Some(joined) = joined_reads(reads, gap, max_ranges) {
            break joined;
        }
        // At a gap as long as the reads span they all join one, so only
        // `max_ranges` of zero gets here.
        if gap >= span {
            return None;
        }
        gap = gap.saturating_mul(2);
    };
    (joined.iter().map(Range::len).sum::<usize>() <= max_bytes).then_some(joined)
}

/// The bucket of each of `docs` (sorted, distinct) from `fetched`, the
/// bytes of `ranges` of the array at `buckets`, which cover them in order.
/// A document no range covers is malformed.
pub(super) fn buckets_in(
    buckets: &Range<usize>,
    docs: &[u32],
    ranges: &[Range<usize>],
    fetched: &[Bytes],
) -> Result<Vec<(u32, u8)>, FtsError> {
    let mut pairs = Vec::with_capacity(docs.len());
    let mut r = 0;
    for &doc in docs {
        let at = buckets.start + doc as usize;
        while r < ranges.len() && at >= ranges[r].end {
            r += 1;
        }
        match ranges.get(r) {
            Some(range) if at >= range.start => {
                pairs.push((doc, fetched[r][at - range.start]));
            }
            _ => {
                return Err(FtsError::Read(ReadError::Malformed(format!(
                    "doc {doc} outside the buckets read"
                ))));
            }
        }
    }
    Ok(pairs)
}

impl FtsReader {
    /// Push the buffers this reader's source keeps: on a lazy open, the
    /// header and doc-lengths directory it read.
    pub(crate) fn held_buffers(&self, out: &mut Vec<Bytes>) {
        self.source.held_buffers(out);
    }

    /// Push the lookup tables this reader's source keeps (see
    /// [`LazyByteSource::held_tables`]).
    pub(crate) fn held_tables(&self, out: &mut Vec<(usize, usize)>) {
        self.source.held_tables(out);
    }

    /// Heap bytes reads have loaded into this reader since it opened: the doc-id map or its kept
    /// pages, the word patterns' dictionary index and side dictionary, each column's norms and
    /// long terms' block tables.
    pub(crate) fn held_bytes(&self) -> usize {
        let doc_map = match self.doc_map.get() {
            Some(DocMap::Permuted(map)) => map.len(),
            _ => self.kept_pages.held_bytes(),
        };
        doc_map
            + self.dict_index.get().map_or(0, Bytes::len)
            + self.side_dict.get().map_or(0, Bytes::len)
            + self.block_tables.held_bytes()
            + self
                .columns
                .iter()
                .map(ColumnMeta::held_bytes)
                .sum::<usize>()
    }

    /// A reader of the same blob holding only what describes it: the header and directories
    /// read at open, the columns' metadata and the term dictionary's index. What reads loaded
    /// from the blob's data is left behind: the doc-id map (unless the blob is in row order, which
    /// needs none) and its kept pages, each column's norms, long terms' block tables and the side
    /// dictionary. It keeps its ranges where this reader does, in its table's kept ranges, which
    /// a table keeping only metadata empties after each query. See
    /// [`SuperfileReader::without_query_data`](crate::superfile::SuperfileReader).
    pub(crate) fn without_query_data(&self) -> Self {
        let mut fresh = self.clone();
        let loads = LoadWatch::default();
        fresh.block_tables = Arc::new(BlockTableCache::new(loads.clone()));
        fresh.loads = loads;
        // The index was read in one range with the side dictionary, so it is a slice of the
        // buffer they share: copied out, the index alone stays and the buffer goes with the side
        // dictionary. An index read on its own, or copied before, is kept as it is.
        if self.side_dict.get().is_some() {
            fresh.dict_index = Arc::new(OnceCell::new_with(
                self.dict_index
                    .get()
                    .map(|index| Bytes::copy_from_slice(index)),
            ));
        }
        fresh.side_dict = Arc::default();
        fresh.word_index_read = Arc::default();
        fresh.norms_reads = self.columns.iter().map(|_| NormsGate::default()).collect();
        for column in &mut fresh.columns {
            column.base_norms = Arc::default();
            column.view_norms = Arc::default();
        }
        if self.doc_map_region.is_some() {
            fresh.doc_map = Arc::new(OnceCell::new());
        }
        fresh.kept_pages = Arc::default();
        fresh
    }

    /// Where in the blob the term dictionary's index lies, once a read has kept it.
    #[cfg(test)]
    pub(crate) fn kept_dict_index_range(&self) -> Option<Range<usize>> {
        self.dict_index
            .get()
            .map(|_| self.dict_keys_at..self.dict_range.end)
    }

    /// What [`Self::without_query_data`] leaves behind, in bytes.
    pub(crate) fn query_data_bytes(&self) -> usize {
        let doc_map = match (self.doc_map.get(), &self.doc_map_region) {
            (Some(DocMap::Permuted(map)), Some(_)) => map.len().max(1),
            _ => self.kept_pages.held_bytes(),
        };
        doc_map
            + self.side_dict.get().map_or(0, Bytes::len)
            + self.block_tables.held_bytes()
            + self
                .columns
                .iter()
                .map(ColumnMeta::held_bytes)
                .sum::<usize>()
    }

    /// What a view from [`Self::with_scoring`] holds beyond the reader it
    /// was derived from, whose doc-id map, norms and block tables it shares:
    /// its columns' own decode tables.
    pub(crate) fn view_held_bytes(&self) -> usize {
        self.columns.iter().map(ColumnMeta::view_held_bytes).sum()
    }

    /// A view of this reader that scores at `scoring` instead of what its
    /// columns declare, or `None` when that changes no column.
    ///
    /// Two things change per column, and nothing else: the norm decode
    /// table is re-derived at the new parameters and average length (the
    /// per-doc length buckets are shared, not copied), and
    /// [`ColumnMeta::bound_scale`] picks up the factor that keeps the
    /// *stored* bounds, which belong to what the file declares, upper bounds
    /// under the new values. Results stay exact; only pruning power is
    /// traded.
    pub(crate) fn with_scoring(&self, scoring: &ScoringView<'_>) -> Option<Self> {
        let target = |col: &ColumnMeta| scoring.target(col);
        if scoring.norms.is_none()
            && self
                .columns
                .iter()
                .all(|col| target(col) == (col.params, col.score_avgdl))
        {
            return None;
        }
        let mut view = self.clone();
        for col in &mut view.columns {
            if let Some(candidates) = scoring.norms
                && candidates.column == col.name
            {
                col.base_norms = Arc::new(OnceLock::from(candidates.norms.clone()));
                col.view_norms = Arc::new(OnceLock::new());
            }
            let (params, avgdl) = target(col);
            if (params, avgdl) == (col.params, col.score_avgdl) {
                continue;
            }
            // The view's norms are derived from the declared ones on first
            // use (`ColumnMeta::norms`), composing the bound factor rather
            // than replacing it.
            col.params = params;
            col.score_avgdl = avgdl;
            col.view_norms = Arc::new(OnceLock::new());
        }
        Some(view)
    }

    /// [`Self::with_scoring`] at `params` alone, unchanged when no column
    /// moves.
    #[cfg(test)]
    pub(crate) fn with_bm25_override(&self, params: bm25::Bm25Params) -> Self {
        let scoring = ScoringView {
            norms: None,
            params: Some(params),
            avgdl: None,
        };
        self.with_scoring(&scoring).unwrap_or_else(|| self.clone())
    }

    /// Open with default options (CRC verification on).
    pub fn open(blob: Bytes, columns_json: &str) -> Result<Self, FtsError> {
        Self::open_with(blob, columns_json, OpenOptions::default())
    }

    /// Open with explicit options. Pass
    /// `OpenOptions { verify_crc: false }` to skip the
    /// four per-section CRC scans on trusted-storage cold
    /// opens.
    pub fn open_with(blob: Bytes, columns_json: &str, opts: OpenOptions) -> Result<Self, FtsError> {
        Self::open_with_source(Source::InMemory(blob), columns_json, opts)
    }

    /// Open from a range source without materializing the FTS
    /// subsection. The open reads only the fixed header and the doc-length
    /// directory, which says where each column's length array sits. The
    /// dictionary is fetched on the first lookup that needs it, each
    /// column's length array on its first scored use, and each query term's
    /// postings on demand by [`Self::fetch_term_postings`], mirroring how
    /// the vector reader fetches only probed clusters.
    pub async fn open_lazy(
        source: Arc<dyn LazyByteSource>,
        columns_json: &str,
        opts: OpenOptions,
    ) -> Result<Self, FtsError> {
        // Length of the FTS subsection itself (≈ `kv::FTS_LENGTH`), not
        // the whole superfile: `source` is the FTS-scoped sub-source.
        let fts_blob_len = source.size() as usize;
        // One GET covers the header, at the width of the widest version
        // rather than of this blob's: the version is inside the bytes being
        // fetched, so sizing the read by it would cost a round trip to learn
        // what the read should have been. Overfetching at most eight bytes on
        // an older blob is the cheaper mistake; fetching twice would break
        // the coalesced group a cold query's reads form, and the same bytes
        // would then arrive as two requests instead of one.
        let header_fetch = HEADER_SIZE.min(fts_blob_len);
        let header = fetch_lazy_range(source.as_ref(), 0..header_fetch, "fts header").await?;
        if header.len() < HEADER_SIZE {
            return Err(FtsError::Read(ReadError::MissingKv("fts header")));
        }
        if &header[0..MAGIC_BYTES] != format::fts::MAGIC {
            return Err(FtsError::Read(ReadError::BadMagic {
                section: "fts",
                expected: format::fts::MAGIC,
                actual: header[0..MAGIC_BYTES].to_vec(),
            }));
        }
        let version = read_u32_le(&header[hdr::VERSION_OFF..hdr::VERSION_OFF + U32_BYTES]);
        check_version(version)?;

        let doc_lengths_table_offset =
            read_u64_le(&header[hdr::DOC_LENGTHS_DIR_OFF..hdr::DOC_LENGTHS_DIR_OFF + U64_BYTES])
                as usize;
        let n_columns =
            read_u32_le(&header[hdr::N_COLUMNS_OFF..hdr::N_COLUMNS_OFF + U32_BYTES]) as usize;
        // Besides the header, the sync open reads one more thing eagerly:
        // the doc-lengths directory (one small entry per column, plus its
        // CRC), which says where each column's length array sits and the
        // average it was scored at. Everything else stays lazy — the
        // dictionary is fetched on the first lookup that needs it (a
        // query a table-level term index resolves never does), each
        // column's length array on its first scored use, and postings per
        // term — so a cold open costs the header and the directory, both
        // of which a manifest that carries them serves without a read.
        let dir_len = n_columns * doc_lengths_entry_size(version) + 4;
        // Start the span at the doc-id map's length trailer rather than at the
        // directory: it is the eight bytes immediately before, so the open
        // reads it in the same request instead of a second one.
        let dir_start =
            doc_lengths_table_offset.saturating_sub(format::fts::doc_map_len_trailer(version));
        let dir_end = doc_lengths_table_offset
            .saturating_add(dir_len)
            .min(fts_blob_len);
        let directory =
            fetch_lazy_range(source.as_ref(), dir_start..dir_end, "fts/doc_lengths_dir").await?;
        let mut overlay = PrefetchedSource::new(Arc::clone(&source));
        overlay.install(0, header);
        overlay.install(dir_start as u64, directory);
        let reader = Self::open_with_source(Source::Lazy(Arc::new(overlay)), columns_json, opts)?;

        Ok(reader)
    }

    /// Open over an arbitrary byte source. The eager path wraps a
    /// full subsection as [`Source::InMemory`]; lazy callers can pass
    /// a range-backed source without changing the public search API.
    pub(crate) fn open_with_source(
        source: Source,
        columns_json: &str,
        opts: OpenOptions,
    ) -> Result<Self, FtsError> {
        let source_len = source.len();
        if source_len < HEADER_SIZE {
            return Err(FtsError::Read(ReadError::MissingKv("fts header")));
        }
        let header = fetch_source_range(&source, 0..HEADER_SIZE, "fts header")?;

        // Magic check.
        if &header[0..MAGIC_BYTES] != format::fts::MAGIC {
            return Err(FtsError::Read(ReadError::BadMagic {
                section: "fts",
                expected: format::fts::MAGIC,
                actual: header[0..MAGIC_BYTES].to_vec(),
            }));
        }

        let version = read_u32_le(&header[hdr::VERSION_OFF..hdr::VERSION_OFF + U32_BYTES]);
        check_version(version)?;

        let n_columns =
            read_u32_le(&header[hdr::N_COLUMNS_OFF..hdr::N_COLUMNS_OFF + U32_BYTES]) as usize;
        let n_docs = read_u32_le(&header[hdr::N_DOCS_OFF..hdr::N_DOCS_OFF + U32_BYTES]);
        let n_terms_total = read_u32_le(&header[hdr::N_TERMS_OFF..hdr::N_TERMS_OFF + U32_BYTES]);
        let dict_offset =
            read_u64_le(&header[hdr::DICT_OFFSET_OFF..hdr::DICT_OFFSET_OFF + U64_BYTES]) as usize;
        let postings_offset =
            read_u64_le(&header[hdr::POSTINGS_OFFSET_OFF..hdr::POSTINGS_OFFSET_OFF + U64_BYTES])
                as usize;
        let doc_lengths_table_offset =
            read_u64_le(&header[hdr::DOC_LENGTHS_DIR_OFF..hdr::DOC_LENGTHS_DIR_OFF + U64_BYTES])
                as usize;
        let positions_offset =
            read_u64_le(&header[hdr::POSITIONS_OFFSET_OFF..hdr::POSITIONS_OFFSET_OFF + U64_BYTES])
                as usize;

        // The doc-id map region, `V8` only: one `u32` per document
        // giving the Parquet row that document's postings belong to, then
        // a CRC. It is the last thing before the doc-lengths directory,
        // and its size follows from the document count, so where it
        // starts is arithmetic rather than a field: the directory offset
        // less the map's own length. That keeps every version's header
        // the same width, which is what lets a cold open read one header
        // span and no more.
        let derived_map_len = (n_docs as usize)
            .saturating_mul(U32_BYTES)
            .saturating_add(format::CRC_BYTES);
        // From `V9` the length is written, as the eight bytes immediately
        // before the directory, so a blob with no map says so rather than
        // being a different version. Reading it costs nothing: the lazy open
        // fetches the directory anyway and starts its span at the trailer.
        let trailer = format::fts::doc_map_len_trailer(version);
        // From `V12` the trailer also says where the side dictionary and the term dictionary's key
        // area start, ahead of the map's length.
        let mut side_at: Option<(usize, usize)> = None;
        let doc_map_len = match trailer {
            0 => match version == format::fts::VERSION_V8 {
                true => derived_map_len,
                false => 0,
            },
            n => {
                if doc_lengths_table_offset < n || doc_lengths_table_offset > source_len {
                    return Err(FtsError::Read(ReadError::Malformed(format!(
                        "doc-lengths directory at {doc_lengths_table_offset} leaves no room \
                         for the doc-id map length that precedes it"
                    ))));
                }
                let at = doc_lengths_table_offset - n;
                let bytes = fetch_source_range(&source, at..at + n, "fts/doc-map len")?;
                let stored = read_u64_le(&bytes[n - format::fts::DOC_MAP_LEN_TRAILER_BYTES..]);
                if format::fts::has_side_dictionary(version) {
                    side_at = Some((
                        read_u64_le(&bytes[..U64_BYTES]) as usize,
                        read_u64_le(&bytes[U64_BYTES..2 * U64_BYTES]) as usize,
                    ));
                }
                // The trailer sits between the map's CRC and the directory's,
                // covered by neither, so it is held to the document count
                // instead: a map is one id per document plus its CRC, or
                // there is no map. Anything else is a corrupt trailer. Taken
                // at its word, a length past the blob would overflow the
                // arithmetic that places the map, and one a few bytes short
                // would open cleanly without CRC checks and shift every row
                // the map resolves by one.
                if stored != 0 && stored != derived_map_len as u64 {
                    return Err(FtsError::Read(ReadError::Malformed(format!(
                        "fts doc-id map length {stored} is neither 0 nor the \
                         {derived_map_len} bytes a map over {n_docs} docs takes"
                    ))));
                }
                stored as usize
            }
        };
        let doc_map_offset: Option<usize> = match doc_map_len {
            0 => None,
            len => Some(doc_lengths_table_offset.saturating_sub(trailer.saturating_add(len))),
        };

        // Bounds-check every offset against the blob length before
        // any slice indexing. A single byte flip in the header can
        // corrupt these into multi-GB values; without this check
        // they propagate as out-of-range slice indices and panic
        // before the CRC verification can reject the corruption.
        //
        // The `< +4` checks (rather than `<= +4`) admit the legal
        // empty-region case: when every term takes the df=1 inline-entry
        // short-circuit, the postings region body is zero bytes and
        // only the trailing 4-byte CRC32C(empty) sits between
        // `postings_offset` and `doc_lengths_table_offset`.
        // Where the regions before the tail stop: the map's start when there
        // is one, otherwise the length trailer that sits in its place.
        let regions_end =
            doc_map_offset.unwrap_or(doc_lengths_table_offset.saturating_sub(trailer));
        let postings_end = positions_offset;
        if dict_offset < HEADER_SIZE
            || postings_offset < dict_offset + 4
            || postings_end < postings_offset + 4
            || regions_end < postings_end
            || doc_lengths_table_offset < regions_end
            || doc_lengths_table_offset > source_len
            || regions_end < positions_offset + 4
            || doc_map_offset.is_some_and(|mo| doc_lengths_table_offset < mo + format::CRC_BYTES)
        {
            return Err(FtsError::Read(ReadError::Malformed(format!(
                "fts header offsets out of range: dict={dict_offset}, postings={postings_offset}, \
                 positions={positions_offset}, doc_lengths={doc_lengths_table_offset}, \
                 blob_len={}",
                source_len
            ))));
        }

        // Region lengths aren't stored explicitly (each region ends
        // with its CRC32C). Compute from the surrounding offsets —
        // postings end where the positions region begins, positions end
        // where the doc-id map or the doc-lengths directory begins.
        // On a blob with a side dictionary the term dictionary ends where it starts, and the
        // trailer's two offsets must fall inside the regions they name: the key area inside the
        // term dictionary, the side dictionary between it and the postings. A side dictionary
        // that starts where the postings do was not written (its terms passed the builder's
        // cap): it has no bytes, not even a CRC, and the blob is read as one without.
        let dict_end = match side_at {
            Some((side_offset, keys_at)) => {
                let written = side_offset != postings_offset;
                if side_offset < dict_offset + format::CRC_BYTES
                    || (written && postings_offset < side_offset + format::CRC_BYTES)
                    || keys_at < dict_offset
                    || keys_at > side_offset - format::CRC_BYTES
                {
                    return Err(FtsError::Read(ReadError::Malformed(format!(
                        "fts side dictionary at {side_offset} or key area at {keys_at} lies \
                         outside the dictionaries between {dict_offset} and {postings_offset}"
                    ))));
                }
                side_offset
            }
            None => postings_offset,
        };
        let dict_range = dict_offset..dict_end.saturating_sub(format::CRC_BYTES); // strip CRC
        let side_dict_range = side_at
            .filter(|&(side_offset, _)| side_offset != postings_offset)
            .map(|(side_offset, _)| side_offset..postings_offset - format::CRC_BYTES);
        let dict_keys_at = side_at.map_or(dict_range.end, |(_, keys_at)| keys_at);
        let postings_range = postings_offset..postings_end.saturating_sub(format::CRC_BYTES); // strip CRC
        let positions_range = positions_offset..regions_end.saturating_sub(format::CRC_BYTES); // strip CRC

        // Verify dictionary CRC32C (4 bytes after the dictionary body).
        if opts.verify_crc {
            let dict_crc_bytes = fetch_source_range(
                &source,
                dict_end.saturating_sub(format::CRC_BYTES)..dict_end,
                "fts/dict crc",
            )?;
            let dict_crc_expected = read_u32_le(&dict_crc_bytes);
            let dict_bytes = fetch_source_range(&source, dict_range.clone(), "fts/dict")?;
            let dict_crc_actual = crc32c(&dict_bytes);
            if dict_crc_expected != dict_crc_actual {
                return Err(FtsError::Read(ReadError::ChecksumMismatch {
                    section: "fts/dict",
                    column: String::new(),
                }));
            }
        }

        // Verify the side dictionary's CRC32C, which trails it.
        if opts.verify_crc
            && let Some(side) = &side_dict_range
        {
            let crc_bytes =
                fetch_source_range(&source, side.end..postings_offset, "fts/side dict crc")?;
            let side_bytes = fetch_source_range(&source, side.clone(), "fts/side dict")?;
            if read_u32_le(&crc_bytes) != crc32c(&side_bytes) {
                return Err(FtsError::Read(ReadError::ChecksumMismatch {
                    section: "fts/side dict",
                    column: String::new(),
                }));
            }
        }

        // Verify postings region CRC32C.
        if opts.verify_crc {
            let postings_crc_pos = postings_end.saturating_sub(format::CRC_BYTES);
            let postings_crc_bytes =
                fetch_source_range(&source, postings_crc_pos..postings_end, "fts/postings crc")?;
            let postings_crc_expected = read_u32_le(&postings_crc_bytes);
            let postings_bytes =
                fetch_source_range(&source, postings_range.clone(), "fts/postings")?;
            let postings_crc_actual = crc32c(&postings_bytes);
            if postings_crc_expected != postings_crc_actual {
                return Err(FtsError::Read(ReadError::ChecksumMismatch {
                    section: "fts/postings",
                    column: String::new(),
                }));
            }
        }

        // Verify positions region CRC32C.
        if opts.verify_crc {
            // The positions region's CRC trails the region, which is the
            // doc-lengths directory only on a blob with no doc-id map;
            // with one, the map sits between them.
            let crc_pos = regions_end.saturating_sub(format::CRC_BYTES);
            let crc_bytes = fetch_source_range(&source, crc_pos..regions_end, "fts/positions crc")?;
            let crc_expected = read_u32_le(&crc_bytes);
            let pos_bytes = fetch_source_range(&source, positions_range.clone(), "fts/positions")?;
            let crc_actual = crc32c(&pos_bytes);
            if crc_expected != crc_actual {
                return Err(FtsError::Read(ReadError::ChecksumMismatch {
                    section: "fts/positions",
                    column: String::new(),
                }));
            }
        }

        // Parse columns_json.
        let cols: Vec<FtsColumnConfig> = serde_json::from_str(columns_json).map_err(|e| {
            FtsError::Read(ReadError::Malformed(format!("inf.fts.columns JSON: {e}")))
        })?;
        if cols.len() != n_columns {
            return Err(FtsError::Read(ReadError::Malformed(format!(
                "inf.fts.columns has {} entries, header says {}",
                cols.len(),
                n_columns
            ))));
        }

        // Read doc-lengths directory: n_columns × 16-byte entries + 4-byte CRC.
        //
        // On the lazy open path `open_lazy` already fetched this directory
        // and installed it in the overlay, so reading it here costs no GET.
        // On the eager path the whole subsection is in memory, so every
        // read below is a zero-copy slice.
        let dir_size = n_columns * doc_lengths_entry_size(version);
        let dir_end = doc_lengths_table_offset + dir_size;
        if dir_end + 4 > source_len {
            return Err(FtsError::Read(ReadError::Malformed(
                "doc-lengths directory runs past blob end".into(),
            )));
        }
        let dir_region = fetch_source_range(
            &source,
            doc_lengths_table_offset..dir_end + 4,
            "fts/doc_lengths_dir",
        )?;
        let dir_bytes = &dir_region[..dir_size];
        if opts.verify_crc {
            let dir_crc_expected = read_u32_le(&dir_region[dir_size..dir_size + 4]);
            let dir_crc_actual = crc32c(dir_bytes);
            if dir_crc_expected != dir_crc_actual {
                return Err(FtsError::Read(ReadError::ChecksumMismatch {
                    section: "fts/doc_lengths_dir",
                    column: String::new(),
                }));
            }
        }

        // Build ColumnMeta vec + column_id_by_name.
        let mut columns = Vec::with_capacity(n_columns);
        let mut column_id_by_name = HashMap::with_capacity(n_columns);
        for (i, col_cfg) in cols.iter().enumerate() {
            let entry_off = i * doc_lengths_entry_size(version);
            let column_id = u32::from_le_bytes([
                dir_bytes[entry_off],
                dir_bytes[entry_off + 1],
                dir_bytes[entry_off + 2],
                dir_bytes[entry_off + 3],
            ]);
            let doc_lengths_offset =
                read_u64_le(&dir_bytes[entry_off + 4..entry_off + 12]) as usize;
            let avgdl_x1000 = read_u32_le(
                &dir_bytes[entry_off + format::fts::DOC_LENGTHS_ENTRY_AVGDL_OFF
                    ..entry_off + format::fts::DOC_LENGTHS_ENTRY_AVGDL_OFF + U32_BYTES],
            ) as u64;

            // Verify column_id matches the JSON's positional column_id.
            if column_id != i as u32 {
                return Err(FtsError::Read(ReadError::Malformed(format!(
                    "doc-lengths directory entry {i} has column_id {column_id}"
                ))));
            }

            // Per-column doc-lengths array: `DOC_LENGTH_BYTES` per doc + CRC.
            // Bounded here; read lazily on the column's first scored use,
            // except that CRC verification reads it now to check it, which
            // on the lazy path is one GET per column at open.
            let array_byte_len = format::fts::DOC_LENGTH_BYTES * n_docs as usize;
            let array_end = doc_lengths_offset + array_byte_len;
            if array_end + 4 > source_len {
                return Err(FtsError::Read(ReadError::Malformed(format!(
                    "doc-lengths array {i} runs past blob end"
                ))));
            }
            // What a blob that stores its buckets recorded for this column:
            // the array beside the lengths, and the totals the writer's own
            // pass produced, so the reader repeats none of it.
            let stored_norms = match format::fts::has_stored_buckets(version) {
                false => None,
                true => {
                    let buckets_start = doc_lengths_offset + array_byte_len;
                    let buckets_end = buckets_start
                        .saturating_add(n_docs as usize * format::fts::DOC_LENGTH_BUCKET_BYTES);
                    if buckets_end + format::CRC_BYTES > source_len {
                        return Err(FtsError::Read(ReadError::Malformed(format!(
                            "doc-lengths bucket array {i} runs past blob end"
                        ))));
                    }
                    let stats = ColumnLengthStats {
                        total_tokens: read_u64_le(&dir_bytes[entry_off + 16..entry_off + 24]),
                        n_scored_docs: read_u64_le(&dir_bytes[entry_off + 24..entry_off + 32]),
                    };
                    Some(Box::new(StoredNorms {
                        buckets: buckets_start..buckets_end,
                        stats,
                        occupied: (dir_bytes[entry_off + 32], dir_bytes[entry_off + 33]),
                    }))
                }
            };
            let baked_avgdl = (avgdl_x1000 as f32) / format::fts::AVGDL_FIXED_POINT_SCALE;
            let params = col_cfg.params();
            let analyzer = check_recorded_tokenizer(&col_cfg.name, col_cfg.tokenizer.as_deref())
                .map_err(FtsError::Read)?;
            let (stopwords, stemmer) = col_cfg.filters().map_err(|(field, value)| {
                FtsError::Read(ReadError::Malformed(format!(
                    "inf.fts.columns: unknown {field} {value:?} for column {:?}",
                    col_cfg.name
                )))
            })?;
            check_chain(analyzer, stopwords, stemmer).map_err(|reason| {
                FtsError::Read(ReadError::Malformed(format!(
                    "inf.fts.columns: column {:?}: {reason}",
                    col_cfg.name
                )))
            })?;
            let tokenizer = chain_tokenizer(analyzer, stopwords, stemmer);
            // The length array is not decoded here: the norms scoring
            // needs from it are built on first scored use
            // (`ColumnMeta::norms`), so a match-only query, or one a
            // table-level term index resolves without this dictionary,
            // opens the column for free. With CRC verification on, the
            // array is still checked at open like every other verified
            // region — an in-memory open slices it for free, and a caller
            // who verifies a lazy source has asked for that read. The
            // object-store options turn verification off, and the check
            // then runs when the array is first read.
            let column = ColumnMeta {
                stored_norms,
                name: col_cfg.name.clone(),
                field_id: col_cfg.field_id.map(FieldId),
                doc_lengths_range: doc_lengths_offset..array_end,
                params,
                positions: col_cfg.positions,
                tokenizer,
                analyzer,
                stopwords,
                stemmer,
                stored: col_cfg.stored,
                analysis_revision: col_cfg.analysis_revision,
                source: source.clone(),
                n_docs,
                baked_avgdl,
                score_avgdl: baked_avgdl,
                wide_blocks: format::fts::wide_blocks(version),
                declared_params: params,
                verify_crc: opts.verify_crc,
                base_norms: Arc::new(OnceLock::new()),
                view_norms: Arc::new(OnceLock::new()),
            };
            if opts.verify_crc {
                // The span the CRC covers, which on a blob that stores its
                // buckets is the lengths and the buckets together.
                let array =
                    fetch_source_range(&source, column.array_with_crc_range(), LENGTH_ARRAY)?;
                column.check_array_crc(&array)?;
            }
            columns.push(column);
            column_id_by_name.insert(col_cfg.name.clone(), i as u32);
        }

        // From memory the map is a slice of the blob, taken now; a lazy source
        // that does not hold it yet leaves it to the first query that needs
        // it (see the field).
        let doc_map = Arc::new(OnceCell::new());
        let doc_map_region = match doc_map_offset {
            None => {
                let _ = doc_map.set(DocMap::Identity);
                None
            }
            Some(mo) => {
                let body_end = doc_lengths_table_offset
                    .saturating_sub(format::fts::doc_map_len_trailer(version))
                    .saturating_sub(format::CRC_BYTES);
                // The map's length is the document count's, derived from it
                // on an older blob and checked against it where a blob
                // stores it, so the start cannot disagree with the length;
                // what a corrupt header can still do is put the directory
                // too early for a map of this many documents to fit between
                // it and the regions before it.
                if doc_lengths_table_offset < doc_map_len {
                    return Err(FtsError::Read(ReadError::Malformed(format!(
                        "fts doc-map of {doc_map_len} bytes for {n_docs} docs does not fit \
                         below the doc-lengths directory at {doc_lengths_table_offset}"
                    ))));
                }
                let region = mo..body_end;
                let span = doc_map_span(&region, opts.verify_crc);
                // From memory the map is a slice of the blob and costs nothing to keep. A lazy
                // reader keeps nothing at open, even with the bytes local: the first query that
                // needs the map asks the heap budget.
                if let Source::InMemory(_) = source
                    && let Some(bytes) = source.try_get_range_sync(span)
                {
                    let body = checked_doc_map_body(&region, bytes, opts.verify_crc)?;
                    let _ = doc_map.set(DocMap::permuted(body));
                }
                Some(region)
            }
        };

        let loads = LoadWatch::default();
        Ok(FtsReader {
            block_tables: Arc::new(BlockTableCache::new(loads.clone())),
            source,
            n_docs,
            n_terms_total,
            dict_range,
            side_dict_range,
            dict_keys_at,
            dict_index: Arc::default(),
            side_dict: Arc::default(),
            word_index_read: Arc::default(),
            norms_reads: columns.iter().map(|_| NormsGate::default()).collect(),
            postings_range,
            positions_range,
            version,
            columns,
            column_id_by_name,
            doc_map,
            kept_pages: Arc::default(),
            doc_map_region,
            verify_crc: opts.verify_crc,
            loads,
            heap_budget: default_heap_budget(),
            kept_ranges: Arc::default(),
            #[cfg(test)]
            doc_map_reads: Arc::default(),
        })
    }

    /// Call `listener` after each read that loads the doc-id map, a
    /// column's norms or a block table into this reader or a view of it.
    pub(crate) fn watch_loads(&self, listener: &LoadListener) {
        self.loads.watch(listener);
    }

    /// The whole doc-id map, read once and kept for the reader's life. Concurrent first callers
    /// share the read; a failed read isn't kept, so the next call tries again.
    ///
    /// Charged to the heap budget even without room, since its callers can't work from pages.
    pub(super) async fn ensure_doc_map(&self) -> Result<&DocMap, FtsError> {
        if let Some(map) = self.doc_map.get() {
            return Ok(map);
        }
        let map = self
            .doc_map
            .get_or_try_init(|| async {
                let reservation = self.heap_budget.reserve_map(self.map_region().len() as u64);
                self.read_whole_doc_map(reservation).await
            })
            .await?;
        self.map_kept();
        Ok(map)
    }

    /// The whole map is kept now: drop its kept pages, and have whoever weighs this reader by what
    /// it holds weigh it again.
    fn map_kept(&self) {
        self.kept_pages.close();
        self.loads.loaded();
    }

    /// The whole doc-id map, read and kept only if the process has memory to spare and kept maps
    /// stay within the heap budget; `None` means the caller reads pages instead.
    pub(super) async fn kept_doc_map_within_budget(&self) -> Result<Option<&DocMap>, FtsError> {
        if let Some(map) = self.doc_map.get() {
            return Ok(Some(map));
        }
        let bytes = self.map_region().len() as u64;
        // Only the query that does the read reserves, so queries racing for one map charge it once.
        // `Err(None)` means no room.
        let kept = self
            .doc_map
            .get_or_try_init(|| async {
                let reservation = self
                    .heap_budget
                    .try_reserve_map(bytes)
                    .ok_or(None::<FtsError>)?;
                self.read_whole_doc_map(reservation).await.map_err(Some)
            })
            .await;
        match kept {
            Ok(map) => {
                self.map_kept();
                Ok(Some(map))
            }
            Err(None) => Ok(None),
            Err(Some(e)) => Err(e),
        }
    }

    /// The length buckets scoring `column` reads besides the postings,
    /// fetched in the same wave as them, so a cold superfile's query does not
    /// issue them one after another. A no-op once read.
    pub(crate) async fn prewarm_scoring(&self, column: &str) -> Result<(), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        // Not the doc-id map: a ranked search translates only its top hits,
        // reading the map pages they fall in ([`Self::hits_to_rows_async`]).
        self.ensure_norms(column_id).await
    }

    /// One read of the whole doc-id map, kept with `reservation` paying for its bytes.
    async fn read_whole_doc_map(&self, reservation: HeapReservation) -> Result<DocMap, FtsError> {
        let region = self.map_region();
        let bytes = self
            .source
            .range_async(doc_map_span(region, self.verify_crc))
            .await
            .map_err(|e| FtsError::RangeFetch {
                what: "fts/doc-map",
                source: e,
            })?;
        self.doc_map_from(bytes, reservation)
    }

    /// The map as this reader keeps it, from `bytes` read at [`doc_map_span`]: a slice of an
    /// in-memory blob (no heap, so `reservation` goes back), or a heap copy holding `reservation`.
    fn doc_map_from(&self, bytes: Bytes, reservation: HeapReservation) -> Result<DocMap, FtsError> {
        let body = checked_doc_map_body(self.map_region(), bytes, self.verify_crc)?;
        Ok(if self.keeps_map_on_heap() {
            kept_copy(&body, reservation)
        } else {
            DocMap::permuted(body)
        })
    }

    /// Where the doc-id map's body lies. Only called on a blob that has one.
    pub(super) fn map_region(&self) -> &Range<usize> {
        self.doc_map_region
            .as_ref()
            .expect("a blob in row order never reads its doc-id map")
    }

    /// The whole doc-id map, for a caller off the async path: the kept one, or read through the
    /// source's blocking read and kept, charged to the heap budget even without room. A failed read
    /// is an error: taking blob ids as rows would silently answer with the wrong rows.
    pub(crate) fn doc_map(&self) -> Result<DocMap, FtsError> {
        if let Some(map) = self.doc_map.get() {
            return Ok(map.clone());
        }
        let region = self.map_region();
        let reservation = self.heap_budget.reserve_map(region.len() as u64);
        let bytes = fetch_source_range(
            &self.source,
            doc_map_span(region, self.verify_crc),
            "fts/doc-map",
        )?;
        let map = self.doc_map_from(bytes, reservation)?;
        // A concurrent first read may have set it meanwhile; both are the
        // same map.
        let _ = self.doc_map.set(map.clone());
        self.map_kept();
        Ok(map)
    }

    /// Counts a read of the doc-id map from the source in pages, for the tests that assert how a
    /// translation reads it.
    #[cfg(test)]
    pub(super) fn count_doc_map_read(&self) {
        self.doc_map_reads.fetch_add(1, Ordering::Relaxed);
    }

    /// Page reads of the doc-id map from the source so far, by this reader and its views.
    #[cfg(test)]
    pub(crate) fn doc_map_reads(&self) -> usize {
        self.doc_map_reads.load(Ordering::Relaxed)
    }

    /// This reader with kept doc-id maps charged to `budget` instead of the process's.
    #[cfg(test)]
    pub(crate) fn with_heap_budget(mut self, budget: &'static HeapBudget) -> Self {
        self.heap_budget = budget;
        self
    }

    /// Whether a query has read the doc-id map yet.
    #[cfg(test)]
    pub(crate) fn doc_map_is_read(&self) -> bool {
        self.doc_map.initialized()
    }

    /// Whether `column`'s whole length array has been read into its norms.
    #[cfg(test)]
    pub(crate) fn norms_loaded(&self, column: &str) -> bool {
        self.resolve_column_id(column)
            .is_ok_and(|id| self.columns[id as usize].norms_loaded())
    }

    /// Whether this blob stores its documents under an ordering of its
    /// own rather than in row order.
    pub(crate) fn has_doc_map(&self) -> bool {
        self.doc_map_region.is_some()
    }

    /// Whether a doc-id map this reader keeps is a heap copy charged to its budget: a lazy source
    /// may hand back a window onto a bigger fetch, so its map is copied; an in-memory one is not.
    fn keeps_map_on_heap(&self) -> bool {
        matches!(self.source, Source::Lazy(_))
    }

    /// Bytes of the doc-id map this reader keeps on the heap charged to `budget`: zero when it
    /// keeps none, reads it in place from memory, or charges another budget.
    pub(crate) fn kept_map_bytes(&self, budget: &HeapBudget) -> u64 {
        match self.doc_map.get() {
            Some(DocMap::Permuted(region))
                if self.keeps_map_on_heap() && ptr::eq(self.heap_budget, budget) =>
            {
                region.len() as u64
            }
            _ => 0,
        }
    }

    /// Bytes of doc-id map pages this reader keeps, reserved against `budget`. For a file in the
    /// disk cache, [`HeapBudget::release_over_budget`] frees them by letting go of the file, like
    /// other cached bytes; any other reader's pages go when it keeps the whole map or drops.
    pub(crate) fn kept_page_bytes(&self, budget: &HeapBudget) -> u64 {
        match ptr::eq(self.heap_budget, budget) {
            true => self.kept_pages.held_bytes() as u64,
            false => 0,
        }
    }

    pub fn n_docs(&self) -> u32 {
        self.n_docs
    }

    pub fn n_terms(&self) -> u32 {
        self.n_terms_total
    }

    /// FTS column names in declaration order.
    pub fn fts_columns(&self) -> impl Iterator<Item = &str> {
        self.columns.iter().map(|c| c.name.as_str())
    }

    pub fn fts_columns_config(&self) -> impl Iterator<Item = &ColumnMeta> {
        self.columns.iter()
    }

    /// This superfile's document-length totals for `column`, read from its
    /// length array (now, if no query has). `None` if `column` is not an FTS
    /// column here. The commit path records these on the manifest so
    /// table-wide statistics are a fold over the summaries rather than a
    /// fan-out that reopens every superfile, so an array that cannot be read
    /// is an error, not a column with no tokens: a zero recorded there would
    /// skew every query's statistics for as long as the superfile lives.
    pub fn column_length_stats(&self, column: &str) -> Result<Option<ColumnLengthStats>, FtsError> {
        let Ok(id) = self.resolve_column_id(column) else {
            return Ok(None);
        };
        self.columns[id as usize].try_length_stats().map(Some)
    }

    /// The average document length `column` was built at, which its stored
    /// bounds assume; `None` when the index has no such column.
    pub(crate) fn column_baked_avgdl(&self, column: &str) -> Option<f32> {
        let id = self.resolve_column_id(column).ok()?;
        Some(self.columns[id as usize].baked_avgdl)
    }

    /// The parameters `column` declares: what its bounds, and the heads a
    /// term index takes from it, are scored at.
    pub(crate) fn column_params(&self, column: &str) -> Option<bm25::Bm25Params> {
        let id = self.resolve_column_id(column).ok()?;
        Some(self.columns[id as usize].declared_params)
    }

    test_visible! {
    /// A column's stored per-document lengths, one per local doc id: the
    /// array the norm table is quantized from, as the build wrote it
    /// (saturated at the format's stored maximum). A benchmark oracle
    /// compares it against its own tokenization of the rows it believes a
    /// superfile holds, which pins the row-to-superfile mapping exactly
    /// rather than assuming it from ingest order. Errors if `column` is not
    /// a registered FTS column.
    fn column_doc_lengths(&self, column: &str) -> Result<Vec<u32>, FtsError> {
        let id = self.resolve_column_id(column)?;
        self.read_doc_lengths(id)
    }
    }

    /// Tokenizer configured for `column`, for tokenizing query text so
    /// it matches how the column was indexed. Errors if `column` is not
    /// a registered FTS column.
    pub fn column_tokenizer(&self, column: &str) -> Result<Arc<dyn Tokenizer>, FtsError> {
        let id = self.resolve_column_id(column)?;
        Ok(Arc::clone(&self.columns[id as usize].tokenizer))
    }

    /// This file's dictionary, from `dict` if a step kept it, else read and offered to `dict`. Only
    /// a downloaded dictionary is kept; the flag says whether this call read it.
    pub(crate) async fn query_dict(&self, dict: &QueryDict) -> Result<(Bytes, bool), FtsError> {
        if let Some((bytes, reader)) = dict.kept() {
            debug_assert_eq!(
                reader,
                self.identity(),
                "a `QueryDict` kept another file's dictionary"
            );
            // Another file's copy is never used: this reader reads its own.
            if reader == self.identity() {
                return Ok((bytes, false));
            }
        }
        let downloads = dict.keeps() && !self.dict_is_local();
        let bytes = self.dict_bytes_async().await?;
        self.debug_assert_own_dict(&bytes);
        if downloads {
            dict.keep(&bytes, self.identity());
        }
        Ok((bytes, true))
    }

    /// Whether a step of a query reading through `dict` takes the whole
    /// term dictionary rather than the blocks its terms fall in: when it is
    /// local, `dict` holds it, or `dict` would keep it for the query's later
    /// steps (which would read it whole after the blocks). Otherwise each
    /// step that needs it whole downloads it again, and a few blocks cost
    /// less.
    pub(super) fn reads_dict_whole(&self, dict: &QueryDict) -> bool {
        self.dict_is_local()
            || dict.held_by(self.identity()).is_some()
            || dict.would_keep(self.dict_range.len())
    }

    /// Whether the whole term dictionary can be read without a download:
    /// in memory, mapped, or held by a cache.
    pub(super) fn dict_is_local(&self) -> bool {
        match &self.source {
            Source::InMemory(_) => true,
            Source::Lazy(source) => {
                source.is_local(self.dict_range.start as u64, self.dict_range.len() as u64)
            }
        }
    }

    /// The same for every clone of this reader and different for any other: what a kept
    /// dictionary is checked against, so a `QueryDict` is never shared across files.
    pub(super) fn identity(&self) -> usize {
        Arc::as_ptr(&self.block_tables).addr()
    }

    pub(crate) fn dict_bytes(&self) -> Result<Bytes, FtsError> {
        fetch_source_range(&self.source, self.dict_range.clone(), "fts/dict")
    }

    /// Most postings the term at `value` holds: exact for a long term,
    /// read from its header, and the form's limit for a short one.
    pub(crate) fn term_postings_at_most(&self, value: DictEntry) -> Result<u32, FtsError> {
        match value {
            DictEntry::Pfor { short: true, .. } => Ok(SHORT_MAX_DF as u32),
            exact => self.entry_df(exact),
        }
    }

    /// How many documents the term at `value` holds, without decoding a
    /// posting: an inline term has one, a short term's body leads with its
    /// count, and a long term's header states it.
    pub(crate) fn entry_df(&self, value: DictEntry) -> Result<u32, FtsError> {
        match value {
            DictEntry::Inline { .. } => Ok(1),
            DictEntry::Pfor {
                metadata_offset,
                postings_length,
                short: true,
            } => self
                .term_bytes_sync(metadata_offset, postings_length)
                .and_then(|body| short_df(body.as_ref()).ok_or_else(short_body_malformed)),
            DictEntry::Pfor {
                metadata_offset, ..
            } => {
                let start =
                    self.postings_range.start + metadata_offset as usize + term_meta::DF_OFF;
                let df =
                    fetch_source_range(&self.source, start..start + U32_BYTES, "fts/merge df")?;
                Ok(read_u32_le(&df))
            }
        }
    }

    /// Open the term dictionary over fetched bytes, mapping a parse
    /// failure to the reader's malformed-blob error.
    pub(super) fn open_dict(dict_bytes: &[u8]) -> Result<TermBlocks<'_>, FtsError> {
        TermBlocks::open(dict_bytes).map_err(|e| {
            FtsError::Read(ReadError::Malformed(format!(
                "term dictionary parse failed: {e}"
            )))
        })
    }

    /// Build `column_id`'s norms from its length array if a scoring path has
    /// not already, fetching the array on the caller's runtime (no sync
    /// bridge). Every scoring entry point calls this before building
    /// cursors; the synchronous fallback inside [`ColumnMeta::norms`] then
    /// never has to read on a lazy source. A match-only query skips it, and
    /// never touches the array at all.
    ///
    /// One read per column at a time: a caller arriving while another's read is in flight waits
    /// for it and finds the norms built. A failed read builds nothing: the callers that waited on
    /// it fail with it rather than each read again in turn, which against a store that keeps
    /// failing would hold the last of them for one failing read per caller before it. A caller
    /// arriving after the failure reads again.
    pub(super) async fn ensure_norms(&self, column_id: u32) -> Result<(), FtsError> {
        let col = &self.columns[column_id as usize];
        if col.norms_loaded() {
            return Ok(());
        }
        let gate = &self.norms_reads[column_id as usize];
        let failed_before = gate.failures.load(Ordering::SeqCst);
        let _reading = gate.lock.lock().await;
        if col.norms_loaded() {
            return Ok(());
        }
        if gate.failures.load(Ordering::SeqCst) != failed_before {
            let failed = gate.last_error.lock().expect("norms error lock");
            return Err(failed.as_ref().map_or_else(
                || {
                    FtsError::Read(ReadError::Malformed(
                        "a length array read failed".to_owned(),
                    ))
                },
                norms_failure_again,
            ));
        }
        // The array plus its CRC, checked when verification is on. The
        // range is the open path's, bounded against the blob there; a source
        // that answers short errors (`ShortRead`) rather than handing up a
        // truncated buffer, so the slice below is within what came back.
        let read = async {
            let array = self
                .source
                .range_async(col.norms_fetch_range())
                .await
                .map_err(|e| FtsError::RangeFetch {
                    what: LENGTH_ARRAY,
                    source: e,
                })?;
            col.install_fetched_norms(&array)
        };
        if let Err(error) = read.await {
            *gate.last_error.lock().expect("norms error lock") = Some(norms_failure_again(&error));
            gate.failures.fetch_add(1, Ordering::SeqCst);
            return Err(error);
        }
        self.loads.loaded();
        Ok(())
    }

    /// The length buckets of `docs` (sorted, distinct) alone, read as a few
    /// small ranges instead of the column's whole array. `None` when the
    /// norms are already in memory, there are too many documents, or the
    /// column cannot be read that way; the caller then loads the norms.
    pub(super) async fn few_norms(
        &self,
        column_id: u32,
        docs: &[u32],
    ) -> Result<Option<FewNorms>, FtsError> {
        let col = &self.columns[column_id as usize];
        if col.norms_loaded() || docs.is_empty() || docs.len() > FEW_NORMS_MAX_DOCS {
            return Ok(None);
        }
        let Some(buckets) = col.bucket_bytes() else {
            return Ok(None);
        };
        Ok(self
            .read_buckets(col, buckets, docs, usize::MAX)
            .await?
            .map(|pairs| col.few_norms(pairs)))
    }

    /// The length bucket of each of `docs` in `column_id`, in `docs`' order:
    /// from the norms when they are in memory, else from the stored buckets,
    /// as at most `max_ranges` page reads or else the whole array in one
    /// read; a column without stored buckets loads its norms.
    pub(super) async fn doc_buckets(
        &self,
        column_id: u32,
        docs: &[u32],
        max_ranges: usize,
    ) -> Result<Vec<u8>, FtsError> {
        // Ids come from postings: a corrupt one past the documents is an
        // error, not an index past the norms.
        self.check_ids_in_map(docs.iter().map(|&d| FtsDocId::new(d)))?;
        let col = &self.columns[column_id as usize];
        if !col.norms_loaded()
            && let Some(buckets) = col.bucket_bytes()
        {
            let mut sorted = docs.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            let pairs = match self
                .read_buckets(col, buckets.clone(), &sorted, max_ranges)
                .await?
            {
                Some(pairs) => pairs,
                None => {
                    let all = self.source.range_async(buckets).await.map_err(|e| {
                        FtsError::RangeFetch {
                            what: LENGTH_ARRAY,
                            source: e,
                        }
                    })?;
                    let mut pairs = Vec::with_capacity(sorted.len());
                    for &doc in &sorted {
                        let Some(&bucket) = all.get(doc as usize) else {
                            return Err(FtsError::Read(ReadError::Malformed(format!(
                                "doc {doc} past the bucket array of column '{}'",
                                col.name
                            ))));
                        };
                        pairs.push((doc, bucket));
                    }
                    pairs
                }
            };
            return Ok(docs
                .iter()
                .map(|d| {
                    let at = pairs
                        .binary_search_by_key(d, |&(doc, _)| doc)
                        .expect("every document was read");
                    pairs[at].1
                })
                .collect());
        }
        self.ensure_norms(column_id).await?;
        let base = col.base_norms.get().expect("the norms were just loaded");
        docs.iter()
            .map(|&doc| {
                base.dl_norm_k1.bucket(doc).ok_or_else(|| {
                    FtsError::Read(ReadError::Malformed(format!(
                        "doc {doc} past the loaded norms of column '{}'",
                        col.name
                    )))
                })
            })
            .collect()
    }

    /// The stored buckets of `docs` (sorted, distinct), documents a page or
    /// less apart read together; `None` when that takes more than
    /// `max_ranges` reads.
    async fn read_buckets(
        &self,
        col: &ColumnMeta,
        buckets: Range<usize>,
        docs: &[u32],
        max_ranges: usize,
    ) -> Result<Option<Vec<(u32, u8)>>, FtsError> {
        let reads = doc_bucket_reads(col, &buckets, docs)?;
        let Some(ranges) = joined_reads(&reads, FEW_NORMS_GAP_BYTES, max_ranges) else {
            return Ok(None);
        };
        let fetched = self.fetch_bucket_ranges(&ranges).await?;
        buckets_in(&buckets, docs, &ranges, &fetched).map(Some)
    }

    /// [`Self::read_buckets`] joining reads further apart (see
    /// [`joined_reads_within`]); `None` when they would take more than
    /// `max_ranges` reads or span more than `max_bytes`.
    pub(super) async fn read_buckets_within(
        &self,
        col: &ColumnMeta,
        buckets: Range<usize>,
        docs: &[u32],
        max_ranges: usize,
        max_bytes: usize,
    ) -> Result<Option<Vec<(u32, u8)>>, FtsError> {
        let reads = doc_bucket_reads(col, &buckets, docs)?;
        let Some(ranges) = joined_reads_within(&reads, FEW_NORMS_GAP_BYTES, max_ranges, max_bytes)
        else {
            return Ok(None);
        };
        let fetched = self.fetch_bucket_ranges(&ranges).await?;
        buckets_in(&buckets, docs, &ranges, &fetched).map(Some)
    }

    /// `ranges` of the blob's bucket arrays, each its own request.
    pub(super) async fn fetch_bucket_ranges(
        &self,
        ranges: &[Range<usize>],
    ) -> Result<Vec<Bytes>, FtsError> {
        try_join_all(ranges.iter().map(|r| self.source.range_async(r.clone())))
            .await
            .map_err(|e| FtsError::RangeFetch {
                what: LENGTH_ARRAY,
                source: e,
            })
    }

    /// Norms over this column's buckets in which each of `pairs` (`(doc,
    /// bucket)`) keeps its own bucket and every other document reads the
    /// longest one. One byte per document, megabytes on a large superfile,
    /// stored reversed in fresh anonymous memory: its zero pages already
    /// read the longest length, and only the pages holding a read document
    /// are written. An allocator's zeroed block would be filled first.
    /// `None` when the memory cannot be mapped.
    pub(super) fn longest_but(
        &self,
        col: &ColumnMeta,
        stored: &StoredNorms,
        pairs: impl IntoIterator<Item = (u32, u8)>,
    ) -> Option<ColumnNorms> {
        let mut table = memmap2::MmapMut::map_anon(self.n_docs as usize).ok()?;
        for (doc, bucket) in pairs {
            table[doc as usize] = u8::MAX - bucket;
        }
        let table = table.make_read_only().ok()?;
        Some(ColumnNorms::from_reversed(
            Bytes::from_owner(table),
            stored,
            col.declared_params,
            col.baked_avgdl,
        ))
    }

    /// Norms for one query in this superfile built from its candidates'
    /// length buckets alone. A candidate is a document whose score, bounded
    /// from its postings at the shortest length it can have, reaches
    /// `floor`; it keeps its stored bucket. Every other document reads the
    /// longest bucket, where it scores no higher than at its own length and
    /// so stays under `floor` either way. `bare` pairs each bare term with
    /// its count in the query. `None` when the norms are already in memory,
    /// the column cannot be read that way, a term has no table idf, or the
    /// candidates take too many reads. The postings fetch and bucket reads
    /// stay on the calling runtime; the walk over the postings runs on
    /// `pool` (rayon's global pool when `None`) behind a oneshot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn candidate_norms(
        &self,
        column: &str,
        bare: &[(&str, u32)],
        phrases: &[&[String]],
        idf: &GlobalTermIdf,
        scoring: &ScoringView<'_>,
        floor: f32,
        prefetched: Option<&FetchedTermMemo>,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<ColumnNorms>, FtsError> {
        if !floor.is_finite() {
            return Ok(None);
        }
        let column_id = self.resolve_column_id(column)?;
        let col = &self.columns[column_id as usize];
        if col.norms_loaded() {
            return Ok(None);
        }
        let (Some(buckets), Some(stored)) = (col.bucket_bytes(), col.stored_norms.as_deref())
        else {
            return Ok(None);
        };
        // The query's distinct terms, each bare one weighted as the kernel
        // weights it (its idf times its count), phrase members at zero.
        let mut terms: Vec<&str> = Vec::new();
        let mut weights: Vec<f32> = Vec::new();
        let mut slots: FxHashMap<&str, usize> = FxHashMap::default();
        fn slot<'t>(
            t: &'t str,
            slots: &mut FxHashMap<&'t str, usize>,
            terms: &mut Vec<&'t str>,
            weights: &mut Vec<f32>,
        ) -> usize {
            *slots.entry(t).or_insert_with(|| {
                terms.push(t);
                weights.push(0.0);
                terms.len() - 1
            })
        }
        for &(term, count) in bare {
            let Some(&w) = idf.get(term) else {
                return Ok(None);
            };
            let at = slot(term, &mut slots, &mut terms, &mut weights);
            weights[at] += w * count as f32;
        }
        let mut phrase_parts: Vec<(Vec<usize>, f32)> = Vec::with_capacity(phrases.len());
        for phrase in phrases {
            let mut members = Vec::new();
            let mut weight = 0.0f32;
            for term in phrase.iter() {
                let Some(&w) = idf.get(term.as_str()) else {
                    return Ok(None);
                };
                weight += w;
                let at = slot(term, &mut slots, &mut terms, &mut weights);
                if !members.contains(&at) {
                    members.push(at);
                }
            }
            phrase_parts.push((members, weight));
        }
        if terms.is_empty() {
            return Ok(None);
        }
        let (params, avgdl) = scoring.target(col);
        let lut = build_lut(avgdl, params);
        let mut built = self
            .build_term_cursors_opt(
                column_id,
                &terms,
                QueryIdf::ThisFile,
                CursorUse::Match,
                None,
                prefetched,
                TermLookup::Read,
                false,
            )
            .await?;
        // Only the terms this superfile holds take part: a prefix query asks
        // about hundreds of expansions, of which one superfile holds a few. A
        // phrase missing a word here cannot match here.
        let held: Vec<usize> = (0..terms.len()).filter(|&t| built[t].is_some()).collect();
        if held.is_empty() {
            return Ok(None);
        }
        let mut at = vec![usize::MAX; terms.len()];
        for (i, &t) in held.iter().enumerate() {
            at[t] = i;
        }
        let cursors: Vec<TermCursor> = held
            .iter()
            .map(|&t| built[t].take().expect("a held term has a cursor"))
            .collect();
        let weights: Vec<f32> = held.iter().map(|&t| weights[t]).collect();
        let phrase_parts: Vec<(Vec<usize>, f32)> = phrase_parts
            .into_iter()
            .filter_map(|(members, w)| {
                let members = members
                    .iter()
                    .map(|&t| (at[t] != usize::MAX).then_some(at[t]))
                    .collect::<Option<Vec<usize>>>()?;
                Some((members, w))
            })
            .collect();
        if weights.iter().all(|w| *w == 0.0) && phrase_parts.is_empty() {
            return Ok(None);
        }
        let docs = run_on_pool_unless_blocking(pool, "candidate norms", move || {
            candidate_docs(cursors, &weights, &phrase_parts, &lut, floor)
        })
        .await
        .map_err(|_| FtsError::TaskDropped("candidate norms"))?;
        let Some(docs) = docs else {
            return Ok(None);
        };
        let Some(pairs) = self
            .read_buckets(col, buckets, &docs, CANDIDATE_MAX_RANGES)
            .await?
        else {
            return Ok(None);
        };
        Ok(self.longest_but(col, stored, pairs))
    }

    /// Async term-dictionary fetch for the query path. Resolves
    /// zero-copy for in-memory / warm sources; for a cold `Lazy`
    /// source it `await`s the object-store range on the caller's
    /// runtime (no sync bridge).
    pub(crate) async fn dict_bytes_async(&self) -> Result<Bytes, FtsError> {
        self.fetch_kept(slice::from_ref(&self.dict_range), "fts/dict", false)
            .await?
            .pop()
            .ok_or_else(|| FtsError::Read(ReadError::Malformed("fts/dict read".into())))
    }

    /// Fetch the complete byte range of each requested term — metadata
    /// header + skip table + encoded posting blocks, or a short-form
    /// body — in parallel, coalescing adjacent ranges. `terms` are
    /// `(metadata_offset, postings_length)` pairs from the dictionary
    /// (`DictEntry::Pfor`); the
    /// returned `Bytes` for term `i` starts at that term's metadata
    /// header (offset 0) and runs to the end of its last block, so a
    /// `TermCursor` can index it directly.
    ///
    /// This is the FTS analog of the vector reader's per-probed-cluster
    /// `Source::get_ranges_parallel` fan-out: a query only ever pulls
    /// the bytes of the terms it actually scores, never the whole
    /// postings region. On an in-memory source every range resolves as
    /// a zero-copy slice; on a lazy (object-store) source the cold
    /// ranges are coalesced under one async bridge and returned in
    /// input order.
    ///
    /// The metadata header remains in the returned bytes for validation
    /// and cursor construction.
    pub(super) async fn fetch_term_postings(
        &self,
        terms: &[(usize, usize)],
    ) -> Result<Vec<Bytes>, FtsError> {
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let base = self.postings_range.start;
        let region_len = self.postings_range.len();

        let mut ranges: Vec<Range<usize>> = Vec::with_capacity(terms.len());
        for &(m, postings_length) in terms {
            if postings_length == 0 || m + postings_length > region_len {
                return Err(FtsError::Read(ReadError::Malformed(
                    "term postings range runs past postings region".into(),
                )));
            }
            ranges.push(base + m..base + m + postings_length);
        }
        self.fetch_coalesced(&ranges, "fts/postings term body")
            .await
    }

    /// Keep the postings and positions this reader fetches in `kept` from now on, and serve them
    /// from there. The first call wins: a reader belongs to one table.
    pub(crate) fn keep_ranges_in(&self, kept: KeptRangesHandle) {
        let _ = self.kept_ranges.set(kept);
    }

    /// Fetch `ranges` of the blob in input order, nearby ones sharing a
    /// request under the same gap and overfetch limits as a term's
    /// postings: a probe's covering blocks and position groups are many
    /// small ranges of one term, which one request serves at little extra.
    pub(super) async fn fetch_coalesced(
        &self,
        ranges: &[Range<usize>],
        what: &'static str,
    ) -> Result<Vec<Bytes>, FtsError> {
        self.fetch_kept(ranges, what, true).await
    }

    /// Fetch `ranges` of the blob in input order, serving each from the table's kept ranges when
    /// it is kept there and keeping each one fetched. With `coalesce`, nearby ranges still to
    /// fetch share a request (see [`Self::fetch_coalesced`]); without, each is its own.
    pub(super) async fn fetch_kept(
        &self,
        ranges: &[Range<usize>],
        what: &'static str,
        coalesce: bool,
    ) -> Result<Vec<Bytes>, FtsError> {
        let kept = self.kept_ranges.get();
        // A range the source already holds (an open batch the manifest carried) is served from
        // it and not kept again: keeping it would save no request and charge its bytes twice.
        let held = match kept {
            Some(kept) => kept.get_all(ranges),
            None => vec![None; ranges.len()],
        };
        let mut out: Vec<Option<Bytes>> = held
            .into_iter()
            .zip(ranges)
            .map(|(held, range)| held.or_else(|| self.source.try_get_range_sync(range.clone())))
            .collect();
        let missing: Vec<usize> = (0..ranges.len()).filter(|&at| out[at].is_none()).collect();
        if missing.is_empty() {
            return Ok(out.into_iter().flatten().collect());
        }
        let wanted: Vec<Range<usize>> = missing.iter().map(|&at| ranges[at].clone()).collect();
        let fetched = if coalesce {
            let plan = RangeCoalescePlan::new(
                &wanted,
                TERM_RANGE_COALESCE_MAX_GAP,
                TERM_RANGE_COALESCE_MAX_OVERFETCH,
            );
            debug!(
                what,
                ranges = wanted.len(),
                kept = ranges.len() - wanted.len(),
                requests = plan.fetch_ranges().len(),
                "coalesced fetch"
            );
            let fetched = self
                .source
                .get_ranges_parallel_async(plan.fetch_ranges())
                .await
                .map_err(|e| FtsError::RangeFetch { what, source: e })?;
            plan.restore(&fetched)
        } else {
            self.source
                .get_ranges_parallel_async(&wanted)
                .await
                .map_err(|e| FtsError::RangeFetch { what, source: e })?
        };
        if let Some(kept) = kept {
            kept.insert_all(
                missing
                    .iter()
                    .zip(&fetched)
                    .map(|(&at, bytes)| (&ranges[at], &bytes[..])),
            );
        }
        for (&at, bytes) in missing.iter().zip(fetched) {
            out[at] = Some(bytes);
        }
        Ok(out.into_iter().flatten().collect())
    }

    /// Fetch each requested term's position-run bytes from the
    /// positions region — the phrase sibling of
    /// [`fetch_term_postings`](Self::fetch_term_postings): one range
    /// per term, fanned out in parallel, never the whole region.
    /// `terms` pairs are `(positions_offset, positions_length)` from
    /// the terms' metadata; zero-length entries (inline terms) yield
    /// empty buffers without touching the source.
    pub(super) async fn fetch_term_positions(
        &self,
        terms: &[(u64, u32)],
    ) -> Result<Vec<Bytes>, FtsError> {
        if terms.iter().all(|&(_, len)| len == 0) {
            return Ok(vec![Bytes::new(); terms.len()]);
        }
        let region = &self.positions_range;
        let base = region.start;
        let region_len = region.len();
        let mut ranges: Vec<Range<usize>> = Vec::with_capacity(terms.len());
        for &(off, len) in terms {
            let off = off as usize;
            let len = len as usize;
            if off.checked_add(len).is_none_or(|end| end > region_len) {
                return Err(FtsError::Read(ReadError::Malformed(
                    "term positions range runs past positions region".into(),
                )));
            }
            ranges.push(base + off..base + off + len);
        }
        self.fetch_kept(&ranges, "fts/positions term", false).await
    }

    /// Read `terms`' positions (`(positions_offset, positions_length)` pairs, as their headers
    /// record them) into the table's kept ranges, for a phrase that will read them: it then
    /// finds them read. Nothing when the table keeps no ranges for this reader, as nothing would
    /// keep them; a failed read is left to the phrase, which reads them again and reports.
    /// A run the ranges would not keep is left to the phrase: read ahead, it would be read twice.
    pub(crate) async fn read_positions_ahead(&self, terms: &[(u64, u32)]) {
        let Some(kept) = self.kept_ranges.get() else {
            return;
        };
        let terms: Vec<(u64, u32)> = terms
            .iter()
            .copied()
            .filter(|&(_, len)| kept.would_keep(len as usize))
            .collect();
        if terms.is_empty() {
            return;
        }
        if let Err(error) = self.fetch_term_positions(&terms).await {
            debug!(%error, "a phrase's positions were not read ahead of it");
        }
    }

    /// Build one [`AnyCursor`] per requested atom, preserving input
    /// order: first the `terms`, then the `phrases`. An atom whose
    /// term (or any phrase member) is absent from the column yields
    /// `None` — the caller applies polarity semantics (a missing must
    /// empties the result; a missing should or negative is dropped).
    ///
    /// Multi-token phrases require the column to be positional;
    /// otherwise [`FtsError::PositionsUnavailable`].
    /// The second element counts the term-dictionary ranges the builds
    /// requested (one per `build_term_cursors` call the memo does not cover,
    /// plus one per inline phrase member's position recovery) — real
    /// byte-source ranges on every query, tallied by the caller into the
    /// planned count.
    pub(super) async fn build_atom_cursors(
        &self,
        column_id: u32,
        terms: &[&str],
        phrases: &[Phrase<String>],
        idf: QueryIdf<'_>,
        prefetched: Option<&FetchedTermMemo>,
        purpose: CursorUse,
        pool: Option<&ThreadPool>,
    ) -> Result<(Vec<Option<AnyCursor>>, u64), FtsError> {
        let col_meta = &self.columns[column_id as usize];
        // A scored walk needs the norms before any cursor is built; an
        // unranked match does not, and must not read the length array.
        if purpose.scores() {
            self.ensure_norms(column_id).await?;
        }
        if !phrases.is_empty() && !col_meta.positions {
            return Err(FtsError::PositionsUnavailable {
                column: col_meta.name.clone(),
            });
        }
        let mut dict_ranges = 0u64;
        let mut out: Vec<Option<AnyCursor>> = Vec::with_capacity(terms.len() + phrases.len());
        // All bare terms in one dictionary open + one parallel postings fan-out
        // (arity-preserving: each term maps to its own slot, `None` when
        // absent), rather than a serial per-term build that re-fetched the
        // dictionary and issued a separate range wave for each. One planned
        // dictionary range for the whole batch.
        if !terms.is_empty() {
            let term_cursors = self
                .build_term_cursors_opt(
                    column_id,
                    terms,
                    idf,
                    purpose,
                    None,
                    prefetched,
                    TermLookup::Read,
                    false,
                )
                .await?;
            dict_ranges += super::count::dictionary_fetches(terms, prefetched);
            for cursor in term_cursors {
                out.push(cursor.map(AnyCursor::Term));
            }
        }
        for phrase in phrases {
            let (member_refs, member_at) = distinct_members(phrase);
            // A phrase's score is Σ member idf (see `PhraseCursor::new`), so
            // globalizing the members' idf globalizes the phrase — the
            // per-member rescale ratio cancels out of the phrase's tf/length
            // bound. Build members with the same `idf` as bare terms.
            let cursors = self
                .build_term_cursors(column_id, &member_refs, idf, purpose, None, prefetched)
                .await?;
            dict_ranges += super::count::dictionary_fetches(&member_refs, prefetched);
            if cursors.len() != member_refs.len() {
                // A member is absent — the phrase can never match.
                out.push(None);
                continue;
            }
            // Positional extras per member, kept off the term cursors
            // (whose footprint the term-only kernels depend on): PFOR
            // members re-parse their metadata header from their own
            // bytes; an inline (df=1) member recovers its single
            // position from the dictionary entry the tf-reinterpretation
            // dropped during cursor build.
            let mut positional: Vec<(Option<TermMeta>, Option<u32>)> =
                Vec::with_capacity(cursors.len());
            // Short-form members' inline groups, by member index.
            let mut inline_groups: Vec<(usize, Bytes)> = Vec::new();
            for (cursor, term) in cursors.iter().zip(&member_refs) {
                match (cursor.predecoded, cursor.bytes.is_empty()) {
                    (false, _) => {
                        // This is the phrase member's own term_meta — the
                        // one `decode_current_positions` uses.
                        let term_meta = TermMeta::parse(cursor.bytes.as_ref(), 0, true)?;
                        positional.push((Some(term_meta), None));
                    }
                    (true, false) => {
                        // Short-form member: its position group is inline
                        // in the body, after the postings. Re-decode for
                        // where it starts; the slice becomes the member's
                        // positions bytes.
                        let mut d = [0u32; BLOCK_LEN];
                        let mut t = [0u32; BLOCK_LEN];
                        let decoded = decode_short(cursor.bytes.as_ref(), true, &mut d, &mut t)
                            .ok_or_else(short_body_malformed)?;
                        inline_groups.push((
                            positional.len(),
                            cursor
                                .bytes
                                .slice(decoded.positions_at.expect("positional short body")..),
                        ));
                        positional.push((Some(TermMeta::for_short(decoded.n as u64)), None));
                    }
                    (true, true) => {
                        dict_ranges += 1;
                        let dict_bytes = self.dict_bytes_async().await?;
                        let dict = Self::open_dict(&dict_bytes)?;
                        let key = make_key(&col_meta.name, term);
                        // The cursor may come from the term index, so the
                        // dictionary disagreeing with it is a read error.
                        let position = match dict.lookup(&key) {
                            Some(DictEntry::Inline { tf: slot, .. }) => slot,
                            _ => {
                                return Err(FtsError::Read(ReadError::Malformed(format!(
                                    "phrase member {term:?} is not inline in the dictionary"
                                ))));
                            }
                        };
                        positional.push((None, Some(position)));
                    }
                }
            }
            let pos_ranges: Vec<(u64, u32)> = positional
                .iter()
                .map(|(term_meta, _)| {
                    term_meta
                        .map(|tm| (tm.positions_offset, tm.positions_length))
                        .unwrap_or((0, 0))
                })
                .collect();
            let mut positions = self.fetch_term_positions(&pos_ranges).await?;
            for (member, group) in inline_groups {
                positions[member] = group;
            }
            // Building the cursor seeks its first verified match, which can
            // decode many position runs, so it runs on the pool.
            let (offsets, slop) = (phrase.offsets().to_vec(), phrase.slop);
            let cursor = on_pool_or_here(pool, "phrase cursor", move || {
                PhraseCursor::new(cursors, positions, positional, member_at, offsets, slop)
            })
            .await??;
            out.push(Some(AnyCursor::Phrase(cursor)));
        }
        Ok((out, dict_ranges))
    }

    /// Walk the term dictionary and collect every term registered under
    /// `column`, in lex order. Used to populate per-superfile FTS
    /// skip-pruning summaries (term-presence bloom + lex term
    /// range) at commit time.
    ///
    /// Returns an empty `Vec` if `column` is not registered as
    /// an FTS column in this superfile. Cost is O(terms in column)
    /// dictionary decodes; intended to be called once per (superfile,
    /// column) at commit time, not on the query hot path.
    pub fn iter_column_terms(&self, column: &str) -> Result<Vec<Vec<u8>>, FtsError> {
        self.iter_terms_with_prefix(column, b"")
    }

    /// Catches a caller handing in a dictionary of the wrong size, such as
    /// another reader's. A same-sized one is not caught.
    pub(super) fn debug_assert_own_dict(&self, dict_bytes: &[u8]) {
        debug_assert_eq!(
            dict_bytes.len(),
            self.dict_range.len(),
            "dictionary bytes are not the size of this reader's"
        );
    }

    /// Stream a column's postings for the FTS compaction merge: for every term
    /// (lex order) and every doc in its posting list (doc_ids ascending),
    /// invoke `emit(term_bytes, local_doc_id, tf, positions)`. Reuses the
    /// query-path [`TermCursor`] block decode for doc_ids/tfs and the
    /// block's position group for positions, so what is streamed is exactly
    /// what a fresh build produced. `positions` is empty for a non-positional
    /// column; otherwise it holds the `tf` token offsets for this `(term, doc)`
    /// (borrowed from a reused buffer — copy it if you need to retain it past
    /// the call). Tombstone filtering is the caller's job — this streams every
    /// stored posting.
    ///
    /// Synchronous: compaction opens its inputs over resident bytes, so every
    /// range resolves without a runtime. `emit` may return an error to abort.
    pub(crate) fn for_each_term_posting(
        &self,
        column_id: u32,
        emit: impl FnMut(&[u8], u32, u32, &[u32]) -> Result<(), FtsError>,
    ) -> Result<(), FtsError> {
        let column_name = &self.columns[column_id as usize].name;
        let dict_bytes = self.dict_bytes()?;
        let dict = Self::open_dict(&dict_bytes)?;

        // Column-scoped dictionary keys are `column_name <KEY_SEPARATOR> term`;
        // `iter_prefix` yields `(key, packed_value)` in lex term order, so we
        // read the posting metadata straight from the value — no re-lookup.
        let column_prefix = make_key(column_name, "");
        let prefix_len = column_prefix.len();

        let entries = dict.iter_prefix(&column_prefix);
        self.for_each_posting_in(
            column_id,
            entries
                .iter()
                .map(|(key, packed)| (&key[prefix_len..], *packed)),
            &mut Vec::new(),
            emit,
        )
    }

    /// Up to `limit` of a column's terms that are `>= from`, in lex order,
    /// each with its dictionary value. Lets a merge walk many inputs'
    /// vocabularies side by side without loading any of them whole.
    /// `dict_bytes` is this reader's [`Self::dict_bytes`], fetched once by
    /// the caller: on a lazy source each fetch is a full-dictionary read.
    pub(crate) fn column_terms_from(
        &self,
        dict_bytes: &[u8],
        column_id: u32,
        from: &[u8],
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, DictEntry)>, FtsError> {
        let dict = Self::open_dict(dict_bytes)?;
        let prefix = make_key(&self.columns[column_id as usize].name, "");
        let mut start = prefix.clone();
        start.extend_from_slice(from);
        let mut out = Vec::with_capacity(limit);
        dict.for_each_from(&prefix, &start, |key, value| {
            out.push((key[prefix.len()..].to_vec(), value));
            out.len() < limit
        });
        Ok(out)
    }

    /// [`Self::for_each_term_posting`] over the given `(term, dictionary
    /// value)` entries instead of the whole column. `positions_buf` is
    /// scratch for the decoded position runs, owned by the caller so it
    /// can be reused across calls.
    pub(crate) fn for_each_posting_in<'t>(
        &self,
        column_id: u32,
        entries: impl Iterator<Item = (&'t [u8], DictEntry)>,
        positions_buf: &mut Vec<u32>,
        mut emit: impl FnMut(&[u8], u32, u32, &[u32]) -> Result<(), FtsError>,
    ) -> Result<(), FtsError> {
        let col_meta = &self.columns[column_id as usize];
        let positional = col_meta.positions;
        let positions_region = &self.positions_range;

        for (term, packed) in entries {
            match packed {
                DictEntry::Inline { doc_id, tf } => {
                    // A positional column only inlines tf == 1 postings; the
                    // slot then carries the term's single position and tf is
                    // implied 1. Non-positional: `tf` is the frequency, no
                    // positions.
                    if positional {
                        emit(term, doc_id, 1, &[tf])?;
                    } else {
                        emit(term, doc_id, tf, &[])?;
                    }
                }
                DictEntry::Pfor {
                    metadata_offset,
                    postings_length,
                    short,
                } => {
                    let term_bytes = self.term_bytes_sync(metadata_offset, postings_length)?;

                    if short {
                        // Short-form term: the whole list is the body; its
                        // positions sit in the region at the trailer's range.
                        let mut d = [0u32; BLOCK_LEN];
                        let mut t = [0u32; BLOCK_LEN];
                        let decoded = decode_short(term_bytes.as_ref(), positional, &mut d, &mut t)
                            .ok_or_else(short_body_malformed)?;
                        // A short body's positions are one group, inline
                        // after its postings.
                        let position_bytes = decoded.positions_at.map(|at| term_bytes.slice(at..));
                        let mut group = GroupIndex::default();
                        if let Some(bytes) = &position_bytes {
                            group
                                .locate(bytes.as_ref(), &mut 0, &t[..decoded.n])
                                .ok_or_else(|| {
                                    FtsError::Read(ReadError::Malformed(
                                        "position group in merge read does not decode".into(),
                                    ))
                                })?;
                        }
                        for i in 0..decoded.n {
                            let positions: &[u32] = match &position_bytes {
                                Some(bytes) => {
                                    positions_buf.clear();
                                    group
                                        .run_positions(bytes.as_ref(), i, t[i], positions_buf)
                                        .ok_or_else(|| {
                                            FtsError::Read(ReadError::Malformed(
                                                "position run overflowing in merge read".into(),
                                            ))
                                        })?;
                                    positions_buf.as_slice()
                                }
                                None => &[],
                            };
                            emit(term, d[i], t[i], positions)?;
                        }
                        continue;
                    }

                    // For a positional column, this term's position groups live
                    // contiguously in the positions region at `positions_offset`,
                    // one group per block in posting order. Read the slice
                    // once and walk it in lockstep with the doc cursor.
                    let position_bytes = if positional {
                        let meta = TermMeta::parse(term_bytes.as_ref(), 0, true)?;
                        let pstart = positions_region.start + meta.positions_offset as usize;
                        let pend = pstart + meta.positions_length as usize;
                        Some(fetch_source_range(
                            &self.source,
                            pstart..pend,
                            "fts/merge positions",
                        )?)
                    } else {
                        None
                    };
                    let mut pos_at = 0usize;

                    // This walk carries postings across into a merge; it
                    // reads doc ids, tfs and positions and never consults
                    // a score bound.
                    let mut cursor = TermCursor::new(
                        term_bytes,
                        col_meta,
                        TermIdf::Absent,
                        1,
                        CursorUse::Match,
                        None,
                    )?;
                    // Each block's runs are one group, decoded whole at the
                    // block's start and sliced per pair.
                    let mut group = GroupIndex::default();
                    while !cursor.is_exhausted() {
                        if let Some(bytes) = &position_bytes {
                            let tfs = &cursor.block_tfs[..cursor.block_n];
                            group
                                .locate(bytes.as_ref(), &mut pos_at, tfs)
                                .ok_or_else(|| {
                                    FtsError::Read(ReadError::Malformed(
                                        "position group in merge read does not decode".into(),
                                    ))
                                })?;
                        }
                        while cursor.pos < cursor.block_n {
                            let doc_id = cursor.block_doc_ids[cursor.pos];
                            let tf = cursor.block_tfs[cursor.pos];
                            let positions: &[u32] = match &position_bytes {
                                Some(bytes) => {
                                    positions_buf.clear();
                                    group
                                        .run_positions(
                                            bytes.as_ref(),
                                            cursor.pos,
                                            tf,
                                            positions_buf,
                                        )
                                        .ok_or_else(|| {
                                            FtsError::Read(ReadError::Malformed(
                                                "position run overflowing in merge read".into(),
                                            ))
                                        })?;
                                    positions_buf.as_slice()
                                }
                                None => &[],
                            };
                            emit(term, doc_id, tf, positions)?;
                            cursor.pos += 1;
                        }
                        cursor.next();
                    }
                }
            }
        }
        Ok(())
    }

    /// Walk a column's postings for the merge's document-order pass, which
    /// needs only which documents carry each term: doc ids are decoded, tfs
    /// and positions are not read. For every term, in lex order,
    /// `on_term(term)` returns what to carry for it, or `None` to skip the
    /// term without reading its postings; `on_doc(&carry, local_doc_id)`
    /// then runs for each of its docs, ascending.
    ///
    /// Synchronous, like [`Self::for_each_term_posting`]: compaction opens
    /// its inputs over resident bytes.
    pub(crate) fn for_each_term_doc<K>(
        &self,
        column_id: u32,
        on_term: impl FnMut(&[u8]) -> Option<K>,
        mut on_doc: impl FnMut(&K, u32),
    ) -> Result<(), FtsError> {
        let col_meta = &self.columns[column_id as usize];
        let mut doc_ids = [0u32; BLOCK_LEN];
        let mut tfs = [0u32; BLOCK_LEN];
        self.for_each_column_entry(column_id, on_term, |carry, packed| {
            match packed {
                DictEntry::Inline { doc_id, .. } => {
                    on_doc(carry, doc_id);
                    Ok(())
                }
                DictEntry::Pfor {
                    metadata_offset,
                    postings_length,
                    short,
                } => self
                    .term_bytes_sync(metadata_offset, postings_length)
                    .and_then(|term_bytes| match short {
                        true => {
                            let decoded = decode_short(
                                term_bytes.as_ref(),
                                col_meta.positions,
                                &mut doc_ids,
                                &mut tfs,
                            )
                            .ok_or_else(short_body_malformed)?;
                            for &doc in &doc_ids[..decoded.n] {
                                on_doc(carry, doc);
                            }
                            Ok(())
                        }
                        // A `Count` cursor decodes a block's doc ids and
                        // skips its tfs.
                        false => {
                            let mut cursor = TermCursor::new(
                                term_bytes,
                                col_meta,
                                TermIdf::Absent,
                                1,
                                CursorUse::Count,
                                None,
                            )?;
                            while !cursor.is_exhausted() {
                                for &doc in &cursor.block_doc_ids[cursor.pos..cursor.block_n] {
                                    on_doc(carry, doc);
                                }
                                cursor.pos = cursor.block_n;
                                cursor.advance_block();
                            }
                            Ok(())
                        }
                    }),
            }
        })
    }

    /// Walk `column_id`'s dictionary in term order and hand each wanted
    /// term's entry to `on_entry`, with the carry `on_term` returned for
    /// it; a term `on_term` answers `None` for is skipped. The first error
    /// ends the walk.
    fn for_each_column_entry<K>(
        &self,
        column_id: u32,
        mut on_term: impl FnMut(&[u8]) -> Option<K>,
        mut on_entry: impl FnMut(&K, DictEntry) -> Result<(), FtsError>,
    ) -> Result<(), FtsError> {
        let col_meta = &self.columns[column_id as usize];
        let dict_bytes = self.dict_bytes()?;
        let dict = Self::open_dict(&dict_bytes)?;
        let prefix = make_key(&col_meta.name, "");
        let mut failed = None;
        dict.for_each_prefix(&prefix, |key, packed| {
            let Some(carry) = on_term(&key[prefix.len()..]) else {
                return true;
            };
            match on_entry(&carry, packed) {
                Ok(()) => true,
                Err(e) => {
                    failed = Some(e);
                    false
                }
            }
        });
        failed.map_or(Ok(()), Err)
    }

    /// Walk `column_id`'s dictionary and hand each term's document count to
    /// `on_df`, read as [`Self::entry_df`] reads it, without decoding a
    /// posting. `on_term(term)` returns a carry for a wanted term or `None`
    /// to skip it, as in [`Self::for_each_term_doc`].
    pub(crate) fn for_each_term_df<K>(
        &self,
        column_id: u32,
        on_term: impl FnMut(&[u8]) -> Option<K>,
        mut on_df: impl FnMut(&K, u32),
    ) -> Result<(), FtsError> {
        self.for_each_column_entry(column_id, on_term, |carry, packed| {
            on_df(carry, self.entry_df(packed)?);
            Ok(())
        })
    }

    /// One PFOR term's bytes, from its metadata header to its end.
    fn term_bytes_sync(
        &self,
        metadata_offset: u64,
        postings_length: u32,
    ) -> Result<Bytes, FtsError> {
        let start = self.postings_range.start + metadata_offset as usize;
        fetch_source_range(
            &self.source,
            start..start + postings_length as usize,
            "fts/merge postings",
        )
    }

    /// Read a column's stored per-doc lengths (token counts), one per
    /// local doc-id in `0..n_docs`. The FTS compaction merge carries these
    /// forward (with the input's doc-id remap) rather than recomputing them
    /// from text. These are the already-clamped values written at build time.
    pub(crate) fn read_doc_lengths(&self, column_id: u32) -> Result<Vec<u32>, FtsError> {
        let n = self.n_docs as usize;
        let range = self.columns[column_id as usize].doc_lengths_range.clone();
        let bytes = fetch_source_range(&self.source, range, "fts/merge doc_lengths")?;
        let region = bytes.as_ref();
        if region.len() < n * format::fts::DOC_LENGTH_BYTES {
            return Err(FtsError::Read(ReadError::Malformed(
                "doc-lengths region shorter than n_docs entries".into(),
            )));
        }
        Ok((0..n).map(|d| read_doc_length(region, d)).collect())
    }

    /// Walk the term dictionary and collect every term registered under
    /// `column` whose bytes begin with `term_prefix`, in lex order.
    ///
    /// Mirrors [`Self::iter_column_terms`] but bounds the walk to a
    /// prefix range instead of the whole column. This is the synchronous,
    /// commit-time form (the writer's term summary reaches it through
    /// `iter_column_terms`); the query path's prefix search expands through
    /// [`Self::terms_with_prefix`], which walks the same dictionary on the
    /// reader pool.
    ///
    /// `term_prefix` is the prefix as it appears in the term dictionary — the
    /// caller is responsible for any tokenizer-level normalization
    /// (e.g. lowercasing). Returns an
    /// empty `Vec` if `column` is not registered or no terms match
    /// the prefix.
    pub fn iter_terms_with_prefix(
        &self,
        column: &str,
        term_prefix: &[u8],
    ) -> Result<Vec<Vec<u8>>, FtsError> {
        if !self.has_column(column) {
            return Ok(Vec::new());
        }
        let dict_bytes = self.dict_bytes()?;
        collect_terms_with_prefix(&dict_bytes, column, term_prefix)
    }

    /// Whether `column` is registered as an FTS column in this superfile.
    pub(super) fn has_column(&self, column: &str) -> bool {
        self.column_id_by_name.contains_key(column)
    }
}

/// Every key of `column`'s dictionary that begins with `term_prefix`, in
/// lex order, with the column key prefix stripped. The CPU half shared by
/// the sync commit-time walk ([`FtsReader::iter_terms_with_prefix`]) and
/// the query path's pooled one (`FtsReader::terms_with_prefix`).
pub(super) fn collect_terms_with_prefix(
    dict_bytes: &[u8],
    column: &str,
    term_prefix: &[u8],
) -> Result<Vec<Vec<u8>>, FtsError> {
    let dict = FtsReader::open_dict(dict_bytes)?;
    Ok(collect_terms_with_prefix_from(&dict, column, term_prefix))
}

/// [`collect_terms_with_prefix`] over a dictionary the caller has already
/// opened, so a caller walking several prefixes opens it once.
pub(super) fn collect_terms_with_prefix_from(
    dict: &TermBlocks<'_>,
    column: &str,
    term_prefix: &[u8],
) -> Vec<Vec<u8>> {
    let mut full_prefix = column.as_bytes().to_vec();
    full_prefix.push(KEY_SEPARATOR);
    let column_prefix_len = full_prefix.len();
    full_prefix.extend_from_slice(term_prefix);
    dict.iter_prefix(&full_prefix)
        .into_iter()
        .map(|(key, _)| key[column_prefix_len..].to_vec())
        .collect()
}

/// One query's built OR cursors for one superfile: the postings fetch
/// and skip-table parse done once, cheaply cloneable per doc-id
/// sub-range. Produced by [`FtsReader::build_or_cursor_set`], consumed
/// by [`FtsReader::search_or_range_prebuilt`].
pub(crate) struct OrCursorSet {
    pub(super) column_id: u32,
    pub(super) cursors: Vec<TermCursor>,
    /// Map page reads the set's slices may have in flight together, one permit a read cap: a
    /// sliced file holds no more than an unsliced one while it reads pages.
    pub(super) page_reads: Semaphore,
}

impl OrCursorSet {
    /// Posting-list bytes this set's cursors index into — see
    /// [`PreparedClauses::postings_bytes`]. Counted once per superfile
    /// even when ranged slices share the set.
    pub(crate) fn postings_bytes(&self) -> u64 {
        term_cursor_bytes(&self.cursors)
    }

    /// Byte-source ranges the set's build requested (one per PFOR term).
    pub(crate) fn planned_ranges(&self) -> u64 {
        term_cursor_ranges(&self.cursors)
    }

    /// The summed document counts of the set's terms: an upper bound on
    /// the rows the union matches.
    pub(crate) fn df_sum(&self) -> u64 {
        self.cursors.iter().map(|c| c.df).sum()
    }
}

/// Merge a `row -> score` map into top-k by descending score, ties
/// broken by ascending row. Used by `search_multi`'s cross-column
/// combiner, where the per-column scores have already been weighted
/// and summed into `scores` — and where each column's hits have
/// already been translated out of the blob's id space, which is why
/// this one heap is keyed by rows rather than blob ids.
pub(super) fn top_k(scores: FxHashMap<RowId, f32>, k: usize) -> Vec<(RowId, f32)> {
    // Iterate in ascending doc_id order so ties resolve deterministically
    // (smaller doc_ids enter the heap first; the strict `score > peek`
    // check below means subsequent equal-score entries don't displace
    // them). Without this, HashMap's hash-order iteration would make the
    // tied result non-deterministic and would disagree with the BMW
    // single-term path (which naturally iterates in doc_id order).
    // pdqsort: doc_ids are unique by construction (HashMap keys).
    let mut sorted: Vec<(RowId, f32)> = scores.into_iter().collect();
    sorted.sort_unstable_by_key(|(d, _)| *d);

    let mut heap: BinaryHeap<TopKEntry<RowId>> =
        BinaryHeap::with_capacity(k.min(sorted.len()).max(1));
    for (row, score) in sorted {
        if heap.len() < k {
            heap.push(TopKEntry(score, row));
        } else if let Some(TopKEntry(top_score, _)) = heap.peek()
            && score > *top_score
        {
            heap.pop();
            heap.push(TopKEntry(score, row));
        }
    }
    drain_top_k_desc(heap)
}

/// The bytes to read for the doc-id map at `region`: its body, and the CRC
/// stored right after it when the reader verifies.
fn doc_map_span(region: &Range<usize>, verify_crc: bool) -> Range<usize> {
    match verify_crc {
        true => region.start..region.end + format::CRC_BYTES,
        false => region.clone(),
    }
}

/// The map's body from `bytes` read at [`doc_map_span`], after checking it is all there and, with
/// `verify_crc`, that it matches its CRC.
fn checked_doc_map_body(
    region: &Range<usize>,
    bytes: Bytes,
    verify_crc: bool,
) -> Result<Bytes, FtsError> {
    if bytes.len() < region.len() {
        return Err(doc_map_short_read("fts doc-map", bytes.len(), region.len()));
    }
    let body = bytes.slice(..region.len());
    if verify_crc {
        let crc = &bytes[region.len()..];
        if crc.len() < format::CRC_BYTES || read_u32_le(crc) != crc32c(&body) {
            return Err(doc_map_crc_mismatch());
        }
    }
    Ok(body)
}

/// A read of `what` (the whole doc-id map, or one run of its pages) that came back with `got` of
/// the `want` bytes asked for.
pub(super) fn doc_map_short_read(what: &str, got: usize, want: usize) -> FtsError {
    FtsError::Read(ReadError::Malformed(format!(
        "{what} read {got} of its {want} bytes"
    )))
}

/// A doc-id map whose bytes don't match its CRC.
pub(super) fn doc_map_crc_mismatch() -> FtsError {
    FtsError::Read(ReadError::ChecksumMismatch {
        section: "fts/doc-map",
        column: String::new(),
    })
}

/// The budget a reader charges kept doc-id maps to: the process's.
#[cfg(not(test))]
fn default_heap_budget() -> &'static HeapBudget {
    HeapBudget::process()
}

/// Under test, one with room and no limit, so a test's translations don't depend on the host's
/// memory; a test of the budget sets its own with [`FtsReader::with_heap_budget`].
#[cfg(test)]
fn default_heap_budget() -> &'static HeapBudget {
    static ROOMY: OnceLock<&'static HeapBudget> = OnceLock::new();
    ROOMY.get_or_init(|| {
        let budget = HeapBudget::with_budget(None);
        budget.set_short_of_memory(false);
        budget
    })
}

/// A lazy reader's map, holding `reservation` until the last copy drops.
fn kept_copy(body: &Bytes, reservation: HeapReservation) -> DocMap {
    DocMap::permuted(kept_bytes(body, reservation))
}

/// A copy of `body` holding `reservation` until the last copy drops. It copies because a lazy
/// source may hand back a window onto a bigger fetch, and keeping the window keeps all of it.
fn kept_bytes(body: &[u8], reservation: HeapReservation) -> Bytes {
    Bytes::from_owner(KeptMap {
        body: body.to_vec(),
        _reservation: reservation,
    })
}

/// Doc-id map pages a reader keeps while it does not keep the whole map, each a copy holding its
/// own heap reservation. Once the whole map is kept, the pages drop and none is kept again.
#[derive(Debug, Default)]
pub(super) struct KeptPages(Mutex<PageCache>);

/// [`KeptPages`]' pages by page number, and whether the whole map is kept, after which none is.
#[derive(Debug, Default)]
struct PageCache {
    pages: HashMap<usize, Bytes>,
    closed: bool,
}

impl KeptPages {
    /// The kept bytes of `pages`, in order, or `None` if any of them is not kept.
    pub(super) fn all(&self, pages: &[usize]) -> Option<Vec<Bytes>> {
        let kept = self.lock();
        pages
            .iter()
            .map(|page| kept.pages.get(page).cloned())
            .collect()
    }

    /// Keeps a copy of each of `pages` not kept yet, reserving its bytes against `budget`. Stops
    /// when the budget has no room, [`DOC_MAP_KEPT_PAGES_MAX`] pages are kept, or the whole map
    /// is. Returns whether it kept any.
    pub(super) fn keep_all(&self, pages: &[(usize, Bytes)], budget: &'static HeapBudget) -> bool {
        let mut kept = self.lock();
        let mut kept_any = false;
        for (page, bytes) in pages {
            if kept.closed || kept.pages.len() >= DOC_MAP_KEPT_PAGES_MAX {
                break;
            }
            if kept.pages.contains_key(page) {
                continue;
            }
            let Some(reservation) = budget.try_reserve_page(bytes.len() as u64) else {
                break;
            };
            kept.pages.insert(*page, kept_bytes(bytes, reservation));
            kept_any = true;
        }
        kept_any
    }

    /// Bytes of the pages kept.
    fn held_bytes(&self) -> usize {
        self.lock().pages.values().map(Bytes::len).sum()
    }

    /// The whole map is kept: drops every page, giving back its reservation, and keeps none after.
    fn close(&self) {
        let mut kept = self.lock();
        kept.pages.clear();
        kept.closed = true;
    }

    /// Pages kept, for the tests.
    #[cfg(test)]
    pub(super) fn page_count(&self) -> usize {
        self.lock().pages.len()
    }

    fn lock(&self) -> MutexGuard<'_, PageCache> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A kept doc-id map's bytes and their heap reservation, given back when it drops.
struct KeptMap {
    body: Vec<u8>,
    _reservation: HeapReservation,
}

impl AsRef<[u8]> for KeptMap {
    fn as_ref(&self) -> &[u8] {
        &self.body
    }
}

pub(super) fn fetch_source_range(
    source: &Source,
    range: Range<usize>,
    what: &'static str,
) -> Result<Bytes, FtsError> {
    source
        .get_range(range)
        .map_err(|e| FtsError::RangeFetch { what, source: e })
}

async fn fetch_lazy_range(
    source: &dyn LazyByteSource,
    range: Range<usize>,
    what: &'static str,
) -> Result<Bytes, FtsError> {
    source
        .range(range.start as u64, range.len() as u64)
        .await
        .map_err(|e| FtsError::RangeFetch { what, source: e })
}

#[inline]
pub(super) fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
pub(super) fn read_u64_le(b: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&b[0..8]);
    u64::from_le_bytes(buf)
}

/// Unranked multi-term OR walk: the union of the cursors' doc ids below
/// `end`, in ascending order. A k-way merge — each step finds the minimum
/// current doc id across the live cursors, hands it to `emit`, and
/// advances every cursor sitting on it (so the next minimum is strictly
/// greater and `emit` is called exactly once per distinct doc). No
/// scoring; the caller wants membership, not rank.
pub(super) fn or_walk_unranked(mut cursors: Vec<TermCursor>, end: u32, mut emit: impl FnMut(u32)) {
    loop {
        let min_doc = cursors
            .iter()
            .filter(|c| !c.is_exhausted())
            .map(TermCursor::current_doc_id)
            .min();
        let Some(min_doc) = min_doc.filter(|&doc| doc < end) else {
            break;
        };
        emit(min_doc);
        for c in cursors.iter_mut() {
            if !c.is_exhausted() && c.current_doc_id() == min_doc {
                c.next();
            }
        }
    }
}

/// [`or_walk_unranked`] through a min-heap of (current doc, cursor): each
/// step pops the smallest current doc, emits it once however many cursors
/// sit on it (equal docs pop consecutively), and advances only the
/// cursor popped. Cost is the union size times the log of the term
/// count, independent of how many terms there are per step.
fn or_walk_heap(mut cursors: Vec<TermCursor>, end: u32, mut emit: impl FnMut(u32)) {
    let mut heap = doc_heap(&cursors, |c| {
        (!c.is_exhausted()).then(|| c.current_doc_id())
    });
    let mut last: Option<u32> = None;
    while let Some(Reverse((doc, i))) = heap.pop() {
        if doc >= end {
            break;
        }
        if last != Some(doc) {
            emit(doc);
            last = Some(doc);
        }
        let c = &mut cursors[i];
        c.next();
        if !c.is_exhausted() {
            heap.push(Reverse((c.current_doc_id(), i)));
        }
    }
}

/// The frontier a heap union walk pops from: a min-heap of `(current doc,
/// index)` over the `walkers` that `current` finds a doc for (the live
/// ones). Shared by the term walk and the phrase-aware atom walk.
pub(super) fn doc_heap<T>(
    walkers: &[T],
    current: impl Fn(&T) -> Option<u32>,
) -> BinaryHeap<Reverse<(u32, usize)>> {
    walkers
        .iter()
        .enumerate()
        .filter_map(|(i, walker)| current(walker).map(|doc| Reverse((doc, i))))
        .collect()
}

/// Whether walking a union of `terms` walkers holding `total_df` postings
/// through a heap takes fewer steps than rescanning every live walker
/// `rescans` times: the heap pays a log-of-term-count step per posting,
/// a rescan the term count. Below [`OR_HEAP_MIN_TERMS`] the rescan is kept
/// outright. Over raw numbers so each walk's boundary is unit-testable
/// without building cursors.
fn heap_beats_rescan(terms: usize, total_df: u64, rescans: u64) -> bool {
    if terms < OR_HEAP_MIN_TERMS {
        return false;
    }
    let terms = terms as u64;
    let heap_steps = total_df.saturating_mul(u64::from(terms.ilog2()) + 1);
    heap_steps < terms.saturating_mul(rescans)
}

/// Whether the per-doc union walks ([`or_merge_unranked`], the atom walk in
/// `Or` mode) should take the heap over `terms` walkers holding `total_df`
/// postings in `doc_space` docs. The rescan runs once per doc of the
/// union, which holds at most every doc and at most every posting. So a
/// sparse union over many terms (an `IN` list of ids) takes the heap, and
/// a dense one, whose average doc holds more than about n / log n of the
/// terms (eight or ten common words in a natural-language query), keeps
/// the rescan, which costs it less than the heap's per-posting steps.
pub(super) fn or_walk_prefers_heap(terms: usize, total_df: u64, doc_space: u64) -> bool {
    heap_beats_rescan(terms, total_df, doc_space.min(total_df))
}

/// The union's doc ids in ascending order, collected into a `Vec`: see
/// [`or_merge_unranked_in`], over the whole doc-id space.
pub(super) fn or_merge_unranked(cursors: Vec<TermCursor>) -> Vec<u32> {
    or_merge_unranked_in(cursors, 0, u32::MAX)
}

/// The union's doc ids in `[start, end)`, ascending: each cursor first
/// skips to `start`, and the walk stops at the first doc at or past
/// `end`. One term's ids are its postings, copied a decoded block at a
/// time ([`single_term_docs`]); several go through the rescan walk
/// ([`or_walk_unranked`]), unless the union is sparse enough over many
/// terms that the heap walk takes fewer steps ([`or_walk_prefers_heap`],
/// [`or_merge_heap`]).
pub(super) fn or_merge_unranked_in(mut cursors: Vec<TermCursor>, start: u32, end: u32) -> Vec<u32> {
    if start > 0 {
        for cursor in &mut cursors {
            cursor.skip_to(start);
        }
    }
    if let [cursor] = cursors.as_mut_slice() {
        return single_term_docs(cursor, start, end);
    }
    let doc_space = u64::from(cursors_max_doc(&cursors)) + 1;
    if or_walk_prefers_heap(cursors.len(), df_total(&cursors), doc_space) {
        return or_merge_heap(cursors, end);
    }
    let mut out = Vec::new();
    or_walk_unranked(cursors, end, |doc| out.push(doc));
    out
}

/// One term's doc ids from where `cursor` stands, at or past `start`, up
/// to `end`: each decoded block's ids are copied whole, where the per-doc
/// walk would compare and step once per posting. The reserve is the
/// term's df or the slice's width, whichever is smaller: the df counts
/// the whole file, and every slice of it would reserve that much.
fn single_term_docs(cursor: &mut TermCursor, start: u32, end: u32) -> Vec<u32> {
    let cap = cursor.df.min(u64::from(end.saturating_sub(start)));
    let mut out = Vec::with_capacity(usize::try_from(cap).unwrap_or(0));
    while !cursor.is_exhausted() {
        let ids = &cursor.block_doc_ids[cursor.pos..cursor.block_n];
        let below = ids.partition_point(|&doc| doc < end);
        out.extend_from_slice(&ids[..below]);
        if below < ids.len() {
            break;
        }
        cursor.advance_by(ids.len());
    }
    out
}

/// The union's doc ids below `end` through [`or_walk_heap`], into a vector
/// of its own and out of line. Collected into one vector with the rescan
/// in one function, the heap path cost the dense unions the rescan keeps 3
/// to 7% in a release build (eight and ten common terms over a million
/// docs); apart, they ran as they do without the heap.
#[inline(never)]
fn or_merge_heap(cursors: Vec<TermCursor>, end: u32) -> Vec<u32> {
    let mut out = Vec::new();
    or_walk_heap(cursors, end, |doc| out.push(doc));
    out
}

/// The union's cardinality via a block-at-a-time disjunction count.
/// Walks the cursors one fixed doc-id window at a time, marks each
/// matching doc in a small presence bitset, and accumulates the
/// per-window popcount. Windows partition the doc-id space disjointly,
/// so a doc matching several terms is counted once and no doc spans two
/// windows — the tally equals the distinct-doc union size.
///
/// This replaces the per-doc k-way merge the count path used to share
/// with [`or_merge_unranked`]: that walk rescanned every cursor for each
/// matched doc (cost ∝ union size × term count), which degraded
/// super-linearly on long common-term unions. The windowed walk advances
/// each cursor once per doc and scans the cursor set only once per
/// window, so its cost scales with the union size, not the product. It
/// mirrors the window machinery of [`FtsReader::run_windowed_union`] but
/// drops scoring and the top-k heap, since a count needs neither order
/// nor scores. No doc-id list is materialized.
pub(super) fn or_count_unranked(mut cursors: Vec<TermCursor>) -> u64 {
    // Two terms: `|a ∪ b| = df(a) + df(b) − |a ∩ b|`, and the intersection
    // runs whichever of probing and folding reads less, so the union never
    // pays for a walk of its own.
    if cursors.len() == 2 {
        // Saturating: a df comes from the term's stored metadata, and a
        // corrupt one must not wrap the count.
        let both = cursors[0].df.saturating_add(cursors[1].df);
        return both.saturating_sub(count_and_planned(cursors));
    }
    // Dense union (no dominant term, but the terms together cover a large
    // fraction of the corpus — e.g. a 3-4 common-word title): OR all doc
    // ids into one doc-space bitset and popcount. Avoids the per-window
    // bookkeeping the walk below pays per doc.
    let total_df = df_total(&cursors);
    let max_doc = cursors
        .iter()
        .filter_map(|c| c.blocks.last())
        .map(|b| b.last_doc_id)
        .max()
        .unwrap_or(0);
    if total_df.saturating_mul(OR_COUNT_BITSET_DENSITY_DIVISOR) >= u64::from(max_doc) {
        return or_count_bitset(cursors, max_doc);
    }
    // Fast path: when one term's list dwarfs the rest, count it as
    // `df(dominant) + |others \ dominant|` instead of walking the
    // dominant term's whole posting list. See `or_count_anchored`.
    if let Some(anchor) = dominant_anchor_index(&cursors) {
        return or_count_anchored(cursors, anchor);
    }
    if or_count_prefers_heap(cursors.len(), total_df, max_doc) {
        let mut n = 0u64;
        or_walk_heap(cursors, u32::MAX, |_| n += 1);
        return n;
    }
    let mut present = [0u64; OR_WINDOW_WORDS];
    let mut n = 0u64;
    loop {
        // Smallest current doc among live cursors, aligned down to a
        // window boundary — O(terms) per window, not per doc.
        let mut min_doc = u32::MAX;
        for c in &cursors {
            if !c.is_exhausted() {
                min_doc = min_doc.min(c.current_doc_id());
            }
        }
        if min_doc == u32::MAX {
            break;
        }
        let base = min_doc & !(OR_WINDOW - 1);
        // Saturate so a doc id within OR_WINDOW of u32::MAX can't overflow
        // `base + OR_WINDOW` (matches run_windowed_union); real doc ids
        // never reach that range, so the window stays full-width.
        let window_end = base.saturating_add(OR_WINDOW);
        // Mark each cursor's docs in [base, window_end). `d - base` is in
        // range because every live cursor sits at >= min_doc >= base.
        for c in &mut cursors {
            mark_window(c, base, window_end, &mut present);
        }
        // Count distinct docs in this window and clear for reuse.
        for word in present.iter_mut() {
            n += word.count_ones() as u64;
            *word = 0;
        }
    }
    n
}

/// Mark `c`'s docs below `window_end` into `present`, a window bitmap whose
/// bit 0 is doc `base`, and leave the cursor on its first doc at or past
/// `window_end`. Reads each decoded block as a slice, so a dense term costs
/// a store per doc and a cursor move per block, not a cursor step per doc.
/// Every doc the cursor sits on must be at or past `base`.
#[inline]
pub(super) fn mark_window(c: &mut TermCursor, base: u32, window_end: u32, present: &mut [u64]) {
    while !c.is_exhausted() {
        let docs = &c.block_doc_ids[c.pos..c.block_n];
        let take = docs.partition_point(|&d| d < window_end);
        for &d in &docs[..take] {
            let local = d - base;
            present[(local >> 6) as usize] |= 1u64 << (local & 63);
        }
        if take == 0 {
            break;
        }
        let rest = docs.len() - take;
        c.advance_by(take);
        if rest > 0 {
            break;
        }
    }
}

/// Whether a union count over `terms` cursors holding `total_df` postings
/// in a doc space up to `max_doc` is cheaper through the heap walk than
/// through the windowed walk. Over raw numbers so the boundary is
/// unit-testable without building cursors.
///
/// The windowed walk rescans the whole cursor set once per touched
/// window and then pays one bit op per posting; the heap walk pays a
/// log-of-term-count step per posting and no rescans. A sparse union
/// over many terms (an `IN` list of ids, say) touches a window per few
/// postings, so the rescans dominate and the heap wins; a dense union
/// over a few dozen common terms packs thousands of postings per window,
/// so the rescans are noise and the windowed walk wins. Touched windows
/// are bounded by both the window count and the posting count. Below
/// [`OR_HEAP_MIN_TERMS`] the windowed walk is kept outright.
fn or_count_prefers_heap(terms: usize, total_df: u64, max_doc: u32) -> bool {
    let n_windows = u64::from(max_doc / OR_WINDOW) + 1;
    heap_beats_rescan(terms, total_df, n_windows.min(total_df))
}

/// Disjunction cardinality via a full doc-space bitset: OR every term's
/// doc ids into one bitset, then popcount. Iterates blocks at the byte
/// level so a **bitset-encoded block** (`ENCODING_BITSET`, dense — a common
/// term) is merged by a word-aligned `union[w] |= block[w]` with **no
/// decode**; a PACKED block is decoded doc-ids-only (no tf) and scattered.
/// Overlap between terms is deduplicated for free by the OR. Called only
/// for dense unions (see the gate in [`or_count_unranked`]); the
/// full-corpus alloc + popcount would dominate on a sparse one.
fn or_count_bitset(cursors: Vec<TermCursor>, max_doc: u32) -> u64 {
    let words = max_doc as usize / 64 + 1;
    with_fold_bitset(words, |union| {
        or_cursors_into_bitset(union, &cursors);
        popcount_and_clear(union)
    })
}

/// The set bits of `words`, which are left all zero.
pub(super) fn popcount_and_clear(words: &mut [u64]) -> u64 {
    words
        .iter_mut()
        .map(|w| u64::from(mem::take(w).count_ones()))
        .sum()
}

/// Doc-space bitsets a counting fold works in, all zero between uses.
#[derive(Default)]
struct FoldBitsets {
    a: Vec<u64>,
    b: Vec<u64>,
}

/// Fold bitsets kept between counts, for whichever thread counts next.
static FOLD_POOL: Mutex<Vec<FoldBitsets>> = Mutex::new(Vec::new());

/// Most fold bitsets [`FOLD_POOL`] keeps: one pair per CPU, as no more counts
/// fold at once to any purpose. However many threads count, the pool holds
/// at most this many pairs.
fn fold_pool_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| available_parallelism().map_or(1, NonZeroUsize::get))
}

/// Most words a kept fold bitset may hold. A kept pair holds only what the
/// largest superfile it counted needed — an eighth of a byte per doc — so
/// this bounds the rare outsized one: 64M docs, 8 MiB a bitset, covers a
/// default-sized superfile of docs down to about 16 bytes each. A superfile
/// past it allocates its bitsets per count instead.
const FOLD_BITSETS_KEEP_WORDS: usize = 1 << 20;

/// Run `f` over one all-zero doc-space bitset of `words` words, which it must
/// leave all zero, as [`with_fold_bitsets`] does for two.
fn with_fold_bitset<R>(words: usize, f: impl FnOnce(&mut [u64]) -> R) -> R {
    with_fold_sets(words, false, |a, _| f(a))
}

/// Run `f` over two all-zero doc-space bitsets of `words` words, which it
/// must leave all zero (a fold reads its result with
/// [`popcount_and_clear`]). They come from [`FOLD_POOL`], so a count neither
/// allocates nor clears a corpus-sized bitset before it starts, and go back
/// only once `f` returns: a count that panicked part-way drops its bitsets
/// rather than hand them on marked.
pub(super) fn with_fold_bitsets<R>(words: usize, f: impl FnOnce(&mut [u64], &mut [u64]) -> R) -> R {
    with_fold_sets(words, true, f)
}

/// The pooled bitsets behind [`with_fold_bitset`] and [`with_fold_bitsets`];
/// the second is empty, and never grown, unless `both`.
fn with_fold_sets<R>(words: usize, both: bool, f: impl FnOnce(&mut [u64], &mut [u64]) -> R) -> R {
    if words > FOLD_BITSETS_KEEP_WORDS {
        let mut b = if both { vec![0u64; words] } else { Vec::new() };
        return f(&mut vec![0u64; words], &mut b);
    }
    let pool = || FOLD_POOL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut fb = pool().pop().unwrap_or_default();
    if fb.a.len() < words {
        fb.a.resize(words, 0);
    }
    if both && fb.b.len() < words {
        fb.b.resize(words, 0);
    }
    let b: &mut [u64] = if both { &mut fb.b[..words] } else { &mut [] };
    let out = f(&mut fb.a[..words], b);
    debug_assert!(
        fb.a.iter().chain(&fb.b).all(|&w| w == 0),
        "a fold must leave its bitsets clear"
    );
    let mut kept = pool();
    if kept.len() < fold_pool_cap() {
        kept.push(fb);
    }
    out
}

/// OR one cursor's doc presence into `dest` (a doc-space bitset spanning at
/// least the cursor's largest doc id), reading blocks at the byte level: a
/// **BITSET** block is word-copied at its aligned base word — no expansion to
/// doc ids; a **PACKED** block is decoded doc-ids-only (no tf) and scattered; an
/// inline (df=1) cursor scatters its single pre-decoded doc. `scratch` is a
/// reused `BLOCK_LEN` decode buffer. Shared by the union count
/// ([`or_count_bitset`]) and the counts with exclusions (`count_excluding`)
/// so a common term's dense blocks are merged at memory bandwidth either way.
pub(super) fn or_cursor_into_bitset(
    dest: &mut [u64],
    c: &TermCursor,
    scratch: &mut [u32; BLOCK_LEN],
) {
    // Inline (df=1) and short-form cursors carry their whole list
    // pre-decoded and have no block bytes to slice.
    if c.predecoded {
        for &d in &c.block_doc_ids[..c.block_n] {
            mark_in(dest, 0, d);
        }
        return;
    }
    for b in 0..c.blocks.len() {
        or_block_into(dest, c, b, 0, scratch);
    }
}

/// [`or_cursor_into_bitset`] for each of `cursors`.
pub(super) fn or_cursors_into_bitset(dest: &mut [u64], cursors: &[TermCursor]) {
    let mut scratch = [0u32; BLOCK_LEN];
    for c in cursors {
        or_cursor_into_bitset(dest, c, &mut scratch);
    }
}

/// OR block `b` of `c` into `dest`, a bitset whose bit 0 is doc `base` (a
/// multiple of 64), dropping docs past its span: a **bitset** block's
/// presence words are copied at their aligned word, a **run** block is set
/// as a range, a **packed** block is decoded doc-ids-only and scattered. The
/// block bytes are borrowed in place rather than `.slice()`d, so the walk
/// over a long list takes no refcount per block.
fn or_block_into(
    dest: &mut [u64],
    c: &TermCursor,
    b: usize,
    base: u32,
    scratch: &mut [u32; BLOCK_LEN],
) {
    debug_assert_eq!(base % 64, 0, "a bitset's origin is word-aligned");
    let block = c.blocks[b];
    let bytes = &c.bytes[block.block_byte_offset..block.block_byte_end];
    let hdr = c.block_header(b);
    if hdr.encoding == ENCODING_BITSET {
        debug_assert_eq!(hdr.base % 64, 0, "a bitset block starts on a word");
        // Tfs trail; the presence words are everything between them.
        let presence = &bytes[hdr.payload()..bytes.len() - hdr.tfs_size()];
        let (block_word, base_word) = ((hdr.base / 64) as usize, (base / 64) as usize);
        for (i, chunk) in presence.chunks_exact(8).enumerate() {
            let Some(wi) = (block_word + i).checked_sub(base_word) else {
                continue;
            };
            if wi >= dest.len() {
                break;
            }
            dest[wi] |= u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
        }
    } else if hdr.encoding == ENCODING_RUN {
        let span_end = u64::from(base) + dest.len() as u64 * 64;
        let lo = hdr.base.max(base);
        let hi = (u64::from(hdr.base) + hdr.count() as u64).min(span_end) as u32;
        if lo < hi {
            set_bit_range(dest, lo - base, hi - base);
        }
    } else {
        let n = decode_block_doc_ids(bytes, &hdr, scratch);
        for &d in &scratch[..n] {
            mark_in(dest, base, d);
        }
    }
}

/// Set doc `d`'s bit in `dest`, a bitset whose bit 0 is doc `base`, if `d`
/// falls inside its span.
#[inline(always)]
fn mark_in(dest: &mut [u64], base: u32, d: u32) {
    if let Some(local) = d.checked_sub(base)
        && let Some(word) = dest.get_mut((local >> 6) as usize)
    {
        *word |= 1u64 << (local & 63);
    }
}

/// Set bits `[from, to)` of a doc-space bitset: the edge words masked, the
/// words between filled whole.
pub(super) fn set_bit_range(dest: &mut [u64], from: u32, to: u32) {
    if from >= to {
        return;
    }
    let (first, last) = ((from / 64) as usize, ((to - 1) / 64) as usize);
    let lo = u64::MAX << (from % 64);
    let hi = u64::MAX >> (63 - (to - 1) % 64);
    if first == last {
        dest[first] |= lo & hi;
        return;
    }
    dest[first] |= lo;
    dest[first + 1..last].fill(u64::MAX);
    dest[last] |= hi;
}

/// Pick the cursor whose df dominates the union, or `None` if no term is
/// dominant enough for the anchored count to pay off. Dominant means the
/// largest df is at least [`OR_COUNT_ANCHOR_DOMINANCE`]× the sum of all
/// the other dfs — so the dominant list is longer than everything else
/// combined by a wide margin, exactly when replacing its full walk with a
/// df read + skip-probe wins. Requires ≥ 2 cursors (a single cursor's
/// count is just its df, and the windowed walk handles it trivially).
fn dominant_anchor_index(cursors: &[TermCursor]) -> Option<usize> {
    dominant_anchor_of_dfs(cursors.iter().map(|c| c.df))
}

/// The routing decision behind [`dominant_anchor_index`], over raw dfs so
/// the boundary behaviour is unit-testable without building cursors.
/// Returns the index of the term whose df is at least
/// [`OR_COUNT_ANCHOR_DOMINANCE`]× the sum of all the others' (a `>=`
/// boundary — exactly `N×` still routes to the anchor), or `None` when no
/// term dominates or there are fewer than two terms.
fn dominant_anchor_of_dfs(dfs: impl IntoIterator<Item = u64>) -> Option<usize> {
    let dfs: Vec<u64> = dfs.into_iter().collect();
    if dfs.len() < 2 {
        return None;
    }
    let (max_idx, &max_df) = dfs.iter().enumerate().max_by_key(|&(_, df)| *df)?;
    let others_df: u64 = dfs
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != max_idx)
        .map(|(_, df)| *df)
        .sum();
    // `others_df == 0` (every other term inline/df-1-summing-to-0 is
    // impossible, but guard anyway) trivially dominates.
    match max_df >= others_df.saturating_mul(OR_COUNT_ANCHOR_DOMINANCE) {
        true => Some(max_idx),
        false => None,
    }
}

/// Disjunction cardinality anchored on a dominant term. The union size is
/// `df(anchor) + |(the other cursors' union) \ anchor|`: every doc in the
/// anchor is counted once by its df (no decode), and each doc in the
/// rarer cursors' union is added once iff the anchor does not already
/// contain it. The anchor is advanced monotonically by `skip_to` as the
/// others' merge frontier ascends, so its skip table is traversed once
/// rather than its whole posting list decoded.
fn or_count_anchored(mut cursors: Vec<TermCursor>, anchor_idx: usize) -> u64 {
    let mut anchor = cursors.swap_remove(anchor_idx);
    let mut n = anchor.df;
    // The rarer cursors' docs, one window at a time, deduplicated by the
    // window bitmap. A window holding few of them tests each against the
    // anchor; a window holding many reads the anchor's own window from its
    // blocks and counts the rarer docs it lacks a word at a time.
    let mut present = [0u64; OR_WINDOW_WORDS];
    let mut anchor_win = [0u64; OR_WINDOW_WORDS];
    let mut anchor_block = 0usize;
    let mut scratch = [0u32; BLOCK_LEN];
    loop {
        let mut min_doc = u32::MAX;
        for c in &cursors {
            if !c.is_exhausted() {
                min_doc = min_doc.min(c.current_doc_id());
            }
        }
        if min_doc == u32::MAX {
            break;
        }
        let base = min_doc & !(OR_WINDOW - 1);
        let window_end = base.saturating_add(OR_WINDOW);
        for c in &mut cursors {
            mark_window(c, base, window_end, &mut present);
        }
        let marked: u32 = present.iter().map(|w| w.count_ones()).sum();
        if marked >= ANCHOR_WINDOW_MIN_DOCS {
            anchor_win.fill(0);
            or_blocks_into_window(
                &anchor,
                &mut anchor_block,
                base,
                &mut anchor_win,
                &mut scratch,
            );
            for (w, a) in present.iter_mut().zip(&anchor_win) {
                n += u64::from((mem::take(w) & !a).count_ones());
            }
            continue;
        }
        // Membership by bit-test, not `skip_to`: the anchor is the dominant
        // (common ⇒ dense) term, so its blocks are bitsets. `contains` answers
        // in one word-load; `skip_to` would decode each block — expanding its
        // all its doc ids — as the frontier drags the anchor across its whole list.
        for (word_idx, word) in present.iter_mut().enumerate() {
            let mut bits = mem::take(word);
            while bits != 0 {
                let doc = base + ((word_idx as u32) << 6) + bits.trailing_zeros();
                bits &= bits - 1;
                if !anchor.contains(doc) {
                    n += 1;
                }
            }
        }
    }
    n
}

/// Rarer-term docs in a window at which the anchored count reads the
/// anchor's window from its blocks rather than testing each doc: a dense
/// anchor covers a window in a few dozen blocks, whose presence words cost
/// less than this many membership tests.
const ANCHOR_WINDOW_MIN_DOCS: u32 = 64;

/// OR `c`'s docs in the window `[base, base + OR_WINDOW)` into `dest` (bit 0
/// is doc `base`), from its blocks rather than by walking it: a bitset block's
/// presence words are copied, a run block is set as a range, a packed block is
/// decoded and scattered. `from_block` is the first block that may reach the
/// window; it advances past blocks that end before it, so windows must come
/// in ascending order.
fn or_blocks_into_window(
    c: &TermCursor,
    from_block: &mut usize,
    base: u32,
    dest: &mut [u64; OR_WINDOW_WORDS],
    scratch: &mut [u32; BLOCK_LEN],
) {
    if c.predecoded {
        for &d in &c.block_doc_ids[..c.block_n] {
            mark_in(dest, base, d);
        }
        return;
    }
    while *from_block < c.blocks.len() && c.blocks[*from_block].last_doc_id < base {
        *from_block += 1;
    }
    let end = base.saturating_add(OR_WINDOW);
    for b in *from_block..c.blocks.len() {
        let first = match b {
            0 => 0,
            _ => c.blocks[b - 1].last_doc_id + 1,
        };
        if first >= end {
            break;
        }
        or_block_into(dest, c, b, base, scratch);
    }
}

/// Document `d`'s stored length from a doc-lengths array of `u16`
/// little-endian entries.
#[inline]
pub(super) fn read_doc_length(region: &[u8], d: usize) -> u32 {
    let at = d * format::fts::DOC_LENGTH_BYTES;
    u32::from(u16::from_le_bytes([region[at], region[at + 1]]))
}

impl FtsReader {
    /// Whether this file's posting blocks take the wide header reading
    /// (see [`format::fts::wide_blocks`]).
    #[inline]
    pub(super) fn wide_blocks(&self) -> bool {
        format::fts::wide_blocks(self.version)
    }
}

/// Refuse a blob version this crate does not read: one below
/// [`VERSION_MIN`] with the instruction to reindex it, anything else
/// unknown as unsupported.
fn check_version(version: u32) -> Result<(), FtsError> {
    match version {
        format::fts::VERSION_V7
        | format::fts::VERSION_V8
        | format::fts::VERSION_V9
        | format::fts::VERSION_V10
        | format::fts::VERSION_V11
        | format::fts::VERSION_V12 => Ok(()),
        v if v < VERSION_MIN => Err(FtsError::IndexTooOld { version: v }),
        v => Err(FtsError::Read(ReadError::UnsupportedVersion(format!(
            "fts section version {v}"
        )))),
    }
}

/// Runs `f` on `pool` when given, else here. If the caller stops waiting
/// before `f` starts, `f` is skipped.
pub(super) async fn on_pool_or_here<R, F>(
    pool: Option<&ThreadPool>,
    what: &'static str,
    f: F,
) -> Result<R, FtsError>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    match pool {
        Some(pool) => run_on_pool_while_awaited(pool, what, f)
            .await
            .map_err(|_| FtsError::TaskDropped(what)),
        None => Ok(f()),
    }
}

/// [`on_pool_or_here`] for a kernel over `mass` postings: one under [`POOL_MIN_POSTING_MASS`]
/// runs here, as the hop to the pool would cost more than the kernel.
pub(super) async fn on_pool_if_heavy<R, F>(
    pool: Option<&ThreadPool>,
    mass: u64,
    what: &'static str,
    f: F,
) -> Result<R, FtsError>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    match mass >= POOL_MIN_POSTING_MASS {
        true => on_pool_or_here(pool, what, f).await,
        false => Ok(f()),
    }
}

#[cfg(test)]
mod tests {

    /// A fold that panics part-way drops its bitsets rather than return
    /// them marked, so the folds after it start from all zero, for one bitset
    /// or two and whatever size each asks for; a superfile past what the pool
    /// keeps folds over bitsets of its own, which the pool never takes.
    #[test]
    fn a_fold_after_a_panicked_one_starts_from_clear_bitsets() {
        const WORDS: usize = 64;
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            with_fold_bitsets(WORDS, |a, b| {
                a.fill(u64::MAX);
                b.fill(u64::MAX);
                panic!("a fold fails part-way");
            })
        }));
        assert!(panicked.is_err());
        with_fold_bitset(WORDS / 2, |a| {
            assert!(a.iter().all(|&w| w == 0), "the first bitset is cleared");
        });
        with_fold_bitsets(WORDS, |a, b| {
            assert!(
                a.iter().chain(b.iter()).all(|&w| w == 0),
                "both bitsets are cleared at their full size"
            );
        });
        with_fold_bitsets(FOLD_BITSETS_KEEP_WORDS + 1, |a, b| {
            assert_eq!(
                (a.len(), b.len()),
                (FOLD_BITSETS_KEEP_WORDS + 1, FOLD_BITSETS_KEEP_WORDS + 1)
            );
            assert!(a.iter().chain(b.iter()).all(|&w| w == 0));
        });
        let pool = FOLD_POOL.lock().expect("pool");
        assert!(
            pool.iter().all(|fb| fb.a.len() <= FOLD_BITSETS_KEEP_WORDS),
            "the pool kept an outsized bitset"
        );
    }

    /// However many threads fold at once, the pool keeps at most one pair of
    /// bitsets per CPU once they are done.
    #[test]
    fn the_fold_pool_keeps_no_more_bitsets_than_cpus() {
        const WORDS: usize = 64;
        let threads = 4 * fold_pool_cap();
        let all_folding = Barrier::new(threads);
        thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    with_fold_bitsets(WORDS, |_, _| {
                        all_folding.wait();
                    });
                });
            }
        });
        let kept = FOLD_POOL.lock().expect("pool").len();
        assert!(
            kept <= fold_pool_cap(),
            "{kept} pairs kept, cap {}",
            fold_pool_cap()
        );
    }

    /// What the writer stores for a column's norms must be exactly what the
    /// reader used to derive from its lengths. The scorer indexes the buckets
    /// and divides by the totals, so a writer that disagreed with the old
    /// derivation would change scores silently, on files that still open and
    /// still pass their CRCs.
    ///
    /// Documents are built at a spread of lengths so the quantization is
    /// exercised across buckets rather than landing them all in one.
    /// A lazy reader that does not verify what it reads fetches the bucket
    /// array alone to score, a third of the length span, and scores as an
    /// eager reader does; one that verifies reads the span whole, with its
    /// CRC.
    #[tokio::test]
    async fn an_unverified_lazy_open_reads_only_the_buckets_to_score() {
        /// Documents in the fixture.
        const N_DOCS: u32 = 512;

        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for doc in 0..N_DOCS {
            let n_tokens = (doc % 64) + 1;
            let text = (0..n_tokens)
                .map(|t| format!("t{t}"))
                .collect::<Vec<_>>()
                .join(" ");
            b.add_doc(0, doc, &text).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let eager = FtsReader::open(blob.clone(), json).expect("open");

        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(blob.clone()));
        let lazy = FtsReader::open_lazy(src, json, OpenOptions { verify_crc: false })
            .await
            .expect("open_lazy");
        let column = &lazy.columns[0];
        let stored = column
            .stored_norms
            .as_ref()
            .expect("the current version stores its norms");
        assert_eq!(
            column.norms_fetch_range(),
            stored.buckets,
            "unverified, the read is the bucket array alone"
        );
        assert_eq!(
            column.norms_fetch_range().len() * 3 + format::CRC_BYTES,
            column.array_with_crc_range().len(),
            "two bytes of length and one of bucket per document, then the CRC"
        );
        assert_eq!(
            column.norms().dl_norm_k1.buckets(),
            eager.columns[0].norms().dl_norm_k1.buckets(),
            "the lazy reader scores by the same buckets"
        );

        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(blob));
        let verifying = FtsReader::open_lazy(src, json, OpenOptions { verify_crc: true })
            .await
            .expect("open_lazy");
        let column = &verifying.columns[0];
        assert_eq!(
            column.norms_fetch_range(),
            column.array_with_crc_range(),
            "a verified read takes the span the CRC covers"
        );
    }

    #[test]
    fn stored_norms_match_what_deriving_them_would_give() {
        /// Documents in the fixture.
        const N_DOCS: u32 = 512;

        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for doc in 0..N_DOCS {
            // Lengths from 1 to 64 tokens, so the buckets spread.
            let n_tokens = (doc % 64) + 1;
            let text = (0..n_tokens)
                .map(|t| format!("t{t}"))
                .collect::<Vec<_>>()
                .join(" ");
            b.add_doc(0, doc, &text).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let reader = FtsReader::open(blob, json).expect("open");

        let column = &reader.columns[0];
        let stored = column
            .stored_norms
            .as_ref()
            .expect("the current version stores its norms");

        let lengths = reader.read_doc_lengths(0).expect("doc lengths");
        assert_eq!(lengths.len(), N_DOCS as usize);

        let norms = column.norms();
        let derived: Vec<u8> = lengths.iter().map(|&dl| bm25::quantize_len(dl)).collect();
        assert_eq!(
            norms.dl_norm_k1.buckets(),
            derived.as_slice(),
            "the stored buckets must equal quantizing the stored lengths"
        );

        let expected_stats = ColumnLengthStats::from_lengths(lengths.iter().copied());
        assert_eq!(
            stored.stats, expected_stats,
            "the stored totals must equal summing the stored lengths"
        );
        assert_eq!(
            norms.length_stats, expected_stats,
            "and the totals the scorer divides by must be those"
        );

        let lo = derived.iter().copied().min().expect("a non-empty column");
        let hi = derived.iter().copied().max().expect("a non-empty column");
        assert_eq!(
            stored.occupied,
            (lo, hi),
            "the stored occupied range must be the buckets the documents actually use"
        );
    }

    /// The reader refuses to open a column whose entry names a filter
    /// this engine cannot reproduce, and names the field and the value
    /// so the operator can see which engine version is needed.
    ///
    /// Asserted through `open` rather than on the resolver alone: the
    /// resolver is where the decision is made, but the `map_err` that
    /// turns it into a read error is the part a caller actually sees,
    /// and a `?` dropped there would let the column open unfiltered.
    /// A column entry with no `tokenizer` key, or one naming `standard`,
    /// opens; one naming any other analyzer refuses the file with the
    /// re-create instruction rather than querying it with `standard`.
    #[test]
    fn open_accepts_only_an_absent_or_standard_recorded_tokenizer() {
        let (blob, json) = build_blob();
        let absent = json.replace(r#","tokenizer":"standard""#, "");
        assert_ne!(absent, json, "fixture did not patch");
        FtsReader::open(blob.clone(), &absent).expect("an absent tokenizer opens");
        FtsReader::open(blob.clone(), &json).expect("standard opens");

        let removed = json.replace(r#""tokenizer":"standard""#, r#""tokenizer":"ascii_lower""#);
        let msg = FtsReader::open(blob, &removed)
            .expect_err("a removed analyzer must fail the open")
            .to_string();
        assert!(
            msg.contains("ascii_lower") && msg.contains("re-create"),
            "the error names the analyzer and the fix, got: {msg}"
        );
    }

    #[tokio::test]
    async fn open_refuses_a_column_naming_an_unreproducible_filter() {
        let (blob, json) = build_blob();
        // Sanity: the fixture opens before it is tampered with, so a
        // failure below is the filter and not the fixture.
        FtsReader::open(blob.clone(), &json).expect("untampered fixture opens");
        for (field, value) in [("stopwords", "german"), ("stemmer", "porter")] {
            let patched = json.replace(
                r#""tokenizer":"#,
                &format!(r#""{field}":"{value}","tokenizer":"#),
            );
            assert_ne!(patched, json, "{field}: fixture did not patch");
            let err = FtsReader::open(blob.clone(), &patched)
                .expect_err("an unreproducible filter must fail the open");
            let msg = err.to_string();
            assert!(
                msg.contains(field) && msg.contains(value),
                "{field}: the error must name the field and value, got: {msg}"
            );
        }
    }
    use std::{
        collections::{HashMap, HashSet},
        panic::{AssertUnwindSafe, catch_unwind},
        sync::{
            Barrier, Mutex,
            atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        },
        thread::{self, ThreadId},
        time::Duration,
    };

    use async_trait::async_trait;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use roaring::RoaringBitmap;
    use tokio::{
        join, spawn,
        sync::Notify,
        task::{spawn_blocking, yield_now},
        time::{sleep, timeout},
    };

    use super::{super::test_util::*, *};
    use crate::{
        storage::{StorageError, permission_denied_in_chain},
        superfile::{
            BytesLazyByteSource, LazyByteSourceError,
            fts::{
                bm25,
                builder::FtsBuilder,
                reader::{BoolMode, ContainsRows, TermPattern},
                tokenize::{STANDARD_TOKENIZER, StandardTokenizer},
            },
            id_space::SetSpace,
        },
    };

    /// Byte offset of the blob's version field.
    const VERSION_FIELD: std::ops::Range<usize> = 8..12;

    /// A corpus big enough to produce several posting blocks, so the
    /// blob carries a real skip table and coarse table rather than a
    /// single degenerate block.
    fn multi_block_blob() -> (Bytes, &'static str) {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for doc in 0..600u32 {
            let text = match doc % 3 {
                0 => format!("common shared alpha d{doc}"),
                1 => format!("common beta d{doc}"),
                _ => format!("common shared gamma delta d{doc}"),
            };
            b.add_doc(0, doc, &text).expect("add doc");
        }
        (
            Bytes::from(b.finish().expect("finish")),
            r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#,
        )
    }

    /// A blob older than the oldest version this engine reads is refused
    /// on open, eager and lazy alike, with an error that says to reindex;
    /// a version past the newest is unsupported, not too old.
    #[tokio::test]
    async fn a_blob_below_the_minimum_version_is_refused_with_a_reindex_hint() {
        let (blob, json) = multi_block_blob();
        let stamp = |version: u32| {
            let mut bytes = blob.to_vec();
            bytes[VERSION_FIELD].copy_from_slice(&version.to_le_bytes());
            Bytes::from(bytes)
        };
        let old = format::fts::VERSION_MIN - 1;
        let err = FtsReader::open(stamp(old), json).expect_err("a pre-minimum blob");
        assert!(
            matches!(err, FtsError::IndexTooOld { version } if version == old),
            "{err:?}"
        );
        assert!(err.to_string().contains("reindex"), "{err}");

        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(stamp(old)));
        let err = FtsReader::open_lazy(src, json, OpenOptions::default())
            .await
            .expect_err("a pre-minimum blob, lazily");
        assert!(matches!(err, FtsError::IndexTooOld { .. }), "{err:?}");

        let err =
            FtsReader::open(stamp(format::fts::VERSION_V12 + 1), json).expect_err("a future blob");
        assert!(
            matches!(err, FtsError::Read(ReadError::UnsupportedVersion(_))),
            "{err:?}"
        );
    }

    #[test]
    fn current_version_bounds_need_no_scale_correction() {
        let (blob, json) = multi_block_blob();
        assert_eq!(
            read_u32_le(&blob[VERSION_FIELD]),
            format::fts::VERSION_CURRENT,
            "the builder writes the current version"
        );
        let r = FtsReader::open(blob, json).expect("open");
        assert_eq!(
            r.columns[0].bound_scale(),
            1.0,
            "bounds baked at the current scale need no correction"
        );
    }

    #[test]
    fn a_reused_scored_view_matches_a_freshly_derived_one() {
        // The view is memoized on the reader so it is not rebuilt per
        // call. Reuse is only safe because deriving it is a pure
        // function of the override, so a cached view and a fresh one
        // must agree on everything scoring reads — otherwise a query
        // would score differently depending on whether it happened to
        // be the first to ask.
        let (blob, json) = multi_block_blob();
        let r = FtsReader::open(blob, json).expect("open");
        let over = bm25::Bm25Params::new(1.4, 0.6);
        let first = r.with_bm25_override(over);
        let second = r.with_bm25_override(over);
        let a = &first.columns[0];
        let b = &second.columns[0];
        assert_eq!(a.params, b.params);
        assert_eq!(a.avgdl(), b.avgdl());
        assert_eq!(a.bound_scale(), b.bound_scale());
        assert_eq!(a.length_stats(), b.length_stats());
        for doc in 0..r.n_docs() {
            assert_eq!(
                a.dl_norm_k1().get(doc),
                b.dl_norm_k1().get(doc),
                "doc {doc} normalizer differs between two derivations"
            );
        }
    }

    #[test]
    fn a_current_file_is_scored_at_the_average_it_declares() {
        // The writer bakes the table-wide average into the file, so the
        // reader takes it as given: no correction, no inflation.
        let (blob, json) = multi_block_blob();
        let r = FtsReader::open(blob, json).expect("open");
        let col = &r.columns[0];
        assert_eq!(col.bound_scale(), 1.0);
        assert_eq!(
            col.avgdl(),
            col.length_stats().avgdl(),
            "dense: declared == over documents"
        );

        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        b.add_doc(0, 0, "alpha beta gamma").expect("doc");
        b.add_doc(0, 1, "").expect("null row");
        let sparse = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        assert_eq!(
            sparse.columns[0].avgdl(),
            3.0,
            "the declared average counts the document that carries tokens, not the null row"
        );
        assert_eq!(sparse.columns[0].bound_scale(), 1.0);
    }

    /// A corpus whose common term's blocks tie closely, with every other
    /// row null when `sparse`, so block-max pruning is live at small `k`
    /// and the corrected collection size and average both matter.
    fn tied_corpus(sparse: bool) -> (Bytes, &'static str) {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        let mut next = 0u32;
        for doc in 0..900u32 {
            let text = match doc % 4 {
                0 => format!("common shared d{doc}"),
                1 => format!("common common beta d{doc} pad pad"),
                2 => format!("common gamma d{doc} pad"),
                _ => format!("common shared delta d{doc} pad pad pad pad"),
            };
            b.add_doc(0, next, &text).expect("add doc");
            next += 1;
            if sparse {
                b.add_doc(0, next, "").expect("null row");
                next += 1;
            }
        }
        (
            Bytes::from(b.finish().expect("finish")),
            r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#,
        )
    }

    /// A corpus built twice: once in row order, once under an ordering
    /// of its own with the map that undoes it. Every query must return
    /// the same rows with the same scores.
    ///
    /// This is the whole contract of the doc-id map. The second blob's
    /// postings, skip tables, block maxima and doc lengths are all in a
    /// different order from the first's, and the kernels work in that
    /// order from end to end; only the ids handed back are translated.
    /// If any path returned a blob id where a row was meant, or
    /// translated one twice, the two rankings would disagree.
    #[tokio::test]
    async fn a_reordered_blob_answers_exactly_like_a_row_ordered_one() {
        const N_DOCS: u32 = 900;
        // A deterministic permutation that moves every document and is
        // its own kind of scramble rather than a rotation: coprime
        // stride over the corpus length.
        const STRIDE: u32 = 401;
        fn text_for(row: u32) -> String {
            let mut t = String::new();
            for _ in 0..=(row % 3) {
                t.push_str("alpha ");
            }
            if !row.is_multiple_of(3) {
                t.push_str("beta ");
            }
            if row.is_multiple_of(7) {
                t.push_str("gamma ");
            }
            for f in 0..(row % 5) {
                t.push_str(&format!("pad{f} "));
            }
            t.trim().to_string()
        }

        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;

        let mut plain = FtsBuilder::new();
        plain
            .register_column("body".into(), false)
            .expect("register");
        for row in 0..N_DOCS {
            plain.add_doc(0, row, &text_for(row)).expect("add doc");
        }
        let plain_blob = Bytes::from(plain.finish().expect("finish"));
        let plain_reader = FtsReader::open(plain_blob.clone(), json).expect("open plain");

        // `map[id]` is the row that doc id stands for. Documents are fed
        // in that order, so the blob's own ids run 0..N ascending while
        // the rows they carry do not.
        let map: Vec<u32> = (0..N_DOCS).map(|id| (id * STRIDE) % N_DOCS).collect();
        let mut distinct: Vec<u32> = map.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(
            distinct.len(),
            N_DOCS as usize,
            "the map must be a permutation"
        );
        assert!(
            map.iter().enumerate().any(|(i, &r)| i as u32 != r),
            "and must move something"
        );

        let mut reordered = FtsBuilder::new();
        reordered
            .register_column("body".into(), false)
            .expect("register");
        for (id, &row) in map.iter().enumerate() {
            reordered
                .add_doc(0, id as u32, &text_for(row))
                .expect("add doc");
        }
        reordered.doc_map = Some(map.clone());
        let reordered_blob = Bytes::from(reordered.finish().expect("finish"));

        // The map no longer moves the version: its length is recorded in the
        // trailer before the doc-lengths directory, so one version covers a
        // blob with a map and one without. What still has to differ is
        // whether the reader finds a map at all.
        assert_eq!(
            read_u32_le(&reordered_blob[VERSION_FIELD]),
            format::fts::VERSION_CURRENT,
            "a blob with a map is written at the current version"
        );
        assert_eq!(
            read_u32_le(&plain_blob[VERSION_FIELD]),
            format::fts::VERSION_CURRENT,
            "and so is one without"
        );
        let reordered_reader = FtsReader::open(reordered_blob, json).expect("open reordered");
        assert!(reordered_reader.has_doc_map());
        assert!(!plain_reader.has_doc_map());

        for terms in [
            &["alpha"][..],
            &["beta"][..],
            &["gamma"][..],
            &["alpha", "beta"][..],
            &["alpha", "beta", "gamma"][..],
        ] {
            // Taken whole, the two must agree on every row and score.
            let mut want_all = top(&plain_reader, terms, N_DOCS as usize + 1).await;
            let mut got_all = top(&reordered_reader, terms, N_DOCS as usize + 1).await;
            assert_eq!(want_all.len(), got_all.len(), "{terms:?} match count");
            let by_row = |v: &mut Vec<(RowId, f32)>| v.sort_by_key(|&(d, _)| d);
            by_row(&mut want_all);
            by_row(&mut got_all);
            for ((dw, sw), (dg, sg)) in want_all.iter().zip(got_all.iter()) {
                assert_eq!(dw, dg, "{terms:?}: row {dw} missing or extra");
                assert!(
                    (sw - sg).abs() < 1e-5,
                    "{terms:?} row {dw}: score {sw} vs {sg}"
                );
            }

            // Truncated, the two agree on the scores at every rank but
            // need not name the same rows, because equal scores are
            // broken by the blob's own doc id and reordering is exactly
            // a change to that. So check the score sequence, and that
            // each row a truncated search returns really does carry the
            // score its rank claims.
            let truth: HashMap<RowId, f32> = want_all.iter().copied().collect();
            for k in [1usize, 5, 50, 400] {
                let want = top(&plain_reader, terms, k).await;
                let got = top(&reordered_reader, terms, k).await;
                assert_eq!(want.len(), got.len(), "{terms:?} k={k} length");
                for (rank, ((_, sw), (dg, sg))) in want.iter().zip(got.iter()).enumerate() {
                    assert!(
                        (sw - sg).abs() < 1e-5,
                        "{terms:?} k={k} rank {rank}: score {sw} vs {sg}"
                    );
                    assert!(
                        truth.get(dg).is_some_and(|t| (t - sg).abs() < 1e-5),
                        "{terms:?} k={k} rank {rank}: row {dg} scored {sg}, not its real score"
                    );
                }
            }
        }
    }

    /// A corrupt doc-id map is refused at open rather than silently
    /// answering with the wrong rows.
    ///
    /// The map is the one region whose damage a query could not
    /// otherwise notice: every id it returns would still be in range and
    /// still carry a real score, just attached to the wrong document. So
    /// both of its guards are checked, the region's own checksum and its
    /// length against the document count.
    #[tokio::test]
    async fn a_damaged_doc_map_is_refused_at_open() {
        const N_DOCS: u32 = 300;
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for row in 0..N_DOCS {
            b.add_doc(0, row, &format!("alpha t{}", row % 17))
                .expect("add doc");
        }
        b.doc_map = Some((0..N_DOCS).rev().collect());
        let blob = b.finish().expect("finish");
        assert_eq!(
            read_u32_le(&blob[VERSION_FIELD]),
            format::fts::VERSION_CURRENT,
            "fixture must be a mapped blob"
        );
        FtsReader::open(Bytes::from(blob.clone()), json).expect("the fixture opens clean");

        let dls_off =
            read_u64_le(&blob[hdr::DOC_LENGTHS_DIR_OFF..hdr::DOC_LENGTHS_DIR_OFF + U64_BYTES])
                as usize;
        // Where the map starts is derived, not stored: the directory
        // offset less one entry per document and the region's checksum.
        let map_len = N_DOCS as usize * U32_BYTES + format::CRC_BYTES;
        let map_off = dls_off - map_len;

        // A flipped byte inside the region.
        let mut flipped = blob.clone();
        flipped[map_off] ^= 0xff;
        let err = FtsReader::open(Bytes::from(flipped), json).expect_err("corrupt map");
        assert!(
            matches!(
                err,
                FtsError::Read(ReadError::ChecksumMismatch {
                    section: "fts/doc-map",
                    ..
                })
            ),
            "expected a doc-map checksum failure, got {err:?}"
        );

        // A moved directory. Deriving the map's start from the directory
        // means moving the directory moves the map with it, so the bytes
        // read as the map are no longer the bytes written as one and its
        // checksum fails. Nothing is read at the boundary the header
        // claims without being checked first.
        let mut moved_dir = blob.clone();
        moved_dir[hdr::DOC_LENGTHS_DIR_OFF..hdr::DOC_LENGTHS_DIR_OFF + U64_BYTES]
            .copy_from_slice(&((dls_off - U32_BYTES) as u64).to_le_bytes());
        let err = FtsReader::open(Bytes::from(moved_dir), json).expect_err("moved directory");
        assert!(
            matches!(
                err,
                FtsError::Read(ReadError::Malformed(_))
                    | FtsError::Read(ReadError::ChecksumMismatch { .. })
            ),
            "expected the moved boundary to be refused, got {err:?}"
        );

        // A document count the region cannot hold. The map's size comes
        // from it, so inflating it claims a region larger than the blob
        // has room for below the directory.
        let mut huge_docs = blob.clone();
        huge_docs[hdr::N_DOCS_OFF..hdr::N_DOCS_OFF + U32_BYTES]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        let err = FtsReader::open(Bytes::from(huge_docs), json).expect_err("impossible map");
        assert!(
            matches!(err, FtsError::Read(ReadError::Malformed(_))),
            "expected a malformed-header failure, got {err:?}"
        );
    }

    /// The map region round-trips for any permutation, at sizes either
    /// side of the block and partition boundaries.
    ///
    /// The map is written as a flat array and read back as one, so a
    /// mistake here is an off-by-one that survives both checksums: the
    /// ids stay in range and the search still answers, just about
    /// different documents. Checking the identity permutation alongside
    /// the scrambled ones keeps the degenerate case honest too, since it
    /// is the one where a bug is invisible to a parity test.
    #[tokio::test]
    async fn a_doc_map_round_trips_for_any_permutation() {
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        for (n_docs, seed) in [(1u32, 1u64), (2, 2), (7, 3), (128, 4), (129, 5), (513, 6)] {
            let mut rng = StdRng::seed_from_u64(seed);
            // Fisher-Yates, so every size gets a genuine permutation
            // rather than a stride that happens to be well behaved.
            let mut map: Vec<u32> = (0..n_docs).collect();
            for i in (1..map.len()).rev() {
                map.swap(i, rng.random_range(0..=i));
            }
            let text = |row: u32| format!("alpha t{} p{}", row % 11, row % 5);

            let mut b = FtsBuilder::new();
            b.register_column("body".into(), false).expect("register");
            for (id, &row) in map.iter().enumerate() {
                b.add_doc(0, id as u32, &text(row)).expect("add doc");
            }
            b.doc_map = Some(map.clone());
            let blob = Bytes::from(b.finish().expect("finish"));
            let r = FtsReader::open(blob, json).expect("open");

            assert!(r.has_doc_map(), "n_docs {n_docs}: the map must survive");
            let doc_map = r.doc_map().expect("an in-memory map is read at open");
            for (id, &row) in map.iter().enumerate() {
                assert_eq!(
                    doc_map.row_of(FtsDocId::new(id as u32)),
                    RowId::new(row),
                    "n_docs {n_docs}: doc id {id} must name row {row}"
                );
            }
            // And the rows a search names are the rows that carry the
            // term, not the blob positions that happen to hold them.
            let mut got: Vec<u32> = r
                .search("body", &["alpha"], n_docs as usize, BoolMode::Or)
                .await
                .expect("search")
                .into_iter()
                .map(|(row, _)| row.get())
                .collect();
            got.sort_unstable();
            assert_eq!(
                got,
                (0..n_docs).collect::<Vec<_>>(),
                "n_docs {n_docs}: every row carries `alpha`"
            );

            // The unranked path promises ascending rows, which on a
            // reordered blob means it must re-sort after translating:
            // the walk emits blob ids in order, and those are a
            // different order.
            let matched = r
                .token_match("body", &["alpha"], BoolMode::Or)
                .await
                .expect("token match")
                .0;
            assert!(
                matched.windows(2).all(|w| w[0] < w[1]),
                "n_docs {n_docs}: unranked rows must come back ascending, got {matched:?}"
            );
            assert_eq!(
                matched.iter().map(|r| r.get()).collect::<Vec<_>>(),
                (0..n_docs).collect::<Vec<_>>(),
                "n_docs {n_docs}: and name every row exactly once"
            );
        }
    }

    /// Smallest read the window source answers with a window onto its
    /// whole backing fetch rather than a copy, the way the block cache
    /// answers a read of a cache block or more.
    const WINDOW_AT_LEAST: u64 = 1024;

    /// Documents in the reordered blob: enough that its doc-id map is the
    /// one read of a lazy open the window source answers with a window.
    const WINDOWED_MAP_DOCS: u32 = 1024;

    /// The fetch a [`WindowSource`] hands out windows onto. Each window
    /// holds one reference to it, so the count on the inner `Arc` says who
    /// still has one.
    struct Backing(Arc<Vec<u8>>);

    impl AsRef<[u8]> for Backing {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    /// A source that answers every read of at least [`WINDOW_AT_LEAST`]
    /// bytes with a window onto one shared fetch, and smaller reads with a
    /// copy, the way the block cache serves a cold read.
    struct WindowSource {
        backing: Arc<Vec<u8>>,
    }

    #[async_trait]
    impl LazyByteSource for WindowSource {
        fn size(&self) -> u64 {
            self.backing.len() as u64
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            let range = start as usize..(start + len) as usize;
            Ok(if len < WINDOW_AT_LEAST {
                Bytes::copy_from_slice(&self.backing[range])
            } else {
                Bytes::from_owner(Backing(Arc::clone(&self.backing))).slice(range)
            })
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// A reader opened over a source that answers big reads with windows
    /// onto a larger fetch keeps none of that fetch alive through its
    /// doc-id map. The window the map arrives in can be the tail of a
    /// fetch many times the map's size, and the reader holds the map for
    /// its whole life, so over a lazy source it takes a copy of the map
    /// alone.
    #[tokio::test]
    async fn a_lazy_reader_keeps_no_window_onto_a_fetch_through_its_doc_map() {
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let map: Vec<u32> = (0..WINDOWED_MAP_DOCS).rev().collect();
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for (id, &row) in map.iter().enumerate() {
            b.add_doc(0, id as u32, &format!("alpha t{}", row % 7))
                .expect("add doc");
        }
        b.doc_map = Some(map.clone());
        let backing = Arc::new(b.finish().expect("finish"));
        assert!(
            u64::from(WINDOWED_MAP_DOCS) * (U32_BYTES as u64) >= WINDOW_AT_LEAST,
            "the map must be big enough to arrive as a window"
        );

        let source: Arc<dyn LazyByteSource> = Arc::new(WindowSource {
            backing: Arc::clone(&backing),
        });
        let reader = FtsReader::open_lazy(source, json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");

        assert!(reader.has_doc_map(), "the map must survive a lazy open");
        let doc_map = reader.ensure_doc_map().await.expect("doc-id map");
        for (id, &row) in map.iter().enumerate() {
            assert_eq!(
                doc_map.row_of(FtsDocId::new(id as u32)),
                RowId::new(row),
                "doc id {id} must name row {row}"
            );
        }
        assert_eq!(
            Arc::strong_count(&backing),
            2,
            "only this test and the source hold the fetch; the reader kept a window onto it"
        );
    }

    /// The ranged union kernel windows on the blob's own ids while
    /// handing back rows, so slicing a reordered blob into windows and
    /// merging must equal the unsliced search.
    ///
    /// This is the one kernel whose input is in blob space and whose
    /// output is in row space at the same time. If the window bounds
    /// were translated, or the hits were not, the union of the slices
    /// would drop or double-count documents that a single call finds.
    #[tokio::test]
    async fn a_sliced_range_union_over_a_reordered_blob_equals_the_unsliced_search() {
        const N_DOCS: u32 = 600;
        const STRIDE: u32 = 137;
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let text = |row: u32| format!("alpha beta t{} t{}", row % 23, row % 31);

        let map: Vec<u32> = (0..N_DOCS).map(|id| (id * STRIDE) % N_DOCS).collect();
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for (id, &row) in map.iter().enumerate() {
            b.add_doc(0, id as u32, &text(row)).expect("add doc");
        }
        b.doc_map = Some(map);
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");

        let terms = ["alpha", "beta"];
        let whole = r
            .search_or_range_pretokenized("body", &terms, N_DOCS as usize, 0, N_DOCS)
            .await
            .expect("unsliced");

        assert_eq!(
            whole.len(),
            N_DOCS as usize,
            "every row carries both terms, so the unsliced search is not empty"
        );

        let mut sliced: Vec<(RowId, f32)> = Vec::new();
        for &(lo, hi) in &[(0u32, 149u32), (149, 400), (400, N_DOCS)] {
            sliced.extend(
                r.search_or_range_pretokenized("body", &terms, N_DOCS as usize, lo, hi)
                    .await
                    .expect("sliced"),
            );
        }

        let key = |v: &mut Vec<(RowId, f32)>| {
            v.sort_by_key(|&(d, _)| d);
            v.iter()
                .map(|&(d, s)| (d.get(), s.to_bits()))
                .collect::<Vec<_>>()
        };
        let mut whole_sorted = whole;
        assert_eq!(
            key(&mut sliced),
            key(&mut whole_sorted),
            "the windows must partition the blob exactly once"
        );
    }

    /// Ranked results with pruning live (`k` far below the match count).
    async fn top(r: &FtsReader, terms: &[&str], k: usize) -> Vec<(RowId, f32)> {
        r.search("body", terms, k, BoolMode::Or)
            .await
            .expect("search")
    }

    #[tokio::test]
    async fn null_rows_change_neither_idf_nor_the_average() {
        // The same documents with and without null rows interleaved must
        // score identically: the collection size idf uses and the
        // average length both count documents that carry tokens. Doc
        // ids differ (nulls occupy rows), so compare by score sequence.
        let json = tied_corpus(false).1;
        let dense = FtsReader::open(tied_corpus(false).0, json).expect("open");
        let sparse = FtsReader::open(tied_corpus(true).0, json).expect("open");
        assert_eq!(
            sparse.columns[0].scored_doc_count(),
            dense.columns[0].scored_doc_count()
        );
        assert_eq!(sparse.columns[0].avgdl(), dense.columns[0].avgdl());
        for terms in [
            &["common"][..],
            &["common", "shared"][..],
            &["gamma", "beta"][..],
        ] {
            let a: Vec<(RowId, f32)> = top(&dense, terms, 20).await;
            let b: Vec<(RowId, f32)> = top(&sparse, terms, 20).await;
            let a_docs: Vec<u32> = a.iter().map(|(d, _)| d.get()).collect();
            let b_docs: Vec<u32> = b.iter().map(|(d, _)| d.get() / 2).collect();
            assert_eq!(
                a_docs, b_docs,
                "{terms:?}: same documents in the same order"
            );
            let a_scores: Vec<f32> = a.iter().map(|(_, s)| *s).collect();
            let b_scores: Vec<f32> = b.iter().map(|(_, s)| *s).collect();
            assert_eq!(a_scores, b_scores, "{terms:?}: same scores");
        }
    }

    #[test]
    fn a_chopped_run_counts_every_piece_toward_the_document_length() {
        // A 511-character run is three tokens, not one: the length that
        // enters normalization is the truthful one, and the run is no
        // longer the "shortest document in the corpus".
        let run = "a".repeat(511);
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        b.add_doc(0, 0, &run).expect("doc 0");
        b.add_doc(0, 1, &format!("{run} b")).expect("doc 1");
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        assert_eq!(r.read_doc_lengths(0).expect("doc lengths"), vec![3, 4]);
    }

    #[test]
    fn open_accepts_valid_blob() {
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open should succeed");
        assert_eq!(r.n_docs(), 3);
        assert!(r.n_terms() > 0);
        assert_eq!(r.fts_columns().collect::<Vec<_>>(), vec!["body"]);
    }

    #[test]
    fn for_each_term_posting_round_trips_doc_ids_and_tfs() {
        use std::collections::BTreeMap;
        // Docs (from build_blob): 0 "rust async runtime", 1 "tokio is a rust
        // runtime", 2 "java spring boot".
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");

        let mut got: BTreeMap<Vec<u8>, Vec<(u32, u32)>> = BTreeMap::new();
        r.for_each_term_posting(0, |term, doc_id, tf, positions| {
            assert!(
                positions.is_empty(),
                "non-positional column yields no positions"
            );
            got.entry(term.to_vec()).or_default().push((doc_id, tf));
            Ok(())
        })
        .expect("stream postings");

        // doc_ids ascending within each term's list.
        for postings in got.values() {
            assert!(
                postings.windows(2).all(|w| w[0].0 < w[1].0),
                "doc_ids must be ascending"
            );
        }
        let t = |s: &str| s.as_bytes().to_vec();
        assert_eq!(
            got.get(&t("rust")).expect("term streamed").as_slice(),
            &[(0, 1), (1, 1)]
        );
        assert_eq!(
            got.get(&t("runtime")).expect("term streamed").as_slice(),
            &[(0, 1), (1, 1)]
        );
        assert_eq!(
            got.get(&t("async")).expect("term streamed").as_slice(),
            &[(0, 1)]
        );
        assert_eq!(
            got.get(&t("tokio")).expect("term streamed").as_slice(),
            &[(1, 1)]
        );
        assert_eq!(
            got.get(&t("java")).expect("term streamed").as_slice(),
            &[(2, 1)]
        );
        assert_eq!(
            got.get(&t("boot")).expect("term streamed").as_slice(),
            &[(2, 1)]
        );
        // Every stored term was streamed exactly once.
        assert_eq!(got.len() as u32, r.n_terms());
    }

    #[test]
    fn for_each_term_posting_round_trips_positions() {
        use std::collections::BTreeMap;
        // doc 0 "a b a", doc 1 "b a c". "a"/"b" are df=2 (PFOR path); "c" is
        // df=1 (inline path). Positions are token offsets within each doc.
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), true)
            .expect("register positional column");
        b.add_doc(0, 0, "a b a").expect("add doc 0");
        b.add_doc(0, 1, "b a c").expect("add doc 1");
        let bytes = b.finish().expect("finish");
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true}]"#;
        let r = FtsReader::open(Bytes::from(bytes), json).expect("open");

        let mut got: BTreeMap<Vec<u8>, Vec<(u32, u32, Vec<u32>)>> = BTreeMap::new();
        r.for_each_term_posting(0, |term, doc_id, tf, positions| {
            got.entry(term.to_vec())
                .or_default()
                .push((doc_id, tf, positions.to_vec()));
            Ok(())
        })
        .expect("stream positional postings");

        let t = |s: &str| s.as_bytes().to_vec();
        // PFOR positional: multi-doc terms, tf and positions per doc.
        assert_eq!(
            got.get(&t("a")).expect("term streamed").as_slice(),
            &[(0, 2, vec![0, 2]), (1, 1, vec![1])]
        );
        assert_eq!(
            got.get(&t("b")).expect("term streamed").as_slice(),
            &[(0, 1, vec![1]), (1, 1, vec![0])]
        );
        // Inline positional (df=1): the single position comes from the slot.
        assert_eq!(
            got.get(&t("c")).expect("term streamed").as_slice(),
            &[(1, 1, vec![2])]
        );
    }

    /// The header walk states, for every term, the number of documents the
    /// full walk visits for it, over inline, short and long terms, and a
    /// term it is told to skip is not counted.
    #[test]
    fn for_each_term_df_matches_the_full_walk_and_skips_terms() {
        const N_DOCS: u32 = 700;
        let mut b = FtsBuilder::new();
        b.register_column("pos".into(), true).expect("register");
        b.register_column("flat".into(), false).expect("register");
        for i in 0..N_DOCS {
            let mut text = format!("every every u{i}");
            if i.is_multiple_of(3) {
                text.push_str(" some");
            }
            if i.is_multiple_of(50) {
                text.push_str(" few");
            }
            b.add_doc(0, i, &text).expect("add pos");
            b.add_doc(1, i, &text).expect("add flat");
        }
        let bytes = b.finish().expect("finish");
        let json = r#"[{"name":"pos","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true},{"name":"flat","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(Bytes::from(bytes), json).expect("open");
        for column_id in 0..2 {
            let mut counted: Vec<(Vec<u8>, u32)> = Vec::new();
            r.for_each_term_posting(column_id, |term, _, _, _| {
                match counted.last_mut() {
                    Some((last, n)) if last.as_slice() == term => *n += 1,
                    _ => counted.push((term.to_vec(), 1)),
                }
                Ok(())
            })
            .expect("full walk");
            let mut stated: Vec<(Vec<u8>, u32)> = Vec::new();
            r.for_each_term_df(
                column_id,
                |term| Some(term.to_vec()),
                |term, df| stated.push((term.clone(), df)),
            )
            .expect("header walk");
            assert_eq!(
                stated, counted,
                "column {column_id}: same counts, same order"
            );
            // The fixture reaches every entry kind: inline (one document),
            // short (a few), and long over more than one block.
            let df_of = |term: &[u8]| counted.iter().find(|(t, _)| t == term).map(|&(_, n)| n);
            assert_eq!(df_of(b"u7"), Some(1), "an inline term");
            assert!(
                df_of(b"few").is_some_and(|n| n > 1 && n <= SHORT_MAX_DF as u32),
                "a short term"
            );
            assert!(
                df_of(b"every").is_some_and(|n| n > BLOCK_LEN as u32),
                "a long term over several blocks"
            );

            let skipped = b"some".as_slice();
            let mut kept: Vec<Vec<u8>> = Vec::new();
            r.for_each_term_df(
                column_id,
                |term| (term != skipped).then(|| term.to_vec()),
                |term, _| kept.push(term.clone()),
            )
            .expect("header walk with a skip");
            assert!(!kept.iter().any(|t| t == skipped));
            assert_eq!(kept.len(), counted.len() - 1);
        }
    }

    /// The doc-only walk visits exactly the `(term, doc)` pairs the full
    /// walk does, in the same order, over inline, short and long terms
    /// (long ones dense enough for bitset blocks) on a positional and a
    /// plain column; and a term it is told to skip contributes no doc.
    #[test]
    fn for_each_term_doc_matches_the_full_walk_and_skips_terms() {
        const N_DOCS: u32 = 700;
        let mut b = FtsBuilder::new();
        b.register_column("pos".into(), true).expect("register");
        b.register_column("flat".into(), false).expect("register");
        for i in 0..N_DOCS {
            // `every` is long and dense, `some` long and sparse, `few`
            // short, `u{i}` inline.
            let mut text = format!("every every u{i}");
            if i.is_multiple_of(3) {
                text.push_str(" some");
            }
            if i.is_multiple_of(50) {
                text.push_str(" few");
            }
            b.add_doc(0, i, &text).expect("add pos");
            b.add_doc(1, i, &text).expect("add flat");
        }
        let bytes = b.finish().expect("finish");
        let json = r#"[{"name":"pos","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true},{"name":"flat","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(Bytes::from(bytes), json).expect("open");
        for column_id in 0..2 {
            let mut full: Vec<(Vec<u8>, u32)> = Vec::new();
            r.for_each_term_posting(column_id, |term, doc, _, _| {
                full.push((term.to_vec(), doc));
                Ok(())
            })
            .expect("full walk");
            let mut docs_only: Vec<(Vec<u8>, u32)> = Vec::new();
            r.for_each_term_doc(
                column_id,
                |term| Some(term.to_vec()),
                |term, doc| {
                    docs_only.push((term.clone(), doc));
                },
            )
            .expect("doc-only walk");
            assert_eq!(
                docs_only, full,
                "column {column_id}: same pairs, same order"
            );

            let skipped = b"some".as_slice();
            let mut kept: Vec<(Vec<u8>, u32)> = Vec::new();
            r.for_each_term_doc(
                column_id,
                |term| (term != skipped).then(|| term.to_vec()),
                |term, doc| kept.push((term.clone(), doc)),
            )
            .expect("walk with a skip");
            let expected: Vec<(Vec<u8>, u32)> =
                full.into_iter().filter(|(t, _)| t != skipped).collect();
            assert_eq!(
                kept, expected,
                "column {column_id}: a skipped term has no docs"
            );
        }
    }

    #[test]
    fn add_prebuilt_term_posting_round_trips_read_to_write() {
        use std::collections::BTreeMap;
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true}]"#;

        // Build A from text.
        let mut a = FtsBuilder::new();
        a.register_column("body".into(), true).expect("register a");
        a.add_doc(0, 0, "a b a").expect("a doc 0");
        a.add_doc(0, 1, "b a c").expect("a doc 1");
        let ra = FtsReader::open(Bytes::from(a.finish().expect("finish a")), json).expect("open a");

        // Build B by streaming A's postings straight into the prebuilt path —
        // no re-tokenization. Doc lengths carried over ("a b a"/"b a c" = 3/3).
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), true).expect("register b");
        ra.for_each_term_posting(0, |term, doc_id, tf, positions| {
            let term_str = std::str::from_utf8(term).expect("utf8 term");
            b.add_prebuilt_term_posting(0, term_str, FtsDocId::new(doc_id), tf, positions)
                .expect("prebuilt push");
            Ok(())
        })
        .expect("feed prebuilt postings");
        b.append_prebuilt_doc_lengths(0, &ra.read_doc_lengths(0).expect("doc lengths"));
        let rb = FtsReader::open(Bytes::from(b.finish().expect("finish b")), json).expect("open b");

        // The two readers must expose identical postings (doc_ids, tfs,
        // positions) for every term.
        let collect = |r: &FtsReader| {
            let mut m: BTreeMap<Vec<u8>, Vec<(u32, u32, Vec<u32>)>> = BTreeMap::new();
            r.for_each_term_posting(0, |t, d, tf, p| {
                m.entry(t.to_vec()).or_default().push((d, tf, p.to_vec()));
                Ok(())
            })
            .expect("collect");
            m
        };
        assert_eq!(
            collect(&ra),
            collect(&rb),
            "prebuilt-fed postings must match"
        );
        assert_eq!(rb.n_docs(), 2);
        assert_eq!(rb.n_terms(), ra.n_terms());
    }

    #[test]
    fn add_prebuilt_term_posting_spilled_round_trips() {
        use std::collections::BTreeMap;
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true}]"#;

        let mut a = FtsBuilder::new();
        a.register_column("body".into(), true).expect("register a");
        a.add_doc(0, 0, "a b c a").expect("a doc 0");
        a.add_doc(0, 1, "b c d").expect("a doc 1");
        a.add_doc(0, 2, "a d e").expect("a doc 2");
        let ra = FtsReader::open(Bytes::from(a.finish().expect("finish a")), json).expect("open a");

        // Force the spilled accumulator with a 1-byte threshold: the first
        // prebuilt push spills the column, so the rest exercise the transition
        // + push_prebuilt_spilled (partition + position-blob writes).
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), true).expect("register b");
        b.set_spill_threshold_bytes(1);
        ra.for_each_term_posting(0, |term, doc_id, tf, positions| {
            let term_str = std::str::from_utf8(term).expect("utf8 term");
            b.add_prebuilt_term_posting(0, term_str, FtsDocId::new(doc_id), tf, positions)
                .expect("prebuilt push (spilled)");
            Ok(())
        })
        .expect("feed prebuilt postings");
        b.append_prebuilt_doc_lengths(0, &ra.read_doc_lengths(0).expect("doc lengths"));
        let rb = FtsReader::open(Bytes::from(b.finish().expect("finish b")), json).expect("open b");

        let collect = |r: &FtsReader| {
            let mut m: BTreeMap<Vec<u8>, Vec<(u32, u32, Vec<u32>)>> = BTreeMap::new();
            r.for_each_term_posting(0, |t, d, tf, p| {
                m.entry(t.to_vec()).or_default().push((d, tf, p.to_vec()));
                Ok(())
            })
            .expect("collect");
            m
        };
        assert_eq!(
            collect(&ra),
            collect(&rb),
            "spilled prebuilt-fed postings must match a fresh build"
        );
        assert_eq!(rb.n_docs(), 3);
        assert_eq!(rb.n_terms(), ra.n_terms());
    }

    /// A `V7` blob stores each length in two bytes, saturating: a document
    /// past 65,535 tokens reads back at the cap, the exact total still
    /// feeds the average, and the doc is scored and found like any other
    /// (its stored bound and its bucket both come from the saturated
    /// length, so the block skip cannot drop it).
    #[tokio::test]
    async fn doc_lengths_store_in_two_bytes_and_saturate() {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        let long = "tok ".repeat(70_000);
        b.add_doc(0, 0, &long).expect("long doc");
        b.add_doc(0, 1, "tok tok tok").expect("short doc");
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        assert_eq!(
            r.read_doc_lengths(0).expect("doc lengths"),
            vec![format::fts::DOC_LENGTH_STORED_MAX, 3]
        );
        assert_eq!(
            r.columns[0].doc_lengths_range.len(),
            2 * format::fts::DOC_LENGTH_BYTES
        );
        let hits = r
            .search("body", &["tok"], 10, BoolMode::Or)
            .await
            .expect("search");
        let mut ids: Vec<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![0, 1]);
    }

    #[test]
    fn read_doc_lengths_returns_token_counts() {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        b.add_doc(0, 0, "a b a").expect("doc 0"); // 3 tokens
        b.add_doc(0, 1, "b a c d").expect("doc 1"); // 4 tokens
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        assert_eq!(r.read_doc_lengths(0).expect("doc lengths"), vec![3, 4]);
    }

    #[test]
    fn declared_bm25_params_round_trip_through_the_column_entry() {
        // A column whose entry records a non-standard pair: the reader
        // must score with what the file says, never with the crate
        // default, because the stored bounds were baked at that pair.
        let mut b = FtsBuilder::new();
        b.register_column_with_tokenizer(
            "body".into(),
            false,
            Arc::new(StandardTokenizer),
            bm25::Bm25Params::new(1.4, 0.6),
        )
        .expect("register");
        b.add_doc(0, 0, "a b a").expect("doc 0");
        b.add_doc(0, 1, "b a c d").expect("doc 1");
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.4,"b":0.6}]"#;
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        assert_eq!(r.columns[0].params, bm25::Bm25Params::new(1.4, 0.6));
        assert_ne!(r.columns[0].params, bm25::Bm25Params::STANDARD);
    }

    #[test]
    fn norm_table_is_built_from_the_declared_pair() {
        // The per-doc buckets are lengths (parameter-free); the 256-entry
        // decode table is where the parameters live. Two readers over the
        // same corpus at different pairs must therefore disagree on the
        // norm and agree on nothing else being different.
        let build = |params: bm25::Bm25Params| {
            let mut b = FtsBuilder::new();
            b.register_column_with_tokenizer(
                "body".into(),
                false,
                Arc::new(StandardTokenizer),
                params,
            )
            .expect("register");
            b.add_doc(0, 0, "a b a").expect("doc 0");
            b.add_doc(0, 1, "b a c d e f g h").expect("doc 1");
            b.finish().expect("finish")
        };

        let std_json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let alt_json = r#"[{"name":"body","tokenizer":"standard","k1":1.4,"b":0.6}]"#;
        let std_reader = FtsReader::open(Bytes::from(build(bm25::Bm25Params::STANDARD)), std_json)
            .expect("open standard");
        let alt_reader = FtsReader::open(
            Bytes::from(build(bm25::Bm25Params::new(1.4, 0.6))),
            alt_json,
        )
        .expect("open alt");

        let std_norm = std_reader.columns[0].dl_norm_k1().get(1);
        let alt_norm = alt_reader.columns[0].dl_norm_k1().get(1);
        assert_ne!(
            std_norm, alt_norm,
            "the decode table must reflect the declared pair"
        );
        // And each matches the closed form for its own pair, against the
        // quantized length the scorer actually sees.
        let dl = bm25::stored_len(8);
        let avgdl = std_reader.columns[0].avgdl();
        assert!((std_norm - bm25::Bm25Params::STANDARD.dl_norm_k1(dl, avgdl)).abs() < 1e-6);
        assert!((alt_norm - bm25::Bm25Params::new(1.4, 0.6).dl_norm_k1(dl, avgdl)).abs() < 1e-6);
    }

    #[test]
    fn bound_scale_is_one_for_the_same_pair_and_above_one_otherwise() {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for d in 0..64u32 {
            let words = (d % 30) + 1;
            let text: String = (0..words).map(|w| format!("t{w} ")).collect();
            b.add_doc(0, d, text.trim()).expect("add doc");
        }
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        let col = &r.columns[0];
        let baked = col.params;

        assert_eq!(
            col.dl_norm_k1().bound_scale(col.dl_norm_k1(), baked, baked),
            1.0,
            "no correction when the query scores at the baked pair"
        );

        for (k1, b_param) in [(1.4_f32, 0.75_f32), (0.9, 0.75), (1.2, 0.4), (1.2, 0.0)] {
            let query = bm25::Bm25Params::new(k1, b_param);
            let other = col.dl_norm_k1().rescored(col.avgdl(), query);
            let r_factor = col.dl_norm_k1().bound_scale(&other, baked, query);
            assert!(
                r_factor >= 1.0,
                "the factor must never shrink a bound: {k1}/{b_param} gave {r_factor}"
            );
        }
    }

    #[test]
    fn bound_scale_keeps_the_bound_above_every_rescored_score() {
        // The property the whole correction rests on: for any (tf, dl) in
        // the column, R * score_at(baked) >= score_at(query). Checked
        // against the closed form over the corpus's own length range
        // rather than a hand-picked case.
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for d in 0..128u32 {
            let words = (d % 50) + 1;
            let text: String = (0..words).map(|w| format!("t{w} ")).collect();
            b.add_doc(0, d, text.trim()).expect("add doc");
        }
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        let col = &r.columns[0];
        let baked = col.params;
        let avgdl = col.avgdl();

        for (k1, b_param) in [
            (1.4_f32, 0.75_f32),
            (0.5, 0.75),
            (2.0, 0.75),
            (1.2, 0.0),
            (1.2, 1.0),
            (0.5, 0.2),
            (2.0, 1.0),
        ] {
            let query = bm25::Bm25Params::new(k1, b_param);
            let other = col.dl_norm_k1().rescored(avgdl, query);
            let r_factor = col.dl_norm_k1().bound_scale(&other, baked, query);
            for dl in 1..=50u32 {
                for tf in [1u32, 2, 3, 7, 20, 100] {
                    let idf = 1.0_f32;
                    let at_baked = bm25::score(idf, tf, bm25::stored_len(dl), avgdl, baked);
                    let at_query = bm25::score(idf, tf, bm25::stored_len(dl), avgdl, query);
                    assert!(
                        r_factor * at_baked >= at_query - 1e-6,
                        "R={r_factor} too small for k1={k1} b={b_param} tf={tf} dl={dl}: \
                         {} vs {}",
                        r_factor * at_baked,
                        at_query
                    );
                }
            }
        }
    }

    /// The end-to-end guarantee behind the correction factor: scoring
    /// with an override must produce exactly what a file *built* at
    /// those parameters produces. Scores never depend on which pair the
    /// bounds were baked at — only pruning does — so any divergence
    /// means a bound was left too small and a qualifying document was
    /// skipped.
    #[tokio::test]
    async fn an_override_scores_identically_to_a_file_baked_at_that_pair() {
        let corpus: Vec<String> = (0..400u32)
            .map(|d| {
                let words = (d % 37) + 1;
                let mut text: String = (0..words).map(|w| format!("t{} ", w % 11)).collect();
                if d % 3 == 0 {
                    text.push_str("common ");
                }
                if d % 29 == 0 {
                    text.push_str("rare ");
                }
                text.trim().to_string()
            })
            .collect();

        let build = |params: bm25::Bm25Params| {
            let mut b = FtsBuilder::new();
            b.register_column_with_tokenizer(
                "body".into(),
                false,
                Arc::new(StandardTokenizer),
                params,
            )
            .expect("register");
            for (i, t) in corpus.iter().enumerate() {
                b.add_doc(0, i as u32, t).expect("add doc");
            }
            Bytes::from(b.finish().expect("finish"))
        };

        for (k1, b_param) in [(1.4_f32, 0.6_f32), (0.5, 0.9), (2.0, 0.2), (1.2, 0.0)] {
            let params = bm25::Bm25Params::new(k1, b_param);
            let json_std = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
            let json_alt = format!(
                r#"[{{"name":"body","tokenizer":"standard","k1":{k1:?},"b":{b_param:?}}}]"#
            );

            let baked_standard =
                FtsReader::open(build(bm25::Bm25Params::STANDARD), json_std).expect("open std");
            let baked_at_params = FtsReader::open(build(params), &json_alt).expect("open alt");
            // Same query parameters, reached two ways: an override on a
            // file baked at the standard pair, and a file baked at the
            // pair itself.
            let overridden = baked_standard.with_bm25_override(params);

            for terms in [
                &["common"][..],
                &["rare"][..],
                &["common", "rare"][..],
                &["t0", "t1", "common"][..],
            ] {
                for k in [1usize, 10, 100] {
                    let a = overridden
                        .search("body", terms, k, BoolMode::Or)
                        .await
                        .expect("override search");
                    let b = baked_at_params
                        .search("body", terms, k, BoolMode::Or)
                        .await
                        .expect("baked search");
                    assert_eq!(
                        a.len(),
                        b.len(),
                        "hit count diverged for {terms:?} k={k} at k1={k1} b={b_param}"
                    );
                    for ((da, sa), (db, sb)) in a.iter().zip(b.iter()) {
                        assert_eq!(
                            da, db,
                            "doc order diverged for {terms:?} k={k} at k1={k1} b={b_param}"
                        );
                        assert!(
                            (sa - sb).abs() < 1e-4,
                            "score diverged for doc {da} on {terms:?} at k1={k1} b={b_param}: \
                             {sa} vs {sb}"
                        );
                    }
                }
            }
        }
    }

    /// An override equal to what the column already declares is a no-op:
    /// no rescaled table, no correction factor.
    #[test]
    fn an_override_matching_the_declared_pair_changes_nothing() {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        b.add_doc(0, 0, "a b a").expect("doc 0");
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        let same = r.with_bm25_override(bm25::Bm25Params::STANDARD);
        assert_eq!(same.columns[0].bound_scale(), 1.0);
        assert_eq!(same.columns[0].params, r.columns[0].params);
    }

    #[test]
    fn open_rejects_bad_magic() {
        let (mut blob_vec, json) = build_blob();
        let mut bytes = blob_vec.to_vec();
        bytes[0] = b'X';
        blob_vec = Bytes::from(bytes);
        let err = FtsReader::open(blob_vec, &json).expect_err("expected error");
        assert!(matches!(err, FtsError::Read(ReadError::BadMagic { .. })));
    }

    #[test]
    fn open_rejects_short_blob() {
        let err = FtsReader::open(Bytes::from(vec![0u8; 8]), "[]").expect_err("expected error");
        assert!(matches!(err, FtsError::Read(_)));
    }

    #[test]
    fn open_rejects_columns_json_mismatch() {
        let (blob, _) = build_blob();
        // Header says n_columns=1; pass a 2-column JSON.
        let bad_json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75},{"name":"title","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let err = FtsReader::open(blob, bad_json).expect_err("expected error");
        assert!(matches!(err, FtsError::Read(ReadError::Malformed(_))));
    }

    #[test]
    fn df1_terms_take_the_inline_form_and_others_do_not() {
        // A df=1 term (tf 1) is an inline dictionary entry; df ≥ 2 terms
        // are postings-form entries (short here — they fit one block).
        let (blob, json) = build_mixed_df_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        let dict_bytes = r.dict_bytes().expect("dict");
        let dict = FtsReader::open_dict(&dict_bytes).expect("open dict");

        for term in ["common", "rust"] {
            match dict.lookup(&make_key("body", term)).expect("in dict") {
                DictEntry::Pfor { short, .. } => assert!(short, "{term}: df ≥ 2 in one block"),
                DictEntry::Inline { .. } => panic!("{term}: df ≥ 2 must not inline"),
            }
        }
        for (term, doc_id) in [("uniqzero", 0u32), ("uniqtwo", 2u32)] {
            match dict.lookup(&make_key("body", term)).expect("in dict") {
                DictEntry::Inline { doc_id: d, tf } => {
                    assert_eq!(d, doc_id);
                    assert_eq!(tf, 1);
                }
                DictEntry::Pfor { .. } => panic!("{term}: df=1 must inline"),
            }
        }
    }

    #[test]
    fn df1_inline_path_skips_postings_region_writes() {
        // A blob with only df=1 terms should produce a much smaller
        // postings region than a blob with the same term count but
        // df ≥ 2 — the inline form writes nothing for df=1.

        let mut b_inline = FtsBuilder::new();
        b_inline
            .register_column("body".into(), false)
            .expect("register column");
        for i in 0..20 {
            b_inline
                .add_doc(0, i, &format!("uniq{i:03}"))
                .expect("add doc");
        }
        let blob_inline = b_inline.finish().expect("finish inline");

        let mut b_pfor = FtsBuilder::new();
        b_pfor
            .register_column("body".into(), false)
            .expect("register column");
        // Same 20 terms but all appearing in every doc → df = 20 → PFOR.
        for i in 0..20 {
            let text = (0..20)
                .map(|j| format!("uniq{j:03}"))
                .collect::<Vec<_>>()
                .join(" ");
            b_pfor.add_doc(0, i, &text).expect("add doc");
        }
        let blob_pfor = b_pfor.finish().expect("finish pfor");

        // Extract postings-region sizes from the headers.
        let postings_off_i = u64::from_le_bytes(
            blob_inline[32..40]
                .try_into()
                .expect("postings_off_i slice is 8 bytes"),
        ) as usize;
        // The postings region ends where the positions region begins
        // (header bytes [48..56]).
        let positions_off_i = u64::from_le_bytes(
            blob_inline[48..56]
                .try_into()
                .expect("positions_off_i slice is 8 bytes"),
        ) as usize;
        let postings_size_inline = positions_off_i - postings_off_i;

        let postings_off_p = u64::from_le_bytes(
            blob_pfor[32..40]
                .try_into()
                .expect("postings_off_p slice is 8 bytes"),
        ) as usize;
        let positions_off_p = u64::from_le_bytes(
            blob_pfor[48..56]
                .try_into()
                .expect("positions_off_p slice is 8 bytes"),
        ) as usize;
        let postings_size_pfor = positions_off_p - postings_off_p;

        // Inline-only blob's postings region holds just the trailing
        // CRC32 (4 B). The df=20 blob holds 20 short-form terms (a varint
        // df, a 3-byte tf bitmap, 20 group-varint deltas ≈ 29 B each).
        assert_eq!(
            postings_size_inline, 4,
            "all-df=1 postings region should hold only the trailing CRC32; \
             got {postings_size_inline} bytes"
        );
        assert!(
            postings_size_pfor > 20 * 20,
            "df=20 postings region should be hundreds of bytes; got {postings_size_pfor}"
        );
    }

    #[test]
    fn iter_column_terms_lists_every_term_in_lex_order() {
        // build_blob plants the union of tokens across the 3 docs.
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        let terms: Vec<String> = r
            .iter_column_terms("body")
            .expect("iter terms")
            .into_iter()
            .map(|b| String::from_utf8(b).expect("utf8"))
            .collect();
        // Dictionary iteration is lex-ordered.
        let mut sorted = terms.clone();
        sorted.sort();
        assert_eq!(terms, sorted, "terms must be in lex order");
        for expected in [
            "rust", "async", "runtime", "tokio", "java", "spring", "boot",
        ] {
            assert!(terms.contains(&expected.to_string()), "missing {expected}");
        }
    }

    #[test]
    fn iter_column_terms_unknown_column_is_empty() {
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        assert!(r.iter_column_terms("nope").expect("ok").is_empty());
    }

    #[test]
    fn iter_terms_with_prefix_bounds_the_walk() {
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        // "runtime" begins with "run"; nothing else does.
        let terms: Vec<String> = r
            .iter_terms_with_prefix("body", b"run")
            .expect("prefix walk")
            .into_iter()
            .map(|b| String::from_utf8(b).expect("utf8"))
            .collect();
        assert_eq!(terms, vec!["runtime".to_string()]);
        // A prefix that matches nothing returns empty.
        assert!(
            r.iter_terms_with_prefix("body", b"zzz")
                .expect("prefix walk")
                .is_empty()
        );
    }

    /// A scan's top-k heap is preallocated for the docs it can actually
    /// rank: the whole superfile un-ranged, the window's width when
    /// ranged. Sizing a ranged scan by `n_docs` is what made a sliced
    /// fan-out preallocate one whole-superfile heap per slice.
    #[test]
    fn top_k_capacity_is_scoped_to_the_range_the_scan_visits() {
        /// Docs in the notional superfile.
        const N_DOCS: u64 = 1_000_000;
        /// Result size large enough that the scope, not `k`, is the cap.
        const BIG_K: usize = N_DOCS as usize;

        // Un-ranged: scope is the whole superfile.
        assert_eq!(top_k_initial_capacity(BIG_K, N_DOCS, None), N_DOCS as usize);
        // Ranged: scope is the window, not the file — an eighth of the
        // doc space preallocates an eighth of the slots.
        let eighth = (N_DOCS / 8) as u32;
        assert_eq!(
            top_k_initial_capacity(BIG_K, N_DOCS, Some((0, eighth))),
            eighth as usize
        );
        assert_eq!(
            top_k_initial_capacity(BIG_K, N_DOCS, Some((eighth, 2 * eighth))),
            eighth as usize
        );
        // A window wider than the file (un-ranged callers pass
        // `[0, u32::MAX)`) collapses back to the whole-superfile scope.
        assert_eq!(
            top_k_initial_capacity(BIG_K, N_DOCS, Some((0, u32::MAX))),
            N_DOCS as usize
        );
        // Small `k` still wins over the scope, and the floor is 1 slot so
        // a `k = 0` or empty-range caller never asks for a zero-capacity
        // heap.
        assert_eq!(top_k_initial_capacity(10, N_DOCS, Some((0, eighth))), 10);
        assert_eq!(top_k_initial_capacity(0, N_DOCS, None), 1);
        assert_eq!(top_k_initial_capacity(BIG_K, N_DOCS, Some((5, 5))), 1);
        // `k = usize::MAX` (`search_multi`) is capped by the scope, never
        // turned into an unservable allocation.
        assert_eq!(
            top_k_initial_capacity(usize::MAX, N_DOCS, None),
            N_DOCS as usize
        );
    }

    #[test]
    fn read_u32_le_and_u64_le_decode_little_endian() {
        let b32 = [0x78, 0x56, 0x34, 0x12];
        assert_eq!(read_u32_le(&b32), 0x1234_5678);
        let b64 = [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(read_u64_le(&b64), 1);
    }

    #[test]
    fn the_count_walk_takes_the_heap_only_when_rescans_outnumber_heap_steps() {
        // 1M docs is 245 windows. 5000 single-doc terms: 5000 rescans of
        // 245 windows against 5000 heap steps of 13 → heap.
        assert!(or_count_prefers_heap(5000, 5000, 1_000_000));
        // Ten terms of 10k postings each: 10 rescans of 245 windows
        // against 100k heap steps of 4 → windowed.
        assert!(!or_count_prefers_heap(10, 100_000, 1_000_000));
        // Below the term threshold the windowed walk is kept however
        // sparse the union.
        assert!(!or_count_prefers_heap(OR_HEAP_MIN_TERMS - 1, 7, 1_000_000));
        // One window: 1000 single-doc terms in 3000 docs are rescanned
        // once, against 1000 heap steps of 10 → windowed.
        assert!(!or_count_prefers_heap(1000, 1000, 3_000));
    }

    #[test]
    fn the_match_walk_takes_the_heap_only_for_a_sparse_union() {
        // The unions measured through `token_match` on 1M docs, each routed
        // to the walk that ran it faster. Eight common terms in ~30% of the
        // docs each: 2.4M postings × 4 heap steps against 8 rescans of the
        // 1M docs → rescan; ten likewise.
        assert!(!or_walk_prefers_heap(8, 2_400_000, 1_000_000));
        assert!(!or_walk_prefers_heap(10, 3_000_000, 1_000_000));
        // Forty mid terms in ~1% each: 400k postings × 6 against 40
        // rescans of the 400k postings → heap; 5000 single-doc ids too.
        assert!(or_walk_prefers_heap(40, 400_000, 1_000_000));
        assert!(or_walk_prefers_heap(5000, 5000, 1_000_000));
        // Below the term threshold the rescan is kept however sparse.
        assert!(!or_walk_prefers_heap(OR_HEAP_MIN_TERMS - 1, 7, 1_000_000));
    }

    #[test]
    fn dominant_anchor_routes_at_the_dominance_boundary() {
        // The union count anchors on a term only when its df is at least
        // OR_COUNT_ANCHOR_DOMINANCE× the others' combined df. Pin the
        // routing at the boundary (values chosen against the 8× default).
        let k = OR_COUNT_ANCHOR_DOMINANCE;
        // Exactly N× the rest → dominates (the boundary is inclusive).
        assert_eq!(dominant_anchor_of_dfs([100 * k, 100]), Some(0));
        // One below the boundary → no anchor, fall back to windowed.
        assert_eq!(dominant_anchor_of_dfs([100 * k - 1, 100]), None);
        // The anchor is the max-df term wherever it sits.
        assert_eq!(dominant_anchor_of_dfs([100, 100 * k]), Some(1));
        // Single term → no anchor (its count is just its df).
        assert_eq!(dominant_anchor_of_dfs([100 * k]), None);
        // Two-way tie → neither dominates.
        assert_eq!(dominant_anchor_of_dfs([500, 500]), None);
        // Dominance is measured against the *sum* of the others, not the
        // largest single other: 8×(100+100)=1600 > 1500, so no anchor.
        assert_eq!(dominant_anchor_of_dfs([1500, 100, 100]), None);
        // …and just clears when the sum is small enough.
        assert_eq!(dominant_anchor_of_dfs([100 * k, 60, 40]), Some(0));
        // Empty → no anchor.
        assert_eq!(dominant_anchor_of_dfs([0u64; 0]), None);
    }

    #[test]
    fn top_k_keeps_highest_scores_with_doc_id_tiebreak() {
        let mut scores: FxHashMap<RowId, f32> = FxHashMap::default();
        scores.insert(RowId::new(0), 1.0);
        scores.insert(RowId::new(1), 3.0);
        scores.insert(RowId::new(2), 2.0);
        scores.insert(RowId::new(3), 3.0); // tie with row 1 on score 3.0
        let out = top_k(scores, 2);
        // Descending score; ties broken by ascending row ⇒ row 1 before 3.
        assert_eq!(out, vec![(RowId::new(1), 3.0), (RowId::new(3), 3.0)]);
    }

    #[test]
    fn top_k_smaller_than_k_returns_all_sorted() {
        let mut scores: FxHashMap<RowId, f32> = FxHashMap::default();
        scores.insert(RowId::new(5), 2.0);
        scores.insert(RowId::new(9), 5.0);
        let out = top_k(scores, 10);
        assert_eq!(out, vec![(RowId::new(9), 5.0), (RowId::new(5), 2.0)]);
    }

    /// A lazy source that records every range it serves.
    #[derive(Debug)]
    struct RecordingSource {
        inner: BytesLazyByteSource,
        ranges: Mutex<Vec<(u64, u64)>>,
    }
    /// The bytes a lazy reader fetches to score `column`: the bucket array a
    /// blob that stores one, else the length array it derives the buckets
    /// from. What a test that watches the norms read has to watch.
    fn norms_region(column: &ColumnMeta) -> Range<usize> {
        match &column.stored_norms {
            Some(stored) => stored.buckets.clone(),
            None => column.doc_lengths_range.clone(),
        }
    }

    impl RecordingSource {
        fn note(&self, start: u64, len: u64) {
            self.ranges.lock().expect("ranges").push((start, len));
        }
        fn touches(&self, since: usize, region: &Range<usize>) -> usize {
            self.ranges.lock().expect("ranges")[since..]
                .iter()
                .filter(|&&(s, l)| (s as usize) < region.end && (s + l) as usize > region.start)
                .count()
        }
        fn len(&self) -> usize {
            self.ranges.lock().expect("ranges").len()
        }
    }
    #[async_trait]
    impl LazyByteSource for RecordingSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }
        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            self.note(start, len);
            self.inner.range(start, len).await
        }
        fn try_get_range_sync(&self, start: u64, len: u64) -> Option<Bytes> {
            self.note(start, len);
            self.inner.try_get_range_sync(start, len)
        }
    }

    /// A [`RecordingSource`] that serves nothing synchronously, like object storage.
    struct DownloadSource(RecordingSource);

    #[async_trait]
    impl LazyByteSource for DownloadSource {
        fn size(&self) -> u64 {
            self.0.size()
        }
        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            self.0.range(start, len).await
        }
        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// A limit this many times a dictionary: half of its 90% holds the dictionary, the share does not.
    const NO_ROOM_LIMIT_PER_DICTIONARY: u64 = 3;

    /// A limit this many times a dictionary: the share holds the dictionary, with room past it.
    const ROOM_LIMIT_PER_DICTIONARY: u64 = 8;

    /// A reader opened lazily over a [`DownloadSource`].
    async fn recorded_lazy_reader() -> (FtsReader, Arc<DownloadSource>) {
        let (blob, json) = build_blob();
        let recording = Arc::new(DownloadSource(RecordingSource {
            inner: BytesLazyByteSource::new(blob),
            ranges: Mutex::new(Vec::new()),
        }));
        let src: Arc<dyn LazyByteSource> = recording.clone();
        let r = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        (r, recording)
    }

    /// Distinct words in the many-block dictionary: enough for many
    /// dictionary blocks.
    const MANY_BLOCK_WORDS: usize = 4_000;
    /// Every how many words one is also in a second document, so the
    /// dictionary holds long-form terms beside the single-document ones.
    const SHARED_EVERY: usize = 7;
    /// A cap on a prefix expansion no test prefix reaches.
    const EXPANSION_CAP: usize = 10_000;

    /// A blob whose dictionary spans many blocks: word `w{i:05}` in
    /// document `i`, and every [`SHARED_EVERY`]th also in document `i + 1`.
    fn many_block_blob() -> (Bytes, String) {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for doc in 0..MANY_BLOCK_WORDS {
            let mut text = format!("w{doc:05}");
            if doc > 0 && (doc - 1) % SHARED_EVERY == 0 {
                text.push_str(&format!(" w{:05}", doc - 1));
            }
            b.add_doc(0, doc as u32, &text).expect("add doc");
        }
        let bytes = b.finish().expect("finish");
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        (Bytes::from(bytes), json.to_string())
    }

    /// The blob of [`many_block_blob`] opened in memory, and lazily over a
    /// source that only downloads, with the source.
    async fn many_block_readers() -> (FtsReader, FtsReader, Arc<DownloadSource>) {
        let (blob, json) = many_block_blob();
        let local = FtsReader::open(blob.clone(), &json).expect("open");
        let recording = Arc::new(DownloadSource(RecordingSource {
            inner: BytesLazyByteSource::new(blob),
            ranges: Mutex::new(Vec::new()),
        }));
        let src: Arc<dyn LazyByteSource> = recording.clone();
        let remote = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        // The dictionary has an index apart from its blocks, so the block
        // reads below are the ones taken.
        assert!(remote.dict_keys_at < remote.dict_range.end);
        assert!(!remote.dict_is_local());
        (local, remote, recording)
    }

    /// Bytes `source` served since its `since`th read.
    fn served_since(source: &DownloadSource, since: usize) -> u64 {
        source.0.ranges.lock().expect("ranges")[since..]
            .iter()
            .map(|&(_, len)| len)
            .sum()
    }

    /// An estimate's document frequencies on a dictionary that would be
    /// downloaded come from the blocks the terms fall in: the same
    /// frequencies the whole dictionary gives, for present terms of either
    /// form and absent ones before, between and after them, for a fraction
    /// of the dictionary's bytes.
    #[tokio::test]
    async fn an_estimate_reads_the_blocks_of_its_terms_not_the_dictionary() {
        let (local, remote, recording) = many_block_readers().await;
        let tokens = [
            "w00000", "w00001", "w00008", "w01234", "w03999", "a", "w00000x", "w02500a", "zzz",
        ];
        let (want, _) = local.term_dfs("body", &tokens).await.expect("whole");
        assert!(want.iter().any(|&df| df >= 2), "a long-form term: {want:?}");
        assert!(want.contains(&0) && want.contains(&1), "{want:?}");
        let before = recording.0.len();
        let (got, _) = remote
            .term_dfs_with_dict("body", &tokens, &QueryDict::default())
            .await
            .expect("blocks");
        assert_eq!(got, want);
        let read = served_since(&recording, before);
        assert!(
            read < remote.dict_range.len() as u64 / 2,
            "{read} bytes for a dictionary of {}",
            remote.dict_range.len()
        );
    }

    /// A prefix expanded on a dictionary that would be downloaded walks the
    /// blocks the prefix's terms fall in, and finds the terms the whole
    /// dictionary's walk finds, an exact token beside it.
    #[tokio::test]
    async fn a_prefix_expansion_reads_the_blocks_of_its_prefix() {
        let (local, remote, recording) = many_block_readers().await;
        let patterns = [
            TermPattern::Prefix("w012"),
            TermPattern::Prefix("w0399"),
            TermPattern::Exact("w00001"),
            TermPattern::Prefix("x"),
        ];
        let dict = QueryDict::default();
        let (want, _) = local
            .expand_terms("body", &patterns, false, EXPANSION_CAP, false, None, &dict)
            .await
            .expect("whole");
        assert_eq!(want[0].as_ref().map(Vec::len), Some(100));
        let before = recording.0.len();
        let (got, _) = remote
            .expand_terms("body", &patterns, false, EXPANSION_CAP, false, None, &dict)
            .await
            .expect("blocks");
        assert_eq!(got, want);
        let read = served_since(&recording, before);
        assert!(
            read < remote.dict_range.len() as u64 / 2,
            "{read} bytes for a dictionary of {}",
            remote.dict_range.len()
        );
        // A cap the prefix passes is reported as too many.
        let (capped, _) = remote
            .expand_terms(
                "body",
                &[TermPattern::Prefix("w0")],
                false,
                2,
                false,
                None,
                &QueryDict::default(),
            )
            .await
            .expect("capped");
        assert_eq!(capped, vec![None]);
    }

    /// An exact lookup of a few terms on a dictionary that would be downloaded reads the blocks
    /// those terms fall in, and finds the documents the whole dictionary finds, for present
    /// terms of either form and absent ones.
    #[tokio::test]
    async fn an_exact_lookup_reads_the_blocks_of_its_terms_not_the_dictionary() {
        let (local, remote, recording) = many_block_readers().await;
        let dict = QueryDict::default();
        for tokens in [
            &["w00000", "w01234", "w03999"][..],
            &["w00001", "zzz"][..],
            &["a", "w02500a"][..],
        ] {
            let (want, _) = local
                .token_match_prefetched_in_blob_ids("body", tokens, BoolMode::Or, None, &dict)
                .await
                .expect("whole");
            let before = recording.0.len();
            let (got, _) = remote
                .token_match_prefetched_in_blob_ids("body", tokens, BoolMode::Or, None, &dict)
                .await
                .expect("blocks");
            assert_eq!(got, want, "{tokens:?}");
            let read = served_since(&recording, before);
            assert!(
                read < remote.dict_range.len() as u64 / 2,
                "{tokens:?}: {read} bytes for a dictionary of {}",
                remote.dict_range.len()
            );
        }
        let (some, _) = local
            .token_match_prefetched_in_blob_ids("body", &["w00000"], BoolMode::Or, None, &dict)
            .await
            .expect("present");
        assert!(some.len() >= 2, "a long-form term: {some:?}");
    }

    /// A query that may keep the dictionary reads it whole at its first
    /// step, an expansion, and its estimate reads the kept copy: one read in
    /// all, and no block reads beside it that a later step would repeat.
    #[tokio::test]
    async fn a_query_that_keeps_the_dictionary_reads_it_once_and_no_blocks() {
        let (_, remote, recording) = many_block_readers().await;
        let budget = ConnectionMemoryBudget::with_room();
        let dict = QueryDict::with_budget(&budget);
        let before = recording.0.len();
        let (terms, _) = remote
            .expand_terms(
                "body",
                &[TermPattern::Prefix("w012")],
                false,
                EXPANSION_CAP,
                false,
                None,
                &dict,
            )
            .await
            .expect("expansion");
        let terms = terms[0].clone().expect("within the cap");
        let tokens: Vec<&str> = terms.iter().map(String::as_str).collect();
        remote
            .term_dfs_with_dict("body", &tokens, &dict)
            .await
            .expect("estimate");
        assert_eq!(
            recording.0.touches(before, &remote.dict_range),
            1,
            "one read of the dictionary, and none of its index or blocks apart"
        );
    }

    #[tokio::test]
    async fn query_dict_keeps_the_dictionary_while_the_budget_has_room() {
        // A dictionary read through a budgeted `QueryDict`, from a source that only downloads.
        //  - the first step downloads it and reserves its size;
        //  - a later step downloads nothing and gets the same buffer;
        //  - the reservation goes when the `QueryDict` drops.
        // This test pins one download per query and how long the reservation lasts.
        let (r, recording) = recorded_lazy_reader().await;
        let dictionary = r.dict_range.clone();
        let opened = recording.0.len();
        let budget = ConnectionMemoryBudget::with_room();
        let dict = QueryDict::with_budget(&budget);

        let (first, fetched) = r.query_dict(&dict).await.expect("first step");
        assert!(fetched, "the first step reads the dictionary");
        assert_eq!(
            budget.used(),
            dictionary.len(),
            "the kept dictionary reserves its size"
        );
        let (second, fetched) = r.query_dict(&dict).await.expect("second step");
        assert!(!fetched, "a later step reads nothing");
        assert_eq!(
            second.as_ptr(),
            first.as_ptr(),
            "and shares the kept buffer, not a copy"
        );
        assert_eq!(
            recording.0.touches(opened, &dictionary),
            1,
            "one read for both steps"
        );

        drop((first, second));
        drop(dict);
        assert_eq!(
            budget.used(),
            0,
            "the reservation goes with the `QueryDict`"
        );
    }

    #[tokio::test]
    async fn query_dict_keeps_nothing_without_room() {
        // A budget whose share cannot hold the dictionary, a budget with no limit, and a `QueryDict`
        // with no budget.
        //  - nothing is kept or reserved;
        //  - each step downloads the dictionary and gets the same bytes.
        // This test pins one download per step with no room or no limit.
        let (r, recording) = recorded_lazy_reader().await;
        let dictionary = r.dict_range.clone();
        let no_room = ConnectionMemoryBudget::with_limit(
            dictionary.len() as u64 * NO_ROOM_LIMIT_PER_DICTIONARY,
        );
        let no_limit = ConnectionMemoryBudget::measured();
        for (budget, dict) in [
            (&no_room, QueryDict::with_budget(&no_room)),
            (&no_limit, QueryDict::with_budget(&no_limit)),
            (&no_room, QueryDict::default()),
        ] {
            let opened = recording.0.len();
            let (first, fetched_first) = r.query_dict(&dict).await.expect("first step");
            assert_eq!(budget.used(), 0, "nothing is reserved");
            let (second, fetched_second) = r.query_dict(&dict).await.expect("second step");
            assert!(
                fetched_first && fetched_second,
                "each step reads the dictionary"
            );
            assert_eq!(first, second, "the same bytes either way");
            assert_eq!(
                recording.0.touches(opened, &dictionary),
                2,
                "one read per step"
            );
        }
    }

    #[tokio::test]
    async fn query_dict_gives_the_dictionary_back_when_a_reservation_needs_the_room() {
        // A kept dictionary, then a reservation that fits only once the dictionary is given back.
        //  - the reservation succeeds and holds all that is used;
        //  - a later step reads the dictionary again and keeps nothing more.
        // This test pins that a kept dictionary never makes another reservation fail.
        let (r, recording) = recorded_lazy_reader().await;
        let dictionary = r.dict_range.clone();
        let budget =
            ConnectionMemoryBudget::with_limit(dictionary.len() as u64 * ROOM_LIMIT_PER_DICTIONARY);
        let dict = QueryDict::with_budget(&budget);
        r.query_dict(&dict).await.expect("first step");
        assert_eq!(budget.used(), dictionary.len(), "the dictionary is kept");

        let room = budget.remaining().expect("a set limit") + 1;
        let needs_the_room = budget
            .try_reserve(room)
            .expect("the dictionary is given back");
        assert_eq!(budget.used(), room, "only the new reservation is held");

        let opened = recording.0.len();
        let (_, fetched) = r.query_dict(&dict).await.expect("later step");
        assert!(fetched, "a later step reads the dictionary again");
        assert_eq!(recording.0.touches(opened, &dictionary), 1);
        drop(needs_the_room);
        let (_, fetched) = r.query_dict(&dict).await.expect("step with room again");
        assert!(fetched, "nothing more is kept, even with room");
        assert_eq!(budget.used(), 0);
    }

    #[cfg(debug_assertions)]
    #[tokio::test]
    #[should_panic(expected = "another file's dictionary")]
    async fn a_query_dict_refuses_a_dictionary_another_reader_kept() {
        // Two readers of identical files, so their dictionaries are the same size, and one
        // `QueryDict` with room.
        //  - the first reader keeps its dictionary in it;
        //  - the second asking for it panics in a debug build instead of getting the first's.
        // This test pins that a kept dictionary never crosses files.
        let (first, _) = recorded_lazy_reader().await;
        let (second, _) = recorded_lazy_reader().await;
        let budget = ConnectionMemoryBudget::with_room();
        let dict = QueryDict::with_budget(&budget);
        first.query_dict(&dict).await.expect("kept");
        let _ = second.query_dict(&dict).await;
    }

    #[tokio::test]
    async fn term_rows_share_one_dictionary_read() {
        // text_match looks its terms up one at a time.
        //  - through a budgeted `QueryDict`, three terms share one download;
        //  - through `QueryDict::default()`, each term reads only the block it falls in, after the
        //    dictionary's index;
        //  - the rows are the same.
        // This test pins text_match reading the dictionary once.
        let (r, recording) = recorded_lazy_reader().await;
        let dictionary = r.dict_range.clone();
        let terms = ["rust", "runtime", "java"];
        let budget = ConnectionMemoryBudget::with_room();

        let opened = recording.0.len();
        let (shared, _) = r
            .term_rows(
                "body",
                STANDARD_TOKENIZER,
                &terms,
                None,
                &QueryDict::with_budget(&budget),
                SetSpace::Rows,
                None,
            )
            .await
            .expect("terms through a kept dictionary");
        assert_eq!(
            recording.0.touches(opened, &dictionary),
            1,
            "one read for every term"
        );

        let opened = recording.0.len();
        let (each, _) = r
            .term_rows(
                "body",
                STANDARD_TOKENIZER,
                &terms,
                None,
                &QueryDict::default(),
                SetSpace::Rows,
                None,
            )
            .await
            .expect("terms without a kept dictionary");
        assert_eq!(
            recording.0.touches(opened, &dictionary),
            1 + terms.len(),
            "the dictionary's index, then one block per term"
        );
        let rows = |out: &[ContainsRows]| -> Vec<RoaringBitmap> {
            out.iter().map(|c| c.proven.clone()).collect()
        };
        assert_eq!(rows(&shared), rows(&each), "the same rows either way");
        assert!(
            rows(&shared).iter().all(|r| !r.is_empty()),
            "every term matches a row"
        );
    }

    #[tokio::test]
    async fn query_dict_keeps_nothing_for_a_dictionary_already_local() {
        // A file held whole in memory, and a source that serves the dictionary without a download.
        //  - nothing is kept or reserved;
        //  - each step reads it again, for free.
        // This test pins that only a downloaded dictionary is kept.
        let (blob, json) = build_blob();
        let in_memory = FtsReader::open(blob.clone(), &json).expect("open");
        let local: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(blob));
        let lazy_local = FtsReader::open_lazy(local, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        for r in [in_memory, lazy_local] {
            let budget = ConnectionMemoryBudget::with_room();
            let dict = QueryDict::with_budget(&budget);
            let (_, fetched) = r.query_dict(&dict).await.expect("first step");
            assert!(fetched);
            assert_eq!(budget.used(), 0, "nothing reserved");
            let (_, fetched) = r.query_dict(&dict).await.expect("second step");
            assert!(fetched, "nothing kept: each step reads it again");
        }
    }

    /// A lazy open reads the header and the doc-lengths directory and
    /// nothing else. A match-only query served from a memo of already
    /// resolved terms then reads postings alone — neither the dictionary
    /// nor the length array — and the first scored query reads the
    /// dictionary (there is no memo) and the length array exactly once;
    /// a second scored query reads neither again.
    #[tokio::test]
    async fn open_lazy_reads_header_and_directory_only_until_a_query_needs_more() {
        let (blob, json) = build_blob();
        // An eager twin resolves the term's dictionary entry for the memo,
        // the way a table-level term index would hand it to a reader.
        let eager = FtsReader::open(blob.clone(), &json).expect("eager open");
        let facts = eager
            .term_index_facts("body", &["rust"])
            .await
            .expect("facts");
        let fact = facts[0].clone().expect("`rust` is indexed");

        let recording = Arc::new(RecordingSource {
            inner: BytesLazyByteSource::new(blob),
            ranges: Mutex::new(Vec::new()),
        });
        let src: Arc<dyn LazyByteSource> = recording.clone();
        let r = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        let dictionary = r.dict_range.clone();
        let lengths = norms_region(&r.columns[0]);
        let opened = recording.len();
        assert_eq!(
            recording.touches(0, &dictionary),
            0,
            "open reads no dictionary: {:?}",
            recording.ranges.lock().expect("ranges")
        );
        assert_eq!(
            recording.touches(0, &lengths),
            0,
            "open reads no length array"
        );

        let memo = r
            .memo_from_dict_values(&[("rust", fact.df, fact.entry)])
            .await
            .expect("memo");
        let (docs, _) = r
            .token_match_prefetched(
                "body",
                &["rust"],
                BoolMode::Or,
                Some(&memo),
                &QueryDict::default(),
            )
            .await
            .expect("match from the memo");
        assert!(!docs.is_empty());
        assert_eq!(
            recording.touches(opened, &dictionary),
            0,
            "a memo-served match reads no dictionary"
        );
        assert_eq!(
            recording.touches(opened, &lengths),
            0,
            "a match-only query reads no length array"
        );

        let before_scoring = recording.len();
        let hits = r
            .search("body", &["rust"], 10, BoolMode::Or)
            .await
            .expect("scored search");
        assert!(!hits.is_empty());
        assert_eq!(
            recording.touches(before_scoring, &dictionary),
            1,
            "the dictionary, once"
        );
        assert_eq!(
            recording.touches(before_scoring, &lengths),
            1,
            "the length array, once"
        );

        let before_second = recording.len();
        r.search("body", &["rust"], 10, BoolMode::Or)
            .await
            .expect("second scored search");
        assert_eq!(
            recording.touches(before_second, &lengths),
            0,
            "the norms are resident"
        );
    }

    /// The term-index pass reads the dictionary once per superfile: the
    /// caller's fetch serves every facts batch, none of which fetch it again.
    #[tokio::test]
    async fn term_index_pass_reads_the_dictionary_once() {
        // One term per batch, so every term is its own batch.
        const BATCH: usize = 1;
        let (blob, json) = build_mixed_df_blob();
        let recording = Arc::new(RecordingSource {
            inner: BytesLazyByteSource::new(blob),
            ranges: Mutex::new(Vec::new()),
        });
        let src: Arc<dyn LazyByteSource> = recording.clone();
        let r = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        let dictionary = r.dict_range.clone();
        let opened = recording.len();
        let dict_bytes = r.dict_bytes_async().await.expect("dict");

        let mut batches = 0;
        let mut after: Option<Vec<u8>> = None;
        loop {
            batches += 1;
            let chunk = r
                .term_index_facts_after(&dict_bytes, "body", after.as_deref(), BATCH, 0)
                .await
                .expect("facts batch");
            let done = chunk.len() < BATCH;
            after = chunk.into_iter().last().map(|(term, _)| term);
            if done {
                break;
            }
        }
        assert!(batches > 1, "the pass spans several batches");
        assert_eq!(
            recording.touches(opened, &dictionary),
            1,
            "only the caller's fetch reads the dictionary"
        );
    }

    /// The doc-id map's length trailer is the one field between the map and
    /// the directory that no CRC covers, so it is held to the document
    /// count: a map is one id per document plus its CRC, or there is none.
    /// Both ways a corrupt trailer could lie are refused, eager and lazy,
    /// with CRC checks on and off: a length past the blob, which would
    /// overflow the arithmetic placing the map, and one a few bytes short,
    /// which would open and shift every row the map resolves by one.
    #[tokio::test]
    async fn a_doc_map_length_that_disagrees_with_the_document_count_is_refused() {
        const N_DOCS: u32 = 64;
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        let map: Vec<u32> = (0..N_DOCS).rev().collect();
        for (id, &row) in map.iter().enumerate() {
            b.add_doc(0, id as u32, &format!("alpha uq{row}"))
                .expect("add doc");
        }
        b.doc_map = Some(map);
        let blob = Bytes::from(b.finish().expect("finish"));
        assert!(
            format::fts::has_stored_buckets(read_u32_le(&blob[VERSION_FIELD])),
            "fixture must store its map length"
        );

        let dir_off =
            read_u64_le(&blob[hdr::DOC_LENGTHS_DIR_OFF..hdr::DOC_LENGTHS_DIR_OFF + U64_BYTES])
                as usize;
        let trailer = dir_off - format::fts::DOC_MAP_LEN_TRAILER_BYTES..dir_off;
        let map_len = N_DOCS as u64 * U32_BYTES as u64 + format::CRC_BYTES as u64;
        assert_eq!(read_u64_le(&blob[trailer.clone()]), map_len);
        let stamp = |len: u64| {
            let mut bytes = blob.to_vec();
            bytes[trailer.clone()].copy_from_slice(&len.to_le_bytes());
            Bytes::from(bytes)
        };

        for (bad, what) in [(u64::MAX, "past the blob"), (map_len - 4, "one id short")] {
            let err = FtsReader::open(stamp(bad), json).expect_err(what);
            assert!(
                matches!(err, FtsError::Read(ReadError::Malformed(_))),
                "{what}, eager: {err:?}"
            );
            for opts in [OpenOptions::default(), OpenOptions::for_object_store()] {
                let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(stamp(bad)));
                let err = FtsReader::open_lazy(src, json, opts).await.expect_err(what);
                assert!(
                    matches!(err, FtsError::Read(ReadError::Malformed(_))),
                    "{what}, lazy: {err:?}"
                );
            }
        }

        // The honest value still opens, and resolves the rows it names.
        let r = FtsReader::open(stamp(map_len), json).expect("the written length");
        assert!(r.has_doc_map());
        let hits = r
            .search("body", &["uq7"], 10, BoolMode::Or)
            .await
            .expect("search");
        assert_eq!(
            hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
            vec![7]
        );
    }

    /// Opening a blob that stores its documents in an order of its own
    /// must work on a source that cannot be read synchronously.
    ///
    /// The open runs against the prefetch overlay alone, and the map is
    /// not in it: the first query that needs the map reads it, so a search
    /// over an async-only source must still name the right rows.
    #[tokio::test]
    async fn open_lazy_serves_a_reordered_blob_from_an_async_only_source() {
        const N_DOCS: u32 = 400;
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        // Fed in reverse, with the map that puts each document back.
        let map: Vec<u32> = (0..N_DOCS).rev().collect();
        for (id, &row) in map.iter().enumerate() {
            b.add_doc(0, id as u32, &format!("alpha t{} uq{row}", row % 23))
                .expect("add doc");
        }
        b.doc_map = Some(map);
        let blob = Bytes::from(b.finish().expect("finish"));
        assert_eq!(
            read_u32_le(&blob[VERSION_FIELD]),
            format::fts::VERSION_CURRENT,
            "fixture must be a mapped blob"
        );

        let src: Arc<dyn LazyByteSource> = Arc::new(AsyncOnlySource(blob));
        let r = FtsReader::open_lazy(src, json, OpenOptions::for_object_store())
            .await
            .expect("a reordered blob must open from an async-only source");
        assert!(r.has_doc_map());
        assert_eq!(r.n_docs(), N_DOCS);

        // And the rows it names are the rows that hold the term.
        let hits = r
            .search("body", &["uq7"], 10, BoolMode::Or)
            .await
            .expect("search");
        assert_eq!(
            hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
            vec![7],
            "the map must survive the lazy open"
        );
    }

    /// A source that serves bytes asynchronously only, the way an object
    /// store does, and records which thread each read ran on. Each read
    /// yields once before it returns, so concurrent first readers interleave
    /// as they do over a network. Once a test names the doc-id map's region,
    /// the next `fail_map_reads` reads of it fail.
    struct MapProbeSource {
        blob: Bytes,
        reads: Mutex<Vec<(ThreadId, Range<usize>)>>,
        map: OnceLock<Range<usize>>,
        fail_map_reads: AtomicU32,
    }

    impl MapProbeSource {
        /// The threads of the reads that overlapped the doc-id map.
        fn map_reads(&self) -> Vec<ThreadId> {
            let map = self.map.get().expect("the test names the map's region");
            self.reads
                .lock()
                .expect("reads")
                .iter()
                .filter(|(_, read)| read.start < map.end && read.end > map.start)
                .map(|(thread, _)| *thread)
                .collect()
        }
    }

    #[async_trait]
    impl LazyByteSource for MapProbeSource {
        fn size(&self) -> u64 {
            self.blob.len() as u64
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            let read = start as usize..(start + len) as usize;
            yield_now().await;
            self.reads
                .lock()
                .expect("reads")
                .push((thread::current().id(), read.clone()));
            let of_map = self
                .map
                .get()
                .is_some_and(|map| read.start < map.end && read.end > map.start);
            if of_map
                && self
                    .fail_map_reads
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                    .is_ok()
            {
                return Err(LazyByteSourceError::OutOfBounds {
                    start,
                    len,
                    size: 0,
                });
            }
            Ok(self.blob.slice(read))
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// [`probed_reader`]'s documents, row by row.
    const PROBE_DOCS: [&str; 4] = ["alpha one", "beta two", "alpha three", "gamma four"];
    /// Rows of [`PROBE_DOCS`] that hold [`PROBE_TERM`].
    const PROBE_ROWS: [u32; 2] = [0, 2];
    /// The term [`PROBE_DOCS`] hold in [`PROBE_ROWS`].
    const PROBE_TERM: &str = "alpha";
    /// The only row of [`PROBE_DOCS`] holding the phrase "alpha one".
    const PROBE_PHRASE_ROW: u32 = 0;
    /// A term in no document.
    const MISSING_TERM: &str = "zzq";
    /// Documents per term a term-index head keeps in these tests: more than
    /// [`PROBE_TERM`] has, so its head holds all of them.
    const PROBE_HEAD_DEPTH: usize = 8;
    /// Average lengths the scored views in the tests below score at, each
    /// unlike the blob's own.
    const VIEW_AVERAGE_LENGTHS: [f32; 3] = [3.0, 4.0, 5.0];
    /// Flips every bit of the byte a test damages.
    const DAMAGE_MASK: u8 = 0xFF;

    /// A lazy reader over a blob with positions that stores [`PROBE_DOCS`]
    /// in reverse, on a [`MapProbeSource`] that knows where the map lies.
    /// `verify_crc` is the reader's.
    async fn probed_reader(verify_crc: bool) -> (Arc<MapProbeSource>, FtsReader) {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), true)
            .expect("register column");
        let order: Vec<u32> = (0..PROBE_DOCS.len() as u32).rev().collect();
        for (position, &row) in order.iter().enumerate() {
            b.add_doc(0, position as u32, PROBE_DOCS[row as usize])
                .expect("add doc");
        }
        b.doc_map = Some(order);
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true}]"#;
        let source = Arc::new(MapProbeSource {
            blob,
            reads: Mutex::new(Vec::new()),
            map: OnceLock::new(),
            fail_map_reads: AtomicU32::new(0),
        });
        let src: Arc<dyn LazyByteSource> = source.clone();
        let r = FtsReader::open_lazy(src, json, OpenOptions { verify_crc })
            .await
            .expect("open_lazy");
        let map = r
            .doc_map_region
            .clone()
            .expect("a reordered blob has a map");
        source.map.set(map).expect("named once");
        (source, r)
    }

    /// The rows a search for [`PROBE_TERM`] returns, filtered to an allow set
    /// of every row: the filter checks rows, so it needs the map before any
    /// cursor does.
    async fn filtered_search(r: &FtsReader) -> Result<Vec<u32>, FtsError> {
        let allow: Arc<RoaringBitmap> = Arc::new((0..r.n_docs()).collect());
        let hits = r
            .search_excluding(
                "body",
                ClauseLists {
                    shoulds: &[PROBE_TERM],
                    allow: Some(Admitted::Rows(allow)),
                    ..Default::default()
                },
                10,
                f32::NEG_INFINITY,
            )
            .await?;
        let mut rows: Vec<u32> = hits.into_iter().map(|(row, _)| row.get()).collect();
        rows.sort_unstable();
        Ok(rows)
    }

    /// A lazy open reads none of the doc-id map, and a contains that
    /// matches nothing never reads it. One that matches reads it on the
    /// query's own runtime, not through the sync bridge: under a
    /// current-thread runtime the bridge reads on a thread of its own, so
    /// a map read on any other thread than this one went through it.
    #[tokio::test]
    async fn a_lazy_reader_reads_its_doc_map_on_the_query_runtime_and_only_for_a_hit() {
        let (source, r) = probed_reader(false).await;
        assert!(source.map_reads().is_empty(), "the open read the map");

        let (rows, _) = r
            .contains_rows("body", &["zzq"], true, None, None, SetSpace::Rows)
            .await
            .expect("contains");
        assert!(
            rows[0].proven.is_empty() && rows[0].doubtful.is_empty(),
            "no row holds the needle"
        );
        assert!(
            source.map_reads().is_empty(),
            "a contains that matched nothing read the map"
        );

        let (rows, _) = r
            .contains_rows("body", &[PROBE_TERM], true, None, None, SetSpace::Rows)
            .await
            .expect("contains");
        assert_eq!(rows[0].proven, RoaringBitmap::from_iter(PROBE_ROWS));
        let here = thread::current().id();
        assert_eq!(
            source.map_reads(),
            [here],
            "one read of the map, on this runtime and not through the sync bridge"
        );
    }

    /// Every row of `r`'s blob, as an allow set that admits them all.
    fn every_row(r: &FtsReader) -> Arc<RoaringBitmap> {
        Arc::new((0..r.n_docs()).collect())
    }

    /// Rows, ascending.
    fn sorted(rows: impl IntoIterator<Item = u32>) -> Vec<u32> {
        let mut rows: Vec<u32> = rows.into_iter().collect();
        rows.sort_unstable();
        rows
    }

    /// The rows a ranked search for `lists` returns, ascending.
    async fn search_rows(r: &FtsReader, lists: ClauseLists<'_>) -> Vec<u32> {
        let hits = r
            .search_excluding("body", lists, 10, f32::NEG_INFINITY)
            .await
            .expect("search");
        sorted(hits.into_iter().map(|(row, _)| row.get()))
    }

    /// A query with no hit in this file reads none of its map, whatever
    /// path it takes: a missing term, a negated term the file holds, an
    /// allow set with a missing phrase, two terms that never share a
    /// document, an OR cursor set or a term-index head of a missing term.
    #[tokio::test]
    async fn no_query_without_a_hit_reads_the_doc_map() {
        let (source, r) = probed_reader(false).await;
        let allow = every_row(&r);
        let missing_phrase = [Phrase::adjacent(vec![
            MISSING_TERM.to_string(),
            PROBE_TERM.to_string(),
        ])];
        let (rows, _) = r
            .token_match("body", &[MISSING_TERM], BoolMode::Or)
            .await
            .expect("token_match");
        assert!(rows.is_empty(), "token_match");
        let (rows, _) = r
            .atoms_match_ids("body", &[PROBE_TERM, "gamma"], &[], BoolMode::And)
            .await
            .expect("atoms_match_ids");
        assert!(rows.is_empty(), "no row holds both terms");
        let missing = search_rows(
            &r,
            ClauseLists {
                shoulds: &[MISSING_TERM],
                ..Default::default()
            },
        )
        .await;
        assert!(missing.is_empty(), "ranked search");
        let negated = search_rows(
            &r,
            ClauseLists {
                shoulds: &[MISSING_TERM],
                negatives: &[PROBE_TERM],
                ..Default::default()
            },
        )
        .await;
        assert!(negated.is_empty(), "ranked search with a negated term");
        let phrase = search_rows(
            &r,
            ClauseLists {
                should_phrases: &missing_phrase,
                allow: Some(Admitted::Rows(Arc::clone(&allow))),
                ..Default::default()
            },
        )
        .await;
        assert!(phrase.is_empty(), "filtered phrase search");
        let set = r
            .build_or_cursor_set("body", &[MISSING_TERM], QueryIdf::ThisFile, None)
            .await
            .expect("cursor set");
        assert!(set.cursors.is_empty(), "OR cursor set");
        let dict = r.dict_bytes_async().await.expect("dictionary");
        let facts = r
            .term_index_facts_with(&dict, "body", &[MISSING_TERM], PROBE_HEAD_DEPTH)
            .await
            .expect("term facts");
        assert!(facts[0].is_none(), "term facts");
        assert!(
            source.map_reads().is_empty(),
            "a query without a hit read the map"
        );
    }

    /// Each kind of query with a hit reads the map once, on its own runtime
    /// rather than through the sync bridge, and names the right rows.
    #[tokio::test]
    async fn each_query_with_a_hit_reads_the_doc_map_once_on_its_runtime() {
        let here = thread::current().id();
        let hit_phrase = [Phrase::adjacent(vec![
            PROBE_TERM.to_string(),
            "one".to_string(),
        ])];
        for case in [
            "ranked search",
            "filtered phrase search",
            "token_match",
            "atoms_match_ids",
            "OR cursor set",
            "term-index head",
        ] {
            let (source, r) = probed_reader(false).await;
            let rows = match case {
                "ranked search" => {
                    search_rows(
                        &r,
                        ClauseLists {
                            shoulds: &[PROBE_TERM],
                            ..Default::default()
                        },
                    )
                    .await
                }
                "filtered phrase search" => {
                    search_rows(
                        &r,
                        ClauseLists {
                            must_phrases: &hit_phrase,
                            allow: Some(Admitted::Rows(every_row(&r))),
                            ..Default::default()
                        },
                    )
                    .await
                }
                "token_match" => {
                    let (rows, _) = r
                        .token_match("body", &[PROBE_TERM], BoolMode::Or)
                        .await
                        .expect("token_match");
                    sorted(rows.into_iter().map(|row| row.get()))
                }
                "atoms_match_ids" => {
                    let (rows, _) = r
                        .atoms_match_ids("body", &[PROBE_TERM], &[], BoolMode::Or)
                        .await
                        .expect("atoms_match_ids");
                    sorted(rows.into_iter().map(|row| row.get()))
                }
                "OR cursor set" => {
                    let set = r
                        .build_or_cursor_set("body", &[PROBE_TERM], QueryIdf::ThisFile, None)
                        .await
                        .expect("cursor set");
                    let hits = r
                        .search_or_range_prebuilt_in_blob_ids(
                            &set,
                            10,
                            0,
                            r.n_docs(),
                            f32::NEG_INFINITY,
                        )
                        .expect("ranged search");
                    let hits = r.hits_to_rows_async(hits).await.expect("translate");
                    sorted(hits.into_iter().map(|(row, _)| row.get()))
                }
                "term-index head" => {
                    let dict = r.dict_bytes_async().await.expect("dictionary");
                    let facts = r
                        .term_index_facts_with(&dict, "body", &[PROBE_TERM], PROBE_HEAD_DEPTH)
                        .await
                        .expect("term facts");
                    let fact = facts[0].as_ref().expect("the term is in the file");
                    // The head names documents by blob id; its rows are
                    // read from the map as a query's answer is.
                    let docs = fact
                        .head
                        .docs
                        .iter()
                        .map(|&(doc, _, _)| (FtsDocId::new(doc), 0.0))
                        .collect();
                    let rows = r.hits_to_rows_async(docs).await.expect("translate");
                    sorted(rows.into_iter().map(|(row, _)| row.get()))
                }
                other => unreachable!("no case {other}"),
            };
            let expected = match case {
                "filtered phrase search" => vec![PROBE_PHRASE_ROW],
                _ => PROBE_ROWS.to_vec(),
            };
            assert_eq!(rows, expected, "{case}");
            assert_eq!(source.map_reads(), [here], "{case}");
        }
    }

    /// The blocking read of the map (what a compaction input's remap uses)
    /// returns a failed read as an error and keeps nothing, so the next
    /// read gets the real map, never blob ids taken as rows.
    #[tokio::test]
    async fn a_failed_blocking_doc_map_read_is_an_error_and_not_kept() {
        let (source, r) = probed_reader(true).await;
        source.fail_map_reads.store(1, Ordering::SeqCst);
        assert!(
            matches!(
                r.doc_map(),
                Err(FtsError::RangeFetch {
                    what: "fts/doc-map",
                    ..
                })
            ),
            "a failed map read must be an error"
        );
        assert!(!r.doc_map_is_read(), "a failed read is not kept");
        let map = r.doc_map().expect("the next read");
        let last_row = PROBE_DOCS.len() as u32 - 1;
        assert_eq!(
            map.row_of(FtsDocId::new(0)),
            RowId::new(last_row),
            "blob id 0 holds the last row"
        );
    }

    /// A search filtered to an allow set checks rows before any cursor
    /// reads the map, so the filter reads it first, on the query's runtime.
    #[tokio::test]
    async fn a_filtered_search_reads_the_doc_map_on_the_query_runtime() {
        let (source, r) = probed_reader(true).await;
        assert_eq!(filtered_search(&r).await.expect("search"), PROBE_ROWS);
        assert_eq!(source.map_reads(), [thread::current().id()]);
    }

    /// A failed read of the map fails the query that needed it, and is not
    /// kept: taking blob ids as rows would answer every later query on this
    /// reader with the wrong rows. The next query reads it again.
    #[tokio::test]
    async fn a_failed_doc_map_read_fails_its_query_and_the_next_one_reads_again() {
        let (source, r) = probed_reader(true).await;
        source.fail_map_reads.store(1, Ordering::SeqCst);
        assert!(
            matches!(
                filtered_search(&r).await,
                Err(FtsError::RangeFetch {
                    what: "fts/doc-map",
                    ..
                })
            ),
            "a failed map read must fail the query"
        );
        assert_eq!(filtered_search(&r).await.expect("search"), PROBE_ROWS);
        assert_eq!(source.map_reads().len(), 2, "the second query read again");
    }

    /// A damaged map read lazily is refused, as it is at an in-memory open.
    #[tokio::test]
    async fn a_damaged_doc_map_read_lazily_is_refused() {
        let (source, _) = probed_reader(true).await;
        let map = source.map.get().expect("map").clone();
        let mut damaged = source.blob.to_vec();
        damaged[map.start] ^= DAMAGE_MASK;
        let damaged = Arc::new(MapProbeSource {
            blob: Bytes::from(damaged),
            reads: Mutex::new(Vec::new()),
            map: OnceLock::new(),
            fail_map_reads: AtomicU32::new(0),
        });
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true}]"#;
        let src: Arc<dyn LazyByteSource> = damaged;
        let r = FtsReader::open_lazy(src, json, OpenOptions::default())
            .await
            .expect("the open reads none of the map");
        assert!(matches!(
            r.ensure_doc_map().await,
            Err(FtsError::Read(ReadError::ChecksumMismatch {
                section: "fts/doc-map",
                ..
            }))
        ));
        assert!(!r.doc_map_is_read(), "a refused map is not kept");
    }

    /// Scored views of one reader and concurrent first queries share one
    /// read of the map: on a large file it is hundreds of megabytes, and a
    /// table-wide average length moves with every commit, so views come and
    /// go while the reader stays cached.
    #[tokio::test]
    async fn views_and_concurrent_queries_share_one_read_of_the_doc_map() {
        let (source, r) = probed_reader(false).await;
        let views: Vec<FtsReader> = VIEW_AVERAGE_LENGTHS
            .into_iter()
            .map(|avgdl| {
                r.with_scoring(&ScoringView {
                    norms: None,
                    params: None,
                    avgdl: Some(("body", avgdl)),
                })
                .expect("a view at a new average length")
            })
            .collect();
        let (a, b, c) = join!(
            views[0].ensure_doc_map(),
            views[1].ensure_doc_map(),
            r.ensure_doc_map()
        );
        for map in [a, b, c] {
            map.expect("doc-id map");
        }
        views[2].ensure_doc_map().await.expect("doc-id map");
        assert_eq!(source.map_reads().len(), 1, "one read serves them all");
    }

    /// A watched reader reports a load once what it loaded is in place, so
    /// a listener that weighs the reader then counts it. A search through a
    /// scored view reads the doc-id map and the column's norms into the
    /// reader the view shares them with, and the last report weighs the
    /// reader with both; a second search loads nothing and reports nothing.
    #[tokio::test]
    async fn a_watched_reader_reports_its_loads_once_they_are_held() {
        let (_, r) = probed_reader(false).await;
        let r = Arc::new(r);
        let before = r.held_bytes();
        let reports = Arc::new(AtomicU32::new(0));
        let weighed = Arc::new(AtomicUsize::new(0));
        let listener: LoadListener = {
            let reader = Arc::downgrade(&r);
            let (reports, weighed) = (Arc::clone(&reports), Arc::clone(&weighed));
            Arc::new(move || {
                reports.fetch_add(1, Ordering::SeqCst);
                let held = reader.upgrade().expect("the test holds it").held_bytes();
                weighed.store(held, Ordering::SeqCst);
            })
        };
        r.watch_loads(&listener);
        let view = r
            .with_scoring(&ScoringView {
                norms: None,
                params: None,
                avgdl: Some(("body", VIEW_AVERAGE_LENGTHS[0])),
            })
            .expect("a view at a new average length");

        assert_eq!(filtered_search(&view).await.expect("search"), PROBE_ROWS);
        assert!(r.doc_map_is_read(), "the search read the map");
        assert!(r.columns[0].norms_loaded(), "the search read the norms");
        assert!(r.held_bytes() > before, "the reader holds what it loaded");
        assert!(
            reports.load(Ordering::SeqCst) > 0,
            "the loads were reported"
        );
        assert_eq!(
            weighed.load(Ordering::SeqCst),
            r.held_bytes(),
            "the last report weighed everything the search loaded"
        );

        let reported = reports.load(Ordering::SeqCst);
        assert_eq!(filtered_search(&view).await.expect("search"), PROBE_ROWS);
        assert_eq!(reports.load(Ordering::SeqCst), reported);
    }

    /// A map kept within the heap budget is reported as a load, as one kept without asking is,
    /// so a holder that weighs the reader counts the map as soon as it lands.
    #[tokio::test]
    async fn a_map_kept_within_the_budget_is_reported_as_a_load() {
        let (_, r) = probed_reader(false).await;
        let budget = HeapBudget::with_budget(None);
        budget.set_short_of_memory(false);
        let r = Arc::new(r.with_heap_budget(budget));
        let weighed = Arc::new(AtomicUsize::new(0));
        let listener: LoadListener = {
            let (reader, weighed) = (Arc::downgrade(&r), Arc::clone(&weighed));
            Arc::new(move || {
                let held = reader.upgrade().expect("the test holds it").held_bytes();
                weighed.store(held, Ordering::SeqCst);
            })
        };
        r.watch_loads(&listener);
        assert!(
            r.kept_doc_map_within_budget()
                .await
                .expect("keep")
                .is_some(),
            "room to keep the map"
        );
        assert!(r.doc_map_is_read());
        assert_eq!(
            weighed.load(Ordering::SeqCst),
            r.held_bytes(),
            "the report weighed the kept map"
        );
    }

    #[tokio::test]
    async fn open_lazy_round_trips_a_search() {
        // Wrap the eager blob in a whole-blob lazy source so the lazy
        // open path (header and length directory, everything else on
        // first use) runs and serves a real query.
        let (blob, json) = build_blob();
        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(blob));
        let r = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        assert_eq!(r.n_docs(), 3);
        let hits = r
            .search("body", &["rust"], 10, BoolMode::Or)
            .await
            .expect("search over lazy reader");
        let ids: HashSet<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        assert!(ids.contains(&0) && ids.contains(&1));
    }

    /// How long the second of two racing searches may take while the first
    /// is held on its read: far above a search over three documents.
    const RACING_SEARCH_DEADLINE: Duration = Duration::from_secs(10);

    /// Poll cadence while waiting for a paused read to be reached.
    const PAUSE_POLL: Duration = Duration::from_millis(5);

    /// The object a parked read refuses with `fail_parked` set.
    const PARKED_URI: &str = "s3://bucket/parked";

    /// A whole-blob source that serves bytes only asynchronously, the way
    /// an object store does, and parks the first read touching `region`
    /// until told to go on. Counts the reads touching `region`.
    struct PausingSource {
        inner: BytesLazyByteSource,
        region: Range<usize>,
        armed: AtomicBool,
        paused: AtomicBool,
        resume: Notify,
        touched: AtomicUsize,
        /// Whether the parked read fails once it goes on, rather than answering.
        fail_parked: AtomicBool,
    }

    #[async_trait]
    impl LazyByteSource for PausingSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            let touches =
                (start as usize) < self.region.end && (start + len) as usize > self.region.start;
            if touches {
                self.touched.fetch_add(1, Ordering::SeqCst);
            }
            if touches && self.armed.swap(false, Ordering::SeqCst) {
                self.paused.store(true, Ordering::SeqCst);
                self.resume.notified().await;
                if self.fail_parked.load(Ordering::SeqCst) {
                    return Err(LazyByteSourceError::Storage(
                        StorageError::PermissionDenied {
                            uri: PARKED_URI.to_owned(),
                        },
                    ));
                }
            }
            self.inner.range(start, len).await
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// A lazy reader over a [`PausingSource`] parked on the column's length
    /// array, armed after the open so only a query's read of the array
    /// pauses; the source is returned so a test can watch and release it.
    async fn reader_pausing_on_the_length_array() -> (Arc<PausingSource>, Arc<FtsReader>) {
        let (blob, json) = build_blob();
        let eager = FtsReader::open(blob.clone(), &json).expect("eager open");
        let lengths = norms_region(&eager.columns[0]);
        let source = Arc::new(PausingSource {
            inner: BytesLazyByteSource::new(blob),
            region: lengths,
            armed: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            resume: Notify::new(),
            touched: AtomicUsize::new(0),
            fail_parked: AtomicBool::new(false),
        });
        let src: Arc<dyn LazyByteSource> = source.clone();
        let reader = Arc::new(
            FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
                .await
                .expect("open_lazy"),
        );
        source.armed.store(true, Ordering::SeqCst);
        (source, reader)
    }

    /// Two scored single-term searches racing on a cold column share one read
    /// of its length array: the second waits on the first's read rather than
    /// issue its own, as a parked task, never a parked thread.
    ///
    /// The single-term path used to reach the norms through the synchronous
    /// fallback, whose initializer held the norms cell's lock across the
    /// read, so the second search parked a thread — on an `infino-io` worker
    /// the core the read needed — for as long as the read took. The wait is
    /// now an `await` on the column's read gate. Two workers, so a parked
    /// thread would be visible: another task runs while both searches wait.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn racing_cold_searches_share_one_read_of_the_norms() {
        let (source, reader) = reader_pausing_on_the_length_array().await;

        let first = {
            let reader = Arc::clone(&reader);
            spawn(async move { reader.search("body", &["rust"], 10, BoolMode::Or).await })
        };
        // Bounded: a reader that stopped reading the array on a scored
        // search would otherwise wait here forever instead of failing.
        timeout(RACING_SEARCH_DEADLINE, async {
            while !source.paused.load(Ordering::SeqCst) {
                sleep(PAUSE_POLL).await;
            }
        })
        .await
        .expect("the first scored search must read the length array");
        let second = {
            let reader = Arc::clone(&reader);
            spawn(async move { reader.search("body", &["rust"], 10, BoolMode::Or).await })
        };
        // Both searches wait on the one read; neither holds a worker.
        let other = timeout(RACING_SEARCH_DEADLINE, spawn(async { 7 })).await;
        sleep(PAUSE_POLL * 4).await;
        let second_waited = !second.is_finished();
        // Release the read before asserting, so a failure leaves nothing parked behind it.
        source.resume.notify_one();
        let first_hits = first
            .await
            .expect("first search task")
            .expect("first search");
        let second_hits = timeout(RACING_SEARCH_DEADLINE, second)
            .await
            .expect("the second search ends once the read does")
            .expect("second search task")
            .expect("second search");
        assert_eq!(other.expect("a worker stays free").expect("other task"), 7);
        assert!(second_waited, "the second search waits on the first's read");
        assert_eq!(
            source.touched.load(Ordering::SeqCst),
            1,
            "one read of the length array for both searches"
        );
        let first_ids: HashSet<u32> = first_hits.iter().map(|(d, _)| d.get()).collect();
        let second_ids: HashSet<u32> = second_hits.iter().map(|(d, _)| d.get()).collect();
        assert_eq!(first_ids, second_ids);
        assert!(first_ids.contains(&0) && first_ids.contains(&1));
    }

    /// Two scored searches racing on a cold column whose length-array read is refused: the one
    /// that waited on the read fails with the same error, a refused credential on its object,
    /// rather than read again, and a search after reads again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn searches_waiting_on_a_failed_norms_read_fail_with_it() {
        let (source, reader) = reader_pausing_on_the_length_array().await;
        source.fail_parked.store(true, Ordering::SeqCst);
        let search = |reader: &Arc<FtsReader>| {
            let reader = Arc::clone(reader);
            spawn(async move { reader.search("body", &["rust"], 10, BoolMode::Or).await })
        };
        let first = search(&reader);
        timeout(RACING_SEARCH_DEADLINE, async {
            while !source.paused.load(Ordering::SeqCst) {
                sleep(PAUSE_POLL).await;
            }
        })
        .await
        .expect("the first scored search must read the length array");
        let second = search(&reader);
        sleep(PAUSE_POLL * 4).await;
        source.resume.notify_one();
        let first = first.await.expect("first search task");
        let second = timeout(RACING_SEARCH_DEADLINE, second)
            .await
            .expect("the waiting search ends with the failed read")
            .expect("second search task");
        // Both with the read's own error: a refused credential, on its object.
        for (search, result) in [("first", first), ("waiting", second)] {
            let error = result.expect_err("the failed read fails every search on it");
            assert!(
                permission_denied_in_chain(&error),
                "the {search} search reads a refused credential: {error}"
            );
            assert!(error.to_string().contains(PARKED_URI), "{search}: {error}");
        }
        assert_eq!(
            source.touched.load(Ordering::SeqCst),
            1,
            "the waiting search did not read again"
        );
        let third = search(&reader).await.expect("third search task");
        assert!(third.is_ok(), "a search after the failure reads again");
        assert_eq!(source.touched.load(Ordering::SeqCst), 2);
    }

    /// Two threads reaching a cold column's norms through the synchronous
    /// fallback itself, the first parked on its read: the second returns
    /// while the first is still parked, because the read runs outside the
    /// cell. This is the assertion that fails if the read ever moves back
    /// inside `get_or_init`, where the initializer's lock would hold the
    /// second thread for as long as the first's read takes; the racing
    /// search above no longer reaches the fallback, so it cannot tell.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_parked_fallback_read_does_not_hold_a_racing_one() {
        let (source, reader) = reader_pausing_on_the_length_array().await;
        let fallback = |reader: Arc<FtsReader>| {
            spawn_blocking(move || {
                reader.columns[0].norms();
            })
        };

        let first = fallback(Arc::clone(&reader));
        timeout(RACING_SEARCH_DEADLINE, async {
            while !source.paused.load(Ordering::SeqCst) {
                sleep(PAUSE_POLL).await;
            }
        })
        .await
        .expect("the first fallback must read the length array");
        let second = timeout(RACING_SEARCH_DEADLINE, fallback(Arc::clone(&reader))).await;
        let first_still_parked = !first.is_finished();
        // Release the first read before asserting, so a failure leaves no
        // thread parked behind it.
        source.resume.notify_one();
        first.await.expect("first fallback task");
        second
            .expect("the second fallback must not wait on the first's read")
            .expect("second fallback task");
        assert!(
            first_still_parked,
            "the first read was still parked when the second returned"
        );
        assert!(
            reader.columns[0].norms_loaded(),
            "either read fills the cell; both are the same table"
        );
    }

    /// A whole-blob source whose first read touching `region` fails the
    /// way a truncated object does, and serves every read after it.
    struct FailingOnceSource {
        inner: BytesLazyByteSource,
        region: Range<usize>,
        armed: AtomicBool,
    }

    #[async_trait]
    impl LazyByteSource for FailingOnceSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            let touches =
                (start as usize) < self.region.end && (start + len) as usize > self.region.start;
            if touches && self.armed.swap(false, Ordering::SeqCst) {
                return Err(LazyByteSourceError::ShortRead {
                    start,
                    requested: len,
                    got: 0,
                });
            }
            self.inner.range(start, len).await
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// A lazy reader over the test blob whose next read of the length array
    /// fails once, armed after the open so that read is the first after it;
    /// with the eager reader's length totals for `body`, the real ones.
    async fn lazy_reader_failing_once_on_the_length_array() -> (FtsReader, Option<ColumnLengthStats>)
    {
        let (blob, json) = build_blob();
        let eager = FtsReader::open(blob.clone(), &json).expect("eager open");
        let real = eager.column_length_stats("body").expect("eager lengths");
        let source = Arc::new(FailingOnceSource {
            inner: BytesLazyByteSource::new(blob),
            region: norms_region(&eager.columns[0]),
            armed: AtomicBool::new(false),
        });
        let src: Arc<dyn LazyByteSource> = source.clone();
        let reader = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        source.armed.store(true, Ordering::SeqCst);
        (reader, real)
    }

    /// The commit path records a column's length totals on the manifest, so a
    /// length array that cannot be read is an error there, never a column with
    /// no tokens; and like the scoring fallback, it is not cached.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unreadable_length_array_is_an_error_not_empty_length_stats() {
        let (reader, real) = lazy_reader_failing_once_on_the_length_array().await;
        let err = reader
            .column_length_stats("body")
            .expect_err("an unreadable length array must not count as empty");
        assert!(
            matches!(
                err,
                FtsError::RangeFetch {
                    what: "fts/doc_lengths_array",
                    ..
                }
            ),
            "got {err:?}"
        );
        assert!(
            !reader.columns[0].norms_loaded(),
            "the failure is not cached"
        );
        assert_eq!(
            reader.column_length_stats("body").expect("the next read"),
            real,
            "the next read gets the real totals"
        );
    }

    /// An unranked match (the matching rows, or their count, under OR or AND)
    /// never scores, so it must not read the length array.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unranked_match_never_reads_the_length_array() {
        let (blob, json) = multi_block_blob();
        let terms = ["common", "shared"];
        let eager = FtsReader::open(blob.clone(), json).expect("eager open");
        let source = Arc::new(FailingOnceSource {
            inner: BytesLazyByteSource::new(blob),
            region: norms_region(&eager.columns[0]),
            armed: AtomicBool::new(false),
        });
        let src: Arc<dyn LazyByteSource> = source.clone();
        let reader = FtsReader::open_lazy(src, json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        source.armed.store(true, Ordering::SeqCst);

        for mode in [BoolMode::Or, BoolMode::And] {
            let (want, _) = eager
                .token_match("body", &terms, mode)
                .await
                .expect("eager");
            let (got, _) = reader
                .token_match("body", &terms, mode)
                .await
                .expect("match");
            assert_eq!(got, want, "{mode:?} rows");
            let (want, _) = eager
                .token_match_count("body", &terms, mode)
                .await
                .expect("eager count");
            let (got, _) = reader
                .token_match_count("body", &terms, mode)
                .await
                .expect("count");
            assert_eq!(got, want, "{mode:?} count");
        }
        assert!(
            source.armed.load(Ordering::SeqCst),
            "an unranked match must not read the length array"
        );
        assert!(!reader.columns[0].norms_loaded());
    }

    /// An unranked phrase or boolean match (the rows, or their count with a
    /// negation) never scores, so it must not read the length array: on a
    /// cold reader that read is a GET for nothing, and a failure there would
    /// fail a match that needs no norms.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unranked_phrase_or_boolean_match_never_reads_the_length_array() {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), true).expect("register");
        for doc in 0..64u32 {
            let text = match doc % 4 {
                0 => "the quick brown fox jumps",
                1 => "a quick red fox",
                2 => "brown dogs and a quick fox",
                _ => "slow brown turtle",
            };
            b.add_doc(0, doc, text).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","positions":true,"k1":1.2,"b":0.75}]"#;
        let eager = FtsReader::open(blob.clone(), json).expect("eager open");
        let source = Arc::new(FailingOnceSource {
            inner: BytesLazyByteSource::new(blob),
            region: norms_region(&eager.columns[0]),
            armed: AtomicBool::new(false),
        });
        let src: Arc<dyn LazyByteSource> = source.clone();
        let reader = FtsReader::open_lazy(src, json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        source.armed.store(true, Ordering::SeqCst);

        let quick_fox = vec![Phrase::adjacent(vec![
            "quick".to_string(),
            "fox".to_string(),
        ])];
        let slow_brown = vec![Phrase::adjacent(vec![
            "slow".to_string(),
            "brown".to_string(),
        ])];
        for mode in [BoolMode::Or, BoolMode::And] {
            let (want, _) = eager
                .atoms_match_ids("body", &["brown"], &quick_fox, mode)
                .await
                .expect("eager ids");
            let (got, _) = reader
                .atoms_match_ids("body", &["brown"], &quick_fox, mode)
                .await
                .expect("ids");
            assert_eq!(got, want, "{mode:?} rows");
            let (want, _) = eager
                .atoms_match_count("body", &["brown"], &quick_fox, mode, &["dogs"], &slow_brown)
                .await
                .expect("eager count");
            let (got, _) = reader
                .atoms_match_count("body", &["brown"], &quick_fox, mode, &["dogs"], &slow_brown)
                .await
                .expect("count");
            assert_eq!(got, want, "{mode:?} count");
        }
        assert!(
            source.armed.load(Ordering::SeqCst),
            "an unranked phrase or boolean match must not read the length array"
        );
        assert!(!reader.columns[0].norms_loaded());
    }

    /// A length-array read that fails in the synchronous fallback scores
    /// that call against the empty table and leaves the column's cell
    /// empty, so the next read fills it: the failure is not what every
    /// later query on the reader scores against.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_fallback_read_of_the_norms_is_not_cached() {
        let (reader, _) = lazy_reader_failing_once_on_the_length_array().await;
        let column = &reader.columns[0];

        // The fallback survives the failure without publishing it.
        let _empty = column.norms();
        assert!(
            !column.norms_loaded(),
            "a failed read must not fill the norms cell"
        );

        // The next scoring entry point reads the array again, and scores.
        let hits = reader
            .search("body", &["rust"], 10, BoolMode::Or)
            .await
            .expect("search after the failed read");
        assert!(column.norms_loaded(), "the retry must fill the norms cell");
        let ids: HashSet<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        assert!(ids.contains(&0) && ids.contains(&1));
    }

    /// The union count's helpers on inputs the corpora above do not reach.
    mod union_count_edges {
        use super::*;

        /// `body` cursors for `terms` over `docs`, for a count.
        async fn count_cursors(docs: &[&str], terms: &[&str]) -> Vec<TermCursor> {
            let mut b = FtsBuilder::new();
            b.register_column("body".into(), false).expect("register");
            for (i, text) in docs.iter().enumerate() {
                b.add_doc(0, i as u32, text).expect("add doc");
            }
            let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
            let r = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
            r.build_term_cursors(0, terms, QueryIdf::ThisFile, CursorUse::Count, None, None)
                .await
                .expect("cursors")
        }

        /// A two-term union counts `df(a) + df(b) - |a ∩ b|` from the stored
        /// dfs; a corrupt df must saturate the count, not wrap it.
        #[tokio::test]
        async fn a_two_term_union_count_saturates_on_corrupt_dfs() {
            let docs: Vec<&str> = (0..300)
                .map(|i| if i % 3 == 0 { "a b" } else { "a" })
                .collect();
            let cursors = count_cursors(&docs, &["a", "b"]).await;
            assert_eq!(
                or_count_unranked(cursors.clone()),
                300,
                "premise: sound dfs"
            );
            let mut huge = cursors.clone();
            huge[0].df = u64::MAX;
            assert_eq!(or_count_unranked(huge), u64::MAX - 100);
            let mut zero = cursors;
            zero[0].df = 0;
            zero[1].df = 0;
            assert_eq!(or_count_unranked(zero), 0);
        }

        /// A corrupt list whose next document is `u32::MAX` ends the
        /// counted union, as it ends the plain one, instead of spinning
        /// on a window that never moves a cursor.
        #[tokio::test]
        async fn a_counted_union_stops_at_the_end_of_list_id() {
            let at = |doc: u32| async move {
                let mut cursors = count_cursors(&["a b", "x"], &["a", "b"]).await;
                for c in &mut cursors {
                    assert!(c.predecoded, "premise: a short-form term");
                    c.block_doc_ids[c.pos] = doc;
                }
                cursors
            };
            let merged = |cursors: Vec<TermCursor>| {
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let _ = tx.send(or_merge_at_least(cursors, &WordCount::new(vec![1, 1], 2)));
                });
                rx.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("the counted union did not finish")
            };
            assert!(merged(at(u32::MAX).await).is_empty());
            assert_eq!(merged(at(u32::MAX - 1).await), vec![u32::MAX - 1]);
        }

        /// An empty or inverted range sets nothing; a range across words
        /// sets exactly its bits.
        #[test]
        fn set_bit_range_sets_exactly_the_range() {
            let mut dest = [0u64; 4];
            for (from, to) in [(0, 0), (64, 64), (70, 5), (200, 1)] {
                set_bit_range(&mut dest, from, to);
                assert_eq!(dest, [0; 4], "[{from}, {to})");
            }
            set_bit_range(&mut dest, 3, 130);
            assert_eq!(dest, [u64::MAX << 3, u64::MAX, 0b11, 0]);
        }

        /// A short-form cursor has no blocks to read: its decoded docs inside
        /// the window are marked, the rest left out.
        #[tokio::test]
        async fn or_blocks_into_window_marks_a_predecoded_cursor() {
            let planted = [3usize, 70, OR_WINDOW as usize + 4, OR_WINDOW as usize + 904];
            let docs: Vec<&str> = (0..2 * OR_WINDOW as usize)
                .map(|i| if planted.contains(&i) { "rare" } else { "x" })
                .collect();
            let cursors = count_cursors(&docs, &["rare"]).await;
            assert!(cursors[0].predecoded, "premise: a short-form term");
            let mut scratch = [0u32; BLOCK_LEN];
            for (base, want) in [(0u32, [3usize, 70]), (OR_WINDOW, [4, 904])] {
                let mut dest = [0u64; OR_WINDOW_WORDS];
                let mut from_block = 0usize;
                or_blocks_into_window(&cursors[0], &mut from_block, base, &mut dest, &mut scratch);
                let mut expect = [0u64; OR_WINDOW_WORDS];
                for local in want {
                    expect[local / 64] |= 1 << (local % 64);
                }
                assert_eq!(dest, expect, "window at {base}");
            }
        }
    }

    /// Documents in [`candidate_corpus`].
    const CANDIDATE_CORPUS_DOCS: u32 = 3000;

    /// Hits the candidate-norms tests rank.
    const CANDIDATE_K: usize = 10;

    /// A positional `body` corpus of spread lengths: `alpha` and `beta` are
    /// common, `the` very common, `zyzzyva` in every 97th document and
    /// `quux` in one.
    fn candidate_corpus() -> (Bytes, &'static str) {
        const FILLER: [&str; 6] = ["red", "green", "blue", "cyan", "pink", "gray"];
        let mut next = xorshift(0x5eed_cafe);
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), true).expect("register");
        for doc in 0..CANDIDATE_CORPUS_DOCS {
            let len = 1 + next() % 40;
            let mut words: Vec<&str> = (0..len)
                .map(|_| match next() % 100 {
                    0..=3 => "alpha",
                    4..=11 => "beta",
                    12..=27 => "the",
                    n => FILLER[(n % 6) as usize],
                })
                .collect();
            if doc % 97 == 0 {
                words.push("zyzzyva");
            }
            if doc == 1234 {
                words.push("quux");
            }
            b.add_doc(0, doc, &words.join(" ")).expect("add doc");
        }
        (
            Bytes::from(b.finish().expect("finish")),
            r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true}]"#,
        )
    }

    /// A lazy reader over `blob` that reads single buckets: no CRC check
    /// needs the whole array.
    async fn bucket_reader(blob: &Bytes, json: &str) -> FtsReader {
        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(blob.clone()));
        FtsReader::open_lazy(src, json, OpenOptions { verify_crc: false })
            .await
            .expect("open_lazy")
    }

    /// The top `k` of `lists` on `r` at `floor`, as rows.
    async fn ranked(r: &FtsReader, lists: ClauseLists<'_>, floor: f32) -> Vec<(RowId, f32)> {
        let prep = r
            .prepare_clauses("body", lists, CANDIDATE_K, floor)
            .await
            .expect("prepare");
        r.hits_to_rows_async(r.run_prepared_in_blob_ids(prep).expect("run"))
            .await
            .expect("rows")
    }

    /// A word count no document of the file can reach skips the file, and
    /// still reports the postings it fetched to learn that, as the plain
    /// union of the same words does.
    #[tokio::test]
    async fn an_unreachable_word_count_reports_the_postings_it_fetched() {
        let (blob, json) = candidate_corpus();
        let r = FtsReader::open(blob, json).expect("open");
        let words: &[&str] = &["alpha", "nosuchword"];
        let prepared = |min_should_match| {
            r.prepare_clauses(
                "body",
                ClauseLists {
                    shoulds: words,
                    min_should_match,
                    ..ClauseLists::default()
                },
                CANDIDATE_K,
                f32::NEG_INFINITY,
            )
        };
        let counted = prepared(2).await.expect("counted");
        let plain = prepared(0).await.expect("plain");
        assert!(
            matches!(counted, PreparedClauses::Done { .. }),
            "premise: the file is skipped"
        );
        assert!(plain.postings_bytes() > 0, "premise: alpha has postings");
        assert_eq!(counted.postings_bytes(), plain.postings_bytes());
        assert_eq!(counted.planned_ranges(), plain.planned_ranges());
    }

    /// Scoring through candidate norms at the kth-best score returns
    /// exactly the hits, and scores, of scoring with the whole length
    /// array, for bare terms under either mode and for a lone phrase, and
    /// never reads that array.
    #[tokio::test]
    async fn candidate_norms_rank_as_the_whole_length_array_does() {
        let (blob, json) = candidate_corpus();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let idf: GlobalTermIdf = [("alpha", 2.5), ("beta", 1.5), ("the", 0.4)]
            .into_iter()
            .map(|(t, w)| (t.to_string(), w))
            .collect();
        let pair: &[&str] = &["alpha", "beta"];
        let with_the: &[&str] = &["alpha", "the"];
        let phrase = [Phrase {
            terms: vec!["the".to_string(), "alpha".to_string()],
            offsets: vec![0, 1],
            slop: 0,
        }];
        let lists = |name: &str| match name {
            "or" => ClauseLists {
                shoulds: pair,
                idf: QueryIdf::Table(&idf),
                ..ClauseLists::default()
            },
            "and" => ClauseLists {
                musts: with_the,
                idf: QueryIdf::Table(&idf),
                ..ClauseLists::default()
            },
            _ => ClauseLists {
                should_phrases: &phrase,
                idf: QueryIdf::Table(&idf),
                ..ClauseLists::default()
            },
        };
        for name in ["or", "and", "phrase"] {
            let whole = ranked(&eager, lists(name), f32::NEG_INFINITY).await;
            assert_eq!(
                whole.len(),
                CANDIDATE_K,
                "{name}: the corpus fills the top k"
            );
            let floor = whole[CANDIDATE_K - 1].1;

            let lazy = bucket_reader(&blob, json).await;
            let query = lists(name);
            let bare: Vec<(&str, u32)> = query
                .musts
                .iter()
                .chain(query.shoulds)
                .map(|&t| (t, 1))
                .collect();
            let phrases: Vec<&[String]> = query
                .should_phrases
                .iter()
                .map(|p| p.terms.as_slice())
                .collect();
            let no_view = ScoringView {
                norms: None,
                params: None,
                avgdl: None,
            };
            let norms = lazy
                .candidate_norms("body", &bare, &phrases, &idf, &no_view, floor, None, None)
                .await
                .expect("candidate norms")
                .unwrap_or_else(|| panic!("{name}: the candidates are read alone"));
            let view = lazy
                .with_scoring(&ScoringView {
                    norms: Some(CandidateNorms {
                        column: "body",
                        norms: &norms,
                    }),
                    ..no_view
                })
                .expect("a view over the candidate norms");
            assert_eq!(ranked(&view, query, floor).await, whole, "{name}");
            assert!(
                !lazy.columns[0].norms_loaded(),
                "{name}: the length array was never read"
            );
        }
    }

    /// An `Or` over more held terms than a small query has, as a prefix
    /// expands to, still scores from its candidates' buckets alone.
    #[tokio::test]
    async fn candidate_norms_serve_many_rare_terms() {
        const TERMS: u32 = 100;
        const TERM_EVERY: u32 = 30;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), true).expect("register");
        let mut next = xorshift(0x5eed_cafe);
        for doc in 0..CANDIDATE_CORPUS_DOCS {
            let mut text = vec!["red"; (1 + next() % 8) as usize].join(" ");
            if doc % TERM_EVERY == 0 && doc / TERM_EVERY < TERMS {
                text.push_str(&format!(" einst{}", doc / TERM_EVERY));
            }
            b.add_doc(0, doc, &text).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true}]"#;
        let names: Vec<String> = (0..TERMS).map(|i| format!("einst{i}")).collect();
        let terms: Vec<&str> = names.iter().map(String::as_str).collect();
        let idf: GlobalTermIdf = names
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), 5.0 + i as f32 * 0.01))
            .collect();
        let lists = || ClauseLists {
            shoulds: &terms,
            idf: QueryIdf::Table(&idf),
            ..ClauseLists::default()
        };
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let whole = ranked(&eager, lists(), f32::NEG_INFINITY).await;
        assert_eq!(whole.len(), CANDIDATE_K);
        let floor = whole[CANDIDATE_K - 1].1;
        let lazy = bucket_reader(&blob, json).await;
        let bare: Vec<(&str, u32)> = terms.iter().map(|&t| (t, 1)).collect();
        let no_view = ScoringView {
            norms: None,
            params: None,
            avgdl: None,
        };
        let norms = lazy
            .candidate_norms("body", &bare, &[], &idf, &no_view, floor, None, None)
            .await
            .expect("candidate norms")
            .expect("the candidates are read alone");
        let view = lazy
            .with_scoring(&ScoringView {
                norms: Some(CandidateNorms {
                    column: "body",
                    norms: &norms,
                }),
                ..no_view
            })
            .expect("a view over the candidate norms");
        assert_eq!(ranked(&view, lists(), floor).await, whole);
        assert!(!lazy.columns[0].norms_loaded());
    }

    /// Candidate norms are not built where they cannot help: no floor, a
    /// term without a table idf, or norms already in memory.
    #[tokio::test]
    async fn candidate_norms_step_aside_when_they_cannot_help() {
        let (blob, json) = candidate_corpus();
        let idf: GlobalTermIdf = [("alpha".to_string(), 2.5)].into_iter().collect();
        let no_view = ScoringView {
            norms: None,
            params: None,
            avgdl: None,
        };
        let lazy = bucket_reader(&blob, json).await;
        let alpha_beta = [("alpha", 1), ("beta", 1)];
        for (name, bare, floor) in [
            ("no floor", &alpha_beta[..1], f32::NEG_INFINITY),
            ("no idf", &alpha_beta[..], 1.0),
        ] {
            let built = lazy
                .candidate_norms("body", bare, &[], &idf, &no_view, floor, None, None)
                .await
                .expect("candidate norms");
            assert!(built.is_none(), "{name}");
        }
        let eager = FtsReader::open(blob, json).expect("open");
        eager.ensure_norms(0).await.expect("norms");
        let built = eager
            .candidate_norms(
                "body",
                &alpha_beta[..1],
                &[],
                &idf,
                &no_view,
                1.0,
                None,
                None,
            )
            .await
            .expect("candidate norms");
        assert!(built.is_none(), "norms in memory");
    }

    /// A term of one posting, or of one short block, weighted by the
    /// table, scores from its own documents' buckets as it does from the
    /// whole array.
    #[tokio::test]
    async fn a_rare_term_scores_from_its_own_buckets() {
        let (blob, json) = candidate_corpus();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let idf: GlobalTermIdf = [("quux", 6.0), ("zyzzyva", 3.5)]
            .into_iter()
            .map(|(t, w)| (t.to_string(), w))
            .collect();
        for term in ["quux", "zyzzyva"] {
            let terms = [term];
            let lists = || ClauseLists {
                shoulds: &terms,
                idf: QueryIdf::Table(&idf),
                ..ClauseLists::default()
            };
            let lazy = bucket_reader(&blob, json).await;
            let whole = ranked(&eager, lists(), f32::NEG_INFINITY).await;
            assert!(!whole.is_empty(), "{term}: the corpus holds it");
            assert_eq!(
                ranked(&lazy, lists(), f32::NEG_INFINITY).await,
                whole,
                "{term}"
            );
            assert!(!lazy.columns[0].norms_loaded(), "{term}: no array read");
        }
    }

    /// A document's bucket is the same whether read alone, with the whole
    /// array, or from the norms in memory.
    #[tokio::test]
    async fn doc_buckets_agree_however_they_are_read() {
        let (blob, json) = candidate_corpus();
        let docs: Vec<u32> = (0..CANDIDATE_CORPUS_DOCS).rev().step_by(7).collect();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let expected = eager
            .doc_buckets(0, &docs, CANDIDATE_MAX_RANGES)
            .await
            .expect("from the norms");
        for max_ranges in [CANDIDATE_MAX_RANGES, 0] {
            let lazy = bucket_reader(&blob, json).await;
            assert_eq!(
                lazy.doc_buckets(0, &docs, max_ranges)
                    .await
                    .expect("from the stored buckets"),
                expected,
                "at most {max_ranges} ranges"
            );
            assert!(!lazy.columns[0].norms_loaded());
        }
    }

    /// A posting's id past the documents is malformed, not an index past
    /// the norms, whether the norms are in memory, read as single buckets,
    /// or loaded on demand.
    #[tokio::test]
    async fn doc_buckets_refuse_a_document_past_the_column() {
        let (blob, json) = candidate_corpus();
        let docs = [0, CANDIDATE_CORPUS_DOCS];
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        eager.ensure_norms(0).await.expect("norms");
        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(blob.clone()));
        let checked = FtsReader::open_lazy(src, json, OpenOptions { verify_crc: true })
            .await
            .expect("open_lazy");
        let readers = [
            ("loaded", eager),
            ("single buckets", bucket_reader(&blob, json).await),
            ("loaded on demand", checked),
        ];
        for (name, r) in &readers {
            let result = r.doc_buckets(0, &docs, CANDIDATE_MAX_RANGES).await;
            assert!(
                matches!(result, Err(FtsError::Read(ReadError::Malformed(_)))),
                "{name}: {result:?}"
            );
        }
    }

    /// Where a stored-bucket directory entry keeps the column's count of
    /// scored documents.
    const N_SCORED_DOCS_IN_ENTRY: Range<usize> = 24..32;

    /// A directory that says the column scores no document loads an empty
    /// norm table; a document the column does hold is then malformed, not
    /// an index past that table. The same blob uncorrupted reads it.
    #[tokio::test]
    async fn doc_buckets_refuse_a_document_past_empty_loaded_norms() {
        let (blob, json) = candidate_corpus();
        let dir_off =
            read_u64_le(&blob[hdr::DOC_LENGTHS_DIR_OFF..hdr::DOC_LENGTHS_DIR_OFF + U64_BYTES])
                as usize;
        let mut corrupt = blob.to_vec();
        corrupt[dir_off + N_SCORED_DOCS_IN_ENTRY.start..dir_off + N_SCORED_DOCS_IN_ENTRY.end]
            .copy_from_slice(&0u64.to_le_bytes());
        let corrupt = Bytes::from(corrupt);
        for (name, blob, ok) in [("intact", &blob, true), ("no scored docs", &corrupt, false)] {
            let r = bucket_reader(blob, json).await;
            r.ensure_norms(0).await.expect("norms");
            let result = r.doc_buckets(0, &[0], CANDIDATE_MAX_RANGES).await;
            match ok {
                true => assert!(result.is_ok(), "{name}: {result:?}"),
                false => assert!(
                    matches!(result, Err(FtsError::Read(ReadError::Malformed(_)))),
                    "{name}: {result:?}"
                ),
            }
        }
    }

    /// Occurrences of each of `alpha` and `beta` in the one long document
    /// of [`a_length_past_the_stored_cap_stays_a_candidate`]: together one
    /// past the longest stored length.
    const LONG_DOC_EACH: usize = 1 << 15;

    /// A document longer than the stored cap is scored at the capped
    /// length; its candidate bound is too, so at its own score as the
    /// floor it stays a candidate and ranks as with the whole array. Bound
    /// at its uncapped length, a bucket longer, it would fall under.
    #[tokio::test]
    async fn a_length_past_the_stored_cap_stays_a_candidate() {
        const TABLE_AVGDL: f32 = 2.0;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        let long = [vec!["alpha"; LONG_DOC_EACH], vec!["beta"; LONG_DOC_EACH]].concat();
        b.add_doc(0, 0, &long.join(" ")).expect("add doc");
        b.add_doc(0, 1, "alpha beta").expect("add doc");
        b.add_doc(0, 2, "gray").expect("add doc");
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let idf: GlobalTermIdf = [("alpha", 2.5), ("beta", 1.5)]
            .into_iter()
            .map(|(t, w)| (t.to_string(), w))
            .collect();
        let terms: &[&str] = &["alpha", "beta"];
        let lists = || ClauseLists {
            shoulds: terms,
            idf: QueryIdf::Table(&idf),
            ..ClauseLists::default()
        };
        let table = ScoringView {
            norms: None,
            params: None,
            avgdl: Some(("body", TABLE_AVGDL)),
        };
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let whole = ranked(
            &eager
                .with_scoring(&table)
                .expect("a view at the table average"),
            lists(),
            f32::NEG_INFINITY,
        )
        .await;
        assert_eq!(whole[0].0, RowId::new(0), "the long document ranks first");
        let floor = whole[0].1;
        let lazy = bucket_reader(&blob, json).await;
        let norms = lazy
            .candidate_norms(
                "body",
                &[("alpha", 1), ("beta", 1)],
                &[],
                &idf,
                &table,
                floor,
                None,
                None,
            )
            .await
            .expect("candidate norms")
            .expect("the candidates are read alone");
        let view = lazy
            .with_scoring(&ScoringView {
                norms: Some(CandidateNorms {
                    column: "body",
                    norms: &norms,
                }),
                ..table
            })
            .expect("a view over the candidate norms");
        assert_eq!(ranked(&view, lists(), floor).await, whole[..1]);
    }

    /// A lone term scores from its own documents' buckets exactly when it
    /// has at most [`FEW_NORMS_MAX_DOCS`] postings, the count up to which
    /// the table's fan-out skips the length-array prewarm.
    #[tokio::test]
    async fn few_norms_cover_a_term_of_up_to_the_short_limit() {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        let at_most = FEW_NORMS_MAX_DOCS as u32;
        for doc in 0..=at_most {
            let text = match doc < at_most {
                true => "within past",
                false => "past",
            };
            b.add_doc(0, doc, text).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let idf: GlobalTermIdf = [("within", 1.0), ("past", 1.0)]
            .into_iter()
            .map(|(t, w)| (t.to_string(), w))
            .collect();
        for (term, df) in [("within", at_most), ("past", at_most + 1)] {
            let terms = [term];
            let lists = ClauseLists {
                shoulds: &terms,
                idf: QueryIdf::Table(&idf),
                ..ClauseLists::default()
            };
            let lazy = bucket_reader(&blob, json).await;
            assert_eq!(
                ranked(&lazy, lists, f32::NEG_INFINITY).await.len(),
                CANDIDATE_K
            );
            assert_eq!(
                lazy.columns[0].norms_loaded(),
                df as usize > FEW_NORMS_MAX_DOCS,
                "{term}: {df} postings"
            );
        }
    }
}
