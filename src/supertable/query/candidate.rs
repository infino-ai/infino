// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Two-pass candidate planning for SQL `WHERE` predicates over
//! FTS-indexed columns.
//!
//! ## Why
//!
//! Without an index, `SELECT title FROM supertable WHERE title = 'rust
//! async runtime'` decodes the whole `title` column and drops the
//! non-matching rows. The inverted index already knows which rows
//! contain a term, so we resolve a small **candidate row set** from the
//! postings and decode only those rows — the row-level analog of the
//! term-bloom *superfile* prune.
//!
//! ## How (two passes)
//!
//!   1. **Candidate generation (this module).** The `WHERE` `Expr` tree
//!      is lowered to a [`CandidatePlan`] — a boolean tree whose leaves
//!      retrieve rows via [`SuperfileReader::token_match`]. Evaluated
//!      against one superfile it yields a `RoaringBitmap` of candidate
//!      `local_doc_id`s, or `None` ("no usable bound — scan the
//!      superfile").
//!   2. **Verification (DataFusion).** The provider turns the candidate
//!      set into a Parquet row selection so only those rows decode, and
//!      DataFusion's `FilterExec` (filters are reported `Inexact`)
//!      re-applies the **exact** predicate. The candidate set only has
//!      to be a *superset* of the true matches.
//!
//! ## Soundness
//!
//! A row equal to `'a b'` tokenizes to a set containing both `a` and
//! `b`, so it is in the term-AND `token_match(col, [a, b], And)`.
//! Requiring the literal's tokens can only keep a non-matching row
//! (wrong order, extra words, different spacing), never drop a matching
//! one — the exact equality is verified in pass 2. `AND` with an
//! un-boundable child drops that child (keeps more rows — still a
//! superset); `OR` with any un-boundable child is itself `Unbounded`;
//! `NOT`, non-FTS columns, and range ops are `Unbounded` (a word-token
//! index can't soundly bound negation or ordering).
//!
//! `LIKE` is bounded through the term dictionary. The pattern is split
//! at its wildcards into literal fragments and each fragment is tokenized
//! with the column's analyzer. A token the fragment closes on both sides
//! (a separator inside the fragment, or the pattern's own start / end)
//! must be indexed as itself; a token bordering a wildcard may be the
//! head or tail of a longer indexed term and is widened, per superfile,
//! to every term that starts with / ends with / contains it. Which edges
//! count as closed, and which open tokens can be used at all, follows the
//! `standard` word rules — see `hard_separator` and `admits` — or, on a
//! `split_by_non_alpha` column, its simpler rule that every ASCII
//! character outside `[A-Za-z0-9]` closes a token (`non_alpha_separator`).
//! Other analyzers are not bounded. `ILIKE` is bounded the same way for
//! ASCII tokens: Arrow folds case under Unicode simple case folding, so
//! a matching row may spell `s` as `ſ` and `k` as `K`, and the expansion
//! compares dictionary terms with those folded back (`fold_term`). Tokens
//! with non-ASCII characters are not bounded under `ILIKE`. `NOT LIKE`
//! stays `Unbounded`.
//!
//! `lower(col)` with `=`, `IN`, `LIKE` or `ILIKE` is bounded like the bare
//! column when `col` is plain `standard`, whose terms are already lowercase.
//! Only ASCII tokens are required: a final `Σ` lowercases by its position, so
//! the literal may not spell a non-ASCII word as the index does.
//!
//! ## The exact shape
//!
//! One `LIKE` shape skips pass 2 entirely: `col ILIKE '%word%'` on a
//! `standard` or `split_by_non_alpha` column, where `word` is one whole
//! ASCII token, and any `AND`
//! / `OR` of such filters. The dictionary decides their rows (see
//! [`exact_contains`] and [`ExactFilter`]), the provider reports them
//! `Exact`, and the scan selects exactly those rows — every other shape
//! above stays a verified superset.
//!
//! Why one leaf is exact. Arrow matches `%f%` case-insensitively under
//! simple case folding. The one-token condition means every character of
//! `f` is a word character or a joiner the word rules keep inside a word
//! (`.` between letters, `'`, `_`, …), so an occurrence of `f` in any text
//! lies inside one word, and that word, lowercased, contains `f`
//! lowercased; conversely a word containing the lowercased `f` spells it
//! out in its row. Case folding and lowercasing agree on ASCII but for the
//! characters the dictionary walk folds back (`ſ`, the Kelvin sign) and the
//! dotted capital I, which the walk marks doubtful. A word longer than the
//! tokenizer's cut is indexed in pieces, and a match across a cut is marked
//! doubtful too. Doubtful rows are checked against their text; every other
//! row is decided by the dictionary. On a `split_by_non_alpha` column the
//! one-token condition means `f` is ASCII letters and digits, which are
//! token characters, as are `ſ` and the Kelvin sign, so the same holds: the
//! analyzer lowercases `A`-`Z` and the Kelvin sign as `standard` does and
//! keeps every other character, `ſ` included, which the walk folds back.
//! A dotted capital I stays `İ` in its term, which Arrow does not match
//! against `i` either. What the rule leaves out needs the
//! text: an anchored `f%` or `%f` (the dictionary does not know which word
//! starts or ends a value, nor the punctuation beside it), case-sensitive
//! `LIKE` (terms are lowercased), `_` and several literals (order and
//! gaps), a literal with a separator in it (a phrase), a non-ASCII literal,
//! and a column with a stopword set or stemmer.
//!
//! `lower(col) LIKE '%word%'` is exact on a `standard` column for the same
//! reason, with one difference: `ſ` lowercases to itself, so its walk does not
//! fold it to `s`.
//!
//! An equality or an `IN` list on a `keyword` column is exact too (see
//! [`exact_keyword_equality`]): that analyzer indexes each whole value as
//! one term, so the term's postings are exactly the rows equal to it.
//!
//! Why a tree of exact leaves is exact. Each leaf splits a superfile's rows
//! into proven, doubtful and false; `AND` and `OR` combine those splits row
//! by row, and a row the combination leaves doubtful is checked against the
//! whole conjunct's text. With only `AND` and `OR` above the leaves, an
//! unknown (NULL) leaf makes the conjunct true exactly when a false one
//! would, and `WHERE` keeps only the true rows; `NOT` breaks that (`NOT
//! NULL` is unknown, `NOT false` is true).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    hash::Hash,
    mem,
    sync::Arc,
};

use arrow_schema::{DataType, TimeUnit};
use datafusion::{
    common::Column,
    logical_expr::{
        Expr, Operator,
        expr::{Between, InList, Like},
    },
    scalar::ScalarValue,
};
use futures::{
    FutureExt,
    future::{BoxFuture, try_join_all},
};
use rayon::ThreadPool;
use roaring::RoaringBitmap;
use tokio::sync::Semaphore;
use tracing::debug;
use uuid::Uuid;

use crate::{
    runtime_bridge::run_on_pool_while_awaited,
    superfile::{
        ReadError, SuperfileReader,
        builder::FLAGS_COLUMN,
        fts::{
            fuzzy_term::FuzzyTerm,
            reader::{
                BoolMode, ContainsRows, FetchedTermMemo, LONG_S_ASCII, MatchWork, QueryDict,
                TermPattern,
            },
            tokenize::{
                KEYWORD_TOKENIZER, MAX_TOKEN_CHARS, SPLIT_BY_NON_ALPHA_TOKENIZER,
                STANDARD_TOKENIZER, Tokenizer,
            },
            word_pattern::WordPattern,
        },
        id_space::{Admitted, blob_id_bitmap, row_bitmap},
        range::{KeyKind, float_key, signed_key, unsigned_key},
    },
    supertable::{
        manifest::{SuperfileEntry, SuperfileUri},
        query::{
            fts::{IndexedSuperfile, PlanLocations, memos_for_plan},
            json_index::{JsonColumns, exact_json, json_leaf, value_presence},
            prune::PruneLeaf,
            text_match::{TextMatchCall, TextMatchMode, TextQuery, text_match_call},
            word_distance::word_within_call,
        },
        schema::FieldId,
    },
};

/// Deepest plan (`AND`/`OR` levels) matched on the reader pool. A match
/// recurses once per level, and a pool thread has rayon's default stack
/// (or what a caller's pool sets), far smaller than the 16 MiB query runtime
/// threads that match deeper plans. A debug build overflows a 2 MiB pool
/// thread between 150 and 200 levels; real filters sit far below 64.
const MAX_POOL_PLAN_DEPTH: usize = 64;

/// Most superfiles in one pool job. Small jobs let other queries use the pool in between.
const MAX_FILES_PER_POOL_JOB: usize = 8;

/// Fewest superfiles per pool job. With one each, waking the threads costs more than the work.
const MIN_FILES_PER_POOL_JOB: usize = 2;

/// The SQL function a filter tests a list column's elements with:
/// `array_has(column, 'value')`, also written `list_has`, `array_contains`
/// or `list_contains`, and what `'value' = ANY(column)` plans as.
pub(crate) const ARRAY_HAS: &str = "array_has";

/// What a SQL `WHERE` pushed into a search TVF admits, resolved once per
/// query against the pinned snapshot and shared by every retriever the
/// query runs (`hybrid_search` runs two): the superfiles that may hold a
/// match, and — when the index can bound rows — the candidate rows in each.
///
/// Built by `SupertableReader::candidate_scope`. The superfile set is the
/// intersection of the manifest's scalar / null / `IN` statistics pruning
/// (the same leaves the SQL scan uses, so `path = 'x'` on a table whose
/// superfiles are stats-disjoint on `path` opens only the file that can
/// hold it) with the [`CandidatePlan`]'s term-bloom survival. The rows are
/// the plan's per-superfile evaluation, tombstones already subtracted.
// No `Default`: the derived one would pair an empty `superfiles` with
// `allow: None`, which reads as "no files, but every row of every file is
// admitted" — the opposite polarity from [`CandidateScope::empty`], and a
// silent way for a future `..Default::default()` to drop the row bound.
// Construct one through `empty()`, `SupertableReader::candidate_scope` or
// `SupertableReader::rank_scope`.
//
// By default `S` is a row bitmap, which every caller can use. A ranked
// text search uses a [`RankScope`], whose sets may be blob ids.
#[derive(Debug, Clone)]
pub(crate) struct CandidateScope<S = Arc<RoaringBitmap>> {
    /// Superfiles a match may live in, in manifest order.
    pub(crate) superfiles: Vec<Arc<SuperfileEntry>>,
    /// Candidate sets per superfile URI (rows, or blob ids in a
    /// [`RankScope`]): a superset of the matching documents; a superfile
    /// absent from the map has no candidate row. `None` when the plan is
    /// [`Unbounded`](CandidatePlan::Unbounded): the index bounds no row,
    /// every row of every superfile above is a candidate, and the caller
    /// fills its top-k by over-fetching under the exact predicate.
    pub(crate) allow: Option<HashMap<SuperfileUri, S>>,
}

/// A [`CandidateScope`] for a ranked text search. A superfile's set is in blob ids when
/// [`SupertableReader::rank_scope`] chooses them, so checking it needs no doc-id map; otherwise it
/// is rows.
pub(crate) type RankScope = CandidateScope<Admitted>;

impl From<CandidateScope> for RankScope {
    fn from(scope: CandidateScope) -> Self {
        Self {
            superfiles: scope.superfiles,
            allow: scope.allow.map(|allow| {
                allow
                    .into_iter()
                    .map(|(uri, rows)| (uri, Admitted::Rows(rows)))
                    .collect()
            }),
        }
    }
}

impl CandidateScope {
    /// The rows this scope admits; `None` when no index bounds them.
    pub(crate) fn n_rows(&self) -> Option<u64> {
        let allow = self.allow.as_ref()?;
        Some(allow.values().map(|rows| rows.len()).sum())
    }
}

impl<S> CandidateScope<S> {
    /// A scope that admits nothing: no superfile can hold a match.
    pub(crate) fn empty() -> Self {
        Self {
            superfiles: Vec::new(),
            allow: Some(HashMap::new()),
        }
    }

    /// The scope's superfiles that still hold a candidate row: every one
    /// under an unbounded plan, and under a bounded one those with an entry
    /// in `allow` (a superfile whose candidate set came back empty has
    /// none). The one place the two gates - statistics survival and row
    /// survival - are read together, so a caller cannot ask about a file
    /// outside the scope and be told yes.
    pub(crate) fn admitted_superfiles(&self) -> impl Iterator<Item = &Arc<SuperfileEntry>> {
        self.superfiles.iter().filter(move |entry| {
            self.allow
                .as_ref()
                .is_none_or(|allow| allow.contains_key(&entry.uri))
        })
    }
}

impl RankScope {
    /// Whether this scope narrows the *rows* of `kept` at all: false under
    /// an unbounded plan, and false when every kept superfile's candidate
    /// set is its whole row set - a bitmap that admits every row is no gate,
    /// and a caller with a faster ungated kernel may use it. True as soon as
    /// one kept superfile has an absent or partial set. Tombstones are
    /// already subtracted from the sets, so a superfile with deleted rows
    /// reads as bounded; that is the conservative side.
    pub(crate) fn bounds_rows(&self, kept: &[Arc<SuperfileEntry>]) -> bool {
        let Some(allow) = self.allow.as_ref() else {
            return false;
        };
        kept.iter().any(|entry| {
            allow
                .get(&entry.uri)
                .is_none_or(|set| set.len() < entry.n_docs)
        })
    }
}

/// Most indexed terms one `LIKE` fragment token may widen to before the
/// index gives up on it. Each expanded term costs a df probe and a
/// posting walk, and a token this broad matches enough rows that the
/// scan wins anyway — the provider's selectivity gate would send it there
/// after paying for the probes. Sibling of the provider's `PUSHDOWN_*`
/// gates. Bounds the verified path only: the exact shape
/// ([`exact_contains`]) has no scan to fall back to and takes every term.
pub(crate) const LIKE_MAX_TERMS: usize = 1024;

/// SQL's `lower(text)`.
const LOWER_UDF: &str = "lower";

/// `LIKE` wildcard matching any run of characters, including none.
const LIKE_ANY: char = '%';

/// `LIKE` wildcard matching exactly one character.
const LIKE_ONE: char = '_';

/// The escape Arrow's `LIKE` kernel reads: the character after it is
/// literal, whatever it is.
const LIKE_ESCAPE: char = '\\';

/// ASCII characters UAX #29 lets join two words — apostrophe, quote,
/// full stop, colon, comma, semicolon, underscore (`don't`, `3.5`,
/// `a:b`, `1,000`, `x_y`, a Hebrew `"`). Any other ASCII non-alphanumeric
/// is a hard word break under the `standard` analyzer.
const WORD_JOINERS: &[char] = &['\'', '"', '.', ':', ',', ';', '_'];

/// Lowercase final sigma: `to_lowercase` spells a word-final `Σ` this way
/// and a medial one `σ` — the one context-sensitive mapping in Unicode
/// lowercasing.
const FINAL_SIGMA: char = 'ς';

/// Each range-indexed column's id and type, by name: what
/// [`CandidatePlan::from_filters`] lowers range predicates against.
pub(crate) type RangeColumns = HashMap<String, (FieldId, DataType)>;

/// The columns a predicate can be bounded on: the full-text indexed and
/// the range indexed.
struct IndexedColumns<'a, 'b> {
    fts: &'a HashSet<&'b str>,
    range: &'a RangeColumns,
    /// A column's table field id, by its current name.
    field_id: &'a dyn Fn(&str) -> Option<FieldId>,
}

/// Per column, the prefetched-term memo a superfile's plan evaluation
/// serves its exact-match terms from — built from the table-level term
/// index's postings locations, so the superfile's dictionary is not read
/// for a term the memo covers. Empty when the table has no index.
pub(crate) type TermMemos = HashMap<String, Arc<FetchedTermMemo>>;

/// A superfile-independent boolean plan over FTS term retrievals, lowered
/// once from a SQL `WHERE` clause and [`evaluate`](CandidatePlan::evaluate)d
/// per superfile to a superset of the rows satisfying the FTS-resolvable
/// part of the predicate.
///
/// A term leaf names its column by its current name and also keeps its
/// table `field` id. A superfile written before a rename keys its
/// dictionary by the old name, so each superfile lookup maps the column
/// to that superfile's own name through the id
/// ([`SuperfileReader::fts_label`]).
///
/// There is no `Not`: a leaf gives no rows for a file that holds none of its
/// column, which is right only while nothing negates a leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CandidatePlan {
    /// Rows whose `column` contains every one of `tokens` (term-AND).
    /// The candidate superset of `column = '<text tokenizing to tokens>'`;
    /// the exact predicate is re-verified by the `FilterExec` above the
    /// scan (filters are reported `Inexact`). Resolved per superfile by a
    /// single `token_match(.., And)` — postings only, no column decode —
    /// so verification + projection happen together in DataFusion's one
    /// scan pass. (An `exact_match`-per-leaf alternative was measured and
    /// rejected: it decodes the predicate column in its own pass 2, once
    /// per `OR`/`IN` branch, on top of the scan — multi-decode.)
    TermsAll {
        column: String,
        field: Option<FieldId>,
        tokens: Vec<String>,
    },
    /// Rows whose `column` contains any one of `terms` (term-OR): one
    /// `LIKE` fragment token bound to a superfile's vocabulary by
    /// [`expand`](Self::expand). Resolved by a single `token_match(.., Or)`;
    /// empty `terms` (nothing in that superfile's dictionary qualifies)
    /// matches no row, so the superfile is skipped without a scan.
    TermsAny {
        column: String,
        field: Option<FieldId>,
        terms: Vec<String>,
    },
    /// Rows whose `column` satisfies every `LIKE` fragment token, before
    /// the superfile is known: a complete token must be indexed as itself,
    /// an open-edged one as some term it is the head / tail / infix of.
    /// [`expand`](Self::expand) turns it into an `And` of `TermsAny` per
    /// superfile; `evaluate` / `estimate` do the same inline when handed
    /// the unexpanded leaf. `fold` marks an `ILIKE`: dictionary terms are
    /// compared with `ſ` / `K` folded back to `s` / `k`, the two ASCII
    /// letters whose case-folding class Arrow widens past lowercasing.
    TermsLike {
        column: String,
        field: Option<FieldId>,
        tokens: Vec<LikeToken>,
        fold: bool,
    },
    /// Rows whose column with table id `field`, of type `data_type` now,
    /// holds a value keyed within `lo..=hi`: a range or equality predicate on a
    /// range-indexed column,
    /// every conjunct on the column folded into one interval. Resolved per
    /// superfile from its range index; a superfile without one for the
    /// column is scanned. Bounds are inclusive and hold exactly the values
    /// the predicate does (`col > 5` reads from the key after 5's); the
    /// predicate is still verified above the scan as for every other leaf.
    /// `lo > hi` holds no row.
    Range {
        field: FieldId,
        data_type: DataType,
        lo: u64,
        hi: u64,
    },
    /// Intersection of children (logical `AND`).
    And(Vec<CandidatePlan>),
    /// Union of children (logical `OR`).
    Or(Vec<CandidatePlan>),
    /// No usable bound: scan the superfile and let `FilterExec` verify.
    Unbounded,
}

/// One token of a `LIKE` fragment, as the column's analyzer produced it,
/// with which of its ends may sit mid-term in a matching row's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LikeToken {
    /// The analyzer's token text (already split and lowercased).
    pub(crate) text: String,
    /// A wildcard precedes the token with no separator in between, so a
    /// matching row may hold it as the tail of a longer term.
    pub(crate) open_left: bool,
    /// A wildcard follows the token with no separator in between, so a
    /// matching row may hold it as the head of a longer term.
    pub(crate) open_right: bool,
}

impl LikeToken {
    /// Closed on both sides: the token must be indexed exactly as itself.
    fn is_complete(&self) -> bool {
        !self.open_left && !self.open_right
    }

    /// The dictionary shape the open edges call for.
    fn pattern(&self) -> TermPattern<'_> {
        match (self.open_left, self.open_right) {
            (false, false) => TermPattern::Exact(&self.text),
            (false, true) => TermPattern::Prefix(&self.text),
            (true, false) => TermPattern::Suffix(&self.text),
            (true, true) => TermPattern::Contains(&self.text),
        }
    }
}

impl CandidatePlan {
    /// Lower the conjunction of top-level `filters` (DataFusion ANDs the
    /// provider's filters together) into one plan. `fts_cols` is the set
    /// of FTS-indexed column names; `resolve` maps an FTS column to the
    /// tokenizer it was indexed with, so per-column analyzers lower query
    /// text the same way the column was tokenized at ingest. A column
    /// `resolve` cannot answer for has no index to bound against, so its
    /// predicate lowers to [`Unbounded`] — no analyzer is assumed on its
    /// behalf. Empty `fts_cols` ⇒ no FTS columns ⇒ always [`Unbounded`].
    ///
    /// `range_cols` maps each range-indexed column to its type: a range or
    /// equality on one of them lowers to a [`Range`](Self::Range) leaf.
    /// `field_id` maps a column name to its table field id, kept on each
    /// term leaf.
    pub(crate) fn from_filters(
        filters: &[Expr],
        fts_cols: &HashSet<&str>,
        range_cols: &RangeColumns,
        resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
        field_id: &dyn Fn(&str) -> Option<FieldId>,
    ) -> CandidatePlan {
        if fts_cols.is_empty() && range_cols.is_empty() {
            return CandidatePlan::Unbounded;
        }
        let cols = IndexedColumns {
            fts: fts_cols,
            range: range_cols,
            field_id,
        };
        and_combine(filters.iter().map(|f| lower(f, &cols, resolve)).collect())
    }

    /// Call `visit` with the column and terms of each leaf resolved through exact term match.
    pub(crate) fn each_terms<'a>(&'a self, visit: &mut dyn FnMut(&'a str, &'a [String])) {
        match self {
            CandidatePlan::TermsAll { column, tokens, .. } => visit(column, tokens),
            CandidatePlan::TermsAny { column, terms, .. } => visit(column, terms),
            CandidatePlan::And(children) | CandidatePlan::Or(children) => {
                children.iter().for_each(|child| child.each_terms(visit));
            }
            CandidatePlan::TermsLike { .. }
            | CandidatePlan::Range { .. }
            | CandidatePlan::Unbounded => {}
        }
    }

    /// Every `(column, terms)` this plan resolves through exact term match,
    /// deduplicated per column — what a caller asks the table-level term
    /// index for, so each superfile can resolve them from its postings
    /// alone. `LIKE` tokens are left out: they expand per superfile.
    pub(crate) fn term_requests(&self) -> HashMap<String, Vec<String>> {
        let mut out: HashMap<String, Vec<String>> = HashMap::new();
        self.each_terms(&mut |column, terms| {
            out.entry(column.to_owned())
                .or_default()
                .extend(terms.iter().cloned());
        });
        for terms in out.values_mut() {
            terms.sort_unstable();
            terms.dedup();
        }
        out
    }

    /// The values of a plan that admits rows holding every word of any one of them, all in one
    /// column, with that column; `None` for any other plan.
    pub(crate) fn values_of_one_column(&self) -> Option<(&str, Vec<&[String]>)> {
        match self {
            CandidatePlan::TermsAll { column, tokens, .. } => Some((column, vec![tokens])),
            CandidatePlan::Or(children) => {
                let mut children = children.iter().map(CandidatePlan::values_of_one_column);
                let (column, mut values) = children.next()??;
                for child in children {
                    let (of, more) = child?;
                    if of != column {
                        return None;
                    }
                    values.extend(more);
                }
                Some((column, values))
            }
            CandidatePlan::And(_)
            | CandidatePlan::TermsAny { .. }
            | CandidatePlan::TermsLike { .. }
            | CandidatePlan::Range { .. }
            | CandidatePlan::Unbounded => None,
        }
    }

    /// Evaluate against one superfile's reader. `Ok(None)` means "no bound,
    /// scan all rows"; `Ok(Some(bitmap))` is the candidate `local_doc_id`
    /// superset (possibly empty). `TermsAll` is one `token_match(.., And)`;
    /// `And`/`Or` intersect/union children. The second element sums the
    /// posting-walk work of every `TermsAll` leaf the evaluation touched (an
    /// early-out keeps the work already done), so the caller can flush it per
    /// superfile.
    ///
    /// `pool` is where a `LIKE` leaf's dictionary walk and a range decode
    /// run. With `None`, a range decode runs inline when not in a tokio task
    /// (as on a pool thread), but a `LIKE` walk goes to rayon's global pool.
    pub(crate) fn evaluate<'a>(
        &'a self,
        reader: &'a SuperfileReader,
        pool: Option<&'a ThreadPool>,
        memos: &'a TermMemos,
        dict: &'a QueryDict,
    ) -> BoxFuture<'a, Result<(Option<RoaringBitmap>, MatchWork), ReadError>> {
        self.evaluate_in(SetSpace::Rows, reader, pool, memos, dict)
    }

    /// [`Self::evaluate`] with the sets built in `space`. Ask for blob ids only when the plan has
    /// no range leaf: a range index gives rows, so it cannot bound blob ids.
    pub(crate) fn evaluate_in<'a>(
        &'a self,
        space: SetSpace,
        reader: &'a SuperfileReader,
        pool: Option<&'a ThreadPool>,
        memos: &'a TermMemos,
        dict: &'a QueryDict,
    ) -> BoxFuture<'a, Result<(Option<RoaringBitmap>, MatchWork), ReadError>> {
        Box::pin(async move {
            match self {
                CandidatePlan::Unbounded => Ok((None, MatchWork::default())),
                CandidatePlan::TermsAll {
                    column,
                    field,
                    tokens,
                } => {
                    // A file that holds none of the column has no row.
                    let Some(file_column) = reader.fts_label(*field, column) else {
                        return Ok((Some(RoaringBitmap::new()), MatchWork::default()));
                    };
                    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
                    let memo = memos.get(column).map(Arc::as_ref);
                    let (set, work) =
                        term_match(space, reader, file_column, memo, &refs, BoolMode::And, dict)
                            .await?;
                    Ok((Some(set), work))
                }
                CandidatePlan::TermsAny {
                    column,
                    field,
                    terms,
                } => {
                    // No qualifying term in this superfile ⇒ no row, decided
                    // here rather than left to the match's empty-input rule.
                    if terms.is_empty() {
                        return Ok((Some(RoaringBitmap::new()), MatchWork::default()));
                    }
                    // A file that holds none of the column has no row.
                    let Some(file_column) = reader.fts_label(*field, column) else {
                        return Ok((Some(RoaringBitmap::new()), MatchWork::default()));
                    };
                    let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
                    let memo = memos.get(column).map(Arc::as_ref);
                    let (set, work) =
                        term_match(space, reader, file_column, memo, &refs, BoolMode::Or, dict)
                            .await?;
                    Ok((Some(set), work))
                }
                CandidatePlan::TermsLike {
                    column,
                    field,
                    tokens,
                    fold,
                } => {
                    let (expanded, mut work) =
                        expand_like(reader, column, *field, tokens, *fold, true, pool, dict)
                            .await?;
                    let (docs, eval_work) = expanded
                        .evaluate_in(space, reader, pool, memos, dict)
                        .await?;
                    work.merge(eval_work);
                    Ok((docs, work))
                }
                CandidatePlan::Range {
                    field,
                    data_type,
                    lo,
                    hi,
                } => match space {
                    SetSpace::Rows => {
                        let rows = reader.range_rows(*field, data_type, *lo, *hi, pool).await?;
                        Ok((rows, MatchWork::default()))
                    }
                    // Callers ask for blob ids only where the file's statistics put every row in
                    // the range ([`Self::ranges_hold_every_row`]), so it bounds nothing. Were one
                    // to ask elsewhere, `None` still bounds nothing: every document stays a
                    // candidate and the answer is still right.
                    SetSpace::BlobIds => {
                        debug_assert!(
                            reader.range_holds_every_row(*field, data_type, *lo, *hi),
                            "a range leaf cutting the file evaluated in blob ids"
                        );
                        Ok((None, MatchWork::default()))
                    }
                },
                CandidatePlan::And(children) => {
                    let mut acc: Option<RoaringBitmap> = None;
                    let mut work = MatchWork::default();
                    for c in children {
                        let (child, child_work) =
                            c.evaluate_in(space, reader, pool, memos, dict).await?;
                        work.merge(child_work);
                        if let Some(bm) = child {
                            acc = Some(match acc {
                                Some(a) => a & bm,
                                None => bm,
                            });
                            if acc.as_ref().is_some_and(RoaringBitmap::is_empty) {
                                return Ok((Some(RoaringBitmap::new()), work));
                            }
                        }
                        // A `None` (unbounded) child adds no constraint.
                    }
                    Ok((acc, work))
                }
                CandidatePlan::Or(children) => {
                    let mut acc = RoaringBitmap::new();
                    let mut work = MatchWork::default();
                    for c in children {
                        let (child, child_work) =
                            c.evaluate_in(space, reader, pool, memos, dict).await?;
                        work.merge(child_work);
                        match child {
                            Some(bm) => acc |= bm,
                            // An unbounded branch makes the union unbounded.
                            None => return Ok((None, work)),
                        }
                    }
                    Ok((Some(acc), work))
                }
            }
        })
    }
}

/// Which ids [`CandidatePlan::evaluate_in`] builds a superfile's set in.
pub(crate) use crate::superfile::id_space::SetSpace;

/// One term leaf's matches in `space`. `column` is the superfile's name for the column, paired
/// with the memo that serves its terms.
async fn term_match(
    space: SetSpace,
    reader: &SuperfileReader,
    column: &str,
    memo: Option<&FetchedTermMemo>,
    terms: &[&str],
    mode: BoolMode,
    dict: &QueryDict,
) -> Result<(RoaringBitmap, MatchWork), ReadError> {
    Ok(match space {
        SetSpace::Rows => {
            let (rows, work) = reader
                .token_match_prefetched(column, terms, mode, memo, dict)
                .await?;
            (row_bitmap(&rows), work)
        }
        SetSpace::BlobIds => {
            let (ids, work) = reader
                .token_match_prefetched_in_blob_ids(column, terms, mode, memo, dict)
                .await?;
            (blob_id_bitmap(&ids), work)
        }
    })
}

/// A superfile's index is worth using only when its estimated matches are at most `index` and
/// below `density_cap`. Past that, the matching rows fill every page and a plain scan wins.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectionGate {
    pub(crate) index: u64,
    pub(crate) density_cap: u64,
}

impl SelectionGate {
    /// The smallest estimate this gate turns down.
    pub(crate) fn turned_down_at(self) -> u64 {
        self.density_cap.min(self.index.saturating_add(1))
    }

    fn pays(self, estimate: u64) -> bool {
        estimate <= self.index && estimate < self.density_cap
    }
}

/// One superfile's rows from its index (`None`: scan it all), and the work finding them took.
pub(crate) struct Resolved {
    pub(crate) rows: Option<RoaringBitmap>,
    pub(crate) work: MatchWork,
}

/// One superfile for [`CandidatePlan::resolve_resident_on_pool`].
pub(crate) struct PoolFile {
    pub(crate) reader: Arc<SuperfileReader>,
    pub(crate) superfile: Uuid,
    pub(crate) gate: SelectionGate,
}

/// For each `OR` of words on one column (an `IN` list), its branches by the word the fewest
/// superfiles hold. A superfile then looks at the few branches it may match, not at each one.
/// Keyed by the address of the `OR`'s branches, which holds while the plan it was built from does.
#[derive(Default)]
pub(crate) struct BranchesByWord(HashMap<usize, (String, HashMap<String, Vec<usize>>)>);

impl BranchesByWord {
    pub(crate) fn new(plan: &CandidatePlan, locations: &PlanLocations) -> Self {
        let mut out = Self::default();
        out.add(plan, locations);
        out
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn add(&mut self, plan: &CandidatePlan, locations: &PlanLocations) {
        match plan {
            CandidatePlan::And(children) => {
                children.iter().for_each(|child| self.add(child, locations));
            }
            CandidatePlan::Or(children) => {
                if let Some(keyed) = Self::of(children, locations) {
                    self.0.insert(children.as_ptr().addr(), keyed);
                }
            }
            _ => {}
        }
    }

    /// `None` for an `OR` of anything but words on one column the index was asked about.
    fn of(
        children: &[CandidatePlan],
        locations: &PlanLocations,
    ) -> Option<(String, HashMap<String, Vec<usize>>)> {
        let CandidatePlan::TermsAll { column, .. } = children.first()? else {
            return None;
        };
        let holders = locations.get(column)?.holders()?;
        let mut by_word: HashMap<String, Vec<usize>> = HashMap::new();
        for (at, child) in children.iter().enumerate() {
            match child {
                CandidatePlan::TermsAll {
                    column: c, tokens, ..
                } if c == column => {
                    let rarest = tokens
                        .iter()
                        .min_by_key(|token| holders.get(token.as_str()).copied().unwrap_or(0))?;
                    by_word.entry(rarest.clone()).or_default().push(at);
                }
                _ => return None,
            }
        }
        Some((column.clone(), by_word))
    }
}

impl CandidatePlan {
    /// [`Self::evaluate`] on a `pool` thread when `reader` holds its indexes
    /// in memory (`parquet_bytes` is set; a hybrid reader lacks only its
    /// vector blob, which a match never reads), so planning matches many
    /// superfiles at once.
    ///
    /// A local read never yields: it hits memory or blocks the thread on a
    /// page fault. So matches polled together on one task run one after
    /// another; on the pool each gets its own thread. A lazy reader's reads
    /// wait on the network and already overlap, so its match stays here.
    ///
    /// A plan deeper than [`MAX_POOL_PLAN_DEPTH`] stays here too: its match
    /// would overflow a pool thread's stack, which aborts the process.
    ///
    /// A match that would wait on the pool (another query filling a shared
    /// cell) gives up there, releases its slot and reruns here: wasted work,
    /// never a wrong answer. A match holds one of `slots` while on the pool,
    /// which bounds how many one query puts there.
    pub(crate) async fn evaluate_on_pool(
        self: Arc<Self>,
        reader: Arc<SuperfileReader>,
        superfile: Uuid,
        pool: &ThreadPool,
        slots: &Semaphore,
        mut memos: TermMemos,
        dict: Arc<QueryDict>,
    ) -> Result<(Option<RoaringBitmap>, MatchWork), ReadError> {
        // A `LIKE` leaf hands its dictionary walk to a pool itself, which
        // would leave that walk running on the global pool when the poll
        // below gives up. Callers expand `LIKE` first (see `Self::expand`).
        if reader.parquet_bytes().is_some()
            && !self.has_like()
            && self.depth() <= MAX_POOL_PLAN_DEPTH
        {
            let _slot = slots
                .acquire()
                .await
                .map_err(|_| ReadError::TaskDropped("planning match slot"))?;
            let plan = Arc::clone(&self);
            let local = Arc::clone(&reader);
            let local_dict = Arc::clone(&dict);
            // `memos` rides along and comes back, so the fallback below can
            // reuse it without a copy.
            let (matched, returned) =
                run_on_pool_while_awaited(pool, "planning match", move || {
                    let matched = plan
                        .evaluate(&local, None, &memos, &local_dict)
                        .now_or_never();
                    (matched, memos)
                })
                .await
                .map_err(|e| ReadError::TaskDropped(e.0))?;
            if let Some(matched) = matched {
                return matched;
            }
            // Rare and harmless once, but if resident matches fell back
            // routinely they would each do their work twice, and a bench
            // would still read flat against main.
            debug!(
                %superfile,
                "a resident match could not finish on the pool; rerunning it on the planning task"
            );
            memos = returned;
        }
        self.evaluate(&reader, Some(pool), &memos, &dict).await
    }

    /// Runs [`Self::resolve`] for resident superfiles on `pool`, in jobs of up to
    /// [`MAX_FILES_PER_POOL_JOB`]. On the planning task they would run one by one, since a local read
    /// never waits.
    ///
    /// Entry `i` is for `files[i]`. It is `None`, and the caller resolves that file itself, when:
    /// - its reader is lazy, or a step would wait on another query,
    /// - the plan has a `LIKE` or is too deep for a pool thread (see [`Self::evaluate_on_pool`]),
    /// - there are fewer than [`MIN_FILES_PER_POOL_JOB`] superfiles per job (then all are `None`).
    pub(crate) async fn resolve_resident_on_pool(
        self: Arc<Self>,
        files: Vec<PoolFile>,
        locations: Arc<PlanLocations>,
        branches: Arc<BranchesByWord>,
        pool: &ThreadPool,
        slots: &Semaphore,
    ) -> Result<Vec<Option<Resolved>>, ReadError> {
        let mut resolved: Vec<Option<Resolved>> = files.iter().map(|_| None).collect();
        // Lazy files go back to the caller without a job, and don't count toward the job size.
        let resident: Vec<(usize, PoolFile)> = files
            .into_iter()
            .enumerate()
            .filter(|(_, file)| file.reader.parquet_bytes().is_some())
            .collect();
        let per_job = resident.len().div_ceil(pool.current_num_threads().max(1));
        if per_job < MIN_FILES_PER_POOL_JOB || self.has_like() || self.depth() > MAX_POOL_PLAN_DEPTH
        {
            return Ok(resolved);
        }
        let per_job = per_job.min(MAX_FILES_PER_POOL_JOB);
        let mut resident = resident.into_iter().peekable();
        let mut jobs = Vec::new();
        while resident.peek().is_some() {
            let job: Vec<(usize, PoolFile)> = resident.by_ref().take(per_job).collect();
            let plan = Arc::clone(&self);
            let locations = Arc::clone(&locations);
            let branches = Arc::clone(&branches);
            jobs.push(async move {
                let _slot = slots
                    .acquire()
                    .await
                    .map_err(|_| ReadError::TaskDropped("planning match slot"))?;
                run_on_pool_while_awaited(pool, "planning match", move || {
                    job.iter()
                        .map(|(i, file)| (*i, plan.resolve_resident(file, &locations, &branches)))
                        .collect::<Vec<_>>()
                })
                .await
                .map_err(|e| ReadError::TaskDropped(e.0))
            });
        }
        for (i, result) in try_join_all(jobs).await?.into_iter().flatten() {
            resolved[i] = result.transpose()?;
        }
        Ok(resolved)
    }

    /// [`Self::resolve`] for one resident superfile in one poll. `None` if a step would wait.
    fn resolve_resident(
        self: &Arc<Self>,
        file: &PoolFile,
        locations: &PlanLocations,
        branches: &BranchesByWord,
    ) -> Option<Result<Resolved, ReadError>> {
        let reader = Arc::clone(&file.reader);
        let located = IndexedSuperfile {
            locations,
            superfile: file.superfile,
        };
        let resolved = self
            .for_superfile(branches, located, file.gate.turned_down_at())
            .resolve(
                reader,
                file.superfile,
                locations,
                file.gate,
                None,
                Arc::default(),
            )
            .now_or_never();
        if resolved.is_none() {
            // Should be rare: the planning task redoes this superfile's work.
            debug!(
                superfile = %file.superfile,
                "a resident index step could not finish on the pool; rerunning it on the planning task"
            );
        }
        resolved
    }

    /// This plan for one superfile: its `OR`s keep only the branches whose every word the index
    /// lists there. One left with `most` branches or more bounds nothing, as the estimate counts
    /// at least a row for each. Admits every matching row.
    pub(crate) fn for_superfile(
        self: &Arc<Self>,
        branches: &BranchesByWord,
        located: IndexedSuperfile<'_>,
        most: u64,
    ) -> Arc<CandidatePlan> {
        match self.narrowed(branches, located, most) {
            Some(plan) => Arc::new(plan),
            None => Arc::clone(self),
        }
    }

    /// [`Self::for_superfile`], or `None` when it leaves the plan as it is.
    fn narrowed(
        &self,
        branches: &BranchesByWord,
        located: IndexedSuperfile<'_>,
        most: u64,
    ) -> Option<CandidatePlan> {
        match self {
            CandidatePlan::And(children) => {
                let narrowed: Vec<Option<CandidatePlan>> = children
                    .iter()
                    .map(|child| child.narrowed(branches, located, most))
                    .collect();
                if narrowed.iter().all(Option::is_none) {
                    return None;
                }
                let children = children
                    .iter()
                    .zip(narrowed)
                    .map(|(child, narrowed)| narrowed.unwrap_or_else(|| child.clone()));
                Some(and_combine(children.collect()))
            }
            CandidatePlan::Or(children) => {
                let (column, by_word) = branches.0.get(&children.as_ptr().addr())?;
                let held = located.held(column)?;
                let mut kept: Vec<usize> = Vec::new();
                for word in held.terms() {
                    for &at in by_word.get(word).into_iter().flatten() {
                        let CandidatePlan::TermsAll { tokens, .. } = &children[at] else {
                            continue;
                        };
                        if tokens.iter().all(|token| held.df(token) != Some(0)) {
                            kept.push(at);
                        }
                    }
                    if kept.len() as u64 >= most {
                        return Some(CandidatePlan::Unbounded);
                    }
                }
                kept.sort_unstable();
                match kept.len() {
                    0 => Some(CandidatePlan::TermsAny {
                        column: column.clone(),
                        field: None,
                        terms: Vec::new(),
                    }),
                    n if n == children.len() => None,
                    _ => Some(or_combine(
                        kept.into_iter().map(|at| children[at].clone()).collect(),
                    )),
                }
            }
            _ => None,
        }
    }

    /// One superfile's index step: estimate the matches, and if the index is worth it (`gate`),
    /// load the postings and match. With `pool` the match runs there, without it all runs here.
    pub(crate) async fn resolve(
        self: Arc<Self>,
        reader: Arc<SuperfileReader>,
        superfile: Uuid,
        locations: &PlanLocations,
        gate: SelectionGate,
        pool: Option<(&ThreadPool, &Semaphore)>,
        dict: Arc<QueryDict>,
    ) -> Result<Resolved, ReadError> {
        let located = IndexedSuperfile {
            locations,
            superfile,
        };
        let (estimate, mut work) = self
            .estimate(
                &reader,
                pool.map(|(pool, _)| pool),
                Some(located),
                &dict,
                gate.turned_down_at(),
            )
            .await?;
        if !gate.pays(estimate) {
            return Ok(Resolved { rows: None, work });
        }
        let memos = memos_for_plan(&reader, &self, locations, superfile).await;
        let (rows, matched) = match pool {
            Some((pool, slots)) => {
                self.evaluate_on_pool(reader, superfile, pool, slots, memos, dict)
                    .await?
            }
            None => self.evaluate(&reader, None, &memos, &dict).await?,
        };
        work.merge(matched);
        Ok(Resolved { rows, work })
    }

    /// This plan's manifest-only survival gate, as prune leaves to check
    /// beside others in one pass: the term blooms and term index of every
    /// superfile that *could* match. Empty when there is no gate: the plan,
    /// or one of its `OR` branches, bounds no superfile.
    pub(crate) fn survival_leaves(&self) -> Vec<PruneLeaf> {
        let mut groups = Vec::new();
        if !self.collect_survival_or_groups(&mut groups) {
            return Vec::new();
        }
        // One group is a plain conjunction; several are an `OR` of them.
        match groups.len() {
            1 => groups.swap_remove(0),
            _ => PruneLeaf::any_of(groups).into_iter().collect(),
        }
    }

    /// Flatten this plan into one bloom-conjunction group per `OR` branch.
    fn collect_survival_or_groups(&self, groups: &mut Vec<Vec<PruneLeaf>>) -> bool {
        match self {
            CandidatePlan::Or(children) => children
                .iter()
                .all(|child| child.collect_survival_or_branch(groups)),
            other => other.collect_survival_or_branch(groups),
        }
    }

    /// Append one `OR` branch as a single conjunctive leaf group. A branch
    /// that yields no leaf at all (a `LIKE` whose tokens are all open on
    /// the left — no summary bounds a suffix or infix) constrains no
    /// superfile, so the whole disjunction has no gate: `false`, not an
    /// empty group, which the caller would read as "nothing survives".
    fn collect_survival_or_branch(&self, groups: &mut Vec<Vec<PruneLeaf>>) -> bool {
        match self {
            CandidatePlan::Unbounded => false,
            CandidatePlan::Or(children) => children
                .iter()
                .all(|child| child.collect_survival_or_branch(groups)),
            other => {
                let mut leaves = Vec::new();
                if !other.append_prune_leaves(&mut leaves) || leaves.is_empty() {
                    return false;
                }
                groups.push(leaves);
                true
            }
        }
    }

    /// Append conjunctive [`PruneLeaf`]s for this subtree. Returns `false`
    /// when the subtree contains an `OR` (not expressible as one bloom
    /// conjunction).
    fn append_prune_leaves(&self, leaves: &mut Vec<PruneLeaf>) -> bool {
        match self {
            CandidatePlan::Unbounded => true,
            CandidatePlan::TermsAll { column, tokens, .. } => {
                if tokens.is_empty() {
                    return true;
                }
                leaves.push(PruneLeaf::TermPresence {
                    column: column.clone(),
                    terms: tokens.clone(),
                    mode: BoolMode::And,
                });
                true
            }
            CandidatePlan::TermsAny { column, terms, .. } => {
                if !terms.is_empty() {
                    leaves.push(PruneLeaf::TermPresence {
                        column: column.clone(),
                        terms: terms.clone(),
                        mode: BoolMode::Or,
                    });
                }
                true
            }
            CandidatePlan::TermsLike {
                column,
                tokens,
                fold,
                ..
            } => {
                // A complete token must be present as itself → term bloom;
                // a token open only on the right must head some term → lex
                // term-range overlap. A token open on the left bounds no
                // manifest summary. Under `ILIKE` a token holding `s` may
                // be spelled with `ſ` in the dictionary, so neither summary
                // can be asked about it (`k` is safe: `K` lowercases to
                // `k` before indexing).
                let summarizable = |t: &&LikeToken| !*fold || !t.text.contains(LONG_S_ASCII);
                let complete: Vec<String> = tokens
                    .iter()
                    .filter(|t| t.is_complete())
                    .filter(summarizable)
                    .map(|t| t.text.clone())
                    .collect();
                if !complete.is_empty() {
                    leaves.push(PruneLeaf::TermPresence {
                        column: column.clone(),
                        terms: complete,
                        mode: BoolMode::And,
                    });
                }
                for token in tokens
                    .iter()
                    .filter(|t| !t.open_left && t.open_right)
                    .filter(summarizable)
                {
                    leaves.push(PruneLeaf::Prefix {
                        column: column.clone(),
                        prefix: token.text.as_bytes().to_vec(),
                    });
                }
                true
            }
            // The superfiles a range cannot reach are skipped by the
            // manifest's min / max, from the predicate itself; there is no
            // term summary to add.
            CandidatePlan::Range { .. } => true,
            CandidatePlan::And(children) => children
                .iter()
                .all(|child| child.append_prune_leaves(leaves)),
            CandidatePlan::Or(_) => false,
        }
    }

    /// Cheap upper-bound estimate of how many rows this plan would match
    /// in `reader`'s superfile, computed from per-term `df` only (no
    /// `token_match`, no posting decode). The bound follows the boolean
    /// tree: a term-`AND` can't exceed the **smallest** term's `df`
    /// (`min`); a term-`OR` (an expanded `LIKE` token) and an `OR`/`IN`
    /// union can't exceed the **sum** of their parts (capped at `n_docs`);
    /// `Unbounded` is `n_docs` (no bound). The provider uses this to skip
    /// the index pushdown when a predicate would match a large fraction of
    /// the superfile — there the matches saturate the data pages so an
    /// index `RowSelection` can't skip any, and a plain scan is cheaper.
    /// The second element sums the header-fetch work of every leaf df
    /// probe (and the dictionary walk of an unexpanded `LIKE` leaf), so
    /// the caller can flush it per superfile.
    ///
    /// `located` is the term index's view of this superfile. A leaf whose
    /// words it lists takes their `df` from it and reads nothing; other
    /// leaves read the superfile as before.
    ///
    /// Counting stops at `enough`: an estimate that reaches it may be short of the full one.
    pub(crate) fn estimate<'a>(
        &'a self,
        reader: &'a SuperfileReader,
        pool: Option<&'a ThreadPool>,
        located: Option<IndexedSuperfile<'a>>,
        dict: &'a QueryDict,
        enough: u64,
    ) -> BoxFuture<'a, Result<(u64, MatchWork), ReadError>> {
        Box::pin(async move {
            let n_docs = reader.n_docs();
            match self {
                CandidatePlan::Unbounded => Ok((n_docs, MatchWork::default())),
                CandidatePlan::TermsAll {
                    column,
                    field,
                    tokens,
                } => {
                    if tokens.is_empty() {
                        return Ok((n_docs, MatchWork::default()));
                    }
                    // Intersection ≤ the rarest token's df.
                    let (min_df, work) = fold_dfs(
                        reader,
                        located,
                        column,
                        *field,
                        tokens,
                        u64::MAX,
                        u64::min,
                        dict,
                    )
                    .await?;
                    Ok((min_df.min(n_docs), work))
                }
                CandidatePlan::TermsAny {
                    column,
                    field,
                    terms,
                } => {
                    if terms.is_empty() {
                        return Ok((0, MatchWork::default()));
                    }
                    // Union ≤ the sum of the terms' dfs.
                    let (sum, work) = fold_dfs(
                        reader,
                        located,
                        column,
                        *field,
                        terms,
                        0,
                        u64::saturating_add,
                        dict,
                    )
                    .await?;
                    Ok((sum.min(n_docs), work))
                }
                CandidatePlan::TermsLike {
                    column,
                    field,
                    tokens,
                    fold,
                } => {
                    // The index was never asked about the expanded words.
                    let (expanded, mut work) =
                        expand_like(reader, column, *field, tokens, *fold, true, pool, dict)
                            .await?;
                    let (rows, est_work) =
                        expanded.estimate(reader, pool, None, dict, enough).await?;
                    work.merge(est_work);
                    Ok((rows, work))
                }
                // The range's rows, estimated from the directory alone, the
                // blocks it cuts by the share of their key span it covers:
                // no block is read to decide whether to read blocks. A
                // superfile with no index for the column is unbounded.
                CandidatePlan::Range {
                    field,
                    data_type,
                    lo,
                    hi,
                } => {
                    let rows = reader.range_estimate(*field, data_type, *lo, *hi).await?;
                    Ok((rows.map_or(n_docs, |n| n.min(n_docs)), MatchWork::default()))
                }
                CandidatePlan::And(children) => {
                    let mut m = n_docs;
                    let mut work = MatchWork::default();
                    for c in children {
                        let (child, child_work) =
                            c.estimate(reader, pool, located, dict, enough).await?;
                        work.merge(child_work);
                        m = m.min(child);
                    }
                    Ok((m, work))
                }
                CandidatePlan::Or(children) => {
                    let mut sum: u64 = 0;
                    let mut work = MatchWork::default();
                    for c in children {
                        let (child, child_work) =
                            c.estimate(reader, pool, located, dict, enough).await?;
                        work.merge(child_work);
                        sum = sum.saturating_add(child);
                        if sum >= enough {
                            break;
                        }
                    }
                    Ok((sum.min(n_docs), work))
                }
            }
        })
    }
}

/// Fold the `df` of each of `terms` with `fold`, starting at `init`. Taken
/// from the term index when it answers every term (no read), else from one
/// batched lookup in the superfile's dictionary.
async fn fold_dfs(
    reader: &SuperfileReader,
    located: Option<IndexedSuperfile<'_>>,
    column: &str,
    field: Option<FieldId>,
    terms: &[String],
    init: u64,
    fold: fn(u64, u64) -> u64,
    dict: &QueryDict,
) -> Result<(u64, MatchWork), ReadError> {
    let indexed = located.and_then(|l| l.held(column)).and_then(|held| {
        terms
            .iter()
            .try_fold(init, |acc, term| Some(fold(acc, held.df(term)?)))
    });
    if let Some(folded) = indexed {
        return Ok((folded, MatchWork::default()));
    }
    // A file that holds none of the column holds none of the terms.
    let Some(file_column) = reader.fts_label(field, column) else {
        return Ok((
            terms.iter().fold(init, |acc, _| fold(acc, 0)),
            MatchWork::default(),
        ));
    };
    let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
    let (dfs, work) = reader.term_dfs_with_dict(file_column, &refs, dict).await?;
    Ok((dfs.into_iter().fold(init, fold), work))
}

impl CandidatePlan {
    /// Whether any leaf still needs a superfile's dictionary
    /// ([`TermsLike`](Self::TermsLike)). The provider expands such a plan
    /// once per superfile and estimates / evaluates the result, instead of
    /// paying the dictionary walk in both steps.
    pub(crate) fn has_like(&self) -> bool {
        match self {
            CandidatePlan::TermsLike { .. } => true,
            CandidatePlan::And(children) | CandidatePlan::Or(children) => {
                children.iter().any(CandidatePlan::has_like)
            }
            CandidatePlan::TermsAll { .. }
            | CandidatePlan::TermsAny { .. }
            | CandidatePlan::Range { .. }
            | CandidatePlan::Unbounded => false,
        }
    }

    /// This plan without the `LIKE` tokens that take a walk of every term of a column `skip`
    /// names. It bounds less, so it still admits every matching row.
    pub(crate) fn without_dictionary_walks(&self, skip: &dyn Fn(&str) -> bool) -> CandidatePlan {
        let each = |children: &[CandidatePlan]| {
            children
                .iter()
                .map(|child| child.without_dictionary_walks(skip))
                .collect()
        };
        match self {
            CandidatePlan::TermsLike {
                column,
                field,
                tokens,
                fold,
            } if skip(column) => {
                let tokens: Vec<LikeToken> = tokens
                    .iter()
                    .filter(|token| !token.pattern().walks_every_term(*fold))
                    .cloned()
                    .collect();
                if tokens.is_empty() {
                    return CandidatePlan::Unbounded;
                }
                CandidatePlan::TermsLike {
                    column: column.clone(),
                    field: *field,
                    tokens,
                    fold: *fold,
                }
            }
            CandidatePlan::And(children) => and_combine(each(children)),
            CandidatePlan::Or(children) => or_combine(each(children)),
            other => other.clone(),
        }
    }

    /// Whether a superfile may evaluate this plan to no bound at all: a
    /// [`TermsLike`](Self::TermsLike) token can widen past what the index
    /// enumerates, and a [`Range`](Self::Range) finds no usable index in a
    /// superfile written before the column was range-indexed, or with keys
    /// of the column's earlier type. Either way that superfile's rows are
    /// left to the filter.
    pub(crate) fn may_evaluate_unbounded(&self) -> bool {
        match self {
            CandidatePlan::TermsLike { .. } | CandidatePlan::Range { .. } => true,
            CandidatePlan::And(children) | CandidatePlan::Or(children) => {
                children.iter().any(CandidatePlan::may_evaluate_unbounded)
            }
            CandidatePlan::TermsAll { .. }
            | CandidatePlan::TermsAny { .. }
            | CandidatePlan::Unbounded => false,
        }
    }

    /// How many `AND`/`OR` levels deep this plan nests; a leaf is 1.
    fn depth(&self) -> usize {
        match self {
            CandidatePlan::And(children) | CandidatePlan::Or(children) => {
                1 + children.iter().map(CandidatePlan::depth).max().unwrap_or(0)
            }
            CandidatePlan::TermsAll { .. }
            | CandidatePlan::TermsAny { .. }
            | CandidatePlan::TermsLike { .. }
            | CandidatePlan::Range { .. }
            | CandidatePlan::Unbounded => 1,
        }
    }

    /// Whether any leaf is a [`Range`](Self::Range), which is evaluated in rows wherever it cuts
    /// a file.
    #[cfg(test)]
    pub(crate) fn has_range(&self) -> bool {
        match self {
            CandidatePlan::Range { .. } => true,
            CandidatePlan::And(children) | CandidatePlan::Or(children) => {
                children.iter().any(CandidatePlan::has_range)
            }
            CandidatePlan::TermsAll { .. }
            | CandidatePlan::TermsAny { .. }
            | CandidatePlan::TermsLike { .. }
            | CandidatePlan::Unbounded => false,
        }
    }

    /// Whether every [`Range`](Self::Range) leaf holds every row of `reader`'s superfile, by the
    /// file's statistics ([`SuperfileReader::range_holds_every_row`]): then no leaf needs rows,
    /// and the plan can be evaluated in blob ids. `true` for a plan with no range leaf.
    pub(crate) fn ranges_hold_every_row(&self, reader: &SuperfileReader) -> bool {
        match self {
            CandidatePlan::Range {
                field,
                data_type,
                lo,
                hi,
            } => reader.range_holds_every_row(*field, data_type, *lo, *hi),
            CandidatePlan::And(children) | CandidatePlan::Or(children) => children
                .iter()
                .all(|child| child.ranges_hold_every_row(reader)),
            CandidatePlan::TermsAll { .. }
            | CandidatePlan::TermsAny { .. }
            | CandidatePlan::TermsLike { .. }
            | CandidatePlan::Unbounded => true,
        }
    }

    /// Whether every bounding leaf is a [`Range`](Self::Range): the rows it
    /// selects are numbers, which cost little to decode and check.
    pub(crate) fn only_ranges(&self) -> bool {
        match self {
            CandidatePlan::Range { .. } => true,
            CandidatePlan::And(children) | CandidatePlan::Or(children) => {
                children.iter().all(CandidatePlan::only_ranges)
            }
            CandidatePlan::TermsAll { .. }
            | CandidatePlan::TermsAny { .. }
            | CandidatePlan::TermsLike { .. }
            | CandidatePlan::Unbounded => false,
        }
    }

    /// Bind every [`TermsLike`](Self::TermsLike) leaf to `reader`'s
    /// superfile: each fragment token becomes the
    /// [`TermsAny`](Self::TermsAny) of the indexed terms it covers, or
    /// `Unbounded` (dropping out of its `AND`) when more than
    /// [`LIKE_MAX_TERMS`] qualify or when the token needs the column's
    /// whole dictionary walked and `full_walk_pays(column)` says that walk
    /// is dearer than the scan it would replace. Every other node is
    /// copied. The work is the dictionary fetches performed.
    pub(crate) fn expand<'a>(
        &'a self,
        reader: &'a SuperfileReader,
        full_walk_pays: &'a (dyn Fn(&str) -> bool + Sync),
        pool: Option<&'a ThreadPool>,
        dict: &'a QueryDict,
    ) -> BoxFuture<'a, Result<(CandidatePlan, MatchWork), ReadError>> {
        Box::pin(async move {
            match self {
                CandidatePlan::TermsLike {
                    column,
                    field,
                    tokens,
                    fold,
                } => {
                    let full_walk = full_walk_pays(column);
                    expand_like(reader, column, *field, tokens, *fold, full_walk, pool, dict).await
                }
                CandidatePlan::And(children) => {
                    let (expanded, work) =
                        expand_children(reader, children, full_walk_pays, pool, dict).await?;
                    Ok((and_combine(expanded), work))
                }
                CandidatePlan::Or(children) => {
                    let (expanded, work) =
                        expand_children(reader, children, full_walk_pays, pool, dict).await?;
                    Ok((or_combine(expanded), work))
                }
                leaf => Ok((leaf.clone(), MatchWork::default())),
            }
        })
    }
}

/// Expand each child in order, summing the dictionary work.
async fn expand_children(
    reader: &SuperfileReader,
    children: &[CandidatePlan],
    full_walk_pays: &(dyn Fn(&str) -> bool + Sync),
    pool: Option<&ThreadPool>,
    dict: &QueryDict,
) -> Result<(Vec<CandidatePlan>, MatchWork), ReadError> {
    let mut expanded = Vec::with_capacity(children.len());
    let mut work = MatchWork::default();
    for child in children {
        let (plan, child_work) = child.expand(reader, full_walk_pays, pool, dict).await?;
        work.merge(child_work);
        expanded.push(plan);
    }
    Ok((expanded, work))
}

/// Bind one `TermsLike` leaf to a superfile: the `AND` of each token's
/// expansion. A token widening past [`LIKE_MAX_TERMS`], or one that needs
/// the whole dictionary walked while `allow_full_walk` is off, contributes
/// no constraint (`Unbounded`, which `and_combine` drops); every token
/// unanswered ⇒ the leaf is `Unbounded` and the superfile scans. `fold`
/// is the leaf's `ILIKE` flag; the dictionary walk runs on `pool`.
async fn expand_like(
    reader: &SuperfileReader,
    column: &str,
    field: Option<FieldId>,
    tokens: &[LikeToken],
    fold: bool,
    allow_full_walk: bool,
    pool: Option<&ThreadPool>,
    dict: &QueryDict,
) -> Result<(CandidatePlan, MatchWork), ReadError> {
    // A file that holds none of the column has no row: no term.
    let Some(file_column) = reader.fts_label(field, column) else {
        let none = CandidatePlan::TermsAny {
            column: column.to_owned(),
            field,
            terms: Vec::new(),
        };
        return Ok((none, MatchWork::default()));
    };
    // One dictionary pass widens every token of the leaf.
    let patterns: Vec<TermPattern<'_>> = tokens.iter().map(LikeToken::pattern).collect();
    let (expansions, work) = reader
        .expand_terms(
            file_column,
            &patterns,
            fold,
            LIKE_MAX_TERMS,
            allow_full_walk,
            pool,
            dict,
        )
        .await?;
    let parts = expansions
        .into_iter()
        .map(|terms| match terms {
            Some(terms) => CandidatePlan::TermsAny {
                column: column.to_owned(),
                field,
                terms,
            },
            None => CandidatePlan::Unbounded,
        })
        .collect();
    Ok((and_combine(parts), work))
}

/// Lower one `Expr` node.
fn lower(
    expr: &Expr,
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    // A JSON function on a `json_path` column is looked up in its index.
    let json = JsonColumns {
        fts: cols.fts,
        resolve,
        field_id: cols.field_id,
    };
    // So is a comparison of one's value, as the rows holding its path.
    if let Some(lookup) = json_leaf(expr, &json).or_else(|| value_presence(expr, &json)) {
        return lookup;
    }
    match expr {
        Expr::BinaryExpr(be) => match be.op {
            Operator::And => and_combine(vec![
                lower(&be.left, cols, resolve),
                lower(&be.right, cols, resolve),
            ]),
            Operator::Or => or_combine(vec![
                lower(&be.left, cols, resolve),
                lower(&be.right, cols, resolve),
            ]),
            Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
                if range_operand(&be.left, &be.right, cols.range).is_some() =>
            {
                comparison_range(&be.left, be.op, &be.right, cols.range)
            }
            Operator::Eq => eq_leaf(&be.left, &be.right, cols, resolve),
            // Inequality and arithmetic ops aren't bounded.
            _ => CandidatePlan::Unbounded,
        },
        // `BETWEEN a AND b` on a range-indexed column is the interval.
        Expr::Between(between) if !between.negated => between_range(between, cols.range),
        // `IN (a, b, …)` on an FTS column is an OR of equalities.
        Expr::InList(il) if !il.negated => in_list_leaf(il, cols, resolve),
        // `LIKE` on an FTS column is bounded through the term dictionary.
        Expr::Like(like) => like_leaf(like, cols, resolve),
        // `array_has` on a `keyword` list column is the element's term.
        Expr::ScalarFunction(call) if call.func.name() == ARRAY_HAS => {
            array_has_leaf(&call.args, cols, resolve)
        }
        // NOT, IS NULL, other functions, etc. — not soundly bounded.
        _ => CandidatePlan::Unbounded,
    }
}

/// `filters` read as one interval of keys on the range-indexed `column`,
/// with the column's id: every filter a comparison or `BETWEEN` on `column`
/// against literals, folded together, and the whole key space when there is
/// no filter.
/// `None` when any filter is something else — a filter on another column,
/// say, which the interval alone cannot answer. The interval holds exactly
/// the rows the filters do, but for a NULL, which no comparison holds and
/// no interval reaches.
pub(crate) fn single_range(
    filters: &[Expr],
    column: &str,
    range_cols: &RangeColumns,
) -> Option<(FieldId, DataType, u64, u64)> {
    let (field, data_type) = range_cols.get(column)?;
    KeyKind::of(data_type)?;
    let mut interval = (0, u64::MAX);
    for filter in filters {
        let plan = match filter {
            Expr::BinaryExpr(be) => comparison_range(&be.left, be.op, &be.right, range_cols),
            Expr::Between(between) if !between.negated => between_range(between, range_cols),
            _ => return None,
        };
        let CandidatePlan::Range {
            field: f, lo, hi, ..
        } = plan
        else {
            return None;
        };
        if f != *field {
            return None;
        }
        interval = (interval.0.max(lo), interval.1.min(hi));
    }
    Some((*field, data_type.clone(), interval.0, interval.1))
}

/// The range-indexed column (its id and type) and the literal of a
/// comparison between them, in either order, with whether the column is on
/// the left.
fn range_operand<'a>(
    left: &'a Expr,
    right: &'a Expr,
    range_cols: &'a RangeColumns,
) -> Option<(FieldId, &'a DataType, &'a ScalarValue, bool)> {
    let (column, value, column_left) = match (left, right) {
        (Expr::Column(c), Expr::Literal(v, _)) => (&c.name, v, true),
        (Expr::Literal(v, _), Expr::Column(c)) => (&c.name, v, false),
        _ => return None,
    };
    let (field, data_type) = range_cols.get(column)?;
    Some((*field, data_type, value, column_left))
}

/// Lower `column op literal` (either order) on a range-indexed column to
/// the interval of keys it can hold, or `Unbounded` for a literal the
/// column's keys do not order (a null, a NaN, another type).
fn comparison_range(
    left: &Expr,
    op: Operator,
    right: &Expr,
    range_cols: &RangeColumns,
) -> CandidatePlan {
    let Some((field, data_type, value, column_left)) = range_operand(left, right, range_cols)
    else {
        return CandidatePlan::Unbounded;
    };
    let Some((kind, key)) = literal_key(value, data_type) else {
        return CandidatePlan::Unbounded;
    };
    // `literal < column` is `column > literal`.
    let op = match (column_left, op) {
        (true, op) => op,
        (false, Operator::Lt) => Operator::Gt,
        (false, Operator::LtEq) => Operator::GtEq,
        (false, Operator::Gt) => Operator::Lt,
        (false, Operator::GtEq) => Operator::LtEq,
        (false, op) => op,
    };
    // Keys order as Arrow compares the values, floats included (IEEE total
    // order), so a strict bound is the next key over and the interval is
    // the predicate's exactly. An interval past either end of the keys
    // holds nothing.
    const EMPTY: (u64, u64) = (u64::MAX, 0);
    // A zero compares as both zeros do: the comparison is IEEE 754's, where
    // `-0.0 = 0.0`, though the keys order `-0.0` below `0.0`.
    let (below, above) = zero_keys(kind, key).unwrap_or((key, key));
    let (lo, hi) = match op {
        Operator::Eq => (below, above),
        Operator::GtEq => (below, u64::MAX),
        Operator::LtEq => (0, above),
        Operator::Gt => above.checked_add(1).map_or(EMPTY, |next| (next, u64::MAX)),
        Operator::Lt => below.checked_sub(1).map_or(EMPTY, |prev| (0, prev)),
        _ => return CandidatePlan::Unbounded,
    };
    CandidatePlan::Range {
        field,
        data_type: data_type.clone(),
        lo,
        hi,
    }
}

/// `filter` as one interval of keys on a range-indexed column that is not
/// a float: a comparison or a `BETWEEN` against literals, as the scan
/// bounds it, with the column's id and type. The range index holds exactly
/// the rows whose key lies in the interval, so where every superfile has
/// the index these are exactly the filter's rows (a NULL holds no key and
/// passes no comparison). Floats are left out, for their NaNs and signed
/// zeros. `None` for any other filter.
pub(crate) fn exact_range(
    filter: &Expr,
    range_cols: &RangeColumns,
) -> Option<(FieldId, DataType, u64, u64)> {
    let plan = match filter {
        Expr::BinaryExpr(be)
            if matches!(
                be.op,
                Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            ) =>
        {
            comparison_range(&be.left, be.op, &be.right, range_cols)
        }
        Expr::Between(between) if !between.negated => between_range(between, range_cols),
        _ => return None,
    };
    match plan {
        CandidatePlan::Range {
            field,
            data_type,
            lo,
            hi,
        } if !data_type.is_floating() => Some((field, data_type, lo, hi)),
        _ => None,
    }
}

/// Whether every row of `entry` holds a key of the column `field` in
/// `lo..=hi`, from the superfile's statistics alone: the column holds no
/// NULL there, and its lowest and highest values both lie in the interval.
/// `false` whenever the statistics cannot say: none recorded, a null count
/// unknown, or bounds whose keys the column's type does not share.
pub(crate) fn range_covers(
    entry: &SuperfileEntry,
    field: FieldId,
    data_type: &DataType,
    lo: u64,
    hi: u64,
) -> bool {
    let Some(stats) = entry.scalar_stats.column(field) else {
        return false;
    };
    if stats.null_count() != Some(0) {
        return false;
    }
    let Some((min, max)) = stats.min_max_values() else {
        return false;
    };
    match (literal_key(&min, data_type), literal_key(&max, data_type)) {
        (Some((_, min)), Some((_, max))) => lo <= min && max <= hi,
        _ => false,
    }
}

/// Lower `column BETWEEN low AND high` on a range-indexed column.
fn between_range(between: &Between, range_cols: &RangeColumns) -> CandidatePlan {
    let (Expr::Column(c), Expr::Literal(low, _), Expr::Literal(high, _)) = (
        between.expr.as_ref(),
        between.low.as_ref(),
        between.high.as_ref(),
    ) else {
        return CandidatePlan::Unbounded;
    };
    let Some((field, data_type)) = range_cols.get(&c.name) else {
        return CandidatePlan::Unbounded;
    };
    match (literal_key(low, data_type), literal_key(high, data_type)) {
        (Some((low_kind, lo)), Some((high_kind, hi))) => CandidatePlan::Range {
            field: *field,
            data_type: data_type.clone(),
            // A zero bound takes in both zeros, as in [`comparison_range`].
            lo: zero_keys(low_kind, lo).map_or(lo, |(below, _)| below),
            hi: zero_keys(high_kind, hi).map_or(hi, |(_, above)| above),
        },
        _ => CandidatePlan::Unbounded,
    }
}

/// The key a column of `data_type` stores `value` under. `None` for a
/// null, a NaN, or a literal the column's keys do not share — a timestamp
/// of another unit, one with a zone where the column has none or the other
/// way round, a negative value for an unsigned column, an integer a float
/// cannot hold exactly.
pub(crate) fn literal_key(value: &ScalarValue, data_type: &DataType) -> Option<(KeyKind, u64)> {
    let kind = KeyKind::of(data_type)?;
    let key = |k| Some((kind, k));
    // A time with no zone is a local clock reading, so its number is no instant
    // to compare with a zoned one.
    let value_type = value.data_type();
    if let (DataType::Timestamp(_, literal_zone), DataType::Timestamp(_, column_zone)) =
        (&value_type, data_type)
        && literal_zone.is_some() != column_zone.is_some()
    {
        return None;
    }
    match kind {
        KeyKind::Signed => {
            let v = match (value, data_type) {
                (ScalarValue::Date32(Some(v)), DataType::Date32) => i64::from(*v),
                (ScalarValue::Date64(Some(v)), DataType::Date64) => *v,
                (
                    ScalarValue::TimestampSecond(Some(v), _),
                    DataType::Timestamp(TimeUnit::Second, _),
                )
                | (
                    ScalarValue::TimestampMillisecond(Some(v), _),
                    DataType::Timestamp(TimeUnit::Millisecond, _),
                )
                | (
                    ScalarValue::TimestampMicrosecond(Some(v), _),
                    DataType::Timestamp(TimeUnit::Microsecond, _),
                )
                | (
                    ScalarValue::TimestampNanosecond(Some(v), _),
                    DataType::Timestamp(TimeUnit::Nanosecond, _),
                ) => *v,
                (_, DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _)) => {
                    return None;
                }
                _ => integer_literal(value)?.try_into().ok()?,
            };
            key(signed_key(v))
        }
        KeyKind::Unsigned => key(unsigned_key(integer_literal(value)?.try_into().ok()?)),
        KeyKind::Float => {
            let v = match value {
                ScalarValue::Float64(Some(v)) => *v,
                ScalarValue::Float32(Some(v)) => f64::from(*v),
                ScalarValue::Float16(Some(v)) => f64::from(*v),
                _ => {
                    let integer = integer_literal(value)?;
                    let v = integer as f64;
                    (v as i128 == integer).then_some(v)?
                }
            };
            match v.is_nan() {
                true => None,
                false => key(float_key(v)),
            }
        }
    }
}

/// The keys of `-0.0` and `0.0` when `key` is a float key of either zero:
/// SQL compares the two equal, so an interval reaching one takes in both.
fn zero_keys(kind: KeyKind, key: u64) -> Option<(u64, u64)> {
    let zeros = (float_key(-0.0), float_key(0.0));
    (kind == KeyKind::Float && (key == zeros.0 || key == zeros.1)).then_some(zeros)
}

/// An integer literal's value, whatever its width and sign.
pub(crate) fn integer_literal(value: &ScalarValue) -> Option<i128> {
    match value {
        ScalarValue::Int8(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int16(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int32(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int64(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt8(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt16(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt32(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt64(Some(v)) => Some(i128::from(*v)),
        _ => None,
    }
}

/// Lower `col = 'literal'` (either operand order) on an FTS column or
/// `lower()` of one.
fn eq_leaf(
    left: &Expr,
    right: &Expr,
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    let (text, value) = match (left, right) {
        (Expr::Literal(v, _), text) | (text, Expr::Literal(v, _)) => (text, v),
        _ => return CandidatePlan::Unbounded,
    };
    equals_leaf(text, value, cols, resolve)
}

/// Lower `text = value` for a `text` that is an FTS column or `lower()` of one.
fn equals_leaf(
    text: &Expr,
    value: &ScalarValue,
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    match text {
        Expr::Column(c) => terms_all(&c.name, value, cols, resolve),
        _ => match lowercased_column(text) {
            Some(c) => lowercased_terms_all(&c.name, value, cols, resolve),
            None => CandidatePlan::Unbounded,
        },
    }
}

/// The column of a `lower(column)` call.
pub(crate) fn lowercased_column(expr: &Expr) -> Option<&Column> {
    match expr {
        Expr::ScalarFunction(call) if call.func.name() == LOWER_UDF => match call.args.as_slice() {
            [Expr::Column(column)] => Some(column),
            _ => None,
        },
        _ => None,
    }
}

/// Lower `array_has(col, 'value')` on a list column the `keyword` analyzer
/// indexes: each element is one term, whole, so the rows holding the value
/// as an element are the rows of the term that is the value. `Unbounded`
/// for any other shape, a column another analyzer indexes, or a value that
/// is not a string literal (a NULL holds no term, as `array_has` holds for
/// no NULL).
fn array_has_leaf(
    args: &[Expr],
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    let [Expr::Column(column), Expr::Literal(value, _)] = args else {
        return CandidatePlan::Unbounded;
    };
    if resolve(&column.name).is_none_or(|tokenizer| tokenizer.name() != KEYWORD_TOKENIZER) {
        return CandidatePlan::Unbounded;
    }
    terms_all(&column.name, value, cols, resolve)
}

/// Lower `col IN ('a', 'b', …)` on an FTS column, or `lower()` of one, to an
/// OR of term-ANDs.
fn in_list_leaf(
    il: &InList,
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    let mut branches = Vec::with_capacity(il.list.len());
    for item in &il.list {
        let Expr::Literal(v, _) = item else {
            return CandidatePlan::Unbounded;
        };
        branches.push(equals_leaf(&il.expr, v, cols, resolve));
    }
    or_combine(branches)
}

/// Lower `col LIKE 'pattern'` / `col ILIKE 'pattern'` on an FTS column.
/// The pattern's literal fragments are tokenized with the column's
/// analyzer; every token the analyzer can bound soundly becomes a
/// constraint (see `admits`). All-complete tokens are the same
/// term-AND an equality lowers to, unless an `ILIKE` token holds an `s`
/// (its `ſ` spelling needs the dictionary); otherwise the leaf waits for
/// a superfile's dictionary. `Unbounded` for `NOT LIKE`, a non-column or
/// non-literal operand, a non-FTS column, an escape other than `\`, or a
/// pattern with no usable token.
fn like_leaf(
    like: &Like,
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    let Some(parts) = like_parts(like, cols.fts, resolve) else {
        return CandidatePlan::Unbounded;
    };
    let LikeParts {
        column,
        tok,
        pattern,
        fold,
        lowercased,
    } = parts;
    let tokens: Vec<LikeToken> = pattern
        .fragments
        .iter()
        .flat_map(|fragment| fragment.tokens(tok.as_ref(), fold || lowercased))
        .collect();
    if tokens.is_empty() {
        return CandidatePlan::Unbounded;
    }
    // Complete tokens are exact terms — unless `ILIKE` may have spelled
    // an `s` as `ſ`, which only the dictionary walk can find.
    let exact_terms = tokens.iter().all(LikeToken::is_complete)
        && !(fold && tokens.iter().any(|t| t.text.contains(LONG_S_ASCII)));
    if exact_terms {
        return CandidatePlan::TermsAll {
            column: column.to_owned(),
            field: (cols.field_id)(column),
            tokens: tokens.into_iter().map(|t| t.text).collect(),
        };
    }
    CandidatePlan::TermsLike {
        column: column.to_owned(),
        field: (cols.field_id)(column),
        tokens,
        fold,
    }
}

/// A `LIKE` / `ILIKE` leaf the index can reason about, parsed once for
/// both lowerings: the bounding one ([`like_leaf`]) and the exact one
/// ([`exact_contains`]).
struct LikeParts<'a> {
    /// The FTS column the pattern is matched against.
    column: &'a str,
    /// The analyzer the table indexes that column with.
    tok: Arc<dyn Tokenizer>,
    pattern: LikePattern,
    /// `ILIKE`: Arrow compares under Unicode simple case folding (ASCII
    /// fast paths aside), so the analyzers' lowercasing does not reproduce
    /// every match — this carries that to the token rules and the
    /// expansion.
    fold: bool,
    /// The text matched is `lower(column)`, not the column's own.
    lowercased: bool,
}

/// Parse `like` for the index, or `None` for a leaf it cannot bound:
/// `NOT LIKE` (no term set bounds an exclusion), a non-column or
/// non-literal operand, a non-FTS column, an escape other than `\`, a
/// column whose analysis is neither plain `standard` nor
/// `split_by_non_alpha` (see [`like_bounded_by`]), or a pattern the
/// executor rejects.
fn like_parts<'a>(
    like: &'a Like,
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Option<LikeParts<'a>> {
    // Arrow's kernel reads `\` as the escape; the executor rejects others.
    if like.negated || like.escape_char.is_some_and(|c| c != LIKE_ESCAPE) {
        return None;
    }
    let Expr::Literal(v, _) = like.pattern.as_ref() else {
        return None;
    };
    let (c, lowercased) = match like.expr.as_ref() {
        Expr::Column(c) => (c, false),
        text => (lowercased_column(text)?, true),
    };
    if !fts_cols.contains(c.name.as_str()) {
        return None;
    }
    let pattern = like_fragments(scalar_str(v)?)?;
    let tok = resolve(&c.name)?;
    if !like_bounded_by(tok.as_ref()) || (lowercased && !is_plain_standard(tok.as_ref())) {
        return None;
    }
    Some(LikeParts {
        column: &c.name,
        tok,
        pattern,
        fold: like.case_insensitive,
        lowercased,
    })
}

/// A `WHERE` conjunct the term dictionary answers exactly, with the rows it
/// matches read from the postings rather than the text: `column ILIKE
/// '%needle%'` (see [`exact_contains`]), the rows of every indexed term
/// that contains `needle`, or (`whole`) the rows of the indexed term that is
/// `needle`: one token of a `text_match`, or the value a `keyword` column is
/// compared to (see [`exact_keyword_equality`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ExactContains {
    /// The FTS column.
    pub(crate) column: String,
    /// The pattern's literal, lowercased, or a `text_match` token: one whole
    /// `standard` token. On a `keyword` column, the value compared to, byte
    /// for byte.
    pub(crate) needle: String,
    /// Which terms' rows the leaf's are.
    pub(crate) kind: LeafKind,
    /// The boolean column a leaf of the flag index ([`FLAGS_COLUMN`]) asks
    /// to be true, whose id `needle` spells; `None` for any other leaf. A
    /// file without the flag index is read from this column instead.
    pub(crate) flag: Option<FieldId>,
}

/// Which terms an [`ExactContains`] leaf reads the rows of. Ordered as a scan
/// reads them: whole terms first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum LeafKind {
    /// The term `needle` itself (`text_match`, a `keyword` equality).
    Term,
    /// The path presence term `needle` of a `json_path` column
    /// (`json_contains` on a path of keys, see `json_index::exact_json`):
    /// its rows are proven, apart from those holding the column's unindexed
    /// marker, which are doubtful.
    JsonPath,
    /// The string term `needle` of a `json_path` column (a `json_get_str`
    /// equality on a path of keys), read as [`Self::JsonPath`] is.
    JsonValue,
    /// Every term containing `needle` (`ILIKE '%needle%'`).
    Contains,
    /// Every term containing `needle`, as `lower()` spells it
    /// (`lower(column) LIKE '%needle%'`).
    LowerContains,
    /// Every term the word pattern `needle` matches, in its canonical spelling
    /// (`regexp_like(lower(column), pattern)`, see [`WordPattern`]).
    Words,
    /// Every term holding a word within an edit distance of a target, `needle` spelling both
    /// (`__word_within(column, target, max_edits)`, see `FuzzyWord`).
    Fuzzy,
    /// Every string term of a `json_path` column starting with `needle` (a `json_get_str` prefix
    /// `LIKE` on a path of keys), read as [`Self::JsonPath`] is.
    JsonPrefix,
}

impl LeafKind {
    /// Whether a `NOT` of the leaf's predicate keeps exactly the rows the leaf's do not. A
    /// `json_get_str` comparison is NULL on a row with no string at its path, and a `NOT` keeps
    /// no such row, so its leaves are never negated.
    pub(crate) fn negates(self) -> bool {
        !matches!(self, LeafKind::JsonValue | LeafKind::JsonPrefix)
    }
}

impl ExactContains {
    /// Whether the rows are the term `needle`'s own (`text_match`, a `keyword`
    /// equality) rather than those of every term a pattern covers.
    pub(crate) fn whole(&self) -> bool {
        self.kind == LeafKind::Term
    }
}

/// A `text_match` whose query holds a quoted phrase. Its rows come from the
/// positions, or, on a column without them, from [`Self::superset`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExactText {
    /// The full-text column, indexed by `standard`.
    pub(crate) column: String,
    /// The query's words and phrases.
    pub(crate) query: TextQuery,
    /// `And` for `'and'`, `Or` for `'or'`.
    pub(crate) mode: BoolMode,
}

/// `filter` as an [`ExactContains`], or `None` when it stays a bounded,
/// verified filter.
///
/// Exact only when all of these hold:
///  - `ILIKE` on a bare FTS column indexed by `standard` or
///    `split_by_non_alpha`, or `LIKE` on `lower()` of a `standard` one with no
///    capital in the pattern; never negated;
///  - the pattern is `%f%` with one literal `f` and no `_`;
///  - `f` is ASCII and tokenizes to exactly one token, `f` lowercased.
///
/// Rows the dictionary can't decide (a dotted capital I, a match across a
/// 255-char cut) come back doubtful and are checked against their text.
/// Why the rule is exact is in the module's "The exact shape" section.
pub(crate) fn exact_contains(
    filter: &Expr,
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Option<ExactContains> {
    let Expr::Like(like) = filter else {
        return None;
    };
    let parts = like_parts(like, fts_cols, resolve)?;
    // Exact for `column ILIKE` and `lower(column) LIKE`, the two folds the walk knows.
    if parts.fold == parts.lowercased || parts.pattern.any_one {
        return None;
    }
    let [fragment] = parts.pattern.fragments.as_slice() else {
        return None;
    };
    // `lower()` leaves no ASCII capital for a case-sensitive pattern to match.
    if parts.lowercased && fragment.text.contains(|c: char| c.is_ascii_uppercase()) {
        return None;
    }
    if fragment.at_start || fragment.at_end || !fragment.text.is_ascii() {
        return None;
    }
    let needle = fragment.text.to_ascii_lowercase();
    let mut tokens = parts.tok.tokenize(&fragment.text);
    let one_token = tokens.next().is_some_and(|token| token == needle) && tokens.next().is_none();
    one_token.then(|| ExactContains {
        column: parts.column.to_owned(),
        needle,
        kind: match parts.lowercased {
            true => LeafKind::LowerContains,
            false => LeafKind::Contains,
        },
        flag: None,
    })
}

/// `filter` as an [`ExactContains`] of word-pattern rows: `regexp_like(lower(col),
/// 'pattern')` or `lower(col) ~ 'pattern'` (the form the planner simplifies the
/// call to), on a bare column indexed by `split_by_non_alpha`, with `pattern` a
/// [`WordPattern`]; or `lower(col) LIKE '%literal%'`, the form the planner
/// simplifies a regex of one literal to, with the literal lowercase ASCII
/// letters and digits. `None` for any other shape, a case-insensitive or negated
/// match, a flags argument, or another analyzer.
///
/// Rows holding a piece of the tokenizer's cut length come back doubtful and are
/// checked against their text; why every other row is decided by the
/// dictionary is in [`WordPattern`]'s docs.
fn exact_word_pattern(
    filter: &Expr,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Option<ExactContains> {
    let (text, pattern) = match filter {
        Expr::Like(like)
            if !like.negated && !like.case_insensitive && like.escape_char.is_none() =>
        {
            (like.expr.as_ref(), like.pattern.as_ref())
        }
        Expr::BinaryExpr(be) if be.op == Operator::RegexMatch => {
            (be.left.as_ref(), be.right.as_ref())
        }
        Expr::ScalarFunction(call) if call.func.name() == "regexp_like" => {
            match call.args.as_slice() {
                [text, pattern] => (text, pattern),
                _ => return None,
            }
        }
        _ => return None,
    };
    let Expr::ScalarFunction(lower) = text else {
        return None;
    };
    let [Expr::Column(column)] = lower.args.as_slice() else {
        return None;
    };
    let Expr::Literal(pattern, _) = pattern else {
        return None;
    };
    if lower.func.name() != LOWER_UDF
        || resolve(&column.name)?.name() != SPLIT_BY_NON_ALPHA_TOKENIZER
    {
        return None;
    }
    let pattern = scalar_str(pattern)?;
    let pattern = match filter {
        // `%literal%`: the literal as an unbounded word pattern, refused unless it
        // is all `[a-z0-9]` (a `_` wildcard or a bracket is not).
        Expr::Like(_) => {
            let literal = pattern.strip_prefix('%')?.strip_suffix('%')?;
            if !literal
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            {
                return None;
            }
            WordPattern::parse(literal)?
        }
        _ => WordPattern::parse(pattern)?,
    };
    Some(ExactContains {
        column: column.name.clone(),
        needle: pattern.source(),
        kind: LeafKind::Words,
        flag: None,
    })
}

fn whole_token_leaf(column: &str, needle: String) -> ExactFilter {
    ExactFilter::Contains(ExactContains {
        column: column.to_owned(),
        needle,
        kind: LeafKind::Term,
        flag: None,
    })
}

impl ExactText {
    /// A word filter whose rows include every row holding this query: each
    /// phrase stands for all of its words. The phrase itself must still be
    /// checked on those rows.
    pub(crate) fn superset(&self) -> ExactFilter {
        let word = |needle: &String| whole_token_leaf(&self.column, needle.clone());
        match self.mode {
            BoolMode::And => ExactFilter::And(self.query.tokens().iter().map(word).collect()),
            BoolMode::Or => {
                ExactFilter::Or(
                    self.query
                        .words
                        .iter()
                        .map(word)
                        .chain(self.query.phrases.iter().map(|phrase| {
                            ExactFilter::And(phrase.terms.iter().map(word).collect())
                        }))
                        .collect(),
                )
            }
        }
    }
}

impl ExactFilter {
    /// This tree with each phrase leaf on a column without positions replaced by
    /// its [`ExactText::superset`], and whether the tree is still exact.
    pub(crate) fn read_without_positions(
        self,
        has_positions: &dyn Fn(&str) -> bool,
    ) -> (ExactFilter, bool) {
        match self {
            // Only a phrase needs positions: a fuzzy leaf reads none.
            ExactFilter::Text(text)
                if !text.query.phrases.is_empty() && !has_positions(&text.column) =>
            {
                (text.superset(), false)
            }
            ExactFilter::And(children) => {
                let (children, exact) = read_children(children, has_positions);
                (ExactFilter::And(children), exact)
            }
            ExactFilter::Or(children) => {
                let (children, exact) = read_children(children, has_positions);
                (ExactFilter::Or(children), exact)
            }
            // Built only over a tree already read without positions and
            // still exact (the provider's `exact_conjuncts`): a superset
            // under a `NOT` would take out rows that hold.
            ExactFilter::Not(child) => (ExactFilter::Not(child), true),
            leaf => (leaf, true),
        }
    }
}

fn read_children(
    children: Vec<ExactFilter>,
    has_positions: &dyn Fn(&str) -> bool,
) -> (Vec<ExactFilter>, bool) {
    let mut exact = true;
    let children = children
        .into_iter()
        .map(|child| {
            let (child, child_exact) = child.read_without_positions(has_positions);
            exact &= child_exact;
            child
        })
        .collect();
    (children, exact)
}

/// `filter` as the [`ExactFilter`] of a `text_match(column, query, mode)`
/// call: one whole-token leaf per query word, under `AND` for `'and'` and
/// `OR` for `'or'`, or one [`ExactText`] leaf when the query holds a
/// phrase. `None` when it is no such call, the table's schema does
/// not index its column by the call's own analyzer (`standard`, or the
/// `pattern` a call on a `pattern` column is bound to, so the postings
/// agree with it), or its query holds no token (no row matches; the
/// function says so row by row).
///
/// The column is taken from the schema, not from the FTS columns the table
/// was created with, so a text column added later is answered too. A
/// superfile written before its index has no postings for it: the scan
/// checks that superfile's rows against their text instead (see the
/// provider's `exact_rows`).
fn exact_text_match(
    filter: &Expr,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Option<ExactFilter> {
    let TextMatchCall {
        column,
        query,
        mode,
        analyzer,
    } = text_match_call(filter)?;
    if resolve(&column)?.name() != analyzer.as_str() {
        return None;
    }
    if !query.fuzzies.is_empty() {
        return Some(fuzzy_text_tree(column, query, mode));
    }
    if !query.phrases.is_empty() {
        return Some(ExactFilter::Text(ExactText {
            column,
            query,
            mode: BoolMode::from(mode),
        }));
    }
    let mut leaves: Vec<ExactFilter> = query
        .words
        .into_iter()
        .map(|needle| whole_token_leaf(&column, needle))
        .collect();
    match leaves.len() {
        0 => None,
        1 => leaves.pop(),
        _ => Some(match mode {
            TextMatchMode::All => ExactFilter::And(leaves),
            TextMatchMode::Any => ExactFilter::Or(leaves),
        }),
    }
}

/// A `text_match` query holding fuzzy words as a tree: its words and phrases
/// (one [`ExactText`], or whole-term leaves) beside one [`ExactText`] per fuzzy
/// word holding that word alone, under `OR` for `'or'` and `AND` for `'and'`.
/// A fuzzy word's rows are those of the terms it expands to over the whole
/// table, which only a scan can read: the scan replaces each fuzzy leaf with
/// those terms' leaves ([`ExactFilter::expand_fuzzies`]) before reading a row.
fn fuzzy_text_tree(column: String, query: TextQuery, mode: TextMatchMode) -> ExactFilter {
    let bool_mode = BoolMode::from(mode);
    let mut children: Vec<ExactFilter> = Vec::new();
    let TextQuery {
        words,
        phrases,
        fuzzies,
        ..
    } = query;
    if !phrases.is_empty() {
        let base = TextQuery::of_parts(words, phrases, Vec::new());
        children.push(ExactFilter::Text(ExactText {
            column: column.clone(),
            query: base,
            mode: bool_mode,
        }));
    } else {
        children.extend(
            words
                .into_iter()
                .map(|word| whole_token_leaf(&column, word)),
        );
    }
    for fuzzy in fuzzies {
        children.push(ExactFilter::Text(ExactText {
            column: column.clone(),
            query: TextQuery::of_parts(Vec::new(), Vec::new(), vec![fuzzy]),
            mode: bool_mode,
        }));
    }
    match (children.len(), mode) {
        (1, _) => children.pop().unwrap_or(ExactFilter::Or(Vec::new())),
        (_, TextMatchMode::All) => ExactFilter::And(children),
        (_, TextMatchMode::Any) => ExactFilter::Or(children),
    }
}

impl ExactFilter {
    /// This tree with each fuzzy leaf (an [`ExactText`] holding one fuzzy word,
    /// see [`fuzzy_text_tree`]) replaced by an `OR` of whole-term leaves over
    /// the terms `expansion` gives for it. `None` when `expansion` has not
    /// read one of them.
    pub(crate) fn expand_fuzzies(
        self,
        expansion: &dyn Fn(&str, &FuzzyTerm) -> Option<Vec<String>>,
    ) -> Option<ExactFilter> {
        Some(match self {
            ExactFilter::Text(text) => match text.query.fuzzies.as_slice() {
                [fuzzy] => ExactFilter::Or(
                    expansion(&text.column, fuzzy)?
                        .into_iter()
                        .map(|term| whole_token_leaf(&text.column, term))
                        .collect(),
                ),
                _ => ExactFilter::Text(text),
            },
            ExactFilter::And(children) => ExactFilter::And(
                children
                    .into_iter()
                    .map(|c| c.expand_fuzzies(expansion))
                    .collect::<Option<_>>()?,
            ),
            ExactFilter::Or(children) => ExactFilter::Or(
                children
                    .into_iter()
                    .map(|c| c.expand_fuzzies(expansion))
                    .collect::<Option<_>>()?,
            ),
            ExactFilter::Not(child) => ExactFilter::Not(Box::new(child.expand_fuzzies(expansion)?)),
            leaf @ ExactFilter::Contains(_) => leaf,
        })
    }

    /// Each fuzzy word of the tree's fuzzy leaves, with its column.
    pub(crate) fn fuzzies(&self) -> Vec<(String, FuzzyTerm)> {
        let mut out = Vec::new();
        self.for_each_leaf(&mut |leaf| {
            if let ExactFilter::Text(text) = leaf {
                out.extend(
                    text.query
                        .fuzzies
                        .iter()
                        .map(|f| (text.column.clone(), f.clone())),
                );
            }
        });
        out
    }
}

/// `filter` as the [`ExactFilter`] of `column = 'value'` or `column IN
/// ('a', 'b', ...)` on a column indexed by `keyword`: one whole-term leaf per
/// value, under `OR` for a list. A `keyword` column indexes each value as
/// one term, byte for byte, so the rows of the term that is the value are
/// exactly the rows equal to it, and a NULL holds no term, as `=` holds for
/// no NULL. `None` for any other shape, a negated list, a value that is not
/// a string literal, or a column under another analyzer.
///
/// A superfile with no `keyword` postings for the column (written before
/// its index, or under another analyzer) has its rows checked against their
/// values instead (see the provider's `exact_rows`).
fn exact_keyword_equality(
    filter: &Expr,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Option<ExactFilter> {
    let (column, values) = match filter {
        Expr::BinaryExpr(be) if be.op == Operator::Eq => {
            match (be.left.as_ref(), be.right.as_ref()) {
                (Expr::Column(c), Expr::Literal(v, _)) | (Expr::Literal(v, _), Expr::Column(c)) => {
                    (&c.name, vec![scalar_str(v)?])
                }
                _ => return None,
            }
        }
        Expr::InList(il) if !il.negated => {
            let Expr::Column(c) = il.expr.as_ref() else {
                return None;
            };
            let values = il
                .list
                .iter()
                .map(|item| match item {
                    Expr::Literal(v, _) => scalar_str(v),
                    _ => None,
                })
                .collect::<Option<Vec<&str>>>()?;
            (&c.name, values)
        }
        _ => return None,
    };
    if resolve(column)?.name() != KEYWORD_TOKENIZER {
        return None;
    }
    let mut leaves: Vec<ExactFilter> = values
        .into_iter()
        .map(|value| {
            ExactFilter::Contains(ExactContains {
                column: column.clone(),
                needle: value.to_owned(),
                kind: LeafKind::Term,
                flag: None,
            })
        })
        .collect();
    match leaves.len() {
        0 => None,
        1 => leaves.pop(),
        _ => Some(ExactFilter::Or(leaves)),
    }
}

/// `filter` as the [`ExactFilter`] of a boolean column tested true (`flag`,
/// `flag = true`, `flag IS TRUE`; the planner simplifies the second to the
/// first): one whole-term leaf of the flag index ([`FLAGS_COLUMN`]), the
/// term the column's id. A row holds the term exactly when the column is
/// true there, and neither a false nor a NULL row holds it, as none of the
/// three keeps one. `None` for any other shape, or a column the flag index
/// does not answer for (`flag_id`).
fn exact_flag(filter: &Expr, flag_id: &dyn Fn(&str) -> Option<FieldId>) -> Option<ExactFilter> {
    let is_true = |value: &ScalarValue| matches!(value, ScalarValue::Boolean(Some(true)));
    let column = match filter {
        Expr::Column(c) => c,
        Expr::IsTrue(inner) => match inner.as_ref() {
            Expr::Column(c) => c,
            _ => return None,
        },
        Expr::BinaryExpr(be) if be.op == Operator::Eq => {
            match (be.left.as_ref(), be.right.as_ref()) {
                (Expr::Column(c), Expr::Literal(v, _)) | (Expr::Literal(v, _), Expr::Column(c))
                    if is_true(v) =>
                {
                    c
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    let id = flag_id(&column.name)?;
    Some(ExactFilter::Contains(ExactContains {
        column: FLAGS_COLUMN.to_owned(),
        needle: id.to_string(),
        kind: LeafKind::Term,
        flag: Some(id),
    }))
}

/// An `AND` / `OR` tree of [`ExactContains`] and [`ExactText`] leaves, e.g.
/// `title ILIKE '%japan%' OR title ILIKE '%japanese%'`.
///
/// Leaves combine row by row ([`Self::rows`]). A NULL holds no term, so
/// every leaf reads it as false, which matches SQL only while there is no
/// `NOT` above it. For the same reason a leaf gives no rows for a file that
/// holds none of its column.
///
/// A `NOT` is exact in one place only: as a conjunct of an `AND` beside a
/// positive conjunct whose leaves are all on the one column the negated
/// tree's leaves are on ([`negation_covered`]). A row the positive conjunct
/// holds for has a value in that column, so the negated tree is true or
/// false there, never NULL, and the `AND` is the positive rows less the
/// negated ones. A negated tree of flags stands beside any positive
/// conjunct: where a file may hold a NULL in a negated flag, that flag's
/// rows are read with every other row of the file doubtful, so those rows
/// are checked against their values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExactFilter {
    Contains(ExactContains),
    Text(ExactText),
    And(Vec<ExactFilter>),
    Or(Vec<ExactFilter>),
    /// A negated tree, only ever a conjunct of an `AND` (see above).
    Not(Box<ExactFilter>),
}

/// Each key's distinct values, in first-seen order. A set beside the lists makes a long `IN` list
/// cost one lookup a value, not a pass over the values kept so far.
pub(crate) fn distinct_by_key<K: Ord + Hash + Copy, V: Hash + Eq + Copy>(
    pairs: impl IntoIterator<Item = (K, V)>,
) -> BTreeMap<K, Vec<V>> {
    let mut by_key: BTreeMap<K, Vec<V>> = BTreeMap::new();
    let mut seen = HashSet::new();
    for (key, value) in pairs {
        if seen.insert((key, value)) {
            by_key.entry(key).or_default().push(value);
        }
    }
    by_key
}

impl ExactFilter {
    /// Every [`ExactContains`] leaf of the tree, in order, repeats included.
    pub(crate) fn leaves(&self) -> Vec<&ExactContains> {
        let mut out = Vec::new();
        self.for_each_leaf(&mut |leaf| {
            if let ExactFilter::Contains(contains) = leaf {
                out.push(contains);
            }
        });
        out
    }

    /// Each column's distinct needles of each kind, in first-seen order.
    pub(crate) fn needles_by_column(&self) -> BTreeMap<(LeafKind, &str), Vec<&str>> {
        distinct_by_key(
            self.leaves()
                .into_iter()
                .map(|leaf| ((leaf.kind, leaf.column.as_str()), leaf.needle.as_str())),
        )
    }

    /// Every [`ExactText`] leaf of the tree, in order, repeats included.
    pub(crate) fn texts(&self) -> Vec<&ExactText> {
        let mut out = Vec::new();
        self.for_each_leaf(&mut |leaf| {
            if let ExactFilter::Text(text) = leaf {
                out.push(text);
            }
        });
        out
    }

    fn for_each_leaf<'a>(&'a self, f: &mut dyn FnMut(&'a ExactFilter)) {
        match self {
            ExactFilter::And(children) | ExactFilter::Or(children) => {
                for child in children {
                    child.for_each_leaf(f);
                }
            }
            ExactFilter::Not(child) => child.for_each_leaf(f),
            leaf => f(leaf),
        }
    }

    /// The columns the tree's leaves read, each once.
    pub(crate) fn columns(&self) -> HashSet<&str> {
        let mut out = HashSet::new();
        self.for_each_leaf(&mut |leaf| match leaf {
            ExactFilter::Contains(contains) => {
                out.insert(contains.column.as_str());
            }
            ExactFilter::Text(text) => {
                out.insert(text.column.as_str());
            }
            _ => {}
        });
        out
    }

    /// The tree's rows in one superfile, from each leaf's (`leaf_rows`,
    /// `text_rows`). A row is proven when the tree holds with every
    /// doubtful leaf read as false, and admitted when it holds with every
    /// doubtful leaf read as true; the admitted rows that are not proven
    /// are the doubtful ones. Under `AND` that is the intersection of the
    /// children's proven rows, and of their admitted rows; under `OR` the
    /// union of each.
    ///
    /// `None` for a `NOT` outside an `AND`: it is only ever built as a conjunct, which the `AND`
    /// subtracts, since alone it would need every row of the superfile.
    pub(crate) fn rows(
        &self,
        leaf_rows: &dyn Fn(&ExactContains) -> ContainsRows,
        text_rows: &dyn Fn(&ExactText) -> ContainsRows,
    ) -> Option<ContainsRows> {
        match self {
            ExactFilter::Contains(leaf) => Some(leaf_rows(leaf)),
            ExactFilter::Text(text) => Some(text_rows(text)),
            ExactFilter::And(children) => combine_rows(children, leaf_rows, text_rows, true),
            ExactFilter::Or(children) => combine_rows(children, leaf_rows, text_rows, false),
            ExactFilter::Not(_) => None,
        }
    }
}

/// Whether `negated`, the tree under a `NOT` conjunct, may stand beside
/// `positives`, the other conjuncts of its `AND`: its leaves are all on one
/// column, and some positive conjunct's leaves are all on that column too,
/// so every row the `AND` can hold for has a value there (see
/// [`ExactFilter`]).
pub(crate) fn negation_covered(negated: &ExactFilter, positives: &[&ExactFilter]) -> bool {
    let columns = negated.columns();
    let [column] = columns.iter().collect::<Vec<_>>()[..] else {
        return false;
    };
    // The flag index holds many columns, so no positive conjunct proves the
    // negated flags hold a value. Each file says so instead: a negated flag
    // its statistics count no NULL in is exact there, and one that may hold
    // a NULL leaves the file's other rows doubtful (see
    // `ExactCheck::negated_flags`).
    if *column == FLAGS_COLUMN {
        return positives
            .iter()
            .any(|positive| !matches!(positive, ExactFilter::Not(_)));
    }
    positives.iter().any(|positive| {
        !matches!(positive, ExactFilter::Not(_)) && positive.columns() == HashSet::from([*column])
    })
}

/// [`ExactFilter::rows`] of an `AND` (`and`) or an `OR` of `children`.
fn combine_rows(
    children: &[ExactFilter],
    leaf_rows: &dyn Fn(&ExactContains) -> ContainsRows,
    text_rows: &dyn Fn(&ExactText) -> ContainsRows,
    and: bool,
) -> Option<ContainsRows> {
    let mut proven: Option<RoaringBitmap> = None;
    let mut admitted: Option<RoaringBitmap> = None;
    // A negated conjunct's rows, subtracted once the positive ones are in:
    // a row is proven only if no doubtful negated row could take it out,
    // and admitted unless a proven negated row does.
    let mut negated_proven = RoaringBitmap::new();
    let mut negated_admitted = RoaringBitmap::new();
    for child in children {
        if let ExactFilter::Not(negated) = child
            && and
        {
            let rows = negated.rows(leaf_rows, text_rows)?;
            negated_admitted |= &rows.proven | &rows.doubtful;
            negated_proven |= rows.proven;
            continue;
        }
        let rows = child.rows(leaf_rows, text_rows)?;
        let child_admitted = &rows.proven | &rows.doubtful;
        let merge = |acc: Option<RoaringBitmap>, next: RoaringBitmap| match acc {
            Some(acc) if and => acc & next,
            Some(acc) => acc | next,
            None => next,
        };
        proven = Some(merge(proven, rows.proven));
        admitted = Some(merge(admitted, child_admitted));
    }
    let mut proven = proven.unwrap_or_default();
    let mut admitted = admitted.unwrap_or_default();
    proven -= &negated_admitted;
    admitted -= &negated_proven;
    let mut doubtful = admitted;
    doubtful -= &proven;
    Some(ContainsRows { proven, doubtful })
}

/// `filter` as an [`ExactFilter`], or `None` when some part of it is not
/// exact — then the whole conjunct stays a bounded, verified filter.
///
/// `flag_id` names the term under which the flag index holds the rows where
/// a boolean column is true ([`ManifestSnapshot::flag_id`]).
///
/// [`ManifestSnapshot::flag_id`]: crate::supertable::manifest::ManifestSnapshot::flag_id
pub(crate) fn exact_filter(
    filter: &Expr,
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
    flag_id: &dyn Fn(&str) -> Option<FieldId>,
) -> Option<ExactFilter> {
    match filter {
        Expr::BinaryExpr(be) if matches!(be.op, Operator::And | Operator::Or) => {
            let children = [&be.left, &be.right]
                .into_iter()
                .map(|side| exact_filter(side, fts_cols, resolve, flag_id))
                .collect::<Option<Vec<ExactFilter>>>()?;
            // Flatten a chain of the same operator into one node, as the
            // SQL planner nests `a OR b OR c` two at a time.
            let and = be.op == Operator::And;
            let mut flat = Vec::with_capacity(children.len());
            for child in children {
                match child {
                    ExactFilter::And(inner) if and => flat.extend(inner),
                    ExactFilter::Or(inner) if !and => flat.extend(inner),
                    other => flat.push(other),
                }
            }
            Some(match and {
                true => ExactFilter::And(flat),
                false => ExactFilter::Or(flat),
            })
        }
        _ => exact_text_match(filter, resolve)
            .or_else(|| exact_flag(filter, flag_id))
            .or_else(|| exact_keyword_equality(filter, resolve))
            .or_else(|| exact_contains(filter, fts_cols, resolve).map(ExactFilter::Contains))
            .or_else(|| exact_json(filter, fts_cols, resolve))
            .or_else(|| exact_word_pattern(filter, resolve).map(ExactFilter::Contains))
            .or_else(|| exact_word_within(filter, resolve).map(ExactFilter::Contains)),
    }
}

/// `__word_within(column, target, max_edits)` over a `split_by_non_alpha` column, which the
/// dictionary answers (see `FuzzyWord`).
fn exact_word_within(
    filter: &Expr,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Option<ExactContains> {
    let (column, fuzzy) = word_within_call(filter)?;
    if resolve(&column.name)?.name() != SPLIT_BY_NON_ALPHA_TOKENIZER {
        return None;
    }
    Some(ExactContains {
        column: column.name.clone(),
        needle: fuzzy.source(),
        kind: LeafKind::Fuzzy,
        flag: None,
    })
}

/// One maximal run of literal (non-wildcard) pattern characters, and
/// whether the pattern's own start / end bounds it (no wildcard before /
/// after it).
#[derive(Debug, PartialEq, Eq)]
struct Fragment {
    text: String,
    at_start: bool,
    at_end: bool,
}

impl Fragment {
    /// Tokenize the fragment with the column's analyzer and mark each
    /// token's open edges. An interior token is bordered by separators
    /// inside the fragment on both sides. The first token is closed on the
    /// left when the pattern starts here or the fragment's first character
    /// is a hard separator (the token began after it); the last token
    /// likewise on the right. Any other edge may continue into the text a
    /// wildcard stands for. Tokens the analyzer cannot bound soundly are
    /// dropped: a dropped constraint keeps a superset. `fold` keeps only
    /// ASCII tokens, for `ILIKE` and for `lower()` (see `admits`).
    ///
    /// A fragment word longer than [`MAX_TOKEN_CHARS`] comes back cut into
    /// pieces, and the edges between two pieces are not word boundaries: a
    /// matching row's copy of the word may start anywhere relative to the
    /// fragment, so its own cuts fall elsewhere. A token of exactly the cut
    /// length, and the token after it, are therefore dropped (a genuine
    /// word of that length goes too, which only loosens the bound).
    fn tokens(&self, tok: &dyn Tokenizer, fold: bool) -> Vec<LikeToken> {
        let texts: Vec<String> = tok.tokenize(&self.text).collect();
        let n = texts.len();
        let cut_piece: Vec<bool> = texts
            .iter()
            .map(|t| t.chars().count() == MAX_TOKEN_CHARS)
            .collect();
        // A cut piece, or the piece its cut edge runs into.
        let beside_cut = |i: usize| cut_piece[i] || (i > 0 && cut_piece[i - 1]);
        let separator: fn(char) -> bool = if tok.name() == SPLIT_BY_NON_ALPHA_TOKENIZER {
            non_alpha_separator
        } else {
            hard_separator
        };
        let left_closed = self.at_start || self.text.chars().next().is_some_and(separator);
        let right_closed = self.at_end || self.text.chars().next_back().is_some_and(separator);
        texts
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| !beside_cut(i))
            .filter_map(|(i, text)| {
                admits(
                    LikeToken {
                        text,
                        open_left: i == 0 && !left_closed,
                        open_right: i + 1 == n && !right_closed,
                    },
                    fold,
                )
            })
            .collect()
    }
}

/// A `LIKE` pattern split at its wildcards.
#[derive(Debug, PartialEq, Eq)]
struct LikePattern {
    /// The literal runs between the wildcards, in order.
    fragments: Vec<Fragment>,
    /// The pattern holds an unescaped `_`: a gap of exactly one character
    /// somewhere, which a fragment list alone does not show.
    any_one: bool,
}

/// Split a `LIKE` pattern at its wildcards into literal fragments,
/// unescaping `\x` to a literal `x` for any `x`, as Arrow's kernel reads
/// it. `None` for a trailing `\`, which the executor rejects — nothing to
/// plan.
fn like_fragments(pattern: &str) -> Option<LikePattern> {
    let mut fragments = Vec::new();
    let mut text = String::new();
    let mut any_one = false;
    // No wildcard seen yet: the next fragment starts where the pattern does.
    let mut at_start = true;
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        match c {
            LIKE_ESCAPE => text.push(chars.next()?),
            LIKE_ANY | LIKE_ONE => {
                any_one |= c == LIKE_ONE;
                if !text.is_empty() {
                    fragments.push(Fragment {
                        text: mem::take(&mut text),
                        at_start,
                        at_end: false,
                    });
                }
                at_start = false;
            }
            other => text.push(other),
        }
    }
    if !text.is_empty() {
        fragments.push(Fragment {
            text,
            at_start,
            at_end: true,
        });
    }
    Some(LikePattern { fragments, any_one })
}

/// A `LIKE` pattern read as one literal prefix, as Arrow's kernel reads it:
/// the literal, unescaped, and whether a trailing `%` (or a run of them)
/// leaves it open; a pattern with no wildcard is the literal alone. `None`
/// for any other pattern (a wildcard before the end, a `_`), an escape other
/// than `\`, and a trailing `\`.
pub(crate) fn like_prefix(pattern: &str, escape_char: Option<char>) -> Option<(String, bool)> {
    if escape_char.is_some_and(|c| c != LIKE_ESCAPE) {
        return None;
    }
    let LikePattern {
        mut fragments,
        any_one,
    } = like_fragments(pattern)?;
    if any_one || fragments.len() > 1 {
        return None;
    }
    match fragments.pop() {
        None => Some((String::new(), !pattern.is_empty())),
        Some(Fragment {
            text,
            at_start: true,
            at_end,
        }) => Some((text, !at_end)),
        Some(_) => None,
    }
}

/// Whether a column's analysis is plain `standard`, the only one whose
/// token rules this lowering reasons about; any other keeps `LIKE`
/// `Unbounded`.
///
/// A column carrying an **analysis chain** is not plain, and must not be.
/// The lowering bounds a `LIKE` fragment by the terms it tokenizes to,
/// which is only sound while a term in the index is a
/// substring-preserving image of the text: with a stemmer it is not.
/// `LIKE '%runni%'` matches the text `running`, whose indexed term is
/// `run` — so a prefix walk for `runni` finds nothing and would drop a
/// superfile that really matches. A chain reports a composite name, so
/// the name comparison excludes it.
fn is_plain_standard(tok: &dyn Tokenizer) -> bool {
    tok.name() == STANDARD_TOKENIZER
}

/// Whether the dictionary bounds a `LIKE` on a column `tok` analyzes:
/// plain `standard`, whose word rules [`hard_separator`] encodes, and
/// `split_by_non_alpha`, whose rule is simpler (see
/// [`non_alpha_separator`]). Both fold every ASCII letter, and a term of
/// either never holds the Kelvin sign, which the `ILIKE` walk relies on.
/// A stemmed or stopworded chain changes terms, `keyword` keeps whole
/// values and `pattern` keeps `_` inside words by rules not encoded here.
fn like_bounded_by(tok: &dyn Tokenizer) -> bool {
    is_plain_standard(tok) || tok.name() == SPLIT_BY_NON_ALPHA_TOKENIZER
}

/// A character that ends a `split_by_non_alpha` token wherever it
/// appears: every ASCII character outside `[A-Za-z0-9]`. There are no
/// joiners, and every non-ASCII character belongs to a token.
fn non_alpha_separator(c: char) -> bool {
    c.is_ascii() && !c.is_ascii_alphanumeric()
}

/// A character that ends a token wherever it appears, so a token next
/// to it inside a fragment has the same boundary in any row's text.
///
/// UAX #29 may join a word across a `WORD_JOINERS` character (`don't`);
/// every other ASCII non-alphanumeric always breaks. Non-ASCII
/// punctuation is left open rather than classified.
fn hard_separator(c: char) -> bool {
    c.is_ascii() && !c.is_ascii_alphanumeric() && !WORD_JOINERS.contains(&c)
}

/// Whether the index can soundly require `token` of a matching row;
/// `fold` is set for `ILIKE` and `lower()`.
fn admits(token: LikeToken, fold: bool) -> Option<LikeToken> {
    // Under `ILIKE`, Arrow folds case with Unicode simple case folding
    // (through a regex whenever the column or the pattern is not pure
    // ASCII). A non-ASCII token then matches spellings `to_lowercase`
    // never produces (`ς` for a medial `σ`, `ϐ` for `β`), so only an
    // ASCII token can be required.
    if fold && !token.text.is_ascii() {
        return None;
    }
    // `to_lowercase` spells a word-final `Σ` as `ς` and a medial one as
    // `σ`, so a token whose end may sit mid-word has two possible
    // spellings in the dictionary.
    if token.open_right && token.text.ends_with(FINAL_SIGMA) {
        return None;
    }
    Some(token)
}

/// Build a `TermsAll` leaf for `column = value`, or `Unbounded` if the
/// column isn't FTS-indexed, the value isn't a string, or it tokenizes
/// to nothing (e.g. the empty string under `standard` — no tokens to
/// bound with; under `keyword` the empty string is itself one term).
fn terms_all(
    column: &str,
    value: &ScalarValue,
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    if !cols.fts.contains(column) {
        return CandidatePlan::Unbounded;
    }
    let Some(s) = scalar_str(value) else {
        return CandidatePlan::Unbounded;
    };
    let Some(tok) = resolve(column) else {
        return CandidatePlan::Unbounded;
    };
    let tokens: Vec<String> = tok.tokenize(s).collect();
    if tokens.is_empty() {
        return CandidatePlan::Unbounded;
    }
    CandidatePlan::TermsAll {
        column: column.to_owned(),
        field: (cols.field_id)(column),
        tokens,
    }
}

/// Build a `TermsAll` leaf for `lower(column) = value` on a plain `standard`
/// column, whose terms are already lowercase. Only the ASCII tokens are
/// required: a word-final `Σ` lowercases by what surrounds it, so the value's
/// spelling of a non-ASCII word may not be the indexed one.
fn lowercased_terms_all(
    column: &str,
    value: &ScalarValue,
    cols: &IndexedColumns<'_, '_>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> CandidatePlan {
    if !cols.fts.contains(column) {
        return CandidatePlan::Unbounded;
    }
    if !resolve(column).is_some_and(|tok| is_plain_standard(tok.as_ref())) {
        return CandidatePlan::Unbounded;
    }
    let mut plan = terms_all(column, value, cols, resolve);
    if let CandidatePlan::TermsAll { tokens, .. } = &mut plan {
        tokens.retain(|token| token.is_ascii());
        if tokens.is_empty() {
            return CandidatePlan::Unbounded;
        }
    }
    plan
}

/// Extract a UTF-8 string from a scalar literal, if it is one.
pub(crate) fn scalar_str(v: &ScalarValue) -> Option<&str> {
    match v {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// Combine children under `AND`: an `Unbounded` child drops out (adds
/// no constraint), nested `And`s flatten, all-unbounded → `Unbounded`.
/// [`Range`](CandidatePlan::Range) children on one column fold into one
/// interval, their intersection: `price >= 10 AND price < 20` arrives as
/// two conjuncts, and each alone reaches most of the column, where the
/// pair reaches only the rows between.
fn and_combine(children: Vec<CandidatePlan>) -> CandidatePlan {
    let mut flat: Vec<CandidatePlan> = Vec::with_capacity(children.len());
    for c in children {
        match c {
            CandidatePlan::Unbounded => {}
            CandidatePlan::And(inner) => inner.into_iter().for_each(|c| fold_into(&mut flat, c)),
            other => fold_into(&mut flat, other),
        }
    }
    collapse(flat, true)
}

/// Push `child` onto the conjunction `flat`, intersecting it with a
/// [`Range`](CandidatePlan::Range) already there on the same column.
fn fold_into(flat: &mut Vec<CandidatePlan>, child: CandidatePlan) {
    if let CandidatePlan::Range {
        field,
        data_type,
        lo,
        hi,
    } = &child && let Some(CandidatePlan::Range {
        lo: lo_acc,
        hi: hi_acc,
        ..
    }) = flat.iter_mut().find(
        |p| matches!(p, CandidatePlan::Range { field: f, data_type: t, .. } if f == field && t == data_type),
    ) {
        *lo_acc = (*lo_acc).max(*lo);
        *hi_acc = (*hi_acc).min(*hi);
        return;
    }
    flat.push(child);
}

/// Combine children under `OR`: any `Unbounded` child makes the whole
/// union `Unbounded`; nested `Or`s flatten.
fn or_combine(children: Vec<CandidatePlan>) -> CandidatePlan {
    let mut flat = Vec::with_capacity(children.len());
    for c in children {
        match c {
            CandidatePlan::Unbounded => return CandidatePlan::Unbounded,
            CandidatePlan::Or(inner) => flat.extend(inner),
            other => flat.push(other),
        }
    }
    collapse(flat, false)
}

/// Wrap a flattened child list back into `And`/`Or`, collapsing the
/// 0- and 1-child degenerate cases.
fn collapse(mut flat: Vec<CandidatePlan>, is_and: bool) -> CandidatePlan {
    match flat.len() {
        0 => CandidatePlan::Unbounded,
        1 => flat.pop().expect("len checked == 1"),
        _ if is_and => CandidatePlan::And(flat),
        _ => CandidatePlan::Or(flat),
    }
}

/// Manifest prune leaves for the `LIKE` and `array_has` predicates in
/// `filters`, and the equalities and `IN` lists on `lower(column)`: the same
/// lowering as the candidate plan, reduced to what a superfile summary can
/// answer — a term bloom for complete tokens and a lex-range check for a
/// prefix token. Descends `AND` and aliases; anything else contributes
/// nothing (the superfile is kept).
pub(crate) fn like_prune_leaves(
    filters: &[Expr],
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Vec<PruneLeaf> {
    let mut out = Vec::new();
    for filter in filters {
        collect_like_leaves(filter, fts_cols, resolve, &mut out);
    }
    out
}

/// Walk one filter expression for those nodes, lowering each to its
/// prune leaves.
fn collect_like_leaves(
    expr: &Expr,
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
    out: &mut Vec<PruneLeaf>,
) {
    // Prune leaves name columns only, so no field id is needed.
    let cols = IndexedColumns {
        fts: fts_cols,
        range: &RangeColumns::new(),
        field_id: &|_| None,
    };
    match expr {
        Expr::Alias(a) => collect_like_leaves(&a.expr, fts_cols, resolve, out),
        Expr::BinaryExpr(be) if be.op == Operator::And => {
            collect_like_leaves(&be.left, fts_cols, resolve, out);
            collect_like_leaves(&be.right, fts_cols, resolve, out);
        }
        Expr::Like(like) => {
            // A single leaf is always one conjunctive group.
            like_leaf(like, &cols, resolve).append_prune_leaves(out);
        }
        Expr::ScalarFunction(call) if call.func.name() == ARRAY_HAS => {
            array_has_leaf(&call.args, &cols, resolve).append_prune_leaves(out);
        }
        // An equality on the bare column prunes from its own scalar leaf.
        Expr::BinaryExpr(be)
            if be.op == Operator::Eq
                && [&be.left, &be.right]
                    .iter()
                    .any(|side| lowercased_column(side).is_some()) =>
        {
            eq_leaf(&be.left, &be.right, &cols, resolve).append_prune_leaves(out);
        }
        Expr::InList(il) if !il.negated && lowercased_column(&il.expr).is_some() => {
            let mut term_sets = BTreeSet::new();
            let mut name = None;
            for item in &il.list {
                let Expr::Literal(value, _) = item else {
                    return;
                };
                // A NULL in the list matches no row.
                if value.is_null() {
                    continue;
                }
                let CandidatePlan::TermsAll {
                    column, mut tokens, ..
                } = equals_leaf(&il.expr, value, &cols, resolve)
                else {
                    return;
                };
                tokens.sort_unstable();
                tokens.dedup();
                term_sets.insert(tokens);
                name = Some(column);
            }
            out.extend(name.and_then(|column| PruneLeaf::any_term_set(&column, term_sets)));
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::Mutex,
        time::{Duration, Instant},
    };

    use arrow_array::{Int32Array, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use async_trait::async_trait;
    use bytes::Bytes;
    use datafusion::{
        functions_nested::expr_fn::array_has,
        logical_expr::expr::InList,
        prelude::{cast, col, lit, lower as lowercase},
    };
    use rayon::ThreadPoolBuilder;
    use tokio::{task::yield_now, time::timeout};
    use uuid::Uuid;

    use super::*;
    use crate::{
        runtime_bridge::held_pool,
        superfile::{
            BytesLazyByteSource, LazyByteSource, LazyByteSourceError, OpenOptions,
            builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
            fts::{
                analysis::{Analyzer, Stemmer, Stopwords, chain_tokenizer},
                tokenize::{
                    KeywordTokenizer, STANDARD_TOKENIZER, SplitByNonAlphaTokenizer,
                    StandardTokenizer,
                },
            },
            vector::layout::VectorLayout,
        },
        test_helpers::decimal128_ids,
    };

    /// How long a test waits for a match that must finish.
    const MUST_FINISH: Duration = Duration::from_secs(10);

    /// Values in a long `IN` list: collecting them with a pass over the needles kept so far takes
    /// minutes, one lookup a needle milliseconds.
    const LONG_IN_LIST: usize = 200_000;

    fn fts_cols() -> HashSet<&'static str> {
        let mut s = HashSet::new();
        s.insert("title");
        s
    }

    /// A manifest entry of `n_docs` rows with nothing else filled in: the
    /// scope reads only `uri` and `n_docs` of it.
    fn entry(n_docs: u64) -> Arc<SuperfileEntry> {
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            superfile_id: Uuid::new_v4(),
            uri: SuperfileUri::new_v4(),
            stem: None,
            n_docs,
            id_min: 0,
            id_max: n_docs as i128 - 1,
            scalar_stats: Default::default(),
            fts_summary: Default::default(),
            vector_summary: Default::default(),
            partition_key: Vec::new(),
            partition_hint: None,
            subsection_offsets: None,
            vector_layout: VectorLayout::Ivf,
            birth_version: 0,
        })
    }

    /// The candidate rows `0..n` of a superfile.
    fn rows(n: u32) -> Arc<RoaringBitmap> {
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert_range(0..n);
        Arc::new(bitmap)
    }

    /// The admitted superfiles are the scope's own, less those a bounded
    /// plan left without a candidate row; an unbounded plan admits every
    /// one of the scope's superfiles, and an empty scope none.
    #[test]
    fn admitted_superfiles_reads_the_file_gate_and_the_row_gate_together() {
        let (a, b, c) = (entry(4), entry(4), entry(4));
        let uris = |admitted: Vec<&Arc<SuperfileEntry>>| -> Vec<SuperfileUri> {
            admitted.into_iter().map(|e| e.uri).collect()
        };
        let bounded = CandidateScope {
            superfiles: vec![Arc::clone(&a), Arc::clone(&b), Arc::clone(&c)],
            // `b` evaluated to no candidate row and was dropped from the map.
            allow: Some(HashMap::from([(a.uri, rows(2)), (c.uri, rows(4))])),
        };
        assert_eq!(
            uris(bounded.admitted_superfiles().collect()),
            vec![a.uri, c.uri],
            "in scope order, without the file whose set is empty"
        );
        let unbounded: CandidateScope = CandidateScope {
            superfiles: vec![Arc::clone(&a), Arc::clone(&b)],
            allow: None,
        };
        assert_eq!(
            uris(unbounded.admitted_superfiles().collect()),
            vec![a.uri, b.uri]
        );
        assert_eq!(<CandidateScope>::empty().admitted_superfiles().count(), 0);
    }

    /// A scope narrows the rows of the kept superfiles only when some kept
    /// set is absent or smaller than the file: whole sets gate nothing, and
    /// an unbounded plan has no sets at all.
    #[test]
    fn bounds_rows_only_when_a_kept_set_is_less_than_the_whole_file() {
        let (whole, partial, missing) = (entry(4), entry(4), entry(4));
        let scope = RankScope::from(CandidateScope {
            superfiles: vec![
                Arc::clone(&whole),
                Arc::clone(&partial),
                Arc::clone(&missing),
            ],
            allow: Some(HashMap::from([
                (whole.uri, rows(4)),
                (partial.uri, rows(3)),
            ])),
        });
        assert!(
            !scope.bounds_rows(&[Arc::clone(&whole)]),
            "a set holding every row of every kept file is no gate"
        );
        assert!(scope.bounds_rows(&[Arc::clone(&whole), Arc::clone(&partial)]));
        assert!(scope.bounds_rows(&[Arc::clone(&missing)]));
        assert!(!scope.bounds_rows(&[]), "nothing kept, nothing bounded");
        let unbounded = RankScope {
            superfiles: vec![Arc::clone(&partial)],
            allow: None,
        };
        assert!(!unbounded.bounds_rows(&[partial]));
    }

    /// Resolver whose column carries an analysis chain — the case the
    /// `LIKE` lowering must refuse to bound.
    fn stemming_resolver(_col: &str) -> Option<Arc<dyn Tokenizer>> {
        Some(chain_tokenizer(
            Analyzer::Standard,
            Stopwords::None,
            Stemmer::English,
        ))
    }

    /// Resolver for a stopworded column.
    fn stopping_resolver(_col: &str) -> Option<Arc<dyn Tokenizer>> {
        Some(chain_tokenizer(
            Analyzer::Standard,
            Stopwords::English,
            Stemmer::None,
        ))
    }

    /// The guard is that a chain's *derived name* is not plain
    /// `standard`. Asserted directly, because every `LIKE` test below
    /// would also pass if the resolver simply returned no tokenizer at
    /// all — a false pass that would hide the guard disappearing.
    #[test]
    fn a_chains_name_is_not_plain_standard() {
        let plain = chain_tokenizer(Analyzer::Standard, Stopwords::None, Stemmer::None);
        assert_eq!(plain.name(), STANDARD_TOKENIZER);
        assert!(
            is_plain_standard(plain.as_ref()),
            "a plain column must still be bounded"
        );
        for chained in [
            chain_tokenizer(Analyzer::Standard, Stopwords::English, Stemmer::None),
            chain_tokenizer(Analyzer::Standard, Stopwords::None, Stemmer::English),
            chain_tokenizer(Analyzer::Standard, Stopwords::English, Stemmer::English),
        ] {
            assert!(
                !is_plain_standard(chained.as_ref()),
                "{:?} must not be recognized as a bare analyzer",
                chained.name()
            );
        }
    }

    /// A stemmed column gets **no** `LIKE` constraint, in any fragment
    /// shape. The lowering bounds a fragment by the terms it tokenizes
    /// to, and stemming breaks the substring relationship that makes
    /// that sound: `%runni%` matches the text `running`, which is
    /// indexed as `run`, so a term or prefix bound built from `runni`
    /// would drop a superfile that genuinely matches. Dropping the
    /// constraint keeps a superset, which is always allowed; keeping a
    /// wrong one is not.
    #[test]
    fn like_on_a_chained_column_is_unbounded() {
        for pattern in ["running", "%runni%", "runn%", "%running", "run_ing"] {
            let expr = col("title").like(lit(pattern));
            assert_eq!(
                CandidatePlan::from_filters(
                    &[expr],
                    &fts_cols(),
                    &RangeColumns::new(),
                    &stemming_resolver,
                    &|_| None,
                ),
                CandidatePlan::Unbounded,
                "LIKE {pattern:?} on a stemmed column must not be bounded"
            );
        }
    }

    /// Equality still lowers on a chained column, and soundly: the
    /// literal runs through the *same* chain the postings did, so the
    /// terms it yields are terms the index really holds, and requiring
    /// them keeps a superset of the rows that actually compare equal.
    /// A literal the chain reduces to nothing bounds nothing.
    #[test]
    fn equality_on_a_chained_column_lowers_to_the_chain_s_terms() {
        let plan = CandidatePlan::from_filters(
            &[col("title").eq(lit("running studies"))],
            &fts_cols(),
            &RangeColumns::new(),
            &stemming_resolver,
            &|_| None,
        );
        assert_eq!(
            plan,
            CandidatePlan::TermsAll {
                column: "title".to_string(),
                field: None,
                tokens: vec!["run".to_string(), "studi".to_string()],
            }
        );
        // Every token removed by the chain's stopword set: there is no
        // term left to require, so the predicate bounds nothing rather
        // than bounding it with an empty conjunction.
        assert_eq!(
            CandidatePlan::from_filters(
                &[col("title").eq(lit("of the"))],
                &fts_cols(),
                &RangeColumns::new(),
                &stopping_resolver,
                &|_| None,
            ),
            CandidatePlan::Unbounded
        );
    }

    fn plan(expr: Expr) -> CandidatePlan {
        CandidatePlan::from_filters(
            &[expr],
            &fts_cols(),
            &RangeColumns::new(),
            &standard_resolver,
            &|_| None,
        )
    }

    /// Bloom-survival flattening: an `AND` of term-alls collapses to one
    /// conjunctive group; a top-level `OR` yields one group per branch; a plan
    /// that isn't a pure conjunction (`Unbounded`, or an `OR` nested under an
    /// `AND`) is inexpressible and returns `false`.
    #[test]
    fn candidate_plan_flattens_into_bloom_survival_groups() {
        let terms = |c: &str, t: &str| CandidatePlan::TermsAll {
            column: c.to_string(),
            field: None,
            tokens: vec![t.to_string()],
        };

        let mut groups = Vec::new();
        assert!(
            CandidatePlan::And(vec![terms("a", "x"), terms("b", "y")])
                .collect_survival_or_groups(&mut groups)
        );
        assert_eq!(groups.len(), 1, "AND is one conjunctive group");
        assert_eq!(groups[0].len(), 2, "with a leaf per term-all");

        let mut groups = Vec::new();
        assert!(
            CandidatePlan::Or(vec![terms("a", "x"), terms("b", "y")])
                .collect_survival_or_groups(&mut groups)
        );
        assert_eq!(groups.len(), 2, "top-level OR is one group per branch");

        let mut groups = Vec::new();
        assert!(!CandidatePlan::Unbounded.collect_survival_or_groups(&mut groups));

        let mut groups = Vec::new();
        assert!(
            !CandidatePlan::And(vec![
                terms("a", "x"),
                CandidatePlan::Or(vec![terms("b", "y"), terms("c", "z")]),
            ])
            .collect_survival_or_groups(&mut groups),
            "OR nested under AND is not a single bloom conjunction"
        );
    }

    #[test]
    fn eq_on_fts_column_lowers_to_terms_all() {
        let p = plan(col("title").eq(lit("rust async")));
        assert_eq!(
            p,
            CandidatePlan::TermsAll {
                column: "title".into(),
                field: None,
                tokens: vec!["rust".into(), "async".into()],
            }
        );
    }

    #[test]
    fn eq_operands_reversed_still_lowers() {
        let p = plan(lit("rust").eq(col("title")));
        assert_eq!(
            p,
            CandidatePlan::TermsAll {
                column: "title".into(),
                field: None,
                tokens: vec!["rust".into()],
            }
        );
    }

    #[test]
    fn eq_on_non_fts_column_is_unbounded() {
        assert_eq!(
            plan(col("category").eq(lit("rust"))),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn empty_literal_is_unbounded() {
        assert_eq!(plan(col("title").eq(lit(""))), CandidatePlan::Unbounded);
    }

    #[test]
    fn range_op_is_unbounded() {
        assert_eq!(plan(col("title").gt(lit("m"))), CandidatePlan::Unbounded);
    }

    /// `array_has` on a `keyword` list column lowers to the value whole, one
    /// term however many words it holds; on a column another analyzer
    /// indexes, or with a needle that is no string, it bounds nothing.
    #[test]
    fn array_has_on_a_keyword_list_lowers_to_the_whole_value() {
        fn keyword(_: &str) -> Option<Arc<dyn Tokenizer>> {
            Some(Arc::new(KeywordTokenizer))
        }
        fn lower(
            expr: Expr,
            resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
        ) -> CandidatePlan {
            CandidatePlan::from_filters(
                &[expr],
                &fts_cols(),
                &RangeColumns::new(),
                resolve,
                &|_| None,
            )
        }
        assert_eq!(
            lower(array_has(col("title"), lit("New York")), &keyword),
            CandidatePlan::TermsAll {
                column: "title".into(),
                field: None,
                tokens: vec!["New York".into()],
            }
        );
        assert_eq!(
            lower(array_has(col("title"), lit("New York")), &standard_resolver),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            lower(array_has(col("category"), lit("x")), &keyword),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            lower(array_has(col("title"), lit(1_i64)), &keyword),
            CandidatePlan::Unbounded
        );
    }

    /// The range-indexed columns the range lowering tests use.
    fn range_cols() -> RangeColumns {
        RangeColumns::from([
            ("price".to_string(), (FieldId(1), DataType::Float64)),
            ("qty".to_string(), (FieldId(2), DataType::Int32)),
            (
                "ts".to_string(),
                (FieldId(3), DataType::Timestamp(TimeUnit::Millisecond, None)),
            ),
        ])
    }

    fn range_plan(filters: &[Expr]) -> CandidatePlan {
        CandidatePlan::from_filters(
            filters,
            &HashSet::new(),
            &range_cols(),
            &standard_resolver,
            &|_| None,
        )
    }

    fn range(column: &str, lo: u64, hi: u64) -> CandidatePlan {
        let (field, data_type) = range_cols()[column].clone();
        CandidatePlan::Range {
            field,
            data_type,
            lo,
            hi,
        }
    }

    #[test]
    fn a_comparison_on_a_range_column_lowers_to_its_interval_either_way_round() {
        let signed = |v: i64| signed_key(v);
        assert_eq!(
            range_plan(&[col("qty").gt(lit(5i32))]),
            range("qty", signed(6), u64::MAX),
            "a strict integer bound is the next key"
        );
        assert_eq!(
            range_plan(&[lit(5i32).gt(col("qty"))]),
            range("qty", 0, signed(4)),
            "`5 > qty` is `qty < 5`"
        );
        assert_eq!(
            range_plan(&[col("qty").gt_eq(lit(5i32))]),
            range("qty", signed(5), u64::MAX)
        );
        assert_eq!(
            range_plan(&[col("price").gt(lit(2.5f64))]),
            range("price", float_key(2.5) + 1, u64::MAX),
            "a strict float bound is the next key in the total order"
        );
        assert_eq!(
            range_plan(&[col("qty").eq(lit(7i64))]),
            range("qty", signed(7), signed(7)),
            "an integer literal of another width"
        );
        assert_eq!(
            range_plan(&[col("price").lt_eq(lit(2.5f64))]),
            range("price", 0, float_key(2.5))
        );
    }

    #[test]
    fn conjuncts_on_one_column_fold_into_one_interval() {
        // DataFusion hands `BETWEEN` and `a <= x AND x < b` over as separate
        // filters; each alone would reach most of the column.
        let filters = [col("qty").gt_eq(lit(-3i32)), col("qty").lt(lit(9i32))];
        assert_eq!(
            range_plan(&filters),
            range("qty", signed_key(-3), signed_key(8))
        );
        assert_eq!(
            range_plan(&[col("qty").between(lit(-3i32), lit(9i32))]),
            range("qty", signed_key(-3), signed_key(9))
        );
        // Disjoint conjuncts hold no row.
        let empty = range_plan(&[col("qty").gt(lit(9i32)), col("qty").lt(lit(-3i32))]);
        let CandidatePlan::Range { lo, hi, .. } = empty else {
            panic!("expected one range, got {empty:?}");
        };
        assert!(lo > hi);
        // Two columns stay two leaves.
        assert!(matches!(
            range_plan(&[col("qty").gt(lit(1i32)), col("price").gt(lit(1.0f64))]),
            CandidatePlan::And(children) if children.len() == 2
        ));
    }

    #[test]
    fn a_float_zero_takes_in_both_zeros_and_a_nan_or_an_inexact_integer_bounds_nothing() {
        // The keys order `-0.0` below `0.0`; SQL holds them equal, so an
        // interval reaching either zero takes in both.
        let (negative, positive) = (float_key(-0.0), float_key(0.0));
        for zero in [0.0f64, -0.0] {
            assert_eq!(
                range_plan(&[col("price").eq(lit(zero))]),
                range("price", negative, positive)
            );
            assert_eq!(
                range_plan(&[col("price").gt_eq(lit(zero))]),
                range("price", negative, u64::MAX)
            );
            assert_eq!(
                range_plan(&[col("price").gt(lit(zero))]),
                range("price", positive + 1, u64::MAX)
            );
            assert_eq!(
                range_plan(&[col("price").lt(lit(zero))]),
                range("price", 0, negative - 1)
            );
            assert_eq!(
                range_plan(&[col("price").lt_eq(lit(zero))]),
                range("price", 0, positive)
            );
        }
        assert_eq!(
            range_plan(&[col("price").gt(lit(f64::NAN))]),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            range_plan(&[col("price").gt(lit(3i64))]),
            range("price", float_key(3.0) + 1, u64::MAX)
        );
        assert_eq!(
            range_plan(&[col("price").gt(lit(i64::MAX))]),
            CandidatePlan::Unbounded,
            "an integer no float holds exactly"
        );
    }

    #[test]
    fn a_literal_the_keys_do_not_share_bounds_nothing() {
        // A timestamp of another unit, a string, a null, a cast column.
        let seconds = Expr::Literal(ScalarValue::TimestampSecond(Some(1), None), None);
        assert_eq!(
            range_plan(&[col("ts").gt(seconds)]),
            CandidatePlan::Unbounded
        );
        let millis = Expr::Literal(ScalarValue::TimestampMillisecond(Some(1), None), None);
        assert_eq!(
            range_plan(&[col("ts").gt_eq(millis)]),
            range("ts", signed_key(1), u64::MAX)
        );
        assert_eq!(
            range_plan(&[col("qty").gt(lit("5"))]),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            range_plan(&[col("qty").gt(Expr::Literal(ScalarValue::Int32(None), None))]),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            range_plan(&[cast(col("qty"), DataType::Int64).gt(lit(5i64))]),
            CandidatePlan::Unbounded
        );
        // A column with no range index.
        assert_eq!(
            range_plan(&[col("other").gt(lit(5i32))]),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn and_of_fts_and_non_fts_keeps_only_fts_branch() {
        let p = plan(
            col("title")
                .eq(lit("rust"))
                .and(col("category").eq(lit("lang"))),
        );
        assert_eq!(
            p,
            CandidatePlan::TermsAll {
                column: "title".into(),
                field: None,
                tokens: vec!["rust".into()],
            }
        );
    }

    #[test]
    fn and_of_two_fts_equalities_intersects() {
        let p = plan(
            col("title")
                .eq(lit("rust"))
                .and(col("title").eq(lit("async"))),
        );
        match p {
            CandidatePlan::And(children) => assert_eq!(children.len(), 2),
            other => panic!("expected And, got {other:?}"),
        }
    }

    #[test]
    fn or_of_two_fts_equalities_unions() {
        let p = plan(
            col("title")
                .eq(lit("rust"))
                .or(col("title").eq(lit("python"))),
        );
        match p {
            CandidatePlan::Or(children) => assert_eq!(children.len(), 2),
            other => panic!("expected Or, got {other:?}"),
        }
    }

    #[test]
    fn or_with_non_fts_branch_is_unbounded() {
        let p = plan(
            col("title")
                .eq(lit("rust"))
                .or(col("category").eq(lit("lang"))),
        );
        assert_eq!(p, CandidatePlan::Unbounded);
    }

    #[test]
    fn not_is_unbounded() {
        assert_eq!(
            plan(!col("title").eq(lit("rust"))),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn not_eq_is_unbounded() {
        // `title != 'rust'` (Operator::NotEq) can't be term-bounded.
        assert_eq!(
            plan(col("title").not_eq(lit("rust"))),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn and_with_not_child_keeps_fts_branch() {
        // `title = 'rust' AND NOT (title = 'compiler')` — the NOT branch
        // is un-boundable and drops out of candidate generation (verified
        // in pass 2), so candidates still come from the FTS branch.
        let p = plan(
            col("title")
                .eq(lit("rust"))
                .and(!col("title").eq(lit("compiler"))),
        );
        assert_eq!(
            p,
            CandidatePlan::TermsAll {
                column: "title".into(),
                field: None,
                tokens: vec!["rust".into()],
            }
        );
    }

    /// Resolver for the Unicode-aware analyzer.
    fn standard_resolver(_col: &str) -> Option<Arc<dyn Tokenizer>> {
        Some(Arc::new(StandardTokenizer))
    }

    fn split_resolver(_col: &str) -> Option<Arc<dyn Tokenizer>> {
        Some(Arc::new(SplitByNonAlphaTokenizer))
    }

    fn split_plan(expr: Expr) -> CandidatePlan {
        CandidatePlan::from_filters(
            &[expr],
            &fts_cols(),
            &RangeColumns::new(),
            &split_resolver,
            &|_| None,
        )
    }

    /// On a `split_by_non_alpha` column every ASCII non-alphanumeric closes
    /// a token, `_` and the `standard` joiners included, so the same
    /// fragments bound more tightly than under `standard`.
    #[test]
    fn like_on_a_split_by_non_alpha_column_closes_tokens_at_every_ascii_separator() {
        assert_eq!(
            split_plan(col("title").like(lit("%send\\_email%"))),
            terms_like(vec![
                like_token("send", true, false),
                like_token("email", false, true)
            ])
        );
        assert_eq!(
            split_plan(col("title").like(lit("%don'%"))),
            terms_like(vec![like_token("don", true, false)])
        );
        assert_eq!(
            split_plan(col("title").like(lit("%.fox %"))),
            terms_all(&["fox"])
        );
        assert_eq!(
            split_plan(col("title").ilike(lit("conn%"))),
            terms_ilike(vec![like_token("conn", false, true)])
        );
        // A non-ASCII character is a token character, not a separator.
        assert_eq!(
            split_plan(col("title").like(lit("%café%"))),
            terms_like(vec![like_token("café", true, true)])
        );
    }

    /// The exact `ILIKE '%word%'` shape applies on a `split_by_non_alpha`
    /// column to a needle of letters and digits; one holding `_` or another
    /// separator is two tokens there and stays a verified bound.
    #[test]
    fn exact_contains_on_a_split_by_non_alpha_column_takes_letters_and_digits() {
        let exact_split = |pattern: &str| {
            exact_contains(
                &col("title").ilike(lit(pattern)),
                &fts_cols(),
                &split_resolver,
            )
        };
        assert_eq!(exact_split("%EMAIL%"), needle("email"));
        assert_eq!(exact_split("%k8s%"), needle("k8s"));
        for rejected in ["%send\\_email%", "%don't%", "%3.5%", "email%", "%café%"] {
            assert_eq!(exact_split(rejected), None, "{rejected}");
        }
    }

    fn like_token(text: &str, open_left: bool, open_right: bool) -> LikeToken {
        LikeToken {
            text: text.into(),
            open_left,
            open_right,
        }
    }

    fn terms_like(tokens: Vec<LikeToken>) -> CandidatePlan {
        CandidatePlan::TermsLike {
            column: "title".into(),
            field: None,
            tokens,
            fold: false,
        }
    }

    fn terms_ilike(tokens: Vec<LikeToken>) -> CandidatePlan {
        CandidatePlan::TermsLike {
            column: "title".into(),
            field: None,
            tokens,
            fold: true,
        }
    }

    fn terms_all(tokens: &[&str]) -> CandidatePlan {
        CandidatePlan::TermsAll {
            column: "title".into(),
            field: None,
            tokens: tokens.iter().map(|t| (*t).into()).collect(),
        }
    }

    #[test]
    fn like_without_wildcards_is_the_equality_term_and() {
        // `title LIKE 'rust async'` admits only the exact value, whose
        // tokens are the literal's — the same superset equality lowers to.
        assert_eq!(
            plan(col("title").like(lit("rust async"))),
            terms_all(&["rust", "async"])
        );
    }

    #[test]
    fn like_open_edges_lower_to_dictionary_shapes_under_standard() {
        assert_eq!(
            plan(col("title").like(lit("rust%"))),
            terms_like(vec![like_token("rust", false, true)])
        );
        assert_eq!(
            plan(col("title").like(lit("%rust"))),
            terms_like(vec![like_token("rust", true, false)])
        );
        assert_eq!(
            plan(col("title").like(lit("%rust%"))),
            terms_like(vec![like_token("rust", true, true)])
        );
        // `_` is a wildcard too: `ab` closed on the left by the pattern
        // start and open on the right; `cd` open on both sides.
        assert_eq!(
            plan(col("title").like(lit("ab_cd%"))),
            terms_like(vec![
                like_token("ab", false, true),
                like_token("cd", true, true)
            ])
        );
    }

    #[test]
    fn like_separators_inside_the_fragment_close_a_token() {
        // Spaces are hard breaks: both tokens are complete, and an
        // all-complete pattern is the plain term-AND.
        assert_eq!(
            plan(col("title").like(lit("% quick fox %"))),
            terms_all(&["quick", "fox"])
        );
        // The hyphen closes `fox` on the left; the wildcard leaves the
        // right open.
        assert_eq!(
            plan(col("title").like(lit("%-fox%"))),
            terms_like(vec![like_token("fox", false, true)])
        );
    }

    #[test]
    fn like_word_joiners_leave_an_edge_open_under_standard() {
        // `'` can join `don` to what follows (`don't`), so the token may be
        // the head of a longer term; `.` likewise keeps `fox` open on the
        // left (`a.fox`), while the trailing space closes its right.
        assert_eq!(
            plan(col("title").like(lit("%don'%"))),
            terms_like(vec![like_token("don", true, true)])
        );
        assert_eq!(
            plan(col("title").like(lit("%.fox %"))),
            terms_like(vec![like_token("fox", true, false)])
        );
    }

    #[test]
    fn like_final_sigma_open_right_is_dropped_under_standard() {
        // `ΟΔΟΣ` lowercases to `οδος` on its own but to `οδοσ…` mid-word,
        // so an open-right token has two spellings and cannot be required.
        assert_eq!(
            plan(col("title").like(lit("%ΟΔΟΣ%"))),
            CandidatePlan::Unbounded
        );
        // Closed on the right the word really ends there: kept as a suffix.
        assert_eq!(
            plan(col("title").like(lit("%ΟΔΟΣ"))),
            terms_like(vec![like_token("οδος", true, false)])
        );
    }

    /// A fragment word past the tokenizer's cut, so the query side cuts
    /// it into a piece of the cut length and a remainder.
    const LONG_FRAGMENT_WORD: usize = MAX_TOKEN_CHARS + 45;

    #[test]
    fn like_drops_the_pieces_a_long_fragment_word_is_cut_into() {
        // The pieces' shared edge is no word boundary: a matching row's
        // copy of the word starts wherever it starts, so its own cuts fall
        // elsewhere. `%a…a%` (300 a's) against `y` + 300 a's, indexed as
        // `ya…a` (the cut length) and 46 a's, must not require a term
        // ending in 255 a's.
        let word = "a".repeat(LONG_FRAGMENT_WORD);
        assert_eq!(
            plan(col("title").like(lit(format!("%{word}%")))),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            plan(col("title").ilike(lit(format!("%{word}")))),
            CandidatePlan::Unbounded
        );
        // A separate word beside the long one keeps its own bound.
        assert_eq!(
            plan(col("title").like(lit(format!("%{word} fox%")))),
            terms_like(vec![like_token("fox", false, true)])
        );
        // A word of exactly the cut length cannot be told from a piece.
        let exact_cut = "a".repeat(MAX_TOKEN_CHARS);
        assert_eq!(
            plan(col("title").like(lit(format!("% {exact_cut} fox %")))),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn like_escape_makes_a_wildcard_literal() {
        // `\%` is a literal percent sign: no wildcard, so the value must be
        // exactly `100% sure` and its tokens bound it.
        assert_eq!(
            plan(col("title").like(lit("100\\% sure"))),
            terms_all(&["100", "sure"])
        );
        // The literal `%` is itself a separator, so `100` is complete even
        // though a real wildcard follows the fragment.
        assert_eq!(plan(col("title").like(lit("100\\%%"))), terms_all(&["100"]));
        // A trailing backslash is a pattern the executor rejects.
        assert_eq!(
            plan(col("title").like(lit("rust\\"))),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn negated_like_is_unbounded() {
        assert_eq!(
            plan(col("title").not_like(lit("rust%"))),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            plan(col("title").not_ilike(lit("rust%"))),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn ilike_lowers_like_like_with_the_fold_flag() {
        // The pattern's own case is irrelevant (the analyzer lowercases);
        // the leaf carries `fold` so the dictionary walk folds `ſ`.
        assert_eq!(
            plan(col("title").ilike(lit("%FoX%"))),
            terms_ilike(vec![like_token("fox", true, true)])
        );
        // Complete tokens without an `s` are exact terms, as under LIKE.
        assert_eq!(
            plan(col("title").ilike(lit("% Quick Fox %"))),
            terms_all(&["quick", "fox"])
        );
        // A complete token holding an `s` may be spelled `ſ` in a matching
        // row's term, so it needs the dictionary even though it is complete.
        assert_eq!(
            plan(col("title").ilike(lit("% rust %"))),
            terms_ilike(vec![like_token("rust", false, false)])
        );
    }

    #[test]
    fn ilike_bounds_only_ascii_tokens() {
        // Arrow's fold widens non-ASCII letters past `to_lowercase`
        // (medial `σ` matches `ς`), so the token cannot be required.
        assert_eq!(
            plan(col("title").ilike(lit("%ΟΔΟΣ%"))),
            CandidatePlan::Unbounded
        );
        // A mixed pattern keeps the ASCII token and drops the other.
        assert_eq!(
            plan(col("title").ilike(lit("%fox%süd%"))),
            terms_ilike(vec![like_token("fox", true, true)])
        );
    }

    #[test]
    fn ilike_prune_leaves_skip_tokens_that_may_be_spelled_with_a_long_s() {
        // `fox` is a safe bloom term; `rust`'s dictionary spelling may be
        // `ruſt`, so no summary is asked about it; `quic` prefix is safe.
        let leaves = like_prune_leaves(
            &[col("title").ilike(lit("quic% rust fox %"))],
            &fts_cols(),
            &standard_resolver,
        );
        assert_eq!(leaves.len(), 2);
        assert!(matches!(
            &leaves[0],
            PruneLeaf::TermPresence { terms, mode: BoolMode::And, .. }
                if *terms == ["fox".to_owned()]
        ));
        assert!(matches!(
            &leaves[1],
            PruneLeaf::Prefix { prefix, .. } if prefix == b"quic"
        ));
        // An open-right token holding `s` loses its term-range leaf too:
        // its `ſ` spelling sorts nowhere near the prefix. Only the safe
        // complete token is left to ask about.
        let leaves = like_prune_leaves(
            &[col("title").ilike(lit("sun% fox %"))],
            &fts_cols(),
            &standard_resolver,
        );
        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            PruneLeaf::TermPresence { terms, mode: BoolMode::And, .. }
                if *terms == ["fox".to_owned()]
        ));
    }

    /// A file whose summary shows no such element is not opened.
    #[test]
    fn an_array_has_prunes_by_its_element() {
        let keyword = |_: &str| Some(Arc::new(KeywordTokenizer) as Arc<dyn Tokenizer>);
        let leaves = like_prune_leaves(
            &[array_has(col("title"), lit("New York"))],
            &fts_cols(),
            &keyword,
        );
        assert!(matches!(
            leaves.as_slice(),
            [PruneLeaf::TermPresence { terms, mode: BoolMode::And, .. }]
                if *terms == ["New York".to_owned()]
        ));
    }

    #[test]
    fn a_lowercased_in_list_of_single_words_is_one_index_lookup() {
        let leaves = |values: &[&str]| {
            let list = values.iter().map(|value| lit(*value)).collect();
            like_prune_leaves(
                &[lowercase(col("title")).in_list(list, false)],
                &fts_cols(),
                &standard_resolver,
            )
        };
        assert!(matches!(
            leaves(&["rust", "fox", "rust"]).as_slice(),
            [PruneLeaf::TermPresence { terms, mode: BoolMode::Or, .. }]
                if *terms == ["fox".to_owned(), "rust".to_owned()]
        ));
        assert!(matches!(
            leaves(&["rust", "quick fox"]).as_slice(),
            [PruneLeaf::AnyOf(branches)] if branches.len() == 2
        ));
        // A value without an ASCII word could be in any file.
        assert!(leaves(&["rust", "!!"]).is_empty());
        let with_null = lowercase(col("title"))
            .in_list(vec![lit("rust"), lit(ScalarValue::LargeUtf8(None))], false);
        assert!(matches!(
            like_prune_leaves(&[with_null], &fts_cols(), &standard_resolver).as_slice(),
            [PruneLeaf::TermPresence { terms, .. }] if *terms == ["rust".to_owned()]
        ));
    }

    #[test]
    fn like_needs_an_fts_column_and_a_literal_pattern() {
        assert_eq!(
            plan(col("category").like(lit("rust%"))),
            CandidatePlan::Unbounded
        );
        assert_eq!(
            plan(col("title").like(col("category"))),
            CandidatePlan::Unbounded
        );
        // Wildcards only: no fragment, nothing to bound.
        assert_eq!(
            plan(col("title").like(lit("%_%"))),
            CandidatePlan::Unbounded
        );
    }

    #[test]
    fn like_prunes_with_a_bloom_for_complete_tokens_and_a_range_for_a_prefix() {
        // `rust` heads a term → lex range; `quick`, `fox` are complete →
        // one bloom AND; `tail` is open on the left → no summary bounds it.
        let leaves = like_prune_leaves(
            &[col("title").like(lit("rust% quick fox %tail"))],
            &fts_cols(),
            &standard_resolver,
        );
        assert_eq!(leaves.len(), 2);
        assert!(matches!(
            &leaves[0],
            PruneLeaf::TermPresence { column, terms, mode: BoolMode::And }
                if column == "title" && *terms == ["quick".to_owned(), "fox".to_owned()]
        ));
        assert!(matches!(
            &leaves[1],
            PruneLeaf::Prefix { column, prefix } if column == "title" && prefix == b"rust"
        ));
    }

    #[test]
    fn a_like_with_only_open_left_tokens_has_no_survival_gate() {
        // `%fox%` bounds no manifest summary (no bloom term, no prefix), so
        // the plan must report "no gate" — an empty leaf group would read as
        // "no superfile survives" and silently drop every match.
        let contains = terms_like(vec![like_token("fox", true, true)]);
        let mut groups = Vec::new();
        assert!(!contains.collect_survival_or_groups(&mut groups));
        assert!(groups.is_empty());
        // The same leaf under an OR disables the whole disjunction's gate.
        let mut groups = Vec::new();
        assert!(
            !CandidatePlan::Or(vec![terms_all(&["alpha"]), contains.clone()])
                .collect_survival_or_groups(&mut groups)
        );
        // Under an AND, the sibling's leaf still gates (a superset stays
        // sound: every match has `alpha`).
        let mut groups = Vec::new();
        assert!(
            CandidatePlan::And(vec![terms_all(&["alpha"]), contains])
                .collect_survival_or_groups(&mut groups)
        );
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 1);
    }

    #[test]
    fn a_like_or_a_range_leaf_may_evaluate_unbounded() {
        assert!(plan(col("title").like(lit("rust%"))).may_evaluate_unbounded());
        assert!(range("qty", 0, u64::MAX).may_evaluate_unbounded());
        assert!(
            CandidatePlan::And(vec![
                plan(col("title").eq(lit("alpha"))),
                range("qty", 0, u64::MAX),
            ])
            .may_evaluate_unbounded()
        );
        assert!(!plan(col("title").eq(lit("alpha"))).may_evaluate_unbounded());
        assert!(!CandidatePlan::Unbounded.may_evaluate_unbounded());
    }

    #[test]
    fn has_like_finds_a_dictionary_leaf_anywhere_in_the_tree() {
        assert!(plan(col("title").like(lit("rust%"))).has_like());
        assert!(
            plan(
                col("title")
                    .eq(lit("alpha"))
                    .or(col("title").like(lit("%beta")))
            )
            .has_like()
        );
        assert!(!plan(col("title").eq(lit("alpha"))).has_like());
        assert!(!CandidatePlan::Unbounded.has_like());
    }

    #[test]
    fn in_list_on_fts_column_is_or_of_terms_all() {
        let expr = Expr::InList(InList::new(
            Box::new(col("title")),
            vec![lit("rust"), lit("python")],
            false,
        ));
        match plan(expr) {
            CandidatePlan::Or(children) => {
                assert_eq!(children.len(), 2);
                assert!(matches!(children[0], CandidatePlan::TermsAll { .. }));
            }
            other => panic!("expected Or, got {other:?}"),
        }
    }

    #[test]
    fn negated_in_list_is_unbounded() {
        let expr = Expr::InList(InList::new(Box::new(col("title")), vec![lit("rust")], true));
        assert_eq!(plan(expr), CandidatePlan::Unbounded);
    }

    #[test]
    fn no_fts_columns_is_unbounded() {
        // With no FTS columns there is nothing to term-bound. (The old
        // "FTS columns but no tokenizer" state is unrepresentable now
        // that a per-column tokenizer always exists when FTS columns do.)
        let p = CandidatePlan::from_filters(
            &[col("title").eq(lit("rust"))],
            &HashSet::new(),
            &RangeColumns::new(),
            &standard_resolver,
            &|_| None,
        );
        assert_eq!(p, CandidatePlan::Unbounded);
    }

    #[test]
    fn lowering_uses_the_per_column_tokenizer() {
        // The same literal lowers to different terms under a plain and a
        // stemming column: the lowering must pick the column's own chain.
        let filters = [col("title").eq(lit("Running"))];
        let terms = |tokens: &[&str]| CandidatePlan::TermsAll {
            column: "title".to_owned(),
            field: None,
            tokens: tokens.iter().map(|t| t.to_string()).collect(),
        };
        assert_eq!(
            CandidatePlan::from_filters(
                &filters,
                &fts_cols(),
                &RangeColumns::new(),
                &standard_resolver,
                &|_| None,
            ),
            terms(&["running"])
        );
        assert_eq!(
            CandidatePlan::from_filters(
                &filters,
                &fts_cols(),
                &RangeColumns::new(),
                &stemming_resolver,
                &|_| None,
            ),
            terms(&["run"])
        );
    }

    /// `exact_contains` of `expr` over `title` under the standard analyzer.
    fn exact(expr: Expr) -> Option<ExactContains> {
        exact_contains(&expr, &fts_cols(), &standard_resolver)
    }

    fn needle(text: &str) -> Option<ExactContains> {
        Some(ExactContains {
            column: "title".into(),
            needle: text.into(),
            kind: LeafKind::Contains,
            flag: None,
        })
    }

    #[test]
    fn exact_contains_accepts_one_whole_standard_token_between_wildcards() {
        let accepted = [
            ("%bbc%", "bbc"),
            ("%BBC%", "bbc"),
            ("%%bbc%%", "bbc"),
            // Escapes read as Arrow reads them: `\x` is `x` for any `x`.
            (r"%b\_c%", "b_c"),
            (r"%\b\b\c%", "bbc"),
            // Joiners the word rules keep inside a word.
            ("%don't%", "don't"),
            ("%3.5%", "3.5"),
            ("%u.s%", "u.s"),
        ];
        for (pattern, want) in accepted {
            assert_eq!(
                exact(col("title").ilike(lit(pattern))),
                needle(want),
                "{pattern}"
            );
        }
        // The longest word the tokenizer keeps whole.
        let longest = "a".repeat(MAX_TOKEN_CHARS);
        assert_eq!(
            exact(col("title").ilike(lit(format!("%{longest}%")))),
            needle(&longest)
        );
        // A qualified column is the same column.
        assert_eq!(exact(col("t.title").ilike(lit("%bbc%"))), needle("bbc"));
    }

    #[test]
    fn exact_contains_leaves_everything_the_text_must_decide_to_the_verified_path() {
        let too_long = "a".repeat(MAX_TOKEN_CHARS + 1);
        let rejected = [
            // Case-sensitive, negated.
            col("title").like(lit("%bbc%")),
            col("title").not_ilike(lit("%bbc%")),
            // Anchored at either end, or both.
            col("title").ilike(lit("bbc%")),
            col("title").ilike(lit("%bbc")),
            col("title").ilike(lit("bbc")),
            // A one-character gap, and several literals.
            col("title").ilike(lit("%_bbc%")),
            col("title").ilike(lit("%b_c%")),
            col("title").ilike(lit("%bbc%news%")),
            // A literal that is not one whole token.
            col("title").ilike(lit("%bbc.%")),
            col("title").ilike(lit("%.net%")),
            col("title").ilike(lit("%a.1%")),
            col("title").ilike(lit("%bbc news%")),
            col("title").ilike(lit(format!("%{too_long}%"))),
            // Escaped wildcards and backslashes are literal text.
            col("title").ilike(lit(r"%\\bbc%")),
            col("title").ilike(lit(r"%bbc\%")),
            col("title").ilike(lit(r"%\%bbc%")),
            col("title").ilike(lit(r"%bbc\")),
            // No literal at all.
            col("title").ilike(lit("%%")),
            // A non-ASCII literal.
            col("title").ilike(lit("%riſe%")),
            // Not a bare FTS column against a literal.
            col("body").ilike(lit("%bbc%")),
            cast(col("title"), DataType::Utf8).ilike(lit("%bbc%")),
            col("title").ilike(col("title")),
        ];
        for expr in rejected {
            assert_eq!(exact(expr.clone()), None, "{expr}");
        }
        // Analysis chains: the rule is plain `standard`'s.
        let expr = col("title").ilike(lit("%bbc%"));
        for resolve in [stemming_resolver, stopping_resolver] {
            assert_eq!(exact_contains(&expr, &fts_cols(), &resolve), None);
        }
    }

    /// `exact_filter` over `title` and `body`, both standard.
    fn exact_tree(expr: Expr) -> Option<ExactFilter> {
        let cols: HashSet<&str> = HashSet::from(["title", "body"]);
        exact_filter(&expr, &cols, &standard_resolver, &|_| None)
    }

    fn leaf(column: &str, needle: &str) -> ExactFilter {
        ExactFilter::Contains(ExactContains {
            column: column.into(),
            needle: needle.into(),
            kind: LeafKind::Contains,
            flag: None,
        })
    }

    #[test]
    fn exact_filter_takes_and_or_trees_of_exact_leaves_flattening_chains() {
        let japan = || col("title").ilike(lit("%Japan%"));
        let japanese = || col("title").ilike(lit("%Japanese%"));
        let bbc = || col("body").ilike(lit("%bbc%"));
        assert_eq!(exact_tree(japan()), Some(leaf("title", "japan")));
        assert_eq!(
            exact_tree(japan().or(japanese()).or(bbc())),
            Some(ExactFilter::Or(vec![
                leaf("title", "japan"),
                leaf("title", "japanese"),
                leaf("body", "bbc"),
            ])),
            "a chain of ORs is one node, across columns"
        );
        assert_eq!(
            exact_tree(japan().and(bbc()).or(japanese())),
            Some(ExactFilter::Or(vec![
                ExactFilter::And(vec![leaf("title", "japan"), leaf("body", "bbc")]),
                leaf("title", "japanese"),
            ]))
        );
        // One part that is not exact leaves the whole tree verified.
        for expr in [
            japan().or(col("category").eq(lit("y"))),
            japan().or(col("title").ilike(lit("japan%"))),
            japan().or(col("title").like(lit("%japan%"))),
            japan().and(japanese().or(col("title").ilike(lit("%_x%")))),
            Expr::Not(Box::new(japan().or(japanese()))),
            Expr::Not(Box::new(japan())),
        ] {
            assert_eq!(exact_tree(expr.clone()), None, "{expr}");
        }
    }

    #[test]
    fn exact_rows_combine_proven_and_doubtful_through_and_and_or() {
        let rows = |proven: &[u32], doubtful: &[u32]| ContainsRows {
            proven: proven.iter().copied().collect(),
            doubtful: doubtful.iter().copied().collect(),
        };
        // a: proves 1 2, doubts 3; b: proves 2 4, doubts 1 5.
        let leaf_rows = |leaf: &ExactContains| match leaf.needle.as_str() {
            "a" => rows(&[1, 2], &[3]),
            "b" => rows(&[2, 4], &[1, 5]),
            other => panic!("no leaf {other}"),
        };
        let (a, b) = (leaf("title", "a"), leaf("title", "b"));
        // AND: proven in both; admitted in both, less the proven.
        assert_eq!(
            ExactFilter::And(vec![a.clone(), b.clone()])
                .rows(&leaf_rows, &|_| ContainsRows::default()),
            Some(rows(&[2], &[1]))
        );
        // OR: proven in either; admitted in either, less the proven.
        assert_eq!(
            ExactFilter::Or(vec![a.clone(), b.clone()])
                .rows(&leaf_rows, &|_| ContainsRows::default()),
            Some(rows(&[1, 2, 4], &[3, 5]))
        );
        // Nested: (a AND b) OR a.
        assert_eq!(
            ExactFilter::Or(vec![ExactFilter::And(vec![a.clone(), b]), a])
                .rows(&leaf_rows, &|_| ContainsRows::default()),
            Some(rows(&[1, 2], &[3]))
        );
    }

    #[test]
    fn a_negated_conjunct_takes_out_what_it_proves_and_doubts_what_it_doubts() {
        let rows = |proven: &[u32], doubtful: &[u32]| ContainsRows {
            proven: proven.iter().copied().collect(),
            doubtful: doubtful.iter().copied().collect(),
        };
        // a: proves 1 2 3, doubts 4 5; b: proves 2, doubts 3 4.
        let leaf_rows = |leaf: &ExactContains| match leaf.needle.as_str() {
            "a" => rows(&[1, 2, 3], &[4, 5]),
            "b" => rows(&[2], &[3, 4]),
            other => panic!("no leaf {other}"),
        };
        let (a, b) = (leaf("title", "a"), leaf("title", "b"));
        // a AND NOT b: proven where a is and b cannot be (1); admitted where a
        // may be and b is not proven (1 3 4 5), so 3 4 5 are doubtful.
        assert_eq!(
            ExactFilter::And(vec![a, ExactFilter::Not(Box::new(b))])
                .rows(&leaf_rows, &|_| ContainsRows::default()),
            Some(rows(&[1], &[3, 4, 5]))
        );
        // A negation outside an `AND` has no rows of its own.
        let lone = ExactFilter::Not(Box::new(leaf("title", "a")));
        assert_eq!(lone.rows(&leaf_rows, &|_| ContainsRows::default()), None);
        assert_eq!(
            ExactFilter::Or(vec![leaf("title", "b"), lone])
                .rows(&leaf_rows, &|_| ContainsRows::default()),
            None
        );
    }

    #[test]
    fn a_negation_is_covered_only_by_a_positive_conjunct_on_its_one_column() {
        let (a, b, c) = (leaf("title", "a"), leaf("title", "b"), leaf("body", "c"));
        let not = |tree: &ExactFilter| ExactFilter::Not(Box::new(tree.clone()));
        let either = ExactFilter::Or(vec![a.clone(), c.clone()]);
        assert!(negation_covered(&b, &[&a]), "same column");
        assert!(!negation_covered(&b, &[&c]), "another column");
        assert!(
            !negation_covered(&b, &[&either]),
            "a partner reaching two columns"
        );
        assert!(
            !negation_covered(&ExactFilter::Or(vec![b.clone(), c.clone()]), &[&a]),
            "a negated tree on two columns"
        );
        assert!(
            !negation_covered(&b, &[&not(&a)]),
            "another negation is no partner"
        );
        assert!(!negation_covered(&b, &[]), "no partner");
    }

    /// The range-indexed column in [`titled_superfile`].
    const HITS: &str = "hits";

    /// Four titles with a range-indexed `hits` column, and the table id of
    /// `hits` that a range plan names:
    ///
    /// | row | title                   | hits |
    /// |-----|-------------------------|------|
    /// | 0   | rust async runtime      | 5    |
    /// | 1   | python data pipeline    | 50   |
    /// | 2   | rust embedded system    | 7    |
    /// | 3   | javascript web frontend | 70   |
    fn titled_superfile() -> (Bytes, FieldId) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(HITS, DataType::Int32, false),
        ]));
        let opts = BuilderOptions::new(
            Arc::clone(&schema),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        )
        .with_range_columns(vec![HITS.into()]);
        let hits = opts.field_id_of_column(HITS).expect("hits field id");
        let mut builder = SuperfileBuilder::new(opts).expect("builder");
        let titles = LargeStringArray::from(vec![
            "rust async runtime",
            "python data pipeline",
            "rust embedded system",
            "javascript web frontend",
        ]);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(decimal128_ids([10, 11, 12, 13])),
                Arc::new(titles),
                Arc::new(Int32Array::from(vec![5, 50, 7, 70])),
            ],
        )
        .expect("batch");
        builder.add_batch(&batch, &[]).expect("add batch");
        (Bytes::from(builder.finish().expect("finish")), hits)
    }

    /// [`titled_superfile`] with all its bytes in memory.
    fn resident_reader() -> Arc<SuperfileReader> {
        Arc::new(SuperfileReader::open(titled_superfile().0).expect("open"))
    }

    fn hits_between(field: FieldId, lo: i64, hi: i64) -> CandidatePlan {
        CandidatePlan::Range {
            field,
            data_type: DataType::Int32,
            lo: signed_key(lo),
            hi: signed_key(hi),
        }
    }

    fn one_thread_pool() -> ThreadPool {
        ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
    }

    fn row_list(rows: Option<RoaringBitmap>) -> Option<Vec<u32>> {
        rows.map(|r| r.iter().collect())
    }

    #[tokio::test]
    async fn resident_plans_finish_in_one_poll_on_a_pool_thread() {
        // Both resident shapes of one superfile: all its bytes in memory, and
        // the disk cache's local copy (opened lazily over a source, then
        // given its bytes), and each plan shape the provider sends to the pool.
        // - Polled once on a pool thread, every match finishes.
        // - Each gives the rows the async match gives.
        // This test pins that a resident match never has to rerun after its
        // pool hop, which would do its work twice.
        let (bytes, hits) = titled_superfile();
        let in_memory = SuperfileReader::open(bytes.clone()).expect("open");
        let source: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes.clone()));
        let mut disk_copy = SuperfileReader::open_lazy(source).await.expect("lazy open");
        disk_copy
            .install_resident_parquet(bytes, (0, 0))
            .expect("install the local copy");
        let pool = one_thread_pool();
        let any = |terms: &[&str]| CandidatePlan::TermsAny {
            column: "title".into(),
            field: None,
            terms: terms.iter().map(|t| t.to_string()).collect(),
        };
        let cases = [
            ("one word", terms_all(&["rust"]), Some(vec![0, 2])),
            (
                "either of two words",
                any(&["python", "web"]),
                Some(vec![1, 3]),
            ),
            ("any of no words", any(&[]), Some(vec![])),
            ("a range", hits_between(hits, 0, 10), Some(vec![0, 2])),
            (
                "a word and a range",
                CandidatePlan::And(vec![terms_all(&["rust"]), hits_between(hits, 0, 6)]),
                Some(vec![0]),
            ),
            (
                "two words no row holds",
                CandidatePlan::And(vec![terms_all(&["python"]), terms_all(&["rust"])]),
                Some(vec![]),
            ),
            (
                "one title or another",
                CandidatePlan::Or(vec![terms_all(&["rust"]), terms_all(&["python"])]),
                Some(vec![0, 1, 2]),
            ),
            (
                "a word or anything",
                CandidatePlan::Or(vec![terms_all(&["rust"]), CandidatePlan::Unbounded]),
                None,
            ),
        ];
        for (shape, reader) in [("in memory", &in_memory), ("disk copy", &disk_copy)] {
            // Fresh memos per shape, so the second one reads its own indexes.
            let memos = TermMemos::new();
            for (what, plan, want) in &cases {
                let (rows, _) = pool
                    .install(|| {
                        plan.evaluate(reader, None, &memos, &QueryDict::default())
                            .now_or_never()
                    })
                    .unwrap_or_else(|| panic!("{shape}, {what}: the match waited on the pool"))
                    .expect(what);
                let (async_rows, _) = plan
                    .evaluate(reader, Some(&pool), &memos, &QueryDict::default())
                    .await
                    .expect(what);
                assert_eq!(row_list(rows.clone()), *want, "{shape}, {what}");
                assert_eq!(
                    rows, async_rows,
                    "{shape}, {what}: differs from the async match"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_resident_superfile_is_matched_on_the_pool() {
        // A resident superfile, and a pool whose only thread is busy.
        // - The first poll queues the match on the pool and does not finish.
        // - Once the pool is free, it finishes with rows 0 and 2.
        // This test pins that planning hands a resident superfile's match to
        // the pool instead of running it on its own task.
        let (pool, release) = held_pool();
        let slots = Semaphore::new(1);
        let mut matched = Box::pin(Arc::new(terms_all(&["rust"])).evaluate_on_pool(
            resident_reader(),
            Uuid::nil(),
            &pool,
            &slots,
            TermMemos::new(),
            Arc::default(),
        ));
        assert!(
            (&mut matched).now_or_never().is_none(),
            "the match waits for the pool"
        );
        drop(release);
        let (rows, _) = timeout(MUST_FINISH, matched)
            .await
            .expect("finishes once the pool is free")
            .expect("match");
        assert_eq!(row_list(rows), Some(vec![0, 2]));
    }

    #[tokio::test]
    async fn a_deep_plan_is_matched_off_the_pool() {
        // A resident superfile, a busy pool, and a plan nesting `AND` and `OR`
        // one level deeper than the pool takes.
        // - The match finishes anyway, with rows 0 and 2.
        // This test pins that a deep plan stays on the planning task, whose
        // stack holds it; on a pool thread it overflows and aborts.
        let mut deep = terms_all(&["rust"]);
        for level in 1..=MAX_POOL_PLAN_DEPTH {
            let other = terms_all(&["rust"]);
            deep = if level % 2 == 0 {
                CandidatePlan::And(vec![deep, other])
            } else {
                CandidatePlan::Or(vec![deep, other])
            };
        }
        assert_eq!(deep.depth(), MAX_POOL_PLAN_DEPTH + 1);
        let (pool, _release) = held_pool();
        let slots = Semaphore::new(1);
        let matched = Arc::new(deep).evaluate_on_pool(
            resident_reader(),
            Uuid::nil(),
            &pool,
            &slots,
            TermMemos::new(),
            Arc::default(),
        );
        let (rows, _) = timeout(MUST_FINISH, matched)
            .await
            .expect("finishes without the busy pool")
            .expect("match");
        assert_eq!(row_list(rows), Some(vec![0, 2]));
    }

    #[tokio::test]
    async fn a_lazy_superfile_is_matched_off_the_pool() {
        // The same superfile opened lazily, a busy pool, and no free slot.
        // - The match finishes anyway, with rows 0 and 2.
        // This test pins that a lazy superfile keeps the async path and takes
        // no slot, so a match waiting on a download holds neither a pool
        // thread nor a slot.
        let source: Arc<dyn LazyByteSource> =
            Arc::new(BytesLazyByteSource::new(titled_superfile().0));
        let reader = Arc::new(SuperfileReader::open_lazy(source).await.expect("lazy open"));
        let (pool, _release) = held_pool();
        let no_slots = Semaphore::new(0);
        let matched = Arc::new(terms_all(&["rust"])).evaluate_on_pool(
            reader,
            Uuid::nil(),
            &pool,
            &no_slots,
            TermMemos::new(),
            Arc::default(),
        );
        let (rows, _) = timeout(MUST_FINISH, matched)
            .await
            .expect("finishes while the pool is busy")
            .expect("match");
        assert_eq!(row_list(rows), Some(vec![0, 2]));
    }

    #[tokio::test]
    async fn a_like_plan_is_matched_off_the_pool() {
        // A resident superfile, a `LIKE` plan not yet bound to its words, a
        // free pool, and no free slot.
        // - The match finishes, with rows 0 and 2.
        // This test pins that a plan whose dictionary walk hops to a pool on
        // its own never takes the pool path, where that walk would be left
        // running on the global pool.
        let like = Arc::new(plan(col("title").like(lit("rust%"))));
        let pool = one_thread_pool();
        let no_slots = Semaphore::new(0);
        let matched = like.evaluate_on_pool(
            resident_reader(),
            Uuid::nil(),
            &pool,
            &no_slots,
            TermMemos::new(),
            Arc::default(),
        );
        let (rows, _) = timeout(MUST_FINISH, matched)
            .await
            .expect("finishes without a slot")
            .expect("match");
        assert_eq!(row_list(rows), Some(vec![0, 2]));
    }

    /// A source whose every read waits one turn first, as a shared cell
    /// another query is filling does, and notes how many `slots` were free
    /// when it was asked.
    struct SlotWatchingSource {
        bytes: BytesLazyByteSource,
        slots: Arc<Semaphore>,
        free_at_read: Mutex<Vec<usize>>,
    }

    #[async_trait]
    impl LazyByteSource for SlotWatchingSource {
        fn size(&self) -> u64 {
            self.bytes.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            self.free_at_read
                .lock()
                .expect("free_at_read lock")
                .push(self.slots.available_permits());
            yield_now().await;
            self.bytes.range(start, len).await
        }
    }

    #[tokio::test]
    async fn a_match_that_waits_on_the_pool_reruns_here_without_its_slot() {
        // A resident superfile whose index reads wait one turn, and one slot.
        // - On the pool the match reads while holding the slot, and gives up.
        // - It reruns here with the slot free, and finds rows 0 and 2.
        // This test pins the fallback: a match the pool cannot finish in one
        // poll still answers, and does not hold a slot while it reruns.
        let bytes = titled_superfile().0;
        let slots = Arc::new(Semaphore::new(1));
        let source = Arc::new(SlotWatchingSource {
            bytes: BytesLazyByteSource::new(bytes.clone()),
            slots: Arc::clone(&slots),
            free_at_read: Mutex::new(Vec::new()),
        });
        let as_source: Arc<dyn LazyByteSource> = Arc::clone(&source) as Arc<dyn LazyByteSource>;
        let mut reader = SuperfileReader::open_lazy_with(as_source, OpenOptions::default())
            .await
            .expect("lazy open");
        reader
            .install_resident_parquet(bytes, (0, 0))
            .expect("promote");
        source
            .free_at_read
            .lock()
            .expect("free_at_read lock")
            .clear();

        let pool = one_thread_pool();
        let (rows, _) = timeout(
            MUST_FINISH,
            Arc::new(terms_all(&["rust"])).evaluate_on_pool(
                Arc::new(reader),
                Uuid::nil(),
                &pool,
                &slots,
                TermMemos::new(),
                Arc::default(),
            ),
        )
        .await
        .expect("finishes")
        .expect("match");
        assert_eq!(row_list(rows), Some(vec![0, 2]));
        let free_at_read = source.free_at_read.lock().expect("free_at_read lock");
        assert_eq!(
            free_at_read.first(),
            Some(&0),
            "the first read is on the pool, holding the slot"
        );
        assert_eq!(
            free_at_read.last(),
            Some(&1),
            "the rerun reads with the slot free"
        );
    }

    #[tokio::test]
    async fn a_match_holds_its_slot_only_while_on_the_pool() {
        // A resident superfile and one slot.
        // - Queued on a busy pool, the match holds the slot.
        // - Dropped, as a cancelled query drops it, it gives the slot back.
        // - Run to the end on a free pool, it gives the slot back too.
        // This test pins the bound on how many matches one query puts on the
        // pool.
        let reader = resident_reader();
        let rust = Arc::new(terms_all(&["rust"]));
        let slots = Semaphore::new(1);
        let (busy, _release) = held_pool();
        let mut queued = Box::pin(Arc::clone(&rust).evaluate_on_pool(
            Arc::clone(&reader),
            Uuid::nil(),
            &busy,
            &slots,
            TermMemos::new(),
            Arc::default(),
        ));
        assert!((&mut queued).now_or_never().is_none());
        assert_eq!(slots.available_permits(), 0, "the queued match holds it");
        drop(queued);
        assert_eq!(
            slots.available_permits(),
            1,
            "a dropped match gives it back"
        );

        let free = one_thread_pool();
        timeout(
            MUST_FINISH,
            rust.evaluate_on_pool(
                reader,
                Uuid::nil(),
                &free,
                &slots,
                TermMemos::new(),
                Arc::default(),
            ),
        )
        .await
        .expect("finishes on a free pool")
        .expect("match");
        assert_eq!(
            slots.available_permits(),
            1,
            "a finished match gives it back"
        );
    }

    /// A gate the index always passes.
    const OPEN_GATE: SelectionGate = SelectionGate {
        index: u64::MAX,
        density_cap: u64::MAX,
    };

    /// Each superfile's rows, or `None` if it was handed back.
    fn resolved_rows(resolved: Vec<Option<Resolved>>) -> Vec<Option<Option<Vec<u32>>>> {
        resolved
            .into_iter()
            .map(|r| r.map(|r| row_list(r.rows)))
            .collect()
    }

    fn pool_files(reader: &Arc<SuperfileReader>, n: usize, gate: SelectionGate) -> Vec<PoolFile> {
        (0..n)
            .map(|i| PoolFile {
                reader: Arc::clone(reader),
                superfile: Uuid::from_u128(i as u128),
                gate,
            })
            .collect()
    }

    #[tokio::test]
    async fn an_estimate_stops_once_it_holds_enough_rows() {
        // "rust" is in 2 rows and "python" in 1.
        let reader = resident_reader();
        let plan = CandidatePlan::Or(vec![terms_all(&["rust"]), terms_all(&["python"])]);
        let dict = QueryDict::default();
        let estimate = |enough| plan.estimate(&reader, None, None, &dict, enough);
        let (all, _) = estimate(u64::MAX).await.expect("estimate");
        assert_eq!(all, 3);
        let (stopped, _) = estimate(2).await.expect("estimate");
        assert_eq!(stopped, 2, "the second word is never counted");
    }

    #[test]
    fn leaving_out_dictionary_walks_only_widens_a_plan() {
        let like = |pattern: &str| plan(col("title").like(lit(pattern)));
        let all = |plan: &CandidatePlan| plan.without_dictionary_walks(&|_| true);
        let infix = like("%rust%");
        assert_eq!(all(&infix), CandidatePlan::Unbounded);
        assert_eq!(
            infix.without_dictionary_walks(&|column| column != "title"),
            infix,
            "a column not named keeps its walk"
        );
        // A word prefix is found by a seek, so it stays.
        let prefix = like("% rust%");
        assert_eq!(all(&prefix), prefix);
        let word = terms_all(&["rust"]);
        assert_eq!(
            all(&CandidatePlan::And(vec![word.clone(), infix.clone()])),
            word
        );
        assert_eq!(
            all(&CandidatePlan::Or(vec![word, infix])),
            CandidatePlan::Unbounded
        );
    }

    #[tokio::test]
    async fn resident_superfiles_resolve_on_the_pool_in_order() {
        // 2 * MAX_FILES_PER_POOL_JOB + 1 superfiles (three jobs), a one-thread pool, one slot.
        // - Open gate: rows 0 and 2.
        // - Failed gate: `None`, scan it.
        // - Lazy reader: handed back.
        // This test pins the order across jobs, and the gate and the hand-back on the pool.
        let n = 2 * MAX_FILES_PER_POOL_JOB + 1;
        let (closed, lazy) = (MAX_FILES_PER_POOL_JOB, n - 1);
        let mut files = pool_files(&resident_reader(), n, OPEN_GATE);
        files[closed].gate = SelectionGate {
            index: 1,
            ..OPEN_GATE
        };
        let source: Arc<dyn LazyByteSource> =
            Arc::new(BytesLazyByteSource::new(titled_superfile().0));
        files[lazy].reader = Arc::new(SuperfileReader::open_lazy(source).await.expect("lazy open"));

        let pool = one_thread_pool();
        let slots = Semaphore::new(1);
        let resolved = timeout(
            MUST_FINISH,
            Arc::new(terms_all(&["rust"])).resolve_resident_on_pool(
                files,
                Arc::new(PlanLocations::new()),
                Arc::default(),
                &pool,
                &slots,
            ),
        )
        .await
        .expect("finishes")
        .expect("resolve");

        let mut want = vec![Some(Some(vec![0, 2])); n];
        want[closed] = Some(None);
        want[lazy] = None;
        assert_eq!(resolved_rows(resolved), want);
        assert_eq!(slots.available_permits(), 1, "every job gave its slot back");
    }

    #[tokio::test]
    async fn resident_superfiles_resolve_on_the_pool_not_here() {
        // Resident superfiles, a pool whose only thread is busy, one slot.
        // - First poll: the job is queued and holds the slot, nothing finishes.
        // - Pool freed: every superfile gives rows 0 and 2.
        // This test pins that the work runs on the pool, not on the planning task.
        let (pool, release) = held_pool();
        let slots = Semaphore::new(1);
        let mut resolving = Box::pin(Arc::new(terms_all(&["rust"])).resolve_resident_on_pool(
            pool_files(&resident_reader(), 3, OPEN_GATE),
            Arc::new(PlanLocations::new()),
            Arc::default(),
            &pool,
            &slots,
        ));
        assert!(
            (&mut resolving).now_or_never().is_none(),
            "the step waits for the pool"
        );
        assert_eq!(slots.available_permits(), 0, "the queued job holds it");
        drop(release);
        let resolved = timeout(MUST_FINISH, resolving)
            .await
            .expect("finishes once the pool is free")
            .expect("resolve");
        assert_eq!(resolved_rows(resolved), vec![Some(Some(vec![0, 2])); 3]);
    }

    #[tokio::test]
    async fn like_and_deep_plans_are_handed_back() {
        // A busy pool, no free slot, and two plans the pool never takes: a `LIKE` and one too deep.
        // - Both return at once, every superfile handed back.
        // This test pins that neither waits on the pool.
        let mut deep = terms_all(&["rust"]);
        for _ in 0..MAX_POOL_PLAN_DEPTH {
            deep = CandidatePlan::And(vec![deep, terms_all(&["rust"])]);
        }
        let like = plan(col("title").like(lit("rust%")));
        let (pool, _release) = held_pool();
        let no_slots = Semaphore::new(0);
        for (what, plan) in [("like", like), ("deep", deep)] {
            let resolved = Arc::new(plan)
                .resolve_resident_on_pool(
                    pool_files(&resident_reader(), 2, OPEN_GATE),
                    Arc::new(PlanLocations::new()),
                    Arc::default(),
                    &pool,
                    &no_slots,
                )
                .now_or_never()
                .unwrap_or_else(|| panic!("{what}: waited on the pool"))
                .expect(what);
            assert_eq!(resolved_rows(resolved), vec![None, None], "{what}");
        }
    }

    #[tokio::test]
    async fn the_pool_and_the_planning_task_resolve_alike() {
        // One resident superfile and each plan shape: a word, a range, both, either, failed gates.
        // - The pool and the planning task give the same rows.
        // This test pins that moving the work to the pool doesn't change the answer.
        let hits = titled_superfile().1;
        let closed = SelectionGate {
            index: 0,
            ..OPEN_GATE
        };
        // "rust" matches 2 rows, so a cap of 2 sends the superfile to a scan.
        let at_cap = SelectionGate {
            density_cap: 2,
            ..OPEN_GATE
        };
        let cases = [
            ("a word", terms_all(&["rust"]), OPEN_GATE, Some(vec![0, 2])),
            (
                "a range",
                hits_between(hits, 0, 10),
                OPEN_GATE,
                Some(vec![0, 2]),
            ),
            (
                "a word and a range",
                CandidatePlan::And(vec![terms_all(&["rust"]), hits_between(hits, 6, 10)]),
                OPEN_GATE,
                Some(vec![2]),
            ),
            (
                "one word or another",
                CandidatePlan::Or(vec![terms_all(&["rust"]), terms_all(&["python"])]),
                OPEN_GATE,
                Some(vec![0, 1, 2]),
            ),
            ("a failed gate", terms_all(&["rust"]), closed, None),
            (
                "an estimate at the density cap",
                terms_all(&["rust"]),
                at_cap,
                None,
            ),
        ];
        let reader = resident_reader();
        let pool = one_thread_pool();
        let slots = Semaphore::new(1);
        let locations = Arc::new(PlanLocations::new());
        for (what, plan, gate, want) in cases {
            let plan = Arc::new(plan);
            // Two superfiles: the fewest a one-thread pool takes.
            let on_pool = Arc::clone(&plan)
                .resolve_resident_on_pool(
                    pool_files(&reader, MIN_FILES_PER_POOL_JOB, gate),
                    Arc::clone(&locations),
                    Arc::default(),
                    &pool,
                    &slots,
                )
                .await
                .expect(what);
            let here = plan
                .resolve(
                    Arc::clone(&reader),
                    Uuid::nil(),
                    &locations,
                    gate,
                    Some((&pool, &slots)),
                    Arc::default(),
                )
                .await
                .expect(what);
            assert_eq!(
                resolved_rows(on_pool),
                vec![Some(want.clone()); MIN_FILES_PER_POOL_JOB],
                "{what}"
            );
            assert_eq!(row_list(here.rows), want, "{what}");
        }
    }

    #[tokio::test]
    async fn lazy_superfiles_never_queue_a_job() {
        // A busy one-thread pool and no free slot.
        // - Only lazy superfiles: all handed back at once.
        // - The same plus one resident superfile: one per job is too few, all handed back at once.
        // This test pins that lazy files are left out before any job is sized or queued.
        let source: Arc<dyn LazyByteSource> =
            Arc::new(BytesLazyByteSource::new(titled_superfile().0));
        let lazy = Arc::new(SuperfileReader::open_lazy(source).await.expect("lazy open"));
        let (pool, _release) = held_pool();
        let no_slots = Semaphore::new(0);
        let plan = Arc::new(terms_all(&["rust"]));
        let lazy_files = || pool_files(&lazy, 2 * MIN_FILES_PER_POOL_JOB, OPEN_GATE);
        let mut mixed = lazy_files();
        mixed.extend(pool_files(&resident_reader(), 1, OPEN_GATE));
        for (what, files) in [("lazy", lazy_files()), ("lazy and one resident", mixed)] {
            let n = files.len();
            let resolved = Arc::clone(&plan)
                .resolve_resident_on_pool(
                    files,
                    Arc::new(PlanLocations::new()),
                    Arc::default(),
                    &pool,
                    &no_slots,
                )
                .now_or_never()
                .unwrap_or_else(|| panic!("{what}: waited on the pool"))
                .expect(what);
            assert_eq!(resolved_rows(resolved), vec![None; n], "{what}");
        }
    }

    #[tokio::test]
    async fn too_few_superfiles_stay_on_the_planning_task() {
        // A pool of `THREADS` threads.
        // - `THREADS` superfiles, one per job: all handed back, nothing runs on the pool.
        // - One more, two per job: all resolve on the pool.
        // This test pins the cut-off.
        const THREADS: usize = 4;
        let pool = ThreadPoolBuilder::new()
            .num_threads(THREADS)
            .build()
            .expect("pool");
        let plan = Arc::new(terms_all(&["rust"]));
        let reader = resident_reader();

        let no_slots = Semaphore::new(0);
        let few = Arc::clone(&plan)
            .resolve_resident_on_pool(
                pool_files(&reader, THREADS, OPEN_GATE),
                Arc::new(PlanLocations::new()),
                Arc::default(),
                &pool,
                &no_slots,
            )
            .now_or_never()
            .expect("handed back without waiting")
            .expect("resolve");
        assert_eq!(resolved_rows(few), vec![None; THREADS]);

        let slots = Semaphore::new(THREADS);
        let enough = timeout(
            MUST_FINISH,
            plan.resolve_resident_on_pool(
                pool_files(&reader, THREADS + 1, OPEN_GATE),
                Arc::new(PlanLocations::new()),
                Arc::default(),
                &pool,
                &slots,
            ),
        )
        .await
        .expect("finishes")
        .expect("resolve");
        assert_eq!(
            resolved_rows(enough),
            vec![Some(Some(vec![0, 2])); THREADS + 1]
        );
    }

    #[test]
    fn has_range_finds_a_range_leaf_at_any_depth() {
        // Plans with and without a range leaf, nested under `And` and `Or`.
        // - Only the plans holding a range leaf say so.
        // This test pins the check that keeps a range leaf out of blob ids.
        let terms = || CandidatePlan::TermsAll {
            column: "title".to_owned(),
            field: None,
            tokens: vec!["red".to_owned()],
        };
        let range = || CandidatePlan::Range {
            field: FieldId(1),
            data_type: DataType::Int32,
            lo: 1,
            hi: 5,
        };
        let cases = [
            (range(), true),
            (CandidatePlan::And(vec![terms(), range()]), true),
            (
                CandidatePlan::Or(vec![terms(), CandidatePlan::And(vec![range()])]),
                true,
            ),
            (terms(), false),
            (CandidatePlan::And(vec![terms(), terms()]), false),
            (
                CandidatePlan::Or(vec![terms(), CandidatePlan::Unbounded]),
                false,
            ),
            (CandidatePlan::Unbounded, false),
        ];
        for (plan, want) in cases {
            assert_eq!(plan.has_range(), want, "{plan:?}");
        }
    }

    #[test]
    fn a_long_in_list_collects_each_needle_once_in_first_seen_order() {
        let leaf = |column: &str, needle: String, kind| {
            ExactFilter::Contains(ExactContains {
                column: column.into(),
                needle,
                kind,
                flag: None,
            })
        };
        let id = |at: usize| format!("id{at:08}");
        let mut leaves: Vec<ExactFilter> = (0..LONG_IN_LIST)
            .map(|at| leaf("trace_id", id(at), LeafKind::Term))
            .collect();
        leaves.push(leaf("trace_id", id(1), LeafKind::Term));
        leaves.push(leaf("service", "api".into(), LeafKind::Term));
        leaves.push(leaf("trace_id", id(1), LeafKind::Contains));
        let filter = ExactFilter::Or(leaves);

        let started = Instant::now();
        let by_column = filter.needles_by_column();
        let took = started.elapsed();

        assert!(
            took < MUST_FINISH,
            "{LONG_IN_LIST} needles took {took:?} to collect"
        );
        let ids = &by_column[&(LeafKind::Term, "trace_id")];
        let expected: Vec<String> = (0..LONG_IN_LIST).map(id).collect();
        assert_eq!(
            *ids, expected,
            "each value once, in the order the list names it"
        );
        assert_eq!(by_column[&(LeafKind::Term, "service")], ["api"]);
        assert_eq!(by_column[&(LeafKind::Contains, "trace_id")], [id(1)]);
        assert_eq!(by_column.len(), 3);
    }
}
