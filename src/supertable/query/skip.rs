// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! ManifestSnapshot-level skip pruning helpers.
//!
//! Each helper takes a pinned [`ManifestSnapshot`] snapshot plus a query
//! shape and returns a `Vec<bool>` mask — one slot per superfile, in
//! manifest order — where `true` means "keep" and `false` means
//! "prune".  The masks are pure functions of manifest metadata
//! ([`SuperfileEntry::scalar_stats`], [`SuperfileEntry::fts_summary`],
//! [`SuperfileEntry::vector_summary`]) — **no store calls**.
//! Pruned superfiles are dropped before the query layer issues any
//! per-superfile work, so an irrelevant superfile never causes a
//! `SuperfileReaderCache::reader` call (the load-bearing perf claim of
//! the skip layer).
//!
//! Helpers are independent and idempotent. In v1, the BM25
//! query paths consume `fts_bloom_skip` (exact-term) and
//! `fts_prefix_skip` (prefix); vector and SQL paths do not yet
//! consume their helpers (see those modules' headers).
//!
//! ## Conservatism
//!
//! All helpers err on the side of keeping a superfile when in
//! doubt:
//!
//! - Unknown column → keep all (per-superfile search will surface
//!   the column-missing error to the caller).
//! - All-zero or absent summary → keep (treat as "may match").
//! - Empty query (no terms / `prefix == ""`) → keep all.
//!
//! False-positive keeps cost a per-superfile search call but never
//! a wrong answer. False-negative prunes would silently drop
//! relevant docs and are forbidden.
//!
//! ## Vector centroid skip
//!
//! Conservative pre-cutoff pruning is hard for IVF vectors
//! because we don't know the global top-k cutoff distance until
//! at least one superfile has been searched. v1
//! [`vector_centroid_skip`] returns all-keep and exposes
//! [`superfiles_sorted_by_centroid_distance`] so a future
//! incremental top-k pruning layer has the ordering it needs
//! without yet committing to a specific early-termination
//! algorithm.

use std::{cmp::Ordering, collections::HashSet, slice, sync::Arc};

use arrow_schema::DataType;
use datafusion::scalar::ScalarValue;

use crate::{
    superfile::{
        fts::reader::BoolMode,
        vector::distance::{Metric, distance},
    },
    supertable::{
        manifest::{
            ManifestSnapshot, ScalarStatsAgg, SuperfileEntry, summaries::ExactLiterals,
            term_range::prefix_upper_bound,
        },
        query::candidate::{integer_literal, scalar_str},
        schema::{FieldId, map::Resolution},
    },
};

/// Bloom-skip mask for an exact-term BM25 search.
///
/// For each superfile, look up every tokenized query term in the
/// superfile's per-column term-presence bloom:
///
/// - `BoolMode::Or`  — keep if **any** term is possibly-present
///   (a doc containing any term contributes a positive score).
/// - `BoolMode::And` — keep if **all** terms are possibly-present
///   (a relevant doc must contain every term, so a single
///   definitely-absent term prunes the whole superfile).
///
/// `query_terms` are the terms after the same tokenizer used at
/// index time (the column's analyzer): already-lowercased tokens,
/// with no whitespace splits inside individual entries.
///
/// An empty `query_terms` slice short-circuits to all-keep (the
/// BM25 search itself returns an empty result, but pruning
/// superfiles preemptively would mask that signal).
pub fn fts_bloom_skip(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    query_terms: &[&str],
    mode: BoolMode,
) -> Vec<bool> {
    if query_terms.is_empty() {
        return vec![true; superfiles.len()];
    }
    superfiles
        .iter()
        .map(|entry| match entry.fts_summary.get(&column) {
            None => true,
            Some(summary) => match mode {
                BoolMode::Or => query_terms
                    .iter()
                    .any(|t| summary.may_contain(t.as_bytes())),
                BoolMode::And => query_terms
                    .iter()
                    .all(|t| summary.may_contain(t.as_bytes())),
            },
        })
        .collect()
}

/// Term-range skip mask for a prefix BM25 search.
///
/// For each superfile, check whether `[prefix, prefix_upper_bound)`
/// overlaps the superfile's lex term range (via
/// [`FtsSummaryAgg::may_match_prefix`]). A non-overlapping superfile
/// cannot contain any term beginning with `prefix` and is pruned.
///
/// `prefix` is the same lowercased byte sequence the prefix search uses
/// against the term dictionary.
///
/// An empty `prefix` (every term matches) short-circuits to
/// all-keep. The prefix's upper bound is computed once and shared by
/// every superfile.
///
/// [`FtsSummaryAgg::may_match_prefix`]: crate::supertable::manifest::FtsSummaryAgg::may_match_prefix
pub fn fts_prefix_skip(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    prefix: &[u8],
) -> Vec<bool> {
    if prefix.is_empty() {
        return vec![true; superfiles.len()];
    }
    let upper = prefix_upper_bound(prefix);
    superfiles
        .iter()
        .map(|entry| match entry.fts_summary.get(&column) {
            None => true,
            // `may_match_prefix` returns false for a `None` range (0-term
            // superfile — nothing matches, prune).
            Some(summary) => summary.may_match_prefix(prefix, upper.as_deref()),
        })
        .collect()
}

/// Vector centroid skip mask for a kNN search.
///
/// **v1 returns all-keep.** Cluster-aware skip in IVF with
/// 1-bit RaBitQ shortlist + full-precision rerank requires a
/// running top-k cutoff distance to drive triangle-inequality
/// pruning, which only becomes available *during* fan-out. The
/// machinery for incremental cutoff-driven termination lands
/// once the bench harness has the per-stage latency numbers to
/// motivate the right shape.
///
/// Until then, callers can use
/// [`superfiles_sorted_by_centroid_distance`] to bias fan-out
/// order toward likely-close superfiles — that alone gives a
/// near-cutoff result fast for cache-aware top-k merging.
pub fn vector_centroid_skip(
    manifest: &ManifestSnapshot,
    _column: &str,
    _query: &[f32],
) -> Vec<bool> {
    vec![true; manifest.superfiles.len()]
}

/// Indices into `manifest.superfiles` sorted ascending by the
/// per-superfile centroid's distance to `query` under `metric`.
///
/// Superfiles without a vector summary for `column` are sorted to
/// the end (treated as worst-case). Used as a fan-out hint for
/// vector search: searching closer-centroid superfiles first means
/// later superfiles are likelier to be skippable once the running
/// top-k has converged.
///
/// Returns indices, not entries, to keep the caller in control
/// of how to materialize the ordered fan-out (rayon `par_iter`
/// over indices is the typical shape).
pub fn superfiles_sorted_by_centroid_distance(
    manifest: &ManifestSnapshot,
    column: FieldId,
    query: &[f32],
    metric: Metric,
) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = manifest
        .superfiles
        .iter()
        .enumerate()
        .map(|(i, entry)| match entry.vector_summary.get(&column) {
            Some(vs) if vs.centroid.len() == query.len() => {
                (i, distance(metric, query, &vs.centroid))
            }
            _ => (i, f32::INFINITY),
        })
        .collect();
    // pdqsort: per-query superfile skip ordering. (superfile_idx, dist)
    // tuples are unique by superfile_idx, so any tie-break is fine.
    scored.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
    scored.into_iter().map(|(i, _)| i).collect()
}

/// Comparison operator in a normalized scalar-skip predicate.
///
/// These mirror the SQL comparison operators the
/// `SupertableProvider` lowers from a DataFusion `Expr` into
/// infino's own predicate form. Any operator we can't normalize is
/// simply never handed to [`scalar_skip`] — the superfile is kept and
/// DataFusion's `FilterExec` still applies the predicate to rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarOp {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

/// One conjunct of a SQL `WHERE` clause, normalized to
/// `column <op> literal`. The literal is a DataFusion
/// [`ScalarValue`]; [`scalar_skip`] coerces it to the column's
/// stored stat type at compare time.
#[derive(Debug, Clone)]
pub struct ScalarPredicate {
    /// Scalar column name; must match a key in
    /// `SuperfileEntry::scalar_stats` to contribute any pruning.
    pub column: String,
    /// Comparison operator.
    pub op: ScalarOp,
    /// Right-hand-side literal from the query.
    pub value: ScalarValue,
}

/// Scalar-skip mask for a conjunction of `column <op> literal`
/// predicates (a SQL `WHERE` of `AND`-ed simple comparisons).
///
/// For each superfile, consult the per-column min/max persisted in
/// [`SuperfileEntry::scalar_stats`] and keep the superfile unless
/// some predicate *proves* no row in the superfile can satisfy it. An `=` also skips a superfile
/// whose exact value table lacks its literal.
/// Because the predicates are conjunctive, a single
/// definitely-false predicate prunes the whole superfile.
///
/// Conservatism (never a false prune): a superfile is kept when
///
/// - the column has no persisted stats (the writer skips types
///   whose ordering isn't well-defined, and all-null columns),
/// - either bound is NULL,
/// - the literal can't be coerced to the column's stat type, or
/// - the values are otherwise incomparable.
///
/// An empty predicate slice keeps every superfile.
///
/// This is the SQL-side sibling of [`fts_bloom_skip`] /
/// [`fts_prefix_skip`]: **infino owns superfile selection.**
/// DataFusion only executes over the surviving superfiles (and does
/// its own row-group/page pruning inside each Parquet superfile).
/// `predicates` paired with the id of the column each names; a predicate
/// on a column the table does not have keeps every superfile.
pub fn scalar_skip(
    manifest: &ManifestSnapshot,
    superfiles: &[Arc<SuperfileEntry>],
    predicates: &[(Option<FieldId>, &ScalarPredicate)],
) -> Vec<bool> {
    if predicates.is_empty() {
        return vec![true; superfiles.len()];
    }
    let guarded: Vec<_> = predicates
        .iter()
        .map(|(id, p)| {
            let guard = id.map(|id| ColumnTypeGuard::new(manifest, id));
            let exact = guard.as_ref().and_then(|g| equality_literals(g, p));
            (guard, *p, exact)
        })
        .collect();
    superfiles
        .iter()
        .map(|entry| {
            guarded.iter().all(|(guard, p, exact)| match guard {
                None => true,
                // Every row reads the column as null, which no comparison
                // with a literal matches.
                Some(guard) if guard.absent_from(entry) => false,
                Some(guard) => {
                    guard.stats_are_stale(entry)
                        || (superfile_may_match(entry, guard.id(), p)
                            && !holds_none(entry, guard.id(), exact.as_ref()))
                }
            })
        })
        .collect()
}

/// Keep each superfile whose `column` min/max could hold *any* of
/// `values` (an `IN` list is a disjunction), unless its exact value table holds none of them.
/// Empty `values` keeps all.
/// The SQL-side sibling of [`scalar_skip`] for the `IN` shape.
pub fn scalar_value_set_skip(
    manifest: &ManifestSnapshot,
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    values: &[ScalarValue],
) -> Vec<bool> {
    if values.is_empty() {
        return vec![true; superfiles.len()];
    }

    let guard = ColumnTypeGuard::new(manifest, column);
    let exact = guard
        .data_type()
        .and_then(|t| ExactLiterals::new(values, t));
    superfiles
        .iter()
        .map(|entry| {
            if guard.absent_from(entry) {
                return false;
            }
            if guard.stats_are_stale(entry) {
                return true;
            }
            let in_bounds = match superfile_minmax(entry, column) {
                None => true,
                Some((min, max)) => values
                    .iter()
                    .any(|v| scalar_value_may_match(&min, &max, ScalarOp::Eq, v)),
            };
            in_bounds && !holds_none(entry, column, exact.as_ref())
        })
        .collect()
}

/// Drop from `mask` each superfile whose exact value table for `column` holds no value that
/// lowercases to one of `values`. A superfile without a table stays.
pub(crate) fn lowercased_value_set_skip(
    manifest: &ManifestSnapshot,
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    values: &HashSet<String>,
    mask: &mut [bool],
) {
    let guard = ColumnTypeGuard::new(manifest, column);
    let mut lowercased = String::new();
    for (entry, keep) in superfiles.iter().zip(mask).filter(|(_, keep)| **keep) {
        if guard.absent_from(entry) {
            *keep = false;
        } else if !guard.stats_are_stale(entry)
            && let Some(stats) = entry.scalar_stats.column(column)
        {
            let held = stats.any_text_value(|text| {
                lowercased.clear();
                match text.is_ascii() {
                    true => {
                        lowercased.push_str(text);
                        lowercased.make_ascii_lowercase();
                    }
                    false => lowercased = text.to_lowercase(),
                }
                values.contains(&lowercased)
            });
            *keep = held != Some(false);
        }
    }
}

/// Keep each superfile whose `column` stats could still satisfy
/// `IS [NOT] NULL`. A missing stat keeps the superfile.
pub fn null_check_skip(
    manifest: &ManifestSnapshot,
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    want_null: bool,
) -> Vec<bool> {
    let guard = ColumnTypeGuard::new(manifest, column);
    superfiles
        .iter()
        .map(|entry| {
            if guard.absent_from(entry) {
                // Null in every row: what `IS NULL` asks for, and nothing
                // `IS NOT NULL` could match.
                return want_null;
            }
            guard.stats_are_stale(entry)
                || entry.scalar_stats.column(column).is_none_or(|stats| {
                    null_check_may_match_counts(stats.null_count(), stats.all_null(), want_null)
                })
        })
        .collect()
}

/// Whether one column's persisted statistics still describe the values a
/// file's rows read as.
///
/// Min, max and null count are recorded in the type the file was written
/// in, and a retype flips the table's type at once: the read path casts
/// every file that has not been rewritten yet. For those files the
/// recorded statistics describe values the column no longer holds — a
/// string column read as integers is all nulls whatever its null count
/// said, and a truncating cast moves every value off its old bounds.
/// Pruning on them would drop a file that does hold matches, so a file
/// holding the column in another type keeps its place and is read.
pub(crate) struct ColumnTypeGuard {
    /// The column this guard covers.
    id: FieldId,
    /// The table's current view of the column, with no file bound to it
    /// yet. `None` for the injected id column and for a column the table
    /// does not have — neither can go stale.
    current: Option<Resolution>,
    /// Whether the table is converting this column from an older type.
    converting: bool,
    /// Whether every file in the table must hold this column, which is true
    /// only of a column declared not null when the table was created and not
    /// null still: ids are minted in order and never reused, so a column
    /// added later is absent from every file written before it, and a file
    /// leaves out a nullable column none of its rows sets — a column relaxed
    /// to nullable included. A column goes back to not null only on a table
    /// with no rows, so both schemas saying not null means every file holds
    /// it.
    in_every_file: bool,
}

impl ColumnTypeGuard {
    /// The guard for the column with id `column` in `manifest`'s table.
    pub(crate) fn new(manifest: &ManifestSnapshot, column: FieldId) -> Self {
        let schema = manifest.table_schema();
        let field = schema.fields().iter().find(|f| f.id == column);
        Self {
            id: column,
            current: field.map(|f| Resolution {
                id: f.id,
                name: f.name.clone(),
                data_type: f.data_type.clone(),
                physical: None,
            }),
            converting: field.is_some_and(|f| f.converting_from.is_some()),
            // The creation schema, which is never mutated: a column in it
            // predates every file. One that may not be null there and in the
            // live schema is stored in every file.
            in_every_file: field.is_some_and(|f| !f.nullable)
                && manifest
                    .options
                    .table_schema
                    .fields()
                    .iter()
                    .any(|f| f.id == column && !f.nullable),
        }
    }

    /// Whether `entry`'s file does not hold the column at all, so every
    /// one of its rows reads it as null: the file records which columns it
    /// holds, and this one is not among them. A file that records nothing
    /// (written before field ids) may hold it; the id column is in every
    /// file.
    pub(crate) fn absent_from(&self, entry: &SuperfileEntry) -> bool {
        self.current.is_some() && file_lacks_column(entry, self.id)
    }

    /// The column this guard covers.
    pub(crate) fn id(&self) -> FieldId {
        self.id
    }

    /// The column's type in the table now; `None` for a column the table lacks.
    pub(crate) fn data_type(&self) -> Option<&DataType> {
        self.current.as_ref().map(|c| &c.data_type)
    }

    /// Whether the aggregate statistics a manifest part folds over its
    /// files can mix types, which they do for the whole span of a
    /// conversion: some of the part's files hold the old type and some the
    /// new, and one pair of bounds cannot describe both.
    pub(crate) fn aggregates_mix_types(&self) -> bool {
        self.converting
    }

    /// Whether every file holds this column, so an aggregate folded over
    /// the files that carry it describes the whole part. False for a column
    /// added after the table was created: the files that predate it
    /// contribute no entry to the fold, and their rows read null.
    pub(crate) fn in_every_file(&self) -> bool {
        self.in_every_file
    }

    /// Whether `entry`'s statistics for the column are in a type the table
    /// has since left.
    pub(crate) fn stats_are_stale(&self, entry: &SuperfileEntry) -> bool {
        let Some(current) = self.current.as_ref() else {
            return false;
        };
        match entry.physical_schema.as_ref() {
            Some(physical) => Resolution {
                physical: physical.column_by_id(current.id).cloned(),
                ..current.clone()
            }
            .needs_cast(),
            // A file that records no physical schema was written before
            // field ids: it holds every column in the type the table had
            // then, which for a column under conversion is the old one.
            None => self.converting,
        }
    }
}

/// Whether `entry`'s file records the columns it holds and `column` is not
/// one of them, so each of its rows reads the column as null and it has no
/// statistics for it. A file that records nothing (written before field
/// ids) may hold it, and the id column is in every file.
pub(crate) fn file_lacks_column(entry: &SuperfileEntry, column: FieldId) -> bool {
    column != FieldId::ID_COLUMN
        && entry
            .physical_schema
            .as_ref()
            .is_some_and(|physical| physical.column_by_id(column).is_none())
}

/// Whether a column's stats could still match `IS [NOT] NULL`, shared by
/// both prune tiers:
///  - `IS NULL` (`want_null`): keep unless the stats prove zero nulls.
///  - `IS NOT NULL`: keep unless the column is entirely null.
pub(crate) fn null_check_may_match(agg: &ScalarStatsAgg, want_null: bool) -> bool {
    null_check_may_match_counts(agg.null_count, agg.all_null(), want_null)
}

/// [`null_check_may_match`] on the two statistics it reads, for a caller
/// that has them without the whole aggregate.
pub(crate) fn null_check_may_match_counts(
    null_count: Option<u64>,
    all_null: bool,
    want_null: bool,
) -> bool {
    if want_null {
        null_count != Some(0)
    } else {
        !all_null
    }
}

/// Whether `entry` *could* contain a row satisfying `pred`, judged
/// only from the superfile's persisted min/max. Conservative: any
/// uncertainty returns `true` (keep).
fn superfile_may_match(entry: &SuperfileEntry, column: FieldId, pred: &ScalarPredicate) -> bool {
    match superfile_minmax(entry, column) {
        None => true,
        Some((min, max)) => scalar_value_may_match(&min, &max, pred.op, &pred.value),
    }
}

/// The literal of a `column = literal` predicate, ready to test against exact value tables;
/// `None` for any other comparison, or a literal [`ExactLiterals::new`] refuses.
fn equality_literals(guard: &ColumnTypeGuard, pred: &ScalarPredicate) -> Option<ExactLiterals> {
    if pred.op != ScalarOp::Eq {
        return None;
    }
    ExactLiterals::new(slice::from_ref(&pred.value), guard.data_type()?)
}

/// Whether `entry`'s exact value table for `column` counts no row for `literals`; a file without
/// a table, or no literals to look for, may hold them.
fn holds_none(entry: &SuperfileEntry, column: FieldId, literals: Option<&ExactLiterals>) -> bool {
    let (Some(literals), Some(stats)) = (literals, entry.scalar_stats.column(column)) else {
        return false;
    };
    stats.literal_count(literals) == Some(0)
}

/// The superfile's persisted min/max for `column`, or `None` when the
/// column has no stats or the bounds don't decode (caller keeps).
fn superfile_minmax(entry: &SuperfileEntry, column: FieldId) -> Option<(ScalarValue, ScalarValue)> {
    entry.scalar_stats.column(column)?.min_max_values()
}

/// Conservative `min`/`max`-vs-`value` comparison core, shared by the
/// superfile tier ([`superfile_may_match`]) and the part tier (the scalar
/// part prune in [`crate::supertable::query::prune`]). Returns `true`
/// (keep) on any uncertainty: null bounds, an un-coercible literal, or
/// otherwise-incomparable values. Never a false prune.
pub(crate) fn scalar_value_may_match(
    min: &ScalarValue,
    max: &ScalarValue,
    op: ScalarOp,
    value: &ScalarValue,
) -> bool {
    if min.is_null() || max.is_null() {
        return true;
    }
    compare(value, min, max).is_none_or(|orders| keeps(op, &orders))
}

/// Whether a file whose bounds stand in `orders` to a literal may hold a
/// row that `op` keeps: [`scalar_value_may_match`]'s answer once the values
/// are compared.
fn keeps(op: ScalarOp, orders: &Orders) -> bool {
    let Orders {
        v_min: cmp_v_min,
        v_max: cmp_v_max,
        min_max,
    } = *orders;
    match op {
        // keep iff min <= v <= max
        ScalarOp::Eq => match (cmp_v_min, cmp_v_max) {
            (Some(lo), Some(hi)) => lo != Ordering::Less && hi != Ordering::Greater,
            _ => true,
        },
        // prune only when the superfile is a single constant == v
        ScalarOp::NotEq => {
            let constant = min_max == Some(Ordering::Equal);
            let equals_v = cmp_v_min == Some(Ordering::Equal);
            !(constant && equals_v)
        }
        // keep iff some row could be < v, i.e. min < v
        ScalarOp::Lt => matches!(cmp_v_min, Some(Ordering::Greater) | None),
        // keep iff min <= v
        ScalarOp::LtEq => !matches!(cmp_v_min, Some(Ordering::Less)),
        // keep iff max > v, i.e. v < max
        ScalarOp::Gt => matches!(cmp_v_max, Some(Ordering::Less) | None),
        // keep iff max >= v
        ScalarOp::GtEq => !matches!(cmp_v_max, Some(Ordering::Greater)),
    }
}

/// How a literal compares with a file's bounds, and the bounds with each
/// other, once they are in one type ([`compare`]). `None` where the values
/// do not order.
#[derive(Clone, Copy)]
struct Orders {
    /// The literal against the lower bound.
    v_min: Option<Ordering>,
    /// The literal against the upper bound.
    v_max: Option<Ordering>,
    /// The lower bound against the upper.
    min_max: Option<Ordering>,
}

impl Orders {
    /// The orders of `v`, `min` and `max`, values of one totally ordered type.
    fn of<T: Ord>(v: T, min: T, max: T) -> Self {
        Self {
            v_min: Some(v.cmp(&min)),
            v_max: Some(v.cmp(&max)),
            min_max: Some(min.cmp(&max)),
        }
    }

    /// The orders of three values as SQL compares them ([`compare_as_sql`]).
    fn as_sql(v: &ScalarValue, min: &ScalarValue, max: &ScalarValue) -> Self {
        Self {
            v_min: compare_as_sql(v, min),
            v_max: compare_as_sql(v, max),
            min_max: compare_as_sql(min, max),
        }
    }
}

/// How `value` compares with `min` and `max`, or `None` when they cannot be
/// compared exactly, in which case the file is kept. Strings of any width
/// compare as their text and integers of any width and sign as their
/// values. That is the answer [`comparable`]'s promotions give wherever
/// they are exact, without casting three values through arrays and back
/// for every file a prune tests; an unsigned value past `i64::MAX`, which
/// no cast to `Int64` holds and so kept the file, is compared as it is.
/// Any other pair is promoted as [`comparable`] promotes it.
fn compare(value: &ScalarValue, min: &ScalarValue, max: &ScalarValue) -> Option<Orders> {
    if let (Some(v), Some(lo), Some(hi)) = (scalar_str(value), scalar_str(min), scalar_str(max)) {
        return Some(Orders::of(v, lo, hi));
    }
    if let (Some(v), Some(lo), Some(hi)) = (
        integer_literal(value),
        integer_literal(min),
        integer_literal(max),
    ) {
        return Some(Orders::of(v, lo, hi));
    }
    let (v, min, max) = comparable(value, min, max)?;
    Some(Orders::as_sql(&v, &min, &max))
}

/// How SQL compares `a` with `b`: as [`ScalarValue`] orders them, except
/// that a float `-0.0` and `0.0` are equal, as IEEE 754 and DataFusion's
/// comparison kernels have them. `ScalarValue` orders floats totally, with
/// `-0.0` below `0.0`.
///
/// Comparing a column's bounds this way stays sound: its rows lie between
/// them in the total order, which only splits values IEEE 754 holds equal,
/// so a value IEEE 754 puts below the lowest bound is below every row.
pub(crate) fn compare_as_sql(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    match (a, b) {
        (ScalarValue::Float64(Some(a)), ScalarValue::Float64(Some(b)))
            if *a == 0.0 && *b == 0.0 =>
        {
            Some(Ordering::Equal)
        }
        (ScalarValue::Float32(Some(a)), ScalarValue::Float32(Some(b)))
            if *a == 0.0 && *b == 0.0 =>
        {
            Some(Ordering::Equal)
        }
        (ScalarValue::Float16(Some(a)), ScalarValue::Float16(Some(b)))
            if f32::from(*a) == 0.0 && f32::from(*b) == 0.0 =>
        {
            Some(Ordering::Equal)
        }
        _ => a.partial_cmp(b),
    }
}

/// The literal and the bounds brought into one type for comparison, or
/// `None` when they cannot be compared exactly, in which case the file is
/// kept. Same type: as they are. Same family (the integer, float, decimal,
/// string or binary types): all three promoted to the family's widest
/// type, and only when every promotion is exact — an `Int64` bound above
/// 2^53 does not survive a trip through `Float64`, and comparing it there
/// could prune a file that holds the value. Any other pair — the
/// lexicographic bounds of a string column against a number, say — says
/// nothing about the column's range in the literal's type, so it is never
/// compared.
fn comparable(
    value: &ScalarValue,
    min: &ScalarValue,
    max: &ScalarValue,
) -> Option<(ScalarValue, ScalarValue, ScalarValue)> {
    if value.is_null() {
        return None;
    }
    let (stat_type, literal_type) = (min.data_type(), value.data_type());
    if stat_type == literal_type {
        return Some((value.clone(), min.clone(), max.clone()));
    }
    let target = promotion_target(&stat_type, &literal_type)?;
    Some((
        exact_cast(value, &target)?,
        exact_cast(min, &target)?,
        exact_cast(max, &target)?,
    ))
}

/// Which family a type belongs to, for promotion.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TypeFamily {
    Integer,
    Float,
    Decimal,
    String,
    Binary,
}

fn type_family(data_type: &DataType) -> Option<TypeFamily> {
    Some(match data_type {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => TypeFamily::Integer,
        DataType::Float16 | DataType::Float32 | DataType::Float64 => TypeFamily::Float,
        DataType::Decimal128(..) | DataType::Decimal256(..) => TypeFamily::Decimal,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => TypeFamily::String,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => TypeFamily::Binary,
        _ => return None,
    })
}

/// The type two values of related types are compared in: the widest of
/// their families. `None` when the families differ or either has none.
fn promotion_target(a: &DataType, b: &DataType) -> Option<DataType> {
    let (fa, fb) = (type_family(a)?, type_family(b)?);
    Some(match (fa, fb) {
        (TypeFamily::String, TypeFamily::String) => DataType::LargeUtf8,
        (TypeFamily::Binary, TypeFamily::Binary) => DataType::LargeBinary,
        (TypeFamily::Float, TypeFamily::Float | TypeFamily::Integer | TypeFamily::Decimal)
        | (TypeFamily::Integer | TypeFamily::Decimal, TypeFamily::Float) => DataType::Float64,
        (TypeFamily::Decimal, TypeFamily::Decimal | TypeFamily::Integer)
        | (TypeFamily::Integer, TypeFamily::Decimal) => {
            let scale = |dt: &DataType| match dt {
                DataType::Decimal128(_, s) | DataType::Decimal256(_, s) => *s,
                _ => 0,
            };
            DataType::Decimal256(DECIMAL256_MAX_PRECISION, scale(a).max(scale(b)))
        }
        (TypeFamily::Integer, TypeFamily::Integer) => DataType::Int64,
        _ => return None,
    })
}

/// `value` in `target`, only when the round trip back to its own type
/// returns it unchanged.
fn exact_cast(value: &ScalarValue, target: &DataType) -> Option<ScalarValue> {
    let promoted = value.cast_to(target).ok().filter(|v| !v.is_null())?;
    let back = promoted.cast_to(&value.data_type()).ok()?;
    (&back == value).then_some(promoted)
}

/// The widest decimal precision, so a promoted decimal comparison loses
/// no digits.
const DECIMAL256_MAX_PRECISION: u8 = 76;

#[cfg(test)]
mod tests {
    use crate::{
        supertable::{manifest::ScalarStats, schema::FieldId},
        test_helpers::fid,
    };

    /// Pair each predicate with the id of its column, as the pruner does.
    fn pairs(preds: &[ScalarPredicate]) -> Vec<(Option<FieldId>, &ScalarPredicate)> {
        preds.iter().map(|p| (Some(fid(&p.column)), p)).collect()
    }

    /// A manifest whose table has no column under conversion and no file
    /// holding one in an older type, so every mask below is the pure
    /// statistics answer.
    fn current_types() -> ManifestSnapshot {
        ManifestSnapshot::empty(opts_simple())
    }
    use std::{collections::HashMap, sync::Arc};

    use arrow_array::{ArrayRef, Date32Array, Int64Array, LargeStringArray};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::scalar::ScalarValue;
    use uuid::Uuid;

    use super::*;
    use crate::{
        superfile::{
            builder::{FtsConfig, VectorConfig},
            fts::reader::ColumnLengthStats,
            vector::{distance::Metric, layout::VectorLayout, rerank_codec::RerankCodec},
        },
        supertable::{
            SupertableOptions,
            manifest::{
                FtsSummaryAgg, ManifestSnapshot, ScalarStatsAgg, SuperfileEntry, SuperfileUri,
                VectorSummary, bloom::BloomBuilder,
            },
            schema::{PhysicalSchema, with_field_id},
        },
        test_helpers::default_tokenizer,
    };

    fn opts_simple() -> Arc<SupertableOptions> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let _tk = default_tokenizer();
        Arc::new(
            SupertableOptions::new(schema, vec![FtsConfig::new("title")], vec![]).expect("opts"),
        )
    }

    /// A column declared when the table was created is in every file, so a
    /// part aggregate folded over the files that carry it covers them all.
    /// A column added later is not: the files written before it contribute
    /// no entry to that fold while their rows read null, which is why the
    /// part-tier `IS NULL` prune stands down for one.
    #[test]
    fn the_guard_knows_which_columns_no_file_can_predate() {
        let manifest = ManifestSnapshot::empty(opts_simple());
        let created = manifest.field_id("title").expect("the creation column");
        assert!(
            ColumnTypeGuard::new(&manifest, created).in_every_file(),
            "a column declared at creation predates no file"
        );

        // An id the creation schema never minted stands for a column added
        // later; nothing in the table's files can be holding it.
        let added = FieldId(created.0 + 1);
        assert!(
            !ColumnTypeGuard::new(&manifest, added).in_every_file(),
            "a column added later is absent from the files before it"
        );
    }

    fn opts_with_vector() -> Arc<SupertableOptions> {
        // dim ≥ 16 per SupertableOptions invariant.
        let dim = 16;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        )]));
        Arc::new(
            SupertableOptions::new(
                schema,
                vec![],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 0,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Fp32,
                    provided_centroids: None,
                }],
            )
            .expect("opts"),
        )
    }

    fn empty_superfile() -> SuperfileEntry {
        let uri = SuperfileUri::new_v4();
        SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: Uuid::new_v4(),
            uri,
            n_docs: 0,
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        }
    }

    /// Build a one-column FTS summary with the given indexed terms.
    fn fts_summary_with(column: &str, terms: &[&str]) -> (FieldId, FtsSummaryAgg) {
        let mut bb = BloomBuilder::new();
        for t in terms {
            bb.insert(t.as_bytes());
        }
        let term_range = match (terms.first(), terms.last()) {
            (Some(min), Some(max)) => (min.as_bytes().to_vec(), max.as_bytes().to_vec()),
            _ => (Vec::new(), Vec::new()),
        };
        let summary = FtsSummaryAgg::new_with_params(
            Some(bb.finish()),
            terms.len() as u32,
            term_range,
            ColumnLengthStats::default(),
            None,
        );
        (fid(column), summary)
    }

    fn superfile_with_terms(column: &str, terms: &[&str]) -> Arc<SuperfileEntry> {
        let mut e = empty_superfile();
        let (k, v) = fts_summary_with(column, terms);
        e.fts_summary.insert(k, v);
        Arc::new(e)
    }

    fn superfile_with_centroid(column: &str, centroid: Vec<f32>) -> Arc<SuperfileEntry> {
        let mut e = empty_superfile();
        e.vector_summary.insert(
            fid(column),
            VectorSummary {
                centroid,
                cells: Vec::new(),
            },
        );
        Arc::new(e)
    }

    // ---- fts_bloom_skip ----------------------------------------------

    #[test]
    fn bloom_skip_keeps_superfiles_with_any_query_term_in_or_mode() {
        let s_a = superfile_with_terms("title", &["alpha", "beta"]);
        let s_b = superfile_with_terms("title", &["gamma", "delta"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s_a, s_b]);
        let mask = fts_bloom_skip(
            &m.superfiles,
            fid("title"),
            &["alpha", "missing"],
            BoolMode::Or,
        );
        // Superfile A has alpha → keep. Superfile B has neither → prune.
        assert_eq!(mask, vec![true, false]);
    }

    #[test]
    fn bloom_skip_requires_all_terms_present_in_and_mode() {
        let s_a = superfile_with_terms("title", &["alpha", "beta"]);
        let s_b = superfile_with_terms("title", &["alpha", "gamma"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s_a, s_b]);
        let mask = fts_bloom_skip(
            &m.superfiles,
            fid("title"),
            &["alpha", "beta"],
            BoolMode::And,
        );
        // Superfile A has both. Superfile B is missing 'beta' → prune.
        assert_eq!(mask, vec![true, false]);
    }

    #[test]
    fn bloom_skip_unknown_column_keeps_all() {
        let s = superfile_with_terms("title", &["alpha"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s]);
        let mask = fts_bloom_skip(
            &m.superfiles,
            fid("no_such_column"),
            &["alpha"],
            BoolMode::Or,
        );
        assert_eq!(mask, vec![true]);
    }

    #[test]
    fn bloom_skip_empty_terms_keeps_all() {
        let s = superfile_with_terms("title", &["alpha"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s]);
        let mask = fts_bloom_skip(&m.superfiles, fid("title"), &[], BoolMode::Or);
        assert_eq!(mask, vec![true]);
    }

    #[test]
    fn bloom_skip_with_no_superfiles_returns_empty_vec() {
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![]);
        let mask = fts_bloom_skip(&m.superfiles, fid("title"), &["alpha"], BoolMode::Or);
        assert!(mask.is_empty());
    }

    // ---- fts_prefix_skip ---------------------------------------------

    #[test]
    fn prefix_skip_prunes_superfiles_outside_prefix_range() {
        // Superfile A: terms in ['apple', 'banana'] → prefix "rust"
        //            doesn't overlap.
        // Superfile B: terms in ['python', 'rust']  → prefix "rust"
        //            overlaps the upper end.
        let s_a = superfile_with_terms("title", &["apple", "banana"]);
        let s_b = superfile_with_terms("title", &["python", "rust"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s_a, s_b]);
        let mask = fts_prefix_skip(&m.superfiles, fid("title"), b"rust");
        assert_eq!(mask, vec![false, true]);
    }

    #[test]
    fn prefix_skip_keeps_superfiles_with_matching_prefix_inside_range() {
        // Terms ['rusting', 'rusty'] → prefix "rust" overlaps.
        let s = superfile_with_terms("title", &["rusting", "rusty"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s]);
        let mask = fts_prefix_skip(&m.superfiles, fid("title"), b"rust");
        assert_eq!(mask, vec![true]);
    }

    #[test]
    fn prefix_skip_empty_prefix_keeps_all() {
        let s = superfile_with_terms("title", &["alpha"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s]);
        let mask = fts_prefix_skip(&m.superfiles, fid("title"), b"");
        assert_eq!(mask, vec![true]);
    }

    #[test]
    fn prefix_skip_unknown_column_keeps_all() {
        let s = superfile_with_terms("title", &["alpha"]);
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s]);
        let mask = fts_prefix_skip(&m.superfiles, fid("no_such_column"), b"alp");
        assert_eq!(mask, vec![true]);
    }

    #[test]
    fn prefix_skip_zero_term_superfile_pruned() {
        // Empty term_range = no terms indexed. Prefix can't match.
        let s = Arc::new(empty_superfile());
        let m = ManifestSnapshot::new_from_superfiles(opts_simple(), vec![s]);
        let mask = fts_prefix_skip(&m.superfiles, fid("title"), b"rust");
        // No FTS summary on the superfile → keep (column-missing
        // path). Sanity: this is the "unknown column" path, not
        // the "0-term FTS column" path.
        assert_eq!(mask, vec![true]);
    }

    // ---- vector_centroid_skip + ordering ------------------------------

    #[test]
    fn vector_centroid_skip_v1_keeps_all_superfiles() {
        let s_a = superfile_with_centroid("emb", vec![0.0; 16]);
        let s_b = superfile_with_centroid("emb", vec![10.0; 16]);
        let m = ManifestSnapshot::new_from_superfiles(opts_with_vector(), vec![s_a, s_b]);
        let q = vec![0.0f32; 16];
        let mask = vector_centroid_skip(&m, "emb", &q);
        assert_eq!(mask, vec![true, true]);
    }

    #[test]
    fn superfiles_sorted_by_centroid_distance_orders_by_metric() {
        // L2-sq metric on simple 1-hot centroids.
        let opts = opts_with_vector();
        let near = superfile_with_centroid("emb", {
            let mut v = vec![0.0f32; 16];
            v[0] = 1.0;
            v
        });
        let far = superfile_with_centroid("emb", {
            let mut v = vec![0.0f32; 16];
            v[7] = 1.0;
            v
        });
        let m = ManifestSnapshot::new_from_superfiles(opts, vec![far.clone(), near.clone()]);
        let q = {
            let mut v = vec![0.0f32; 16];
            v[0] = 1.0;
            v
        };
        let order = superfiles_sorted_by_centroid_distance(&m, fid("emb"), &q, Metric::L2Sq);
        // `near` (idx 1) should come before `far` (idx 0).
        assert_eq!(order, vec![1, 0]);
    }

    #[test]
    fn superfiles_sorted_by_centroid_distance_pushes_missing_summary_to_end() {
        let with_v = superfile_with_centroid("emb", vec![1.0f32; 16]);
        let without_v = Arc::new(empty_superfile());
        let m = ManifestSnapshot::new_from_superfiles(opts_with_vector(), vec![without_v, with_v]);
        let q = vec![1.0f32; 16];
        let order = superfiles_sorted_by_centroid_distance(&m, fid("emb"), &q, Metric::L2Sq);
        // Index 1 (has summary) sorted before index 0 (missing).
        assert_eq!(order, vec![1, 0]);
    }

    // ---- scalar_skip -------------------------------------------------

    fn seg_with_int_stats(col: &str, min: i64, max: i64) -> Arc<SuperfileEntry> {
        let mut e = empty_superfile();
        let mn: ArrayRef = Arc::new(Int64Array::from(vec![min]));
        let mx: ArrayRef = Arc::new(Int64Array::from(vec![max]));
        e.scalar_stats
            .insert(fid(col), ScalarStatsAgg::from_min_max(mn, mx));
        Arc::new(e)
    }

    fn seg_with_str_stats(col: &str, min: &str, max: &str) -> Arc<SuperfileEntry> {
        let mut e = empty_superfile();
        let mn: ArrayRef = Arc::new(LargeStringArray::from(vec![min]));
        let mx: ArrayRef = Arc::new(LargeStringArray::from(vec![max]));
        e.scalar_stats
            .insert(fid(col), ScalarStatsAgg::from_min_max(mn, mx));
        Arc::new(e)
    }

    // Date32 bounds stored as days-since-epoch, the ClickBench `EventDate`
    // shape now that temporal columns carry manifest min/max.
    fn seg_with_date_stats(col: &str, min: i32, max: i32) -> Arc<SuperfileEntry> {
        let mut e = empty_superfile();
        let mn: ArrayRef = Arc::new(Date32Array::from(vec![min]));
        let mx: ArrayRef = Arc::new(Date32Array::from(vec![max]));
        e.scalar_stats
            .insert(fid(col), ScalarStatsAgg::from_min_max(mn, mx));
        Arc::new(e)
    }

    fn pred(column: &str, op: ScalarOp, value: ScalarValue) -> ScalarPredicate {
        ScalarPredicate {
            column: column.to_string(),
            op,
            value,
        }
    }

    #[test]
    fn scalar_skip_empty_predicates_keeps_all() {
        let segs = vec![
            seg_with_int_stats("x", 0, 10),
            seg_with_int_stats("x", 100, 110),
        ];
        assert_eq!(
            scalar_skip(&current_types(), &segs, &pairs(&[])),
            vec![true, true]
        );
    }

    #[test]
    fn scalar_value_set_skip_keeps_superfiles_holding_any_listed_value() {
        let segs = vec![
            seg_with_int_stats("x", 0, 10),
            seg_with_int_stats("x", 100, 110),
            seg_with_int_stats("x", 200, 210),
        ];
        let i = |n| ScalarValue::Int64(Some(n));
        // IN (5, 205) → A's [0,10] and C's [200,210], not B.
        assert_eq!(
            scalar_value_set_skip(&current_types(), &segs, fid("x"), &[i(5), i(205)]),
            vec![true, false, true]
        );
        // IN (50) → matches no range.
        assert_eq!(
            scalar_value_set_skip(&current_types(), &segs, fid("x"), &[i(50)]),
            vec![false, false, false]
        );
        // Empty list and unknown column both keep all (conservative).
        assert_eq!(
            scalar_value_set_skip(&current_types(), &segs, fid("x"), &[]),
            vec![true, true, true]
        );
        assert_eq!(
            scalar_value_set_skip(&current_types(), &segs, fid("missing"), &[i(5)]),
            vec![true, true, true]
        );
    }

    #[test]
    fn null_check_may_match_covers_both_predicates() {
        let arr = |v: Option<i64>| Arc::new(Int64Array::from(vec![v])) as ArrayRef;
        let agg = |min: Option<i64>, null_count: Option<u64>| ScalarStatsAgg {
            min: arr(min),
            max: arr(min),
            null_count,
            sum: None,
            hll: None,
            value_counts: None,
        };

        // No nulls: IS NULL drops, IS NOT NULL keeps.
        let no_null = agg(Some(5), Some(0));
        assert!(!null_check_may_match(&no_null, true));
        assert!(null_check_may_match(&no_null, false));

        // All null (min is null): IS NULL keeps, IS NOT NULL drops.
        let all_null = agg(None, Some(10));
        assert!(null_check_may_match(&all_null, true));
        assert!(!null_check_may_match(&all_null, false));

        // Some nulls (min present): both keep.
        let mixed = agg(Some(5), Some(2));
        assert!(null_check_may_match(&mixed, true));
        assert!(null_check_may_match(&mixed, false));

        // Unknown null count (None): can't prove zero nulls, both keep.
        let unknown = agg(Some(5), None);
        assert!(null_check_may_match(&unknown, true));
        assert!(null_check_may_match(&unknown, false));
    }

    #[test]
    fn null_check_skip_keeps_on_missing_stat() {
        let segs = vec![seg_with_int_stats("x", 0, 10)];
        // Column not in stats → conservative keep for either predicate.
        assert_eq!(
            null_check_skip(&current_types(), &segs, fid("missing"), true),
            vec![true]
        );
        assert_eq!(
            null_check_skip(&current_types(), &segs, fid("missing"), false),
            vec![true]
        );
    }

    #[test]
    fn scalar_skip_eq_prunes_superfiles_whose_range_excludes_value() {
        let segs = vec![
            seg_with_int_stats("x", 0, 10),
            seg_with_int_stats("x", 100, 110),
        ];
        // x = 5 → only A's [0,10] can contain it.
        let mask = scalar_skip(
            &current_types(),
            &segs,
            &pairs(&[pred("x", ScalarOp::Eq, ScalarValue::Int64(Some(5)))]),
        );
        assert_eq!(mask, vec![true, false]);
        // x = 105 → only B's [100,110].
        let mask = scalar_skip(
            &current_types(),
            &segs,
            &pairs(&[pred("x", ScalarOp::Eq, ScalarValue::Int64(Some(105)))]),
        );
        assert_eq!(mask, vec![false, true]);
        // Range boundary is inclusive.
        let mask = scalar_skip(
            &current_types(),
            &segs,
            &pairs(&[pred("x", ScalarOp::Eq, ScalarValue::Int64(Some(10)))]),
        );
        assert_eq!(mask, vec![true, false]);
    }

    #[test]
    fn scalar_skip_range_ops_prune_by_min_or_max() {
        let segs = vec![
            seg_with_int_stats("x", 0, 10),
            seg_with_int_stats("x", 100, 110),
        ];
        // x > 50 → A.max=10 can't; B kept.
        assert_eq!(
            scalar_skip(
                &current_types(),
                &segs,
                &pairs(&[pred("x", ScalarOp::Gt, ScalarValue::Int64(Some(50)))])
            ),
            vec![false, true]
        );
        // x < 50 → A.min=0 ok; B.min=100 can't.
        assert_eq!(
            scalar_skip(
                &current_types(),
                &segs,
                &pairs(&[pred("x", ScalarOp::Lt, ScalarValue::Int64(Some(50)))])
            ),
            vec![true, false]
        );
        // x >= 110 → A can't (max 10); B can (max 110).
        assert_eq!(
            scalar_skip(
                &current_types(),
                &segs,
                &pairs(&[pred("x", ScalarOp::GtEq, ScalarValue::Int64(Some(110)))])
            ),
            vec![false, true]
        );
        // x <= 0 → A can (min 0); B can't (min 100).
        assert_eq!(
            scalar_skip(
                &current_types(),
                &segs,
                &pairs(&[pred("x", ScalarOp::LtEq, ScalarValue::Int64(Some(0)))])
            ),
            vec![true, false]
        );
    }

    #[test]
    fn scalar_skip_range_ops_prune_temporal_columns() {
        // Two date superfiles with disjoint ranges (as ClickBench's
        // time-ordered `hits` produces). Before temporal min/max landed these
        // carried no bounds and neither could ever be pruned.
        let d = |day| ScalarValue::Date32(Some(day));
        let segs = vec![
            seg_with_date_stats("EventDate", 100, 200),
            seg_with_date_stats("EventDate", 500, 600),
        ];
        // EventDate > 300 → A.max=200 can't; B kept.
        assert_eq!(
            scalar_skip(
                &current_types(),
                &segs,
                &pairs(&[pred("EventDate", ScalarOp::Gt, d(300))])
            ),
            vec![false, true]
        );
        // EventDate < 300 → A.min=100 ok; B.min=500 can't.
        assert_eq!(
            scalar_skip(
                &current_types(),
                &segs,
                &pairs(&[pred("EventDate", ScalarOp::Lt, d(300))])
            ),
            vec![true, false]
        );
        // BETWEEN 250 AND 450 (>=250 AND <=450) → both disjoint ranges pruned.
        assert_eq!(
            scalar_skip(
                &current_types(),
                &segs,
                &pairs(&[
                    pred("EventDate", ScalarOp::GtEq, d(250)),
                    pred("EventDate", ScalarOp::LtEq, d(450)),
                ])
            ),
            vec![false, false]
        );
    }

    #[test]
    fn scalar_skip_conjunction_prunes_when_any_predicate_excludes() {
        // A=[0,3], B=[6,7]; WHERE x >= 5 AND x <= 8.
        let segs = vec![seg_with_int_stats("x", 0, 3), seg_with_int_stats("x", 6, 7)];
        let preds = [
            pred("x", ScalarOp::GtEq, ScalarValue::Int64(Some(5))),
            pred("x", ScalarOp::LtEq, ScalarValue::Int64(Some(8))),
        ];
        // A: max=3 < 5 → the >=5 conjunct prunes it. B kept.
        assert_eq!(
            scalar_skip(&current_types(), &segs, &pairs(&preds)),
            vec![false, true]
        );
    }

    #[test]
    fn scalar_skip_unknown_column_keeps_all() {
        let segs = vec![seg_with_int_stats("x", 0, 10)];
        let mask = scalar_skip(
            &current_types(),
            &segs,
            &pairs(&[pred("not_a_col", ScalarOp::Eq, ScalarValue::Int64(Some(5)))]),
        );
        assert_eq!(mask, vec![true]);
    }

    #[test]
    fn scalar_skip_coerces_utf8_literal_against_largeutf8_stats() {
        // Stats stored as LargeUtf8; predicate literal is Utf8.
        let segs = vec![
            seg_with_str_stats("name", "apple", "mango"),
            seg_with_str_stats("name", "tango", "zulu"),
        ];
        // name = 'banana' → within A's [apple, mango], outside B's.
        let mask = scalar_skip(
            &current_types(),
            &segs,
            &pairs(&[pred(
                "name",
                ScalarOp::Eq,
                ScalarValue::Utf8(Some("banana".into())),
            )]),
        );
        assert_eq!(mask, vec![true, false]);
    }

    #[test]
    fn scalar_skip_null_stats_keeps_superfile() {
        let mut e = empty_superfile();
        let mn: ArrayRef = Arc::new(Int64Array::from(vec![None::<i64>]));
        let mx: ArrayRef = Arc::new(Int64Array::from(vec![None::<i64>]));
        e.scalar_stats
            .insert(fid("x"), ScalarStatsAgg::from_min_max(mn, mx));
        let segs = vec![Arc::new(e)];
        let mask = scalar_skip(
            &current_types(),
            &segs,
            &pairs(&[pred("x", ScalarOp::Eq, ScalarValue::Int64(Some(5)))]),
        );
        assert_eq!(mask, vec![true]);
    }

    #[test]
    fn scalar_skip_not_eq_prunes_only_constant_superfile() {
        let segs = vec![seg_with_int_stats("x", 5, 5), seg_with_int_stats("x", 5, 9)];
        // x != 5 → constant all-5 superfile matches nothing → prune;
        // the ranged superfile is kept.
        let mask = scalar_skip(
            &current_types(),
            &segs,
            &pairs(&[pred("x", ScalarOp::NotEq, ScalarValue::Int64(Some(5)))]),
        );
        assert_eq!(mask, vec![false, true]);
    }
    /// Bounds and literal in the same numeric family compare in the
    /// family's widest type, exactly: a fractional literal against integer
    /// bounds prunes when no integer in the bounds can satisfy it and keeps
    /// the file when one can, which a cast of the literal toward the
    /// integer type got wrong by truncating.
    #[test]
    fn a_float_literal_against_integer_bounds_compares_exactly() {
        let (min, max) = (ScalarValue::Int64(Some(5)), ScalarValue::Int64(Some(5)));
        let lit = ScalarValue::Float64(Some(5.5));
        assert!(!scalar_value_may_match(&min, &max, ScalarOp::Eq, &lit));
        assert!(scalar_value_may_match(&min, &max, ScalarOp::NotEq, &lit));
        assert!(
            scalar_value_may_match(&min, &max, ScalarOp::Lt, &lit),
            "5 < 5.5"
        );
        assert!(scalar_value_may_match(&min, &max, ScalarOp::LtEq, &lit));
        assert!(
            !scalar_value_may_match(&min, &max, ScalarOp::Gt, &lit),
            "5 > 5.5 is false"
        );
        assert!(!scalar_value_may_match(&min, &max, ScalarOp::GtEq, &lit));

        // A narrower integer type on the file's side promotes the same way.
        let (min32, max32) = (ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(9)));
        assert!(scalar_value_may_match(
            &min32,
            &max32,
            ScalarOp::Eq,
            &ScalarValue::Int64(Some(4))
        ));
        assert!(!scalar_value_may_match(
            &min32,
            &max32,
            ScalarOp::Eq,
            &ScalarValue::Int64(Some(40))
        ));
    }

    /// A promotion that is not exact keeps the file: an `Int64` bound above
    /// 2^53 does not survive `Float64`, so it is never compared there.
    #[test]
    fn an_inexact_promotion_keeps_the_file() {
        let big = (1i64 << 53) + 1;
        let (min, max) = (ScalarValue::Int64(Some(big)), ScalarValue::Int64(Some(big)));
        let lit = ScalarValue::Float64(Some(1.0));
        assert!(scalar_value_may_match(&min, &max, ScalarOp::Eq, &lit));
        assert!(scalar_value_may_match(&min, &max, ScalarOp::Lt, &lit));
    }

    /// Bounds of another type family say nothing about the literal's range:
    /// the file is kept whatever the operator. Within the string family a
    /// narrow literal still compares against wide bounds.
    #[test]
    fn a_type_family_mismatch_keeps_the_file_and_string_widths_still_compare() {
        let (min, max) = (
            ScalarValue::LargeUtf8(Some("apple".into())),
            ScalarValue::LargeUtf8(Some("pear".into())),
        );
        for op in [ScalarOp::Eq, ScalarOp::Lt, ScalarOp::Gt, ScalarOp::NotEq] {
            assert!(scalar_value_may_match(
                &min,
                &max,
                op,
                &ScalarValue::Int64(Some(7))
            ));
        }
        assert!(scalar_value_may_match(
            &min,
            &max,
            ScalarOp::Eq,
            &ScalarValue::Utf8(Some("kiwi".into()))
        ));
        assert!(!scalar_value_may_match(
            &min,
            &max,
            ScalarOp::Eq,
            &ScalarValue::Utf8(Some("zebra".into()))
        ));
        let (imin, imax) = (ScalarValue::Int64(Some(1)), ScalarValue::Int64(Some(2)));
        assert!(scalar_value_may_match(
            &imin,
            &imax,
            ScalarOp::Eq,
            &ScalarValue::Utf8(Some("1".into()))
        ));
        assert!(!scalar_value_may_match(
            &imin,
            &imax,
            ScalarOp::Eq,
            &ScalarValue::Int64(Some(3))
        ));
    }

    /// What [`scalar_value_may_match`] answers when the values go through
    /// [`comparable`]'s casts, as strings and integers did before they were
    /// compared directly.
    fn may_match_by_cast(
        min: &ScalarValue,
        max: &ScalarValue,
        op: ScalarOp,
        value: &ScalarValue,
    ) -> bool {
        if min.is_null() || max.is_null() {
            return true;
        }
        comparable(value, min, max)
            .is_none_or(|(v, lo, hi)| keeps(op, &Orders::as_sql(&v, &lo, &hi)))
    }

    /// Every operator a scalar predicate takes.
    const OPS: [ScalarOp; 6] = [
        ScalarOp::Eq,
        ScalarOp::NotEq,
        ScalarOp::Lt,
        ScalarOp::LtEq,
        ScalarOp::Gt,
        ScalarOp::GtEq,
    ];

    /// Strings of every width compare as their text, which answers as the
    /// casts to the widest string type did, for every operator, bound order
    /// and width on either side.
    #[test]
    fn strings_of_any_width_compare_as_the_casts_did() {
        let widths: [fn(&str) -> ScalarValue; 3] = [
            |s| ScalarValue::Utf8(Some(s.to_owned())),
            |s| ScalarValue::LargeUtf8(Some(s.to_owned())),
            |s| ScalarValue::Utf8View(Some(s.to_owned())),
        ];
        let words = [
            "",
            "a",
            "apple",
            "apples",
            "kiwi",
            "pear",
            "Pear",
            "\u{e9}t\u{e9}",
            "zebra",
        ];
        for lo in words {
            for hi in words {
                for v in words {
                    for (wb, wv) in [(0, 1), (1, 0), (1, 2), (2, 1), (1, 1), (0, 2)] {
                        let (min, max, value) = (widths[wb](lo), widths[wb](hi), widths[wv](v));
                        for op in OPS {
                            assert_eq!(
                                scalar_value_may_match(&min, &max, op, &value),
                                may_match_by_cast(&min, &max, op, &value),
                                "{value:?} {op:?} within [{min:?}, {max:?}]"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Integers of every width and sign compare as their values, which
    /// answers as the casts to `Int64` did wherever those were exact.
    #[test]
    fn integers_of_any_width_compare_as_the_casts_did() {
        let values = [i64::MIN, -300, -1, 0, 1, 7, 127, 255, 40_000, i64::MAX];
        let as_type = |v: i64, t: usize| -> Option<ScalarValue> {
            Some(match t {
                0 => ScalarValue::Int8(Some(i8::try_from(v).ok()?)),
                1 => ScalarValue::Int32(Some(i32::try_from(v).ok()?)),
                2 => ScalarValue::Int64(Some(v)),
                3 => ScalarValue::UInt8(Some(u8::try_from(v).ok()?)),
                4 => ScalarValue::UInt64(Some(u64::try_from(v).ok()?)),
                5 => ScalarValue::Int16(Some(i16::try_from(v).ok()?)),
                6 => ScalarValue::UInt16(Some(u16::try_from(v).ok()?)),
                _ => ScalarValue::UInt32(Some(u32::try_from(v).ok()?)),
            })
        };
        for lo in values {
            for hi in values {
                for v in values {
                    for tb in 0..8 {
                        for tv in 0..8 {
                            let (Some(min), Some(max), Some(value)) =
                                (as_type(lo, tb), as_type(hi, tb), as_type(v, tv))
                            else {
                                continue;
                            };
                            for op in OPS {
                                assert_eq!(
                                    scalar_value_may_match(&min, &max, op, &value),
                                    may_match_by_cast(&min, &max, op, &value),
                                    "{value:?} {op:?} within [{min:?}, {max:?}]"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// An unsigned value past `i64::MAX`, which no cast to `Int64` held
    /// exactly (so the file was kept), is compared as the value it is.
    #[test]
    fn an_unsigned_value_past_the_signed_range_is_compared() {
        let big = u64::MAX;
        let (min, max) = (
            ScalarValue::UInt64(Some(big)),
            ScalarValue::UInt64(Some(big)),
        );
        assert!(!scalar_value_may_match(
            &min,
            &max,
            ScalarOp::Eq,
            &ScalarValue::Int64(Some(5))
        ));
        assert!(scalar_value_may_match(
            &min,
            &max,
            ScalarOp::Gt,
            &ScalarValue::Int64(Some(5))
        ));
        assert!(may_match_by_cast(
            &min,
            &max,
            ScalarOp::Eq,
            &ScalarValue::Int64(Some(5))
        ));
        // Bounds on both sides of the signed range's end.
        let min = ScalarValue::UInt64(Some(i64::MAX.unsigned_abs()));
        for (op, value, keep) in [
            (ScalarOp::Eq, i64::MAX, true),
            (ScalarOp::Lt, i64::MAX, false),
            (ScalarOp::LtEq, i64::MAX, true),
            (ScalarOp::Eq, -1, false),
            (ScalarOp::Lt, -1, false),
            (ScalarOp::NotEq, -1, true),
        ] {
            assert_eq!(
                scalar_value_may_match(&min, &max, op, &ScalarValue::Int64(Some(value))),
                keep,
                "{op:?} {value}"
            );
        }
    }

    /// A table whose `note` column, declared at creation, may be null.
    fn opts_with_nullable_note() -> Arc<SupertableOptions> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("note", DataType::Int64, true),
        ]));
        let _tk = default_tokenizer();
        Arc::new(
            SupertableOptions::new(schema, vec![FtsConfig::new("title")], vec![]).expect("opts"),
        )
    }

    /// A file of `rows` rows recording the columns it holds: the id column
    /// and `title`, and `note` only when `holds_note`.
    fn file_holding(manifest: &ManifestSnapshot, holds_note: bool) -> Arc<SuperfileEntry> {
        let mut fields = vec![
            with_field_id(
                &Field::new("_id", DataType::Decimal128(38, 0), false),
                FieldId::ID_COLUMN,
            ),
            with_field_id(
                &Field::new("title", DataType::LargeUtf8, false),
                manifest.field_id("title").expect("title"),
            ),
        ];
        if holds_note {
            fields.push(with_field_id(
                &Field::new("note", DataType::Int64, true),
                manifest.field_id("note").expect("note"),
            ));
        }
        let mut e = empty_superfile();
        e.n_docs = 10;
        e.physical_schema = Some(Arc::new(PhysicalSchema::of_stored_schema(&Schema::new(
            fields,
        ))));
        Arc::new(e)
    }

    /// A nullable column declared at creation is not in every file: a file
    /// leaves out a nullable column none of its rows sets.
    #[test]
    fn a_nullable_creation_column_is_not_known_to_be_in_every_file() {
        let manifest = ManifestSnapshot::empty(opts_with_nullable_note());
        let note = manifest.field_id("note").expect("note");
        assert!(!ColumnTypeGuard::new(&manifest, note).in_every_file());
    }

    /// A file that does not hold a column reads it as null in every row:
    /// a comparison or `IN` on the column skips it, `IS NULL` keeps it and
    /// `IS NOT NULL` skips it. A file that holds the column without stats,
    /// or records no columns at all, is kept by every one of them.
    #[test]
    fn a_file_without_the_column_is_pruned_as_null_throughout() {
        let manifest = ManifestSnapshot::empty(opts_with_nullable_note());
        let note = manifest.field_id("note").expect("note");
        let mut unrecorded = empty_superfile();
        unrecorded.n_docs = 10;
        let files = vec![
            file_holding(&manifest, false),
            file_holding(&manifest, true),
            Arc::new(unrecorded),
        ];
        let eq = pred("note", ScalarOp::Eq, ScalarValue::Int64(Some(5)));
        assert_eq!(
            scalar_skip(&manifest, &files, &[(Some(note), &eq)]),
            vec![false, true, true]
        );
        let ne = pred("note", ScalarOp::NotEq, ScalarValue::Int64(Some(5)));
        assert_eq!(
            scalar_skip(&manifest, &files, &[(Some(note), &ne)]),
            vec![false, true, true]
        );
        assert_eq!(
            scalar_value_set_skip(&manifest, &files, note, &[ScalarValue::Int64(Some(5))]),
            vec![false, true, true]
        );
        assert_eq!(
            null_check_skip(&manifest, &files, note, true),
            vec![true, true, true]
        );
        assert_eq!(
            null_check_skip(&manifest, &files, note, false),
            vec![false, true, true]
        );
        // The id column is in every file, whatever a file records.
        let id = pred("_id", ScalarOp::Eq, ScalarValue::Int64(Some(5)));
        assert_eq!(
            scalar_skip(&manifest, &files, &[(Some(FieldId::ID_COLUMN), &id)]),
            vec![true, true, true]
        );
    }

    /// A file whose exact value table counts none of an `=` or `IN` literal is skipped, even
    /// inside its min/max bounds.
    mod exact_values {
        use arrow_array::{BooleanArray, Decimal128Array, Float64Array};

        use super::*;
        use crate::supertable::manifest::list::ScalarValueCounts;

        /// The precision and scale of the decimal column `d`.
        const DECIMAL_PRECISION: u8 = 10;
        const DECIMAL_SCALE: i8 = 2;
        /// A scale other than the column's, which SQL compares by casting to a wider decimal.
        const OTHER_SCALE: i8 = 1;
        /// 1.7 at [`OTHER_SCALE`]: inside `d`'s bounds and in none of its values.
        const SEVENTEEN_TENTHS: i128 = 17;

        /// A table with an integer, a string, a float, a decimal and a boolean column.
        fn manifest() -> ManifestSnapshot {
            let schema = Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("s", DataType::LargeUtf8, false),
                Field::new("f", DataType::Float64, false),
                Field::new(
                    "d",
                    DataType::Decimal128(DECIMAL_PRECISION, DECIMAL_SCALE),
                    false,
                ),
                Field::new("b", DataType::Boolean, false),
            ]));
            ManifestSnapshot::empty(Arc::new(
                SupertableOptions::new(schema, vec![], vec![]).expect("opts"),
            ))
        }

        fn id(m: &ManifestSnapshot, name: &str) -> FieldId {
            m.field_id(name).expect("column")
        }

        /// A file whose `column` holds exactly `values` (one row each), with bounds and table.
        fn file(
            m: &ManifestSnapshot,
            column: &str,
            values: Vec<ScalarValue>,
            min: ArrayRef,
            max: ArrayRef,
        ) -> Arc<SuperfileEntry> {
            let mut e = empty_superfile();
            let mut agg = ScalarStatsAgg::from_min_max(min, max);
            agg.value_counts =
                ScalarValueCounts::from_entries(values.into_iter().map(|v| (v, 1)).collect());
            e.scalar_stats.insert(id(m, column), agg);
            Arc::new(e)
        }

        fn ints(m: &ManifestSnapshot, values: &[i64]) -> Arc<SuperfileEntry> {
            let lo = *values.iter().min().expect("a file holds a value");
            let hi = *values.iter().max().expect("a file holds a value");
            file(
                m,
                "k",
                values
                    .iter()
                    .map(|v| ScalarValue::Int64(Some(*v)))
                    .collect(),
                Arc::new(Int64Array::from(vec![lo])),
                Arc::new(Int64Array::from(vec![hi])),
            )
        }

        fn int(v: i64) -> ScalarValue {
            ScalarValue::Int64(Some(v))
        }

        #[test]
        fn a_file_whose_table_lacks_every_literal_is_skipped_within_its_bounds() {
            // Two files, both with bounds 0..=10:
            //  - the first holds 5, the second holds 4 and 6.
            //  - `= 5` and `IN (5)` keep only the first; `IN (7, 6)` keeps only the second.
            // This test pins the skip for `IN` and for `=`.
            let m = manifest();
            let files = vec![ints(&m, &[0, 5, 10]), ints(&m, &[0, 4, 6, 10])];
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "k"), &[int(5)]),
                vec![true, false]
            );
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "k"), &[int(7), int(6)]),
                vec![false, true]
            );
            let eq = pred("k", ScalarOp::Eq, int(5));
            assert_eq!(
                scalar_skip(&m, &files, &[(Some(id(&m, "k")), &eq)]),
                vec![true, false]
            );
        }

        #[test]
        fn a_file_without_a_table_keeps_its_min_max_answer() {
            // A file with bounds 0..=10 and no table, as one past its value-table budget has.
            // This test pins that only its bounds decide.
            let m = manifest();
            let mut e = empty_superfile();
            e.scalar_stats.insert(
                id(&m, "k"),
                ScalarStatsAgg::from_min_max(
                    Arc::new(Int64Array::from(vec![0])),
                    Arc::new(Int64Array::from(vec![10])),
                ),
            );
            let files = vec![Arc::new(e)];
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "k"), &[int(5)]),
                vec![true],
                "over the table cap a file has no table, so only its bounds decide"
            );
        }

        #[test]
        fn literals_the_table_cannot_settle_keep_the_file() {
            // A file holding 0, 5 and 10 stays for anything the table cannot settle:
            //  - a null literal alone, and a string the column type cannot take.
            //  - `'5'`, which SQL compares as the number 5, which the file holds.
            //  - `!=` and `<` on 7, inside the bounds and not in the table.
            // This test pins that only an exact `=` can skip a file.
            let m = manifest();
            let files = vec![ints(&m, &[0, 5, 10])];
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "k"), &[ScalarValue::Int64(None)]),
                vec![true]
            );
            assert_eq!(
                scalar_value_set_skip(
                    &m,
                    &files,
                    id(&m, "k"),
                    &[ScalarValue::Utf8(Some("x".into()))]
                ),
                vec![true]
            );
            assert_eq!(
                scalar_value_set_skip(
                    &m,
                    &files,
                    id(&m, "k"),
                    &[ScalarValue::Utf8(Some("5".into()))]
                ),
                vec![true]
            );
            let ne = pred("k", ScalarOp::NotEq, int(7));
            assert_eq!(
                scalar_skip(&m, &files, &[(Some(id(&m, "k")), &ne)]),
                vec![true]
            );
            let lt = pred("k", ScalarOp::Lt, int(7));
            assert_eq!(
                scalar_skip(&m, &files, &[(Some(id(&m, "k")), &lt)]),
                vec![true]
            );
        }

        #[test]
        fn a_null_literal_beside_values_adds_nothing_to_look_for() {
            // `k IN (NULL, 7)` matches only 7, since `=` with a null matches no row.
            // This test pins that the null is dropped, not that it turns the check off.
            let m = manifest();
            let files = vec![ints(&m, &[0, 5, 10])];
            let null = ScalarValue::Int64(None);
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "k"), &[null.clone(), int(7)]),
                vec![false],
                "`k IN (NULL, 7)` matches only 7, which the file does not hold"
            );
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "k"), &[null, int(5)]),
                vec![true]
            );
        }

        #[test]
        fn a_literal_that_casts_the_column_keeps_the_file() {
            // A string column holding `'05'`, queried with the number 5:
            //  - SQL casts the column to a number, so `'05' = 5` is true.
            //  - the table holds no `'5'`, so it cannot answer that comparison.
            // This test pins that the file is kept.
            let m = manifest();
            let s = |v: &str| ScalarValue::LargeUtf8(Some(v.to_string()));
            let files = vec![file(
                &m,
                "s",
                vec![s("05")],
                Arc::new(LargeStringArray::from(vec!["05"])),
                Arc::new(LargeStringArray::from(vec!["05"])),
            )];
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "s"), &[int(5)]),
                vec![true]
            );
        }

        #[test]
        fn decimal_and_boolean_tables_skip_like_integers() {
            // A decimal column holding 1.50 and 2.00, and a boolean column holding only `true`:
            //  - `d = 1.75` at the column's scale is inside the bounds and not in the table.
            //  - `d = 1.7` at scale 1 coerces to another decimal type, so the file is kept.
            //  - `b = false` inside a file's bounds is not in its table of `true`; `b = true` is.
            // This test pins the skip for the other counted types, and the scale refusal.
            let m = manifest();
            let dec = |cents: i128| {
                ScalarValue::Decimal128(Some(cents), DECIMAL_PRECISION, DECIMAL_SCALE)
            };
            let bounds = |cents: i128| -> ArrayRef {
                Arc::new(
                    Decimal128Array::from(vec![cents])
                        .with_precision_and_scale(DECIMAL_PRECISION, DECIMAL_SCALE)
                        .expect("decimal"),
                )
            };
            let decimals = vec![file(
                &m,
                "d",
                vec![dec(150), dec(200)],
                bounds(150),
                bounds(200),
            )];
            assert_eq!(
                scalar_value_set_skip(&m, &decimals, id(&m, "d"), &[dec(175)]),
                vec![false]
            );
            assert_eq!(
                scalar_value_set_skip(&m, &decimals, id(&m, "d"), &[dec(150)]),
                vec![true]
            );
            let one_place =
                ScalarValue::Decimal128(Some(SEVENTEEN_TENTHS), DECIMAL_PRECISION, OTHER_SCALE);
            assert_eq!(
                scalar_value_set_skip(&m, &decimals, id(&m, "d"), &[one_place]),
                vec![true]
            );
            let flag = |v: bool| ScalarValue::Boolean(Some(v));
            let bound = |v: bool| -> ArrayRef { Arc::new(BooleanArray::from(vec![v])) };
            let booleans = vec![file(&m, "b", vec![flag(true)], bound(false), bound(true))];
            assert_eq!(
                scalar_value_set_skip(&m, &booleans, id(&m, "b"), &[flag(false)]),
                vec![false]
            );
            assert_eq!(
                scalar_value_set_skip(&m, &booleans, id(&m, "b"), &[flag(true)]),
                vec![true]
            );
        }

        #[test]
        fn a_lowercased_list_keeps_the_files_whose_values_it_spells() {
            // Three files hold "Web", "ÉTÉ" and "api"; a fourth has no value table.
            // This test pins that stored values are compared lowercased, the list as written.
            let m = manifest();
            let text = |v: &str| ScalarValue::LargeUtf8(Some(v.to_owned()));
            let bound = |v: &str| -> ArrayRef { Arc::new(LargeStringArray::from(vec![v])) };
            let held = |v: &str| file(&m, "s", vec![text(v)], bound(v), bound(v));
            let files = vec![
                held("Web"),
                held("ÉTÉ"),
                held("api"),
                file(&m, "s", vec![], bound("a"), bound("z")),
            ];
            for (list, want) in [
                (vec!["web", "api"], [true, false, true, true]),
                (vec!["été"], [false, true, false, true]),
                (vec!["Web"], [false, false, false, true]),
                (vec![], [false, false, false, true]),
            ] {
                let list: HashSet<String> = list.into_iter().map(str::to_owned).collect();
                let mut mask = vec![true; files.len()];
                lowercased_value_set_skip(&m, &files, id(&m, "s"), &list, &mut mask);
                assert_eq!(mask, want, "{list:?}");
            }
        }

        #[test]
        fn a_float_column_carries_no_value_table() {
            // `=` on floats is not value identity (`-0.0` and `0.0`, `NaN`).
            // This test pins that no float table is built and no float literal is looked up.
            assert!(
                ExactLiterals::new(&[ScalarValue::Float64(Some(0.5))], &DataType::Float64)
                    .is_none()
            );
            assert!(
                ScalarValueCounts::from_entries(vec![(ScalarValue::Float64(Some(0.0)), 1)])
                    .is_none()
            );
            assert!(
                ScalarValueCounts::from_entries(vec![(ScalarValue::Float32(Some(0.0)), 1)])
                    .is_none()
            );
            let m = manifest();
            let files = vec![file(
                &m,
                "f",
                vec![
                    ScalarValue::Float64(Some(0.0)),
                    ScalarValue::Float64(Some(1.0)),
                ],
                Arc::new(Float64Array::from(vec![0.0])),
                Arc::new(Float64Array::from(vec![1.0])),
            )];
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "f"), &[ScalarValue::Float64(Some(0.5))]),
                vec![true]
            );
        }

        #[test]
        fn strings_match_exactly_and_by_case() {
            // A string column holding `apple` and `pear`:
            //  - `banana` and `Apple` are inside its bounds and not in its table.
            //  - a Utf8 or Utf8View literal compares with the LargeUtf8 column by its bytes.
            // This test pins exact, case-sensitive matching across the string types.
            let m = manifest();
            let s = |v: &str| ScalarValue::LargeUtf8(Some(v.to_string()));
            let files = vec![file(
                &m,
                "s",
                vec![s("apple"), s("pear")],
                Arc::new(LargeStringArray::from(vec!["apple"])),
                Arc::new(LargeStringArray::from(vec!["pear"])),
            )];
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "s"), &[s("banana")]),
                vec![false]
            );
            assert_eq!(
                scalar_value_set_skip(&m, &files, id(&m, "s"), &[s("Apple")]),
                vec![false],
                "= is case-sensitive"
            );
            assert_eq!(
                scalar_value_set_skip(
                    &m,
                    &files,
                    id(&m, "s"),
                    &[ScalarValue::Utf8(Some("apple".into()))]
                ),
                vec![true],
                "a Utf8 literal compares with a LargeUtf8 column as its own value"
            );
            assert_eq!(
                scalar_value_set_skip(
                    &m,
                    &files,
                    id(&m, "s"),
                    &[ScalarValue::Utf8View(Some("banana".into()))]
                ),
                vec![false],
                "the scan reads strings as Utf8View, so SQL's literals arrive as Utf8View"
            );
        }
    }

    /// The same skip through SQL on a real table: the rows match a filter over every row, and
    /// the skip shows in the files the plan keeps.
    mod exact_values_through_sql {
        use arrow_array::{Array, Int64Array, LargeStringArray, RecordBatch};
        use datafusion::prelude::{col, lit};
        use tempfile::TempDir;

        use super::*;
        use crate::{
            CompactionSettings, IndexSpec, OptimizeOptions,
            catalog::{Connection, connect},
            runtime_metrics::op_stats::with_op_stats,
        };

        /// The merge target for the optimize test, in MiB: far above three small files.
        const MERGE_TARGET_MB: u64 = 1;
        /// The least fill a merge accepts: any, so the three small files merge.
        const MERGE_MIN_FILL_PERCENT: u8 = 1;
        /// Files a merge needs: fewer than the three written.
        const MERGE_MIN_FILES: u64 = 2;

        /// Three files whose `k` bounds overlap: 1..=9 holding 5, 1..=9 without 5, and 2..=3.
        const FILES: &[&[i64]] = &[&[1, 5, 9], &[1, 4, 9], &[2, 3]];

        fn table() -> (TempDir, Connection) {
            let dir = TempDir::new().expect("tempdir");
            let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
            let schema = Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("s", DataType::LargeUtf8, false),
            ]));
            let t = db
                .create_table("t", Arc::clone(&schema), IndexSpec::new())
                .expect("table");
            for (i, keys) in FILES.iter().enumerate() {
                let s: Vec<String> = keys.iter().map(|k| format!("f{i}k{k}")).collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(keys.to_vec())),
                        Arc::new(LargeStringArray::from(s)),
                    ],
                )
                .expect("batch");
                t.append(&batch, None).expect("append");
            }
            (dir, db)
        }

        /// The sorted `k` values a statement returns, and how many files its plan kept.
        fn run(db: &Connection, sql: &str) -> (Vec<i64>, u64) {
            let (batches, stats) = with_op_stats(|| db.query_sql(sql).expect("query"));
            let mut ks: Vec<i64> = batches
                .iter()
                .flat_map(|b| {
                    let a = b
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .expect("k");
                    (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>()
                })
                .collect();
            ks.sort_unstable();
            (ks, stats.presence_pruning_survived)
        }

        /// What a filter over every row keeps, for `keep`.
        fn expected(keep: impl Fn(i64) -> bool) -> Vec<i64> {
            let mut ks: Vec<i64> = FILES
                .iter()
                .flat_map(|f| f.iter().copied())
                .filter(|k| keep(*k))
                .collect();
            ks.sort_unstable();
            ks
        }

        #[test]
        fn equality_in_and_or_of_equalities_skip_the_file_whose_table_lacks_the_value() {
            // `k = 5`, `k IN (5, 7)` and `k = 5 OR k = 7` over the three files:
            //  - min/max keeps both 1..=9 files; the table drops the one without 5.
            //  - `k = 6` is inside both bounds and in no table, so no file is kept.
            // This test pins the rows and the files kept for each form.
            let (_dir, db) = table();
            let (_, stats) = with_op_stats(|| db.query_sql("SELECT k FROM t").expect("query"));
            assert_eq!(
                stats.superfiles_considered, 3,
                "one file per append, or the counts below prove nothing"
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 5"),
                (expected(|k| k == 5), 1),
                "min/max keeps two files, the table one"
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k IN (5, 7)"),
                (expected(|k| k == 5 || k == 7), 1)
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 5 OR k = 7"),
                (expected(|k| k == 5 || k == 7), 1)
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 6"),
                (expected(|k| k == 6), 0),
                "no file holds 6"
            );
        }

        #[test]
        fn string_equality_and_in_skip_through_sql() {
            // `s` is a LargeUtf8 column; SQL hands its literals over as Utf8View:
            //  - `'f0k4'` lies inside file 0's bounds (`f0k1..=f0k9`) and in no file's table.
            // This test pins the skip for string `=` and `IN`.
            let (_dir, db) = table();
            assert_eq!(run(&db, "SELECT k FROM t WHERE s = 'f0k5'"), (vec![5], 1));
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE s = 'f0k4'"),
                (vec![], 0),
                "min/max keeps file 0, its table holds no 'f0k4'"
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE s IN ('f0k4', 'f1k5')"),
                (vec![], 0)
            );
        }

        #[test]
        fn a_mixed_or_reads_the_table_and_ranges_keep_what_min_max_keeps() {
            // NOT IN, a range and an OR of ranges never reach the table; a mixed OR's `=` does:
            //  - `k = 5 OR k > 8`: `k > 8` keeps both 1..=9 files anyway.
            //  - `k = 5 OR k > 9`: no file passes `k > 9`, so the table alone narrows `k = 5`.
            // This test pins the files kept for each, and the table inside an OR branch.
            let (_dir, db) = table();
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k NOT IN (5)"),
                (expected(|k| k != 5), 3)
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k > 4 AND k < 6"),
                (expected(|k| k > 4 && k < 6), 2)
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 5 OR k > 8"),
                (expected(|k| k == 5 || k > 8), 2),
                "`k > 8` keeps both 1..=9 files"
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 5 OR k > 9"),
                (expected(|k| k == 5 || k > 9), 1),
                "the `k = 5` branch reads the table"
            );
            assert_eq!(
                run(
                    &db,
                    "SELECT k FROM t WHERE (k >= 1 AND k <= 1) OR (k >= 9 AND k <= 9)"
                ),
                (expected(|k| k == 1 || k == 9), 2),
                "an OR of ranges is min/max's, unchanged"
            );
        }

        #[test]
        fn deleted_rows_cannot_make_a_skip_wrong() {
            // Delete every 5, then ask for 5, 1, and 4 or 5:
            //  - a table still counts the deleted rows, so it can only keep a file too many.
            // This test pins the rows after a delete, and that the file that held 5 is still read.
            let (_dir, db) = table();
            db.open_table("t")
                .expect("t")
                .delete(col("k").eq(lit(5i64)))
                .expect("delete");
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 5"),
                (Vec::<i64>::new(), 1)
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 1").0,
                vec![1, 1],
                "the other value of both files"
            );
            assert_eq!(run(&db, "SELECT k FROM t WHERE k IN (4, 5)").0, vec![4]);
        }

        #[test]
        fn a_merged_file_keeps_an_exact_table() {
            // The three files merged into one whose bounds are 1..=9 and whose table holds
            // 1, 2, 3, 4, 5 and 9:
            //  - `k IN (4, 5)` reads the merged file and returns both values.
            //  - `k = 6` lies inside the bounds and in no row, so no file is read.
            // This test pins that a merge keeps the table exact.
            let (_dir, db) = table();
            let settings = CompactionSettings {
                target_superfile_size_mb: MERGE_TARGET_MB,
                min_fill_percent: MERGE_MIN_FILL_PERCENT,
                min_superfiles_for_merge: MERGE_MIN_FILES,
                ..CompactionSettings::default()
            };
            db.open_table("t")
                .expect("t")
                .optimize(&OptimizeOptions::compact(settings))
                .expect("optimize");
            let (_, stats) = with_op_stats(|| db.query_sql("SELECT k FROM t").expect("query"));
            assert_eq!(stats.superfiles_considered, 1, "the three files merged");
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k IN (4, 5)"),
                (expected(|k| k == 4 || k == 5), 1)
            );
            assert_eq!(
                run(&db, "SELECT k FROM t WHERE k = 6"),
                (Vec::<i64>::new(), 0)
            );
        }
    }
}
