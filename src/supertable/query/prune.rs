// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Unified superfile-selection (pruning) for the boolean-predicate
//! query paths.
//!
//! FTS (exact + prefix) and SQL scalar filtering ask the *same*
//! question before they touch any superfile bytes: "which superfiles could
//! possibly contain a row this predicate matches?" Each answers it by
//! conservatively evaluating a per-column test against the manifest's
//! summaries — term bloom, term range, scalar min/max — first over the
//! list's part-level aggregates, then over the surviving superfiles'
//! per-superfile summaries.
//!
//! This module owns that two-tier walk so the three call sites
//! (`bm25_search`, `bm25_search_prefix`, the SQL `SupertableProvider`)
//! share one selection path instead of each re-deriving it. The
//! per-leaf math is **not** reimplemented here: each [`PruneLeaf`]
//! delegates to the existing helpers in [`super::skip`] (superfile tier)
//! and [`crate::supertable::manifest::list_prune`] (part tier), so edge
//! behavior — empty-term handling, missing-column "always keep",
//! conservatism — is inherited verbatim.
//!
//! Vector kNN is intentionally *not* a leaf here: its prune signal is a
//! centroid/cutoff test whose cutoff only exists during fan-out, a
//! different shape from these static boolean tests. It keeps its own
//! path.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    num::NonZeroUsize,
    ops::Range,
    ptr,
    sync::{Arc, Mutex, OnceLock, PoisonError},
    thread::available_parallelism,
};

use datafusion::scalar::ScalarValue;
use futures::{StreamExt, future::BoxFuture, stream};
use tokio::{
    select,
    sync::{OnceCell, Semaphore},
};
use uuid::Uuid;

use crate::{
    runtime_metrics::op_stats,
    superfile::{builder::FLAGS_COLUMN, fts::reader::BoolMode},
    supertable::{
        error::QueryError,
        manifest::{
            ManifestSnapshot, ScalarStats, ScalarStatsAgg, StopOnDrop, SuperfileEntry,
            list::Manifest,
            list_prune::{prune_parts_for_fts_prefix, prune_parts_for_fts_terms},
            load_part_groups,
            part::PartId,
            sections_budget,
            summaries::SummariesSection,
            term_index::{TermIndex, TermIndexError, routable},
            unkept_sections,
        },
        query::skip::{
            ColumnTypeGuard, ScalarOp, ScalarPredicate, fts_bloom_skip, fts_prefix_skip,
            lowercased_value_set_skip, null_check_may_match, null_check_skip, scalar_skip,
            scalar_value_may_match, scalar_value_set_skip,
        },
        reader_cache::disk::HeapBudget,
        schema::FieldId,
    },
};

/// One conjunct of a prune predicate: a per-column test backed by a
/// manifest summary. The full predicate is the **conjunction** of its
/// leaves: a superfile survives only if every leaf keeps it. An `OR` is
/// one [`PruneLeaf::AnyOf`] leaf whose branches are conjunctions again;
/// an unprunable predicate contributes no leaf and the superfile is kept.
pub(crate) enum PruneLeaf {
    /// Exact-term presence on an FTS column → term bloom.
    TermPresence {
        column: String,
        terms: Vec<String>,
        mode: BoolMode,
    },
    /// Prefix on an FTS column → term range overlap.
    Prefix { column: String, prefix: Vec<u8> },
    /// Scalar comparison on a scalar column → per-column min/max.
    Scalar(ScalarPredicate),
    /// `column IN (values)` → keep if the min/max could hold any value.
    ScalarValueSet {
        column: String,
        values: Vec<ScalarValue>,
    },
    /// `lower(column) IN (values)` → keep if the exact value table, where the
    /// superfile has one, holds a value that lowercases to one of them.
    LowercasedValueSet {
        column: String,
        values: HashSet<String>,
    },
    /// `column IS NULL` (`want_null`) / `IS NOT NULL` → keep via the
    /// per-column null count and all-null check.
    NullCheck { column: String, want_null: bool },
    /// `A OR B OR ...` → keep if some branch keeps. Each branch is a
    /// conjunction of leaves, like the whole predicate. Build it with
    /// [`PruneLeaf::any_of`], which never makes an empty branch.
    AnyOf(Vec<Vec<PruneLeaf>>),
}

impl PruneLeaf {
    /// An `OR` of `branches`, or `None` when it cannot prune: a branch
    /// with no leaf could match anywhere, and so could an `OR` with no
    /// branches (`None` keeps every superfile, never drops one). Branches
    /// that need no term index go first, so a branch that keeps every
    /// superfile ends the walk before any index read.
    pub(crate) fn any_of(mut branches: Vec<Vec<PruneLeaf>>) -> Option<PruneLeaf> {
        if branches.is_empty() || branches.iter().any(Vec::is_empty) {
            return None;
        }
        branches.sort_by_key(|branch| branch.iter().any(PruneLeaf::reads_term_index));
        Some(PruneLeaf::AnyOf(branches))
    }

    /// The superfiles that hold every term of some set in `term_sets`, one set per value. Sets of
    /// one term each make a single `OR` leaf: one index lookup, not one per value. `None` without
    /// a set, or when one has no term.
    pub(crate) fn any_term_set(
        column: &str,
        term_sets: BTreeSet<Vec<String>>,
    ) -> Option<PruneLeaf> {
        let presence = |terms, mode| PruneLeaf::TermPresence {
            column: column.to_owned(),
            terms,
            mode,
        };
        if !term_sets.is_empty() && term_sets.iter().all(|terms| terms.len() == 1) {
            let terms = term_sets.into_iter().flatten().collect();
            return Some(presence(terms, BoolMode::Or));
        }
        if term_sets.iter().any(Vec::is_empty) {
            return None;
        }
        PruneLeaf::any_of(
            term_sets
                .into_iter()
                .map(|terms| vec![presence(terms, BoolMode::And)])
                .collect(),
        )
    }

    /// Whether this leaf, or one of its branches, tests the flag index ([`FLAGS_COLUMN`]).
    pub(crate) fn names_flags(&self) -> bool {
        match self {
            PruneLeaf::TermPresence { column, .. } => column == FLAGS_COLUMN,
            PruneLeaf::AnyOf(branches) => branches.iter().flatten().any(Self::names_flags),
            PruneLeaf::Prefix { .. }
            | PruneLeaf::Scalar(_)
            | PruneLeaf::ScalarValueSet { .. }
            | PruneLeaf::LowercasedValueSet { .. }
            | PruneLeaf::NullCheck { .. } => false,
        }
    }

    /// Whether evaluating this leaf may read the table's term index.
    fn reads_term_index(&self) -> bool {
        match self {
            PruneLeaf::TermPresence { .. } | PruneLeaf::Prefix { .. } => true,
            PruneLeaf::AnyOf(branches) => branches.iter().flatten().any(Self::reads_term_index),
            PruneLeaf::Scalar(_)
            | PruneLeaf::ScalarValueSet { .. }
            | PruneLeaf::LowercasedValueSet { .. }
            | PruneLeaf::NullCheck { .. } => false,
        }
    }

    /// Which manifest parts this leaf keeps, from the part-level
    /// aggregates (`ManifestPartEntry`). `None` = no part constraint →
    /// keep all parts. The per-superfile tier runs separately. A column
    /// the table does not have has no aggregate anywhere, which the
    /// list-level pruner already treats as "keep every part".
    pub(crate) fn keep_parts(
        &self,
        list: &Manifest,
        manifest: &ManifestSnapshot,
    ) -> Option<Vec<PartId>> {
        let all = || {
            list.parts
                .iter()
                .map(|entry| entry.part_id)
                .collect::<Vec<_>>()
        };
        match self {
            // A part's flag summary folds only the files holding the flag index: a file
            // written without it may still hold the flag true.
            PruneLeaf::TermPresence { column, .. } if column == FLAGS_COLUMN => None,
            PruneLeaf::TermPresence {
                column,
                terms,
                mode,
            } => {
                let Some(id) = manifest.field_id(column) else {
                    return Some(all());
                };
                let refs: Vec<&str> = terms.iter().map(|s| s.as_str()).collect();
                Some(prune_parts_for_fts_terms(list, id, &refs, *mode))
            }
            PruneLeaf::Prefix { column, prefix } => {
                let Some(id) = manifest.field_id(column) else {
                    return Some(all());
                };
                Some(prune_parts_for_fts_prefix(list, id, prefix))
            }
            PruneLeaf::Scalar(pred) => {
                let Some(id) = manifest.field_id(&pred.column) else {
                    return Some(all());
                };
                Some(scalar_keep_parts(
                    list,
                    id,
                    &ColumnTypeGuard::new(manifest, id),
                    pred,
                ))
            }
            PruneLeaf::ScalarValueSet { column, values } => {
                let Some(id) = manifest.field_id(column) else {
                    return Some(all());
                };
                Some(scalar_value_set_keep_parts(
                    list,
                    id,
                    &ColumnTypeGuard::new(manifest, id),
                    values,
                ))
            }
            // A part carries no value table.
            PruneLeaf::LowercasedValueSet { .. } => Some(all()),
            PruneLeaf::NullCheck { column, want_null } => {
                let Some(id) = manifest.field_id(column) else {
                    return Some(all());
                };
                Some(null_check_keep_parts(
                    list,
                    id,
                    &ColumnTypeGuard::new(manifest, id),
                    *want_null,
                ))
            }
            // The union of what each branch keeps; a branch that keeps
            // every part makes the whole `OR` keep every part.
            PruneLeaf::AnyOf(branches) => {
                let mut kept = HashSet::new();
                for branch in branches {
                    kept.extend(keep_parts_for_all(branch, list, manifest)?);
                }
                Some(kept.into_iter().collect())
            }
        }
    }
}

/// The parts every leaf keeps (the intersection of their part sets), or
/// `None` when no leaf constrains parts.
pub(crate) fn keep_parts_for_all(
    leaves: &[PruneLeaf],
    list: &Manifest,
    manifest: &ManifestSnapshot,
) -> Option<HashSet<PartId>> {
    let mut kept: Option<HashSet<PartId>> = None;
    for leaf in leaves {
        if let Some(part_ids) = leaf.keep_parts(list, manifest) {
            let set: HashSet<PartId> = part_ids.into_iter().collect();
            kept = Some(match kept {
                None => set,
                Some(existing) => existing.intersection(&set).copied().collect(),
            });
        }
    }
    kept
}

/// Keep each part whose `column` aggregate satisfies `keep`. A missing
/// aggregate keeps the part (conservative — never a false prune). The
/// stats are length-1 [`ArrayRef`]s decoded when the list loaded, so
/// reading them here is free of per-query Arrow decode.
///
/// A part's aggregate folds one pair of bounds and one null count over
/// every file it lists, each recorded in the type its file was written
/// in. While `column` is converting those types differ across the part,
/// so no aggregate over it describes what the rows read as and every part
/// is kept; `guard` is what knows that.
fn keep_parts_where_agg(
    list: &Manifest,
    column: FieldId,
    guard: &ColumnTypeGuard,
    keep: impl Fn(&ScalarStatsAgg) -> bool,
) -> Vec<PartId> {
    list.parts
        .iter()
        .filter_map(|entry| {
            let k = guard.aggregates_mix_types()
                || entry.scalar_stats_agg.get(&column).is_none_or(&keep);
            k.then_some(entry.part_id)
        })
        .collect()
}

// Keep each part whose aggregate min/max for `column` satisfies `may_match`;
// undecodable bounds keep the part.
fn keep_parts_where(
    list: &Manifest,
    column: FieldId,
    guard: &ColumnTypeGuard,
    may_match: impl Fn(&ScalarValue, &ScalarValue) -> bool,
) -> Vec<PartId> {
    keep_parts_where_agg(list, column, guard, |agg| {
        agg_minmax(agg).is_none_or(|(min, max)| may_match(&min, &max))
    })
}

// An aggregate's decoded min/max, or `None` when the bounds don't decode.
fn agg_minmax(agg: &ScalarStatsAgg) -> Option<(ScalarValue, ScalarValue)> {
    match (
        ScalarValue::try_from_array(agg.min.as_ref(), 0),
        ScalarValue::try_from_array(agg.max.as_ref(), 0),
    ) {
        (Ok(min), Ok(max)) => Some((min, max)),
        _ => None,
    }
}

// Part-tier `IS [NOT] NULL` prune; the superfile-tier sibling lives in `skip`.
//
// `IS NULL` prunes here only for a column no file can predate. A part's
// aggregate folds only the files that hold the column: one written before
// the column was added contributes no entry at all, rather than
// contributing its rows as nulls. So a part holding one old file beside one
// new file with every value set aggregates to `null_count: Some(0)`, and
// pruning on that drops the old file, whose rows read null and should have
// come back. For a column declared at creation no file predates it, the
// fold covers every file, and the prune is sound. Otherwise the part is
// kept and the superfile tier decides file by file, which it can do because
// it sees which files carry the column.
//
// `IS NOT NULL` is safe and still prunes: a file that does not hold the
// column has no non-null value to contribute, so an aggregate over the files
// that do hold it answers the question for the whole part.
fn null_check_keep_parts(
    list: &Manifest,
    column: FieldId,
    guard: &ColumnTypeGuard,
    want_null: bool,
) -> Vec<PartId> {
    if want_null && !guard.in_every_file() {
        return list.parts.iter().map(|entry| entry.part_id).collect();
    }
    keep_parts_where_agg(list, column, guard, |agg| {
        null_check_may_match(agg, want_null)
    })
}

// Part-tier scalar prune: keep parts whose min/max could satisfy `pred`.
fn scalar_keep_parts(
    list: &Manifest,
    column: FieldId,
    guard: &ColumnTypeGuard,
    pred: &ScalarPredicate,
) -> Vec<PartId> {
    keep_parts_where(list, column, guard, |min, max| {
        scalar_value_may_match(min, max, pred.op, &pred.value)
    })
}

// Part-tier `IN` prune: keep parts whose min/max could hold *any* listed
// value (an `IN` is a disjunction of equalities).
fn scalar_value_set_keep_parts(
    list: &Manifest,
    column: FieldId,
    guard: &ColumnTypeGuard,
    values: &[ScalarValue],
) -> Vec<PartId> {
    keep_parts_where(list, column, guard, |min, max| {
        values
            .iter()
            .any(|v| scalar_value_may_match(min, max, ScalarOp::Eq, v))
    })
}

/// Per-superfile keep mask for a term or prefix leaf: the index's exact
/// answer where the superfile is indexed, the manifest-summary answer
/// (`fallback`) where it is not, or everywhere when there is no index or
/// the leaf is not one it answers. A failed index read is an error.
async fn with_routing(
    superfiles: &[Arc<SuperfileEntry>],
    index: Option<&TermIndex>,
    routes: &RouteMemo,
    leaf: &PruneLeaf,
    manifest: &ManifestSnapshot,
    fallback: Vec<bool>,
) -> Result<Vec<bool>, TermIndexError> {
    let Some(index) = index else {
        return Ok(fallback);
    };
    let Some(routed) = routes.route(index, leaf, manifest).await? else {
        return Ok(fallback);
    };
    // The index lists a file's flag terms only when the file carries the
    // flag index, which its summary of that column records: a file without
    // one (written before it existed) is listed with none, and keeps what
    // the summaries say.
    let flags = matches!(leaf, PruneLeaf::TermPresence { column, .. } if column == FLAGS_COLUMN);
    Ok(superfiles
        .iter()
        .zip(fallback)
        .map(|(entry, keep)| {
            let routed_here = index.is_indexed(&entry.superfile_id)
                && (!flags || entry.fts_summary.contains_key(&FieldId::FLAGS));
            match routed_here {
                true => routed.contains(&entry.superfile_id),
                false => keep,
            }
        })
        .collect())
}

/// Each leaf's term-index route, looked up once per prune: a route does not
/// depend on which superfiles ask, so the parts of a streamed prune share
/// it. Keyed by the leaf's address, which holds for the prune.
#[derive(Default)]
struct RouteMemo(Mutex<HashMap<usize, Arc<Route>>>);

/// One leaf's route: the superfiles the term index says may match, `None`
/// when it cannot answer the leaf.
type Route = OnceCell<Option<Arc<HashSet<Uuid>>>>;

impl RouteMemo {
    /// `leaf`'s route through `index`, looked up by the first part to ask.
    async fn route(
        &self,
        index: &TermIndex,
        leaf: &PruneLeaf,
        manifest: &ManifestSnapshot,
    ) -> Result<Option<Arc<HashSet<Uuid>>>, TermIndexError> {
        let route = Arc::clone(
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(ptr::from_ref(leaf) as usize)
                .or_default(),
        );
        route
            .get_or_try_init(|| async {
                #[cfg(test)]
                route_lookups::note(index);
                Ok(index.route_leaf(leaf, manifest).await?.map(Arc::new))
            })
            .await
            .cloned()
    }
}

/// How many routes each term index looked up, for tests that a streamed prune looks each leaf's
/// up once across its runs. Keyed by the index's address, so tests running side by side count
/// apart.
#[cfg(test)]
pub(super) mod route_lookups {
    use std::{
        ptr,
        sync::{Mutex, PoisonError},
    };

    use crate::supertable::manifest::term_index::TermIndex;

    static LOOKUPS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    /// Count one route looked up through `index`.
    pub(super) fn note(index: &TermIndex) {
        let at = ptr::from_ref(index) as usize;
        let mut lookups = LOOKUPS.lock().unwrap_or_else(PoisonError::into_inner);
        match lookups.iter_mut().find(|(key, _)| *key == at) {
            Some((_, count)) => *count += 1,
            None => lookups.push((at, 1)),
        }
    }

    /// The routes looked up through `index` so far.
    pub(crate) fn of(index: &TermIndex) -> usize {
        let at = ptr::from_ref(index) as usize;
        LOOKUPS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find_map(|(key, count)| (*key == at).then_some(*count))
            .unwrap_or(0)
    }
}

/// The statistics groups one part of a streamed prune decodes and holds
/// at most, unless a single section's are more: small sections are tested
/// together, a large one alone.
pub(super) const PRUNE_CHUNK_GROUP_BYTES: usize = 32 << 20;

/// [`keep_mask`] over `superfiles`, with the groups of `columns` the leaves
/// read decoded and held a part at a time rather than all at once, so a
/// filter over a wide table holds a few parts' groups, not every part's.
/// When every group is decoded already, one mask over all of them, holding
/// what is kept.
async fn streamed_keep_mask(
    manifest: &ManifestSnapshot,
    superfiles: &[Arc<SuperfileEntry>],
    term_index: Option<&TermIndex>,
    leaves: &[PruneLeaf],
    columns: &[FieldId],
) -> Result<Vec<bool>, QueryError> {
    streamed_keep_mask_within(
        manifest,
        superfiles,
        term_index,
        leaves,
        columns,
        PRUNE_CHUNK_GROUP_BYTES,
        prune_tasks(),
    )
    .await
}

/// Most runs of groups [`streamed_keep_mask`] reads at once: one per CPU.
/// Looked up once: `available_parallelism` reads the process's cgroup limits
/// on every call, and a lookup by id prunes before each read.
fn prune_tasks() -> usize {
    static TASKS: OnceLock<usize> = OnceLock::new();
    *TASKS.get_or_init(|| available_parallelism().map_or(1, NonZeroUsize::get))
}

/// [`streamed_keep_mask`] with runs of at most `chunk_bytes` of groups to
/// read, read over at most `tasks` at once.
async fn streamed_keep_mask_within(
    manifest: &ManifestSnapshot,
    superfiles: &[Arc<SuperfileEntry>],
    term_index: Option<&TermIndex>,
    leaves: &[PruneLeaf],
    columns: &[FieldId],
    chunk_bytes: usize,
    tasks: usize,
) -> Result<Vec<bool>, QueryError> {
    let routes = RouteMemo::default();
    let unread = unkept_sections(superfiles, columns);
    if unread.is_empty() {
        return keep_mask(manifest, superfiles, term_index, leaves, &routes).await;
    }
    let chunks = section_chunks(superfiles, columns, &unread, chunk_bytes, tasks);
    let budget = sections_budget(&unread);
    // Up to `tasks` runs read at once, but each run that starts while the
    // process is past the group line waits for the others that did, so past
    // it the statement reads one part at a time. Dropping the statement
    // stops it at the next run.
    let alone = Semaphore::new(1);
    // Raised by the first run that fails. The other runs then stop waiting and stop checking,
    // but each load is waited for, never dropped: a dropped load would go on decoding its
    // section on a blocking thread, holding those groups after the error is returned and after
    // its room is given back. Once raised, a load stops at its next section.
    let failed = StopOnDrop::default();
    let (routes, alone, failed) = (&routes, &alone, &failed);
    let runs: Vec<Result<Option<(usize, Vec<bool>)>, QueryError>> = stream::iter(chunks)
        .map(|range| async move {
            let entries = &superfiles[range.clone()];
            let waits = async {
                let alone = match budget.is_some_and(HeapBudget::past_group_line) {
                    true => alone.acquire().await.ok(),
                    false => None,
                };
                // Room across the process for the run's groups until its mask is done, so many
                // cores' runs cannot together carry the process past the group line. Nothing
                // under the mask loads groups, so a run never waits for room while holding some.
                let room = match budget {
                    Some(budget) => Some(budget.read_room(run_group_bytes(entries, columns)).await),
                    None => None,
                };
                (alone, room)
            };
            let (_alone, _room) = select! {
                biased;
                () = failed.until_raised() => return Ok(None),
                held = waits => held,
            };
            let _held = load_part_groups(entries, columns, failed).await;
            select! {
                biased;
                () = failed.until_raised() => Ok(None),
                mask = keep_mask(manifest, entries, term_index, leaves, routes) => mask
                    .map(|mask| Some((range.start, mask)))
                    .inspect_err(|_| failed.raise()),
            }
        })
        .buffer_unordered(tasks.max(1))
        .collect()
        .await;
    // The runs cover every superfile; one a run missed is kept, never lost. A run skips only
    // once another failed, whose error is returned.
    let mut mask = vec![true; superfiles.len()];
    for run in runs {
        if let Some((start, part)) = run? {
            mask[start..start + part.len()].copy_from_slice(&part);
        }
    }
    Ok(mask)
}

/// The stored bytes of the groups of `columns` in the sections of `entries`, each section once:
/// about what a run over them decodes.
fn run_group_bytes(entries: &[Arc<SuperfileEntry>], columns: &[FieldId]) -> u64 {
    let mut seen = HashSet::new();
    entries
        .iter()
        .filter_map(|entry| match &entry.scalar_stats {
            ScalarStats::Section { section, .. } if seen.insert(Arc::as_ptr(section)) => {
                Some(section.group_bytes_of(columns) as u64)
            }
            _ => None,
        })
        .sum()
}

/// `superfiles` cut into runs of whole sections, in order. Each run reads at
/// most `chunk_bytes` of the groups of `columns` in its `unread` sections
/// unless one section reads more, and the unread sections are spread over at
/// least `tasks` runs where there are that many, so the runs read side by
/// side. An entry with no section, or one whose groups are kept, joins the
/// run it falls in.
fn section_chunks(
    superfiles: &[Arc<SuperfileEntry>],
    columns: &[FieldId],
    unread: &[Arc<SummariesSection>],
    chunk_bytes: usize,
    tasks: usize,
) -> Vec<Range<usize>> {
    let unread: HashSet<*const SummariesSection> = unread.iter().map(Arc::as_ptr).collect();
    let mut sections = Vec::new();
    let mut last: *const _ = ptr::null();
    for (at, entry) in superfiles.iter().enumerate() {
        let ScalarStats::Section { section, .. } = &entry.scalar_stats else {
            continue;
        };
        if !ptr::eq(Arc::as_ptr(section), last) {
            last = Arc::as_ptr(section);
            if unread.contains(&last) {
                sections.push((at, section.group_bytes_of(columns)));
            }
        }
    }
    let per_chunk = sections.len().div_ceil(tasks.max(1)).max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut bytes = 0;
    let mut in_chunk = 0;
    for (at, more) in sections {
        if at > start && in_chunk > 0 && (bytes + more > chunk_bytes || in_chunk == per_chunk) {
            chunks.push(start..at);
            start = at;
            bytes = 0;
            in_chunk = 0;
        }
        bytes += more;
        in_chunk += 1;
    }
    if start < superfiles.len() {
        chunks.push(start..superfiles.len());
    }
    chunks
}

/// Select the superfiles a predicate could match, newest-first in
/// manifest order, applying the two prune tiers (part aggregates →
/// per-superfile summaries). Returns the surviving superfile entries; the
/// caller drives execution over them (search fan-out or DataFusion
/// scan).
///
/// An empty `leaves` slice keeps every superfile (the no-`WHERE` scan).
pub(crate) async fn select_superfiles(
    manifest: &ManifestSnapshot,
    leaves: &[PruneLeaf],
) -> Result<Vec<Arc<SuperfileEntry>>, QueryError> {
    select_superfiles_with(manifest, leaves, Vec::new()).await
}

/// [`select_superfiles`], with `unrouted` leaves of the same conjunction tested
/// against the manifest's scalar statistics alone (min/max, value tables, null
/// counts). Their term and prefix leaves are dropped: without the term index a
/// long list would probe each file's bloom once per value.
pub(crate) async fn select_superfiles_with(
    manifest: &ManifestSnapshot,
    leaves: &[PruneLeaf],
    mut unrouted: Vec<PruneLeaf>,
) -> Result<Vec<Arc<SuperfileEntry>>, QueryError> {
    // ---- Tier A: part-level prune (only when a hierarchical list
    // exists; otherwise the flat superfile view is the whole table).
    let superfiles = manifest
        .get_pruned_superfiles(leaves)
        .await
        .map_err(QueryError::ManifestLoad)?;

    if superfiles.is_empty() {
        return Ok(Vec::new());
    }

    // ---- Tier B: per-superfile prune. The statistics it reads are read
    // and decoded off the runtime first, a part at a time; the masks then
    // read them in place.
    unrouted.retain(|leaf| {
        matches!(
            leaf,
            PruneLeaf::Scalar(_)
                | PruneLeaf::ScalarValueSet { .. }
                | PruneLeaf::LowercasedValueSet { .. }
                | PruneLeaf::NullCheck { .. }
        )
    });
    let mut columns: Vec<FieldId> = Vec::new();
    for leaves in [leaves, unrouted.as_slice()] {
        statistics_columns(leaves, &mut |column| {
            if let Some(id) = manifest.field_id(column) {
                columns.push(id);
            }
        });
    }
    columns.sort_unstable();
    columns.dedup();
    let term_index = manifest.term_index().await?;
    let mask = streamed_keep_mask(
        manifest,
        &superfiles,
        term_index.as_deref(),
        leaves,
        &columns,
    )
    .await?;

    let considered = superfiles.len() as u64;
    let mut kept: Vec<Arc<SuperfileEntry>> = superfiles
        .into_iter()
        .zip(mask)
        .filter_map(|(entry, keep)| keep.then_some(entry))
        .collect();
    if !unrouted.is_empty() && !kept.is_empty() {
        let mask = streamed_keep_mask(manifest, &kept, None, &unrouted, &columns).await?;
        let mut mask = mask.into_iter();
        kept.retain(|_| mask.next().unwrap_or(true));
    }
    // What the summaries and the term index spared this query, separately from
    // what the fan-out then opened. Without both numbers a query that opens the
    // whole table is ambiguous: the prune may have failed, or the term may
    // genuinely be in every superfile.
    if let Some(stats) = op_stats::current() {
        stats.add_superfiles_considered(considered);
        stats.add_presence_pruning_survived(kept.len() as u64);
    }
    Ok(kept)
}

/// Every column whose per-superfile scalar statistics `leaves` test,
/// handed to `found`, the branches of an `OR` included. Term and prefix
/// leaves read the term index and the text summaries, not these.
fn statistics_columns<'a>(leaves: &'a [PruneLeaf], found: &mut dyn FnMut(&'a str)) {
    for leaf in leaves {
        match leaf {
            PruneLeaf::Scalar(predicate) => found(&predicate.column),
            PruneLeaf::ScalarValueSet { column, .. }
            | PruneLeaf::LowercasedValueSet { column, .. }
            | PruneLeaf::NullCheck { column, .. } => found(column),
            PruneLeaf::AnyOf(branches) => {
                for branch in branches {
                    statistics_columns(branch, found);
                }
            }
            PruneLeaf::TermPresence { .. } | PruneLeaf::Prefix { .. } => {}
        }
    }
}

/// Which of `superfiles` a conjunction of `leaves` keeps, one bool each.
/// Starts all-keep and ANDs each leaf's mask; scalar leaves run together
/// as one `scalar_skip` conjunction. The term index answers term and
/// prefix leaves exactly for the superfiles it lists; any other superfile
/// keeps the manifest-summary answer.
fn keep_mask<'a>(
    manifest: &'a ManifestSnapshot,
    superfiles: &'a [Arc<SuperfileEntry>],
    term_index: Option<&'a TermIndex>,
    leaves: &'a [PruneLeaf],
    routes: &'a RouteMemo,
) -> BoxFuture<'a, Result<Vec<bool>, QueryError>> {
    Box::pin(async move {
        let mut mask = vec![true; superfiles.len()];

        let scalar_preds: Vec<(Option<FieldId>, &ScalarPredicate)> = leaves
            .iter()
            .filter_map(|l| match l {
                PruneLeaf::Scalar(p) => Some((manifest.field_id(&p.column), p)),
                _ => None,
            })
            .collect();
        if !scalar_preds.is_empty() {
            and_into(&mut mask, &scalar_skip(manifest, superfiles, &scalar_preds));
        }

        for leaf in leaves {
            match leaf {
                PruneLeaf::TermPresence {
                    column,
                    terms,
                    mode,
                } => {
                    let Some(column_id) = manifest.field_id(column) else {
                        continue;
                    };
                    let refs: Vec<&str> = terms.iter().map(|s| s.as_str()).collect();
                    let summaries = fts_bloom_skip(superfiles, column_id, &refs, *mode);
                    and_into(
                        &mut mask,
                        &with_routing(superfiles, term_index, routes, leaf, manifest, summaries)
                            .await?,
                    );
                }
                PruneLeaf::Prefix { column, prefix } => {
                    let Some(column_id) = manifest.field_id(column) else {
                        continue;
                    };
                    let summaries = fts_prefix_skip(superfiles, column_id, prefix);
                    and_into(
                        &mut mask,
                        &with_routing(superfiles, term_index, routes, leaf, manifest, summaries)
                            .await?,
                    );
                }
                PruneLeaf::ScalarValueSet { column, values } => {
                    let Some(column_id) = manifest.field_id(column) else {
                        continue;
                    };
                    and_into(
                        &mut mask,
                        &scalar_value_set_skip(manifest, superfiles, column_id, values),
                    );
                }
                PruneLeaf::LowercasedValueSet { column, values } => {
                    let Some(column_id) = manifest.field_id(column) else {
                        continue;
                    };
                    lowercased_value_set_skip(manifest, superfiles, column_id, values, &mut mask);
                }
                PruneLeaf::NullCheck { column, want_null } => {
                    let Some(column_id) = manifest.field_id(column) else {
                        continue;
                    };
                    and_into(
                        &mut mask,
                        &null_check_skip(manifest, superfiles, column_id, *want_null),
                    );
                }
                // Scalar leaves handled above as one conjunction; an
                // `OR` runs below, once the rest has narrowed `mask`.
                PruneLeaf::Scalar(_) | PruneLeaf::AnyOf(_) => {}
            }
        }
        for leaf in leaves {
            if let PruneLeaf::AnyOf(branches) = leaf {
                any_of_into(
                    manifest, superfiles, term_index, routes, leaf, branches, &mut mask,
                )
                .await?;
            }
        }
        Ok(mask)
    })
}

/// Narrow `mask` to the superfiles some branch keeps. A branch sees only
/// the superfiles still in `mask` that no earlier branch kept, so the work
/// shrinks as branches match, and stops once nothing is left to decide.
/// An `OR` (`leaf`) the term index answers whole takes one lookup of every
/// branch's terms; only superfiles the index does not list go branch by branch.
async fn any_of_into(
    manifest: &ManifestSnapshot,
    superfiles: &[Arc<SuperfileEntry>],
    term_index: Option<&TermIndex>,
    routes: &RouteMemo,
    leaf: &PruneLeaf,
    branches: &[Vec<PruneLeaf>],
    mask: &mut [bool],
) -> Result<(), QueryError> {
    let mut undecided: Vec<usize> = (0..superfiles.len()).filter(|&i| mask[i]).collect();
    let mut kept = vec![false; superfiles.len()];
    // An `OR` nested in a branch may hold leaves its route leaves out.
    let only_routed = branches
        .iter()
        .flatten()
        .all(|leaf| !matches!(leaf, PruneLeaf::AnyOf(_)) && routable(leaf, manifest));
    if only_routed
        && !undecided.is_empty()
        && let Some(index) = term_index
        && let Some(routed) = routes.route(index, leaf, manifest).await?
    {
        undecided.retain(|&i| {
            let id = &superfiles[i].superfile_id;
            kept[i] = routed.contains(id);
            !index.is_indexed(id)
        });
    }
    for branch in branches {
        if undecided.is_empty() {
            break;
        }
        // Copy out the undecided superfiles only once some are decided.
        let branch_keeps = if undecided.len() == superfiles.len() {
            keep_mask(manifest, superfiles, term_index, branch, routes).await?
        } else {
            let subset: Vec<Arc<SuperfileEntry>> = undecided
                .iter()
                .map(|&i| Arc::clone(&superfiles[i]))
                .collect();
            keep_mask(manifest, &subset, term_index, branch, routes).await?
        };
        let mut still_undecided = Vec::with_capacity(undecided.len());
        for (i, keeps) in undecided.into_iter().zip(branch_keeps) {
            if keeps {
                kept[i] = true;
            } else {
                still_undecided.push(i);
            }
        }
        undecided = still_undecided;
    }
    and_into(mask, &kept);
    Ok(())
}

/// Element-wise `dst &= src`. Both slices are one bool per surviving
/// superfile, in the same order, so the index alignment holds.
fn and_into(dst: &mut [bool], src: &[bool]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d &= *s;
    }
}

#[cfg(test)]
mod tests {
    use crate::supertable::schema::FieldId;
    /// The id a test column resolves to through the table these tests
    /// open; a name the table lacks gets a stable id no entry carries.
    fn fid(name: &str) -> FieldId {
        ManifestSnapshot::empty(opts_title_fts())
            .field_id(name)
            .unwrap_or_else(|| crate::test_helpers::fid(name))
    }

    /// The guard for `name` on a table with no column under conversion:
    /// what every part-tier assertion below measures against.
    fn current_types(name: &str) -> ColumnTypeGuard {
        ColumnTypeGuard::new(&ManifestSnapshot::empty(opts_title_fts()), fid(name))
    }
    use std::{
        collections::{HashMap, HashSet},
        slice::from_ref,
        time::Duration,
    };

    use arrow_array::{ArrayRef, Float64Array, Int64Array, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use datafusion::prelude::{col, lit};
    use tempfile::TempDir;
    use tokio::{task::spawn_blocking, time::timeout};
    use uuid::Uuid;

    use super::{route_lookups, *};
    use crate::{
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{
            builder::FtsConfig, fts::reader::ColumnLengthStats, vector::layout::VectorLayout,
        },
        supertable::{
            Supertable, SupertableOptions,
            manifest::{
                FtsSummaryAgg, ManifestSnapshot, ScalarStatsAgg, StopOnDrop, SuperfileEntry,
                SuperfileUri, aggregates,
                bloom::BloomBuilder,
                disk_cache::MetadataDiskCache,
                list::{FORMAT_VERSION, Manifest, ManifestPartEntry, PartitionStrategy},
                load_part_groups,
                part::{ContentHash, PartId},
                section_gate::Gate,
                summaries::{
                    SummariesSection,
                    test_support::{
                        BudgetedCache, budgeted_cache, open_through, reading, section_bytes,
                    },
                },
            },
            query::{provider::exprs_to_value_set_leaves, skip::ScalarOp},
            reader_cache::disk::HeapBudget,
        },
        test_helpers::{
            default_disk_cache, default_tokenizer,
            fault_storage::{FaultOp, FaultStorage},
        },
    };

    fn seg_int(col: &str, min: i64, max: i64) -> Arc<SuperfileEntry> {
        let id = Uuid::new_v4();
        let mut cols: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        cols.insert(
            fid(col),
            ScalarStatsAgg::from_min_max(
                Arc::new(Int64Array::from(vec![min])),
                Arc::new(Int64Array::from(vec![max])),
            ),
        );
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: cols.into(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    fn part_from(segs: &[Arc<SuperfileEntry>], seed: u8) -> ManifestPartEntry {
        let aggs = aggregates::compute(segs, None);
        ManifestPartEntry {
            rollups: Default::default(),
            part_id: PartId(Uuid::from_bytes([seed; 16])),
            uri: format!("manifests/part-{seed:02x}.avro.zst"),
            n_superfiles: segs.len() as u64,
            size_bytes_compressed: 1,
            size_bytes_uncompressed: 1,
            content_hash: ContentHash([seed; 32]),
            routing: None,
            id_range: aggs.id_range,
            scalar_stats_agg: aggs.scalar_stats_agg,
            fts_summary_agg: aggs.fts_summary_agg,
            fts_length_totals: None,
            summaries: None,
        }
    }

    fn list_with(parts: Vec<ManifestPartEntry>) -> Manifest {
        Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: FORMAT_VERSION.into(),
            manifest_id: 1,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 64,
            },
            vector_index_storage_prefix: None,
            companions: Default::default(),
            deleted_user_ids_inline: None,
            slow_vector_state_uri: None,
            slow_vector_state_content_hash: None,
            slow_vector_state_centroids: None,
            slow_vector_state_graphs: None,
            slow_vector_state_centroid_graph: None,
            slow_vector_state_centroid_graph_last: None,
            term_index: None,
            term_index_complete: false,
            parts,
        }
    }

    fn pred(col: &str, op: ScalarOp, v: i64) -> ScalarPredicate {
        ScalarPredicate {
            column: col.to_string(),
            op,
            value: ScalarValue::Int64(Some(v)),
        }
    }

    /// The pruner loads the statistics of every column a scalar, value-set
    /// or null-check leaf tests, the branches of an `OR` included, and none
    /// of the columns only a term or prefix leaf names.
    #[test]
    fn statistics_columns_names_every_scalar_leaf_column() {
        let leaves = vec![
            PruneLeaf::Scalar(pred("a", ScalarOp::Gt, 1)),
            PruneLeaf::TermPresence {
                column: "text".into(),
                terms: vec!["x".into()],
                mode: BoolMode::And,
            },
            PruneLeaf::AnyOf(vec![
                vec![PruneLeaf::NullCheck {
                    column: "b".into(),
                    want_null: true,
                }],
                vec![
                    PruneLeaf::ScalarValueSet {
                        column: "c".into(),
                        values: vec![ScalarValue::Int64(Some(1))],
                    },
                    PruneLeaf::Prefix {
                        column: "prefixed".into(),
                        prefix: b"p".to_vec(),
                    },
                ],
            ]),
        ];
        let mut columns = Vec::new();
        statistics_columns(&leaves, &mut |column| columns.push(column));
        assert_eq!(columns, vec!["a", "b", "c"]);
    }

    #[test]
    fn scalar_keep_parts_prunes_non_overlapping_part() {
        let p0 = part_from(&[seg_int("x", 0, 10)], 0);
        let p1 = part_from(&[seg_int("x", 100, 110)], 1);
        let list = list_with(vec![p0.clone(), p1.clone()]);

        // x = 5 → only p0's [0,10] aggregate can contain it.
        assert_eq!(
            scalar_keep_parts(
                &list,
                fid("x"),
                &current_types("x"),
                &pred("x", ScalarOp::Eq, 5)
            ),
            vec![p0.part_id]
        );
        // x = 105 → only p1's [100,110].
        assert_eq!(
            scalar_keep_parts(
                &list,
                fid("x"),
                &current_types("x"),
                &pred("x", ScalarOp::Eq, 105)
            ),
            vec![p1.part_id]
        );
        // x > 50 → p0.max=10 can't; p1 kept.
        assert_eq!(
            scalar_keep_parts(
                &list,
                fid("x"),
                &current_types("x"),
                &pred("x", ScalarOp::Gt, 50)
            ),
            vec![p1.part_id]
        );
    }

    #[test]
    fn scalar_value_set_keep_parts_keeps_every_part_holding_a_listed_value() {
        let p0 = part_from(&[seg_int("x", 0, 10)], 0);
        let p1 = part_from(&[seg_int("x", 100, 110)], 1);
        let p2 = part_from(&[seg_int("x", 200, 210)], 2);
        let list = list_with(vec![p0.clone(), p1.clone(), p2.clone()]);
        let i = |n| ScalarValue::Int64(Some(n));

        // IN (5, 205) → p0 ([0,10]) and p2 ([200,210]); not p1.
        assert_eq!(
            scalar_value_set_keep_parts(&list, fid("x"), &current_types("x"), &[i(5), i(205)]),
            vec![p0.part_id, p2.part_id]
        );
        // IN (50) → in no part's range.
        assert!(
            scalar_value_set_keep_parts(&list, fid("x"), &current_types("x"), &[i(50)]).is_empty()
        );
        // Unknown column → conservative keep-all.
        assert_eq!(
            scalar_value_set_keep_parts(&list, fid("missing"), &current_types("missing"), &[i(5)]),
            vec![p0.part_id, p1.part_id, p2.part_id]
        );
    }

    #[test]
    fn or_of_equalities_prunes_at_both_tiers() {
        // `x = 5 OR x = 205` lowers to the same ScalarValueSet the IN path
        // builds; measure the drop each tier makes for that leaf.
        let s = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)]));
        let expr = col("x").eq(lit(5_i64)).or(col("x").eq(lit(205_i64)));
        let leaves =
            exprs_to_value_set_leaves(&[expr], &s, &HashSet::new(), &|_| Some(default_tokenizer()));
        let (column, values) = match leaves.as_slice() {
            [PruneLeaf::ScalarValueSet { column, values }] => (column.as_str(), values.clone()),
            _ => panic!("expected one ScalarValueSet leaf from the OR"),
        };

        // Tier A — part aggregates: 3 parts → 2; p1's [100,110] holds
        // neither value, so the part-level prune drops it.
        let p0 = part_from(&[seg_int("x", 0, 10)], 0);
        let p1 = part_from(&[seg_int("x", 100, 110)], 1);
        let p2 = part_from(&[seg_int("x", 200, 210)], 2);
        let list = list_with(vec![p0.clone(), p1, p2.clone()]);
        assert_eq!(
            scalar_value_set_keep_parts(&list, fid(column), &current_types(column), &values),
            vec![p0.part_id, p2.part_id],
            "part tier prunes 1 of 3"
        );

        // Tier B — per-superfile stats: within a surviving part, 2
        // superfiles → 1; [50,60] holds neither value, dropped here.
        let segs = vec![seg_int("x", 0, 10), seg_int("x", 50, 60)];
        assert_eq!(
            scalar_value_set_skip(
                &ManifestSnapshot::empty(opts_title_fts()),
                &segs,
                fid(column),
                &values,
            ),
            vec![true, false],
            "superfile tier prunes 1 of 2"
        );
    }

    /// `title = v` as a one-leaf branch.
    fn title_eq(v: &str) -> Vec<PruneLeaf> {
        vec![PruneLeaf::Scalar(ScalarPredicate {
            column: "title".into(),
            op: ScalarOp::Eq,
            value: ScalarValue::Utf8(Some(v.into())),
        })]
    }

    #[test]
    fn any_of_keeps_the_parts_some_branch_keeps() {
        // `title = 'b' OR title = 'y'`: p0 can hold 'b', p2 can hold 'y',
        // p1 neither.
        let p0 = part_from(&[seg("a", "c", &["b"])], 0);
        let p1 = part_from(&[seg("m", "p", &["n"])], 1);
        let p2 = part_from(&[seg("x", "z", &["y"])], 2);
        let list = list_with(vec![p0.clone(), p1, p2.clone()]);
        let manifest = ManifestSnapshot::empty(opts_title_fts());
        let kept: HashSet<PartId> = PruneLeaf::any_of(vec![title_eq("b"), title_eq("y")])
            .expect("two non-empty branches")
            .keep_parts(&list, &manifest)
            .expect("both branches constrain parts")
            .into_iter()
            .collect();
        assert_eq!(kept, HashSet::from([p0.part_id, p2.part_id]));
    }

    #[test]
    fn any_of_never_builds_an_or_that_drops_everything() {
        // An `OR` with no branches, or with a branch that has no leaf, could
        // match anywhere: it must constrain nothing, not keep nothing.
        assert!(PruneLeaf::any_of(Vec::new()).is_none());
        assert!(PruneLeaf::any_of(vec![title_eq("b"), Vec::new()]).is_none());
    }

    #[test]
    fn any_of_puts_branches_that_need_no_term_index_first() {
        // A min/max branch that keeps everything then ends the walk before
        // the term branch reads the index.
        let has_y = vec![PruneLeaf::TermPresence {
            column: "title".into(),
            terms: vec!["y".into()],
            mode: BoolMode::And,
        }];
        let Some(PruneLeaf::AnyOf(branches)) = PruneLeaf::any_of(vec![has_y, title_eq("b")]) else {
            panic!("two non-empty branches make an AnyOf");
        };
        assert!(matches!(branches[0].as_slice(), [PruneLeaf::Scalar(_)]));
        assert!(matches!(
            branches[1].as_slice(),
            [PruneLeaf::TermPresence { .. }]
        ));
    }

    #[tokio::test]
    async fn any_of_keeps_the_superfiles_some_branch_keeps() {
        // One branch by min/max, one by term bloom: `a` holds 'b' by
        // range, `c` holds 'y' by bloom, `b` holds neither.
        let a = seg("a", "c", &["b"]);
        let b = seg("m", "p", &["n"]);
        let c = seg("m", "z", &["y"]);
        let manifest =
            ManifestSnapshot::empty(opts_title_fts()).with_appended(vec![a.clone(), b, c.clone()]);
        let has_y = vec![PruneLeaf::TermPresence {
            column: "title".into(),
            terms: vec!["y".into()],
            mode: BoolMode::And,
        }];
        let kept: Vec<_> = select_superfiles(
            &manifest,
            &PruneLeaf::any_of(vec![title_eq("b"), has_y])
                .into_iter()
                .collect::<Vec<_>>(),
        )
        .await
        .expect("select")
        .iter()
        .map(|e| e.superfile_id)
        .collect();
        assert_eq!(kept, vec![a.superfile_id, c.superfile_id]);
    }

    #[test]
    fn scalar_keep_parts_keeps_on_missing_column_aggregate() {
        // No aggregate for the queried column → conservative keep.
        let p0 = part_from(&[seg_int("x", 0, 10)], 0);
        let list = list_with(vec![p0.clone()]);
        assert_eq!(
            scalar_keep_parts(
                &list,
                fid("other"),
                &current_types("other"),
                &pred("other", ScalarOp::Eq, 5),
            ),
            vec![p0.part_id]
        );
    }

    // ---- FTS prunes where plain min/max (DataFusion) cannot --------

    fn opts_title_fts() -> Arc<SupertableOptions> {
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

    /// A single superfile whose `title` column carries both the scalar
    /// min/max (what a plain Parquet reader exposes) and an FTS term
    /// bloom + range (what infino adds). Each title is treated as one
    /// token, so the bloom is exact membership over the title values.
    fn seg_title(titles: &[&str]) -> Arc<SuperfileEntry> {
        let mut sorted = titles.to_vec();
        sorted.sort();
        let (mn, mx) = (sorted[0], sorted[sorted.len() - 1]);

        let mut cols: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        cols.insert(
            fid("title"),
            ScalarStatsAgg::from_min_max(
                Arc::new(LargeStringArray::from(vec![mn])),
                Arc::new(LargeStringArray::from(vec![mx])),
            ),
        );

        let mut bb = BloomBuilder::new();
        for t in titles {
            bb.insert(t.as_bytes());
        }
        let mut fts = HashMap::new();
        fts.insert(
            fid("title"),
            FtsSummaryAgg::new_with_params(
                Some(bb.finish()),
                titles.len() as u32,
                (mn.as_bytes().to_vec(), mx.as_bytes().to_vec()),
                ColumnLengthStats::default(),
                None,
            ),
        );

        let id = Uuid::new_v4();
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: titles.len() as u64,
            id_min: 0,
            id_max: 0,
            scalar_stats: cols.into(),
            fts_summary: fts,
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    #[tokio::test]
    async fn fts_bloom_prunes_superfile_that_scalar_minmax_cannot() {
        // Pathology: a superfile whose title values straddle the queried
        // value lexicographically, so the scalar [min,max] (the only
        // signal a plain Parquet+DataFusion scan has) can't rule it out
        // — yet the superfile provably does not contain the value.
        //
        // Superfile A: {apple, zebra} → range ["apple","zebra"] spans
        //   "mango", so scalar min/max keeps it; its term bloom lacks
        //   "mango".
        // Superfile B: {kiwi, mango} → actually contains "mango".
        let a = seg_title(&["apple", "zebra"]);
        let b = seg_title(&["kiwi", "mango"]);
        let manifest =
            ManifestSnapshot::empty(opts_title_fts()).with_appended(vec![a.clone(), b.clone()]);

        let scalar_leaf = PruneLeaf::Scalar(ScalarPredicate {
            column: "title".into(),
            op: ScalarOp::Eq,
            value: ScalarValue::Utf8(Some("mango".into())),
        });
        let term_leaf = PruneLeaf::TermPresence {
            column: "title".into(),
            terms: vec!["mango".into()],
            mode: BoolMode::And,
        };

        // DataFusion-equivalent: scalar min/max only. "mango" is within
        // both superfiles' lexicographic ranges, so neither is pruned.
        let scalar_only = select_superfiles(&manifest, from_ref(&scalar_leaf))
            .await
            .expect("select");
        assert_eq!(
            scalar_only.len(),
            2,
            "scalar min/max alone cannot prune either superfile"
        );

        // infino's term bloom proves "mango" absent from superfile A and
        // prunes it; only the superfile that can actually match remains.
        let with_fts = select_superfiles(&manifest, &[scalar_leaf, term_leaf])
            .await
            .expect("select");
        let kept: Vec<_> = with_fts.iter().map(|e| e.superfile_id).collect();
        assert_eq!(
            kept,
            vec![b.superfile_id],
            "FTS bloom prunes the superfile plain min/max could not, keeping only the real match"
        );
    }

    // ---- Unified-substrate coverage across leaf modes -------------
    //
    // These drive `select_superfiles` (the path SQL + FTS share) on a
    // flat (no-list) manifest, so they exercise the superfile tier + the
    // AND-combination of leaves. Part-tier behavior is covered directly
    // by the `scalar_keep_parts` tests above and the `list_prune` suite.

    /// Superfile carrying both a scalar min/max (what a plain Parquet
    /// reader exposes) and an FTS term bloom + range (what infino adds)
    /// for the `title` column. `bloom_tokens` are inserted as exact
    /// terms; the term range is their lex span.
    fn seg(scalar_min: &str, scalar_max: &str, bloom_tokens: &[&str]) -> Arc<SuperfileEntry> {
        let mut cols: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        cols.insert(
            fid("title"),
            ScalarStatsAgg::from_min_max(
                Arc::new(LargeStringArray::from(vec![scalar_min])),
                Arc::new(LargeStringArray::from(vec![scalar_max])),
            ),
        );
        let mut bb = BloomBuilder::new();
        for t in bloom_tokens {
            bb.insert(t.as_bytes());
        }
        let term_range = if bloom_tokens.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut sorted = bloom_tokens.to_vec();
            sorted.sort();
            (
                sorted[0].as_bytes().to_vec(),
                sorted[sorted.len() - 1].as_bytes().to_vec(),
            )
        };
        let mut fts = HashMap::new();
        fts.insert(
            fid("title"),
            FtsSummaryAgg::new_with_params(
                Some(bb.finish()),
                bloom_tokens.len() as u32,
                term_range,
                ColumnLengthStats::default(),
                None,
            ),
        );
        let id = Uuid::new_v4();
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: bloom_tokens.len().max(1) as u64,
            id_min: 0,
            id_max: 0,
            scalar_stats: cols.into(),
            fts_summary: fts,
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    fn manifest(segs: Vec<Arc<SuperfileEntry>>) -> ManifestSnapshot {
        ManifestSnapshot::empty(opts_title_fts()).with_appended(segs)
    }

    async fn ids(m: &ManifestSnapshot, leaves: &[PruneLeaf]) -> Vec<Uuid> {
        select_superfiles(m, leaves)
            .await
            .expect("select")
            .iter()
            .map(|e| e.superfile_id)
            .collect()
    }

    fn scalar(col: &str, op: ScalarOp, v: &str) -> PruneLeaf {
        PruneLeaf::Scalar(ScalarPredicate {
            column: col.into(),
            op,
            value: ScalarValue::Utf8(Some(v.into())),
        })
    }
    fn eq(col: &str, v: &str) -> PruneLeaf {
        scalar(col, ScalarOp::Eq, v)
    }
    fn term(col: &str, terms: &[&str], mode: BoolMode) -> PruneLeaf {
        PruneLeaf::TermPresence {
            column: col.into(),
            terms: terms.iter().map(|s| s.to_string()).collect(),
            mode,
        }
    }
    fn pfx(col: &str, p: &str) -> PruneLeaf {
        PruneLeaf::Prefix {
            column: col.into(),
            prefix: p.as_bytes().to_vec(),
        }
    }

    // --- "Better than DataFusion": the FTS index prunes where the
    //     scalar min/max a plain Parquet scan relies on cannot.

    #[tokio::test]
    async fn multi_token_equality_prunes_when_any_token_absent() {
        // `title = 'rust async'`: the literal tokenizes to {rust,async}.
        // Superfile has 'rust' but not 'async', and its lex range spans
        // the literal — so min/max keeps it, the AND-bloom prunes it.
        let a = seg("a", "z", &["rust", "tokio"]);
        let m = manifest(vec![a.clone()]);
        assert_eq!(
            ids(&m, &[eq("title", "rust async")]).await,
            vec![a.superfile_id]
        );
        assert!(
            ids(
                &m,
                &[
                    eq("title", "rust async"),
                    term("title", &["rust", "async"], BoolMode::And),
                ],
            )
            .await
            .is_empty(),
            "AND-bloom prunes a superfile missing one of the literal's tokens"
        );
    }

    #[tokio::test]
    async fn bloom_keeps_only_the_token_holder_across_many_wide_superfiles() {
        // Four superfiles whose scalar ranges all span "mango", plus the
        // one superfile that holds it. Plain min/max prunes none; the
        // bloom isolates the single holder.
        let s1 = seg("a", "z", &["alpha", "omega"]);
        let s2 = seg("a", "z", &["beta", "gamma"]);
        let hit = seg("a", "z", &["mango", "kiwi"]);
        let s3 = seg("a", "z", &["delta", "sigma"]);
        let m = manifest(vec![s1, s2, hit.clone(), s3]);
        assert_eq!(
            ids(&m, &[eq("title", "mango")]).await.len(),
            4,
            "min/max cannot prune any wide-range superfile"
        );
        assert_eq!(
            ids(
                &m,
                &[
                    eq("title", "mango"),
                    term("title", &["mango"], BoolMode::And)
                ],
            )
            .await,
            vec![hit.superfile_id],
            "bloom keeps exactly the superfile that holds the token"
        );
    }

    #[tokio::test]
    async fn prefix_leaf_prunes_by_term_range() {
        // Prefix mode (the bm25_search_prefix path) routes through the
        // same substrate: a non-overlapping term range is pruned.
        let outside = seg("a", "z", &["apple", "banana"]);
        let inside = seg("a", "z", &["rustic", "rusty"]);
        let m = manifest(vec![outside, inside.clone()]);
        assert_eq!(
            ids(&m, &[pfx("title", "rust")]).await,
            vec![inside.superfile_id]
        );
    }

    // --- Substrate correctness across the remaining leaf modes.

    #[tokio::test]
    async fn term_presence_or_keeps_any_match() {
        let a = seg("a", "z", &["alpha", "beta"]);
        let b = seg("a", "z", &["gamma", "delta"]);
        let m = manifest(vec![a.clone(), b]);
        assert_eq!(
            ids(&m, &[term("title", &["alpha", "missing"], BoolMode::Or)]).await,
            vec![a.superfile_id],
            "OR keeps a superfile with any matching term, prunes one with none"
        );
    }

    #[tokio::test]
    async fn scalar_conjunction_prunes_outside_range() {
        // Two scalar leaves AND together — parity with DataFusion's
        // min/max, but verifies the substrate combines leaves correctly.
        let lo = seg("a", "c", &[]);
        let mid = seg("m", "o", &[]);
        let hi = seg("x", "z", &[]);
        let m = manifest(vec![lo, mid.clone(), hi]);
        assert_eq!(
            ids(
                &m,
                &[
                    scalar("title", ScalarOp::GtEq, "m"),
                    scalar("title", ScalarOp::LtEq, "p"),
                ],
            )
            .await,
            vec![mid.superfile_id]
        );
    }

    #[tokio::test]
    async fn empty_predicate_keeps_all_superfiles() {
        let m = manifest(vec![seg("a", "b", &[]), seg("c", "d", &[])]);
        assert_eq!(ids(&m, &[]).await.len(), 2, "no leaves → full scan");
    }

    // --- Conservativeness: never a false prune.

    #[tokio::test]
    async fn unknown_column_leaves_never_prune() {
        let a = seg("a", "z", &["x"]);
        let m = manifest(vec![a.clone()]);
        assert_eq!(
            ids(&m, &[eq("missing", "v")]).await,
            vec![a.superfile_id],
            "scalar on a column with no stats keeps the superfile"
        );
        assert_eq!(
            ids(&m, &[term("missing", &["v"], BoolMode::And)]).await,
            vec![a.superfile_id],
            "term presence on a column with no FTS summary keeps the superfile"
        );
    }

    #[tokio::test]
    async fn superfile_holding_all_tokens_is_never_dropped() {
        let a = seg("a", "z", &["rust", "async", "tokio"]);
        let m = manifest(vec![a.clone()]);
        assert_eq!(
            ids(
                &m,
                &[
                    eq("title", "rust async"),
                    term("title", &["rust", "async"], BoolMode::And),
                ],
            )
            .await,
            vec![a.superfile_id],
            "a superfile whose terms cover the literal is always kept"
        );
    }

    // ---- The streaming prune keeps what the whole-table prune keeps ----

    /// Superfiles per summaries section: several sections per table, as several parts give.
    const SUPERFILES_PER_SECTION: usize = 3;
    /// Superfiles in each equivalence table.
    const EQUIVALENCE_SUPERFILES: usize = 12;
    /// A chunk cap below any section's groups: the streaming prune tests each section alone.
    const ONE_SECTION_CHUNKS: usize = 1;
    /// The fewest chunks a test's streaming prune must cut its table into, so it really streams.
    const MIN_CHUNKS: usize = 3;

    /// A table of an integer, a float and a text column, and a text column with a full-text index.
    fn opts_mixed() -> Arc<SupertableOptions> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, true),
            Field::new("x", DataType::Float64, true),
            Field::new("s", DataType::LargeUtf8, true),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let _tk = default_tokenizer();
        Arc::new(
            SupertableOptions::new(schema, vec![FtsConfig::new("title")], vec![]).expect("opts"),
        )
    }

    /// The id `name` resolves to on the mixed table.
    fn mixed_fid(name: &str) -> FieldId {
        ManifestSnapshot::empty(opts_mixed())
            .field_id(name)
            .expect("a mixed-table column")
    }

    /// One superfile's columns, each `None` row a null. A column with no rows at all is left out.
    struct MixedRows {
        n: Vec<Option<i64>>,
        x: Vec<Option<f64>>,
        s: Vec<Option<&'static str>>,
        title: Vec<&'static str>,
    }

    /// A superfile whose statistics are built from `rows` as the writer builds them, with a title
    /// bloom over its titles.
    fn seg_mixed(rows: MixedRows) -> Arc<SuperfileEntry> {
        let mut cols: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        let mut add = |name: &str, array: ArrayRef| {
            if !array.is_empty()
                && let Some(stats) = ScalarStatsAgg::from_column(&array)
            {
                cols.insert(mixed_fid(name), stats);
            }
        };
        add("n", Arc::new(Int64Array::from(rows.n.clone())));
        add("x", Arc::new(Float64Array::from(rows.x.clone())));
        add("s", Arc::new(LargeStringArray::from(rows.s.clone())));
        add(
            "title",
            Arc::new(LargeStringArray::from(rows.title.clone())),
        );
        let mut bloom = BloomBuilder::new();
        for title in &rows.title {
            bloom.insert(title.as_bytes());
        }
        let mut sorted = rows.title.clone();
        sorted.sort_unstable();
        let range = match (sorted.first(), sorted.last()) {
            (Some(first), Some(last)) => (first.as_bytes().to_vec(), last.as_bytes().to_vec()),
            _ => (Vec::new(), Vec::new()),
        };
        let mut fts = HashMap::new();
        fts.insert(
            mixed_fid("title"),
            FtsSummaryAgg::new_with_params(
                Some(bloom.finish()),
                rows.title.len() as u32,
                range,
                ColumnLengthStats::default(),
                None,
            ),
        );
        let id = Uuid::new_v4();
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: rows.title.len().max(1) as u64,
            id_min: 0,
            id_max: 0,
            scalar_stats: cols.into(),
            fts_summary: fts,
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// The equivalence table's superfiles: disjoint and overlapping integer ranges, floats with
    /// negatives, text, columns mostly null or all null in some superfiles, and one title each from
    /// a small set, so each leaf below keeps some superfiles and drops others.
    fn mixed_superfiles() -> Vec<Arc<SuperfileEntry>> {
        const TITLES: [&str; 4] = ["rust", "async", "parquet", "bloom"];
        const TEXT: [&str; 5] = ["apple", "banana", "cherry", "date", "elder"];
        (0..EQUIVALENCE_SUPERFILES)
            .map(|i| {
                let base = (i as i64) * 10;
                let mostly_null = i % 4 == 1;
                let all_null = i % 6 == 5;
                seg_mixed(MixedRows {
                    n: if all_null {
                        vec![None, None]
                    } else if mostly_null {
                        vec![None, None, None, Some(base)]
                    } else {
                        vec![Some(base), Some(base + 15)]
                    },
                    x: if all_null {
                        vec![None]
                    } else {
                        vec![Some(base as f64 / 4.0 - 10.0), Some(base as f64 / 4.0)]
                    },
                    s: if mostly_null {
                        vec![None, Some(TEXT[i % TEXT.len()])]
                    } else {
                        vec![Some(TEXT[i % TEXT.len()]), Some(TEXT[(i + 2) % TEXT.len()])]
                    },
                    title: vec![TITLES[i % TITLES.len()], TITLES[(i * 3 + 1) % TITLES.len()]],
                })
            })
            .collect()
    }

    /// `entries` read from summaries sections of [`SUPERFILES_PER_SECTION`] superfiles each, as a
    /// table of several parts reads them: parsed whole when `cache` is `None`, otherwise opened from
    /// `cache`, which charges their decoded groups to its table cache's budget. Each superfile keeps
    /// its full-text summary.
    async fn in_sections(
        entries: &[Arc<SuperfileEntry>],
        cache: Option<&Arc<MetadataDiskCache>>,
    ) -> Vec<Arc<SuperfileEntry>> {
        let mut read = Vec::new();
        for chunk in entries.chunks(SUPERFILES_PER_SECTION) {
            let bytes = section_bytes(chunk);
            let section = match cache {
                None => SummariesSection::parse(Bytes::from(bytes)).expect("parse"),
                Some(cache) => open_through(cache, &bytes).await,
            };
            read.extend(reading(chunk, &Arc::new(section)));
        }
        read
    }

    /// The superfiles the whole-table prune keeps: every statistic the leaves test loaded for the
    /// whole table at once, then one mask over all of it. The streaming prune must keep exactly these.
    async fn whole_table_survivors(manifest: &ManifestSnapshot, leaves: &[PruneLeaf]) -> Vec<Uuid> {
        try_whole_table_survivors(manifest, leaves)
            .await
            .expect("the whole-table prune")
    }

    /// [`whole_table_survivors`], or the error the whole-table prune meets.
    async fn try_whole_table_survivors(
        manifest: &ManifestSnapshot,
        leaves: &[PruneLeaf],
    ) -> Result<Vec<Uuid>, QueryError> {
        let superfiles = manifest
            .get_pruned_superfiles(leaves)
            .await
            .map_err(QueryError::ManifestLoad)?;
        let columns = filter_columns(manifest, leaves);
        let _held = load_part_groups(&superfiles, &columns, &StopOnDrop::default()).await;
        let term_index = manifest.term_index().await?;
        let mask = keep_mask(
            manifest,
            &superfiles,
            term_index.as_deref(),
            leaves,
            &RouteMemo::default(),
        )
        .await?;
        Ok(survivors(&superfiles, mask))
    }

    /// The streaming prune's survivors with chunks of at most `chunk_bytes` of groups, as
    /// [`select_superfiles`] runs it with [`PRUNE_CHUNK_GROUP_BYTES`].
    async fn streamed_survivors(
        manifest: &ManifestSnapshot,
        leaves: &[PruneLeaf],
        chunk_bytes: usize,
    ) -> Result<Vec<Uuid>, QueryError> {
        let superfiles = manifest
            .get_pruned_superfiles(leaves)
            .await
            .map_err(QueryError::ManifestLoad)?;
        let columns = filter_columns(manifest, leaves);
        let term_index = manifest.term_index().await?;
        let mask = streamed_keep_mask_within(
            manifest,
            &superfiles,
            term_index.as_deref(),
            leaves,
            &columns,
            chunk_bytes,
            STREAMED_TASKS,
        )
        .await?;
        Ok(survivors(&superfiles, mask))
    }

    /// The ids of the columns whose statistics `leaves` test, as the prune collects them.
    fn filter_columns(manifest: &ManifestSnapshot, leaves: &[PruneLeaf]) -> Vec<FieldId> {
        let mut columns: Vec<FieldId> = Vec::new();
        statistics_columns(leaves, &mut |column| {
            if let Some(id) = manifest.field_id(column) {
                columns.push(id);
            }
        });
        columns.sort_unstable();
        columns.dedup();
        columns
    }

    /// The ids of the superfiles `mask` keeps.
    fn survivors(superfiles: &[Arc<SuperfileEntry>], mask: Vec<bool>) -> Vec<Uuid> {
        superfiles
            .iter()
            .zip(mask)
            .filter_map(|(entry, keep)| keep.then_some(entry.superfile_id))
            .collect()
    }

    /// The runs the streaming prune reads at once in these tests: fixed, so
    /// how a table is cut does not depend on the machine's cores.
    const STREAMED_TASKS: usize = 2;
    /// The memory limit of the line-crossing prune test, in the table's statistics bytes.
    const LINE_TEST_LIMIT_SECTIONS: u64 = 4;

    /// How many chunks the streaming prune cuts `manifest`'s superfiles into for `leaves`, cut by
    /// `chunk_bytes` alone.
    async fn chunks_for(
        manifest: &ManifestSnapshot,
        leaves: &[PruneLeaf],
        chunk_bytes: usize,
    ) -> usize {
        let superfiles = manifest
            .get_pruned_superfiles(leaves)
            .await
            .expect("tier A");
        let columns = filter_columns(manifest, leaves);
        let unread = unkept_sections(&superfiles, &columns);
        section_chunks(&superfiles, &columns, &unread, chunk_bytes, 1).len()
    }

    fn int(column: &str, op: ScalarOp, value: i64) -> PruneLeaf {
        PruneLeaf::Scalar(ScalarPredicate {
            column: column.into(),
            op,
            value: ScalarValue::Int64(Some(value)),
        })
    }

    fn float(column: &str, op: ScalarOp, value: f64) -> PruneLeaf {
        PruneLeaf::Scalar(ScalarPredicate {
            column: column.into(),
            op,
            value: ScalarValue::Float64(Some(value)),
        })
    }

    fn text(column: &str, op: ScalarOp, value: &str) -> PruneLeaf {
        PruneLeaf::Scalar(ScalarPredicate {
            column: column.into(),
            op,
            value: ScalarValue::Utf8(Some(value.into())),
        })
    }

    fn null_check(column: &str, want_null: bool) -> PruneLeaf {
        PruneLeaf::NullCheck {
            column: column.into(),
            want_null,
        }
    }

    /// Each predicate the equivalence tables are pruned by, named for the failure message: every
    /// column type, null-heavy and all-null columns, value sets, an `OR`, a bloom-only term, and
    /// predicates that keep nothing and everything.
    fn equivalence_predicates() -> Vec<(&'static str, Vec<PruneLeaf>)> {
        vec![
            ("int equal", vec![int("n", ScalarOp::Eq, 40)]),
            ("int below", vec![int("n", ScalarOp::Lt, 25)]),
            ("int above", vec![int("n", ScalarOp::GtEq, 90)]),
            ("float below zero", vec![float("x", ScalarOp::Lt, -5.0)]),
            ("float above", vec![float("x", ScalarOp::Gt, 20.0)]),
            ("text equal", vec![text("s", ScalarOp::Eq, "cherry")]),
            ("text above", vec![text("s", ScalarOp::Gt, "date")]),
            ("is null", vec![null_check("n", true)]),
            ("is not null", vec![null_check("n", false)]),
            ("float is not null", vec![null_check("x", false)]),
            (
                "value set",
                vec![PruneLeaf::ScalarValueSet {
                    column: "n".into(),
                    values: vec![ScalarValue::Int64(Some(5)), ScalarValue::Int64(Some(70))],
                }],
            ),
            (
                "conjunction across types",
                vec![
                    int("n", ScalarOp::GtEq, 20),
                    float("x", ScalarOp::Lt, 10.0),
                    null_check("s", false),
                ],
            ),
            (
                "or",
                PruneLeaf::any_of(vec![
                    vec![int("n", ScalarOp::Lt, 10)],
                    vec![text("s", ScalarOp::Eq, "elder")],
                ])
                .into_iter()
                .collect(),
            ),
            (
                "bloom only",
                vec![term("title", &["parquet"], BoolMode::And)],
            ),
            (
                "bloom and statistics",
                vec![
                    term("title", &["rust"], BoolMode::And),
                    int("n", ScalarOp::Lt, 60),
                ],
            ),
            ("keeps nothing", vec![int("n", ScalarOp::Gt, 1_000_000)]),
            ("keeps everything", vec![]),
            ("unknown column", vec![int("missing", ScalarOp::Eq, 1)]),
        ]
    }

    /// The mixed table's `plain` superfiles in sections read cold through a metadata cache whose
    /// budget reads the process as `memory`, with the cache.
    async fn cold_mixed(
        plain: &[Arc<SuperfileEntry>],
        memory: Memory,
    ) -> (ManifestSnapshot, BudgetedCache) {
        let cache = budgeted_cache(cold_budget(memory));
        let entries = in_sections(plain, Some(&cache.cache)).await;
        let manifest = ManifestSnapshot::empty(opts_mixed()).with_appended(entries);
        (manifest, cache)
    }

    /// Over `plain` read cold, with memory to spare and past the group line, the streaming prune,
    /// with a section a run and as the query runs it, keeps what the whole-table prune keeps for
    /// every equivalence predicate: each on sections nothing has read yet, so it streams rather
    /// than taking the path for groups decoded already. Whether some predicate kept a superfile,
    /// and whether some dropped one.
    async fn assert_streaming_matches_whole_table(
        plain: &[Arc<SuperfileEntry>],
        how: &str,
    ) -> (bool, bool) {
        let (mut kept_some, mut dropped_some) = (false, false);
        for memory in [Memory::Spare, Memory::PastTheLine] {
            for (name, leaves) in equivalence_predicates() {
                let how = format!("{how}, {memory:?}: {name}");
                let (chunked_on, _chunked_cache) = cold_mixed(plain, memory).await;
                assert_cold(&chunked_on, &how).await;
                let chunked = streamed_survivors(&chunked_on, &leaves, ONE_SECTION_CHUNKS)
                    .await
                    .expect("the streaming prune");
                let (selected_on, _selected_cache) = cold_mixed(plain, memory).await;
                assert_cold(&selected_on, &how).await;
                let selected = ids(&selected_on, &leaves).await;
                let expected = whole_table_survivors(&chunked_on, &leaves).await;
                assert_eq!(chunked, expected, "{how}, a section a run");
                assert_eq!(selected, expected, "{how}");
                kept_some |= !expected.is_empty();
                dropped_some |= expected.len() < plain.len();
            }
        }
        (kept_some, dropped_some)
    }

    /// Over the mixed table read cold, the streaming prune keeps what the whole-table prune keeps.
    #[tokio::test]
    async fn the_streaming_prune_keeps_what_the_whole_table_prune_keeps() {
        let (kept_some, dropped_some) =
            assert_streaming_matches_whole_table(&mixed_superfiles(), "the mixed table").await;
        assert!(
            kept_some && dropped_some,
            "the predicates exercise both ways"
        );
    }

    /// Every column of the mixed table.
    fn mixed_columns() -> Vec<FieldId> {
        let mut columns: Vec<FieldId> = ["n", "x", "s", "title"].map(mixed_fid).into();
        columns.sort_unstable();
        columns
    }

    /// The bytes of every group of `columns` across `entries`' sections, and the most one section
    /// holds.
    fn group_bytes(entries: &[Arc<SuperfileEntry>], columns: &[FieldId]) -> (u64, u64) {
        let mut seen: Vec<*const SummariesSection> = Vec::new();
        let (mut every, mut most) = (0, 0);
        for entry in entries {
            if let ScalarStats::Section { section, .. } = &entry.scalar_stats
                && !seen.contains(&Arc::as_ptr(section))
            {
                seen.push(Arc::as_ptr(section));
                let bytes = section.group_bytes_of(columns) as u64;
                every += bytes;
                most = most.max(bytes);
            }
        }
        (every, most)
    }

    /// Past the group line, the streaming prune reads one run of sections at a time and keeps
    /// none of the groups it reads, so it never holds more than one run's groups decoded, and it
    /// keeps what the whole-table prune keeps.
    #[tokio::test(flavor = "multi_thread")]
    async fn past_the_group_line_the_streaming_prune_reads_a_run_at_a_time_and_keeps_nothing() {
        let plain = mixed_superfiles();
        let probe = in_sections(&plain, None).await;
        let (every, most) = group_bytes(&probe, &mixed_columns());
        let budget = HeapBudget::with_budget(Some(every));
        budget.set_past_group_line(true);
        let cache = budgeted_cache(budget);
        let entries = in_sections(&plain, Some(&cache.cache)).await;
        let manifest = ManifestSnapshot::empty(opts_mixed()).with_appended(entries);
        let leaves = vec![
            int("n", ScalarOp::GtEq, 0),
            float("x", ScalarOp::GtEq, -100.0),
            null_check("s", false),
            term("title", &["rust"], BoolMode::Or),
        ];
        // Runs of at most one section's groups, so no run reads more than the busiest section.
        let chunk_bytes = usize::try_from(most).expect("a section's bytes fit");
        assert!(chunks_for(&manifest, &leaves, chunk_bytes).await >= MIN_CHUNKS);

        budget.reset_peak_decoded_bytes();
        let streamed = streamed_survivors(&manifest, &leaves, chunk_bytes)
            .await
            .expect("the streaming prune");
        let peak = budget.peak_decoded_bytes();
        assert!(peak > 0, "the prune decoded the groups");
        assert!(peak <= most, "peak {peak} over one run of at most {most}");
        for section in sections_of(&manifest).await {
            assert_eq!(section.kept_groups(), 0);
            assert_eq!(section.held_groups(), 0);
        }
        assert_eq!(streamed, whole_table_survivors(&manifest, &leaves).await);
    }

    /// Runs that all start under the group line cannot carry the process past it together: with
    /// one run's memory above the line and a task for every run, the prune holds the groups kept
    /// before the line and one run more, never every run at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn many_runs_hold_no_more_than_the_read_share_across_the_group_line() {
        let plain = mixed_superfiles();
        let probe = in_sections(&plain, None).await;
        let (every, most) = group_bytes(&probe, &mixed_columns());
        // A budget of one run, so one run's memory above the line, and the line one run above
        // what the process holds besides the groups it keeps.
        let budget = HeapBudget::with_budget(Some(most));
        let limit = every * LINE_TEST_LIMIT_SECTIONS;
        let line = limit - most;
        budget.set_memory_reading(limit, line - most);
        let cache = budgeted_cache(budget);
        let entries = in_sections(&plain, Some(&cache.cache)).await;
        let manifest = ManifestSnapshot::empty(opts_mixed()).with_appended(entries);
        let leaves = vec![
            int("n", ScalarOp::GtEq, 0),
            float("x", ScalarOp::GtEq, -100.0),
            null_check("s", false),
        ];
        let chunk_bytes = usize::try_from(most).expect("a section's bytes fit");
        let runs = chunks_for(&manifest, &leaves, chunk_bytes).await;
        assert!(runs >= MIN_CHUNKS, "{runs} runs");

        budget.reset_peak_decoded_bytes();
        let superfiles = manifest
            .get_pruned_superfiles(&leaves)
            .await
            .expect("superfiles");
        let columns = filter_columns(&manifest, &leaves);
        streamed_keep_mask_within(
            &manifest,
            &superfiles,
            None,
            &leaves,
            &columns,
            chunk_bytes,
            runs,
        )
        .await
        .expect("the streaming prune");
        let peak = budget.peak_decoded_bytes();
        assert!(peak > 0, "the prune decoded the groups");
        assert!(
            peak <= 2 * most,
            "peak {peak} over the kept run and one more of at most {most}"
        );
    }

    /// An empty table, and a table of one section: the edges of a per-section walk.
    #[tokio::test]
    async fn the_streaming_prune_matches_on_an_empty_table_and_one_section() {
        let empty = ManifestSnapshot::empty(opts_mixed());
        for (name, leaves) in equivalence_predicates() {
            assert!(ids(&empty, &leaves).await.is_empty(), "empty: {name}");
        }
        let one: Vec<_> = mixed_superfiles()
            .into_iter()
            .take(SUPERFILES_PER_SECTION)
            .collect();
        assert_streaming_matches_whole_table(&one, "one section").await;
    }

    // ---- The streaming prune routes through a term index as the whole-table prune does ----

    /// Commits to the indexed table, each one superfile in a part of its own.
    const INDEXED_COMMITS: usize = 12;
    /// Words the indexed table's titles are drawn from, one per title.
    const INDEXED_TITLES: [&str; 4] = ["rust", "async", "parquet", "bloom"];
    /// The term-index objects a route reads (not its root): failing them fails a route.
    const TERM_INDEX_READS: [&str; 2] = ["term-index/slice-", "term-index/tier-"];

    /// How long a load stopped inside a section's decode goes on holding it: long enough that a
    /// prune returning before the load does is seen holding its groups.
    const STOPPED_DECODE: Duration = Duration::from_secs(1);

    /// How long a streamed prune the tests park may take before the test gives up on it.
    const PRUNE_LIMIT: Duration = Duration::from_secs(60);

    /// A table on storage that keeps a term index over `title`, and the fault-injecting storage
    /// under it.
    struct IndexedTable {
        _dir: TempDir,
        faults: Arc<FaultStorage>,
        table: Supertable,
    }

    /// The indexed table's columns: `n`, and `title` under full-text search.
    fn indexed_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("title", DataType::LargeUtf8, false),
        ]))
    }

    /// The indexed table's options over `faults`: a term index, one superfile a part.
    fn indexed_options(faults: &Arc<FaultStorage>) -> SupertableOptions {
        let _tk = default_tokenizer();
        SupertableOptions::new(indexed_schema(), vec![FtsConfig::new("title")], vec![])
            .expect("options")
            .with_storage(Arc::clone(faults) as Arc<dyn StorageProvider>)
            .with_term_index(true)
            .with_target_superfiles_per_part(1)
    }

    /// [`INDEXED_COMMITS`] commits of two rows each: `n` from disjoint ranges, `title` one word.
    fn indexed_table() -> IndexedTable {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let faults = FaultStorage::wrap(local);
        let schema = indexed_schema();
        let table = Supertable::create(indexed_options(&faults)).expect("create");
        for commit in 0..INDEXED_COMMITS {
            let base = (commit * 10) as i64;
            let titles = [
                INDEXED_TITLES[commit % INDEXED_TITLES.len()],
                INDEXED_TITLES[(commit * 3 + 1) % INDEXED_TITLES.len()],
            ];
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![base, base + 5])),
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                ],
            )
            .expect("batch");
            let mut writer = table.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        IndexedTable {
            _dir: dir,
            faults,
            table,
        }
    }

    /// Predicates the term index answers, alone and beside statistics.
    fn routed_predicates() -> Vec<(&'static str, Vec<PruneLeaf>)> {
        vec![
            ("term", vec![term("title", &["parquet"], BoolMode::And)]),
            ("prefix", vec![pfx("title", "asy")]),
            (
                "term and statistics",
                vec![
                    term("title", &["rust"], BoolMode::And),
                    int("n", ScalarOp::Lt, 60),
                ],
            ),
            (
                "term or statistics",
                PruneLeaf::any_of(vec![
                    vec![term("title", &["bloom"], BoolMode::And)],
                    vec![int("n", ScalarOp::GtEq, 100)],
                ])
                .into_iter()
                .collect(),
            ),
            (
                "term or term",
                PruneLeaf::any_of(vec![
                    vec![term("title", &["parquet"], BoolMode::And)],
                    vec![term("title", &["rust"], BoolMode::And)],
                ])
                .into_iter()
                .collect(),
            ),
            (
                "term in no superfile",
                vec![term("title", &["absent"], BoolMode::And)],
            ),
        ]
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_or_of_words_is_routed_once_and_keeps_what_its_branches_keep() {
        // Branches of one word, of two and of a word no superfile holds, then a superfile the
        // index does not list, which only its own statistics may drop.
        let indexed = indexed_table();
        let manifest = indexed.table.manifest_snapshot();
        let index = manifest.term_index().await.expect("loads").expect("index");
        let word = |word: &str| term("title", &[word], BoolMode::And);
        let branches = vec![
            vec![word("parquet")],
            vec![word("rust"), word("bloom")],
            vec![word("absent")],
        ];
        let mut want = HashSet::new();
        for branch in &branches {
            want.extend(whole_table_survivors(&manifest, branch).await);
        }
        assert!(!want.is_empty() && want.len() < INDEXED_COMMITS);
        let unlisted = seg_int("n", 0, 1);
        want.insert(unlisted.superfile_id);
        let mut superfiles = manifest.get_all_superfiles_loaded().await.expect("entries");
        superfiles.push(unlisted);

        let any = [PruneLeaf::any_of(branches).expect("an OR")];
        let before = route_lookups::of(&index);
        let mask = keep_mask(
            &manifest,
            &superfiles,
            Some(&index),
            &any,
            &RouteMemo::default(),
        )
        .await
        .expect("prunes");
        let kept: HashSet<Uuid> = superfiles
            .iter()
            .zip(mask)
            .filter_map(|(entry, keep)| keep.then_some(entry.superfile_id))
            .collect();
        assert_eq!(kept, want);
        // One lookup for the `OR`, and one for the branch that keeps the unlisted superfile.
        assert_eq!(route_lookups::of(&index) - before, 2);
    }

    /// Every summaries section `manifest`'s superfiles read, once each.
    async fn sections_of(manifest: &ManifestSnapshot) -> Vec<Arc<SummariesSection>> {
        let mut sections: Vec<Arc<SummariesSection>> = Vec::new();
        for entry in manifest.get_all_superfiles_loaded().await.expect("entries") {
            if let ScalarStats::Section { section, .. } = &entry.scalar_stats
                && !sections.iter().any(|seen| Arc::ptr_eq(seen, section))
            {
                sections.push(Arc::clone(section));
            }
        }
        sections
    }

    /// A term-index read that fails while the streaming prune routes fails the prune, as it fails
    /// the whole-table prune, rather than keeping a partial answer, and the prune holds no group
    /// after it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_term_index_read_fails_the_streaming_prune_and_holds_nothing() {
        let indexed = indexed_table();
        let manifest = indexed.table.manifest_snapshot();
        assert!(
            manifest
                .term_index()
                .await
                .expect("the root loads")
                .is_some()
        );
        for fragment in TERM_INDEX_READS {
            indexed.faults.fail(FaultOp::Get, fragment, usize::MAX);
            indexed.faults.fail(FaultOp::GetRange, fragment, usize::MAX);
        }
        let sections = sections_of(&manifest).await;
        // A term no superfile holds may be answered without reading a slice.
        let reading = routed_predicates()
            .into_iter()
            .filter(|(name, _)| *name != "term in no superfile");
        for (name, leaves) in reading {
            assert!(
                try_whole_table_survivors(&manifest, &leaves).await.is_err(),
                "{name}: the whole-table prune fails"
            );
            assert!(
                select_superfiles(&manifest, &leaves).await.is_err(),
                "{name}: the streaming prune fails too"
            );
            assert!(
                streamed_survivors(&manifest, &leaves, ONE_SECTION_CHUNKS)
                    .await
                    .is_err(),
                "{name}: and with a section a chunk"
            );
            let held: usize = sections.iter().map(|s| s.held_groups()).sum();
            assert_eq!(held, 0, "{name}: nothing held after the failure");
        }
        assert!(
            indexed.faults.fired() > 0,
            "the routes read the failed objects"
        );
    }

    // ---- The streaming prune over cold sections whose groups a budget charges ----

    /// The budget the cold handles' statistics are charged to.
    const COLD_BUDGET_BYTES: u64 = 1 << 30;
    /// The process memory limit the cold handles' budget reads itself against: its group line
    /// is this less [`COLD_BUDGET_BYTES`].
    const COLD_PROCESS_LIMIT: u64 = 4 << 30;
    /// The cold handles' metadata cache: room for every section.
    const COLD_METADATA_CACHE_BYTES: u64 = 64 << 20;

    /// The process memory a test runs a cold handle's statements in, read against the group line
    /// through the production line math.
    #[derive(Clone, Copy, Debug)]
    enum Memory {
        /// Well under the line: every group read is kept, as on main.
        Spare,
        /// Over the line before anything is read: every group read is let go.
        PastTheLine,
    }

    /// A budget of [`COLD_BUDGET_BYTES`] reading the process as `memory`.
    fn cold_budget(memory: Memory) -> &'static HeapBudget {
        let budget = HeapBudget::with_budget(Some(COLD_BUDGET_BYTES));
        budget.set_short_of_memory(false);
        let base = match memory {
            Memory::Spare => 0,
            Memory::PastTheLine => COLD_PROCESS_LIMIT,
        };
        budget.set_memory_reading(COLD_PROCESS_LIMIT, base);
        budget
    }

    /// A fresh handle on an indexed table, with its caches: it reads each section through a
    /// metadata cache that charges the groups it decodes to a budget, and has decoded none yet.
    struct ColdHandle {
        table: Supertable,
        _dirs: (TempDir, TempDir),
    }

    /// Open `indexed`'s table cold, its statistics charged to `budget`.
    fn cold_handle(indexed: &IndexedTable, budget: &'static HeapBudget) -> ColdHandle {
        let cache_dir = TempDir::new().expect("cache dir");
        let metadata_dir = TempDir::new().expect("metadata dir");
        let store = default_disk_cache(
            Arc::clone(&indexed.faults) as Arc<dyn StorageProvider>,
            cache_dir.path(),
        );
        store.use_heap_budget(budget);
        let metadata = MetadataDiskCache::new(
            metadata_dir.path().to_path_buf(),
            COLD_METADATA_CACHE_BYTES,
            Some(Arc::clone(&store)),
        )
        .expect("metadata cache");
        let table = Supertable::open(
            indexed_options(&indexed.faults)
                .with_disk_cache(store)
                .with_metadata_disk_cache(metadata),
        )
        .expect("open");
        ColdHandle {
            table,
            _dirs: (cache_dir, metadata_dir),
        }
    }

    /// The runs the streaming prune cuts `manifest`'s superfiles into for `leaves` with runs of
    /// at most `chunk_bytes`, as [`streamed_survivors`] runs it, after asserting no section keeps
    /// a group: so the prune streams rather than taking the path for groups decoded already.
    async fn cold_runs(
        manifest: &ManifestSnapshot,
        leaves: &[PruneLeaf],
        chunk_bytes: usize,
        how: &str,
    ) -> usize {
        let superfiles = manifest
            .get_pruned_superfiles(leaves)
            .await
            .expect("tier A");
        let columns = filter_columns(manifest, leaves);
        assert_cold(manifest, how).await;
        if columns.is_empty() {
            return 0;
        }
        let unread = unkept_sections(&superfiles, &columns);
        section_chunks(&superfiles, &columns, &unread, chunk_bytes, STREAMED_TASKS).len()
    }

    /// Assert no section of `manifest` keeps a group yet.
    async fn assert_cold(manifest: &ManifestSnapshot, how: &str) {
        for section in sections_of(manifest).await {
            assert_eq!(section.kept_groups(), 0, "{how}: read cold");
        }
    }

    /// The groups the sections hold now, and keep.
    fn held_and_kept(sections: &[Arc<SummariesSection>]) -> (usize, usize) {
        sections.iter().fold((0, 0), |(held, kept), section| {
            (held + section.held_groups(), kept + section.kept_groups())
        })
    }

    /// A run that fails while another run's load is still reading a section waits for that load
    /// before the streamed prune returns its error, so the prune holds no group once it returns
    /// and holds nothing past the room it was given.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failing_run_waits_for_a_load_still_reading_before_the_streamed_prune_returns() {
        let indexed = indexed_table();
        let (name, leaves) = routed_predicates()
            .into_iter()
            .find(|(name, _)| *name == "term or statistics")
            .expect("the predicate");
        let cold = cold_handle(&indexed, cold_budget(Memory::Spare));
        let manifest = cold.table.manifest_snapshot();
        let runs = cold_runs(&manifest, &leaves, ONE_SECTION_CHUNKS, name).await;
        assert!(runs >= MIN_CHUNKS, "{name}: {runs} runs");
        let superfiles = manifest
            .get_pruned_superfiles(&leaves)
            .await
            .expect("tier A");
        let unread = unkept_sections(&superfiles, &filter_columns(&manifest, &leaves));
        let sections = sections_of(&manifest).await;
        // The first run's load parks once it reads its section and, once stopped, stays as a
        // load stopped inside a decode does. The other runs park too until it has read, so the
        // run that fails does so while the first holds its groups.
        let (first, rest) = unread.split_first().expect("an unread section");
        let reading = Gate::lingering(from_ref(first), STOPPED_DECODE);
        let failing = Gate::over(rest);
        for fragment in TERM_INDEX_READS {
            indexed.faults.fail(FaultOp::Get, fragment, usize::MAX);
            indexed.faults.fail(FaultOp::GetRange, fragment, usize::MAX);
        }
        let opener = {
            let (reading, failing) = (Arc::clone(&reading), Arc::clone(&failing));
            spawn_blocking(move || {
                reading.wait_for_a_read();
                failing.open();
            })
        };
        let result = timeout(
            PRUNE_LIMIT,
            streamed_survivors(&manifest, &leaves, ONE_SECTION_CHUNKS),
        )
        .await;
        let (held, _) = held_and_kept(&sections);
        reading.open();
        indexed.faults.clear();
        opener.await.expect("the opener");
        let result = result.expect("the streamed prune ends");
        assert!(result.is_err(), "{name}: the streamed prune fails");
        assert_eq!(held, 0, "{name}: nothing held once it returns");
        assert!(reading.idle(), "{name}: no load is still reading");
    }

    /// Over cold sections a budget charges, the streaming prune reads them a run at a time, with
    /// runs of a section each and runs that split the table between sections, and keeps what the
    /// whole-table prune keeps for every routed predicate. With memory to spare it keeps the
    /// groups it read, as main does; past the line it keeps none; either way it holds none after.
    #[tokio::test(flavor = "multi_thread")]
    async fn over_cold_budgeted_sections_the_streaming_prune_reads_runs_and_keeps_what_the_whole_table_prune_keeps()
     {
        let indexed = indexed_table();
        let whole = indexed.table.manifest_snapshot();
        let mut streamed_some = false;
        for memory in [Memory::Spare, Memory::PastTheLine] {
            for chunk_bytes in [ONE_SECTION_CHUNKS, usize::MAX] {
                for (name, leaves) in routed_predicates() {
                    let how = format!("{memory:?}, runs of {chunk_bytes} bytes: {name}");
                    let budget = cold_budget(memory);
                    let cold = cold_handle(&indexed, budget);
                    let manifest = cold.table.manifest_snapshot();
                    let sections = sections_of(&manifest).await;
                    assert_eq!(sections.len(), INDEXED_COMMITS, "{how}");
                    let runs = cold_runs(&manifest, &leaves, chunk_bytes, &how).await;
                    streamed_some |= runs >= MIN_CHUNKS;
                    let expected = whole_table_survivors(&whole, &leaves).await;
                    let streamed = streamed_survivors(&manifest, &leaves, chunk_bytes)
                        .await
                        .expect("the streaming prune");
                    assert_eq!(streamed, expected, "{how}");
                    let (held, kept) = held_and_kept(&sections);
                    assert_eq!(held, 0, "{how}: nothing held after");
                    match memory {
                        Memory::Spare if runs > 0 => {
                            assert!(
                                kept > 0,
                                "{how}: with memory to spare it keeps what it read"
                            )
                        }
                        Memory::Spare => {}
                        Memory::PastTheLine => {
                            assert_eq!(kept, 0, "{how}: past the line it keeps nothing");
                        }
                    }
                }
            }
        }
        assert!(streamed_some, "some predicate streams over several runs");
    }

    /// The runs of a streamed prune share each leaf's term-index route: over a run per section
    /// it looks up no more routes than one mask over the whole table does.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_streamed_prune_looks_up_each_route_once_across_its_runs() {
        let indexed = indexed_table();
        let cold = cold_handle(&indexed, cold_budget(Memory::PastTheLine));
        let manifest = cold.table.manifest_snapshot();
        let index = manifest
            .term_index()
            .await
            .expect("loads")
            .expect("the table keeps a term index");
        for (name, leaves) in routed_predicates() {
            let runs = cold_runs(&manifest, &leaves, ONE_SECTION_CHUNKS, name).await;
            let before = route_lookups::of(&index);
            whole_table_survivors(&manifest, &leaves).await;
            let whole = route_lookups::of(&index) - before;
            streamed_survivors(&manifest, &leaves, ONE_SECTION_CHUNKS)
                .await
                .expect("the streaming prune");
            let streamed = route_lookups::of(&index) - before - whole;
            assert!(
                streamed <= whole,
                "{name}: {streamed} routes over {runs} runs, {whole} for the whole table"
            );
        }
    }

    /// A term-index read that fails in a run after the first fails the whole streamed prune over
    /// cold budgeted sections, with memory to spare and past the line, and the prune holds nothing
    /// after it. The newest superfiles match the statistics branch of the `OR`, so the first run
    /// needs no route and only later runs read the index.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_term_index_read_failing_in_a_later_run_fails_the_streamed_prune_and_holds_nothing() {
        let indexed = indexed_table();
        let (name, leaves) = routed_predicates()
            .into_iter()
            .find(|(name, _)| *name == "term or statistics")
            .expect("the predicate");
        for memory in [Memory::Spare, Memory::PastTheLine] {
            let how = format!("{memory:?}: {name}");
            let budget = cold_budget(memory);
            let cold = cold_handle(&indexed, budget);
            let manifest = cold.table.manifest_snapshot();
            let index = manifest.term_index().await.expect("the root loads");
            assert!(index.is_some(), "{how}: the table keeps a term index");
            let sections = sections_of(&manifest).await;
            let runs = cold_runs(&manifest, &leaves, ONE_SECTION_CHUNKS, &how).await;
            assert!(runs >= MIN_CHUNKS, "{how}: {runs} runs");
            let fired = indexed.faults.fired();
            for fragment in TERM_INDEX_READS {
                indexed.faults.fail(FaultOp::Get, fragment, usize::MAX);
                indexed.faults.fail(FaultOp::GetRange, fragment, usize::MAX);
            }
            let result = streamed_survivors(&manifest, &leaves, ONE_SECTION_CHUNKS).await;
            indexed.faults.clear();
            assert!(result.is_err(), "{how}: the streamed prune fails");
            assert!(
                indexed.faults.fired() > fired,
                "{how}: a run read the failed index"
            );
            let (held, kept) = held_and_kept(&sections);
            assert_eq!(held, 0, "{how}: nothing held after");
            if let Memory::PastTheLine = memory {
                assert_eq!(kept, 0, "{how}: and nothing kept");
            }
        }
    }
}
