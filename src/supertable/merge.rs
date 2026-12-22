// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Merging one supertable into another without rewriting its rows: the
//! source's superfiles are committed into the destination as they are, and
//! the source's term-index layers are stacked onto the destination's.
//!
//! The objects (`objects_to_copy` names them) are placed under the
//! destination before `graft` commits, so the destination's gc never sees a
//! key it lists.

use std::{
    collections::HashSet,
    fmt::Display,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use futures::{StreamExt, TryStreamExt, stream};
use serde::Serialize;
use uuid::Uuid;

use crate::{
    error::InfinoError,
    storage::StorageProvider,
    supertable::{
        SupertableReader,
        error::{BuildError, CommitError, ManifestError},
        gc::term_index_slices,
        handle::Supertable,
        idempotency::{IdempotencyToken, TokenStatus, now_ms},
        manifest::{
            ManifestSnapshot, MergeFreeze, SuperfileEntry,
            term_index::{self, Root},
        },
        wal::{OpKind, WalState, WalStateDoc, WalStore, WalStoreError},
        writer::{
            CommitLanding, CommitListMetadata, persist_commit_with_layer_async, stamp_term_index,
            stamp_with_retries,
        },
    },
};

/// Object checks in flight before a commit: enough to hide object-store
/// latency over tens of thousands of superfiles.
const HEADS_IN_FLIGHT: usize = 64;

/// Source superfiles per graft commit, counted by position in the source,
/// so every merge of a source cuts its commits at the same places: a commit
/// either matches another merge's exactly or shares none of its superfiles.
const GRAFT_COMMIT_SUPERFILES: u64 = 10_000;

/// Rounds a graft re-reads the destination after another merge of the same
/// source committed first, before it gives up with a conflict.
const MAX_GRAFT_ROUNDS: usize = 8;

/// Copies [`merge_tables`] keeps in flight when the store copies server side: each is one small request.
const SERVER_COPIES_IN_FLIGHT: usize = 256;

/// Copies [`merge_tables`] keeps in flight when they stream through this process: each holds
/// a few parts of its object in memory, whatever the object's size.
const STREAMED_COPIES_IN_FLIGHT: usize = 8;

fn backend(e: impl Display) -> InfinoError {
    InfinoError::Backend(format!("merge: {e}"))
}

fn refused(what: &str) -> InfinoError {
    InfinoError::Unsupported(format!("merge: {what}"))
}

fn store(e: impl Display) -> BuildError {
    BuildError::Store(e.to_string())
}

/// Objects `graft` needs under the destination, at the same keys as in the
/// source: the superfiles the destination does not list yet, with sizes where known,
/// and with `reuse_term_index` every slice and tier the source's root names.
#[derive(Debug, Default)]
struct GraftObjects {
    superfiles: Vec<(String, Option<u64>)>,
    term_index: Vec<String>,
    /// Whether the source's term-index layers can be stacked; when not, a
    /// graft makes the destination read every superfile to index it.
    spliceable: bool,
}

/// What [`Supertable::merge_tables`](crate::Supertable::merge_tables) did.
#[derive(Debug, Clone, Default, Serialize)]
#[non_exhaustive]
pub struct MergeReport {
    /// Superfiles committed into the table by this call.
    pub merged: usize,
    /// Rows those superfiles hold.
    pub rows: u64,
    /// Objects copied into the table's storage.
    pub copied: usize,
    /// Objects the table's storage held already, from an earlier run.
    pub present: usize,
    /// Sources whose term-index layers were stacked; the table indexed the others' superfiles itself.
    pub spliced: usize,
}

/// What a `graft` did.
#[derive(Debug, Default)]
struct GraftReport {
    /// Superfiles committed into the destination by this call.
    merged: usize,
    /// Rows those superfiles hold.
    rows: u64,
    /// Whether the source's term-index layers were stacked onto the
    /// destination's (by this call or an earlier one).
    term_index_spliced: bool,
}

/// The source's state a graft works from, read once.
struct Source {
    /// Each superfile to commit, with how many source superfiles it brings
    /// the destination to.
    todo: Vec<(u64, Arc<SuperfileEntry>)>,
    /// Every live source superfile, merged or not.
    ids: HashSet<Uuid>,
    /// The source's root, when its layers can be stacked.
    root: Option<Root>,
}

/// Refuses a source whose superfiles would not mean the same here, or
/// that holds state a graft does not carry.
fn check(dst: &ManifestSnapshot, src: &ManifestSnapshot) -> Result<(), InfinoError> {
    if src.table_schema() != dst.table_schema() {
        return Err(refused(
            "the tables' schemas differ (columns, field ids or index declarations)",
        ));
    }
    if src.get_partition_strategy() != dst.get_partition_strategy()
        || src.get_opts().id_column != dst.get_opts().id_column
    {
        return Err(refused("the tables differ in partitioning or id column"));
    }
    if src.get_tombstone_seqs().is_some_and(|t| !t.is_empty()) {
        return Err(refused("the source has deleted rows; optimize it first"));
    }
    for t in [src, dst] {
        if !t.vector_configs().is_empty()
            || !t.companions().is_empty()
            || t.slow_vector_state_blob().is_some()
        {
            return Err(refused(
                "a table has vector columns or companion tables, which a merge does not carry",
            ));
        }
    }
    Ok(())
}

/// The source superfiles the destination still lacks, each with its
/// position in the source's superfiles sorted by id: the order a merge's
/// progress counts in, the same in every run because the source is frozen.
/// Skips the first `merged_through`, which the destination records as
/// committed, and any the destination lists. `merged_through` is `None` when
/// the destination's record expired: the source is then done only if every
/// superfile is listed, and refused otherwise, since what landed is unknown.
async fn read_source(
    dst: &ManifestSnapshot,
    src: &ManifestSnapshot,
    reuse_term_index: bool,
    merged_through: Option<u64>,
) -> Result<Source, InfinoError> {
    check(dst, src)?;
    let listed: HashSet<Uuid> = dst
        .get_all_superfiles_loaded()
        .await
        .map_err(backend)?
        .iter()
        .map(|e| e.superfile_id)
        .collect();
    let mut all: Vec<Arc<SuperfileEntry>> = src
        .get_all_superfiles_loaded()
        .await
        .map_err(backend)?
        .to_vec();
    all.sort_by_key(|e| e.superfile_id);
    let skip = match merged_through {
        Some(n) => usize::try_from(n).unwrap_or(usize::MAX),
        None if all.iter().all(|e| listed.contains(&e.superfile_id)) => all.len(),
        None => {
            return Err(refused(
                "the table no longer records how far this source's merge got: a rerun must come \
                 within its idempotency token retention (seven days by default). Load the \
                 source's rows again, or merge into a new table",
            ));
        }
    };
    let mut todo = vec![];
    for (position, e) in all.iter().enumerate().skip(skip) {
        if listed.contains(&e.superfile_id) {
            continue;
        }
        // A summaries row of the source's part means nothing in ours.
        if e.scalar_stats.is_unavailable() {
            return Err(backend("a source superfile has no statistics"));
        }
        // The commit stamps our partition and refuses an entry already stamped.
        let entry = Arc::new(SuperfileEntry {
            partition_key: vec![],
            ..(**e).clone()
        });
        todo.push((position as u64 + 1, entry));
    }
    let root = match reuse_term_index && src.term_index_complete() {
        true => src
            .term_index()
            .await
            .map_err(backend)?
            .map(|ix| ix.root().clone())
            .filter(|r| r.layers.iter().all(|l| l.ordinals.is_some())),
        false => None,
    };
    Ok(Source {
        todo,
        ids: all.iter().map(|e| e.superfile_id).collect(),
        root,
    })
}

/// The idempotency scope `dst` records the merge `freeze` names under.
fn merge_scope(freeze: &MergeFreeze) -> String {
    format!("merge {}", freeze.merge_id)
}

/// How many of the source's superfiles, in id order, `dst` records as
/// committed by the merge `freeze` names; `None` when that record expired.
/// Reads the latest manifest.
fn merged_through(dst: &Supertable, freeze: &MergeFreeze) -> Result<Option<u64>, InfinoError> {
    let scope = merge_scope(freeze);
    let first = IdempotencyToken::Sequence {
        scope: &scope,
        seq: 1,
    };
    Ok(
        match dst.idempotency_token_status(first, freeze.frozen_ms)? {
            TokenStatus::Committed { seq, .. } => Some(seq.unwrap_or(0)),
            TokenStatus::Expired => None,
            _ => Some(0),
        },
    )
}

/// What `dst` still lacks of the source `src` reads, against `dst`'s latest manifest.
fn pending(
    dst: &Supertable,
    src: &SupertableReader,
    freeze: &MergeFreeze,
    reuse_term_index: bool,
) -> Result<Source, InfinoError> {
    let done = merged_through(dst, freeze)?;
    let dst_m = dst.inner().manifest.load_full();
    let src_m = Arc::clone(src.manifest());
    dst.block_on_query(read_source(&dst_m, &src_m, reuse_term_index, done))
}

/// Names the objects to place under `dst` before [`graft`].
fn objects_to_copy(
    dst: &Supertable,
    src: &SupertableReader,
    freeze: &MergeFreeze,
    reuse_term_index: bool,
) -> Result<GraftObjects, InfinoError> {
    let src_storage = src
        .manifest()
        .get_opts()
        .storage
        .clone()
        .ok_or_else(|| refused("the source has no storage"))?;
    let s = pending(dst, src, freeze, reuse_term_index)?;
    let superfiles = s
        .todo
        .iter()
        .map(|(_, e)| {
            (
                e.storage_path(),
                e.subsection_offsets.as_ref().map(|o| o.total_size),
            )
        })
        .collect();
    let term_index = match (&s.root, src.manifest().term_index_ref()) {
        (Some(_), Some(reference)) => dst
            .block_on_query(term_index_slices(src_storage.as_ref(), reference))
            .map_err(backend)?,
        _ => vec![],
    };
    Ok(GraftObjects {
        superfiles,
        term_index,
        spliceable: s.root.is_some(),
    })
}

/// Why a round of commits stopped before the last.
enum Round {
    Done,
    /// Another merge of the same source committed some of these superfiles
    /// first; read the destination again and go on from there.
    Raced,
}

/// Commits every superfile of `src` that `dst` does not hold yet, the
/// objects [`objects_to_copy`] named being in `dst`'s storage already.
///
/// Each commit carries a sequence token of the merge's scope whose number is
/// how many source superfiles, in id order, it brings `dst` to, so a rerun
/// resumes after the last commit even once a compaction has rewritten those
/// superfiles under new ids.
///
/// The superfiles are committed first, so they are live before the index
/// names them: a fold anywhere drops postings only of superfiles not live.
/// With `reuse_term_index` and a complete source index, the source's layers
/// are then stacked onto `dst`'s, so no superfile is read; otherwise the
/// refresh run last reads them. The refresh runs no folds, so the layers
/// stay stacked for the next optimize to fold, and it marks the index
/// complete again.
fn graft(
    dst: &Supertable,
    src: &SupertableReader,
    freeze: &MergeFreeze,
    reuse_term_index: bool,
) -> Result<GraftReport, InfinoError> {
    let inner = dst.inner();
    let storage = storage_of_table(dst)?;
    let scope = merge_scope(freeze);
    // Shares the writer slot as an append does: a schema change through this
    // handle waits for the graft.
    let _writer = dst.append_writer().map_err(InfinoError::from)?;
    // Keeps a compaction in this process from rewriting grafted superfiles
    // before their layers are stacked, which would leave them to be read.
    let _slot = dst.try_hold_compaction_slot().ok_or_else(|| {
        InfinoError::Conflict("merge: a compaction is running on the table".into())
    })?;
    let mut report = GraftReport::default();
    for _ in 0..MAX_GRAFT_ROUNDS {
        let s = pending(dst, src, freeze, reuse_term_index)?;
        // Pinned to the schema `check` compared, so a schema change that
        // lands meanwhile refuses the commit instead of taking rows built for
        // the old one.
        let checked_schema = inner.manifest.load().table_schema();
        let round = dst.block_on_query(async {
            let same_commit = |a: &(u64, Arc<SuperfileEntry>), b: &(u64, Arc<SuperfileEntry>)| {
                (a.0 - 1) / GRAFT_COMMIT_SUPERFILES == (b.0 - 1) / GRAFT_COMMIT_SUPERFILES
            };
            for todo in s.todo.chunk_by(same_commit) {
                let entries: Vec<Arc<SuperfileEntry>> =
                    todo.iter().map(|(_, e)| Arc::clone(e)).collect();
                // Taken before the copies are checked: if a sweep deletes one afterwards, the
                // commit is refused and never lists a superfile that is gone.
                let ticket = inner.reclaim_fence.ticket();
                stream::iter(&entries)
                    .map(|e| {
                        let key = e.storage_path();
                        let storage = &storage;
                        async move {
                            storage.head(&key).await.map(drop).map_err(|e| {
                                backend(format!("{key} is not under the destination: {e}"))
                            })
                        }
                    })
                    .buffer_unordered(HEADS_IN_FLIGHT)
                    .try_collect::<Vec<()>>()
                    .await?;
                let rows: u64 = entries.iter().map(|e| e.n_docs).sum();
                let through = todo.last().map_or(0, |(position, _)| *position);
                let token = IdempotencyToken::Sequence {
                    scope: &scope,
                    seq: through,
                }
                .to_owned_token(rows);
                let committed = persist_commit_with_layer_async(
                    inner,
                    Arc::clone(&storage),
                    entries.clone(),
                    &[],
                    vec![],
                    vec![],
                    CommitListMetadata {
                        expected_schema_id: Some(checked_schema.schema_id()),
                        built_schema: Some(Arc::clone(&checked_schema)),
                        idempotency_token: Some(token),
                        ..CommitListMetadata::empty()
                    },
                    vec![],
                    None,
                    Some(&ticket),
                )
                .await;
                match committed {
                    Ok(CommitLanding::Published(_)) => {
                        report.merged += entries.len();
                        report.rows += rows;
                    }
                    // Another merge of this source committed this chunk first.
                    Ok(CommitLanding::TokenHeld) => {}
                    Err(
                        CommitError::ManifestError(ManifestError::SuperfileAlreadyListed {
                            ..
                        })
                        | CommitError::Build(BuildError::IdempotencyTokenReused(_)),
                    ) => return Ok(Round::Raced),
                    Err(e) => return Err(InfinoError::from(e)),
                }
            }
            Ok::<_, InfinoError>(Round::Done)
        })?;
        if let Round::Raced = round {
            continue;
        }
        if let Some(root) = &s.root {
            report.term_index_spliced =
                dst.block_on_query(splice_term_index(dst, &storage, root, &s.ids))?;
        }
        dst.block_on_query(stamp_term_index(inner, 0, false))
            .map_err(InfinoError::from)?;
        return Ok(report);
    }
    Err(InfinoError::Conflict(
        "merge: other merges of the same source kept committing first; run it again".into(),
    ))
}

/// `dst`'s root with `src`'s layers stacked on it: `src`'s superfiles are
/// listed after `dst`'s, and each of its layers moves up by `dst`'s length,
/// which the layer base makes a renumbering of no stored posting. `None`
/// when no grafted superfile is left to list, or a `src` layer predates
/// ordinal ranges and so may name any ordinal.
fn spliced_root(dst: &Root, src: &Root, grafted: &HashSet<Uuid>) -> Option<Root> {
    let offset = dst.superfiles.len() as u32;
    let listed: HashSet<Uuid> = dst.superfiles.iter().copied().collect();
    // A superfile not being grafted, or one `dst` already lists, is nil
    // here: no live entry matches nil, so its postings are ignored like a
    // dead one's and no superfile is listed twice.
    let added: Vec<Uuid> = src
        .superfiles
        .iter()
        .map(|u| {
            if grafted.contains(u) && !listed.contains(u) {
                *u
            } else {
                Uuid::nil()
            }
        })
        .collect();
    if added.iter().all(Uuid::is_nil) {
        return None;
    }
    let mut root = dst.clone();
    root.superfiles.extend(added);
    root.id_mins.extend(&src.id_mins);
    for layer in &src.layers {
        let range = layer.ordinals.clone()?;
        let mut moved = layer.clone();
        moved.base = layer.base + offset;
        moved.ordinals = Some(range.start + offset..range.end + offset);
        root.layers.push(moved);
    }
    Some(root)
}

/// Publishes `dst`'s root with `src`'s layers stacked on it; `true` when
/// every grafted superfile is listed in it, by this call or an earlier one.
async fn splice_term_index(
    dst: &Supertable,
    storage: &Arc<dyn StorageProvider>,
    src_root: &Root,
    grafted: &HashSet<Uuid>,
) -> Result<bool, InfinoError> {
    let spliced = AtomicBool::new(false);
    stamp_with_retries(
        dst.inner(),
        storage,
        "term-index graft",
        |old: Arc<ManifestSnapshot>, _| {
            let spliced = &spliced;
            async move {
                spliced.store(false, Ordering::Relaxed);
                let dst_root = match old.term_index().await.map_err(store)? {
                    Some(ix) => ix.root().clone(),
                    None if old.term_index_ref().is_none() => Root::default(),
                    // Unreadable for now: leave it to the refresh to index.
                    None => return Ok(None),
                };
                let Some(root) = spliced_root(&dst_root, src_root, grafted) else {
                    // Nothing left to list: an earlier run spliced it, or the
                    // source's layers cannot be stacked.
                    let done = !grafted.is_empty()
                        && grafted.iter().all(|u| dst_root.superfiles.contains(u));
                    spliced.store(done, Ordering::Relaxed);
                    return Ok(None);
                };
                // Left incomplete: the refresh that follows checks every live
                // superfile is listed and its objects present before marking it.
                let reference = term_index::write_root(storage.as_ref(), &root)
                    .await
                    .map_err(store)?;
                spliced.store(true, Ordering::Relaxed);
                Ok(Some(old.with_term_index(reference, false)))
            }
        },
    )
    .await
    .map_err(InfinoError::from)?;
    Ok(spliced.load(Ordering::Relaxed))
}

/// Freezes `table` for a merge: no more rows and no compaction from here on,
/// in any process, so a rerun never meets its rows under new superfile ids.
/// Returns the freeze, the one an earlier run stamped when there is one, so
/// every run of the merge records its progress under the same scope.
fn freeze(table: &Supertable) -> Result<MergeFreeze, InfinoError> {
    let inner = table.inner();
    let storage = storage_of_table(table)?;
    let minted = MergeFreeze {
        merge_id: Uuid::new_v4(),
        frozen_ms: now_ms(),
    };
    table.block_on_query(async {
        stamp_with_retries(inner, &storage, "merge freeze", |old, _| async move {
            // Checked on the manifest the freeze replaces, so a delete that
            // stamps first refuses the freeze, and one that stamps after
            // finds the table frozen and is refused itself.
            if !old.is_frozen() && old.get_tombstone_seqs().is_some_and(|t| !t.is_empty()) {
                return Err(BuildError::Unsupported(
                    "merge: the source has deleted rows; optimize it first".into(),
                ));
            }
            Ok((!old.is_frozen()).then(|| old.with_frozen(minted)))
        })
        .await
        .map_err(InfinoError::from)?;
        inner.refresh().await.map_err(InfinoError::from)?;
        inner
            .manifest
            .load()
            .merge_freeze()
            .ok_or_else(|| backend("the freeze did not land"))
    })
}

/// The state of every delete and update on `table` that is short of
/// `Complete`; finished ones a cleanup has not removed yet are skipped.
fn unfinished_mutations(table: &Supertable) -> Result<Vec<WalStateDoc>, InfinoError> {
    let wal_store = WalStore::new(storage_of_table(table)?);
    table.block_on_query(async {
        let mut unfinished = vec![];
        for wal_id in wal_store.list_wal_ids().await.map_err(backend)? {
            match wal_store.read(wal_id).await {
                Ok((doc, _)) if doc.state != WalState::Complete => unfinished.push(doc),
                Ok(_) | Err(WalStoreError::NotFound { .. }) => {}
                Err(e) => return Err(backend(e)),
            }
        }
        Ok(unfinished)
    })
}

/// Refuses a source a merge must not copy now that it is frozen: an update
/// that published its replacement rows before the freeze retires the old
/// ones only after, which a frozen table refuses, so the source keeps both.
/// Any update or delete that starts after the freeze is refused before it
/// changes anything, so a source that passes this check once keeps passing it.
fn check_frozen_source(table: &Supertable) -> Result<(), InfinoError> {
    let half_done = unfinished_mutations(table)?
        .iter()
        .any(|doc| doc.op_kind == OpKind::Update && doc.state == WalState::Appended);
    match half_done {
        true => Err(refused(
            "an update on the source had published its new rows but not retired the old ones \
             when the merge froze it, so it holds both; load the source again",
        )),
        false => Ok(()),
    }
}

fn storage_of_table(table: &Supertable) -> Result<Arc<dyn StorageProvider>, InfinoError> {
    table
        .inner()
        .options
        .storage
        .clone()
        .ok_or_else(|| refused("the table has no storage"))
}

/// `table`'s manifest after reading the latest from storage.
fn latest_manifest(table: &Supertable) -> Result<Arc<ManifestSnapshot>, InfinoError> {
    table
        .block_on_query(table.inner().refresh())
        .map_err(InfinoError::from)?;
    Ok(table.inner().manifest.load_full())
}

/// Whether `a` and `b` are one table: one handle, or the same commit, which
/// two tables never share.
fn same_table(
    a: &Supertable,
    a_m: &ManifestSnapshot,
    b: &Supertable,
    b_m: &ManifestSnapshot,
) -> bool {
    Arc::ptr_eq(a.inner(), b.inner())
        || a_m
            .commit_token()
            .is_some_and(|t| b_m.commit_token() == Some(t))
}

/// Moves every row of `sources` into `table`: copies their superfiles and term-index layers into
/// `table`'s storage (server side where the store can), then commits them with their index, one
/// source at a time. Safe to run again after a failure; what `table` holds already is skipped.
/// Sources are left as they were; drop them after.
///
/// Every source is checked before any is frozen, so a refused merge leaves every table writable.
/// Errors with [`InfinoError::Unsupported`] when a source differs from `table` in schema,
/// partitioning or index declarations, has vector columns or deleted rows, or is `table` itself,
/// and when `table` was frozen by an earlier merge.
pub(crate) fn merge_tables(
    table: &Supertable,
    sources: &[&Supertable],
) -> Result<MergeReport, InfinoError> {
    let storage = storage_of_table(table)?;
    let target = latest_manifest(table)?;
    if target.is_frozen() {
        return Err(refused(
            "the table was merged into another and takes no more rows",
        ));
    }
    for source in sources {
        storage_of_table(source)?;
        let source_m = latest_manifest(source)?;
        if same_table(table, &target, source, &source_m) {
            return Err(refused("a table can't be merged into itself"));
        }
        check(&target, &source_m)?;
        if !source_m.is_frozen() && !unfinished_mutations(source)?.is_empty() {
            return Err(InfinoError::Conflict(
                "merge: a delete or update on a source is still running; merge once it finishes"
                    .into(),
            ));
        }
    }
    let mut report = MergeReport::default();
    for source in sources {
        let frozen = freeze(source)?;
        check_frozen_source(source)?;
        let reader = source.reader().map_err(InfinoError::from)?;
        let mut objects = objects_to_copy(table, &reader, &frozen, true)?;
        let spliceable = objects.spliceable;
        if !spliceable {
            objects = objects_to_copy(table, &reader, &frozen, false)?;
        }
        let source_storage = storage_of_table(source)?;
        let server_side = matches!(
            (storage.server_side_key(""), source_storage.server_side_key("")),
            (Some((a, _)), Some((b, _))) if a == b
        );
        let keys: Vec<(&String, Option<u64>)> = objects
            .superfiles
            .iter()
            .map(|(key, size)| (key, *size))
            .chain(objects.term_index.iter().map(|key| (key, None)))
            .collect();
        let copied: Vec<bool> = table
            .block_on_query(
                stream::iter(&keys)
                    .map(|&(key, size)| {
                        let (storage, source_storage) = (&storage, &source_storage);
                        async move {
                            storage
                                .copy_in(key, source_storage.as_ref(), key, size)
                                .await
                        }
                    })
                    .buffer_unordered(match server_side {
                        true => SERVER_COPIES_IN_FLIGHT,
                        false => STREAMED_COPIES_IN_FLIGHT,
                    })
                    .try_collect(),
            )
            .map_err(InfinoError::from)?;
        let grafted = graft(table, &reader, &frozen, spliceable)?;
        report.merged += grafted.merged;
        report.rows += grafted.rows;
        report.copied += copied.iter().filter(|&&c| c).count();
        report.present += copied.iter().filter(|&&c| !c).count();
        report.spliced += usize::from(grafted.term_index_spliced);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::{
        fs::{copy, create_dir_all},
        ops::Range,
    };

    use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        CompactionSettings,
        storage::LocalFsStorageProvider,
        superfile::{builder::FtsConfig, fts::reader::BoolMode},
        supertable::{
            SupertableOptions, manifest::term_index::format::Layer,
            optimize::compact::max_merge_input_bytes,
        },
    };

    fn layer(base: u32, range: Range<u32>) -> Layer {
        Layer {
            slices: vec![],
            ordinals: Some(range),
            base,
        }
    }

    #[test]
    fn spliced_root_moves_src_layers_past_dst() {
        let a = Uuid::from_u128(1);
        let (b1, b2) = (Uuid::from_u128(2), Uuid::from_u128(3));
        let dst = Root {
            superfiles: vec![a],
            id_mins: vec![10],
            layers: vec![layer(0, 0..1)],
        };
        let src = Root {
            superfiles: vec![b1, b2],
            id_mins: vec![20, 30],
            layers: vec![layer(0, 0..2), layer(1, 1..2)],
        };
        let root = spliced_root(&dst, &src, &HashSet::from([b2])).expect("spliced");
        assert_eq!(root.superfiles, vec![a, Uuid::nil(), b2]);
        assert_eq!(root.id_mins, vec![10, 20, 30]);
        assert_eq!(
            (root.layers[1].base, root.layers[1].ordinals.clone()),
            (1, Some(1..3))
        );
        assert_eq!(
            (root.layers[2].base, root.layers[2].ordinals.clone()),
            (2, Some(2..3))
        );
        // Already listed: nothing to add.
        assert!(spliced_root(&root, &src, &HashSet::from([b2])).is_none());
        // Shares b1 with dst: b1 is nil in the stacked part, b2 is added.
        let dst = Root {
            superfiles: vec![a, b1],
            id_mins: vec![10, 20],
            layers: vec![layer(0, 0..2)],
        };
        let root = spliced_root(&dst, &src, &HashSet::from([b1, b2])).expect("spliced");
        assert_eq!(root.superfiles, vec![a, b1, Uuid::nil(), b2]);
        let unranged = Root {
            layers: vec![Layer {
                slices: vec![],
                ordinals: None,
                base: 0,
            }],
            ..src
        };
        assert!(spliced_root(&dst, &unranged, &HashSet::from([b2])).is_none());
    }

    /// A table in its own temp dir with one term-index layer per commit.
    fn table(tag: &str, commits: usize) -> (TempDir, Supertable) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .expect("pool"),
        );
        let options =
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("title")], vec![])
                .expect("options")
                .with_writer_pool(pool)
                .with_storage(storage);
        let st = Supertable::create(options).expect("create");
        for c in 0..commits {
            let titles: Vec<String> = (0..50).map(|i| format!("shared {tag}c{c}d{i}")).collect();
            let arr: ArrayRef = Arc::new(LargeStringArray::from(
                titles.iter().map(String::as_str).collect::<Vec<_>>(),
            ));
            let mut w = st.writer().expect("writer");
            w.append(&RecordBatch::try_new(Arc::clone(&schema), vec![arr]).expect("batch"))
                .expect("append");
            w.commit().expect("commit");
        }
        (dir, st)
    }

    /// The pinned term index's shape: layers, listed superfiles, and whether
    /// the manifest marks it complete.
    fn term_index_layout(reader: &SupertableReader) -> Result<Value, InfinoError> {
        let m = reader.manifest();
        let index = reader.block_on(m.term_index()).map_err(backend)?;
        Ok(match index {
            None => json!(null),
            Some(ix) => json!({
                "layers": ix.root().layers.len(),
                "covered": ix.root().superfiles.len(),
                "complete": m.term_index_complete(),
            }),
        })
    }

    fn layout(st: &Supertable) -> (u64, bool) {
        let v = term_index_layout(&st.reader().expect("reader")).expect("layout");
        (
            v["layers"].as_u64().expect("an index"),
            v["complete"].as_bool().expect("complete flag"),
        )
    }

    #[test]
    fn graft_with_zero_fold_cap_stacks_layers_and_completes_the_index() {
        // Four layers each stays under the eight a fold needs; the eight stacked
        // by the graft fold whenever folds may run.
        let (dst_dir, dst) = table("a", 4);
        let (src_dir, src) = table("b", 4);
        let (dst_layers, _) = layout(&dst);
        let (src_layers, src_complete) = layout(&src);
        assert!(
            dst_layers > 1 && src_layers > 1 && src_complete,
            "multi-layer inputs: {dst_layers}, {src_layers}"
        );

        let frozen = freeze(&src).expect("freeze");
        let reader = src.reader().expect("reader");
        let objects = objects_to_copy(&dst, &reader, &frozen, true).expect("objects");
        assert!(objects.spliceable && !objects.term_index.is_empty());
        for key in objects
            .superfiles
            .iter()
            .map(|(k, _)| k)
            .chain(&objects.term_index)
        {
            let to = dst_dir.path().join(key);
            create_dir_all(to.parent().expect("parent")).expect("mkdir");
            copy(src_dir.path().join(key), to).expect("copy");
        }
        let report = graft(&dst, &reader, &frozen, true).expect("graft");
        assert!(report.term_index_spliced);
        assert_eq!(
            layout(&dst),
            (dst_layers + src_layers, true),
            "no fold ran and the index is complete"
        );

        // Every grafted row is found through the stacked index.
        let hits = dst
            .reader()
            .expect("reader")
            .token_match("title", "shared", BoolMode::Or)
            .expect("search");
        assert_eq!(hits.len(), 8 * 50);

        // The next optimize folds them.
        dst.refresh_term_index_sync(max_merge_input_bytes(&CompactionSettings::default()))
            .expect("refresh");
        let (layers, complete) = layout(&dst);
        assert!(
            layers < dst_layers + src_layers && complete,
            "folded: {layers}"
        );
    }
}
