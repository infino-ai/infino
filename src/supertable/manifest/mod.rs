// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! In-memory manifest types: `ManifestSnapshot`, `SuperfileEntry`,
//! `VectorSummary`. Per-column skip stats live on `SuperfileEntry` as
//! `HashMap<FieldId, ScalarStatsAgg>` (scalar) and
//! `HashMap<FieldId, FtsSummaryAgg>` (FTS).
//!
//! `ManifestSnapshot` is the single immutable point-in-time view of which
//! superfiles exist. `Supertable` holds the current manifest behind
//! an `ArcSwap<ManifestSnapshot>`; commits build a new `ManifestSnapshot` (superfiles:
//! old + new) and atomically swap it in. Readers
//! `ArcSwap::load_full` once at construction to pin a snapshot for
//! the lifetime of their queries.
//!
//! ## Construction is copy-on-write
//!
//! `ManifestSnapshot::with_appended` clones the outer `Vec` and shares each
//! existing `Arc<SuperfileEntry>` between the old and new manifests,
//! so the only per-commit allocation is the new entries plus the
//! `Vec` header. `ManifestSnapshot` itself is immutable — never mutated in
//! place — which is what makes lock-free reader-writer isolation
//! possible.

pub mod aggregates;
pub mod bloom;
pub mod commit;
pub mod disk_cache;
pub mod encoding;
pub mod hll;
pub mod list;
pub mod list_prune;
pub mod options_hash;
pub mod part;
pub mod partition;
pub mod rollups;
pub mod summaries;
pub(crate) mod term_index;
use arrow_schema::Schema;
use term_index::{GoneObjects, PermanentLoadFailure, TermIndex, TermIndexError};

use crate::{
    superfile::{
        builder::{BuilderOptions, FLAGS_COLUMN, FtsConfig},
        fts::{analysis::chain_tokenizer, tokenize::Tokenizer},
        vector::builder::VectorConfig,
    },
    supertable::options::{builder_options_for, keeps_flag_index},
};

pub mod term_range;

use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    f32::consts::PI,
    fmt::{self, Display},
    num::NonZeroUsize,
    ops::Deref,
    ptr,
    sync::{
        Arc, OnceLock, PoisonError,
        atomic::{self, AtomicBool},
    },
    thread::available_parallelism,
    time::Duration,
};

use arrow::compute::kernels::aggregate as agg;
use arrow_array::*;
use arrow_schema::{DataType, TimeUnit};
use bytes::Bytes;
use dashmap::{DashMap, DashSet};
use datafusion::scalar::ScalarValue;
use futures::{
    future,
    future::join_all,
    stream,
    stream::{StreamExt, TryStreamExt},
};
/// Re-export the per-column skip aggregates so callers can refer to them as
/// `manifest::ScalarStatsAgg` / `manifest::FtsSummaryAgg` (the value types of
/// `SuperfileEntry.scalar_stats` / `SuperfileEntry.fts_summary`).
pub use list::{FtsSummaryAgg, GlobalVectorIndex, RoutingRef, ScalarStatsAgg};
use rayon::{ThreadPool, prelude::*};
use roaring::RoaringBitmap;
use rustc_hash::FxHashSet;
/// One column's statistics read in place, from a decoded map or a section
/// row: the one access path the pruner, the planner and the commit share.
pub use summaries::ColumnStats;
pub(crate) use summaries::{FoldedStats, SlimColumnStats};
use tokio::{
    join,
    runtime::{Handle, RuntimeFlavor},
    sync::{Mutex, OnceCell},
    task::{JoinError, block_in_place, spawn, spawn_blocking},
};
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, warn};
use uuid::Uuid;
use xxhash_rust::xxh3::xxh3_64;

use super::options::{KeepBetweenQueries, SupertableOptions};
use crate::{
    runtime_bridge::{carry_span, off_the_worker},
    runtime_metrics::op_stats::{self, attached},
    storage::{StorageError, StorageProvider},
    superfile::{
        fts::reader::ColumnLengthStats,
        vector::{
            distance::{
                CENTROID_ASSIGN_ROWS_PER_TASK, COSINE_DISTANCE_BASE, L2_CROSS_TERM_COEFF, Metric,
                all_centroid_scores_transposed, distance, dot, insert_ranked,
                nearest_k_centroids_transposed, nearest_k_centroids_transposed_rows,
                transpose_centroids_cluster_major,
            },
            layout::VectorLayout,
            quant::BitQuantizer,
            rotation::RandomRotation,
        },
    },
    supertable::{
        CommitError,
        error::{ManifestError, UnknownOutcome},
        idempotency::{self, IdempotencyToken, OwnedToken, TokenStatus},
        manifest::{
            commit::{
                EncodedPart, PointerFile, frame_content_size, manifest_uri, part_uri, read_pointer,
                translate_contention, write_manifest, write_object_bytes, write_pointer,
            },
            disk_cache::{KeptWhole, MetadataDiskCache},
            encoding::{SummaryWireMode, decode_constant_columns, encode_constant_columns},
            list::{
                FORMAT_VERSION as LIST_FORMAT_VERSION, ListLineage, Manifest, ManifestPartEntry,
                PartitionStrategy, decode_lineage,
            },
            part::{ContentHash, ManifestPart, OpenBlobBudget, PartId, share_physical_schemas},
            partition::{assign_partition, encode_partition_key},
            rollups::{Rollups, RollupsAt, RollupsError, RollupsRef, rollups_uri},
            summaries::{
                HEADER_BYTES, HeldGroups, SummariesError, SummariesRef, SummariesSection,
                head_length, rows_from_entries, summaries_uri,
            },
        },
        query::{
            hierarchical_iter,
            prune::{PruneLeaf, keep_parts_for_all},
        },
        reader_cache::disk::HeapBudget,
        schema::{FieldId, LegacyNames, PhysicalKind, PhysicalSchema, TableSchema},
        slow_vector_state,
    },
    utils::trace::{detail_span, record},
};

/// Object-store / LocalFS directory prefix under which committed superfile
/// bytes live (`<data>/seg-<id>.sf.parquet`, or `<data>/<stem>-<id>.sf.parquet`
/// for a superfile ingested with a source name). Shared by
/// [`SuperfileUri::storage_path`], [`SuperfileEntry::storage_path`] and the GC
/// live-set sweep so all three agree on the superfile namespace.
pub(crate) const SUPERFILE_DATA_DIR: &str = "data";

/// Extension every superfile object carries, in storage and in the disk cache alike. Shared by the
/// key builders and parsers below and by the GC sweep, which tells a superfile apart by it.
pub(crate) const SUPERFILE_KEY_SUFFIX: &str = ".sf.parquet";

/// Extra extension an in-flight cold-fetch tempfile carries on top of [`SuperfileUri::cache_filename`];
/// the file is atomically renamed to the bare name once complete.
pub(crate) const CACHE_TMP_EXTENSION: &str = ".tmp";

/// Extra extension a disk-cache copy carries when its vector blob was left out, so the bare name
/// always means a complete file.
pub(crate) const CACHE_HOLE_EXTENSION: &str = ".hole";

/// Characters a hyphenated uuid renders to (`8-4-4-4-12`). The fixed width
/// is what makes the `<stem>-<uuid>` key grammar unambiguous whatever the
/// stem contains: the uuid is always the last this many bytes of the body.
pub(crate) const UUID_TEXT_LEN: usize = 36;

/// Longest stem a source name contributes to an object key. Object stores
/// allow keys of a kilobyte, so this is not a storage limit; it keeps the key
/// legible and bounds what a pathological source name can put in it.
pub const MAX_STEM_CHARS: usize = 64;

/// Legacy storage-subtree prefix for the hidden vector-index sibling
/// supertable — the commit-time default stamped when a vector table's
/// manifest carries no explicit prefix. New tables generate a unique
/// prefix at create; this constant only keeps pre-prefix tables readable.
pub(crate) const DEFAULT_VECTOR_INDEX_PREFIX: &str = "_vector_index";

/// Most encoded bytes [`RebuiltParts`] keeps. The bytes are shared with the
/// attempt that wrote them, so what this bounds is how much stays alive
/// between attempts. A part past it is rebuilt on each attempt, as before.
const REBUILT_PARTS_MAX_BYTES: usize = 256 * 1024 * 1024;

/// One immutable point-in-time view of the supertable.
///
/// **Construction is copy-on-write.** Adding a superfile via
/// [`ManifestSnapshot::with_appended`] returns a new `ManifestSnapshot` whose
/// `superfiles` is `Vec::clone()` + new entries appended; the original
/// `ManifestSnapshot`'s `superfiles` is unchanged. `Arc<SuperfileEntry>` shares
/// the underlying entries between the old and new manifests so the
/// only per-commit allocation is the outer `Vec` and the new
/// entries themselves.
///
/// **Reader isolation.** Readers `ArcSwap::load_full` an
/// `Arc<ManifestSnapshot>` at construction and hold it for their lifetime.
/// New commits don't affect them. Old manifests are dropped
/// automatically once no reader holds an Arc to them.
///
/// `ManifestSnapshot` is the outer hierarchical wrapper (it adds the
/// `list` / `parts` / `loader` persistence-side fields);
/// `SuperfileList` is the flat in-process view that `ManifestSnapshot`
/// derefs to, so callers can access `.manifest_id`,
/// `.superfiles[i]`, `.n_docs_total()` etc. directly through a
/// `ManifestSnapshot`.
#[derive(Debug, Clone)]
pub struct SuperfileList {
    /// Monotonic point-in-time identifier. Starts at 0 (empty
    /// initial manifest from `Supertable::create`); each commit
    /// derives `manifest_id = old.next_manifest_id()` — normally
    /// `old.manifest_id + 1`, past that when a crash-orphaned list
    /// occupies an id (ids may gap; readers follow the pointer, never
    /// id arithmetic). No separate counter or atomic is needed: within
    /// a process, commits publish one at a time (an exclusive writer,
    /// or a shared append on its turn in the append queue), and across
    /// processes the pointer compare-and-swap refuses all but one.
    pub manifest_id: u64,
    /// Pointer back to the immutable per-supertable configuration.
    /// Same Arc across all manifests of one supertable.
    pub options: Arc<SupertableOptions>,
    /// Append-only list of superfile entries. Each entry's `Arc`-share
    /// is what makes the copy-on-write per-commit construction
    /// cheap.
    pub superfiles: Vec<Arc<SuperfileEntry>>,
    /// Hidden vector-index sibling prefix. Set at create before the
    /// first manifest list is persisted; cleared once loaded from list.
    pub(crate) vector_index_storage_prefix: Option<String>,
    /// In-memory only — never persisted. Minimum id the next successor
    /// manifest may take. The OCC retry loop raises it past a manifest list
    /// left orphaned by a writer that crashed between its list PUT and its
    /// pointer CAS: the orphaned object occupies its id (lists are
    /// conditional-create and never overwritten), so re-deriving the same
    /// id can never publish. 0 means unconstrained.
    pub(crate) next_manifest_id_floor: u64,
}

/// `items` with every repeat of a superfile id dropped, keeping the
/// first-listed copy.
///
/// A manifest can list one superfile twice when an earlier engine committed
/// the same append twice. Maintenance reads such a manifest through this, so
/// each superfile is taken once:
///  - the drain indexes its rows once, whatever its batch size.
///  - a merge reads its rows once. With both copies, a multi-cell merge fails
///    on the repeated row ids and the other merges copy them twice.
///  - the merge commit removes it by id, which drops both copies and repairs
///    the manifest.
///  - the kept copy is the earlier one, so it carries the earlier
///    `birth_version`, the one the drain watermark saw first.
pub(crate) fn listed_once<T>(
    items: impl IntoIterator<Item = T>,
    id: impl Fn(&T) -> Uuid,
) -> impl Iterator<Item = T> {
    let mut seen = FxHashSet::default();
    items.into_iter().filter(move |item| seen.insert(id(item)))
}

/// One part's per-FTS-column length totals; `None` when unknown.
type PartLengthTotals = Option<Arc<BTreeMap<FieldId, ColumnLengthStats>>>;

/// The sum of `summaries`' length totals; `None` when any is unknown.
fn fold_length_stats<'a>(
    mut summaries: impl Iterator<Item = &'a FtsSummaryAgg>,
) -> Option<ColumnLengthStats> {
    summaries.try_fold(ColumnLengthStats::default(), |acc, summary| {
        ColumnLengthStats::fold(Some(acc), summary.length_stats)
    })
}

impl SuperfileList {
    /// Empty initial state at `manifest_id = 0`.
    pub fn empty(options: Arc<SupertableOptions>) -> Self {
        Self {
            manifest_id: 0,
            options,
            superfiles: Vec::new(),
            vector_index_storage_prefix: None,
            next_manifest_id_floor: 0,
        }
    }

    pub(crate) fn empty_with_vector_index_prefix(
        options: Arc<SupertableOptions>,
        vector_index_storage_prefix: Option<String>,
    ) -> Self {
        Self {
            manifest_id: 0,
            options,
            superfiles: Vec::new(),
            vector_index_storage_prefix,
            next_manifest_id_floor: 0,
        }
    }

    /// The id the next successor manifest takes: one past this manifest,
    /// unless `next_manifest_id_floor` was raised past a crash-orphaned
    /// manifest list occupying that id.
    pub(crate) fn next_manifest_id(&self) -> u64 {
        (self.manifest_id + 1).max(self.next_manifest_id_floor)
    }

    /// Build a successor SuperfileList with `new_entries` appended to
    /// the end of `superfiles`. Original is unchanged. `manifest_id`
    /// of the result is `self.next_manifest_id()`.
    pub fn with_appended(&self, new_entries: Vec<Arc<SuperfileEntry>>) -> Self {
        let mut superfiles = self.superfiles.clone();
        superfiles.extend(new_entries);
        Self {
            manifest_id: self.next_manifest_id(),
            options: self.options.clone(),
            superfiles,
            vector_index_storage_prefix: self.vector_index_storage_prefix.clone(),
            next_manifest_id_floor: self.next_manifest_id_floor,
        }
    }

    /// Total documents across all superfiles.
    pub fn n_docs_total(&self) -> u64 {
        self.superfiles.iter().map(|s| s.n_docs).sum()
    }
}

/// Parts that hold at least one superfile the term index routes the
/// query's term, prefix and `OR` leaves to, intersected across leaves as
/// the summary-based part prune is. A leaf the index cannot answer imposes
/// no constraint; `None` when no leaf was answered or a routed superfile
/// has no recorded smallest id, so the caller keeps its summary-based
/// choice.
/// A failed index read is an error.
async fn parts_holding_routed_superfiles(
    index: &TermIndex,
    list: &Manifest,
    leaves: &[PruneLeaf],
    snapshot: &ManifestSnapshot,
) -> Result<Option<HashSet<PartId>>, TermIndexError> {
    let mut kept: Option<HashSet<PartId>> = None;
    for leaf in leaves {
        // A part may hold files written without the flag index, which the term index lists
        // with no flag terms: only each file's own summary can rule them out.
        if leaf.names_flags() {
            continue;
        }
        let Some(routed) = index.route_leaf(leaf, snapshot).await? else {
            continue;
        };
        let Some(id_mins) = sorted_id_mins(index, &routed) else {
            return Ok(None);
        };
        let parts: HashSet<PartId> = parts_covering(&list.parts, &id_mins).collect();
        kept = Some(match kept {
            None => parts,
            Some(existing) => existing.intersection(&parts).copied().collect(),
        });
    }
    Ok(kept)
}

/// The smallest id of each of `superfiles`, sorted, as the term index
/// records them; `None` when it records none for one of them.
fn sorted_id_mins<'a>(
    index: &TermIndex,
    superfiles: impl IntoIterator<Item = &'a Uuid>,
) -> Option<Vec<i128>> {
    let mut id_mins: Vec<i128> = superfiles
        .into_iter()
        .map(|id| index.id_min_of(id))
        .collect::<Option<_>>()?;
    id_mins.sort_unstable();
    Some(id_mins)
}

/// The manifest parts [`ManifestSnapshot::listed_of`] reads on a lazily
/// loaded manifest, which holds only the parts read so far.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PartScope<'a> {
    /// Every part.
    Every,
    /// The parts written after the manifest with this id. A commit stamps
    /// its superfiles with a birth version past its base's id, and a part's
    /// list entry records the newest birth version among its superfiles, so
    /// a superfile published after that manifest is in a part whose newest
    /// is past it. A part whose entry records no birth versions is read.
    WrittenAfter(u64),
    /// The parts whose id range covers one of these sorted row ids. A
    /// superfile holding one of them is in such a part, as a part's id range
    /// spans its superfiles'.
    Covering(&'a [i128]),
}

/// The parts whose id range holds at least one of `sorted_id_mins`: the
/// only parts a superfile with one of those smallest ids can live in.
fn parts_covering<'a>(
    parts: &'a [ManifestPartEntry],
    sorted_id_mins: &'a [i128],
) -> impl Iterator<Item = PartId> + 'a {
    parts
        .iter()
        .filter(|p| {
            let (lo, hi) = p.id_range;
            let i = sorted_id_mins.partition_point(|m| *m < lo);
            sorted_id_mins.get(i).is_some_and(|m| *m <= hi)
        })
        .map(|p| p.part_id)
}

/// The hierarchical manifest. Outer wrapper around the
/// [`SuperfileList`] (flat in-process view) plus the
/// persistence-side metadata:
///
/// - `list`: the [`Manifest`] when this manifest was loaded
///   from / persisted to storage. `None` for in-process-only
///   supertables (no storage attached).
/// - `parts`: per-part lazy-load cache. `OnceCell` per part
///   coalesces concurrent `part(id)` calls into a single
///   `StorageProvider::get` — 100 query tasks on a cold part
///   issue exactly one load.
/// - `loader`: pulls part bytes through the storage provider
///   and verifies content hash. `None` when no storage is
///   attached (the in-process-only path).
///
/// `Deref` exposes the [`SuperfileList`] fields directly so
/// `manifest.manifest_id`, `manifest.superfiles[i]`,
/// `manifest.n_docs_total()` etc. work through a `ManifestSnapshot`
/// reference.
///
/// [`Manifest`]: list::Manifest
pub struct ManifestSnapshot {
    superfile_list: SuperfileList,
    list: Option<Manifest>,
    parts: DashMap<PartId, Arc<OnceCell<Arc<ManifestPart>>>>,
    loader: Option<Arc<ManifestPartLoader>>,
    /// Stamped partition strategy before the first list lands, or
    /// when updating strategy without rebuilding options.
    stamped_partition_strategy: Option<PartitionStrategy>,
    /// Stamped global vector grid before the first list lands (mirrors
    /// `stamped_partition_strategy`): the user commit bootstraps the grid into
    /// this on the first commit-with-vectors, and `update` reads it back via
    /// [`ManifestSnapshot::get_global_vector_index`] to persist it into the new list.
    stamped_global_vector_index: Option<list::GlobalVectorIndex>,
    /// Stamped drained-version set before the (hidden) list lands. The drain
    /// advances this via [`ManifestSnapshot::with_drained_ranges`] and `update` reads
    /// it back via [`ManifestSnapshot::get_drained_ranges`] to persist it. Hidden
    /// manifest only.
    stamped_drained_ranges: Option<list::DrainedVersionRanges>,
    /// The schema a commit stamped before the first list write lands, and
    /// the in-memory table's only schema slot. Mirrors the other stamps.
    stamped_schema: Option<Arc<TableSchema>>,
    /// FTS length totals of parts whose list entry was written without
    /// them, keyed by part id. Filled on first need, so opening an older
    /// list loads no part. A part's content never changes, so successor
    /// snapshots share the map.
    derived_length_totals: Arc<DashMap<PartId, PartLengthTotals>>,
    /// Parts whose inline rollups [`Self::store_inline_rollups`] encoded
    /// and found under the inline cap, so a later commit leaves them
    /// without encoding them again. A part's rollups never change, so
    /// successor snapshots share the set, as they share
    /// `derived_length_totals`.
    inline_rollups_fit: Arc<DashSet<PartId>>,
    /// The superfile ids of each part a commit let go, in the part's order:
    /// written only by `update` for a decoded part it does not carry forward,
    /// and kept while that part stays let go. A refresh takes such a part from
    /// the flat view, instead of loading it again, when the part's content
    /// hash and these ids still match.
    let_go_members: Arc<PartMembers>,
}

/// Part id to the ids of the superfiles that part holds, in its order.
type PartMembers = HashMap<PartId, Arc<[Uuid]>>;

/// Each of `parts`' offset in a flat view that holds their entries in their
/// order, with its entry.
fn flat_offsets(parts: &[ManifestPartEntry]) -> HashMap<PartId, (usize, &ManifestPartEntry)> {
    let mut start = 0;
    parts
        .iter()
        .map(|entry| {
            let at = start;
            start += entry.n_superfiles as usize;
            (entry.part_id, (at, entry))
        })
        .collect()
}

/// The superfile ids `part` holds, in its order.
fn members_of(part: &ManifestPart) -> Arc<[Uuid]> {
    part.superfiles.iter().map(|e| e.superfile_id).collect()
}

impl fmt::Debug for ManifestSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ManifestSnapshot")
            .field("manifest_id", &self.superfile_list.manifest_id)
            .field("n_superfiles", &self.superfile_list.superfiles.len())
            .field("has_list", &self.list.is_some())
            .field(
                "n_parts",
                &self.list.as_ref().map(|l| l.parts.len()).unwrap_or(0),
            )
            .field("n_parts_loaded", &self.parts.len())
            .field("has_loader", &self.loader.is_some())
            .finish()
    }
}

impl Deref for ManifestSnapshot {
    type Target = SuperfileList;
    fn deref(&self) -> &Self::Target {
        &self.superfile_list
    }
}

impl ManifestSnapshot {
    /// The loader of this snapshot's parts and term index, when it has
    /// storage to load from.
    pub(crate) fn part_loader(&self) -> Option<&Arc<ManifestPartLoader>> {
        self.loader.as_ref()
    }

    pub fn new(
        manifest_id: u64,
        options: Arc<SupertableOptions>,
        superfile_list: Vec<Arc<SuperfileEntry>>,
        storage: Option<Arc<dyn StorageProvider>>,
        list: Option<Manifest>,
    ) -> Self {
        let superfile_list = SuperfileList {
            manifest_id,
            options,
            superfiles: superfile_list,
            vector_index_storage_prefix: None,
            next_manifest_id_floor: 0,
        };
        if let Some(storage) = storage
            && let Some(list) = list
        {
            let manifest_cache = superfile_list.options.metadata_disk_cache.clone();
            let loader = Arc::new(
                ManifestPartLoader::new_with_legacy_names(
                    Arc::clone(&storage),
                    &list,
                    manifest_cache,
                    false,
                    superfile_list.options.legacy_names(),
                )
                .keeping(superfile_list.options.keep_between_queries),
            );
            Self {
                superfile_list,
                list: Some(list),
                parts: DashMap::new(),
                loader: Some(loader),
                stamped_partition_strategy: None,
                stamped_global_vector_index: None,
                stamped_drained_ranges: None,
                stamped_schema: None,
                derived_length_totals: Default::default(),
                inline_rollups_fit: Default::default(),
                let_go_members: Default::default(),
            }
        } else {
            Self {
                superfile_list,
                list: None,
                parts: DashMap::new(),
                loader: None,
                stamped_partition_strategy: None,
                stamped_global_vector_index: None,
                stamped_drained_ranges: None,
                stamped_schema: None,
                derived_length_totals: Default::default(),
                inline_rollups_fit: Default::default(),
                let_go_members: Default::default(),
            }
        }
    }

    #[cfg(test)]
    pub fn new_from_superfiles(
        opts: Arc<SupertableOptions>,
        superfiles: Vec<Arc<SuperfileEntry>>,
    ) -> Self {
        ManifestSnapshot::empty(opts).with_appended(superfiles)
    }

    /// Empty initial manifest at `manifest_id = 0`. Used by
    /// `Supertable::create` when no storage is attached.
    pub fn empty(options: Arc<SupertableOptions>) -> Self {
        Self {
            superfile_list: SuperfileList::empty(options),
            list: None,
            parts: DashMap::new(),
            loader: None,
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        }
    }

    pub(crate) fn empty_with_vector_index_prefix(
        options: Arc<SupertableOptions>,
        vector_index_storage_prefix: Option<String>,
    ) -> Self {
        Self {
            superfile_list: SuperfileList::empty_with_vector_index_prefix(
                options,
                vector_index_storage_prefix,
            ),
            list: None,
            parts: dashmap::DashMap::new(),
            loader: None,
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        }
    }

    /// A *materialized* empty manifest at `manifest_id = 0`, ready to persist.
    /// Unlike [`Self::empty`] (which is in-process-only, `list: None`), this
    /// carries a `Some(list)`, so [`Self::write`] emits the initial (empty)
    /// manifest list + pointer. `Supertable::create` persists this on durable
    /// storage so the table is openable immediately — before its first append,
    /// after a reopen, or from another process — without shifting the
    /// `manifest_id` sequence (the first append still commits `manifest_id 1`).
    /// `vector_index_storage_prefix` is the hidden-sibling subtree the caller
    /// generated at create (`None` for tables without vector columns, and for
    /// the hidden sibling itself); `companions` likewise maps each hidden
    /// companion the caller created to its prefix (empty unless the table
    /// was declared with companions).
    pub(crate) fn materialized_empty_with_vector_index_prefix(
        options: Arc<SupertableOptions>,
        vector_index_storage_prefix: Option<String>,
        companions: BTreeMap<String, String>,
    ) -> Self {
        let strategy = options.effective_partition_strategy();
        let list = Self::build_list(
            &options,
            strategy,
            0,
            Vec::new(),
            vector_index_storage_prefix.clone(),
            companions,
            BTreeMap::new(),
            BTreeMap::new(),
        );
        let loader = options.storage.as_ref().map(|storage| {
            Arc::new(
                ManifestPartLoader::new_with_legacy_names(
                    storage.clone(),
                    &list,
                    options.metadata_disk_cache.clone(),
                    false,
                    options.legacy_names(),
                )
                .keeping(options.keep_between_queries),
            )
        });
        Self {
            superfile_list: SuperfileList::empty_with_vector_index_prefix(
                options,
                vector_index_storage_prefix,
            ),
            list: Some(list),
            parts: DashMap::new(),
            loader,
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        }
    }

    /// Build a manifest list from the supertable `options` at `manifest_id`,
    /// carrying `parts` and the tombstone-seq state. Shared by the commit path
    /// ([`Self::update`]), and the initial empty-manifest materialization
    /// ([`Self::materialized_empty_with_vector_index_prefix`]), so the
    /// options→list field mapping lives in one place.
    fn build_list(
        options: &SupertableOptions,
        strategy: PartitionStrategy,
        manifest_id: u64,
        parts: Vec<ManifestPartEntry>,
        vector_index_storage_prefix: Option<String>,
        companions: BTreeMap<String, String>,
        tombstone_seqs: BTreeMap<Uuid, u64>,
        superseded_cells: BTreeMap<Uuid, BTreeSet<u32>>,
    ) -> Manifest {
        Manifest {
            format_version: LIST_FORMAT_VERSION.into(),
            manifest_id,
            options_hash: options_hash::compute_options_hash(options, &strategy),
            schema: Some(Arc::clone(&options.table_schema)),
            id_column: options.id_column.clone(),
            commit_token: Uuid::new_v4(),
            parent_manifest_id: None,
            partition_strategy: strategy,
            vector_index_storage_prefix,
            companions,
            global_vector_index: None,
            drained_ranges: Default::default(),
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
            tombstone_seqs,
            superseded_cells,
            split_checks: BTreeMap::new(),
            idempotency: Default::default(),
        }
    }

    pub fn get_manifest_id(&self) -> u64 {
        self.superfile_list.manifest_id
    }

    /// This snapshot's list id, the id it was built on, and its commit token;
    /// `None` for an in-process manifest, which persists no list.
    pub(crate) fn lineage(&self) -> Option<ListLineage> {
        self.list.as_ref().map(ListLineage::of)
    }

    pub fn get_next_manifest_id(&self) -> u64 {
        self.superfile_list.next_manifest_id()
    }

    /// The table's schema: the list's document when the list carries one,
    /// else the one the options derive from the creation record.
    pub(crate) fn table_schema(&self) -> Arc<TableSchema> {
        self.list
            .as_ref()
            .and_then(|l| l.schema.clone())
            .or_else(|| self.stamped_schema.clone())
            .unwrap_or_else(|| Arc::clone(&self.superfile_list.options.table_schema))
    }

    /// This snapshot with `schema` as the table's schema. Mirrors
    /// [`ManifestSnapshot::with_global_vector_index`]: the list's document
    /// when a list exists, and the in-memory stamp before one does.
    pub(crate) fn with_schema(&self, schema: Arc<TableSchema>) -> Self {
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            list.schema = Some(Arc::clone(&schema));
            list
        });
        Self {
            superfile_list: self.superfile_list.clone(),
            list: new_list,
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: Some(schema),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// The stable id of `column` in this snapshot's table: a user column's
    /// id, or [`FieldId::ID_COLUMN`] for the injected id column. `None` for
    /// a name the table does not have (callers treat that as "no stats").
    pub(crate) fn field_id(&self, column: &str) -> Option<FieldId> {
        if column == self.superfile_list.options.id_column {
            Some(FieldId::ID_COLUMN)
        } else if column == FLAGS_COLUMN {
            Some(FieldId::FLAGS)
        } else {
            self.table_schema().id_of(column)
        }
    }

    /// The term under which the flag index ([`FLAGS_COLUMN`]) holds the rows
    /// where `column` is true: its id, for a boolean column. `None` for any
    /// other column, and for one being converted to boolean: a superfile
    /// written before the conversion holds its old values, which have no
    /// flag terms.
    pub(crate) fn flag_id(&self, column: &str) -> Option<FieldId> {
        let schema = self.table_schema();
        let field = schema.field_named(column)?;
        (field.data_type == DataType::Boolean && field.converting_from.is_none())
            .then_some(field.id)
    }

    /// Whether every superfile holds the flag index ([`FLAGS_COLUMN`]), as
    /// its text summaries record. A file written before the index existed,
    /// or before the table had a boolean column, holds its flags only in
    /// their columns: until a rewrite derives the index for it, a flag
    /// filter is read from the columns by the scan, as it is on a table
    /// without the index. A lazily loaded view that lacks some files cannot
    /// vouch for them, so it answers no.
    pub(crate) fn flag_index_in_every_superfile(&self) -> bool {
        self.complete_flat_superfiles().is_some_and(|all| {
            all.iter()
                .all(|entry| entry.fts_summary.contains_key(&FieldId::FLAGS))
        })
    }

    /// Whether this table's superfiles keep the flag index
    /// ([`FLAGS_COLUMN`]; see [`keeps_flag_index`]).
    pub(crate) fn keeps_flag_index(&self) -> bool {
        keeps_flag_index(
            &self
                .table_schema()
                .scalar_schema(&self.superfile_list.options.id_column),
        )
    }

    /// Every live column in declared order, unstamped.
    pub(crate) fn user_schema(&self) -> Arc<Schema> {
        self.table_schema().user_schema()
    }

    /// The id column followed by every column the Parquet body may hold.
    pub(crate) fn scalar_schema(&self) -> Arc<Schema> {
        self.table_schema()
            .scalar_schema(&self.superfile_list.options.id_column)
    }

    /// Exactly the columns a superfile's Parquet body holds.
    pub(crate) fn stored_schema(&self) -> Arc<Schema> {
        self.table_schema()
            .stored_schema(&self.superfile_list.options.id_column)
    }

    /// [`Self::stored_schema`] with a search's trailing `score`: what a
    /// search's projection names columns of.
    pub(crate) fn scored_schema(&self) -> Arc<Schema> {
        self.table_schema()
            .scored_schema(&self.superfile_list.options.id_column)
    }

    /// The full-text index configs of this snapshot's schema.
    pub(crate) fn fts_configs(&self) -> Vec<FtsConfig> {
        self.table_schema().fts_configs()
    }

    /// The vector index configs of this snapshot's schema.
    pub(crate) fn vector_configs(&self) -> Vec<VectorConfig> {
        self.table_schema().vector_configs()
    }

    /// The analyzer chain of the full-text column `column`, or `None` when
    /// the column carries no full-text index.
    pub(crate) fn try_fts_tokenizer_for(&self, column: &str) -> Option<Arc<dyn Tokenizer>> {
        if column == FLAGS_COLUMN {
            let flags = FtsConfig::flags();
            return Some(chain_tokenizer(
                flags.analyzer,
                flags.stopwords,
                flags.stemmer,
            ));
        }
        self.table_schema().fts_tokenizer_for(column)
    }

    /// Builder options for a superfile written under this snapshot's
    /// schema.
    pub(crate) fn builder_options(&self) -> BuilderOptions {
        builder_options_for(&self.table_schema(), &self.superfile_list.options)
    }

    /// Derives the FTS length totals of every part whose list entry was
    /// written without them, so [`Self::fts_length_stats`] and
    /// [`Self::fts_corpus_stats`] can answer. A part already resident is
    /// read from its cell; any other is read through the loader without
    /// being cached, so a handle keeps no extra part resident. The next
    /// commit persists what this derived. A no-op once every entry has
    /// totals, and on a table without FTS columns.
    pub(crate) async fn derive_length_totals(&self) -> Result<(), ManifestLoadError> {
        let missing: Vec<PartId> = self
            .get_all_list_entries()
            .iter()
            .filter(|entry| {
                entry.fts_length_totals.is_none()
                    && !self.derived_length_totals.contains_key(&entry.part_id)
            })
            .map(|entry| entry.part_id)
            .collect();
        if missing.is_empty() || self.fts_configs().is_empty() {
            return Ok(());
        }
        let loader = self
            .loader
            .as_ref()
            .ok_or(ManifestLoadError::NoLoaderAttached)?;
        let loads = missing
            .iter()
            .map(|id| {
                let resident = self
                    .parts
                    .get(id)
                    .and_then(|cell| cell.value().get().cloned());
                async move {
                    match resident {
                        Some(part) => Ok(part),
                        None => loader.load(*id).await,
                    }
                }
            })
            .collect();
        for (id, part) in missing.iter().zip(load_parts_bounded(loads).await) {
            self.derived_length_totals.insert(
                *id,
                aggregates::fts_length_totals(&part?.superfiles).map(Arc::new),
            );
        }
        Ok(())
    }

    /// `entry`'s FTS length totals: recorded on the entry, or derived by
    /// [`Self::derive_length_totals`]. `None` when neither has them.
    fn part_length_totals(&self, entry: &ManifestPartEntry) -> PartLengthTotals {
        self.with_part_length_totals(entry, |totals| totals.cloned())
    }

    /// Calls `f` with `entry`'s FTS length totals, borrowed: recorded on
    /// the entry, or derived. A callback because the derived totals sit
    /// behind a map guard that cannot be returned.
    fn with_part_length_totals<R>(
        &self,
        entry: &ManifestPartEntry,
        f: impl FnOnce(Option<&Arc<BTreeMap<FieldId, ColumnLengthStats>>>) -> R,
    ) -> R {
        match &entry.fts_length_totals {
            Some(totals) => f(Some(totals)),
            None => match self.derived_length_totals.get(&entry.part_id) {
                Some(derived) => f(derived.value().as_ref()),
                None => f(None),
            },
        }
    }

    /// One FTS column's length statistics over the whole table: the
    /// documents that carry tokens and their token total. `None` when any
    /// contributor's totals are unknown, since a partial sum would describe
    /// some other corpus.
    pub fn fts_length_stats(&self, column: &str) -> Option<ColumnLengthStats> {
        self.table_length_stats(self.field_id(column)?)
    }

    /// Read from the list's per-part totals (see
    /// [`ManifestPartEntry::fts_length_totals`]) and those
    /// [`Self::derive_length_totals`] filled in, so no part has to be
    /// resident. A manifest without parts (in-process, or a hidden vector
    /// index) keeps every superfile resident, and those are folded instead.
    fn table_length_stats(&self, column: FieldId) -> Option<ColumnLengthStats> {
        let parts = self.get_all_list_entries();
        if parts.is_empty() {
            return fold_length_stats(
                self.superfiles
                    .iter()
                    .filter_map(|sf| sf.fts_summary.get(&column)),
            );
        }
        parts
            .iter()
            .try_fold(ColumnLengthStats::default(), |mut acc, part| {
                if let Some(stats) = self.part_column_length(part, column)? {
                    acc.merge_with(&stats);
                }
                Some(acc)
            })
    }

    /// One column's totals for `entry`, without copying the part's map.
    /// Outer `None`: the part's totals are unknown. Inner `None`: the part
    /// has no tokens in this column.
    fn part_column_length(
        &self,
        entry: &ManifestPartEntry,
        column: FieldId,
    ) -> Option<Option<ColumnLengthStats>> {
        self.with_part_length_totals(entry, |totals| totals.map(|t| t.get(&column).copied()))
    }

    /// [`Self::fts_length_stats`] for every FTS column, less the superfiles
    /// a compaction `replaces` (none for an append), keyed by column name;
    /// columns without complete totals are absent. What a writer hands the
    /// new file's builder so it bakes the table-wide average rather than
    /// its own.
    pub fn fts_corpus_stats(
        &self,
        replaces: &[Arc<SuperfileEntry>],
    ) -> HashMap<String, ColumnLengthStats> {
        self.fts_configs()
            .into_iter()
            .filter_map(|fc| {
                let id = self.field_id(&fc.column)?;
                let replaced =
                    fold_length_stats(replaces.iter().filter_map(|sf| sf.fts_summary.get(&id)))?;
                let kept = self.table_length_stats(id)?.without(&replaced)?;
                Some((fc.column, kept))
            })
            .collect()
    }

    pub fn get_opts(&self) -> Arc<SupertableOptions> {
        self.superfile_list.options.clone()
    }

    pub fn get_partition_strategy(&self) -> list::PartitionStrategy {
        self.partition_strategy()
            .cloned()
            .unwrap_or_else(|| self.superfile_list.options.effective_partition_strategy())
    }

    /// Borrow the resident partition strategy when one is stamped or listed.
    ///
    /// Prefer this on the query path over [`Self::get_partition_strategy`]: a
    /// `VectorCell` strategy owns [`ClusterCentroids`], and cloning it drops
    /// (or re-copies) the transposed SIMD cache used by cell ranking.
    ///
    /// This is also the ONLY correct signal for "does hidden VectorCell
    /// semantics apply here" (membership in the slow-CAS blob, no manifest
    /// parts, split/merge maintenance). Never key such gates on
    /// `SupertableOptions::partition_strategy`: options are a
    /// construction-time snapshot, and a hidden handle built at table
    /// `create` carries `None` there for its whole process lifetime — no
    /// user manifest existed to bootstrap a grid from, and nothing updates
    /// the options after the first drain locks VectorCell into the
    /// manifest. Options-keyed gates therefore behave differently in
    /// create-era and reopened processes; one such gate let a membership
    /// commit clear the slow-state ref without restamping it, publishing a
    /// hidden manifest whose membership was durably empty.
    pub(crate) fn partition_strategy(&self) -> Option<&list::PartitionStrategy> {
        self.stamped_partition_strategy
            .as_ref()
            .or_else(|| self.list.as_ref().map(|l| &l.partition_strategy))
    }

    /// [`CellRoutingParams`] from a `VectorCell` strategy, without cloning
    /// the cell-centroid grid.
    pub(crate) fn vector_cell_routing(&self) -> Option<list::CellRoutingParams> {
        match self.partition_strategy() {
            Some(list::PartitionStrategy::VectorCell { routing, .. }) => Some(*routing),
            _ => None,
        }
    }

    /// Borrow the `VectorCell` centroid grid when it matches `column`.
    pub(crate) fn vector_cell_clusters(&self, column: &str) -> Option<&ClusterCentroids> {
        match self.partition_strategy() {
            Some(list::PartitionStrategy::VectorCell {
                column: cell_column,
                clusters,
                ..
            }) if cell_column == column => Some(clusters),
            _ => None,
        }
    }

    /// The global vector cell-index grid this (user) table owns, or `None`
    /// before the first commit-with-vectors. Honors the in-memory stamp set by
    /// [`ManifestSnapshot::with_global_vector_index`] before the first list lands, then
    /// the persisted list.
    ///
    /// Cloning cost: this returns an owned [`list::GlobalVectorIndex`]. The
    /// query path must use [`Self::global_vector_index`] instead so the
    /// transposed centroid cache stays resident across warm queries.
    pub fn get_global_vector_index(&self) -> Option<list::GlobalVectorIndex> {
        self.global_vector_index().cloned()
    }

    /// Borrow the global vector cell-index (no clone — keeps the transposed
    /// SIMD cache warm on the query path).
    pub(crate) fn global_vector_index(&self) -> Option<&list::GlobalVectorIndex> {
        self.stamped_global_vector_index.as_ref().or_else(|| {
            self.list
                .as_ref()
                .and_then(|l| l.global_vector_index.as_ref())
        })
    }

    /// Drained user commit-versions recorded on this (hidden) manifest. Honors
    /// the in-memory stamp set by [`ManifestSnapshot::with_drained_ranges`] before the
    /// first list lands, then the persisted list. Empty by default.
    pub fn get_drained_ranges(&self) -> list::DrainedVersionRanges {
        if let Some(d) = &self.stamped_drained_ranges {
            return d.clone();
        }
        self.list
            .as_ref()
            .map(|l| l.drained_ranges.clone())
            .unwrap_or_default()
    }

    pub fn get_num_parts(&self) -> usize {
        self.list.as_ref().map(|l| l.parts.len()).unwrap_or(0)
    }

    /// Parts held decoded. Parts a lazy handle has not read, and parts a
    /// refresh took from the flat view, have an empty cell and are not counted.
    pub fn get_num_parts_loaded(&self) -> usize {
        self.parts
            .iter()
            .filter(|kv| kv.value().get().is_some())
            .count()
    }

    pub fn is_in_process_only(&self) -> bool {
        self.list.is_none()
    }

    /// Return the resident flat membership only when it is known complete.
    ///
    /// In-process manifests are always flat. Part-backed user manifests are
    /// complete when the resident entry count equals the sum recorded in the
    /// list. A loaded slow-state blob is authoritative by construction:
    /// [`Manifest::load`] either hydrates it completely or fails.
    pub(crate) fn complete_flat_superfiles(&self) -> Option<&[Arc<SuperfileEntry>]> {
        match self.list.as_ref() {
            None => Some(&self.superfile_list.superfiles),
            Some(list) if list.slow_vector_state_uri.is_some() => {
                Some(&self.superfile_list.superfiles)
            }
            Some(list) => {
                let expected: u64 = list.parts.iter().map(|entry| entry.n_superfiles).sum();
                (self.superfile_list.superfiles.len() as u64 == expected)
                    .then_some(self.superfile_list.superfiles.as_slice())
            }
        }
    }

    /// Every superfile of the table from memory, with no I/O: the flat view
    /// when it is complete, otherwise the list's parts in order when every
    /// one of them is already loaded. `None` while any part is unloaded.
    pub(crate) fn resident_superfiles(&self) -> Option<Cow<'_, [Arc<SuperfileEntry>]>> {
        if let Some(all) = self.complete_flat_superfiles() {
            return Some(Cow::Borrowed(all));
        }
        let list = self.list.as_ref()?;
        let mut all = Vec::new();
        for entry in &list.parts {
            all.extend(
                self.get_cached_part_by_id(&entry.part_id)?
                    .superfiles
                    .iter()
                    .cloned(),
            );
        }
        Some(Cow::Owned(all))
    }

    pub(crate) fn vector_index_storage_prefix(&self) -> Option<&str> {
        if let Some(list) = self.list.as_ref()
            && let Some(prefix) = list.vector_index_storage_prefix.as_deref()
        {
            return Some(prefix);
        }
        self.superfile_list.vector_index_storage_prefix.as_deref()
    }

    /// The hidden companions recorded on this manifest's list, purpose to
    /// storage prefix. Only a durable table has any: a companion is created
    /// on storage, so an in-process-only manifest (no list) records none.
    pub(crate) fn companions(&self) -> BTreeMap<String, String> {
        self.list
            .as_ref()
            .map(|list| list.companions.clone())
            .unwrap_or_default()
    }

    /// The prefix this manifest records for the companion of `purpose`.
    pub(crate) fn companion_prefix(&self, purpose: &str) -> Option<&str> {
        self.list
            .as_ref()
            .and_then(|list| list.companions.get(purpose))
            .map(String::as_str)
    }

    /// This snapshot, id unchanged, with the companion of `purpose`
    /// recorded at `prefix` when the list records no companion of that
    /// purpose, so the next commit writes it. A purpose already recorded is
    /// kept as it is.
    pub(crate) fn with_companion(&self, purpose: &str, prefix: &str) -> Self {
        self.with_list_edited(false, |list| {
            list.companions
                .entry(purpose.to_owned())
                .or_insert_with(|| prefix.to_owned());
        })
    }

    fn stamp_vector_index_storage_prefix(&self, has_vector_columns: bool) -> Option<String> {
        if !has_vector_columns {
            return None;
        }
        if let Some(prefix) = self.vector_index_storage_prefix() {
            return Some(prefix.to_string());
        }
        Some(DEFAULT_VECTOR_INDEX_PREFIX.to_string())
    }

    pub fn get_cached_part_by_id(&self, part_id: &PartId) -> Option<Arc<ManifestPart>> {
        self.parts
            .get(part_id)
            .and_then(|cell| cell.value().get().cloned())
    }

    pub fn get_cached_part_by_list_idx(&self, idx: usize) -> Option<Arc<ManifestPart>> {
        let Some(list) = &self.list else {
            return None;
        };
        let part_id = list.parts[idx].part_id;
        self.get_cached_part_by_id(&part_id)
    }

    /// Load the committed manifest from storage.
    ///
    /// A genuinely absent pointer is [`ManifestLoadError::PointerNotFound`]:
    /// `Supertable::create` persists the initial (empty) pointer, so a
    /// registered table always has one. A missing pointer is therefore the
    /// open-or-create trigger for a never-created table, or a *lost* pointer
    /// on a created one — either way an error the caller sees, never a
    /// silently-empty table (which would mask committed-then-lost data). A
    /// *corrupt* pointer is a different error variant (`PointerParse`) and
    /// also propagates, so corruption is never masked.
    pub(crate) async fn load(
        current_manifest: Option<Arc<Self>>,
        storage: Arc<dyn StorageProvider>,
        options: Option<Arc<SupertableOptions>>,
    ) -> Result<Arc<Self>, ManifestLoadError> {
        // 1. Read the pointer file.
        let (pointer, _) = match read_pointer(storage.as_ref()).await? {
            Some(p) => p,
            None => return Err(ManifestLoadError::PointerNotFound),
        };
        Self::load_with_pointer(current_manifest, storage, options, pointer).await
    }

    /// The committed manifest's schema document, from the pointer and the
    /// list alone: no part, summaries section or rollup is read, so a
    /// describe costs the list whatever the table's width and superfile
    /// count. A load keeps every part's entries and each summaries
    /// section's header resident, which grows with the table's superfiles
    /// and columns — more than a describe of every table in a database can
    /// hold at once.
    ///
    /// `None` when the list carries no document (written before one was),
    /// for the caller to derive from the creation record as
    /// [`Self::table_schema`] does. An absent pointer is the error
    /// [`Self::load`] makes of it.
    pub(crate) async fn read_schema_document(
        storage: &dyn StorageProvider,
    ) -> Result<Option<Arc<TableSchema>>, ManifestLoadError> {
        let (pointer, _) = match read_pointer(storage).await? {
            Some(p) => p,
            None => return Err(ManifestLoadError::PointerNotFound),
        };
        let (list_bytes, _) = storage
            .get(&pointer.manifest_uri)
            .await
            .map_err(ManifestLoadError::Storage)?;
        list::decode_schema(&list_bytes).map_err(ManifestLoadError::ListParse)
    }

    /// [`Self::load`] with the pointer already in hand. Split out so
    /// the refresh path can read the pointer itself (conditionally,
    /// via [`probe_pointer`]) and still share the list + parts
    /// loading below.
    // The shared body of both load paths (`load` reads the pointer itself,
    // the refresh path probes it conditionally), so one span here covers
    // manifest load cost wherever it is paid. Cost scales with part count,
    // not table size — `parts` is the field that shows that.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            name = "manifest.load",
            skip_all,
            fields(
                manifest_id = pointer.manifest_id,
                list_bytes = tracing::field::Empty,
                parts = tracing::field::Empty,
                superfiles = tracing::field::Empty
            )
        )
    )]
    pub(crate) async fn load_with_pointer(
        current_manifest: Option<Arc<Self>>,
        storage: Arc<dyn StorageProvider>,
        options: Option<Arc<SupertableOptions>>,
        pointer: PointerFile,
    ) -> Result<Arc<Self>, ManifestLoadError> {
        if let Some(current_manifest) = &current_manifest
            && current_manifest.superfile_list.manifest_id >= pointer.manifest_id
        {
            // Pointer hasn't advanced past our in-memory state —
            return Err(ManifestLoadError::AlreadyLoaded);
        }

        // 2. Load + parse the manifest list.
        let (list_bytes, _) = storage
            .get(&pointer.manifest_uri)
            .await
            .map_err(ManifestLoadError::Storage)?;
        record("list_bytes", list_bytes.len() as u64);

        let options = if let Some(options) = options {
            options
        } else if let Some(current) = &current_manifest {
            current.options.clone()
        } else {
            return Err(ManifestLoadError::ContentHashMismatch {
                expected: "valid options".to_string(),
                actual: "None options".to_string(),
            });
        };
        let mut list = list::decode(&list_bytes, &options.legacy_names())
            .map_err(ManifestLoadError::ListParse)?;

        // Verify the caller's options match the
        // manifest's stamped digest. The all-zero stored
        // hash bypasses validation (legacy + synthetic
        // fixtures).
        if let Err(mismatch) =
            options_hash::verify_options_hash(&options, &list.partition_strategy, list.options_hash)
        {
            return Err(ManifestLoadError::ContentHashMismatch {
                expected: mismatch.expected,
                actual: mismatch.actual,
            });
        }

        // 3. Build the loader, superfiles & parts. Consumer memory mode
        //    loads each part's routing sibling (counts + 1-bit slab, no
        //    fp32) when the list stamps one — the user table's centroid
        //    payload stays in storage, mirroring the slow-blob sibling.
        let mut loader = ManifestPartLoader::new_with_legacy_names(
            Arc::clone(&storage),
            &list,
            options.metadata_disk_cache.clone(),
            options.summary_centroids_from_superfiles,
            options.legacy_names(),
        )
        .keeping(options.keep_between_queries)
        .after(
            current_manifest
                .as_ref()
                .and_then(|current| current.loader.as_deref()),
        );
        // A load keeps the snapshot it loads over as it is, with or without statistics (a statistics
        // read swaps the handle's snapshot in place, `with_statistics`); a first load follows the
        // open. Without them it reads no rollups and no summaries section.
        let statistics = current_manifest
            .as_ref()
            .map_or(options.load_statistics, |current| {
                current.statistics_loaded()
            });
        if statistics {
            // The rollups the list names but does not carry, read before any
            // reader or commit sees the entries.
            fill_rollups(
                &mut list,
                current_manifest
                    .as_ref()
                    .and_then(|current| current.list.as_ref()),
                &storage,
                options.metadata_disk_cache.as_ref(),
            )
            .await?;
        } else {
            loader = loader.without_statistics();
        }
        let loader = Arc::new(loader);
        let parts: DashMap<_, _> = DashMap::new();
        let mut all_superfiles: Vec<Arc<SuperfileEntry>> = Vec::new();
        // What the current manifest knows of the parts this list still names
        // stays known; the branches below add the parts they read.
        let mut let_go_members: PartMembers = current_manifest
            .as_ref()
            .map(|cur| {
                list.parts
                    .iter()
                    .filter_map(|e| {
                        let members = cur.let_go_members.get(&e.part_id)?;
                        Some((e.part_id, Arc::clone(members)))
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Slow-CAS hydration. When the list carries a slow-state ref (keyed
        // on presence, never table kind — the user table's slow section is
        // always `None`), the flat view comes from one content-addressed
        // blob instead of the part fan; parts stay lazily loadable for
        // maintenance. The ref survives list-only churn (deleted-id stamps)
        // and is cleared by every membership `update`, so ref-equality with
        // the current manifest proves membership is unchanged — reuse the
        // already-decoded entries with zero I/O. That reuse is what keeps
        // the centroid state memory-resident across manifest versions until
        // the drainer republishes.
        let expected_n_superfiles: Option<u64> = if list.slow_vector_state_uri.is_some() {
            None
        } else {
            Some(list.parts.iter().map(|e| e.n_superfiles).sum())
        };
        // Hydration precedence: (1) slow-ref reuse (zero I/O, zero decode;
        // membership unchanged by construction since every membership
        // `update` clears the ref — this keeps centroid state resident
        // across manifest churn until the drainer republishes);
        // (2) slow-state blob fetch (ref present, one GET);
        // (3) part loading (no ref — the user table always, and the
        //     hidden table mid-maintenance).
        let reused: Option<Vec<Arc<SuperfileEntry>>> = match (
            list.slow_vector_state_uri.as_deref(),
            list.slow_vector_state_content_hash,
        ) {
            (Some(uri), Some(hash)) => current_manifest.as_ref().and_then(|cur| {
                let same_ref = cur.list.as_ref().is_some_and(|cl| {
                    cl.slow_vector_state_uri.as_deref() == Some(uri)
                        && cl.slow_vector_state_content_hash == Some(hash)
                });
                let complete = expected_n_superfiles
                    .is_none_or(|expected| cur.superfile_list.superfiles.len() as u64 == expected);
                (same_ref && complete).then(|| cur.superfile_list.superfiles.clone())
            }),
            _ => None,
        };
        // No silent degradation: a list that carries a slow-state ref IS
        // the entry payload's address — if the blob fails to load, verify,
        // or agree with the list, that is corruption and the load fails
        // loudly. The part fan below serves only manifests without a ref
        // (the user table always; the hidden table mid-maintenance).
        let entries_reused = reused.is_some();
        let hydrated: Option<Vec<Arc<SuperfileEntry>>> = match reused {
            Some(entries) => Some(entries),
            None => match (
                list.slow_vector_state_uri.as_deref(),
                list.slow_vector_state_content_hash,
            ) {
                (Some(uri), Some(hash)) => {
                    // Two-object model: the primary blob is routing-shaped
                    // (counts + 1-bit admit slab, no fp32 — GiBs → MiBs at
                    // 100M docs) and EVERYONE hydrates from it; exact
                    // centroid scores come from the section.
                    let entries = slow_vector_state::load_state(
                        storage.as_ref(),
                        options.metadata_disk_cache.as_ref(),
                        uri,
                        &hash,
                        &options.legacy_names(),
                    )
                    .await
                    .map_err(|e| ManifestLoadError::SlowStateHydration(e.to_string()))?;
                    if let Some(expected) = expected_n_superfiles
                        && entries.len() as u64 != expected
                    {
                        return Err(ManifestLoadError::SlowStateHydration(format!(
                            "blob entry count {} != list total {expected}",
                            entries.len(),
                        )));
                    }
                    Some(entries)
                }
                _ => None,
            },
        };
        if let Some(entries) = hydrated {
            // Inherit any already-loaded part cells (maintenance reuse);
            // everything else stays an empty OnceCell for on-demand loads.
            for entry in &list.parts {
                let inherited = current_manifest
                    .as_ref()
                    .and_then(|cur| cur.parts.get(&entry.part_id).map(|kv| kv.value().clone()));
                parts.insert(
                    entry.part_id,
                    inherited.unwrap_or_else(|| Arc::new(OnceCell::new())),
                );
            }
            all_superfiles = entries;
        } else if let Some(current_manifest) = &current_manifest {
            // A part the current manifest holds decoded is taken as it is. A
            // part it has seen but let go is taken from its flat view, which
            // holds every part's entries in list order: a part's content
            // never changes under its id (a rewrite mints a new one), so
            // nothing is loaded again. Only a part this handle has never
            // seen is loaded (eagerly), or left for a read to load (lazily).
            // A record stands for a part only while its content hash, its
            // length and its ids match and its statistics read; otherwise the
            // part is loaded. Only a commit lets a part go, and a handle that
            // commits loads the full form, so a part taken this way has the
            // form a load would give it.
            let threshold = options.eager_load_threshold_parts as usize;
            let eager = list.parts.len() <= threshold;
            let flat = eager
                .then(|| current_manifest.complete_flat_superfiles())
                .flatten();
            // Where each of the current list's parts sits in its flat view,
            // worked out only once a part needs it.
            let mut offsets: Option<HashMap<PartId, (usize, &ManifestPartEntry)>> = None;
            let mut from_flat: HashMap<PartId, &[Arc<SuperfileEntry>]> = HashMap::new();
            let mut missing_part_ids = Vec::new();
            for entry in &list.parts {
                let existing = current_manifest
                    .parts
                    .get(&entry.part_id)
                    .map(|cell| cell.value().clone());
                if let Some(existing) = existing.filter(|cell| !eager || cell.get().is_some()) {
                    parts.insert(entry.part_id, existing);
                    continue;
                }
                let inherited = flat.and_then(|flat| {
                    let members = current_manifest.let_go_members.get(&entry.part_id)?;
                    let offsets = offsets.get_or_insert_with(|| {
                        flat_offsets(current_manifest.get_all_list_entries())
                    });
                    let &(start, held) = offsets.get(&entry.part_id)?;
                    let taken = flat.get(start..start + members.len())?;
                    // The same part as the one held, with every one of its
                    // superfiles. A part whose statistics did not read is
                    // loaded again, as a fresh open would, rather than kept
                    // without them.
                    let same = held.content_hash == entry.content_hash
                        && members.len() as u64 == entry.n_superfiles
                        && taken.iter().map(|e| &e.superfile_id).eq(members.iter());
                    let unread =
                        statistics && taken.iter().any(|e| e.scalar_stats.is_unavailable());
                    (same && !unread).then_some(taken)
                });
                match inherited {
                    Some(taken) => {
                        parts.insert(entry.part_id, Arc::new(OnceCell::new()));
                        from_flat.insert(entry.part_id, taken);
                    }
                    None => missing_part_ids.push(entry.part_id),
                }
            }

            if eager {
                let load_futs = missing_part_ids
                    .iter()
                    .map(|id| {
                        let loader = Arc::clone(&loader);
                        let pid = *id;
                        async move { loader.load(pid).await }
                    })
                    .collect::<Vec<_>>();
                let loaded = load_parts_bounded(load_futs).await;
                for (pid, result) in missing_part_ids.iter().zip(loaded) {
                    let part = result?;
                    // Held decoded now; only a part let go keeps a record.
                    let_go_members.remove(pid);
                    let cell = OnceCell::new();
                    cell.set(part).expect("fresh cell");
                    parts.insert(*pid, Arc::new(cell));
                }
                for entry in &list.parts {
                    if let Some(taken) = from_flat.remove(&entry.part_id) {
                        all_superfiles.extend(taken.iter().cloned());
                        continue;
                    }
                    let cell = parts.get(&entry.part_id).expect("part inserted above");
                    let part = cell
                        .value()
                        .get()
                        .expect("eager-fetched or inherited decoded; must be set");
                    all_superfiles.extend(part.superfiles.iter().cloned());
                }
            } else {
                for pid in &missing_part_ids {
                    parts.insert(*pid, Arc::new(OnceCell::new()));
                }
            }
        } else {
            let n_parts = list.parts.len();
            let threshold = options.eager_load_threshold_parts as usize;
            let eager = n_parts <= threshold;
            if eager {
                // eager-fetching every part (small manifests — fast first query)
                // parallel-fetch every part + populate
                // the flat superfile_list.superfiles view so the
                // iteration-style query paths (`bm25_search`,
                // `vector_search`, `query_sql`) see all superfiles
                // without going through the hierarchical iterator.
                let part_ids: Vec<_> = list.parts.iter().map(|p| p.part_id).collect();
                let load_futs = part_ids
                    .iter()
                    .map(|id| {
                        let loader = Arc::clone(&loader);
                        let pid = *id;
                        async move { loader.load(pid).await }
                    })
                    .collect::<Vec<_>>();
                let loaded = load_parts_bounded(load_futs).await;
                for (pid, result) in part_ids.iter().zip(loaded) {
                    let part = result?;
                    all_superfiles.extend(part.superfiles.iter().cloned());
                    let cell = OnceCell::new();
                    cell.set(part).expect("fresh OnceCell");
                    parts.insert(*pid, Arc::new(cell));
                }
            } else {
                // Lazy path: each part gets an empty
                // `OnceCell`; first `ManifestSnapshot::part(id).await`
                // triggers a single storage GET for that part.
                // `superfile_list.superfiles` stays empty — legacy
                // flat-iteration queries return zero results
                // until the hierarchical query path lands.
                // Callers in lazy mode today drive
                // `ManifestSnapshot::part().await` directly.
                for entry in &list.parts {
                    parts.insert(entry.part_id, Arc::new(OnceCell::new()));
                }
            }
        }

        // HIDDEN manifests (VectorCell partitioning) never hold summary
        // fp32 in RAM — the two-object slow-CAS model stores it once, in
        // the centroid section, and every exact rescore (consumer or
        // maintenance) reads from there. New-era blobs decode straight
        // into the stripped shape (routing wire); this pass covers legacy
        // full-form blobs and inherited entries so the resident shape is
        // uniform regardless of what was fetched. Unconditional — not
        // knob-gated: hidden fine fp32 is the residency pig (~620 MB at
        // 100M). User-table summaries stay resident — they are small
        // (~100 MB at 100M, per-fragment cells), and stripping them
        // forced pre-drain and filtered routing onto 1-bit estimates,
        // which measured filtered recall 0.722 against the 0.95 bar.
        // Grid centroids in the list are untouched.
        // Skip when the entry list was reused from the current manifest:
        // those `Arc`s were stripped and prewarmed by the load that first
        // produced them, and this path also runs on the strong-consistency
        // refresh (query hot path), where a re-walk buys nothing. For fresh
        // entries the strip + slab encode is a CPU wave (rotation +
        // sign-pack per fine centroid, ~1.4 s single-threaded at 100M), so
        // it runs on the blocking pool — not inline on a runtime worker.
        if !entries_reused {
            let strip = matches!(
                list.partition_strategy,
                PartitionStrategy::VectorCell { .. }
            );
            let schema = list
                .schema
                .clone()
                .unwrap_or_else(|| Arc::clone(&options.table_schema));
            let pool = Arc::clone(&options.reader_pool);
            let mut entries = all_superfiles;
            let prewarm = move || {
                if strip {
                    strip_summary_centroids(&mut entries, &schema);
                }
                prewarm_summary_admit_slabs(&entries, &schema, &pool);
                entries
            };
            all_superfiles = match spawn_blocking(carry_span(prewarm)).await {
                Ok(entries) => entries,
                Err(join_error) => {
                    return Err(ManifestLoadError::SlowStateHydration(format!(
                        "admit slab prewarm task failed: {join_error}"
                    )));
                }
            };
        }

        let mut new_superfile_list = SuperfileList::empty(options.clone());
        new_superfile_list.manifest_id = pointer.manifest_id;
        new_superfile_list.superfiles = all_superfiles;
        let new_manifest = ManifestSnapshot {
            superfile_list: new_superfile_list,
            list: Some(list),
            parts,
            loader: Some(loader),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: current_manifest
                .as_ref()
                .map(|cur| Arc::clone(&cur.derived_length_totals))
                .unwrap_or_default(),
            inline_rollups_fit: current_manifest
                .as_ref()
                .map(|cur| Arc::clone(&cur.inline_rollups_fit))
                .unwrap_or_default(),
            let_go_members: Arc::new(let_go_members),
        };

        record("parts", new_manifest.parts.len() as u64);
        record(
            "superfiles",
            new_manifest.superfile_list.superfiles.len() as u64,
        );
        Ok(Arc::new(new_manifest))
    }

    /// Whether this snapshot's superfiles carry their per-column statistics: `false` only for one
    /// loaded without them (`SupertableOptions::load_statistics`).
    pub(crate) fn statistics_loaded(&self) -> bool {
        self.loader.as_ref().is_none_or(|loader| loader.statistics)
    }

    /// This snapshot with the statistics its load skipped: the rollups and each loaded part's
    /// summaries section, and nothing else. Decoded parts are kept; a part not loaded yet loads
    /// with its section. Itself when it has them.
    pub(crate) async fn with_statistics(self: &Arc<Self>) -> Result<Arc<Self>, ManifestLoadError> {
        let (Some(list), Some(loader)) = (&self.list, &self.loader) else {
            return Ok(Arc::clone(self));
        };
        if loader.statistics {
            return Ok(Arc::clone(self));
        }
        let options = &self.superfile_list.options;
        let mut list = list.clone();
        let loader = Arc::new(loader.reading_statistics());
        let loaded: Vec<Arc<ManifestPart>> = self
            .parts
            .iter()
            .filter_map(|cell| cell.value().get().cloned())
            .collect();
        let sections = load_parts_bounded(
            loaded
                .iter()
                .map(|part| loader.with_section(part))
                .collect(),
        );
        let rollups = fill_rollups(
            &mut list,
            None,
            &loader.storage,
            options.metadata_disk_cache.as_ref(),
        );
        let (rollups, sectioned) = join!(rollups, sections);
        rollups?;
        let parts: DashMap<_, _> = list
            .parts
            .iter()
            .map(|entry| (entry.part_id, Arc::new(OnceCell::new())))
            .collect();
        let mut entries = HashMap::new();
        for part in sectioned {
            let part = part?;
            for entry in &part.superfiles {
                entries.insert(entry.superfile_id, Arc::clone(entry));
            }
            if let Some(cell) = parts.get(&part.part_id) {
                cell.set(part).expect("fresh cell");
            }
        }
        let superfile_list = SuperfileList {
            superfiles: self
                .superfile_list
                .superfiles
                .iter()
                .map(|entry| Arc::clone(entries.get(&entry.superfile_id).unwrap_or(entry)))
                .collect(),
            options: Arc::clone(options),
            manifest_id: self.superfile_list.manifest_id,
            vector_index_storage_prefix: self.superfile_list.vector_index_storage_prefix.clone(),
            next_manifest_id_floor: self.superfile_list.next_manifest_id_floor,
        };
        Ok(Arc::new(ManifestSnapshot {
            superfile_list,
            list: Some(list),
            parts,
            loader: Some(loader),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }))
    }

    /// Commit a new manifest version.
    pub async fn write(
        &self,
        storage: &dyn StorageProvider,
        expected_prev_etag: Option<&str>,
        parts_to_write: &[(String, Bytes)],
    ) -> Result<(), CommitError> {
        self.write_beside(
            storage,
            expected_prev_etag,
            parts_to_write,
            future::ready(Ok(())),
            None,
        )
        .await
    }

    /// Commit a new manifest version, with `beside` (another write the list
    /// names) run alongside the list and parts, before the pointer swap.
    ///
    /// Orchestrates the four-step sequence:
    ///
    /// 1. **In parallel** — write each new manifest part, the new
    ///    manifest list and `beside`. Independent of each other; the
    ///    list references parts by URI (= blake3 of bytes,
    ///    computed before any I/O). Issued via
    ///    [`futures::future::join_all`].
    /// 2. Await all of the above (visibility barrier #1: parts
    ///    and list must be durable before the pointer publishes).
    /// 3. Build the new pointer file (manifest_id, manifest_uri,
    ///    list_content_hash).
    /// 4. Conditional pointer-PUT (visibility barrier #2: the
    ///    rename is the only thing readers observe).
    ///
    /// `parts_to_write` should contain **only the parts that need
    /// to be persisted** (i.e., new + changed). Each element is the
    /// pre-encoded (Avro+zstd) bytes produced by [`rebuild_part_and_entry`]
    /// — passing them directly avoids a second encode cycle.
    /// Reused parts from the previous manifest version are not in this
    /// list — their URIs are already in `new_list.parts[i].uri`.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            name = "manifest.write",
            skip_all,
            fields(
                manifest_id = self.get_manifest_id(),
                parts = parts_to_write.len(),
                lost = tracing::field::Empty
            )
        )
    )]
    pub(crate) async fn write_beside(
        &self,
        storage: &dyn StorageProvider,
        expected_prev_etag: Option<&str>,
        parts_to_write: &[(String, Bytes)],
        beside: impl Future<Output = Result<(), CommitError>>,
        // In: whether the commit adds superfiles. Out: what the list PUT did.
        list_put: Option<&mut ListPut>,
    ) -> Result<(), CommitError> {
        let Some(list_to_write) = self.list.as_ref() else {
            return beside.await;
        };
        let adds_superfiles = list_put.as_ref().is_some_and(|put| put.adds_superfiles);
        // Step 1+2: parallel write of (list, parts, beside). `parts_to_write` is
        // every object the touched parts publish, by key: the parts, their
        // routing siblings, their summaries sections and rollups
        // (`EncodedPart::objects`), and the rollups objects untouched parts'
        // inline rollups moved to (`Self::store_inline_rollups`).
        //
        // The three are independent: the list's references to each
        // part's URI, and to `beside`'s root, are content-addressable
        // from the in-memory bytes before any I/O, so there's no
        // happens-before edge between them.
        let list_fut = write_manifest(storage, list_to_write);
        let part_futs = parts_to_write
            .iter()
            .map(|(uri, encoded)| write_object_bytes(storage, uri, encoded.clone()));
        let part_join = future::join_all(part_futs);

        let (list_res, part_results, beside_res) = tokio::join!(list_fut, part_join, beside);
        // Translate `Storage(PreconditionFailed)` from sub-writes
        // into `WriteContentionExhausted` so callers (and the
        // writer's OCC retry loop) can match on one variant
        // regardless of which CAS lost the race — list or pointer.
        let list_res = list_res.map_err(translate_contention);
        if let Some(list_put) = list_put {
            match &list_res {
                Ok(_) => {
                    list_put.landed = Some((list_to_write.manifest_id, list_to_write.commit_token))
                }
                Err(CommitError::WriteContentionExhausted) => list_put.lost = true,
                Err(_) => {}
            }
        }
        let list_res = list_res.inspect_err(|e| {
            if matches!(e, CommitError::WriteContentionExhausted) {
                record("lost", "list");
            }
        })?;
        // A list that landed beside a failed part or root stays behind,
        // unpublished: its id is reused by every writer, so deleting it could
        // delete a peer's published list. The next commit at this id loses
        // one try to it and steps past it (`orphaned_id_floor`); gc reclaims it.
        for part_result in part_results {
            part_result.map_err(translate_contention)?;
        }
        beside_res?;

        // Step 3: build pointer.
        let pointer = PointerFile {
            manifest_id: self.get_manifest_id(),
            manifest_uri: list_res.uri,
            content_hash: list_res.content_hash,
        };

        // Step 4: conditional pointer write — the visibility
        // barrier. Until this succeeds, no reader sees the new
        // manifest version.
        let published = match write_pointer(storage, &pointer, expected_prev_etag)
            .instrument(detail_span!("manifest.write_pointer"))
            .await
        {
            Ok(()) => Ok(()),
            Err(CommitError::WriteContentionExhausted) => {
                record("lost", "pointer");
                Err(CommitError::WriteContentionExhausted)
            }
            Err(error) => {
                let recheck = if list_to_write.idempotency.recorded_in(pointer.manifest_id) {
                    Recheck::Token
                } else if adds_superfiles {
                    Recheck::History(list_to_write.commit_token)
                } else {
                    Recheck::ErrorStands
                };
                settle_pointer_write(storage, &pointer, expected_prev_etag, recheck, error).await
            }
        };
        published?;
        self.release_sealed_sections(parts_to_write).await;
        Ok(())
    }

    /// Let every summaries section except the open latest part's go of its
    /// bytes, now the commit naming it is published: a commit encodes the
    /// sections it writes and holds each whole until here. The latest part
    /// is the next commit's append target, so its section stays resident and
    /// the next commit neither reads its groups back from the metadata disk
    /// cache nor writes them again. A part is sealed when a later append
    /// starts a fresh latest part; that commit releases the section of the
    /// part it sealed. From here on a sealed section's groups are read back
    /// from the metadata disk cache, or by range from storage, as a loaded
    /// section's are, so a handle that keeps committing holds each sealed
    /// section's header, not its bytes.
    ///
    /// The commit is published whatever this does: a section it could not
    /// let go of keeps its bytes, which reads the same, after a warning.
    async fn release_sealed_sections(&self, parts_to_write: &[(String, Bytes)]) {
        let Some(loader) = &self.loader else {
            return;
        };
        // List-only churn writes no parts, so it has no section to let go of.
        if parts_to_write.is_empty() {
            return;
        }
        // The list this commit publishes already names each section by the
        // hash the encoder computed for it, keyed by the part the section
        // was written for. Reading the hash from there keeps a section from
        // being hashed again just to find the object it was written to.
        let Some(list) = self.list.as_ref() else {
            return;
        };
        let open_part = list.parts.last().map(|entry| entry.part_id);
        // Entries share their part's section; each is visited once. The
        // pointers are dropped before the first await, which they would
        // otherwise keep the future from being sent across.
        let held: Vec<(Arc<SummariesSection>, Bytes)> = {
            let mut seen = HashSet::new();
            self.superfile_list
                .superfiles
                .iter()
                .filter_map(|entry| match &entry.scalar_stats {
                    ScalarStats::Section { section, .. } if seen.insert(Arc::as_ptr(section)) => {
                        section
                            .held_bytes()
                            .map(|bytes| (Arc::clone(section), bytes))
                    }
                    _ => None,
                })
                .collect()
        };
        // Only the parts whose sections are still held need their references
        // looked up. Usually that is just the open latest part and, on the
        // commit that seals it, the part it was appended beside.
        let sealed: HashSet<PartId> = held
            .iter()
            .filter_map(|(section, _)| section.part_id())
            .filter(|id| Some(*id) != open_part)
            .collect();
        if sealed.is_empty() {
            return;
        }
        let written: HashMap<PartId, (&str, ContentHash)> = list
            .parts
            .iter()
            .filter(|entry| sealed.contains(&entry.part_id))
            .filter_map(|entry| {
                let reference = entry.summaries.as_ref()?;
                Some((
                    entry.part_id,
                    (reference.uri.as_str(), reference.content_hash),
                ))
            })
            .collect();
        for (section, bytes) in held {
            let Some((uri, hash)) = section.part_id().and_then(|id| written.get(&id)).copied()
            else {
                continue;
            };
            if let Err(error) = release_section(
                section,
                hash,
                bytes,
                uri,
                &loader.storage,
                loader.metadata_disk_cache.as_ref(),
                None,
            )
            .await
            {
                warn!(%error, %uri, "a sealed summaries section keeps its bytes");
            }
        }
    }

    pub fn get_all_superfiles(&self) -> &[Arc<SuperfileEntry>] {
        &self.superfile_list.superfiles
    }

    /// Whether the table has no superfiles at all. Counted from the
    /// list's parts when there is a list: a lazily loaded manifest's flat
    /// view holds only what has been loaded, so its emptiness proves
    /// nothing.
    pub(crate) fn holds_no_superfiles(&self) -> bool {
        match &self.list {
            Some(list) => list.parts.iter().all(|p| p.n_superfiles == 0),
            None => self.superfile_list.superfiles.is_empty(),
        }
    }

    pub(crate) async fn get_pruned_superfiles(
        &self,
        leaves: &[PruneLeaf],
    ) -> Result<Vec<Arc<SuperfileEntry>>, ManifestLoadError> {
        match &self.list {
            Some(list) => {
                if list.slow_vector_state_uri.is_some() {
                    return Ok(self.superfile_list.superfiles.clone());
                }
                // Residency fast path: when the flat view is COMPLETE, the
                // read path must issue zero metadata GETs — serve the
                // resident entries and let the per-entry skips downstream
                // (term ranges, Blooms, min/max on each `SuperfileEntry`)
                // bound the data fetches. Part-level pruning only ever
                // paid off by *avoiding part loads*; with the entries
                // already resident there is nothing to avoid.
                let expected: u64 = list.parts.iter().map(|e| e.n_superfiles).sum();
                if self.superfile_list.superfiles.len() as u64 == expected {
                    return Ok(self.superfile_list.superfiles.clone());
                }
                // Incomplete view (legacy lazy manifests): prune at part
                // granularity and load only the survivors.
                let mut kept = keep_parts_for_all(leaves, list, self);
                // With a term index that lists every live superfile, term,
                // prefix and `OR` leaves choose the parts to load: route to
                // superfiles, then keep the parts whose recorded id range
                // holds a routed superfile's smallest id. Anything the index
                // cannot answer leaves the summary-based choice in place.
                if list.term_index_complete
                    && let Some(index) = self.term_index().await?
                    && let Some(routed) =
                        parts_holding_routed_superfiles(&index, list, leaves, self).await?
                {
                    kept = Some(match kept {
                        None => routed,
                        Some(existing) => existing.intersection(&routed).copied().collect(),
                    });
                }
                // Preserve manifest (time) order of the surviving parts.
                let ordered: Vec<PartId> = match kept {
                    Some(set) => list
                        .parts
                        .iter()
                        .map(|p| p.part_id)
                        .filter(|id| set.contains(id))
                        .collect(),
                    None => list.parts.iter().map(|p| p.part_id).collect(),
                };
                hierarchical_iter::load_and_flatten(self, &ordered).await
            }
            None => Ok(hierarchical_iter::fallback_to_flat_superfiles(self)),
        }
    }

    /// Whether the term index lists every live superfile — the condition
    /// under which part selection may trust it.
    pub(crate) fn term_index_complete(&self) -> bool {
        self.list.as_ref().is_some_and(|l| l.term_index_complete)
    }

    /// The superfiles among `candidates`, as `index` names them, that are
    /// live in this snapshot. Loads only the parts whose id range covers a
    /// candidate, and nothing when the resident view is the whole table.
    pub(crate) async fn live_among(
        &self,
        index: &TermIndex,
        candidates: &HashSet<Uuid>,
    ) -> Result<HashSet<Uuid>, ManifestLoadError> {
        let loaded;
        let resident = match self.complete_flat_superfiles() {
            Some(all) => all,
            None => {
                loaded = match sorted_id_mins(index, candidates) {
                    Some(id_mins) => {
                        let parts: Vec<PartId> =
                            parts_covering(self.get_all_list_entries(), &id_mins).collect();
                        hierarchical_iter::load_and_flatten(self, &parts).await?
                    }
                    None => self.get_all_superfiles_loaded().await?,
                };
                &loaded
            }
        };
        Ok(resident
            .iter()
            .map(|e| e.superfile_id)
            .filter(|id| candidates.contains(id))
            .collect())
    }

    /// All superfile entries, loaded through the hierarchical part loader in
    /// manifest (time) order. Vector search fans over every entry — cell
    /// routing (nearest global centroids) is the selection mechanism, not a
    /// part-level prune.
    pub(crate) async fn get_all_superfiles_loaded(
        &self,
    ) -> Result<Vec<Arc<SuperfileEntry>>, ManifestLoadError> {
        match &self.list {
            Some(list) => {
                if list.slow_vector_state_uri.is_some() {
                    return Ok(self.superfile_list.superfiles.clone());
                }
                // Flat-view fast path: when the resident view is COMPLETE
                // (eager-loaded, blob-hydrated, or update-derived from a
                // complete predecessor) it is exactly the parts' content, so
                // no part loads are needed. Completeness is checked against
                // the list's per-part counts because a LAZY manifest's
                // post-commit flat view is non-empty but incomplete (the new
                // entries only) — returning it would silently drop data.
                let expected: u64 = list.parts.iter().map(|e| e.n_superfiles).sum();
                if self.superfile_list.superfiles.len() as u64 == expected {
                    return Ok(self.superfile_list.superfiles.clone());
                }
                let all: Vec<PartId> = list.parts.iter().map(|p| p.part_id).collect();
                hierarchical_iter::load_and_flatten(self, &all).await
            }
            None => Ok(hierarchical_iter::fallback_to_flat_superfiles(self)),
        }
    }

    /// User superfiles whose logical birth version is not covered by the
    /// hidden drain watermark. Part-level birth ranges prune fully drained
    /// lazy parts before any object-store read.
    pub(crate) async fn get_undrained_superfiles_loaded(
        &self,
        drained: &list::DrainedVersionRanges,
    ) -> Result<Vec<Arc<SuperfileEntry>>, ManifestLoadError> {
        let Some(list) = &self.list else {
            return Ok(self
                .superfile_list
                .superfiles
                .iter()
                .filter(|entry| !drained.contains(entry.birth_version))
                .cloned()
                .collect());
        };
        // A list carrying a slow-state ref hydrated its membership from the
        // blob (hidden manifests write no parts at all), so the resident
        // flat view is authoritative and the parts sum below would be wrong
        // — zero parts would fan out to zero entries and silently drop
        // every undrained superfile.
        if list.slow_vector_state_uri.is_some() {
            return Ok(self
                .superfile_list
                .superfiles
                .iter()
                .filter(|entry| !drained.contains(entry.birth_version))
                .cloned()
                .collect());
        }
        let expected: u64 = list.parts.iter().map(|entry| entry.n_superfiles).sum();
        if self.superfile_list.superfiles.len() as u64 == expected {
            return Ok(self
                .superfile_list
                .superfiles
                .iter()
                .filter(|entry| !drained.contains(entry.birth_version))
                .cloned()
                .collect());
        }
        let part_ids: Vec<PartId> = list
            .parts
            .iter()
            .filter(|entry| {
                entry
                    .birth_version_range()
                    .is_none_or(|(lo, hi)| !drained.covers(lo, hi))
            })
            .map(|entry| entry.part_id)
            .collect();
        let entries = hierarchical_iter::load_and_flatten(self, &part_ids).await?;
        Ok(entries
            .into_iter()
            .filter(|entry| !drained.contains(entry.birth_version))
            .collect())
    }

    pub fn get_all_list_entries(&self) -> &[ManifestPartEntry] {
        match &self.list {
            Some(list) => &list.parts,
            None => &[],
        }
    }

    /// Move into objects of their own the rollups this manifest's list
    /// still carries inline past [`rollups::INLINE_ROLLUPS_MAX_BYTES`], and
    /// name each object in the list instead. Returns the objects by storage
    /// key, for the commit to write with its parts, before the list that
    /// names them.
    ///
    /// A part's rollups get an object of their own when the part is written,
    /// so a part from a list before major 4 kept its rollups inline in every
    /// list after it: on a wide table those rollups were most of the list,
    /// and every commit rewrote them and every loser of a commit race read
    /// them again. Every such part moves in the first commit that carries
    /// it. That commit writes, once, the bytes its list would otherwise have
    /// carried, so it costs no more than the commit before it did, and every
    /// list after it is smaller.
    ///
    /// A part whose object holds its bounds alone moves too, once: its
    /// full-text facts, still in the list, go with the bounds into a new
    /// object, and the earlier one is left for the sweep.
    ///
    /// The objects are content-addressed and a part's rollups encode the same
    /// way every time, so a retried commit names the same objects. A hidden
    /// manifest's rollups stay inline, as its parts' do.
    ///
    /// Telling whether a part's rollups pass the cap takes encoding them, so
    /// a part found under it is remembered (`inline_rollups_fit`) and not
    /// encoded again: on a table whose rollups all stay inline, only a
    /// commit's new parts are encoded, once each.
    pub(crate) fn store_inline_rollups(&mut self) -> Result<Vec<(String, Bytes)>, ManifestError> {
        if matches!(
            self.partition_strategy(),
            Some(PartitionStrategy::VectorCell { .. })
        ) {
            return Ok(Vec::new());
        }
        let Some(list) = self.list.as_mut() else {
            return Ok(Vec::new());
        };
        let mut objects = Vec::new();
        for entry in &mut list.parts {
            let in_list = match &entry.rollups {
                RollupsAt::Inline => !self.inline_rollups_fit.contains(&entry.part_id),
                RollupsAt::StoredBounds(_) => true,
                RollupsAt::Stored(_) | RollupsAt::Unread(_) => false,
            };
            if !in_list {
                continue;
            }
            let Some(bytes) = rollups::encode(
                entry.part_id,
                &entry.scalar_stats_agg,
                &entry.fts_summary_agg,
                entry.fts_length_totals.as_deref(),
            )?
            else {
                self.inline_rollups_fit.insert(entry.part_id);
                continue;
            };
            let content_hash = ContentHash::of(&bytes);
            let uri = rollups_uri(&content_hash);
            entry.rollups = RollupsAt::Stored(RollupsRef {
                uri: uri.clone(),
                content_hash,
                size_bytes: bytes.len() as u64,
            });
            objects.push((uri, Bytes::from(bytes)));
        }
        // Forget parts this list no longer holds, so the set stays the size
        // of the list and not of every part the handle has seen.
        let held: HashSet<PartId> = list.parts.iter().map(|entry| entry.part_id).collect();
        self.inline_rollups_fit
            .retain(|part_id| held.contains(part_id));
        Ok(objects)
    }

    /// Whether [`Self::store_inline_rollups`] has found part `part_id`'s
    /// rollups under the inline cap.
    #[cfg(test)]
    fn rollups_known_to_fit(&self, part_id: PartId) -> bool {
        self.inline_rollups_fit.contains(&part_id)
    }

    /// Build a successor manifest with `new_entries` appended.
    /// Preserves the persistence-side metadata (`list`, `loader`)
    /// from the predecessor; the per-part cache is fresh (an empty
    /// `DashMap`) because the parts referenced by the new version
    /// may differ. Cross-version part inheritance via content-
    /// addressed `Arc::clone` lives in `Supertable::refresh`.
    pub fn with_appended(&self, new_entries: Vec<Arc<SuperfileEntry>>) -> Self {
        Self {
            superfile_list: self.superfile_list.with_appended(new_entries),
            list: self.list.clone(),
            parts: DashMap::new(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// The deleted-`_id` set's encoded bytes carried inline in the list
    /// (zero-GET read path); `None` on manifests stamped before the
    /// inline bytes existed.
    pub(crate) fn deleted_user_ids_inline(&self) -> Option<&[u8]> {
        self.list.as_ref()?.deleted_user_ids_inline.as_deref()
    }

    /// Slow-CAS section accessor: the content-addressed blob holding this
    /// table's superfile entries (drain-owned routing/centroid state), or
    /// `None` when no maintenance has published one — always `None` on the
    /// user table. Consumers key on presence, never on table kind.
    pub(crate) fn slow_vector_state_blob(&self) -> Option<(&str, part::ContentHash)> {
        let list = self.list.as_ref()?;
        Some((
            list.slow_vector_state_uri.as_deref()?,
            list.slow_vector_state_content_hash?,
        ))
    }

    /// This snapshot with `edit` applied to a copy of its list — a
    /// successor on the next manifest id when `bump_id` (a maintenance
    /// publish), otherwise an overlay on the same id for a commit to
    /// publish. Everything else is shared with `self`.
    fn with_list_edited(&self, bump_id: bool, edit: impl FnOnce(&mut Manifest)) -> Self {
        let next_id = self.get_next_manifest_id();
        let list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            if bump_id {
                list.start_generation(next_id);
            }
            edit(&mut list);
            list
        });
        let mut superfile_list = self.superfile_list.clone();
        if bump_id {
            superfile_list.manifest_id = next_id;
        }
        Self {
            superfile_list,
            list,
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Whether this snapshot's list records `token`'s write as committed;
    /// see [`idempotency::Idempotency::committed`].
    pub(crate) fn holds_idempotency_token(
        &self,
        token: &OwnedToken,
    ) -> Result<bool, idempotency::TokenRefused> {
        match &self.list {
            Some(list) => list.idempotency.committed(token),
            None => Ok(false),
        }
    }

    /// Whether this snapshot's list dropped a token committed at or after
    /// `since_ms` (see [`idempotency::Idempotency::dropped_since`]).
    pub(crate) fn idempotency_dropped_since(&self, since_ms: u64) -> bool {
        self.list
            .as_ref()
            .is_some_and(|list| list.idempotency.dropped_since(since_ms))
    }

    /// Whether this snapshot's list records that a mutation was planned on
    /// the table under a token (see [`idempotency::Idempotency::mutation_tokens`]).
    /// A snapshot with no list keeps no tokens, so it needs no such record.
    pub(crate) fn mutation_tokens_marked(&self) -> bool {
        self.list
            .as_ref()
            .is_none_or(|list| list.idempotency.mutation_tokens)
    }

    /// This snapshot with its list recording that a mutation was planned
    /// under a token, id unchanged; unchanged when it has no list.
    pub(crate) fn with_mutation_tokens_marked(&self) -> Self {
        self.with_list_edited(false, |list| list.idempotency.mutation_tokens = true)
    }

    /// Whether `token` is a fence whose writer this snapshot's list records
    /// as replaced (see [`idempotency::Idempotency::fenced_off`]).
    pub(crate) fn idempotency_fenced_off(&self, token: IdempotencyToken<'_>) -> bool {
        self.list
            .as_ref()
            .is_some_and(|list| list.idempotency.fenced_off(token))
    }

    /// Refused when this snapshot's list holds a later epoch than `epoch`
    /// for fence scope `scope` (see
    /// [`idempotency::Idempotency::check_fence`]). A snapshot with no list
    /// holds no tokens.
    pub(crate) fn check_fence(&self, scope: &str, epoch: u32) -> Result<(), idempotency::Fenced> {
        match &self.list {
            Some(list) => list.idempotency.check_fence(scope, epoch),
            None => Ok(()),
        }
    }

    /// What this snapshot's list records about `token`; see
    /// [`idempotency::Idempotency::status`]. A snapshot with no list holds
    /// no tokens.
    pub(crate) fn idempotency_token_status(
        &self,
        token: IdempotencyToken<'_>,
        since_ms: u64,
    ) -> Result<TokenStatus, idempotency::Fenced> {
        self.list.as_ref().map_or(Ok(TokenStatus::Absent), |list| {
            list.idempotency.status(token, since_ms)
        })
    }

    /// This snapshot with `token` recorded as committed by `manifest_id`,
    /// id unchanged, for the commit that publishes it, and `ttl` as the
    /// table's token retention. `None` for a snapshot with no list, which
    /// has nowhere to record it.
    pub(crate) fn with_idempotency_token_recorded(
        &self,
        token: &OwnedToken,
        manifest_id: u64,
        now_ms: u64,
        ttl: Duration,
    ) -> Option<Self> {
        self.list.as_ref()?;
        Some(self.with_list_edited(false, |list| {
            list.idempotency.record(token, manifest_id, now_ms, ttl);
        }))
    }

    /// The manifest's term-index root reference, when one has been built.
    /// See `manifest::term_index`.
    pub(crate) fn term_index_ref(&self) -> Option<&RoutingRef> {
        self.list.as_ref().and_then(|l| l.term_index.as_ref())
    }

    /// The loaded term index for this snapshot: `None` when the list
    /// carries no reference or no storage is attached, or when an object
    /// the index needs is gone from storage; an error when it cannot be
    /// loaded otherwise.
    ///
    /// An index with an object gone is answered around rather than failed
    /// on. Objects are content-addressed and never rewritten, so every later
    /// read would fail the same way: every query, and every write that
    /// queries first, until maintenance rebuilds the index
    /// (`stamp_term_index`). The index only narrows which superfiles a query
    /// reads, and a table without one reads them by their statistics, with
    /// the same results. The loader logs it once per root. A corrupt root or
    /// one in a layout this engine no longer reads still fails the read: that
    /// is a fault, or a repair the caller is told to run.
    pub(crate) async fn term_index(&self) -> Result<Option<Arc<TermIndex>>, TermIndexError> {
        let (Some(reference), Some(loader)) = (self.term_index_ref(), self.loader.as_ref()) else {
            return Ok(None);
        };
        match loader
            .term_index(reference, &self.options.reader_pool)
            .await
        {
            Ok(index) => Ok(Some(index)),
            Err(e) if e.is_not_found() => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The term-index objects reads through this handle found gone; see
    /// [`GoneObjects`].
    pub(crate) fn term_index_gone(&self) -> Option<&GoneObjects> {
        self.loader.as_ref().map(|loader| &loader.term_index_gone)
    }

    /// This manifest with the term-index root reference replaced, id
    /// unchanged — for a membership commit that publishes its delta in the
    /// same CAS as the entries it covers, mirroring
    /// [`Self::with_slow_vector_state_ref`]. `complete` records whether the
    /// index lists every live superfile.
    pub(crate) fn with_term_index_ref(&self, reference: RoutingRef, complete: bool) -> Self {
        self.with_list_edited(false, |list| {
            list.term_index = Some(reference);
            list.term_index_complete = complete;
        })
    }

    /// Successor manifest (bumped id) with the term-index root reference
    /// stamped — the maintenance publish. `complete` records whether the
    /// index lists every live superfile.
    pub(crate) fn with_term_index(&self, reference: RoutingRef, complete: bool) -> Self {
        self.with_list_edited(true, |list| {
            list.term_index = Some(reference);
            list.term_index_complete = complete;
        })
    }

    /// Centroid-section sibling of the slow-CAS blob (contiguous fp32 fine
    /// centroids in `(entry, column, cell)` order) — the stripped-summary
    /// admit rescore hydrates it once instead of fanning per-cell superfile
    /// reads. `None` on manifests written before the sibling existed.
    pub(crate) fn slow_vector_state_centroids_blob(&self) -> Option<&RoutingRef> {
        self.list.as_ref()?.slow_vector_state_centroids.as_ref()
    }

    /// Successor manifest (bumped id) with the resident-index ref replaced
    /// by `reference` — the knowledge graph's adjacency, stamped by the
    /// maintenance publish the way [`Self::with_term_stats`] stamps its
    /// sidecar. The ref lives in the same list slot as the `hnsw` graph's: a
    /// table carries one resident index, and an edge table has no vector
    /// column to carry the other.
    #[cfg(feature = "graph-index")]
    pub(crate) fn with_adjacency_ref(&self, reference: RoutingRef) -> Self {
        self.with_list_edited(true, |list| {
            list.slow_vector_state_graphs = Some(reference);
        })
    }

    /// Successor manifest (bumped id) with no resident-index ref: what an
    /// edge table whose edges are all gone is stamped with, so a walk no
    /// longer reads the adjacency of edges that no longer exist. The
    /// superseded blob is then unreferenced, and gc reclaims it.
    #[cfg(feature = "graph-index")]
    pub(crate) fn without_adjacency_ref(&self) -> Self {
        self.with_list_edited(true, |list| {
            list.slow_vector_state_graphs = None;
        })
    }

    /// The graph-sections sibling ref (persisted `hnsw` HNSW graphs),
    /// or `None` on manifests written before it existed or above the
    /// data-graph scale ceiling. Consumers fall back to the lazy build /
    /// scan path when absent.
    pub(crate) fn resident_vector_index_blob(&self) -> Option<&RoutingRef> {
        self.list.as_ref()?.slow_vector_state_graphs.as_ref()
    }

    /// The centroid-router-graph sibling ref (persisted HNSW over the fp32
    /// fine centroids), or `None` on manifests written before it existed, when
    /// the router was off at drain, or on a build failure. Consumers
    /// reconstruct the router in memory when absent.
    pub(crate) fn slow_vector_state_centroid_graph_blob(&self) -> Option<&RoutingRef> {
        self.list
            .as_ref()?
            .slow_vector_state_centroid_graph
            .as_ref()
    }

    /// The last centroid graph ref stamped, which a membership change keeps.
    pub(crate) fn slow_vector_state_centroid_graph_last_blob(&self) -> Option<&RoutingRef> {
        self.list
            .as_ref()?
            .slow_vector_state_centroid_graph_last
            .as_ref()
    }

    /// This manifest with `last` as the centroid graph ref a membership
    /// change keeps.
    pub(crate) fn with_centroid_graph_last(mut self, last: Option<RoutingRef>) -> Self {
        if let Some(list) = self.list.as_mut() {
            list.slow_vector_state_centroid_graph_last = last;
        }
        self
    }

    test_visible! {
        /// Bench/test introspection for the published resident vector-index
        /// blob (the flat plane or graph bundle the drain persisted): its
        /// storage ref, so a bench can `head()` the object and report the
        /// engine's own serialized size instead of re-deriving plane
        /// arithmetic from internals.
        fn resident_vector_index_blob_ref(&self) -> Option<RoutingRef> {
            self.resident_vector_index_blob().cloned()
        }
    }

    /// Stamp (or replace) the hidden index's consolidated deleted-user-`_id`
    /// bytes in the manifest list. Bumps `manifest_id` like a normal commit
    /// without touching superfiles or parts.
    pub fn with_deleted_user_ids(&self, encoded: Vec<u8>) -> Self {
        let next_id = self.get_next_manifest_id();
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            list.start_generation(next_id);
            list.deleted_user_ids_inline = Some(encoded.clone());
            list
        });
        let mut superfile_list = self.superfile_list.clone();
        superfile_list.manifest_id = next_id;
        Self {
            superfile_list,
            list: new_list,
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Stamp (or replace) the slow-CAS vector-state blob reference — the
    /// content-addressed object holding this table's superfile entries
    /// (drain-owned routing/centroid state). Bumps `manifest_id` like a
    /// normal commit without touching superfiles or parts, mirroring
    /// [`ManifestSnapshot::with_deleted_user_ids`]. Standalone restamp path
    /// (e.g. post-drain refresh); membership commits instead compose the
    /// ref via [`Self::with_slow_vector_state_ref`] before the same CAS.
    pub fn with_slow_vector_state(
        &self,
        uri: String,
        hash: part::ContentHash,
        centroids: RoutingRef,
        graphs: Option<RoutingRef>,
        centroid_graph: Option<RoutingRef>,
    ) -> Self {
        let next_id = self.get_next_manifest_id();
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            list.start_generation(next_id);
            list.slow_vector_state_uri = Some(uri);
            list.slow_vector_state_content_hash = Some(hash);
            list.slow_vector_state_centroids = Some(centroids);
            list.slow_vector_state_graphs = graphs;
            list.slow_vector_state_centroid_graph = centroid_graph;
            list
        });
        let mut superfile_list = self.superfile_list.clone();
        superfile_list.manifest_id = next_id;
        Self {
            superfile_list,
            list: new_list,
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Stamp the slow-state ref onto an already-built successor **without**
    /// bumping `manifest_id`. Used when composing a membership
    /// [`crate::supertable::writer::try_commit_attempt`] so the blob PUT and
    /// list/pointer CAS publish together — closing the window where a crash
    /// leaves membership durable with a cleared slow-state ref.
    pub(crate) fn with_slow_vector_state_ref(
        &self,
        uri: String,
        hash: part::ContentHash,
        centroids: RoutingRef,
    ) -> Self {
        self.with_list_edited(false, |list| {
            list.slow_vector_state_uri = Some(uri);
            list.slow_vector_state_content_hash = Some(hash);
            list.slow_vector_state_centroids = Some(centroids);
            // `slow_vector_state_graphs` is intentionally left as `update`
            // carried it forward. A drain that (re)builds the graph stamps it
            // separately via `with_slow_vector_state_graphs` — routed through
            // `CommitListMetadata` so it lands in the SAME membership commit as
            // `drained_ranges`, not a later settle.
        })
    }

    /// Stamp ONLY the `hnsw` graph ref on an already-built successor, leaving
    /// the routing blob, centroid section, and every other slow-state field
    /// exactly as they are — the counterpart to [`with_slow_vector_state_ref`]
    /// for the one field a drain must land in its membership commit. Does not
    /// bump `manifest_id` (an overlay, like the other `CommitListMetadata`
    /// stamps); the successor id is set by the surrounding commit.
    pub(crate) fn with_slow_vector_state_graphs(&self, graphs: Option<RoutingRef>) -> Self {
        self.with_list_edited(false, |list| list.slow_vector_state_graphs = graphs)
    }

    /// Stamp (or replace) the partition strategy on this manifest snapshot.
    /// Updates both the persisted list metadata and the in-memory options
    /// fallback used before the first list write lands.
    pub fn with_partition_strategy(&self, strategy: list::PartitionStrategy) -> Self {
        let new_list = match self.list.as_ref() {
            Some(list) => {
                let mut list = list.clone();
                list.partition_strategy = strategy.clone();
                Some(list)
            }
            None => None,
        };
        Self {
            superfile_list: self.superfile_list.clone(),
            list: new_list.or_else(|| self.list.clone()),
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: Some(strategy),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Stamp (or replace) the global vector cell-index grid on this snapshot.
    /// Mirrors [`ManifestSnapshot::with_partition_strategy`]: updates the persisted list
    /// metadata when present, and the in-memory stamp used before the first
    /// list write lands (the first commit-with-vectors).
    pub fn with_global_vector_index(&self, index: list::GlobalVectorIndex) -> Self {
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            list.global_vector_index = Some(index.clone());
            list
        });
        Self {
            superfile_list: self.superfile_list.clone(),
            list: new_list.or_else(|| self.list.clone()),
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: Some(index),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Stamp the drained user commit-versions on this (hidden) snapshot, so the
    /// next `update`/commit persists them. Mirrors the other stampers: updates
    /// the list when present, and the in-memory stamp before the first hidden
    /// list lands. The drain calls this with the advanced set in the same
    /// commit that appends the batch's cells (atomic via the manifest CAS).
    pub fn with_drained_ranges(&self, ranges: list::DrainedVersionRanges) -> Self {
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            list.drained_ranges = ranges.clone();
            list
        });
        Self {
            superfile_list: self.superfile_list.clone(),
            list: new_list.or_else(|| self.list.clone()),
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: Some(ranges),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Identity successor whose next derived manifest id is at least
    /// `floor` (see [`SuperfileList::next_manifest_id`]). The OCC retry
    /// loop stamps this onto its reloaded base after a commit attempt
    /// collided with a manifest list no pointer references — a writer
    /// crashed between its list PUT and its pointer CAS, so the orphaned
    /// object occupies the id and re-deriving it can never publish.
    /// `manifest_id` and the persisted list are unchanged; only successor
    /// derivation is affected.
    pub(crate) fn with_next_manifest_id_floor(&self, floor: u64) -> Self {
        let mut superfile_list = self.superfile_list.clone();
        superfile_list.next_manifest_id_floor = superfile_list.next_manifest_id_floor.max(floor);
        Self {
            superfile_list,
            list: self.list.clone(),
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Successor snapshot with `additions` merged (union per superfile) into
    /// the superseded-cell map. Used to stamp a cell split's parents in the
    /// same OCC commit as the child superfiles, so the marker lands atomically
    /// with the membership that makes it meaningful. In-process-only manifests
    /// (no persisted list) have nothing to stamp and pass through unchanged.
    pub fn with_superseded_cells_added(&self, additions: &BTreeMap<Uuid, BTreeSet<u32>>) -> Self {
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            for (superfile_id, cells) in additions {
                list.superseded_cells
                    .entry(*superfile_id)
                    .or_default()
                    .extend(cells.iter().copied());
            }
            list
        });
        Self {
            superfile_list: self.superfile_list.clone(),
            list: new_list.or_else(|| self.list.clone()),
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Overlay `additions` onto the split-check memo, replacing any prior
    /// verdict for the same cell. In-process-only manifests pass through
    /// unchanged. See [`list::Manifest::split_checks`].
    pub fn with_split_checks_added(&self, additions: &BTreeMap<u32, list::CellSplitCheck>) -> Self {
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            list.split_checks
                .extend(additions.iter().map(|(&c, &v)| (c, v)));
            list
        });
        Self {
            superfile_list: self.superfile_list.clone(),
            list: new_list.or_else(|| self.list.clone()),
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// The persisted list's split-check memo: per cell, the verdict of the
    /// last split check and the content fingerprint it ran against. `None`
    /// for in-process-only manifests (no persisted list).
    pub fn get_split_checks(&self) -> Option<&BTreeMap<u32, list::CellSplitCheck>> {
        self.list.as_ref().map(|l| &l.split_checks)
    }

    /// The persisted list's per-superfile tombstone-seq map. `None`
    /// for in-process-only manifests (no persisted list ⇒ no sidecars
    /// can exist).
    pub fn get_tombstone_seqs(&self) -> Option<&BTreeMap<Uuid, u64>> {
        self.list.as_ref().map(|l| &l.tombstone_seqs)
    }

    /// The persisted list's per-superfile superseded-cell map: for each
    /// superfile, the set of cell ids whose on-disk blocks are dead
    /// (replaced in place by a cell split). Readers exclude these cells
    /// from routing so their stale blocks are never selected or fetched.
    /// `None` for in-process-only manifests (no persisted list).
    pub fn get_superseded_cells(&self) -> Option<&BTreeMap<Uuid, BTreeSet<u32>>> {
        self.list.as_ref().map(|l| &l.superseded_cells)
    }

    /// Stamp `id`'s tombstone seq to this manifest's own id, so the
    /// manifest that publishes a superfile also makes its sidecar visible.
    ///
    /// The seq map is what makes a sidecar exist for readers: an absent
    /// entry means "no tombstones" and the sidecar is never fetched.
    pub(crate) fn register_tombstone_sidecar(&mut self, id: Option<Uuid>) {
        let Some(id) = id else {
            return;
        };
        let Some(list) = self.list.as_mut() else {
            debug_assert!(false, "a sidecar was written for a manifest with no list");
            return;
        };
        list.tombstone_seqs.insert(id, list.manifest_id);
    }

    /// Stamp `seq` as the tombstone seq of each of `listed`, for a commit that
    /// publishes the stamps beside other work: the commit path gives the list
    /// its generation. `listed` is the caller-resolved membership: a lazily
    /// opened manifest's resident flat view can be partial, so the commit
    /// path resolves it through `get_all_superfiles_loaded`. A superfile a
    /// compaction removed since its bits landed is not in that set, so it is
    /// not stamped: its rows left with it, and the map names only listed
    /// superfiles.
    pub(crate) fn with_tombstone_seqs_stamped(&self, listed: &BTreeSet<Uuid>, seq: u64) -> Self {
        let new_list = self.list.as_ref().map(|list| {
            let mut list = list.clone();
            for id in listed {
                list.tombstone_seqs.insert(*id, seq);
            }
            list
        });
        Self {
            superfile_list: self.superfile_list.clone(),
            list: new_list.or_else(|| self.list.clone()),
            parts: self.parts.clone(),
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        }
    }

    /// Build a successor manifest identical to `self` except that every
    /// superfile in `touched` has its tombstone seq set to the successor's
    /// `manifest_id`. This is the mutation pipeline's post-sidecar stamp:
    /// no superfile entries or parts change, so persisting the successor
    /// is a list + pointer write only (empty `parts_to_write`).
    ///
    /// Returns `None` for in-process-only manifests (no persisted list —
    /// nothing to stamp, and no cross-process readers to inform).
    pub(crate) fn with_tombstone_seqs_bumped(&self, touched: &[Uuid]) -> Option<Self> {
        let list = self.list.as_ref()?;
        let next_id = self.get_next_manifest_id();
        let mut new_list = list.clone();
        new_list.start_generation(next_id);
        for id in touched {
            new_list.tombstone_seqs.insert(*id, next_id);
        }
        let mut superfile_list = self.superfile_list.clone();
        superfile_list.manifest_id = next_id;
        // Same parts as the predecessor — inherit the loaded-part cache
        // wholesale so the stamp never forces a part re-fetch.
        let parts = DashMap::new();
        for kv in self.parts.iter() {
            parts.insert(*kv.key(), Arc::clone(kv.value()));
        }
        Some(Self {
            superfile_list,
            list: Some(new_list),
            parts,
            loader: self.loader.clone(),
            stamped_partition_strategy: self.stamped_partition_strategy.clone(),
            stamped_global_vector_index: self.stamped_global_vector_index.clone(),
            stamped_drained_ranges: self.stamped_drained_ranges.clone(),
            stamped_schema: self.stamped_schema.clone(),
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::clone(&self.let_go_members),
        })
    }

    /// Lazy-load entry point for manifest parts.
    ///
    /// Concurrent callers on the same not-yet-loaded `part_id`
    /// share a single `StorageProvider::get` via the per-part
    /// `tokio::sync::OnceCell` — 100 concurrent queries on a
    /// cold part see exactly one load.
    ///
    /// Errors:
    /// - `OpenError::Build(BuildError::Store(...))` if no loader
    ///   is attached (in-process-only manifest).
    /// - `OpenError::ContentHashMismatch` if the loaded part's
    ///   blake3 doesn't match the manifest list's recorded hash.
    /// - `OpenError::ManifestPartParse { … }` for Avro / zstd
    ///   decode failures.
    ///
    /// A cold load runs as a task of its own and lands in the part's cell
    /// even if the caller is dropped midway (a cancelled query). Decoding a
    /// part claims bytes from the loader's open-blob budget that are never
    /// given back, so a load abandoned after its decode started and run
    /// again would claim them twice, and repeated cancels would drain the
    /// budget until opens stop getting their inline open blobs. Only loads
    /// through here: [`Self::derive_length_totals`] decodes parts without
    /// keeping them, so a BM25 query cancelled there, over a manifest that
    /// records no length totals, decodes them again on its rerun.
    pub async fn get_part_by_id(
        &self,
        part_id: PartId,
    ) -> Result<Arc<ManifestPart>, ManifestLoadError> {
        let loader = self
            .loader
            .as_ref()
            .ok_or(ManifestLoadError::NoLoaderAttached)?;
        let cell = self
            .parts
            .entry(part_id)
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        if let Some(loaded) = cell.get() {
            return Ok(Arc::clone(loaded));
        }
        let loader = Arc::clone(loader);
        let loading = spawn(
            async move {
                cell.get_or_try_init(|| loader.load(part_id))
                    .await
                    .map(Arc::clone)
            }
            .in_current_span(),
        );
        loading
            .await
            .map_err(ManifestLoadError::task("part load"))?
    }

    /// Fp32 fine centroids for this USER manifest's stripped summary
    /// cells, hydrated once per manifest generation from the FULL
    /// manifest parts — the user table's content-addressed store for
    /// summary fp32, mirroring what the slow-CAS centroid section does
    /// for the hidden table. Consumers under
    /// `summary_centroids_from_superfiles` open with routing parts
    /// (1-bit slabs, no fp32); the first rescore pays one full-part wave
    /// (bytes land in the manifest disk cache), then every query scores
    /// from RAM. User summaries are per-fragment cells, small enough to
    /// keep resident. `None` when this is a hidden (cell-partitioned)
    /// manifest — its rescore reads the spilled centroid section — or
    /// when no loader/parts exist (entries are inline and unstripped).
    pub(crate) async fn user_centroids_for_rescore(&self) -> Option<Arc<UserCentroidCache>> {
        let list = self.list.as_ref()?;
        if matches!(
            list.partition_strategy,
            PartitionStrategy::VectorCell { .. }
        ) {
            return None;
        }
        let loader = self.loader.as_ref()?;
        if list.parts.is_empty() {
            return None;
        }
        let manifest_id = self.get_manifest_id();
        let slot = Arc::clone(&self.options.user_centroid_cache);
        let mut guard = slot.lock().await;
        if let Some(cache) = guard.as_ref()
            && cache.manifest_id == manifest_id
        {
            return Some(Arc::clone(cache));
        }
        // Full-form loads bypass the snapshot's part cells (those hold the
        // routing-decoded form on knob-on consumers); the loader's disk
        // cache still dedups bytes across generations by content hash.
        let waves = list.parts.iter().map(|part| {
            let loader = Arc::clone(loader);
            let part_id = part.part_id;
            async move { loader.load_full(part_id).await }
        });
        match future::try_join_all(waves).await {
            Ok(parts) => {
                let cache = Arc::new(UserCentroidCache::from_parts(manifest_id, &parts));
                *guard = Some(Arc::clone(&cache));
                Some(cache)
            }
            Err(error) => {
                warn!(
                    "[supertable] full-part centroid hydration unavailable ({error}); falling \
                     back to per-superfile centroid reads"
                );
                None
            }
        }
    }

    /// Resolve one superfile by storage URI. Checks the flat
    /// [`SuperfileList::superfiles`] view first, which settles it when that
    /// view is the whole table; otherwise (a lazily loaded manifest) walks
    /// the manifest parts until a match is found.
    pub(crate) async fn lookup_superfile_entry(
        &self,
        uri: SuperfileUri,
    ) -> Result<Option<Arc<SuperfileEntry>>, ManifestLoadError> {
        if let Some(entry) = self.superfiles.iter().find(|e| e.uri == uri) {
            return Ok(Some(Arc::clone(entry)));
        }
        if self.complete_flat_superfiles().is_some() {
            return Ok(None);
        }
        let Some(list) = &self.list else {
            return Ok(None);
        };
        for part_entry in &list.parts {
            let part = self.get_part_by_id(part_entry.part_id).await?;
            if let Some(entry) = part.superfiles.iter().find(|e| e.uri == uri) {
                return Ok(Some(Arc::clone(entry)));
            }
        }
        Ok(None)
    }

    /// Returns the new ManifestPartEntries when `new_entries` are added to `old` manifest. This
    /// operation may create new ManifestParts. The function also returns the new ManifestParts that
    /// the caller can decide to write to storage.
    ///
    /// Refuses with [`ManifestError::SuperfileAlreadyListed`] a new entry the
    /// manifest already lists.
    pub async fn update(
        &self,
        new_entries: &[Arc<SuperfileEntry>],
        entries_to_remove: &[Arc<SuperfileEntry>],
    ) -> Result<(ManifestSnapshot, Vec<EncodedPart>), ManifestError> {
        if let Some(superfile_id) = self.first_listed(new_entries) {
            return Err(ManifestError::SuperfileAlreadyListed { superfile_id });
        }

        self.update_inner(new_entries, entries_to_remove, false, None)
            .await
    }

    /// Compaction replaces physical files without changing the logical user
    /// commits already represented by those files. Preserve each replacement
    /// entry's inherited `birth_version` so the hidden drain watermark keeps
    /// recognizing that data as drained. Refuses duplicates like [`Self::update`].
    ///
    /// A commit that retries passes the same `rebuilt` to every attempt, so
    /// parts an earlier attempt rebuilt are reused (see [`RebuiltParts`]).
    pub(crate) async fn update_preserving_birth_versions(
        &self,
        new_entries: &[Arc<SuperfileEntry>],
        entries_to_remove: &[Arc<SuperfileEntry>],
        rebuilt: Option<&mut RebuiltParts>,
    ) -> Result<(ManifestSnapshot, Vec<EncodedPart>), ManifestError> {
        if let Some(superfile_id) = self.first_listed(new_entries) {
            return Err(ManifestError::SuperfileAlreadyListed { superfile_id });
        }

        self.update_inner(new_entries, entries_to_remove, true, rebuilt)
            .await
    }

    /// [`Self::update`] without the duplicate refusal, so a test can write the
    /// manifest an older engine could publish: one superfile listed twice.
    #[cfg(test)]
    pub(crate) async fn update_admitting_duplicates(
        &self,
        new_entries: &[Arc<SuperfileEntry>],
    ) -> Result<(ManifestSnapshot, Vec<EncodedPart>), ManifestError> {
        self.update_inner(new_entries, &[], false, None).await
    }

    /// The first of `entries` whose `superfile_id` this manifest already
    /// lists, if any. One pass over the listed superfiles; none when
    /// `entries` is empty.
    ///
    /// Reads no part. On a lazily loaded manifest it sees the flat view and
    /// the parts already loaded, not the whole table: a commit that retries
    /// settles whether an earlier attempt landed through [`Self::listed_of`]
    /// before it publishes again, and that check reads the parts.
    ///
    /// Runs on every commit, so the ids go in an Fx set: its hash is several
    /// times cheaper per lookup than the default SipHash, and SipHash's
    /// protection against crafted keys buys nothing for engine-minted ids.
    pub(crate) fn first_listed(&self, entries: &[Arc<SuperfileEntry>]) -> Option<Uuid> {
        if entries.is_empty() {
            return None;
        }
        let ids: FxHashSet<Uuid> = entries.iter().map(|e| e.superfile_id).collect();
        let first_in = |listed: &[Arc<SuperfileEntry>]| {
            listed
                .iter()
                .map(|e| e.superfile_id)
                .find(|id| ids.contains(id))
        };
        if let Some(all) = self.complete_flat_superfiles() {
            return first_in(all);
        }
        first_in(self.get_all_superfiles()).or_else(|| {
            self.get_all_list_entries()
                .iter()
                .filter_map(|entry| self.get_cached_part_by_id(&entry.part_id))
                .find_map(|part| first_in(&part.superfiles))
        })
    }

    /// Which of `ids` this manifest lists.
    ///
    /// Resident superfiles that are the whole table are scanned in memory,
    /// whatever `scope` says. Otherwise the parts `scope` selects are read,
    /// newest first, as an earlier attempt of a commit lands in the newest,
    /// without being kept (see [`Self::visit_parts_unkept`]), stopping once
    /// every id is found.
    /// An id in a part not yet read is listed all the same, so a scope
    /// narrower than [`PartScope::Every`] must be one no listing of `ids`
    /// can fall outside.
    pub(crate) async fn listed_of(
        &self,
        mut ids: FxHashSet<Uuid>,
        scope: PartScope<'_>,
    ) -> Result<FxHashSet<Uuid>, ManifestLoadError> {
        let mut listed = FxHashSet::default();
        if ids.is_empty() {
            return Ok(listed);
        }
        let mut take = |entries: &[Arc<SuperfileEntry>]| {
            for entry in entries {
                if ids.remove(&entry.superfile_id) {
                    listed.insert(entry.superfile_id);
                    if ids.is_empty() {
                        return true;
                    }
                }
            }
            false
        };
        if let Some(all) = self.complete_flat_superfiles() {
            take(all);
            return Ok(listed);
        }
        let covering: HashSet<PartId> = match scope {
            PartScope::Covering(sorted_ids) => {
                parts_covering(self.get_all_list_entries(), sorted_ids).collect()
            }
            PartScope::Every | PartScope::WrittenAfter(_) => HashSet::new(),
        };
        let selected = |part: &ManifestPartEntry| match scope {
            PartScope::Every => true,
            PartScope::WrittenAfter(after) => part
                .birth_version_range()
                .is_none_or(|(_, newest)| newest > after),
            PartScope::Covering(_) => covering.contains(&part.part_id),
        };
        self.visit_parts_unkept(selected, false, |part| take(&part.superfiles))
            .await?;
        Ok(listed)
    }

    /// The content hash of every part this manifest lists. A commit rewrites
    /// or drops each part whose superfiles it changes and carries the rest
    /// over as they are, so two manifests list different superfiles only in
    /// the parts whose hash one of them lacks.
    pub(crate) fn part_hashes(&self) -> HashSet<ContentHash> {
        self.get_all_list_entries()
            .iter()
            .map(|part| part.content_hash)
            .collect()
    }

    /// The superfile ids of the parts whose content hash is not in `known`
    /// (see [`Self::part_hashes`]): from the flat view when it is complete,
    /// otherwise read without being kept. Each side of a comparison reads
    /// only its changed parts, whichever of its parts are resident, so the
    /// two sides always cover the same parts.
    async fn superfile_ids_of_parts_outside(
        &self,
        known: &HashSet<ContentHash>,
    ) -> Result<HashSet<Uuid>, ManifestLoadError> {
        if let Some(by_part) = self.resident_superfiles_by_part() {
            return Ok(by_part
                .filter(|(part, _)| !known.contains(&part.content_hash))
                .flat_map(|(_, in_part)| in_part.iter().map(|entry| entry.superfile_id))
                .collect());
        }
        let mut ids = HashSet::new();
        self.visit_parts_unkept(
            |part| !known.contains(&part.content_hash),
            false,
            |part| {
                ids.extend(part.superfiles.iter().map(|e| e.superfile_id));
                false
            },
        )
        .await?;
        Ok(ids)
    }

    /// The superfile ids `before` lists and those this manifest lists, each
    /// read only from the parts whose content hash the other lacks (see
    /// [`Self::part_hashes`]), as `(before, now)`: an id in the first and not
    /// the second left the listing.
    pub(crate) async fn superfiles_changed_since(
        &self,
        before: &Self,
    ) -> Result<(HashSet<Uuid>, HashSet<Uuid>), ManifestLoadError> {
        let now = self
            .superfile_ids_of_parts_outside(&before.part_hashes())
            .await?;
        let was = before
            .superfile_ids_of_parts_outside(&self.part_hashes())
            .await?;
        Ok((was, now))
    }

    /// Hands `visit` every superfile the table lists: the resident
    /// superfiles at once when they are the whole table, as reading them
    /// costs no I/O (a slow vector state's flat view is the whole table even
    /// where it does not split by part); otherwise each part's as it is
    /// read, without being kept or its statistics read (see
    /// [`Self::visit_parts_unkept`]), so a lazily loaded handle holds no more
    /// than the parts in flight.
    pub(crate) async fn visit_listed_superfiles(
        &self,
        mut visit: impl FnMut(&[Arc<SuperfileEntry>]),
    ) -> Result<(), ManifestLoadError> {
        if let Some(all) = self.resident_superfiles() {
            visit(&all);
            return Ok(());
        }
        self.visit_parts_unkept(
            |_| true,
            false,
            |part| {
                visit(&part.superfiles);
                false
            },
        )
        .await
    }

    /// The superfiles that can hold a row whose id is one of `sorted_ids`,
    /// in manifest order: every superfile when the table is resident,
    /// otherwise those of the parts whose id range covers one of the ids,
    /// read without being kept (see [`Self::visit_parts_unkept`]).
    pub(crate) async fn superfiles_covering_ids(
        &self,
        sorted_ids: &[i128],
    ) -> Result<Cow<'_, [Arc<SuperfileEntry>]>, ManifestLoadError> {
        if let Some(all) = self.resident_superfiles() {
            return Ok(all);
        }
        let covering: HashSet<PartId> =
            parts_covering(self.get_all_list_entries(), sorted_ids).collect();
        self.superfiles_of_parts(|part| covering.contains(&part.part_id))
            .await
    }

    /// The superfiles of the parts `select` keeps, in manifest order, read
    /// without being kept (see [`Self::visit_parts_unkept`]).
    async fn superfiles_of_parts(
        &self,
        select: impl Fn(&ManifestPartEntry) -> bool,
    ) -> Result<Cow<'_, [Arc<SuperfileEntry>]>, ManifestLoadError> {
        let mut newest_first = Vec::new();
        self.visit_parts_unkept(select, true, |part| {
            newest_first.push(part);
            false
        })
        .await?;
        Ok(Cow::Owned(
            newest_first
                .iter()
                .rev()
                .flat_map(|part| part.superfiles.iter().cloned())
                .collect(),
        ))
    }

    /// Hands each part `select` keeps to `visit`, newest part first, until
    /// `visit` returns `true`. A resident part is read from
    /// its cell; any other is fetched through the loader and dropped once
    /// visited, so a lazily loaded handle keeps no extra part resident
    /// however many parts this reads. Fetches up to
    /// [`MANIFEST_PART_LOAD_CONCURRENCY`] parts at once. Without
    /// `statistics`, a fetched part's summaries section is not read and its
    /// superfiles' statistics read as unavailable (see
    /// [`ManifestPartLoader::load_without_statistics`]).
    async fn visit_parts_unkept(
        &self,
        select: impl Fn(&ManifestPartEntry) -> bool,
        statistics: bool,
        mut visit: impl FnMut(Arc<ManifestPart>) -> bool,
    ) -> Result<(), ManifestLoadError> {
        // Pick the parts up front so the fetch futures own their inputs and
        // borrow neither `select` nor the list entries.
        let selected: Vec<(PartId, Option<Arc<ManifestPart>>)> = self
            .get_all_list_entries()
            .iter()
            .rev()
            .filter(|entry| select(entry))
            .map(|entry| (entry.part_id, self.get_cached_part_by_id(&entry.part_id)))
            .collect();
        let loader = self.loader.clone();
        let mut parts = stream::iter(selected)
            .map(move |(part_id, resident)| {
                let loader = loader.clone();
                async move {
                    match (resident, loader) {
                        (Some(part), _) => Ok(part),
                        (None, Some(loader)) if statistics => loader.load(part_id).await,
                        (None, Some(loader)) => loader.load_without_statistics(part_id).await,
                        (None, None) => Err(ManifestLoadError::NoLoaderAttached),
                    }
                }
            })
            .buffered(MANIFEST_PART_LOAD_CONCURRENCY);
        while let Some(part) = parts.next().await {
            if visit(part?) {
                break;
            }
        }
        Ok(())
    }

    /// The parts that hold any of `ids`, found without loading a part (see
    /// [`Self::resident_superfiles_by_part`]).
    fn parts_holding(&self, ids: &HashSet<Uuid>) -> Option<HashSet<PartId>> {
        Some(
            self.resident_superfiles_by_part()?
                .filter(|(_, in_part)| {
                    in_part
                        .iter()
                        .any(|entry| ids.contains(&entry.superfile_id))
                })
                .map(|(part, _)| part.part_id)
                .collect(),
        )
    }

    /// Each part this manifest lists with its superfiles, read with no I/O.
    /// A complete flat view lists every part's superfiles in list order, so
    /// each run of `n_superfiles` entries is one part. `None` when the flat
    /// view is incomplete, as on a lazily loaded manifest, or does not hold
    /// exactly the superfiles the parts count.
    fn resident_superfiles_by_part(
        &self,
    ) -> Option<impl Iterator<Item = (&ManifestPartEntry, &[Arc<SuperfileEntry>])>> {
        let mut rest = self.complete_flat_superfiles()?;
        let parts = self.get_all_list_entries();
        let counted: u64 = parts.iter().map(|part| part.n_superfiles).sum();
        if counted != rest.len() as u64 {
            return None;
        }
        Some(parts.iter().map(move |part| {
            let (in_part, after) = rest.split_at(part.n_superfiles as usize);
            rest = after;
            (part, in_part)
        }))
    }

    async fn update_inner(
        &self,
        new_entries: &[Arc<SuperfileEntry>],
        entries_to_remove: &[Arc<SuperfileEntry>],
        preserve_birth_versions: bool,
        rebuilt: Option<&mut RebuiltParts>,
    ) -> Result<(ManifestSnapshot, Vec<EncodedPart>), ManifestError> {
        // Persist the length totals an older list lacks, so later commits
        // need not derive them. A part that cannot be read leaves its entry
        // without totals; only the FTS queries that need them fail.
        if let Err(error) = self.derive_length_totals().await {
            warn!(%error, "deriving FTS length totals failed; committing without them");
        }

        // 1. Resolve the effective partition strategy. Locked at
        //    first commit: read from the existing manifest list
        //    if present, else use the options default.
        let opts = self.get_opts();
        let strategy = self.get_partition_strategy();
        // Part wire form follows the LOCKED strategy, not raw options: a
        // handle opened with a mismatched partition option must never flip
        // a user part to routing-only wire (that would drop its fp32
        // summaries durably, with no sibling to recover from).
        let hidden_table = matches!(&strategy, PartitionStrategy::VectorCell { .. });
        // Hidden tables keep no manifest parts, so there is nothing to reuse.
        let mut rebuilt = rebuilt.filter(|_| !hidden_table);

        // 2. Stamp each new entry with its partition key — this also validates
        //    against the strategy (surfaces SuperfileSpansPartition /
        //    unsupported-column-type / missing-partition_hint at commit). The
        //    partition lives on the ENTRY, not the part: parts are size-bucketed
        //    at the table level (below), so a part spans partitions and carries
        //    no key of its own. A reader recovers each superfile's partition
        //    from its entry in the part, with no data-file open. Assignment
        //    runs at commit time, so e.g. IngestionTime resolves to the current
        //    day bucket.
        //
        //    Entries must arrive unstamped (empty partition_key): the key is
        //    derived here, and every source of new entries — the writer,
        //    compaction (a merged superfile is a fresh entry), WAL replay —
        //    builds them with an empty key. A non-empty key would mean an
        //    earlier stage stamped it; committing would silently re-derive and
        //    overwrite that assignment (e.g. shifting an IngestionTime entry to
        //    the current day), so reject it instead.
        //
        //    Fresh writes stamp each new entry's `birth_version` to this
        //    commit's version. Compaction instead preserves the oldest input
        //    version inherited by its replacement: changing physical files
        //    does not make already-drained logical data undrained.
        let birth_version = self.get_next_manifest_id();
        let stamped_new_entries: Vec<Arc<SuperfileEntry>> = new_entries
            .iter()
            .map(|e| {
                if !e.partition_key.is_empty() {
                    return Err(ManifestError::EntryAlreadyPartitioned {
                        detail: format!(
                            "superfile {} arrived with a partition_key already set",
                            e.superfile_id
                        ),
                    });
                }
                let pk = assign_partition(e, &strategy, self)?;
                let entry_birth_version = if preserve_birth_versions {
                    e.birth_version
                } else {
                    birth_version
                };
                Ok(Arc::new(SuperfileEntry {
                    partition_key: encode_partition_key(&pk),
                    birth_version: entry_birth_version,
                    ..(**e).clone()
                }))
            })
            .collect::<Result<_, ManifestError>>()?;

        // 3. One table-level lineage: new entries append to the last (latest)
        //    part — rewriting it, or splitting into a fresh part when it would
        //    exceed target_superfiles_per_part — while earlier parts carry over
        //    unchanged (same content-hash + URI, no re-encode / PUT). When there
        //    is no prior part, the new entries form the first one. The partition
        //    tag stays on each entry (routing + zone-map input); it no longer
        //    dictates part boundaries, so a query prunes parts by their
        //    aggregates and filters the surviving entries by tag in memory.
        // User tables persist membership in manifest parts. Hidden VectorCell
        // tables persist membership/routing in the slow-CAS blob instead, so
        // `None` skips part creation/rewrite entirely; the existing drain /
        // compaction slow-state publication remains the sole hidden store.
        let list_entries: Option<&[ManifestPartEntry]> =
            if matches!(&strategy, PartitionStrategy::VectorCell { .. }) {
                None
            } else {
                Some(self.get_all_list_entries())
            };
        let latest_idx = list_entries.and_then(|entries| entries.len().checked_sub(1));
        let mut out_list_entries: Vec<ManifestPartEntry> = Vec::new();
        let mut parts_to_write: Vec<EncodedPart> = Vec::new();
        let mut pending_new = list_entries
            .map(|_| stamped_new_entries.to_vec())
            .unwrap_or_default();

        for (i, entry) in list_entries.unwrap_or_default().iter().enumerate() {
            if Some(i) != latest_idx || pending_new.is_empty() {
                out_list_entries.push(entry.clone());
                continue;
            }
            let new_for_part = std::mem::take(&mut pending_new);
            let combined_n = entry.n_superfiles + new_for_part.len() as u64;
            // Freeze the latest part once it reaches either soft cap — the
            // superfile-count target or the compressed-size threshold. Absorbing
            // appends into an already-fat part re-encodes and re-PUTs its whole
            // payload every commit (O(part bytes) commit cost, plus an orphaned
            // part object per commit); splitting keeps prior parts immutable,
            // which is the point of the part scheme. Size matters independently
            // of count for vector tables: cell-packed entries carry fine
            // centroids, so a handful of entries can outweigh thousands of
            // scalar-only ones. The part's summaries section counts with it:
            // a rewrite re-encodes the section whole, and on a wide table the
            // section is most of the part's weight.
            let section_bytes = entry
                .summaries
                .as_ref()
                .map_or(0, |section| section.size_bytes);
            let latest_at_size_cap = entry.size_bytes_compressed.saturating_add(section_bytes)
                >= self.superfile_list.options.part_size_threshold_bytes;
            let at_cap = combined_n > self.superfile_list.options.target_superfiles_per_part
                || latest_at_size_cap;
            // A part whose summaries section this handle could not read is
            // not rewritten either: its rebuilt section would record its
            // superfiles as having no statistics, for good. It is kept as it
            // is, section reference and all, and the new superfiles go to
            // a part of their own. Nor is one whose rollups object this
            // handle could not read: rollups folded from what it sees would
            // leave out the part's earlier superfiles, and the list-level
            // pruner would drop the part where they match.
            let rollups_unread = entry.rollups.is_unread();
            if rollups_unread {
                warn!(
                    part_id = %entry.part_id,
                    "the latest part's rollups could not be read; the new superfiles go to a \
                     part of their own"
                );
            }
            let existing_part = if at_cap || rollups_unread {
                None
            } else {
                Some(self.get_part_by_id(entry.part_id).await?)
            };
            // Reads every group of the part's section here, which the
            // re-encode below would anyway, and holds them for it.
            let mut part_held = None;
            let existing_part = existing_part.filter(|part| {
                part_held = ensure_statistics_readable(&part.superfiles).ok();
                let readable = part_held.is_some();
                if !readable {
                    warn!(
                        part_id = %entry.part_id,
                        "the latest part's summaries section could not be read; the new \
                         superfiles go to a part of their own"
                    );
                }
                readable
            });
            match existing_part {
                None => {
                    // Split: keep the existing part, emit a fresh part for the
                    // new superfiles.
                    out_list_entries.push(entry.clone());
                    let (fresh_entry, fresh_encoded_part) =
                        rebuild_part_and_entry(vec![], new_for_part, None, hidden_table)?;
                    out_list_entries.push(fresh_entry);
                    parts_to_write.push(fresh_encoded_part);
                }
                Some(existing_part) => {
                    // Rewrite the latest part = its existing superfiles + the
                    // new.
                    let (rebuilt_entry, rebuilt_encoded_part) = rebuild_part_and_entry(
                        existing_part.superfiles.clone(),
                        new_for_part,
                        Some(entry),
                        hidden_table,
                    )?;
                    out_list_entries.push(rebuilt_entry);
                    parts_to_write.push(rebuilt_encoded_part);
                }
            }
        }

        // Cold start: no prior parts, so the new entries form the first part.
        if !pending_new.is_empty() {
            let (fresh_entry, fresh_encoded_part) =
                rebuild_part_and_entry(vec![], pending_new, None, hidden_table)?;
            out_list_entries.push(fresh_entry);
            parts_to_write.push(fresh_encoded_part);
        }

        // At this point, out_list_entries contains all new ManifestListEntries that will be written.
        // If these out_list_entries i.e Vec<ManifestPartEntry> cause new ManifestParts to be created, those
        // are stored in parts_to_write.

        let mut out_list_entries_after_removal = Vec::new();
        if entries_to_remove.is_empty() {
            out_list_entries_after_removal = out_list_entries;
        } else {
            // 4. Apply removals across every part: drop the removed superfile_ids
            //    wherever they live; a part with no match is left untouched.
            let removal_ids = entries_to_remove
                .iter()
                .map(|r| r.superfile_id)
                .collect::<HashSet<_>>();
            if let Some(cache) = rebuilt.as_deref_mut()
                && cache.removed != removal_ids
            {
                cache.removed = removal_ids.clone();
                cache.by_source.clear();
                cache.bytes = 0;
            }
            // Only the base parts that may hold a removed superfile are
            // loaded; the rest are kept as they are. Those parts come from
            // the flat view when it is complete, else from each part's
            // birth-version range. If that pass finds fewer removed
            // superfiles than asked for, run again over every part rather
            // than leave one listed.
            let holding_parts = self.parts_holding(&removal_ids);
            let mut removal_versions: Vec<u64> =
                entries_to_remove.iter().map(|r| r.birth_version).collect();
            removal_versions.sort_unstable();
            removal_versions.dedup();
            let parts_written_before_removal = parts_to_write.clone();
            for skip_parts in [true, false] {
                if !skip_parts {
                    parts_to_write = parts_written_before_removal.clone();
                    out_list_entries_after_removal.clear();
                }
                let mut skipped_any = false;
                let mut n_removed = 0;
                let may_hold_removal = |entry: &ManifestPartEntry| {
                    !skip_parts
                        || match &holding_parts {
                            Some(parts) => parts.contains(&entry.part_id),
                            None => may_hold_birth_version(entry, &removal_versions),
                        }
                };
                // Load the base parts the loop reads, a bounded number at a
                // time, so its loads below find them in their cells instead of
                // fetching one after another. Stop at the first failure rather
                // than waiting on every other load.
                let to_load = out_list_entries
                    .iter()
                    .filter(|entry| {
                        !parts_to_write
                            .iter()
                            .any(|ep| ep.part.part_id == entry.part_id)
                            && !rebuilt.as_deref().is_some_and(|cache| {
                                cache.by_source.contains_key(&entry.content_hash)
                            })
                            && may_hold_removal(entry)
                    })
                    .map(|entry| {
                        let part_id = entry.part_id;
                        async move {
                            self.get_part_by_id(part_id)
                                .await
                                .map(drop)
                                .map_err(|_| ManifestError::UnknownPartId(part_id))
                        }
                    });
                stream::iter(to_load)
                    .buffer_unordered(MANIFEST_PART_LOAD_CONCURRENCY)
                    .try_collect::<Vec<()>>()
                    .await?;
                for entry in out_list_entries.iter().cloned() {
                    // TODO: Handle merging 2 parts into one if their sum is within threshold

                    // A part from the base an earlier attempt already rebuilt for
                    // these removals. A part this commit appended to is new, so
                    // never found here.
                    let source = entry.content_hash;
                    let from_base = !parts_to_write
                        .iter()
                        .any(|ep| ep.part.part_id == entry.part_id);
                    let done = rebuilt
                        .as_deref()
                        .filter(|_| from_base)
                        .and_then(|cache| cache.by_source.get(&source).cloned());
                    if let Some(done) = done {
                        match done {
                            RebuiltPart::Unchanged => out_list_entries_after_removal.push(entry),
                            RebuiltPart::Dropped => n_removed += entry.n_superfiles,
                            RebuiltPart::Rebuilt(rebuilt_part) => {
                                let (fresh_entry, fresh_encoded_part) = *rebuilt_part;
                                n_removed +=
                                    entry.n_superfiles.saturating_sub(fresh_entry.n_superfiles);
                                parts_to_write.push(fresh_encoded_part);
                                out_list_entries_after_removal.push(fresh_entry);
                            }
                        }
                        continue;
                    }
                    if from_base && !may_hold_removal(&entry) {
                        skipped_any = true;
                        out_list_entries_after_removal.push(entry);
                        continue;
                    }
                    let mut remember = |outcome: RebuiltPart| {
                        if from_base && let Some(cache) = rebuilt.as_deref_mut() {
                            cache.keep(source, outcome);
                        }
                    };

                    // Fetch the part's current superfiles — from parts_to_write (freshly
                    // rebuilt this commit) or the prior manifest.
                    let (superfile_entries_in_part, existing_part_to_update) =
                        if let Some(existing) = parts_to_write
                            .iter_mut()
                            .find(|ep| ep.part.part_id == entry.part_id)
                        {
                            (existing.part.superfiles.clone(), Some(existing))
                        } else if let Ok(existing_part) = self.get_part_by_id(entry.part_id).await {
                            (existing_part.superfiles.clone(), None)
                        } else {
                            return Err(ManifestError::UnknownPartId(entry.part_id));
                        };
                    let final_superfile_entries = superfile_entries_in_part
                        .iter()
                        .filter(|s| !removal_ids.contains(&s.superfile_id))
                        .cloned()
                        .collect::<Vec<_>>();
                    n_removed +=
                        (superfile_entries_in_part.len() - final_superfile_entries.len()) as u64;

                    // No superfile removed from this part → keep it unchanged.
                    if final_superfile_entries.len() == superfile_entries_in_part.len() {
                        remember(RebuiltPart::Unchanged);
                        out_list_entries_after_removal.push(entry);
                        continue;
                    }

                    // All superfiles removed from this part → drop it from the list
                    // rather than keeping a zero-superfile stub. A merge that lifts
                    // every fragment out of a part would otherwise leave the empty
                    // part live in the list forever (it survives GC as referenced),
                    // inflating the part count and the open-time GET fan for no data.
                    // Dropping the last part is safe: a user manifest with zero parts
                    // is a handled state (an empty table — the load path guards
                    // `parts.is_empty()`, and hidden vector-index manifests always
                    // run with zero parts), and nothing else would ever collect a
                    // retained empty stub (compaction merges superfiles, not parts).
                    if final_superfile_entries.is_empty() {
                        remember(RebuiltPart::Dropped);
                        continue;
                    }

                    let (fresh_entry, fresh_encoded_part) = rebuild_part_and_entry(
                        vec![],
                        final_superfile_entries,
                        None,
                        hidden_table,
                    )?;
                    if from_base {
                        remember(RebuiltPart::Rebuilt(Box::new((
                            fresh_entry.clone(),
                            fresh_encoded_part.clone(),
                        ))));
                    }

                    if let Some(existing) = existing_part_to_update {
                        *existing = fresh_encoded_part;
                    } else {
                        parts_to_write.push(fresh_encoded_part);
                    }

                    out_list_entries_after_removal.push(fresh_entry);
                }
                if !skipped_any || n_removed >= removal_ids.len() as u64 {
                    break;
                }
                warn!(
                    found = n_removed,
                    asked = removal_ids.len(),
                    "skipping parts missed removed superfiles; scanning every part"
                );
            }
        }

        let ids_to_remove = entries_to_remove
            .iter()
            .map(|e| e.superfile_id)
            .collect::<HashSet<_>>();

        // Carry the tombstone-seq map forward, dropping entries for
        // superfiles this commit removes — their sidecars leave the
        // manifest with them.
        let mut tombstone_seqs = self
            .list
            .as_ref()
            .map(|list| list.tombstone_seqs.clone())
            .unwrap_or_default();
        tombstone_seqs.retain(|id, _| !ids_to_remove.contains(id));
        let mut superseded_cells = self
            .list
            .as_ref()
            .map(|list| list.superseded_cells.clone())
            .unwrap_or_default();
        superseded_cells.retain(|id, _| !ids_to_remove.contains(id));
        // Verdicts carry forward unchanged: each is keyed to a content
        // fingerprint, so a cell that changed no longer matches and re-checks
        // itself — nothing to prune here.
        let split_checks = self
            .list
            .as_ref()
            .map(|list| list.split_checks.clone())
            .unwrap_or_default();
        // Tokens carry forward on every commit, rewrites included: a list
        // that dropped one would let a retry of its write commit the rows
        // again. Retention runs here, as each list is written.
        let mut idempotency = self
            .list
            .as_ref()
            .map(|list| list.idempotency.clone())
            .unwrap_or_default();
        if !idempotency.is_empty() {
            idempotency.expire(
                idempotency::now_ms(),
                idempotency::MAX_KEY_ENTRIES,
                self.get_next_manifest_id(),
            );
        }

        let opts_hash = options_hash::compute_options_hash(opts.as_ref(), &strategy);
        let new_list = Manifest {
            // Carry/advance the hidden drain watermark via the stamp (the drain
            // sets it with `with_drained_ranges` in the same commit). Empty on
            // the user manifest.
            drained_ranges: self.get_drained_ranges(),
            tombstone_seqs,
            superseded_cells,
            split_checks,
            idempotency,
            format_version: LIST_FORMAT_VERSION.into(),
            manifest_id: self.get_next_manifest_id(),
            options_hash: opts_hash,
            schema: Some(self.table_schema()),
            id_column: opts.id_column.clone(),
            commit_token: Uuid::new_v4(),
            parent_manifest_id: Some(self.get_manifest_id()),
            partition_strategy: strategy,
            // Never stamp a sibling prefix onto a hidden VectorCell manifest:
            // the prefix is only ever resolved off the USER manifest to locate
            // the hidden index, and a hidden table claiming its own hidden
            // subtree would misroute maintenance/GC.
            vector_index_storage_prefix: if matches!(
                self.get_partition_strategy(),
                list::PartitionStrategy::VectorCell { .. }
            ) {
                None
            } else {
                self.stamp_vector_index_storage_prefix(!self.vector_configs().is_empty())
            },
            // Set at create and carried on every commit after; a hidden
            // table never has any, so nothing to guard here.
            companions: self.companions(),
            global_vector_index: self.get_global_vector_index(),
            deleted_user_ids_inline: self
                .list
                .as_ref()
                .and_then(|l| l.deleted_user_ids_inline.clone()),
            // The routing blob + centroid section are deliberately NOT
            // carried into the successor: `update` is the membership-change
            // path, and a membership change invalidates them. The commit
            // attempt restamps fresh ones via
            // [`Self::with_slow_vector_state_ref`] before the list/pointer
            // CAS, so membership and those refs publish together.
            slow_vector_state_uri: None,
            slow_vector_state_content_hash: None,
            slow_vector_state_centroids: None,
            // The term index carries forward on every commit, removals
            // included: its postings are per superfile, so a reader simply
            // ignores those whose superfile is no longer live, and a
            // superfile with no postings yet is probed directly.
            term_index: self.list.as_ref().and_then(|l| l.term_index.clone()),
            term_index_complete: self.list.as_ref().is_some_and(|l| l.term_index_complete),
            // The `hnsw` graph ref, by contrast, IS carried forward:
            // the graph is a function of which stable doc ids exist, not how
            // they are packed, so it survives a repack. The post-drain /
            // post-compaction settle keys on the doc-id watermark to decide
            // whether the carried graph still covers the population (reuse)
            // or the rows changed (rebuild). Carrying it forward keeps it
            // referenced (GC-live) and lets a packing-only settle reuse it.
            slow_vector_state_graphs: self
                .list
                .as_ref()
                .and_then(|l| l.slow_vector_state_graphs.clone()),
            // Membership-dependent (its node map indexes the visible superfile
            // set), so it is cleared here like the centroid section and the
            // settle restamps it for the new generation — never carried forward.
            slow_vector_state_centroid_graph: None,
            slow_vector_state_centroid_graph_last: self
                .list
                .as_ref()
                .and_then(|l| l.slow_vector_state_centroid_graph_last.clone()),
            parts: out_list_entries_after_removal
                .into_iter()
                .map(|mut entry| {
                    if entry.fts_length_totals.is_none()
                        && let Some(totals) = self.part_length_totals(&entry)
                    {
                        entry.fts_length_totals = Some(totals);
                        // What was stored, or measured against the cap, did
                        // not have them: the commit encodes the part's
                        // rollups again.
                        self.inline_rollups_fit.remove(&entry.part_id);
                        if entry.rollups.holds_text() {
                            entry.rollups = RollupsAt::Inline;
                        }
                    }
                    entry
                })
                .collect(),
        };
        // The flat view carries each entry as its part holds it: a rebuilt
        // user part moves its entries' statistics into its summaries
        // section, and a handle that kept the entries as they arrived
        // would hold every column's statistics again.
        let sectioned: HashMap<Uuid, Arc<SuperfileEntry>> = parts_to_write
            .iter()
            .flat_map(|encoded| {
                encoded
                    .part
                    .superfiles
                    .iter()
                    .map(|entry| (entry.superfile_id, Arc::clone(entry)))
            })
            .collect();
        let mut new_superfile_list = self
            .get_all_superfiles()
            .iter()
            .chain(stamped_new_entries.iter())
            .map(|entry| Arc::clone(sectioned.get(&entry.superfile_id).unwrap_or(entry)))
            .collect::<Vec<_>>();
        new_superfile_list.retain(|e| !ids_to_remove.contains(&e.superfile_id));

        let new_superfile_list = SuperfileList {
            manifest_id: self.get_next_manifest_id(),
            options: self.get_opts(),
            superfiles: new_superfile_list,
            vector_index_storage_prefix: None,
            next_manifest_id_floor: self.superfile_list.next_manifest_id_floor,
        };
        let loader = opts.storage.as_ref().map(|storage| {
            Arc::new(
                ManifestPartLoader::new_with_legacy_names(
                    storage.clone(),
                    &new_list,
                    opts.metadata_disk_cache.clone(),
                    false,
                    opts.legacy_names(),
                )
                .keeping(opts.keep_between_queries)
                .after(self.loader.as_deref()),
            )
        });
        // Inherit only the cached parts the new list still references —
        // entries for rewritten/removed parts are dropped rather than
        // carried forward. That alone bounds nothing on an append-only
        // table: nothing is ever removed, so every part stays live and the
        // decoded set grows with the table. Each decoded part holds its
        // entries' inline open blobs, so a long ingest accumulates them for
        // the life of the writer.
        //
        // Carry forward only the tail the writer is about to touch. An
        // append rewrites the newest part (and, across a split, the one
        // before it), so the newest few cover the hot path with no refetch;
        // everything older is left out of the map entirely and reloads on
        // demand through `get_part_by_id`, which creates the cell and fills
        // it from the loader. Those reads hit the manifest disk cache, so
        // they are local, not an object-store round trip.
        //
        // Without a loader — an in-process table with no storage attached —
        // nothing can reload, so everything live stays resident.
        let live_part_ids: HashSet<_> = new_list.parts.iter().map(|e| e.part_id).collect();
        let carry_forward: HashSet<PartId> = match loader.is_some() {
            true => new_list
                .parts
                .iter()
                .rev()
                .take(RESIDENT_PARTS_CARRIED_FORWARD)
                .map(|e| e.part_id)
                .collect(),
            false => live_part_ids.clone(),
        };
        let mut let_go_members: PartMembers = self
            .let_go_members
            .iter()
            .filter(|(id, _)| live_part_ids.contains(id))
            .map(|(id, members)| (*id, Arc::clone(members)))
            .collect();
        let parts = DashMap::new();
        for kv in self.parts.iter() {
            if !live_part_ids.contains(kv.key()) {
                continue;
            }
            if carry_forward.contains(kv.key()) {
                parts.insert(*kv.key(), kv.value().clone());
            } else if let Some(part) = kv.value().get() {
                // Let go here, so what it holds is kept for a refresh to
                // take it from the flat view.
                let_go_members.insert(*kv.key(), members_of(part));
            }
        }
        for part in parts_to_write.iter() {
            let part = part.part.clone();
            parts.insert(
                part.part_id,
                Arc::new(OnceCell::new_with(Some(Arc::new(part)))),
            );
        }

        let new_manifest = ManifestSnapshot {
            superfile_list: new_superfile_list,
            list: Some(new_list),
            parts,
            loader,
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Arc::clone(&self.derived_length_totals),
            inline_rollups_fit: Arc::clone(&self.inline_rollups_fit),
            let_go_members: Arc::new(let_go_members),
        };

        Ok((new_manifest, parts_to_write))
    }
}

/// One commit attempt's list PUT, for the commit's retry loop: what the
/// commit adds, and what the PUT did.
#[derive(Debug, Default)]
pub(crate) struct ListPut {
    /// The PUT lost its conditional create: another list holds the id.
    pub(crate) lost: bool,
    /// The id and commit token of the list the PUT wrote, once it landed.
    /// Such a list is published if the pointer swap after it went through,
    /// whatever answer the swap returned.
    pub(crate) landed: Option<(u64, Uuid)>,
    /// Set by the caller: the commit publishes new superfiles, so a retry
    /// after an unanswered pointer swap could list rows twice.
    pub(crate) adds_superfiles: bool,
}

/// Whether `landed`, the list a commit attempt wrote and saw land before its
/// pointer swap reported a lost race, was published after all: the swap's
/// answer may have been lost. Asked once the attempt has returned and the
/// manifest has been reloaded, with `current` the lineage of the list the
/// pointer named then. The answer is final by then: a pointer's etag never
/// returns to an earlier value and a read sees the last write, so a reissue
/// refused by the etag it expected means the first swap already landed or
/// never will.
///
/// The walk follows the table's published history, the lists the pointer has
/// named, back from `current` through each list's parent. `current` settles the
/// usual cases with no read: it is `landed`, it is older than `landed`, or it was
/// built on a list older than `landed`, as when a peer's commit stepped over it.
/// Otherwise each step reads one list and decodes only its id, parent and token.
/// The walk ends at `landed`, matched by id and commit token, or at a list or a
/// parent older than it, when the history stepped over it. The id alone is not
/// enough: a sweep may reclaim a list the pointer never named, and a later
/// commit may then take its id. So the list at `landed`'s id is read. Another
/// commit's list there answers no: `landed` was reclaimed unpublished.
///
/// A list the walk needs may be gone, deleted by a later commit's reclaim
/// ([`answer_past_reclaimed_list`]). A read storage fails is
/// [`CommitError::OutcomeUnknown`]. Where the history ends at a list an older
/// engine wrote without naming its parent, or where there is no list at all,
/// the answer is no, and the commit retries as it did before lists named their
/// parent.
pub(crate) async fn landed_list_published(
    storage: &dyn StorageProvider,
    current: Option<ListLineage>,
    landed: (u64, Uuid),
) -> Result<bool, CommitError> {
    let (landed_id, _) = landed;
    let Some(mut list) = current else {
        return Ok(false);
    };
    loop {
        if (list.manifest_id, list.commit_token) == landed {
            return Ok(true);
        }
        let parent = match list.parent_manifest_id {
            _ if list.manifest_id < landed_id => return Ok(false),
            Some(parent) if parent < landed_id => return Ok(false),
            // A list is built on an older one, so a healthy table never names
            // a parent at or past the list's own id; stop rather than loop.
            Some(parent) if parent < list.manifest_id => parent,
            Some(_) => {
                return Err(outcome_unknown(
                    landed,
                    list.manifest_id,
                    &"its parent is not older",
                ));
            }
            None => {
                warn!(
                    manifest_id = list.manifest_id,
                    "a commit's history check reached a list that names no parent; judging \
                     it not published"
                );
                return Ok(false);
            }
        };
        list = match read_lineage(storage, landed, parent, &manifest_uri(parent)).await? {
            Some(list) => list,
            None => return answer_past_reclaimed_list(storage, parent, landed).await,
        };
    }
}

/// How a [`landed_list_published`] walk ends at list `missing`, which a
/// reclaim deleted. A reclaim usually deletes a published list a few minutes
/// after the commit built on it, older lists first, so `landed` still stored at
/// its id was most likely never published: no, as a retry expects. Gone, or
/// another commit's list in its place, is [`CommitError::OutcomeUnknown`]:
/// `landed` may have been published and reclaimed. Rarer, a reclaim that never
/// ran, as when its handle closed within the grace, or a writer that fell
/// behind it and took a reclaimed id, can leave the rows listed twice.
async fn answer_past_reclaimed_list(
    storage: &dyn StorageProvider,
    missing: u64,
    landed: (u64, Uuid),
) -> Result<bool, CommitError> {
    let (landed_id, landed_token) = landed;
    // The walk has just found `landed`'s id empty when it is the one missing.
    let stored = if missing == landed_id {
        None
    } else {
        read_lineage(storage, landed, landed_id, &manifest_uri(landed_id)).await?
    };
    match stored {
        Some(list) if list.commit_token == landed_token => {
            warn!(
                manifest_id = landed_id,
                missing,
                "a commit's history check found a list reclaimed and its own list still \
                 stored; judging it not published"
            );
            Ok(false)
        }
        _ => Err(outcome_unknown(
            landed,
            missing,
            &format!("it was reclaimed, and list {landed_id} is no longer this commit's"),
        )),
    }
}

/// The lineage of list `id`, read from `uri`; `None` when it is not in
/// storage. [`CommitError::OutcomeUnknown`] for `landed` when the read or the
/// decode fails: the walk needing it cannot go on.
async fn read_lineage(
    storage: &dyn StorageProvider,
    landed: (u64, Uuid),
    id: u64,
    uri: &str,
) -> Result<Option<ListLineage>, CommitError> {
    match storage.get(uri).await {
        Ok((bytes, _)) => decode_lineage(&bytes)
            .map(Some)
            .map_err(|e| outcome_unknown(landed, id, &e)),
        Err(StorageError::NotFound { .. }) => Ok(None),
        Err(e) => Err(outcome_unknown(landed, id, &e)),
    }
}

/// The error a [`landed_list_published`] walk for `landed` ends with when list
/// `id` stops it.
fn outcome_unknown(landed: (u64, Uuid), id: u64, why: &dyn Display) -> CommitError {
    CommitError::OutcomeUnknown(UnknownOutcome::new(
        landed,
        format!("the table's history could not be followed past list {id}: {why}"),
    ))
}

/// Parts a commit rebuilt for its removals, kept across its retries.
///
/// A part is content-addressed, so a retry that meets the same part (the
/// winning commit left it alone) for the same removals would rebuild it to
/// the same thing. Taking it from here skips the part load and both
/// encodes. Cleared when the removals change, e.g. a batch that lost a job.
pub(crate) struct RebuiltParts {
    /// The removals these outcomes were worked out for.
    removed: HashSet<Uuid>,
    /// What each base part, by content hash, became.
    by_source: HashMap<ContentHash, RebuiltPart>,
    /// Encoded bytes the rebuilt parts above hold.
    bytes: usize,
    /// Cap on `bytes`.
    max_bytes: usize,
}

impl Default for RebuiltParts {
    fn default() -> Self {
        Self {
            removed: HashSet::new(),
            by_source: HashMap::new(),
            bytes: 0,
            max_bytes: REBUILT_PARTS_MAX_BYTES,
        }
    }
}

impl RebuiltParts {
    /// Keep what the part `source` became, unless it would take the kept
    /// bytes past the cap.
    fn keep(&mut self, source: ContentHash, outcome: RebuiltPart) {
        let bytes = outcome.bytes();
        if self.bytes + bytes > self.max_bytes {
            return;
        }
        self.bytes += bytes;
        self.by_source.insert(source, outcome);
    }
}

/// What applying the removals did to one part.
#[derive(Clone)]
enum RebuiltPart {
    /// None of its superfiles was removed.
    Unchanged,
    /// All of its superfiles were removed.
    Dropped,
    /// Rebuilt without the removed superfiles.
    Rebuilt(Box<(ManifestPartEntry, EncodedPart)>),
}

impl RebuiltPart {
    /// Encoded bytes it holds.
    fn bytes(&self) -> usize {
        match self {
            Self::Rebuilt(rebuilt) => {
                let part = &rebuilt.1;
                part.encoded.len()
                    + part.routing_encoded.as_ref().map_or(0, Bytes::len)
                    + part.summaries.as_ref().map_or(0, |(bytes, _)| bytes.len())
            }
            Self::Unchanged | Self::Dropped => 0,
        }
    }
}

/// Fail when any of `entries` cannot read every statistic it holds, and
/// otherwise hold their section groups for the caller's read.
///
/// A commit folds these statistics into the part's rollup and writes them
/// into a new section, so an entry read short must not be treated as one
/// that simply has none. The caller decides which entries it is about to
/// read; the rest are checked by the section writer.
fn ensure_statistics_readable(
    entries: &[Arc<SuperfileEntry>],
) -> Result<HeldGroups, ManifestError> {
    let mut held = HeldGroups::default();
    for entry in entries {
        let Some(groups) = entry.scalar_stats.held_if_readable() else {
            return Err(ManifestError::StatisticsUnavailable {
                superfile_id: entry.superfile_id,
            });
        };
        held.extend(groups);
    }
    Ok(held)
}

/// build one `ManifestPart` from `superfiles` +
/// matching `ManifestPartEntry`. Encodes the part in both wire forms —
/// full (fp32 + slab) and routing-only (counts + slab) — content-hashes
/// each, and computes the list-level aggregate skip summaries that
/// `list_prune` reads at query time. Both encodings ship in the returned
/// [`EncodedPart`] so the commit PUTs them together; the entry carries
/// the sibling ref consumer opens select on.
/// If base_part is Some, the superfiles MUST only include the new superfiles to be added.
///
/// A user part's entries have their per-column statistics moved into the
/// part's summaries section (`section_entries`), so the part, and every
/// handle's flat view, carry one row reference per entry instead of a
/// map per column. Hidden manifests keep their statistics inline: they
/// hold few scalar columns and persist membership in the slow-state blob,
/// which is a part encoding with no section.
fn rebuild_part_and_entry(
    old_superfiles: Vec<Arc<SuperfileEntry>>,
    new_superfiles: Vec<Arc<SuperfileEntry>>,
    base_part: Option<&ManifestPartEntry>,
    hidden: bool,
) -> Result<(ManifestPartEntry, EncodedPart), ManifestError> {
    // Hidden (VectorCell) manifests write parts in ROUTING wire form and
    // skip the sibling: their fp32 is stored once per generation in the
    // slow-CAS centroid section, and their entries hydrate stripped for
    // everyone — a full-form part would be a fourth fp32 copy nothing
    // reads. User manifests keep both forms: the full part is the fp32
    // store the first rescore hydrates from (3 GETs vs the measured
    // 848-GET per-superfile fan), the routing sibling is what serving
    // opens fetch. `hidden` comes from the caller's PERSISTED strategy
    // (`get_partition_strategy`), never re-derived from raw options: a
    // handle opened with mismatched options must not flip a user part to
    // routing-only wire (fp32 would be dropped durably, with no sibling).
    // `section_entries` checks readability too, but only after this fold,
    // and the removal path passes the part's survivors as `new_superfiles`.
    // A group read from storage can fail for one row and succeed on that
    // later check, leaving the rollup without the row's bounds and null
    // count while the section written for it keeps them; the list-level
    // pruner would then skip the part for a value only that row holds.
    let _held = ensure_statistics_readable(&new_superfiles)?;
    let mut aggregates = aggregates::compute_bounds(&new_superfiles, base_part);
    let superfiles = old_superfiles
        .into_iter()
        .chain(new_superfiles)
        .collect::<Vec<_>>();
    // From every superfile the part holds, not from the entry it replaces:
    // a list may record a term range that leaves out the part's earlier
    // superfiles, or none, and folding onto that would keep it. The pruner
    // would then skip the part for a prefix only those superfiles hold.
    aggregates.fts_summary_agg = Arc::new(aggregates::fts_summary_agg(&superfiles));
    // The part's id goes into its section too, so no rebuild writes a
    // section byte-identical to one an earlier rebuild wrote.
    let part_id = PartId::new_v4();
    let (superfiles, summaries) = if hidden {
        (superfiles, None)
    } else {
        section_entries(superfiles, part_id)?
    };
    // Rollups past the inline cap go to an object of their own, written
    // with the part, so the list a commit rewrites names them instead of
    // carrying them. The hidden index keeps few scalar columns, inline.
    let fts_length_totals = aggregates::length_totals_of(&aggregates.fts_summary_agg).map(Arc::new);
    let rollups_object = if hidden {
        None
    } else {
        rollups::encode(
            part_id,
            &aggregates.scalar_stats_agg,
            &aggregates.fts_summary_agg,
            fts_length_totals.as_deref(),
        )?
        .map(|bytes| {
            let hash = ContentHash::of(&bytes);
            (Bytes::from(bytes), hash)
        })
    };
    let rollups = match &rollups_object {
        Some((bytes, hash)) => RollupsAt::Stored(RollupsRef {
            uri: rollups_uri(hash),
            content_hash: *hash,
            size_bytes: bytes.len() as u64,
        }),
        None => RollupsAt::Inline,
    };
    let part = ManifestPart {
        format_version: part::FORMAT_VERSION.into(),
        part_id,
        superfiles,
    };
    let primary_mode = if hidden {
        SummaryWireMode::RoutingOnly
    } else {
        SummaryWireMode::Full
    };
    let compressed = part::encode_with_mode(&part, primary_mode);
    let size_compressed = compressed.len() as u64;
    let content_hash = ContentHash::of(&compressed);
    let size_uncompressed = frame_content_size(&compressed, size_compressed);
    let compressed = Bytes::from(compressed);
    // The routing form differs from the full one only in vector summaries,
    // so a part with none is the same bytes in both: encoded and hashed once.
    let routing = if hidden {
        None
    } else if part
        .superfiles
        .iter()
        .all(|entry| entry.vector_summary.is_empty())
    {
        Some((compressed.clone(), content_hash))
    } else {
        let routing_encoded =
            Bytes::from(part::encode_with_mode(&part, SummaryWireMode::RoutingOnly));
        let routing_hash = ContentHash::of(&routing_encoded);
        Some((routing_encoded, routing_hash))
    };
    let entry = ManifestPartEntry {
        part_id: part.part_id,
        uri: part_uri(&content_hash),
        n_superfiles: part.superfiles.len() as u64,
        size_bytes_compressed: size_compressed,
        size_bytes_uncompressed: size_uncompressed,
        content_hash,
        routing: routing.as_ref().map(|(_, hash)| RoutingRef {
            uri: part_uri(hash),
            content_hash: *hash,
        }),
        id_range: aggregates.id_range,
        scalar_stats_agg: aggregates.scalar_stats_agg,
        rollups,
        fts_summary_agg: aggregates.fts_summary_agg,
        fts_length_totals,
        summaries: summaries.as_ref().map(|(bytes, hash)| SummariesRef {
            uri: summaries_uri(hash),
            content_hash: *hash,
            size_bytes: bytes.len() as u64,
        }),
    };
    Ok((
        entry,
        EncodedPart {
            part,
            encoded: compressed,
            encoded_hash: content_hash,
            routing_hash: routing.as_ref().map(|(_, hash)| *hash),
            routing_encoded: routing.map(|(bytes, _)| bytes),
            summaries,
            rollups: rollups_object,
        },
    ))
}

/// Move `entries`' per-column statistics into one summaries section for
/// part `part_id`: the section's bytes with their content hash, and the
/// entries rebuilt to read their row of it. The row order is the entries'
/// order, which is the part's. An entry that reads an earlier section
/// hands its rows over as they are; nothing is decoded to be encoded
/// again.
///
/// An entry whose statistics this handle cannot read, whole
/// ([`ScalarStats::readable`]), is refused: a section written from what
/// the handle sees would record the superfile as having none, for good.
/// The commit fails instead, and a fresh handle reads the section again.
///
/// A section the encoder cannot write at all leaves the entries'
/// statistics inline in the part, with a warning, so no statistic can
/// stop a commit.
fn section_entries(
    entries: Vec<Arc<SuperfileEntry>>,
    part_id: PartId,
) -> Result<(Vec<Arc<SuperfileEntry>>, Option<(Bytes, ContentHash)>), ManifestError> {
    let _held = ensure_statistics_readable(&entries)?;
    let ids: Vec<Uuid> = entries.iter().map(|entry| entry.superfile_id).collect();
    let bytes = match SummariesSection::encode(part_id, &ids, rows_from_entries(&entries)) {
        Ok(bytes) => Bytes::from(bytes),
        Err(error) => {
            warn!(
                %part_id,
                %error,
                "summaries section could not be written; the part carries its statistics inline"
            );
            let mut entries: Vec<Arc<SuperfileEntry>> = entries
                .iter()
                .map(|entry| {
                    Arc::new(SuperfileEntry {
                        scalar_stats: ScalarStats::Inline(entry.scalar_stats.detached_map()),
                        ..(**entry).clone()
                    })
                })
                .collect();
            share_physical_schemas(&mut entries);
            return Ok((entries, None));
        }
    };
    let hash = ContentHash::of(&bytes);
    let section = Arc::new(SummariesSection::parse(bytes.clone())?);
    let mut entries: Vec<Arc<SuperfileEntry>> = entries
        .into_iter()
        .enumerate()
        .map(|(row, entry)| {
            Arc::new(SuperfileEntry {
                scalar_stats: ScalarStats::in_section(Arc::clone(&section), row as u32, &entry),
                ..(*entry).clone()
            })
        })
        .collect();
    // New entries each arrive with a schema of their own; the ones that
    // agree, which is all of a commit's, share one copy from here on.
    share_physical_schemas(&mut entries);
    Ok((entries, Some((bytes, hash))))
}

/// Pulls manifest parts through a [`StorageProvider`] and verifies
/// content-hash on load.
///
/// One `ManifestPartLoader` per `ManifestSnapshot`. The same `Arc<dyn
/// StorageProvider>` is shared with the `DiskCacheStore` —
/// one auth handshake, one connection pool.
///
/// An optional [`MetadataDiskCache`] short-circuits the storage GET
/// when the part's compressed bytes are already on local disk. Because
/// parts are content-addressed, a cache hit can never be stale.
/// Decoded manifest parts a commit carries into the next snapshot.
///
/// An append rewrites the newest part, and a split also touches the one
/// before it, so a small tail covers what the writer actually reads without
/// a refetch. Older parts are dropped from the resident map and reload on
/// demand; the alternative — keeping every live part — grows with the table
/// on an append-only ingest, because nothing is ever removed from the live
/// set and each decoded part holds its entries' inline open blobs.
const RESIDENT_PARTS_CARRIED_FORWARD: usize = 4;

/// Manifest parts fetched + decoded concurrently during one snapshot load.
///
/// Each in-flight part holds its raw bytes, the Avro value tree decoded from
/// them and the entries built out of that — a few times the part's own size —
/// so loading every part at once makes the peak scale with the part count. A
/// table of small superfiles has tens of thousands of parts, which is how an
/// open reached tens of GB before it had answered anything. Bounded, the peak
/// is a function of this number instead, and the fetches still overlap enough
/// to keep the object store busy.
const MANIFEST_PART_LOAD_CONCURRENCY: usize = 32;

/// Whether `entry`'s recorded birth-version range holds any of `versions`,
/// which must be sorted. A part with no range recorded may hold any.
fn may_hold_birth_version(entry: &ManifestPartEntry, versions: &[u64]) -> bool {
    entry.birth_version_range().is_none_or(|(lo, hi)| {
        let first_from_lo = versions.partition_point(|v| *v < lo);
        versions.get(first_from_lo).is_some_and(|v| *v <= hi)
    })
}

/// Await `futs` with at most [`MANIFEST_PART_LOAD_CONCURRENCY`] in flight,
/// returning the results in the order the futures were given.
///
/// Order matters: both callers zip the results back against their part-id
/// list, so completion order would mis-attribute parts.
async fn load_parts_bounded<F>(futs: Vec<F>) -> Vec<F::Output>
where
    F: Future,
{
    stream::iter(futs)
        .buffered(MANIFEST_PART_LOAD_CONCURRENCY)
        .collect::<Vec<_>>()
        .await
}

/// Default ceiling on inline open-blob bytes a manifest snapshot keeps
/// resident, shared across the whole load.
///
/// Sized so a compacted table keeps every blob it has today: a compacted
/// superfile inlines only its 64 KiB parquet tail (its FTS ranges exceed the
/// writer's inline cap), so this covers several thousand of them. A table of
/// small, uncompacted superfiles inlines both FTS ranges per entry and would
/// otherwise grow without limit — 19,980 such entries reached 86 GB.
const DEFAULT_OPEN_BLOB_BUDGET_BYTES: u64 = 512 * (1 << 20);

/// What a loader holds for the term index it last resolved.
enum TermIndexSlot {
    Loaded(Arc<TermIndex>),
    /// The root at `uri` failed in a way every retry would repeat.
    Unusable {
        uri: String,
        failure: PermanentLoadFailure,
    },
}

/// What the list says about one part: where its objects are and what
/// they must hash to.
#[derive(Clone)]
struct PartRefs {
    content_hash: ContentHash,
    uri: String,
    routing: Option<RoutingRef>,
    summaries: Option<SummariesRef>,
}

#[derive(Clone)]
pub struct ManifestPartLoader {
    storage: Arc<dyn StorageProvider>,
    /// Each part's objects, read off the manifest list at construction;
    /// immutable per-`ManifestSnapshot`.
    parts_index: HashMap<PartId, PartRefs>,
    /// On-disk cache for compressed part bytes. `None` disables the
    /// cache (in-process-only supertables, tests, or storage attached
    /// without a `disk_cache_root` configured).
    metadata_disk_cache: Option<Arc<MetadataDiskCache>>,
    /// Consumer memory mode (`summary_centroids_from_superfiles`): load
    /// each part's routing sibling (counts + 1-bit slab, no fp32) when
    /// the list stamps one. Writer handles keep this off — part rebuilds
    /// re-encode the full form and need resident fp32.
    prefer_routing: bool,
    /// Ceiling on the inline open blobs this snapshot's parts keep
    /// resident, shared across every part of the load. See
    /// [`OpenBlobBudget`].
    open_blob_budget: Arc<OpenBlobBudget>,
    /// The term index the list references, loaded once per root and kept
    /// for the loader's life. Keyed by root URI: a successor that carries
    /// the same reference reuses it; a commit that published a delta has a
    /// new root and loads that instead. A root that can never load is kept
    /// as its failure.
    term_index: Arc<Mutex<Option<TermIndexSlot>>>,
    /// Term-index objects reads found gone, shared with the loaders of the
    /// manifests this handle loads after this one: a root that still names
    /// one is read around from its first query (see [`GoneObjects`]).
    term_index_gone: GoneObjects,
    /// The tier chunks read so far, shared by every root this loader goes
    /// through: a delta commit replaces the root, not the tiers.
    tier_chunks: term_index::TierChunkCache,
    /// Resolves the column names a part written before field ids used as
    /// summary keys.
    legacy: Arc<LegacyNames>,
    /// Whether a part load also reads its summaries section; `false` on a handle opened without
    /// statistics ([`SupertableOptions::load_statistics`]).
    statistics: bool,
    /// What the table keeps between queries
    /// ([`SupertableOptions::keep_between_queries`]): under
    /// [`KeepBetweenQueries::Metadata`] the term index reads no slice whole in
    /// the background, and [`Self::forget_query_data`] runs after each query.
    keep: KeepBetweenQueries,
}

impl ManifestPartLoader {
    pub fn new(storage: Arc<dyn StorageProvider>, list: &Manifest) -> Self {
        Self::new_with_cache(storage, list, None)
    }

    /// Like [`Self::new`] but attaches an on-disk part-bytes cache.
    pub fn new_with_cache(
        storage: Arc<dyn StorageProvider>,
        list: &Manifest,
        metadata_disk_cache: Option<Arc<MetadataDiskCache>>,
    ) -> Self {
        Self::new_with_cache_and_mode(storage, list, metadata_disk_cache, false)
    }

    /// Like [`Self::new_with_cache`] with the consumer routing mode
    /// explicit — `prefer_routing` selects each part's routing sibling
    /// when present.
    pub fn new_with_cache_and_mode(
        storage: Arc<dyn StorageProvider>,
        list: &Manifest,
        metadata_disk_cache: Option<Arc<MetadataDiskCache>>,
        prefer_routing: bool,
    ) -> Self {
        Self::new_with_legacy_names(
            storage,
            list,
            metadata_disk_cache,
            prefer_routing,
            LegacyNames::none(),
        )
    }

    /// A loader that can also read parts written before field ids, whose
    /// summary keys are column names `legacy` resolves. Every table with
    /// user columns opens this way.
    pub fn new_with_legacy_names(
        storage: Arc<dyn StorageProvider>,
        list: &Manifest,
        metadata_disk_cache: Option<Arc<MetadataDiskCache>>,
        prefer_routing: bool,
        legacy: LegacyNames,
    ) -> Self {
        let mut idx = HashMap::with_capacity(list.parts.len());
        let mut part_bytes: u64 = 0;
        for entry in &list.parts {
            part_bytes = part_bytes
                .saturating_add(entry.size_bytes_compressed)
                .saturating_add(entry.summaries.as_ref().map_or(0, |s| s.size_bytes))
                .saturating_add(entry.rollups.reference().map_or(0, |r| r.size_bytes));
            idx.insert(
                entry.part_id,
                PartRefs {
                    content_hash: entry.content_hash,
                    uri: entry.uri.clone(),
                    routing: entry.routing.clone(),
                    summaries: entry.summaries.clone(),
                },
            );
        }
        // Keeps every part of the list, so a full load reuses the cache
        // instead of evicting parts before the next load reads them. The
        // latest loader sets the size, whichever list it loads; one for an
        // older list costs refetches until the next load corrects it.
        if let Some(cache) = &metadata_disk_cache {
            cache.keep_whole(KeptWhole::Manifest, part_bytes);
            cache.note_listed(list.manifest_id, listed_objects(list));
        }
        Self {
            storage,
            parts_index: idx,
            metadata_disk_cache,
            prefer_routing,
            open_blob_budget: Arc::new(OpenBlobBudget::new(DEFAULT_OPEN_BLOB_BUDGET_BYTES)),
            term_index: Arc::default(),
            term_index_gone: GoneObjects::default(),
            tier_chunks: term_index::new_tier_chunk_cache(),
            legacy: Arc::new(legacy),
            statistics: true,
            keep: KeepBetweenQueries::All,
        }
    }

    /// This loader keeping between queries what `keep` says.
    pub(crate) fn keeping(mut self, keep: KeepBetweenQueries) -> Self {
        self.keep = keep;
        self
    }

    /// This loader sharing what `before`'s reads found gone of the term index.
    fn after(mut self, before: Option<&ManifestPartLoader>) -> Self {
        if let Some(before) = before {
            self.term_index_gone = before.term_index_gone.clone();
        }
        self
    }

    /// Drop what the term index looked up for earlier queries: its tier
    /// chunks, the slices it kept whole and its decoded runs. The root, the
    /// head levels and the slices' block indexes stay. An index a query is
    /// loading right now holds no runs yet, so it is skipped.
    pub(crate) fn forget_query_data(&self) {
        self.tier_chunks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .forget_query_data();
        if let Ok(slot) = self.term_index.try_lock()
            && let Some(TermIndexSlot::Loaded(index)) = slot.as_ref()
        {
            index.forget_runs();
        }
    }

    /// Bytes of tier chunks, of whole slices and of prefix walks kept, and the decoded runs
    /// kept, for a test that a table keeping only metadata keeps
    /// none.
    #[cfg(test)]
    pub(crate) fn query_data_held(&self) -> (usize, usize, usize, usize) {
        let (tiers, whole, walks) = self
            .tier_chunks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .query_data_bytes();
        let runs = match self.term_index.try_lock().ok().as_deref() {
            Some(Some(TermIndexSlot::Loaded(index))) => index.kept_runs(),
            _ => 0,
        };
        (tiers, whole, walks, runs)
    }

    /// The term index `reference` names, loaded on first use and reused
    /// while the reference is unchanged. A failure every retry would repeat
    /// is kept too, so a broken root is fetched once; an index a read found
    /// an object of gone is dropped for that failure.
    pub(crate) async fn term_index(
        &self,
        reference: &RoutingRef,
        pool: &Arc<ThreadPool>,
    ) -> Result<Arc<TermIndex>, TermIndexError> {
        let mut slot = self.term_index.lock().await;
        let gone = match slot.as_ref() {
            Some(TermIndexSlot::Loaded(index)) if index.root_uri() == reference.uri => {
                match index.missing_object() {
                    None => return Ok(Arc::clone(index)),
                    Some(missing) => Some(missing.to_owned()),
                }
            }
            Some(TermIndexSlot::Unusable { uri, failure }) if *uri == reference.uri => {
                return Err(failure.clone().into());
            }
            _ => None,
        };
        if let Some(missing) = gone {
            return Err(Self::read_around(&mut slot, reference, missing));
        }
        match TermIndex::load(
            Arc::clone(&self.storage),
            self.metadata_disk_cache.clone(),
            reference,
        )
        .await
        {
            Ok(index) => {
                // A root a commit wrote after a read found one of its objects gone. Storage that
                // cannot be asked leaves the root in use: a read through a gone object still
                // fails and notes it, as the first read did.
                match self
                    .term_index_gone
                    .still_gone(self.storage.as_ref(), index.root())
                    .await
                {
                    Ok(Some(missing)) => {
                        return Err(Self::read_around(&mut slot, reference, missing));
                    }
                    Ok(None) => {}
                    Err(error) => {
                        warn!(root = %reference.uri, %error, "term index: could not ask storage about an object a read found gone; using the root");
                    }
                }
                let mut index = index
                    .with_tier_chunk_cache(Arc::clone(&self.tier_chunks))
                    .with_lookup_pool(Arc::clone(pool))
                    .noting_gone_in(self.term_index_gone.clone());
                if self.keep == KeepBetweenQueries::Metadata {
                    index = index.without_promotion();
                }
                let index = Arc::new(index);
                *slot = Some(TermIndexSlot::Loaded(Arc::clone(&index)));
                Ok(index)
            }
            Err(e) => {
                if let Some(failure) = e.as_permanent() {
                    if e.is_not_found() {
                        warn!(
                            root = %reference.uri,
                            error = %e,
                            "term index: the root is gone; queries read without the index until maintenance rebuilds it"
                        );
                    }
                    *slot = Some(TermIndexSlot::Unusable {
                        uri: reference.uri.clone(),
                        failure,
                    });
                }
                Err(e)
            }
        }
    }

    /// Keep the root at `reference` as unusable for `missing`, an object of it
    /// that is gone, so queries read without the index until maintenance
    /// rebuilds it; the failure to hand back.
    fn read_around(
        slot: &mut Option<TermIndexSlot>,
        reference: &RoutingRef,
        missing: String,
    ) -> TermIndexError {
        warn!(
            root = %reference.uri,
            object = %missing,
            "term index: an object the root names is gone; queries read without the index until maintenance rebuilds it"
        );
        let failure = PermanentLoadFailure::NotFound(missing);
        *slot = Some(TermIndexSlot::Unusable {
            uri: reference.uri.clone(),
            failure: failure.clone(),
        });
        failure.into()
    }

    /// This loader reading no summaries sections: every part's superfiles read as unavailable.
    fn without_statistics(mut self) -> Self {
        self.statistics = false;
        self
    }

    /// Fetch + verify + decode one part. Returns the parsed
    /// `Arc<ManifestPart>`.
    ///
    /// Consults the on-disk cache first (a hit skips the storage GET);
    /// on a miss the freshly-fetched bytes are written back to the
    /// cache (best-effort) before decoding.
    pub async fn load(&self, part_id: PartId) -> Result<Arc<ManifestPart>, ManifestLoadError> {
        self.load_with_form(part_id, self.prefer_routing, self.statistics)
            .await
    }

    /// [`Self::load`] without the part's summaries section, for a caller that
    /// reads only which superfiles the part lists and where they are stored:
    /// one GET instead of two, and no statistics decoded. The part's
    /// superfiles read their statistics as unavailable, so it must not be
    /// kept, served to a query or carried into a commit.
    async fn load_without_statistics(
        &self,
        part_id: PartId,
    ) -> Result<Arc<ManifestPart>, ManifestLoadError> {
        self.load_with_form(part_id, self.prefer_routing, false)
            .await
    }

    /// [`Self::load`] forced to the FULL wire form (fp32 summaries intact)
    /// regardless of the loader's routing preference — the user-table
    /// centroid hydration reads full parts once even on consumers that
    /// open with routing siblings.
    pub async fn load_full(&self, part_id: PartId) -> Result<Arc<ManifestPart>, ManifestLoadError> {
        self.load_with_form(part_id, false, self.statistics).await
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            name = "manifest.part_load",
            skip_all,
            fields(
                part_id = ?part_id,
                prefer_routing = prefer_routing,
                cache_hit = tracing::field::Empty,
                bytes = tracing::field::Empty
            )
        )
    )]
    async fn load_with_form(
        &self,
        part_id: PartId,
        prefer_routing: bool,
        statistics: bool,
    ) -> Result<Arc<ManifestPart>, ManifestLoadError> {
        let refs = self.refs(part_id)?;
        // Routing decode lands in the stripped in-memory shape; both forms
        // are content-addressed, so the disk cache can never mix them.
        let (expected_hash, uri) = match (prefer_routing, &refs.routing) {
            (true, Some(routing)) => (&routing.content_hash, &routing.uri),
            _ => (&refs.content_hash, &refs.uri),
        };

        // The part and its summaries section are fetched together: the
        // list entry names both, so the section's round trip overlaps the
        // part's instead of following its decode.
        let section = async {
            match statistics {
                true => self.section(refs).await,
                false => Ok(None),
            }
        };
        let (parsed, section) = join!(self.load_part_bytes(expected_hash, uri), section);
        let mut part = parsed?;
        if part.part_id != part_id {
            return Err(ManifestLoadError::PartIdMismatch {
                listed: part_id,
                decoded: part.part_id,
            });
        }
        if !statistics && refs.summaries.is_some() {
            mark_statistics_unavailable(&mut part);
            return Ok(Arc::new(part));
        }
        Ok(Arc::new(attach_summaries(
            part,
            refs.summaries.as_ref(),
            section,
        )?))
    }

    /// What the list says about part `part_id`.
    fn refs(&self, part_id: PartId) -> Result<&PartRefs, ManifestLoadError> {
        self.parts_index
            .get(&part_id)
            .ok_or(ManifestLoadError::PartNotInList { part_id })
    }

    /// The summaries section `refs` names, when this loader reads statistics and the part has one.
    async fn section(
        &self,
        refs: &PartRefs,
    ) -> Result<Option<Arc<SummariesSection>>, ManifestLoadError> {
        match refs.summaries.as_ref().filter(|_| self.statistics) {
            Some(reference) => self.load_summaries(reference).await.map(Some),
            None => Ok(None),
        }
    }

    /// A copy of this loader that also reads the summaries sections, sharing the term index and
    /// tier chunks already read.
    fn reading_statistics(&self) -> Self {
        Self {
            statistics: true,
            ..self.clone()
        }
    }

    /// `part`, loaded without its statistics, with its summaries section attached; `part` itself
    /// when it has none.
    async fn with_section(
        &self,
        part: &Arc<ManifestPart>,
    ) -> Result<Arc<ManifestPart>, ManifestLoadError> {
        let refs = self.refs(part.part_id)?;
        if refs.summaries.is_none() {
            return Ok(Arc::clone(part));
        }
        let section = self.section(refs).await;
        Ok(Arc::new(attach_summaries(
            (**part).clone(),
            refs.summaries.as_ref(),
            section,
        )?))
    }

    /// Fetch, verify and decode one part's bytes, through the disk cache.
    async fn load_part_bytes(
        &self,
        expected_hash: &ContentHash,
        uri: &str,
    ) -> Result<ManifestPart, ManifestLoadError> {
        // Disk-cache hit: bytes are verified against `expected_hash`
        // inside `get`, so they're known-good here.
        if let Some(cache) = &self.metadata_disk_cache
            && let Some(bytes) = cache.get(expected_hash).await
        {
            record("cache_hit", true);
            record("bytes", bytes.len() as u64);
            return decode_part_off_thread(
                Bytes::from(bytes),
                Arc::clone(&self.open_blob_budget),
                Arc::clone(&self.legacy),
            )
            .await;
        }
        record("cache_hit", false);

        let (bytes, _) = self
            .storage
            .get(uri)
            .await
            .map_err(ManifestLoadError::Storage)?;
        record("bytes", bytes.len() as u64);
        // Hash verify runs inside the same blocking task as the decode:
        // blake3 over a multi-hundred-MiB part is CPU the polling task
        // must not absorb (it serializes the nominally-concurrent part
        // fan exactly like the inline decode used to).
        let parsed = verify_and_decode_part_off_thread(
            bytes.clone(),
            *expected_hash,
            Arc::clone(&self.open_blob_budget),
            Arc::clone(&self.legacy),
        )
        .await?;
        // Populate the cache for next time (best-effort; the hash was
        // verified above, satisfying `put`'s contract).
        if let Some(cache) = &self.metadata_disk_cache {
            cache.put(*expected_hash, bytes).await;
        }
        Ok(parsed)
    }

    /// Fetch, verify and parse a summaries section: from the disk cache
    /// when it holds the section, else from storage and into the cache.
    ///
    /// A section in the cache is verified against its hash, streamed, and
    /// parsed from its header and tables alone; its groups are read back
    /// from the cache file on first use, each checked against the hash it
    /// had when the file was verified, so the handle holds none of its
    /// bytes and never reads a group the section did not hold. A cache file
    /// that is not the section (a crash left it torn) is removed and the
    /// section fetched from storage. A section from storage is verified and
    /// parsed whole, off the runtime as a part is, then handed to the cache
    /// and read from there too; with no cache, or one that cannot take it,
    /// the open reads only the section's header and its groups are fetched
    /// together on first use, so the handle holds none of its bytes either
    /// way. A section in the cache pins its cache file, so no other occupant
    /// of the cache evicts it while the section lives.
    async fn load_summaries(
        &self,
        reference: &SummariesRef,
    ) -> Result<Arc<SummariesSection>, ManifestLoadError> {
        if let Some(cache) = &self.metadata_disk_cache
            && let Some(section) =
                open_cached_summaries_off_thread(Arc::clone(cache), reference.content_hash).await?
        {
            return Ok(Arc::new(section));
        }
        if self.metadata_disk_cache.is_none() {
            let len = usize::try_from(reference.size_bytes).map_err(|_| {
                ManifestLoadError::Summaries(SummariesError::Malformed(
                    "a section is too large for this platform".to_string(),
                ))
            })?;
            let head = read_summaries_head(&self.storage, &reference.uri, len).await?;
            let (storage, uri, content_hash) = (
                Arc::clone(&self.storage),
                reference.uri.clone(),
                reference.content_hash,
            );
            let section = summaries_task(move || {
                SummariesSection::open_stored(head, len, content_hash, storage, uri)
                    .map_err(ManifestLoadError::from)
            })
            .await?;
            return Ok(Arc::new(section));
        }
        let (bytes, _) = self
            .storage
            .get(&reference.uri)
            .await
            .map_err(ManifestLoadError::Storage)?;
        let (section, group_hashes) =
            parse_summaries_off_thread(bytes.clone(), reference.content_hash).await?;
        let section = Arc::new(section);
        release_section(
            Arc::clone(&section),
            reference.content_hash,
            bytes,
            &reference.uri,
            &self.storage,
            self.metadata_disk_cache.as_ref(),
            Some(group_hashes),
        )
        .await?;
        Ok(section)
    }
}

/// The header of the section at `uri`, `len` bytes long: its fixed header,
/// superfile ids, directory and group table, and nothing of its groups.
/// The fixed header is read first to learn the tables' length, then the
/// rest of the tables in one more range when they reach past it.
async fn read_summaries_head(
    storage: &Arc<dyn StorageProvider>,
    uri: &str,
    len: usize,
) -> Result<Bytes, ManifestLoadError> {
    if len == 0 {
        return Err(SummariesError::Truncated {
            what: "header",
            needed: HEADER_BYTES,
            had: 0,
        }
        .into());
    }
    let fixed_len = len.min(HEADER_BYTES);
    let prefix = storage
        .get_range(uri, 0..fixed_len as u64)
        .await
        .map_err(ManifestLoadError::Storage)?;
    if prefix.len() != fixed_len {
        return Err(SummariesError::Truncated {
            what: "fixed header",
            needed: fixed_len,
            had: prefix.len(),
        }
        .into());
    }
    let tables_end = head_length(&prefix)?;
    if tables_end > len {
        return Err(SummariesError::Truncated {
            what: "tables",
            needed: tables_end,
            had: len,
        }
        .into());
    }
    let mut head = Vec::with_capacity(tables_end);
    head.extend_from_slice(&prefix);
    if tables_end > prefix.len() {
        let rest = storage
            .get_range(uri, prefix.len() as u64..tables_end as u64)
            .await
            .map_err(ManifestLoadError::Storage)?;
        if rest.len() != tables_end - prefix.len() {
            return Err(SummariesError::Truncated {
                what: "tables",
                needed: tables_end,
                had: prefix.len() + rest.len(),
            }
            .into());
        }
        head.extend_from_slice(&rest);
    } else {
        head.truncate(tables_end);
    }
    Ok(Bytes::from(head))
}

/// Give a sectioned part's entries their rows of its summaries section,
/// `section` being what the loader fetched for `reference`. A part written
/// without a section keeps its inline statistics.
///
/// A section that could not be read, or that does not match the part,
/// leaves the part's entries without statistics, after a warning: the
/// statistics only prune, and a reader that keeps every superfile is
/// still right, while a table that cannot be opened is not. The one
/// error that still fails the load is a credential refusal, which is
/// not about the section.
fn attach_summaries(
    mut part: ManifestPart,
    reference: Option<&SummariesRef>,
    section: Result<Option<Arc<SummariesSection>>, ManifestLoadError>,
) -> Result<ManifestPart, ManifestLoadError> {
    let Some(reference) = reference else {
        return Ok(part);
    };
    let section = match section {
        Ok(Some(section)) => section,
        Ok(None) => return Ok(part),
        Err(error) if error.is_permission_denied() => return Err(error),
        Err(error) => {
            warn!(
                part_id = %part.part_id,
                uri = %reference.uri,
                %error,
                "summaries section unreadable; the part's superfiles read as having no statistics"
            );
            mark_statistics_unavailable(&mut part);
            return Ok(part);
        }
    };
    if let Err(error) = section_matches_part(&section, &part) {
        warn!(
            part_id = %part.part_id,
            uri = %reference.uri,
            %error,
            "summaries section does not match its part; its superfiles read as having no statistics"
        );
        mark_statistics_unavailable(&mut part);
        return Ok(part);
    }
    for (row, entry) in part.superfiles.iter_mut().enumerate() {
        let stats = ScalarStats::in_section(Arc::clone(&section), row as u32, entry);
        match Arc::get_mut(entry) {
            Some(entry) => entry.scalar_stats = stats,
            None => {
                *entry = Arc::new(SuperfileEntry {
                    scalar_stats: stats,
                    ..(**entry).clone()
                })
            }
        }
    }
    Ok(part)
}

/// Mark every entry of `part` as reading a section this handle could not:
/// no statistics for the readers, and a commit that will not write the
/// entries into a new section from that nothing.
fn mark_statistics_unavailable(part: &mut ManifestPart) {
    for entry in part.superfiles.iter_mut() {
        match Arc::get_mut(entry) {
            Some(entry) => entry.scalar_stats = ScalarStats::Unavailable,
            None => {
                *entry = Arc::new(SuperfileEntry {
                    scalar_stats: ScalarStats::Unavailable,
                    ..(**entry).clone()
                })
            }
        }
    }
}

/// Whether `section` is `part`'s: written for its id (when the section
/// carries one) and holding its superfiles, row for row.
fn section_matches_part(
    section: &SummariesSection,
    part: &ManifestPart,
) -> Result<(), SummariesError> {
    if let Some(written_for) = section.part_id()
        && written_for != part.part_id
    {
        return Err(SummariesError::Malformed(format!(
            "section written for part {written_for}, this part is {}",
            part.part_id
        )));
    }
    if section.superfile_ids().len() != part.superfiles.len() {
        return Err(SummariesError::Malformed(format!(
            "section holds {} superfiles, the part {}",
            section.superfile_ids().len(),
            part.superfiles.len()
        )));
    }
    for (row, entry) in part.superfiles.iter().enumerate() {
        if section.superfile_ids()[row] != entry.superfile_id {
            return Err(SummariesError::Malformed(format!(
                "section row {row} is superfile {}, the part's is {}",
                section.superfile_ids()[row],
                entry.superfile_id
            )));
        }
    }
    Ok(())
}

/// Parse `bytes` as a section, off the runtime, and check them against
/// `expected_hash`, the hash the section was named by: blake3 over a
/// section of thousands of columns is CPU the polling task must not
/// absorb. The groups are hashed in the same pass
/// ([`SummariesSection::parse_hashed`]), and their hashes returned for the
/// section to check its reads against once it lets go of its bytes. Bytes
/// that are not the section read as a hash mismatch whether or not they
/// parse.
async fn parse_summaries_off_thread(
    bytes: Bytes,
    expected_hash: ContentHash,
) -> Result<(SummariesSection, Vec<ContentHash>), ManifestLoadError> {
    let mismatch = move |actual: ContentHash| ManifestLoadError::ContentHashMismatch {
        expected: expected_hash.to_hex(),
        actual: actual.to_hex(),
    };
    let parse_then_verify = move || match SummariesSection::parse_hashed(bytes.clone()) {
        Ok((_, actual, _)) if actual != expected_hash => Err(mismatch(actual)),
        Ok((section, _, group_hashes)) => Ok((section, group_hashes)),
        Err(error) => {
            let actual = ContentHash::of(&bytes);
            if actual != expected_hash {
                return Err(mismatch(actual));
            }
            Err(ManifestLoadError::from(error))
        }
    };
    summaries_task(parse_then_verify).await
}

/// Open the section cached under `hash`, off the runtime: a verifying
/// read of the cache file, which keeps its header. `None` when the cache
/// does not hold it whole.
async fn open_cached_summaries_off_thread(
    cache: Arc<MetadataDiskCache>,
    hash: ContentHash,
) -> Result<Option<SummariesSection>, ManifestLoadError> {
    summaries_task(move || {
        SummariesSection::open_cached(&cache, hash).map_err(ManifestLoadError::from)
    })
    .await
}

/// Run `task`, a section read or parse, as a blocking task under the
/// current span; a task that does not finish reads as a malformed section.
async fn summaries_task<T, F>(task: F) -> Result<T, ManifestLoadError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ManifestLoadError> + Send + 'static,
{
    match spawn_blocking(carry_span(task)).await {
        Ok(result) => result,
        Err(join_error) => Err(ManifestLoadError::Summaries(SummariesError::Malformed(
            format!("section task failed: {join_error}"),
        ))),
    }
}

/// Let `section`, whose `bytes` hash to `hash` and are stored at `uri` in
/// `storage`, go of them: handed to the metadata disk cache and read back
/// from there when one is attached and takes it, else read back by range
/// from `uri`. Each group's reads are checked against `group_hashes` when
/// the caller hashed the groups already, else against hashes taken off the
/// runtime here.
async fn release_section(
    section: Arc<SummariesSection>,
    hash: ContentHash,
    bytes: Bytes,
    uri: &str,
    storage: &Arc<dyn StorageProvider>,
    cache: Option<&Arc<MetadataDiskCache>>,
    group_hashes: Option<Vec<ContentHash>>,
) -> Result<(), ManifestLoadError> {
    if let Some(cache) = cache
        && cache.put(hash, bytes).await
        && let Some(pin) = cache.pin(hash)
    {
        return summaries_task(move || {
            section.read_groups_from(pin, group_hashes);
            Ok(())
        })
        .await;
    }
    let (storage, uri) = (Arc::clone(storage), uri.to_owned());
    summaries_task(move || {
        section.read_groups_from_storage(storage, uri, group_hashes);
        Ok(())
    })
    .await
}

/// Read into `list`'s entries the rollups that live in objects of their own
/// ([`rollups`]), every part at once: from `current`'s entry for the same
/// part and object when that handle read them, else through the disk cache,
/// else from storage. A refresh after a lost commit race reads only the
/// rollups of parts the handle has not seen.
///
/// An object that cannot be read, or is not its part's, leaves the part
/// unread after a warning: its bounds and term ranges only prune, a reader
/// that keeps the part is still right, and the token totals a query scores
/// with come from the part itself (`ManifestSnapshot::derive_length_totals`),
/// while a commit will not rewrite the part (see [`RollupsAt::Unread`]). A
/// credential refusal is not about the object and fails the load.
async fn fill_rollups(
    list: &mut Manifest,
    current: Option<&Manifest>,
    storage: &Arc<dyn StorageProvider>,
    cache: Option<&Arc<MetadataDiskCache>>,
) -> Result<(), ManifestLoadError> {
    let held: HashMap<PartId, &ManifestPartEntry> = current
        .map(|current| {
            current
                .parts
                .iter()
                .filter(|entry| !entry.rollups.is_unread())
                .map(|entry| (entry.part_id, entry))
                .collect()
        })
        .unwrap_or_default();
    let mut to_read: Vec<(usize, PartId, RollupsRef)> = Vec::new();
    for (at, entry) in list.parts.iter_mut().enumerate() {
        let RollupsAt::Unread(reference) = &entry.rollups else {
            continue;
        };
        match held.get(&entry.part_id) {
            Some(held) if held.rollups.reference() == Some(reference) => {
                entry.scalar_stats_agg = held.scalar_stats_agg.clone();
                if held.rollups.holds_text() {
                    entry.fts_summary_agg = held.fts_summary_agg.clone();
                    entry.fts_length_totals = held.fts_length_totals.clone();
                }
                entry.rollups = held.rollups.clone();
            }
            _ => to_read.push((at, entry.part_id, reference.clone())),
        }
    }
    if to_read.is_empty() {
        return Ok(());
    }
    let reads = to_read
        .iter()
        .map(|(_, part_id, reference)| read_rollups(storage, cache, reference, *part_id))
        .collect::<Vec<_>>();
    let read = load_parts_bounded(reads).await;
    for ((at, part_id, reference), result) in to_read.into_iter().zip(read) {
        let entry = &mut list.parts[at];
        match result {
            Ok(Rollups { bounds, text }) => {
                entry.scalar_stats_agg = Arc::new(bounds);
                entry.rollups = match text {
                    Some(text) => {
                        entry.fts_summary_agg = text.summaries;
                        entry.fts_length_totals = text.length_totals;
                        RollupsAt::Stored(reference)
                    }
                    None => RollupsAt::StoredBounds(reference),
                };
            }
            Err(error) if error.is_permission_denied() => return Err(error),
            Err(error) => warn!(
                %part_id,
                uri = %reference.uri,
                %error,
                "rollups object unreadable; the part is kept by every prune and not rewritten"
            ),
        }
    }
    Ok(())
}

/// The objects of `list` the metadata cache may retire once a newer list
/// drops them: each part, its routing sibling and rollups, which a reader
/// fetches again when they are gone. Not a summaries section: a handle reads
/// it in place for its whole life, pinned, and another cache over the same
/// folder cannot see that pin.
fn listed_objects(list: &Manifest) -> HashSet<ContentHash> {
    list.parts
        .iter()
        .flat_map(|entry| {
            [
                Some(entry.content_hash),
                entry.routing.as_ref().map(|routing| routing.content_hash),
                entry
                    .rollups
                    .reference()
                    .map(|rollups| rollups.content_hash),
            ]
        })
        .flatten()
        .collect()
}

/// Fetch, verify and parse one part's rollups object: from the disk cache
/// when it holds the bytes, else from storage and into the cache. The hash
/// and the parse run off the runtime, as a part's do.
async fn read_rollups(
    storage: &Arc<dyn StorageProvider>,
    cache: Option<&Arc<MetadataDiskCache>>,
    reference: &RollupsRef,
    part_id: PartId,
) -> Result<Rollups, ManifestLoadError> {
    if let Some(cache) = cache
        && let Some(bytes) = cache.get(&reference.content_hash).await
    {
        return parse_rollups_off_thread(Bytes::from(bytes), None, part_id).await;
    }
    let (bytes, _) = storage
        .get(&reference.uri)
        .await
        .map_err(ManifestLoadError::Storage)?;
    let rollups =
        parse_rollups_off_thread(bytes.clone(), Some(reference.content_hash), part_id).await?;
    if let Some(cache) = cache {
        cache.put(reference.content_hash, bytes).await;
    }
    Ok(rollups)
}

/// Parse a rollups object off the runtime, first checking its bytes against
/// `expected_hash` when they came from storage rather than the verified disk
/// cache.
async fn parse_rollups_off_thread(
    bytes: Bytes,
    expected_hash: Option<ContentHash>,
    part_id: PartId,
) -> Result<Rollups, ManifestLoadError> {
    let verify_then_parse = move || {
        if let Some(expected) = expected_hash {
            let actual = ContentHash::of(&bytes);
            if actual != expected {
                return Err(ManifestLoadError::ContentHashMismatch {
                    expected: expected.to_hex(),
                    actual: actual.to_hex(),
                });
            }
        }
        rollups::parse(&bytes, part_id).map_err(ManifestLoadError::from)
    };
    spawn_blocking(carry_span(verify_then_parse))
        .await
        .map_err(ManifestLoadError::task("rollups parse"))?
}

/// One consumer's hydrated user-table fp32 fine centroids, built once per
/// manifest generation from the FULL manifest parts (the user table's
/// content-addressed store for summary fp32 — the slow-CAS analog). Keyed
/// by `manifest_id`; a membership change rebuilds it on the next rescore.
/// Resident by design: user summaries are per-fragment cells (~100 MB at
/// 100M docs), unlike the hidden table's fine fp32 (spilled section).
pub(crate) struct UserCentroidCache {
    pub(crate) manifest_id: u64,
    /// `(superfile_id, column)` → per-cell `(cell_id, fp32 centroids)`.
    pub(crate) cells: HashMap<(Uuid, FieldId), Vec<(Option<u32>, Arc<Vec<f32>>)>>,
}

impl UserCentroidCache {
    /// One cell's fp32 fine centroids, when the cache carries them.
    pub(crate) fn cell(
        &self,
        superfile_id: Uuid,
        column: FieldId,
        cell_id: Option<u32>,
    ) -> Option<Arc<Vec<f32>>> {
        self.cells
            .get(&(superfile_id, column))?
            .iter()
            .find(|(id, _)| *id == cell_id)
            .map(|(_, fp32)| Arc::clone(fp32))
    }

    /// Build from fully-loaded parts: every entry's summary cells that
    /// carry resident fp32.
    pub(crate) fn from_parts(manifest_id: u64, parts: &[Arc<ManifestPart>]) -> Self {
        let mut cells: HashMap<(Uuid, FieldId), Vec<(Option<u32>, Arc<Vec<f32>>)>> = HashMap::new();
        for part in parts {
            for entry in &part.superfiles {
                for (column, summary) in &entry.vector_summary {
                    let list = cells.entry((entry.superfile_id, *column)).or_default();
                    for cell in &summary.cells {
                        if cell.clusters.vectors_resident() && cell.clusters.n_cent > 0 {
                            list.push((cell.cell_id, Arc::new(cell.clusters.centroids.clone())));
                        }
                    }
                }
            }
        }
        Self { manifest_id, cells }
    }
}

/// Decode part bytes off the async runtime. Part decode is a CPU wave
/// (multi-MiB Avro payloads carrying centroid summaries and open blobs);
/// running it inline used to serialize every part behind one polling
/// task, so 18 nominally-concurrent part loads decoded one at a time.
/// `spawn_blocking` keeps the runtime free to drive the remaining
/// fetches while decodes run in parallel on the blocking pool.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(name = "manifest.part_decode", skip_all, fields(bytes = bytes.len() as u64))
)]
async fn decode_part_off_thread(
    bytes: Bytes,
    budget: Arc<OpenBlobBudget>,
    legacy: Arc<LegacyNames>,
) -> Result<ManifestPart, ManifestLoadError> {
    let decoded = spawn_blocking(carry_span(move || {
        part::decode_with_blob_budget(&bytes, &budget, &legacy)
    }))
    .await
    .map_err(ManifestLoadError::task("part decode"))?;
    Ok(decoded?)
}

/// [`decode_part_off_thread`] preceded by a blake3 content-hash check on
/// the same blocking task, for the storage-GET path where the bytes are
/// not yet verified.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(
        name = "manifest.part_verify_decode",
        skip_all,
        fields(bytes = bytes.len() as u64)
    )
)]
async fn verify_and_decode_part_off_thread(
    bytes: Bytes,
    expected_hash: ContentHash,
    budget: Arc<OpenBlobBudget>,
    legacy: Arc<LegacyNames>,
) -> Result<ManifestPart, ManifestLoadError> {
    let verify_then_decode = move || {
        let actual_hash = ContentHash::of(&bytes);
        if actual_hash != expected_hash {
            return Err(ManifestLoadError::ContentHashMismatch {
                expected: expected_hash.to_hex(),
                actual: actual_hash.to_hex(),
            });
        }
        part::decode_with_blob_budget(&bytes, &budget, &legacy).map_err(ManifestLoadError::from)
    };
    spawn_blocking(carry_span(verify_then_decode))
        .await
        .map_err(ManifestLoadError::task("part verify and decode"))?
}

/// Errors raised by [`ManifestSnapshot::part`] and [`ManifestPartLoader::load`].
///
/// Standalone (not folded into the supertable-level
/// `OpenError`) so the per-part load surface stays narrowly
/// testable in isolation.
#[derive(Debug, thiserror::Error)]
pub enum ManifestLoadError {
    /// Pointer not found in storage.
    #[error("pointer not found in storage")]
    PointerNotFound,
    /// The pointer this handle had been reading has since been deleted, i.e.
    /// the table was dropped and purged. Unlike [`Self::PointerNotFound`]
    /// ("never had one"), the handle must be discarded, not refreshed.
    #[error("manifest pointer was deleted while this handle was open")]
    PointerVanished,
    #[error("already loaded")]
    AlreadyLoaded,
    /// Pointer parse error.
    #[error("pointer parse error: {0}")]
    PointerParse(String),
    /// Caller invoked `ManifestSnapshot::part(...)` on an in-process-only
    /// manifest (no storage attached). The hierarchical manifest
    /// has no on-disk parts to load from.
    #[error("no storage / loader attached to this manifest")]
    NoLoaderAttached,

    #[error("list parse error: {0}")]
    ListParse(#[source] list::ListParseError),
    /// `part_id` isn't in this manifest's list. Either the caller
    /// passed a stale id (pre-refresh) or the manifest list is
    /// missing an entry.
    #[error("part_id not in manifest list: {part_id}")]
    PartNotInList { part_id: PartId },
    /// The part the list names `listed` decodes as part `decoded`: a corrupt list that names one
    /// part under two ids. Its hash checks pass, as the bytes are the part's own.
    #[error("manifest list names part {decoded} as {listed}")]
    PartIdMismatch { listed: PartId, decoded: PartId },
    /// Storage backend returned an error.
    #[error("storage error during part load: {0}")]
    Storage(#[source] StorageError),
    /// Computed blake3 of the loaded bytes didn't match the
    /// manifest list's recorded `content_hash`. The bad bytes
    /// are **not** auto-refetched — a mismatch indicates
    /// corruption, not a transient race, so it's surfaced as
    /// a caller-visible failure rather than papered over.
    #[error("content-hash mismatch: expected {expected}, got {actual}")]
    ContentHashMismatch { expected: String, actual: String },
    /// Avro / zstd / version-incompat parse failure.
    #[error("part parse failed")]
    Parse(#[from] part::PartParseError),
    /// Slow-state blob hydration failed while the list carries a ref —
    /// missing object, hash mismatch, decode failure, or an entry count
    /// that disagrees with the list. Corruption, not a race: surfaced as
    /// a load failure rather than silently degrading to the part fan (a
    /// quiet fallback here concealed real defects across whole bench
    /// cycles).
    #[error("slow vector-state hydration failed: {0}")]
    SlowStateHydration(String),
    /// The term index the list references could not be used.
    #[error("term index: {0}")]
    TermIndex(#[source] Box<TermIndexError>),
    /// A part's summaries section did not parse. Loads do not fail on
    /// it: the part's superfiles read as having no statistics instead
    /// (see `attach_summaries`), with the error in the log.
    #[error("summaries section: {0}")]
    Summaries(#[from] SummariesError),
    /// A part's rollups object did not parse. Loads do not fail on it: the
    /// part reads as unread instead (see `fill_rollups`), with the error in
    /// the log.
    #[error("rollups object: {0}")]
    Rollups(#[from] RollupsError),
    /// A task loading part of the manifest did not finish: it panicked, or
    /// the runtime shut down under it. A fault of the engine's, not of the
    /// bytes it was loading.
    #[error("{what} task did not finish: {source}")]
    Task {
        what: &'static str,
        #[source]
        source: JoinError,
    },
}

impl From<TermIndexError> for ManifestLoadError {
    fn from(e: TermIndexError) -> Self {
        ManifestLoadError::TermIndex(Box::new(e))
    }
}

impl ManifestLoadError {
    /// True when the backend refused the credentials in use.
    /// Build [`Self::Task`] for the `what` task, to map a join error with.
    fn task(what: &'static str) -> impl FnOnce(JoinError) -> Self {
        move |source| Self::Task { what, source }
    }

    pub(crate) fn is_permission_denied(&self) -> bool {
        match self {
            ManifestLoadError::Storage(e) => e.is_permission_denied(),
            ManifestLoadError::TermIndex(e) => e.is_permission_denied(),
            _ => false,
        }
    }
}

/// Where a superfile's per-column scalar statistics live.
///
/// Every reader asks for one column at a time ([`Self::column`]); the
/// commit reads every column in place ([`Self::columns`]); the tallies in
/// tests take the whole map ([`Self::map`]).
#[derive(Debug, Clone)]
pub enum ScalarStats {
    /// Decoded, one aggregate per column: the hidden table's entries, parts
    /// written before summaries sections existed, in-memory tables, and a
    /// writer's new entries until the commit sections them.
    Inline(HashMap<FieldId, ScalarStatsAgg>),
    /// A row of a part's summaries section, decoded per column on request
    /// (see [`summaries`]): what every entry of a persisted user table
    /// holds, so a handle's cost per superfile does not grow with the
    /// column count.
    ///
    /// The section holds no row for a column the entry records as constant
    /// ([`SuperfileEntry::constant_columns`]); `constant` answers for those.
    /// Built only by [`Self::in_section`], from the entry, so a sectioned
    /// entry never loses its constant columns.
    Section {
        section: Arc<SummariesSection>,
        row: u32,
        constant: ConstantOverlay,
    },
    /// A row of a section the loader could not read, or could not match
    /// to its part. Reads see no statistics, as they would of an empty
    /// map, and keep the superfile. A commit, though, refuses to write
    /// such an entry into a new section (`section_entries`) and appends
    /// beside its part rather than into it, so a failure to read the
    /// statistics never becomes their loss; a fresh handle reads the
    /// section again. A [`Self::Section`] row whose group cannot be read
    /// back from the cache is treated the same way ([`Self::readable`]), and so is every row of a
    /// handle opened without statistics ([`ManifestSnapshot::statistics_loaded`]).
    Unavailable,
}

impl Default for ScalarStats {
    fn default() -> Self {
        Self::Inline(HashMap::new())
    }
}

impl From<HashMap<FieldId, ScalarStatsAgg>> for ScalarStats {
    fn from(map: HashMap<FieldId, ScalarStatsAgg>) -> Self {
        Self::Inline(map)
    }
}

/// A superfile's columns that hold one value in every one of its rows (null
/// throughout, or one value and no nulls), recorded on its entry
/// ([`SuperfileEntry::constant_columns`]) in place of a statistics row each.
/// Such a column's statistics follow from the value and the row count, so a
/// wide table of mostly-empty or mostly-false columns does not pay a row per
/// column per superfile for them.
///
/// The columns are grouped by value, and each group's statistics are built
/// once and handed out by reference: a table of thousands of flags holds a
/// group or two per superfile, not an aggregate per column.
///
/// Held as the bytes a part carries, and decoded only when a reader first
/// asks for a column: a part load reads every entry of the part, and most of
/// them no statement ever asks.
///
/// The columns stay stored in the superfile, with their values: this records
/// what their statistics say, nothing about the file's layout, so any
/// Parquet reader still reads every column as before.
#[derive(Debug)]
pub struct ConstantColumns {
    /// The record as a part entry carries it ([`Self::to_bytes`]).
    bytes: Vec<u8>,
    /// The superfile's rows, which each group's statistics are built over.
    n_docs: u64,
    /// The groups, decoded on first use. None when the bytes do not read
    /// back: the columns then have no statistics, which every reader takes
    /// as "cannot tell", so a corrupt record costs its superfile's pruning,
    /// not the part.
    groups: OnceLock<Vec<ConstantGroup>>,
}

impl PartialEq for ConstantColumns {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes && self.n_docs == other.n_docs
    }
}

/// The columns of one superfile that hold the same one value.
#[derive(Debug)]
struct ConstantGroup {
    /// The value every row holds; a typed null for columns null throughout.
    value: ScalarValue,
    ids: IdSet,
    /// [`ScalarStatsAgg::constant`] of `value` over the superfile's rows,
    /// built when one of the group's columns is first asked for: a query
    /// asks a few columns, and builds only their groups'. None when it
    /// cannot be built, which leaves the group's columns without statistics.
    stats: OnceLock<Option<ScalarStatsAgg>>,
}

impl ConstantGroup {
    fn stats(&self, n_docs: u64) -> Option<&ScalarStatsAgg> {
        self.stats
            .get_or_init(|| ScalarStatsAgg::constant(&self.value, n_docs))
            .as_ref()
    }
}

impl ConstantColumns {
    /// The constant columns among a new superfile's statistics `stats`, over
    /// its `n_docs` rows; `None` when it has none. The one place a writer
    /// decides them, so every writer records the same columns.
    ///
    /// A column is recorded only when [`ScalarStatsAgg::constant`] rebuilds
    /// exactly the statistics computed from the column, so reading them
    /// back from the record can never answer differently from the row it
    /// replaces; a column it cannot rebuild keeps its row.
    pub(crate) fn of_stats(
        stats: &HashMap<FieldId, ScalarStatsAgg>,
        n_docs: u64,
    ) -> Option<Arc<Self>> {
        // In id order, so the groups and their order, and so the bytes the
        // entry is written as, are the same however the map iterates.
        let mut ids: Vec<FieldId> = stats
            .keys()
            .copied()
            .filter(|id| *id != FieldId::ID_COLUMN)
            .collect();
        ids.sort_unstable();
        // (value, the ids holding it, their statistics), in first-seen order.
        let mut groups: Vec<(ScalarValue, RoaringBitmap, ScalarStatsAgg)> = Vec::new();
        // Keyed by type too: a value's equality ignores a timestamp's zone, and two columns
        // of one instant in two zones are not one group.
        let mut by_value: HashMap<(DataType, ScalarValue), usize> = HashMap::new();
        for id in ids {
            let agg = &stats[&id];
            // A float column keeps its section row even when null throughout: the scan reads float
            // bounds from the section's bound blocks, which hold no row for a constant column. A
            // float with values is never constant anyway: it has no exact value table.
            if agg.min.data_type().is_floating() {
                continue;
            }
            let Some(value) = agg.constant_value(n_docs) else {
                continue;
            };
            let key = (value.data_type(), value);
            let at = match by_value.get(&key) {
                Some(at) => *at,
                None => {
                    let Some(rebuilt) = ScalarStatsAgg::constant(&key.1, n_docs) else {
                        continue;
                    };
                    groups.push((key.1.clone(), RoaringBitmap::new(), rebuilt));
                    by_value.insert(key, groups.len() - 1);
                    groups.len() - 1
                }
            };
            let (_, ids, stats) = &mut groups[at];
            // Ids come in order, so a group's first id is its lowest: one past the widest
            // range a reader takes keeps its row rather than make the record unreadable.
            let in_range = ids.min().is_none_or(|lo| id.0 - lo < MAX_ID_SET_RANGE);
            if stats == agg && in_range {
                ids.insert(id.0);
            }
        }
        let groups: Vec<(ScalarValue, RoaringBitmap)> = groups
            .into_iter()
            .filter(|(_, ids, _)| !ids.is_empty())
            .map(|(value, ids, _)| (value, ids))
            .collect();
        if groups.is_empty() {
            return None;
        }
        let bytes = encode_constant_columns(
            groups
                .iter()
                .map(|(value, ids)| (value, IdSet::of(ids.clone()).to_bytes())),
        );
        Some(Arc::new(Self::from_bytes(bytes, n_docs)))
    }

    /// The record as a part entry carries it: one Arrow IPC batch of one
    /// row, each group's value and its encoded ids ([`IdSet::to_bytes`]).
    pub(crate) fn to_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// [`Self::to_bytes`] of a superfile of `n_docs` rows, read back when
    /// first used.
    pub(crate) fn from_bytes(bytes: Vec<u8>, n_docs: u64) -> Self {
        Self {
            bytes,
            n_docs,
            groups: OnceLock::new(),
        }
    }

    /// The groups, decoded once. A record that does not read back has none,
    /// and says so once.
    fn groups(&self) -> &[ConstantGroup] {
        self.groups.get_or_init(|| {
            decode_groups(&self.bytes).unwrap_or_else(|error| {
                warn!(%error, "constant columns unreadable: their statistics are left unknown");
                Vec::new()
            })
        })
    }

    /// Whether `column` is one of the superfile's constant columns.
    pub fn contains(&self, column: FieldId) -> bool {
        self.get(column).is_some()
    }

    /// The statistics of `column` when it is constant. A walk of the groups:
    /// a superfile has as many as distinct constant values, few for flags.
    fn get(&self, column: FieldId) -> Option<&ScalarStatsAgg> {
        self.groups()
            .iter()
            .find(|group| group.ids.contains(column.0))
            .and_then(|group| group.stats(self.n_docs))
    }

    /// Every constant column with the statistics it reads as.
    fn columns(&self) -> impl Iterator<Item = (FieldId, &ScalarStatsAgg)> + '_ {
        self.groups()
            .iter()
            .filter_map(|group| Some((group, group.stats(self.n_docs)?)))
            .flat_map(|(group, stats)| group.ids.iter().map(move |id| (FieldId(id), stats)))
    }
}

/// [`ConstantColumns::to_bytes`] decoded: each group's value and ids, with
/// its statistics left to build when first asked.
fn decode_groups(bytes: &[u8]) -> Result<Vec<ConstantGroup>, String> {
    decode_constant_columns(bytes)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|(value, ids)| {
            Ok(ConstantGroup {
                value,
                ids: IdSet::from_bytes(&ids)?,
                stats: OnceLock::new(),
            })
        })
        .collect()
}

/// Bytes of an [`IdSet`]'s header: the complement flag and the range's two
/// ends.
const ID_SET_HEADER_BYTES: usize = 1 + 2 * size_of::<u32>();

/// The widest id range an [`IdSet`] read back may span: far past any table's
/// column count, so only corrupt bytes reach it, which would otherwise have a
/// complement list billions of ids.
const MAX_ID_SET_RANGE: u32 = 1 << 24;

/// A set of column ids kept as whichever is smaller: the ids, or the ids of
/// their range that are not in the set. A roaring bitmap costs two bytes an
/// id up to a few thousand ids; on a wide table the columns false throughout
/// a file are most of its flags, so their complement in the range is the
/// handful that are not, a fraction of the size, held and written.
#[derive(Debug, PartialEq)]
struct IdSet {
    /// The smallest and largest id of the set.
    lo: u32,
    hi: u32,
    /// Whether `bits` holds the ids of `lo..=hi` outside the set, rather
    /// than the set.
    complement: bool,
    bits: RoaringBitmap,
}

impl IdSet {
    /// `ids` in the smaller of its two forms. `ids` is not empty.
    fn of(ids: RoaringBitmap) -> Self {
        let (lo, hi) = (ids.min().unwrap_or(0), ids.max().unwrap_or(0));
        let mut outside = RoaringBitmap::new();
        outside.insert_range(lo..=hi);
        outside -= &ids;
        let complement = outside.serialized_size() < ids.serialized_size();
        Self {
            lo,
            hi,
            complement,
            bits: if complement { outside } else { ids },
        }
    }

    fn contains(&self, id: u32) -> bool {
        match self.complement {
            true => (self.lo..=self.hi).contains(&id) && !self.bits.contains(id),
            false => self.bits.contains(id),
        }
    }

    /// The ids of the set, ascending.
    fn iter(&self) -> Box<dyn Iterator<Item = u32> + '_> {
        match self.complement {
            true => Box::new((self.lo..=self.hi).filter(|id| !self.bits.contains(*id))),
            false => Box::new(self.bits.iter()),
        }
    }

    /// The flag, the range's ends (little-endian), then the bitmap.
    fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ID_SET_HEADER_BYTES + self.bits.serialized_size());
        bytes.push(u8::from(self.complement));
        bytes.extend_from_slice(&self.lo.to_le_bytes());
        bytes.extend_from_slice(&self.hi.to_le_bytes());
        self.bits
            .serialize_into(&mut bytes)
            .expect("serializing a bitmap into a Vec cannot fail");
        bytes
    }

    /// [`Self::to_bytes`] read back.
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let invalid = |what: &str| format!("constant column ids: {what}");
        if bytes.len() < ID_SET_HEADER_BYTES {
            return Err(invalid("truncated header"));
        }
        let complement = match bytes[0] {
            0 => false,
            1 => true,
            other => return Err(invalid(&format!("form {other}"))),
        };
        let end = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let (lo, hi) = (end(1), end(1 + size_of::<u32>()));
        if lo > hi {
            return Err(invalid("inverted range"));
        }
        if hi - lo >= MAX_ID_SET_RANGE {
            return Err(invalid("range past any table's columns"));
        }
        let bits = RoaringBitmap::deserialize_from(&bytes[ID_SET_HEADER_BYTES..])
            .map_err(|e| invalid(&e.to_string()))?;
        Ok(Self {
            lo,
            hi,
            complement,
            bits,
        })
    }
}

/// The constant columns a sectioned entry answers for beside its section
/// row (see [`ScalarStats::Section`]). Made only from the entry it belongs
/// to ([`ScalarStats::in_section`]).
#[derive(Debug, Clone)]
pub struct ConstantOverlay(Option<Arc<ConstantColumns>>);

impl ConstantOverlay {
    /// The statistics of `column` when it is constant.
    fn get(&self, column: FieldId) -> Option<&ScalarStatsAgg> {
        self.0.as_deref().and_then(|constant| constant.get(column))
    }

    /// `section_columns`, the columns the section row holds, followed by
    /// the constant ones, each wrapped by `wrap`: the one place the overlay
    /// joins a row's columns.
    fn chain<'a, T: 'a>(
        &'a self,
        section_columns: impl IntoIterator<Item = (FieldId, T)> + 'a,
        wrap: impl Fn(&'a ScalarStatsAgg) -> T + 'a,
    ) -> impl Iterator<Item = (FieldId, T)> + 'a {
        section_columns.into_iter().chain(
            self.0
                .iter()
                .flat_map(|constant| constant.columns())
                .map(move |(column, stats)| (column, wrap(stats))),
        )
    }

    fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl ScalarStats {
    /// `entry`'s statistics read from row `row` of `section`, its constant
    /// columns, which the section holds no row for, answered from the entry
    /// ([`SuperfileEntry::constant_columns`]).
    pub(crate) fn in_section(
        section: Arc<SummariesSection>,
        row: u32,
        entry: &SuperfileEntry,
    ) -> Self {
        Self::Section {
            section,
            row,
            constant: ConstantOverlay(entry.constant_columns.clone()),
        }
    }

    /// The statistics of `column`, read in place, or `None` when the
    /// superfile carries none for it: the pruner then keeps the superfile.
    pub fn column(&self, column: FieldId) -> Option<ColumnStats<'_>> {
        match self {
            Self::Inline(map) => map.get(&column).map(ColumnStats::Inline),
            Self::Section {
                section,
                row,
                constant,
            } => match constant.get(column) {
                Some(stats) => Some(ColumnStats::Inline(stats)),
                None => section.column(*row, column).map(ColumnStats::Section),
            },
            Self::Unavailable => None,
        }
    }

    /// [`Self::column`] in the decoded shape, every statistic built,
    /// the value table included.
    pub fn get(&self, column: FieldId) -> Option<ScalarStatsAgg> {
        self.column(column).map(|found| found.stats())
    }

    /// Every column the superfile carries statistics for, each read in
    /// place.
    pub fn columns(&self) -> Vec<(FieldId, ColumnStats<'_>)> {
        match self {
            Self::Inline(map) => map
                .iter()
                .map(|(column, agg)| (*column, ColumnStats::Inline(agg)))
                .collect(),
            Self::Section {
                section,
                row,
                constant,
            } => constant
                .chain(
                    section
                        .row_columns(*row)
                        .into_iter()
                        .map(|(column, found)| (column, ColumnStats::Section(found))),
                    ColumnStats::Inline,
                )
                .collect(),
            Self::Unavailable => Vec::new(),
        }
    }

    /// The columns whose statistics are kept as they are, each read in
    /// place: every column of a decoded map, and of a section row only the
    /// row's own columns, not the constant ones the entry answers for. What
    /// a commit writes into a new section, which keeps no row for a
    /// constant column either, so it need not list them to skip them.
    pub(crate) fn kept_columns(&self) -> Vec<(FieldId, ColumnStats<'_>)> {
        match self {
            Self::Section { section, row, .. } => section
                .row_columns(*row)
                .into_iter()
                .map(|(column, found)| (column, ColumnStats::Section(found)))
                .collect(),
            Self::Inline(_) | Self::Unavailable => self.columns(),
        }
    }

    /// Every column's statistics: borrowed when decoded, built when they
    /// live in a section.
    pub fn map(&self) -> Cow<'_, HashMap<FieldId, ScalarStatsAgg>> {
        match self {
            Self::Inline(map) => Cow::Borrowed(map),
            Self::Section {
                section,
                row,
                constant,
            } => Cow::Owned(
                constant
                    .chain(section.row_map(*row), ScalarStatsAgg::clone)
                    .collect(),
            ),
            Self::Unavailable => Cow::Owned(HashMap::new()),
        }
    }

    /// Every column's statistics, owned, with bounds that pin no section
    /// group: what an entry keeps inline after the section is gone (see
    /// [`ScalarStatsAgg::detached`]).
    pub(crate) fn detached_map(&self) -> HashMap<FieldId, ScalarStatsAgg> {
        match self {
            Self::Section {
                section,
                row,
                constant,
            } => constant
                .chain(
                    section
                        .row_map(*row)
                        .into_iter()
                        .map(|(column, stats)| (column, stats.detached())),
                    ScalarStatsAgg::clone,
                )
                .collect(),
            Self::Inline(_) | Self::Unavailable => self.map().into_owned(),
        }
    }

    /// Whether no column has statistics.
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Inline(map) => map.is_empty(),
            Self::Section {
                section,
                row,
                constant,
            } => constant.is_empty() && !section.row_has_statistics(*row),
            Self::Unavailable => true,
        }
    }

    /// Whether the statistics live in a section this handle did not or could
    /// not read, or has so far failed to read a group of, so that no commit may
    /// write them anew from what it sees. Cheap: it reads nothing. A writer
    /// asks [`Self::readable`], which reads everything first.
    pub fn is_unavailable(&self) -> bool {
        match self {
            Self::Inline(_) => false,
            Self::Section { section, .. } => section.has_unreadable_group(),
            Self::Unavailable => true,
        }
    }

    /// [`Self::is_unavailable`] for `column`'s statistics alone: whether a
    /// read of them came back without them. Reads nothing.
    pub(crate) fn column_unavailable(&self, column: FieldId) -> bool {
        match self {
            Self::Inline(_) => false,
            Self::Section { section, .. } => section.has_unreadable_group_of(&[column]),
            Self::Unavailable => true,
        }
    }

    /// Whether every statistic the superfile holds can be read by this
    /// handle, reading every group of its section to find out. What a
    /// writer asks before it writes the statistics anew from what it sees:
    /// a commit that re-encodes a part's section, a repair that carries an
    /// entry's statistics into a rewritten superfile. A statistic that
    /// reads as none because a group could not be read would otherwise be
    /// written as none, for good.
    pub fn readable(&self) -> bool {
        self.held_if_readable().is_some()
    }

    /// [`Self::readable`], with the section groups it read held: a writer
    /// holds them through the read that follows its check, so none is let
    /// go and read again between the two.
    pub(crate) fn held_if_readable(&self) -> Option<HeldGroups> {
        match self {
            Self::Inline(_) => Some(HeldGroups::default()),
            Self::Section { section, .. } => section.hold_all_groups(),
            Self::Unavailable => None,
        }
    }
}

/// Read and decode, off the runtime, the summaries section groups that
/// hold `columns` for `entries`, so a caller on the runtime finds them
/// kept when it reads them.
///
/// The statistics readers are synchronous (the pruner, the planner's
/// statistics, the rollup fold), and a section group is read back from the
/// metadata disk cache and decoded on first use, which on a wide table is
/// megabytes per part. A query path that knows its columns calls this
/// first, so the read and the decode run as blocking tasks, a few sections
/// each and as many tasks as the machine has threads. It holds nothing:
/// the reader walks the entries a part at a time ([`SectionWalkHold`]),
/// holding only that part's groups, so the groups of the parts it is not
/// reading stay free to go when the process nears its limit. Once one is
/// not kept, past the group line, the warm-up stops and the walk reads the
/// rest where they stand. Entries whose statistics are inline or
/// unavailable have nothing to read, and neither has a section whose
/// groups for `columns` are already kept, so a warm handle answers without
/// starting a task.
pub(crate) async fn warm_section_groups(entries: &[Arc<SuperfileEntry>], columns: &[FieldId]) {
    let tasks = available_parallelism().map_or(1, NonZeroUsize::get);
    let unread = sections_to_warm(entries, columns);
    let stop = StopOnDrop::default();
    drop(hold_unread(unread, columns, tasks, Hold::Nothing, &stop).await);
}

/// The sections of `entries` with a group of `columns` not kept, for a
/// warm-up to read; none past the group line, where it would keep nothing.
fn sections_to_warm(
    entries: &[Arc<SuperfileEntry>],
    columns: &[FieldId],
) -> Vec<Arc<SummariesSection>> {
    let unread = unkept_sections(entries, columns);
    match sections_budget(&unread).is_some_and(HeapBudget::past_group_line) {
        true => Vec::new(),
        false => unread,
    }
}

/// [`warm_section_groups`] for one part of a streamed read, in one
/// blocking task, holding every group it reads whether the budget keeps it
/// or not: the caller reads them before it moves to the next part. Raising
/// `stop` ends the load at its next section.
pub(crate) async fn load_part_groups(
    entries: &[Arc<SuperfileEntry>],
    columns: &[FieldId],
    stop: &StopOnDrop,
) -> HeldGroups {
    hold_unread(
        unkept_sections(entries, columns),
        columns,
        1,
        Hold::Everything,
        stop,
    )
    .await
}

/// Which groups a load holds.
#[derive(Clone, Copy)]
enum Hold {
    /// None: each group read is kept, and the load stops at the first that
    /// is not, past the group line, leaving the rest to be read where they
    /// are used. A warm-up over many parts, which must not hold them.
    Nothing,
    /// Every group read: one part's.
    Everything,
}

/// Read, decode and hold the groups of `columns` in `unread`'s sections,
/// over at most `tasks` blocking tasks ([`decode_tasks`]): a task holds a
/// whole section's while it learns which of them are kept. Each task stops
/// at its next section once `stop` is raised: when the caller drops it
/// (the statement is refused or cancelled), when the caller raises it, and
/// when a warm-up finds a group not kept.
async fn hold_unread(
    unread: Vec<Arc<SummariesSection>>,
    columns: &[FieldId],
    tasks: usize,
    hold: Hold,
    stop: &StopOnDrop,
) -> HeldGroups {
    let mut held = HeldGroups::default();
    if unread.is_empty() {
        return held;
    }
    let tasks = decode_tasks(&unread, tasks);
    let per_task = unread.len().div_ceil(tasks.max(1));
    let columns: Arc<[FieldId]> = Arc::from(columns);
    let loads = unread.chunks(per_task).map(|chunk| {
        let chunk = chunk.to_vec();
        let columns = Arc::clone(&columns);
        let stopped = stop.flag();
        // The statement's collector, so the task's reads are counted in it.
        let collector = op_stats::current();
        spawn_blocking(carry_span(move || {
            attached(collector, || {
                hold_sections(&chunk, &columns, hold, &stopped)
            })
        }))
    });
    // A task that does not finish leaves its groups to be read on first
    // use, which reads them as before; nothing is lost.
    for loaded in join_all(loads).await.into_iter().flatten() {
        held.extend(loaded);
    }
    held
}

/// Read, decode and hold the groups of `columns` in `sections`, one section
/// at a time, until `stop` is raised: checked before each section, whose
/// groups are fetched in one batch. A warm-up raises it itself once a
/// section's groups are not all kept, and holds none of them.
fn hold_sections(
    sections: &[Arc<SummariesSection>],
    columns: &[FieldId],
    hold: Hold,
    stop: &AtomicBool,
) -> HeldGroups {
    let mut held = HeldGroups::default();
    for section in sections {
        if stop.load(atomic::Ordering::Acquire) {
            break;
        }
        match hold {
            Hold::Everything => held.extend(section.hold_groups_of(columns)),
            // Crossed the line since the warm-up began: the rest would be
            // decoded only to be dropped.
            Hold::Nothing if section.heap_budget().past_group_line() => {
                stop.store(true, atomic::Ordering::Release);
            }
            Hold::Nothing => {
                if !section.decode_groups_of(columns, stop) {
                    stop.store(true, atomic::Ordering::Release);
                }
            }
        }
        #[cfg(test)]
        section_gate::after_read(section, stop);
    }
    held
}

/// Parks a load after it reads a section, so a test can act while the load is mid-way.
#[cfg(test)]
pub(crate) mod section_gate {
    use std::{
        sync::{
            Arc, Condvar, Mutex, PoisonError, Weak,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread,
        time::Duration,
    };

    use super::SummariesSection;

    /// How often a load at a gate looks at its stop flag, which raises no wake of its own.
    const STOP_POLL: Duration = Duration::from_millis(1);

    /// Each gated section's address, and its gate.
    static GATES: Mutex<Vec<(usize, Weak<Gate>)>> = Mutex::new(Vec::new());

    /// A gate the loads of its sections wait at once they read one, until it opens or their stop
    /// flag is raised.
    #[derive(Default)]
    pub(crate) struct Gate {
        /// Sections read so far, and whether the gate is open.
        state: Mutex<(usize, bool)>,
        changed: Condvar,
        /// Loads waiting at the gate now.
        inside: AtomicUsize,
        /// How long a load the stop flag lets go stays, holding what it read.
        linger: Duration,
    }

    impl Gate {
        /// A closed gate over `sections`.
        pub(crate) fn over(sections: &[Arc<SummariesSection>]) -> Arc<Self> {
            Self::register(sections, Self::default())
        }

        /// A closed gate over `sections` where a stopped load stays `linger` longer, as a load
        /// stopped while it decodes a section does: the stop flag is looked at only between
        /// sections.
        pub(crate) fn lingering(sections: &[Arc<SummariesSection>], linger: Duration) -> Arc<Self> {
            Self::register(
                sections,
                Self {
                    linger,
                    ..Self::default()
                },
            )
        }

        fn register(sections: &[Arc<SummariesSection>], gate: Self) -> Arc<Self> {
            let gate = Arc::new(gate);
            let mut gates = GATES.lock().unwrap_or_else(PoisonError::into_inner);
            gates.retain(|(_, gate)| gate.strong_count() > 0);
            gates.extend(
                sections
                    .iter()
                    .map(|section| (Arc::as_ptr(section) as usize, Arc::downgrade(&gate))),
            );
            gate
        }

        /// Wait until the loads have read a section.
        pub(crate) fn wait_for_a_read(&self) {
            let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            drop(
                self.changed
                    .wait_while(state, |(read, _)| *read == 0)
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }

        /// Let every load waiting here, and every later one, go on.
        pub(crate) fn open(&self) {
            self.state.lock().unwrap_or_else(PoisonError::into_inner).1 = true;
            self.changed.notify_all();
        }

        /// Whether no load is at the gate now.
        pub(crate) fn idle(&self) -> bool {
            self.inside.load(Ordering::Acquire) == 0
        }

        /// The sections the loads read so far.
        pub(crate) fn reads(&self) -> usize {
            self.state.lock().unwrap_or_else(PoisonError::into_inner).0
        }
    }

    /// Count a read of `section` at its gate, if it has one, and wait there until it opens or
    /// `stop` is raised.
    pub(super) fn after_read(section: &SummariesSection, stop: &AtomicBool) {
        let address = section as *const SummariesSection as usize;
        let gate = GATES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|(at, _)| *at == address)
            .and_then(|(_, gate)| gate.upgrade());
        let Some(gate) = gate else {
            return;
        };
        gate.inside.fetch_add(1, Ordering::AcqRel);
        gate.state.lock().unwrap_or_else(PoisonError::into_inner).0 += 1;
        gate.changed.notify_all();
        let mut state = gate.state.lock().unwrap_or_else(PoisonError::into_inner);
        while !state.1 && !stop.load(Ordering::Acquire) {
            state = gate
                .changed
                .wait_timeout(state, STOP_POLL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        let stopped = !state.1;
        drop(state);
        if stopped {
            thread::sleep(gate.linger);
        }
        gate.inside.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Raises its flag when it drops: blocking tasks a future started check the
/// flag, so they stop once the future is dropped.
#[derive(Default)]
pub(crate) struct StopOnDrop {
    /// What the blocking tasks read between sections: a load, never a lock.
    flag: Arc<AtomicBool>,
    /// Cancelled with the flag, for async work to wait on.
    raised: CancellationToken,
}

impl StopOnDrop {
    fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }

    /// Stop the tasks now, before it drops.
    pub(crate) fn raise(&self) {
        self.flag.store(true, atomic::Ordering::Release);
        self.raised.cancel();
    }

    /// Wait until it is raised.
    pub(crate) async fn until_raised(&self) {
        self.raised.cancelled().await;
    }
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.raise();
    }
}

/// The budget `sections`' decoded groups are counted against; `None` with no
/// section.
pub(crate) fn sections_budget(sections: &[Arc<SummariesSection>]) -> Option<&'static HeapBudget> {
    sections.first().map(|section| section.heap_budget())
}

/// How many of `tasks` may read and decode `sections`' groups at once: all
/// of them, but one while the process is past the group line
/// ([`HeapBudget::past_group_line`]). Once a task finds a group not kept
/// past the line, a warm-up stops every task at its next section.
fn decode_tasks(sections: &[Arc<SummariesSection>], tasks: usize) -> usize {
    if sections_budget(sections).is_some_and(HeapBudget::past_group_line) {
        1
    } else {
        tasks.max(1)
    }
}

/// The sections of `entries` with a group of `columns` not kept, each once:
/// what a statement must read before it reads them in place. Reads nothing.
pub(crate) fn unkept_sections(
    entries: &[Arc<SuperfileEntry>],
    columns: &[FieldId],
) -> Vec<Arc<SummariesSection>> {
    let mut unkept = Vec::new();
    if columns.is_empty() {
        return unkept;
    }
    let mut last: *const SummariesSection = ptr::null();
    for entry in entries {
        let ScalarStats::Section { section, .. } = &entry.scalar_stats else {
            continue;
        };
        if ptr::eq(Arc::as_ptr(section), last) {
            continue;
        }
        last = Arc::as_ptr(section);
        if !section.groups_kept_of(columns) {
            unkept.push(Arc::clone(section));
        }
    }
    unkept
}

/// The groups of one section at a time held for a walk over entries in
/// manifest order that reads a few columns of each, so a walk over every
/// part decodes and holds one part's groups at once rather than all of
/// them. Moving to an entry of another section lets the last one's go.
#[derive(Default)]
pub(crate) struct SectionWalkHold {
    /// The address of the section entered last, compared, never read. The
    /// walk's entries keep the section alive, so its address is not reused
    /// while the walk lasts; holding it would contend on its count.
    section: usize,
    held: HeldGroups,
    /// The columns held in this section, for [`Self::enter_more`] only: a set, as a statement
    /// on a wide table may ask for thousands at each entry.
    columns: FxHashSet<FieldId>,
}

impl SectionWalkHold {
    /// Hold the groups of `columns` in `entry`'s section, reading those not
    /// decoded, unless they are held already. Blocking when one is read.
    pub(crate) fn enter(&mut self, entry: &SuperfileEntry, columns: &[FieldId]) {
        let ScalarStats::Section { section, .. } = &entry.scalar_stats else {
            return;
        };
        let address = Arc::as_ptr(section) as usize;
        if self.section == address {
            return;
        }
        self.section = address;
        // The last section's groups go before this one's are read. Kept
        // ones stay with their cells, so need no hold.
        self.held = HeldGroups::default();
        if !section.groups_kept_of(columns) {
            // A read blocks: on a runtime worker, the runtime is told so its
            // other tasks move to the worker's siblings.
            self.held = off_the_worker(|| section.hold_groups_of(columns));
        }
    }

    /// [`Self::enter`] for a walk whose entries each need different columns: within a section
    /// it holds every column asked so far, taking the new hold before the old one goes, so
    /// entries that alternate between few and many columns decode each group once. Moving to
    /// another section lets the last one's groups go, even when `entry` needs none. A walk uses
    /// either this or [`Self::enter`], not both.
    pub(crate) fn enter_more(&mut self, entry: &SuperfileEntry, columns: &[FieldId]) {
        let ScalarStats::Section { section, .. } = &entry.scalar_stats else {
            return;
        };
        let address = Arc::as_ptr(section) as usize;
        if self.section != address {
            self.section = address;
            self.held = HeldGroups::default();
            self.columns.clear();
        } else if columns.iter().all(|column| self.columns.contains(column)) {
            return;
        }
        self.columns.extend(columns);
        if self.columns.is_empty() {
            return;
        }
        let union: Vec<FieldId> = self.columns.iter().copied().collect();
        if !section.groups_kept_of(&union) {
            self.held = off_the_worker(|| section.hold_groups_of(&union));
        }
    }
}

/// [`warm_section_groups`] for a synchronous caller that may stand on a
/// runtime worker, such as a plan rewrite that answers from statistics.
///
/// On a multi-thread runtime it tells the runtime the worker blocks
/// (`block_in_place`) and drives the load there, so the reads and decodes
/// still run as blocking tasks and the worker's other tasks move to its
/// siblings. Anywhere else (no runtime, or a current-thread one, which
/// cannot hand its tasks off) it decodes on the calling thread, as a
/// reader that was not preceded by a load would. A warm handle reads
/// nothing.
pub(crate) fn warm_section_groups_blocking(entries: &[Arc<SuperfileEntry>], columns: &[FieldId]) {
    let unread = sections_to_warm(entries, columns);
    if unread.is_empty() {
        return;
    }
    match Handle::try_current() {
        Ok(handle) if matches!(handle.runtime_flavor(), RuntimeFlavor::MultiThread) => {
            let tasks = available_parallelism().map_or(1, NonZeroUsize::get);
            drop(block_in_place(|| {
                let stop = StopOnDrop::default();
                handle.block_on(hold_unread(unread, columns, tasks, Hold::Nothing, &stop))
            }));
        }
        _ => drop(hold_sections(
            &unread,
            columns,
            Hold::Nothing,
            &AtomicBool::new(false),
        )),
    }
}

/// The map's own shape for tests that build and inspect decoded entries.
#[cfg(test)]
impl ScalarStats {
    /// The section a row lives in, if any.
    pub(crate) fn section(&self) -> Option<&Arc<SummariesSection>> {
        match self {
            Self::Section { section, .. } => Some(section),
            Self::Inline(_) | Self::Unavailable => None,
        }
    }

    /// Add one column's statistics to decoded entries.
    pub(crate) fn insert(&mut self, column: FieldId, stats: ScalarStatsAgg) {
        match self {
            Self::Inline(map) => {
                map.insert(column, stats);
            }
            Self::Section { .. } | Self::Unavailable => {
                panic!("only decoded statistics are edited")
            }
        }
    }

    /// How many columns have statistics.
    pub(crate) fn len(&self) -> usize {
        self.map().len()
    }

    /// The columns with statistics.
    pub(crate) fn keys(&self) -> Vec<FieldId> {
        self.map().keys().copied().collect()
    }

    /// Whether `column` has statistics.
    pub(crate) fn contains_key(&self, column: &FieldId) -> bool {
        self.get(*column).is_some()
    }
}

/// One superfile's metadata + skip-pruning summaries. The bytes that
/// back the superfile live in the superfile store keyed by `uri` —
/// `superfile_id` is for debugging / observability, `uri` is for
/// store routing.
#[derive(Debug, Clone)]
pub struct SuperfileEntry {
    /// Globally unique identifier (UUID v4) for debugging /
    /// observability. Distinct from `uri` so the store routing key
    /// can evolve independently of identity.
    pub superfile_id: Uuid,
    /// Opaque key into the `SuperfileReaderCache`. v1 wraps a UUID; the
    /// trait doesn't care about the internal shape.
    pub uri: SuperfileUri,
    /// Where the rows came from, as a key-safe stem — `foo` for a shard
    /// ingested from `foo.parquet` — when the writer was told a source
    /// (`Supertable::append_named`). It puts the origin into the object
    /// key, `data/<stem>-<uuid>.sf.parquet` (see [`Self::storage_path`]),
    /// while `uri` stays the 16-byte value every lookup, cache slot and
    /// tie-break keys on: the stem is a label on the key, never part of
    /// identity. `None` for a superfile with no single source — the
    /// update pipeline's replacements, hidden-index cells, a merge whose
    /// inputs disagree — and for every superfile written before the field
    /// existed, whose key is the unnamed shape. Never recovered from the
    /// key: the manifest is the one source of it, which is what keeps the
    /// writer's PUT key and GC's keep-set the same string.
    pub stem: Option<String>,
    /// What the file physically holds (its stored columns with names, ids
    /// and types), derived once when it was built. `None` on an entry
    /// written before the field existed; such a file holds the creation
    /// schema's columns under their creation names.
    pub physical_schema: Option<Arc<PhysicalSchema>>,
    /// The file's columns that hold one value in every row (null
    /// throughout, or one value and no nulls), recorded in place of a
    /// statistics row each ([`ConstantColumns`]). The columns stay stored
    /// in the file and listed in `physical_schema`; only their statistics
    /// are kept this way. `None` when there are none, and on every entry
    /// written before the field existed, whose statistics hold such columns
    /// like any other.
    pub constant_columns: Option<Arc<ConstantColumns>>,
    /// Row count.
    pub n_docs: u64,
    /// id-column min and max (the supertable-injected
    /// `Decimal128(38, 0)` id column). Stored as `i128` to
    /// carry the 128-bit Snowflake-shaped values produced by
    /// the supertable's `IdGenerator`. Signed-int comparison
    /// gives time-ordered skip-pruning because the high bit
    /// stays 0 for any plausible current-era timestamp.
    pub id_min: i128,
    pub id_max: i128,
    /// Per-scalar-column aggregate (min/max + null count, exact sum, HLL,
    /// value table), for skip pruning of SQL filters and the planner's
    /// statistics. An absent column means "no usable stats" (the pruner
    /// keeps the superfile). Decoded inline, or a row of the part's
    /// summaries section read per column on request.
    pub scalar_stats: ScalarStats,
    /// Per-FTS-column term-presence bloom + lex range. The bloom
    /// drives exact-term skip; the term-range drives prefix-query
    /// skip via `[prefix, prefix_upper_bound)` overlap. Keyed by
    /// FTS column name. Same per-column [`FtsSummaryAgg`] shape the
    /// list-level aggregate uses; built per superfile via
    /// [`FtsSummaryAgg::from_superfile`].
    pub fts_summary: HashMap<FieldId, FtsSummaryAgg>,
    /// Per-vector-column summary centroid + per-cluster IVF centroids,
    /// driving global cluster selection at query time. Keyed by vector
    /// column name.
    pub vector_summary: HashMap<FieldId, VectorSummary>,
    /// Partition assignment, encoded opaquely per the strategy
    /// (time_range = 8-byte LE u64 bucket index; hash = 4-byte LE
    /// u32 bucket id; column_range = 2-byte LE u16 boundary index).
    /// Empty (decoded as "unpartitioned") when no real partition
    /// strategy is configured; otherwise filled by the writer
    /// from the configured strategy at commit time.
    pub partition_key: Vec<u8>,
    /// Hash partitioning operates per-row, but at commit time we
    /// only have per-superfile summaries. Hash strategy requires
    /// superfiles to be pre-sharded — each builder-shard stamps the
    /// resulting bucket here on ingest. `None` under non-hash
    /// strategies and under the single-bucket Hash default.
    pub partition_hint: Option<u32>,
    /// precomputed superfile layout offsets so the
    /// cold-open path can fire the parquet-footer, vector
    /// subsection, and FTS subsection GETs **in parallel** in a
    /// single round-trip, without first reading the parquet KV
    /// metadata to learn where each subsection lives.
    ///
    /// Populated by the writer at commit time from the
    /// `ParquetParts` returned by `splice_index_blobs` (so
    /// the values are by construction consistent with what the
    /// parquet KV metadata would later say).
    ///
    /// `None` on superfiles produced by older writers that did not
    /// stamp this field; the cold open path falls back to the
    /// 2-RTT shape (parquet tail
    /// then vec/fts in parallel) — see
    /// `DiskCacheStore::open_for_query`.
    pub subsection_offsets: Option<SubsectionOffsets>,
    pub(crate) vector_layout: VectorLayout,
    /// The `manifest_id` of the commit that introduced this superfile — its
    /// **birth version**. Stamped in [`ManifestSnapshot::update`] for newly-added
    /// entries (re-derived per OCC attempt, so it always equals the winning
    /// commit's version); carried over unchanged for entries that survive a
    /// commit. The hidden-index drain uses it to track which user commits it
    /// has consumed into cells (see the hidden manifest's `drained_ranges`):
    /// because the manifest-pointer CAS serializes every commit across all
    /// writers/hosts into one gap-free version sequence, this is the only
    /// total order that's safe to watermark on. `0` on entries from before
    /// the field existed (treated as the genesis version).
    pub birth_version: u64,
}

impl SuperfileEntry {
    /// Whether this superfile holds the full-text column with id `id`, in
    /// its Parquet body or its FTS blob. A file written before field ids
    /// recorded no physical schema; it is taken to hold every column the
    /// table had when it was written, which is every column that can be
    /// asked of it.
    pub(crate) fn holds_fts_column(&self, id: FieldId) -> bool {
        self.physical_schema.as_ref().is_none_or(|ps| {
            ps.column_by_id(id).is_some_and(|c| {
                matches!(c.kind, PhysicalKind::Stored | PhysicalKind::FtsIndexOnly)
            })
        })
    }

    /// Whether this superfile holds the vector column with id `id` in its
    /// vector blob; see [`Self::holds_fts_column`] for files without a
    /// physical schema.
    pub(crate) fn holds_vector_column(&self, id: FieldId) -> bool {
        self.physical_schema.as_ref().is_none_or(|ps| {
            ps.column_by_id(id)
                .is_some_and(|c| c.kind == PhysicalKind::Vector)
        })
    }
}

impl SuperfileEntry {
    /// Object-store / LocalFS key of this superfile's bytes: the unnamed
    /// `data/seg-<uuid>.sf.parquet` when it has no stem, else
    /// `data/<stem>-<uuid>.sf.parquet`. The uuid stays in the key either
    /// way, so two superfiles can never share one — the property the
    /// writer's create-only PUT and its retry idempotency rest on.
    ///
    /// This is the ONE function that turns an entry into a key. Every
    /// writer PUT, every reader GET and GC's keep-set go through it (or
    /// through [`SuperfileUri::storage_path`] for a uri known to have no
    /// stem), so a key a manifest names and a key GC would keep are the
    /// same string by construction.
    pub fn storage_path(&self) -> String {
        match &self.stem {
            Some(stem) => format!(
                "{SUPERFILE_DATA_DIR}/{stem}-{}{SUPERFILE_KEY_SUFFIX}",
                self.uri.0
            ),
            None => self.uri.storage_path(),
        }
    }
}

/// superfile layout offsets cached on the manifest.
///
/// Knowing these up-front lets the cold-open path issue every
/// subsection GET in parallel against the same superfile object,
/// turning the canonical 2-RTT cold open (parquet tail → vec+fts
/// in parallel) into a single round-trip.
///
/// All offsets are absolute byte positions within the superfile
/// blob (matching `inf.vec.offset` / `inf.fts.offset` parquet KV
/// values), and `total_size` matches what an S3 `HEAD` would
/// return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubsectionOffsets {
    /// Total byte count of the superfile blob. Lets the cold-open
    /// path skip the upfront `HEAD` round-trip too — the same
    /// information the suffix-range tail would otherwise return,
    /// but available without any I/O.
    pub total_size: u64,
    /// Absolute `(offset, length)` of the vector subsection. `None`
    /// when the superfile carries no vector subsection.
    pub vec: Option<(u64, u64)>,
    /// Absolute `(offset, length)` of the FTS subsection. `None`
    /// when the superfile carries no FTS subsection.
    pub fts: Option<(u64, u64)>,
    /// Absolute ranges that fully cover vector open-time metadata.
    /// The hinted cache path prefetches these in the first network
    /// batch so `VectorReader::open_lazy` can resolve header,
    /// directory, subheaders, and codec metadata from the overlay.
    pub vec_open_ranges: Vec<(u64, u64)>,
    /// Absolute ranges that cover what an FTS open reads: the header and
    /// the doc-lengths directory for a current writer; older writers also
    /// recorded the dictionary and the length arrays here, and the reader
    /// still honours those. Postings, the dictionary and the length arrays
    /// are otherwise read by the first query that needs them.
    pub fts_open_ranges: Vec<(u64, u64)>,
    /// the actual bytes covering the superfile's
    /// open-time batch (parquet footer tail + the
    /// `vec_open_ranges` + the `fts_open_ranges`), carried inline
    /// in the manifest part.
    ///
    /// When non-empty, the cold-fetch path installs these directly
    /// into the reader's prefetch overlay and issues **zero**
    /// open-time GETs against the superfile object — the bytes
    /// already arrived in the single part GET that `cold_open`
    /// performs. The genuine first-touch per-superfile cost then
    /// collapses from 2 RTT-batches (open metadata + cluster
    /// postings) to 1 (postings only).
    ///
    /// Each tuple is `(absolute_offset, bytes)`. Empty on superfiles
    /// produced by older writers that did not capture it, or when
    /// blob capture is disabled
    /// — the path then falls back to fetching `vec_open_ranges` /
    /// `fts_open_ranges` over the wire.
    pub open_blob: Vec<(u64, Vec<u8>)>,
}

/// Opaque store key — wraps a UUID v4. The superfile store treats
/// this as a hash-eq token and doesn't peek inside. An
/// object-store-backed variant could swap to a path-shaped URI
/// without changing any caller, since the trait shape stays the
/// same.
#[derive(Clone, Copy, Hash, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub struct SuperfileUri(pub Uuid);

impl SuperfileUri {
    /// The uri of a hit that is not placed yet — one known only by its
    /// stable `_id`, as a graph walk reaches rows — which placement
    /// (`user_placement_for_scalar_resolve`) resolves by that id. Never a
    /// committed superfile's uri: those are v4 uuids.
    pub(crate) const UNPLACED: Self = Self(Uuid::nil());

    /// Generate a fresh URI. Called by the writer at commit time
    /// when assigning a key for a new superfile's bytes.
    pub fn new_v4() -> Self {
        Self(Uuid::new_v4())
    }

    /// Object-store / LocalFS path for committed superfile bytes.
    /// `.sf.parquet` double suffix — on disk this is still valid
    /// Parquet (row groups + optional embedded FTS/vector blobs +
    /// footer), while the `.sf` marker flags it as a Superfile
    /// superfile without making the file look non-standard.
    pub fn storage_path(self) -> String {
        format!("{SUPERFILE_DATA_DIR}/seg-{}{SUPERFILE_KEY_SUFFIX}", self.0)
    }

    /// Disk-cache filename for a promoted superfile.
    pub fn cache_filename(self) -> String {
        format!("seg-{}{SUPERFILE_KEY_SUFFIX}", self.0)
    }

    /// Disk-cache tempfile name for download number `seq` of this superfile by process `pid`.
    /// Each download gets its own: several can run at once (a foreground fetch, a background
    /// fill, a hybrid finalizer, another store over the same directory), and two writers on one
    /// tempfile corrupt it.
    pub fn cache_tmp_filename(self, pid: u32, seq: u64) -> String {
        format!("{}.{pid}.{seq}{CACHE_TMP_EXTENSION}", self.cache_filename())
    }

    /// Disk-cache filename for a copy of this superfile that holds everything but its vector blob,
    /// which is read through the block cache instead.
    pub(crate) fn cache_hole_filename(self) -> String {
        format!("{}{CACHE_HOLE_EXTENSION}", self.cache_filename())
    }

    /// Inverse of [`Self::cache_hole_filename`].
    pub(crate) fn from_cache_hole_filename(name: &str) -> Option<Self> {
        Self::from_cache_filename(name.strip_suffix(CACHE_HOLE_EXTENSION)?)
    }

    /// Inverse of [`Self::cache_filename`]: recover the URI from an on-disk
    /// cache file name. The disk cache uses this to rebuild its in-memory index
    /// from files a prior run left under `cache_root`, so a restart / second
    /// handle reuses the NVMe bytes instead of cold-fetching from object
    /// storage. Returns `None` for anything that isn't exactly
    /// `seg-<uuid>.sf.parquet`, including in-flight tempfiles (see
    /// [`Self::from_cache_tmp_filename`]).
    pub fn from_cache_filename(name: &str) -> Option<Self> {
        let body = name
            .strip_prefix("seg-")?
            .strip_suffix(SUPERFILE_KEY_SUFFIX)?;
        Uuid::parse_str(body).ok().map(SuperfileUri)
    }

    /// Inverse of [`Self::cache_tmp_filename`], so the disk cache can find and delete tempfiles a
    /// crash left behind. Also accepts the names older builds wrote: `seg-<uuid>.sf.parquet.<seq>.tmp`
    /// and the unnumbered `seg-<uuid>.sf.parquet.tmp`.
    pub fn from_cache_tmp_filename(name: &str) -> Option<Self> {
        let mut body = name.strip_suffix(CACHE_TMP_EXTENSION)?;
        // At most two numbers: the process id and the download number.
        for _ in 0..2 {
            match body.rsplit_once('.') {
                Some((rest, number))
                    if !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()) =>
                {
                    body = rest;
                }
                _ => break,
            }
        }
        Self::from_cache_filename(body)
    }

    /// Inverse of [`Self::storage_path`] and of
    /// [`SuperfileEntry::storage_path`]: the uri an object key of either
    /// shape names, `data/seg-<uuid>.sf.parquet` or
    /// `data/<stem>-<uuid>.sf.parquet`. The stem is skipped, never
    /// interpreted — the manifest holds it. `None` for any other key,
    /// including a `.tmp` sibling or a tombstone sidecar.
    pub fn from_storage_path(key: &str) -> Option<Self> {
        let name = key.strip_prefix(SUPERFILE_DATA_DIR)?.strip_prefix('/')?;
        // Superfile objects sit directly in `data/`, so a key with a further
        // path segment is something else and must not round-trip. This guard
        // is load-bearing rather than tidy: reading the uuid off the tail of a
        // `<stem>-<uuid>` body accepts any stem, and a stem is allowed to
        // contain anything - so without it `data/whatever/x-<uuid>.sf.parquet`
        // parses as a live superfile, and gc's keep-set and the cache sweep
        // both decide what to delete from exactly this function.
        if name.contains('/') {
            return None;
        }
        let body = name.strip_suffix(SUPERFILE_KEY_SUFFIX)?;
        let uuid_text = body.strip_prefix("seg-").or_else(|| uuid_suffix(body))?;
        Uuid::parse_str(uuid_text).ok().map(SuperfileUri)
    }
}

/// The uuid text a `<stem>-<uuid>` key body ends in, or `None` when the body
/// is not shaped that way. The uuid's fixed textual width is what lets a
/// stem contain anything without making the split ambiguous: the last
/// [`UUID_TEXT_LEN`] bytes are the uuid, and the byte before them must be
/// the separator.
fn uuid_suffix(body: &str) -> Option<&str> {
    let cut = body.len().checked_sub(UUID_TEXT_LEN)?;
    let separator = cut.checked_sub(1)?;
    (body.is_char_boundary(cut) && body.as_bytes()[separator] == b'-').then(|| &body[cut..])
}

/// The stem a source name contributes to a superfile's object key, or
/// `None` when nothing usable survives.
///
/// Lowercased; every character outside `[a-z0-9]` becomes one `_`, runs
/// collapse to one, the edges are trimmed, and the result is cut at
/// [`MAX_STEM_CHARS`]. No `/` survives, so a stem can never nest a key
/// under `data/`; no `-` survives, so the `-` before the uuid is the only
/// one the key grammar has to recognise. Pure and deterministic — the same
/// source name always yields the same stem — which the content-addressed
/// slow-state blob relies on when it re-encodes entries.
pub fn superfile_stem(source_name: &str) -> Option<String> {
    let mut stem = String::with_capacity(source_name.len().min(MAX_STEM_CHARS));
    let mut in_gap = true;
    for ch in source_name.chars() {
        if stem.len() >= MAX_STEM_CHARS {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            stem.push(ch.to_ascii_lowercase());
            in_gap = false;
        } else if !in_gap {
            stem.push('_');
            in_gap = true;
        }
    }
    let trimmed = stem.trim_matches('_');
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Merge min/max arrays by comparing values and keeping the actual min and max.
///
/// Takes existing (min, max) and other (min, max) arrays and returns the
/// merged (min, max) where min is the smaller value and max is the larger.
/// Both arrays are assumed to be length-1 and of the same type.
///
/// Values compare in the order [`column_min_max`] took each side's bounds
/// in, Arrow's own: for floats that is IEEE total order, where a negative
/// NaN comes before every number and a positive NaN after. A NaN bound
/// therefore survives the merge whichever side it is on, as it would in
/// the min or max of the two sides' values together; with `<=`, which is
/// false whenever one side is a NaN, it survived only from one side.
pub(crate) fn merge_min_max_arrays(
    existing_min: &ArrayRef,
    other_min: &ArrayRef,
    existing_max: &ArrayRef,
    other_max: &ArrayRef,
) -> Option<(ArrayRef, ArrayRef)> {
    // Merge two optional bounds into the surviving one — smaller for a min,
    // larger for a max, by `le`. A `None` (the column is all-null on that
    // side) yields to a present value; both `None` stays `None`, so an
    // all-null column stays all-null through the fold, while a manifest part
    // with any populated superfile keeps its real bound.
    #[inline]
    fn merge_opt<T>(
        a: Option<T>,
        b: Option<T>,
        keep_min: bool,
        le: impl Fn(&T, &T) -> bool,
    ) -> Option<T> {
        match (a, b) {
            (Some(a), Some(b)) => Some(if keep_min == le(&a, &b) { a } else { b }),
            (Some(v), None) | (None, Some(v)) => Some(v),
            (None, None) => None,
        }
    }

    // `a <= b` for a primitive array's values, as Arrow's min and max order
    // them: total order for floats, the plain order for every other type.
    #[inline]
    fn native_le<T: ArrowNativeTypeOp>(a: &T, b: &T) -> bool {
        a.is_le(*b)
    }

    macro_rules! prim_merge {
        ($array_ty:ty) => {
            prim_merge!($array_ty, native_le)
        };
        ($array_ty:ty, $le:expr) => {{
            let exn = existing_min.as_any().downcast_ref::<$array_ty>()?;
            let otn = other_min.as_any().downcast_ref::<$array_ty>()?;
            let exx = existing_max.as_any().downcast_ref::<$array_ty>()?;
            let otx = other_max.as_any().downcast_ref::<$array_ty>()?;
            let at = |a: &$array_ty| (!a.is_null(0)).then(|| a.value(0));
            Some((
                Arc::new(<$array_ty>::from(vec![merge_opt(
                    at(exn),
                    at(otn),
                    true,
                    $le,
                )])) as ArrayRef,
                Arc::new(<$array_ty>::from(vec![merge_opt(
                    at(exx),
                    at(otx),
                    false,
                    $le,
                )])) as ArrayRef,
            ))
        }};
    }

    // Same fold, re-attaching the column's timezone (the constructor drops
    // it) so the merged bound keeps the exact type its inputs carried.
    macro_rules! ts_merge {
        ($array_ty:ty, $tz:expr) => {{
            let exn = existing_min.as_any().downcast_ref::<$array_ty>()?;
            let otn = other_min.as_any().downcast_ref::<$array_ty>()?;
            let exx = existing_max.as_any().downcast_ref::<$array_ty>()?;
            let otx = other_max.as_any().downcast_ref::<$array_ty>()?;
            let at = |a: &$array_ty| (!a.is_null(0)).then(|| a.value(0));
            Some((
                Arc::new(
                    <$array_ty>::from(vec![merge_opt(at(exn), at(otn), true, native_le)])
                        .with_timezone_opt($tz.clone()),
                ) as ArrayRef,
                Arc::new(
                    <$array_ty>::from(vec![merge_opt(at(exx), at(otx), false, native_le)])
                        .with_timezone_opt($tz.clone()),
                ) as ArrayRef,
            ))
        }};
    }

    match existing_min.data_type() {
        DataType::UInt8 => prim_merge!(UInt8Array),
        DataType::UInt16 => prim_merge!(UInt16Array),
        DataType::UInt32 => prim_merge!(UInt32Array),
        DataType::UInt64 => prim_merge!(UInt64Array),
        DataType::Int8 => prim_merge!(Int8Array),
        DataType::Int16 => prim_merge!(Int16Array),
        DataType::Int32 => prim_merge!(Int32Array),
        DataType::Int64 => prim_merge!(Int64Array),
        DataType::Float32 => prim_merge!(Float32Array),
        DataType::Float64 => prim_merge!(Float64Array),
        // `false < true`, so min folds like AND and max like OR.
        DataType::Boolean => prim_merge!(BooleanArray, PartialOrd::le),
        DataType::Utf8 => {
            let exn = existing_min.as_any().downcast_ref::<StringArray>()?;
            let otn = other_min.as_any().downcast_ref::<StringArray>()?;
            let exx = existing_max.as_any().downcast_ref::<StringArray>()?;
            let otx = other_max.as_any().downcast_ref::<StringArray>()?;
            let min = merge_opt(
                (!exn.is_null(0)).then(|| exn.value(0)),
                (!otn.is_null(0)).then(|| otn.value(0)),
                true,
                PartialOrd::le,
            );
            let max = merge_opt(
                (!exx.is_null(0)).then(|| exx.value(0)),
                (!otx.is_null(0)).then(|| otx.value(0)),
                false,
                PartialOrd::le,
            );
            Some((
                Arc::new(StringArray::from(vec![min])),
                Arc::new(StringArray::from(vec![max])),
            ))
        }
        DataType::LargeUtf8 => {
            let exn = existing_min.as_any().downcast_ref::<LargeStringArray>()?;
            let otn = other_min.as_any().downcast_ref::<LargeStringArray>()?;
            let exx = existing_max.as_any().downcast_ref::<LargeStringArray>()?;
            let otx = other_max.as_any().downcast_ref::<LargeStringArray>()?;
            let min = merge_opt(
                (!exn.is_null(0)).then(|| exn.value(0)),
                (!otn.is_null(0)).then(|| otn.value(0)),
                true,
                PartialOrd::le,
            );
            let max = merge_opt(
                (!exx.is_null(0)).then(|| exx.value(0)),
                (!otx.is_null(0)).then(|| otx.value(0)),
                false,
                PartialOrd::le,
            );
            Some((
                Arc::new(LargeStringArray::from(vec![min])),
                Arc::new(LargeStringArray::from(vec![max])),
            ))
        }
        DataType::Decimal128(precision, scale) => {
            let exn = existing_min.as_any().downcast_ref::<Decimal128Array>()?;
            let otn = other_min.as_any().downcast_ref::<Decimal128Array>()?;
            let exx = existing_max.as_any().downcast_ref::<Decimal128Array>()?;
            let otx = other_max.as_any().downcast_ref::<Decimal128Array>()?;
            let at = |a: &Decimal128Array| (!a.is_null(0)).then(|| a.value(0));
            let min = merge_opt(at(exn), at(otn), true, native_le);
            let max = merge_opt(at(exx), at(otx), false, native_le);
            Some((
                Arc::new(
                    Decimal128Array::from(vec![min])
                        .with_precision_and_scale(*precision, *scale)
                        .ok()?,
                ),
                Arc::new(
                    Decimal128Array::from(vec![max])
                        .with_precision_and_scale(*precision, *scale)
                        .ok()?,
                ),
            ))
        }

        // Mirror `column_min_max`'s temporal set; without these arms a
        // multi-superfile (or compacted) temporal column errors the merge and
        // drops its stat, silently regressing the fold and range prune.
        DataType::Date32 => prim_merge!(Date32Array),
        DataType::Date64 => prim_merge!(Date64Array),
        DataType::Time32(TimeUnit::Second) => prim_merge!(Time32SecondArray),
        DataType::Time32(TimeUnit::Millisecond) => prim_merge!(Time32MillisecondArray),
        DataType::Time64(TimeUnit::Microsecond) => prim_merge!(Time64MicrosecondArray),
        DataType::Time64(TimeUnit::Nanosecond) => prim_merge!(Time64NanosecondArray),
        DataType::Timestamp(TimeUnit::Second, tz) => ts_merge!(TimestampSecondArray, tz),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => ts_merge!(TimestampMillisecondArray, tz),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => ts_merge!(TimestampMicrosecondArray, tz),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => ts_merge!(TimestampNanosecondArray, tz),
        _ => None,
    }
}

/// Every non-null value across `$cols`, one column's pieces, in order. Returns
/// `None` from the calling function if a piece is not a `$array_ty`.
macro_rules! piece_values {
    ($cols:expr, $array_ty:ty) => {
        $cols
            .iter()
            .map(|col| col.as_any().downcast_ref::<$array_ty>())
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .flat_map(|a| a.iter().flatten())
    };
}

/// Bytes of a string that [`head8`] packs into one `u64`: the width of the
/// number a string is compared by before any of its bytes are.
const HEAD_BYTES: usize = size_of::<u64>();

/// The first [`HEAD_BYTES`] bytes of `bytes`, zero-padded when it is
/// shorter: the head that [`OrderKey`] reads big-endian, for byte order,
/// and that `list::CountedStr` reads little-endian, for equality.
#[inline]
fn head8(bytes: &[u8]) -> [u8; HEAD_BYTES] {
    let mut head = [0u8; HEAD_BYTES];
    let n = bytes.len().min(HEAD_BYTES);
    head[..n].copy_from_slice(&bytes[..n]);
    head
}

/// A string's place in byte order as far as its first eight bytes tell:
/// those bytes as a big-endian number, zero-padded. Two strings whose
/// numbers differ order as their numbers do. Two that tie and are both at
/// most eight bytes long order by length, the shorter being the other's
/// prefix. Only a tie between longer strings compares the bytes, so the
/// bounds of a column of short or distinct-prefixed strings cost no byte
/// comparison per value.
#[derive(Clone, Copy)]
struct OrderKey<'a> {
    head: u64,
    bytes: &'a [u8],
}

impl<'a> OrderKey<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            head: u64::from_be_bytes(head8(bytes)),
            bytes,
        }
    }

    #[inline]
    fn order(&self, other: &Self) -> Ordering {
        match self.head.cmp(&other.head) {
            Ordering::Equal
                if self.bytes.len() <= HEAD_BYTES && other.bytes.len() <= HEAD_BYTES =>
            {
                self.bytes.len().cmp(&other.bytes.len())
            }
            Ordering::Equal => self.bytes.cmp(other.bytes),
            order => order,
        }
    }
}

/// The smallest and largest non-null value of `a` in byte order, in one
/// pass and through [`OrderKey`]: the bounds `agg::min_string` and
/// `agg::max_string` give, without two full comparisons per value. `None`
/// for both when every value is null.
fn string_min_max<O: OffsetSizeTrait>(a: &GenericStringArray<O>) -> (Option<&str>, Option<&str>) {
    let mut bounds: Option<(usize, OrderKey<'_>, usize, OrderKey<'_>)> = None;
    for i in 0..a.len() {
        if a.is_null(i) {
            continue;
        }
        let key = OrderKey::new(a.value(i).as_bytes());
        match bounds.as_mut() {
            None => bounds = Some((i, key, i, key)),
            Some((min_at, min, max_at, max)) => {
                if key.order(min).is_lt() {
                    *min_at = i;
                    *min = key;
                }
                if key.order(max).is_gt() {
                    *max_at = i;
                    *max = key;
                }
            }
        }
    }
    match bounds {
        Some((min, _, max, _)) => (Some(a.value(min)), Some(a.value(max))),
        None => (None, None),
    }
}

/// Compute (min, max) for one Arrow array as length-1 `ArrayRef`s.
///
/// Returns `None` only for unsupported types. An all-null input of a
/// supported type yields length-1 *null* min/max arrays (not `None`), so
/// its null count is still recorded and `IS [NOT] NULL` can prune on it.
/// Supported set: integer (signed + unsigned, all widths), float
/// (f32, f64), boolean, Utf8, LargeUtf8, Decimal128, and temporal
/// (Date32/64, Time32/64, Timestamp). The supertable schema
/// rejects vector columns up at the SupertableOptions layer, so
/// `FixedSizeList<Float32>` won't appear here in practice.
/// Exact column sum as a length-1 array typed to match SQL `SUM`'s
/// result for the column (signed → `Int64`, unsigned → `UInt64`,
/// floats → `Float64`). `None` for non-summable types (utf8, bool,
/// decimal) or when the exact total overflows the result type —
/// consumers treat missing as "no statistics".
///
/// `cols` are one column's pieces, summed in order, the same as on their concat.
pub(crate) fn column_sum(cols: &[ArrayRef]) -> Option<ArrayRef> {
    macro_rules! signed {
        ($array_ty:ty) => {{
            let total: i128 = piece_values!(cols, $array_ty).map(i128::from).sum();
            let v = i64::try_from(total).ok()?;
            Some(Arc::new(Int64Array::from(vec![v])) as ArrayRef)
        }};
    }
    macro_rules! unsigned {
        ($array_ty:ty) => {{
            let total: u128 = piece_values!(cols, $array_ty).map(u128::from).sum();
            let v = u64::try_from(total).ok()?;
            Some(Arc::new(UInt64Array::from(vec![v])) as ArrayRef)
        }};
    }
    macro_rules! float {
        ($array_ty:ty) => {{
            let total: f64 = piece_values!(cols, $array_ty).map(f64::from).sum();
            Some(Arc::new(Float64Array::from(vec![total])) as ArrayRef)
        }};
    }

    match cols.first()?.data_type() {
        DataType::Int8 => signed!(Int8Array),
        DataType::Int16 => signed!(Int16Array),
        DataType::Int32 => signed!(Int32Array),
        DataType::Int64 => signed!(Int64Array),
        DataType::UInt8 => unsigned!(UInt8Array),
        DataType::UInt16 => unsigned!(UInt16Array),
        DataType::UInt32 => unsigned!(UInt32Array),
        DataType::UInt64 => unsigned!(UInt64Array),
        DataType::Float32 => float!(Float32Array),
        DataType::Float64 => float!(Float64Array),
        _ => None,
    }
}

/// A length-1 sum array (see [`column_sum`]) times `by`: the sum of a
/// column that holds one value `by` times. `None` past the sum's type, as
/// [`column_sum`] gives for a total it cannot hold. A float product need not
/// equal the sum of the same values added one at a time, which is why a
/// constant column's statistics are checked against the column's own before
/// they are relied on ([`ConstantColumns::of_stats`]).
pub(crate) fn scale_sum(sum: &ArrayRef, by: u64) -> Option<ArrayRef> {
    match sum.data_type() {
        DataType::Int64 => {
            let v = sum.as_any().downcast_ref::<Int64Array>()?.value(0);
            let total = i64::try_from(i128::from(v).checked_mul(i128::from(by))?).ok()?;
            Some(Arc::new(Int64Array::from(vec![total])) as ArrayRef)
        }
        DataType::UInt64 => {
            let v = sum.as_any().downcast_ref::<UInt64Array>()?.value(0);
            let total = u64::try_from(u128::from(v).checked_mul(u128::from(by))?).ok()?;
            Some(Arc::new(UInt64Array::from(vec![total])) as ArrayRef)
        }
        _ => None,
    }
}

/// Add two length-1 sum arrays of the same type (see [`column_sum`]).
/// `None` on type mismatch or `Int64`/`UInt64` overflow. Shared with
/// the SQL provider's cross-segment statistics fold.
pub(crate) fn add_sum_arrays(a: &ArrayRef, b: &ArrayRef) -> Option<ArrayRef> {
    match (a.data_type(), b.data_type()) {
        (DataType::Int64, DataType::Int64) => {
            let x = a.as_any().downcast_ref::<Int64Array>()?.value(0);
            let y = b.as_any().downcast_ref::<Int64Array>()?.value(0);
            Some(Arc::new(Int64Array::from(vec![x.checked_add(y)?])) as ArrayRef)
        }
        (DataType::UInt64, DataType::UInt64) => {
            let x = a.as_any().downcast_ref::<UInt64Array>()?.value(0);
            let y = b.as_any().downcast_ref::<UInt64Array>()?.value(0);
            Some(Arc::new(UInt64Array::from(vec![x.checked_add(y)?])) as ArrayRef)
        }
        (DataType::Float64, DataType::Float64) => {
            let x = a.as_any().downcast_ref::<Float64Array>()?.value(0);
            let y = b.as_any().downcast_ref::<Float64Array>()?.value(0);
            Some(Arc::new(Float64Array::from(vec![x + y])) as ArrayRef)
        }
        _ => None,
    }
}

/// `a` less `b`, two length-1 integer sums of the same type (see
/// [`column_sum`]): the sum of the values `a` added up that `b` did not.
/// `None` on a type mismatch, a float sum (whose difference is not the sum
/// of the rest), or overflow.
pub(crate) fn sub_sum_arrays(a: &ArrayRef, b: &ArrayRef) -> Option<ArrayRef> {
    match (a.data_type(), b.data_type()) {
        (DataType::Int64, DataType::Int64) => {
            let x = a.as_any().downcast_ref::<Int64Array>()?.value(0);
            let y = b.as_any().downcast_ref::<Int64Array>()?.value(0);
            Some(Arc::new(Int64Array::from(vec![x.checked_sub(y)?])) as ArrayRef)
        }
        (DataType::UInt64, DataType::UInt64) => {
            let x = a.as_any().downcast_ref::<UInt64Array>()?.value(0);
            let y = b.as_any().downcast_ref::<UInt64Array>()?.value(0);
            Some(Arc::new(UInt64Array::from(vec![x.checked_sub(y)?])) as ArrayRef)
        }
        _ => None,
    }
}

/// HyperLogLog distinct sketch over a column's non-null values.
/// `None` for types the sketch doesn't cover. Values hash by their
/// canonical byte representation (little-endian for numerics, raw
/// bytes for strings, IEEE bits for floats).
///
/// `cols` are one column's pieces, all fed into the one sketch.
pub(crate) fn column_hll(cols: &[ArrayRef]) -> Option<hll::HllSketch> {
    let mut sketch = hll::HllSketch::new();
    macro_rules! ints {
        ($array_ty:ty) => {{
            for v in piece_values!(cols, $array_ty) {
                sketch.insert_hash(xxh3_64(&v.to_le_bytes()));
            }
        }};
    }
    match cols.first()?.data_type() {
        DataType::Int8 => ints!(Int8Array),
        DataType::Int16 => ints!(Int16Array),
        DataType::Int32 => ints!(Int32Array),
        DataType::Int64 => ints!(Int64Array),
        DataType::UInt8 => ints!(UInt8Array),
        DataType::UInt16 => ints!(UInt16Array),
        DataType::UInt32 => ints!(UInt32Array),
        DataType::UInt64 => ints!(UInt64Array),
        DataType::Float32 => {
            for v in piece_values!(cols, Float32Array) {
                sketch.insert_hash(xxh3_64(&v.to_bits().to_le_bytes()));
            }
        }
        DataType::Float64 => {
            for v in piece_values!(cols, Float64Array) {
                sketch.insert_hash(xxh3_64(&v.to_bits().to_le_bytes()));
            }
        }
        DataType::Utf8 => {
            for v in piece_values!(cols, StringArray) {
                sketch.insert_hash(xxh3_64(v.as_bytes()));
            }
        }
        DataType::LargeUtf8 => {
            for v in piece_values!(cols, LargeStringArray) {
                sketch.insert_hash(xxh3_64(v.as_bytes()));
            }
        }
        _ => return None,
    }
    Some(sketch)
}

pub(crate) fn column_min_max(col: &ArrayRef) -> Option<(ArrayRef, ArrayRef)> {
    // An all-null column yields *null* min/max (not no-stat), so its null
    // count is still recorded for `IS [NOT] NULL` pruning — hence the
    // `Option` min/max are kept rather than `?`-unwrapped away.
    macro_rules! prim {
        ($array_ty:ty) => {{
            let a = col.as_any().downcast_ref::<$array_ty>()?;
            let mn_arr: ArrayRef = Arc::new(<$array_ty>::from(vec![agg::min(a)]));
            let mx_arr: ArrayRef = Arc::new(<$array_ty>::from(vec![agg::max(a)]));
            Some((mn_arr, mx_arr))
        }};
    }

    // Timestamps are the same primitive fold, but the `from(vec![..])`
    // constructor builds a zone-less array; re-attach the column's zone so
    // the bound keeps its exact type (a naive-vs-zoned mismatch would fail
    // the cross-superfile merge and stat reconstruction).
    macro_rules! ts {
        ($array_ty:ty, $tz:expr) => {{
            let a = col.as_any().downcast_ref::<$array_ty>()?;
            let mn_arr: ArrayRef =
                Arc::new(<$array_ty>::from(vec![agg::min(a)]).with_timezone_opt($tz.clone()));
            let mx_arr: ArrayRef =
                Arc::new(<$array_ty>::from(vec![agg::max(a)]).with_timezone_opt($tz.clone()));
            Some((mn_arr, mx_arr))
        }};
    }

    match col.data_type() {
        DataType::UInt8 => prim!(UInt8Array),
        DataType::UInt16 => prim!(UInt16Array),
        DataType::UInt32 => prim!(UInt32Array),
        DataType::UInt64 => prim!(UInt64Array),
        DataType::Int8 => prim!(Int8Array),
        DataType::Int16 => prim!(Int16Array),
        DataType::Int32 => prim!(Int32Array),
        DataType::Int64 => prim!(Int64Array),
        DataType::Float32 => prim!(Float32Array),
        DataType::Float64 => prim!(Float64Array),
        DataType::Boolean => {
            let a = col.as_any().downcast_ref::<BooleanArray>()?;
            Some((
                Arc::new(BooleanArray::from(vec![agg::min_boolean(a)])),
                Arc::new(BooleanArray::from(vec![agg::max_boolean(a)])),
            ))
        }
        DataType::Utf8 => {
            let a = col.as_any().downcast_ref::<StringArray>()?;
            let (min, max) = string_min_max(a);
            Some((
                Arc::new(StringArray::from(vec![min])),
                Arc::new(StringArray::from(vec![max])),
            ))
        }
        DataType::LargeUtf8 => {
            let a = col.as_any().downcast_ref::<LargeStringArray>()?;
            let (min, max) = string_min_max(a);
            Some((
                Arc::new(LargeStringArray::from(vec![min])),
                Arc::new(LargeStringArray::from(vec![max])),
            ))
        }
        DataType::Decimal128(precision, scale) => {
            let a = col.as_any().downcast_ref::<Decimal128Array>()?;
            Some((
                Arc::new(
                    Decimal128Array::from(vec![agg::min(a)])
                        .with_precision_and_scale(*precision, *scale)
                        .ok()?,
                ),
                Arc::new(
                    Decimal128Array::from(vec![agg::max(a)])
                        .with_precision_and_scale(*precision, *scale)
                        .ok()?,
                ),
            ))
        }

        // Temporal columns are numeric-backed and orderable, so min/max fold
        // (DataFusion's aggregate fast-path) and prune the same as integers.
        DataType::Date32 => prim!(Date32Array),
        DataType::Date64 => prim!(Date64Array),
        DataType::Time32(TimeUnit::Second) => prim!(Time32SecondArray),
        DataType::Time32(TimeUnit::Millisecond) => prim!(Time32MillisecondArray),
        DataType::Time64(TimeUnit::Microsecond) => prim!(Time64MicrosecondArray),
        DataType::Time64(TimeUnit::Nanosecond) => prim!(Time64NanosecondArray),
        DataType::Timestamp(TimeUnit::Second, tz) => ts!(TimestampSecondArray, tz),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => ts!(TimestampMillisecondArray, tz),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => ts!(TimestampMicrosecondArray, tz),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => ts!(TimestampNanosecondArray, tz),
        _ => None,
    }
}

/// Per-vector-column summary: the summary centroid plus the per-cluster
/// IVF centroids. Already produced by the superfile vector builder
/// (per-column, inside the vector blob's outer header KV metadata); the
/// writer copies them into the manifest at commit time. The per-cluster
/// centroids drive global cluster selection at query time.
#[derive(Debug, Clone)]
pub struct VectorSummary {
    /// Cluster centroid; length matches the vector column's `dim`
    /// declared in `SupertableOptions::vector_columns`.
    pub centroid: Vec<f32>,
    /// Fine IVF centroids grouped by their owning global cell. Packed-file
    /// flat cluster ordinals are derived from prefix sums over this list.
    pub cells: Vec<CellVectorSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellVectorSummary {
    /// `Some(cell)` for MultiCell files; `None` for an unscoped legacy IVF.
    pub cell_id: Option<u32>,
    pub clusters: ClusterCentroids,
}

/// Bits per `u64` word in a packed centroid sign code.
pub(crate) const ADMIT_CODE_WORD_BITS: usize = 64;

/// Fraction of ranked cells the 1-bit admit prefilter keeps for exact
/// fp32 rescoring — shared by the query-side cell window and the
/// write-side assignment shortlist. 20% keeps the same coverage class as
/// the recall-validated 48-of-256 query window while scaling with the
/// population.
pub(crate) const RABITQ_ADMIT_CELL_SHORTLIST_FRACTION: f64 = 0.20;

/// Minimum meaningful prefilter window, from the recall-validated
/// 48-of-256 measurement: when the 20% slice comes out narrower than
/// this, the population is small enough that the exact scan is cheap and
/// the 1-bit estimate has nothing to buy — the query window floors here
/// (scoring everything below ~240 cells) and the write-side assignment
/// shortlist disengages entirely (exact scan).
pub(crate) const RABITQ_ADMIT_CELL_SHORTLIST_MIN: usize = 48;

/// Shared per-column state for the 1-bit admit prefilter: the column's
/// rotation, sign quantizer, and the Hamming→cosine lookup table
/// (`cos(π·h/dim)` — the standard sign-sketch angle estimator). Built
/// **once per query or per assignment batch** and shared across every
/// encoded vector — building rotation state per vector re-derives the
/// rotation thousands of times (measured ~51 ms of admit at 1M pre-drain
/// vs ~1 ms with shared state; the same waste per row on the write side).
#[derive(Debug, Clone)]
pub(crate) struct RabitqAdmitContext {
    rot_seed: u64,
    dim: usize,
    rotation: Arc<RandomRotation>,
    quant: BitQuantizer,
    /// `cos(π·h/dim)` for h in `0..=dim`.
    cos_table: Arc<Vec<f32>>,
}

impl RabitqAdmitContext {
    pub(crate) fn new(dim: usize, rot_seed: u64) -> Self {
        Self {
            rot_seed,
            dim,
            rotation: Arc::new(RandomRotation::new(dim, rot_seed)),
            quant: BitQuantizer::new(dim),
            cos_table: Arc::new(
                (0..=dim)
                    .map(|h| (PI * h as f32 / dim as f32).cos())
                    .collect(),
            ),
        }
    }

    /// Encode one vector against this context: rotate, sign-pack, and
    /// carry the norms the metric transforms need. Cheap per call (the
    /// rotation and cosine table are shared by `Arc`).
    pub(crate) fn encode(&self, vector: &[f32]) -> RabitqAdmitQuery {
        debug_assert_eq!(vector.len(), self.dim);
        let mut rotated = vec![0.0f32; self.dim];
        self.rotation.apply(vector, &mut rotated);
        let mut code = vec![0u8; self.quant.code_bytes()];
        self.quant.encode_rotated_into(&rotated, &mut code);
        let q_l2sq = dot(vector, vector);
        RabitqAdmitQuery {
            rot_seed: self.rot_seed,
            rotation: Arc::clone(&self.rotation),
            quant: self.quant.clone(),
            q_words: pack_code_bytes_to_words(&code),
            q_norm: q_l2sq.sqrt(),
            q_l2sq,
            cos_table: Arc::clone(&self.cos_table),
        }
    }
}

/// One encoded vector's 1-bit admit state: the packed sign code plus the
/// shared column context (rotation / quantizer / cosine table by `Arc`).
#[derive(Debug)]
pub(crate) struct RabitqAdmitQuery {
    rot_seed: u64,
    rotation: Arc<RandomRotation>,
    quant: BitQuantizer,
    /// Sign code packed into u64 words (zero-padded past `dim`).
    q_words: Vec<u64>,
    /// `‖q‖` and `‖q‖²` for the metric transforms.
    q_norm: f32,
    q_l2sq: f32,
    /// `cos(π·h/dim)` for h in `0..=dim`.
    cos_table: Arc<Vec<f32>>,
}

impl RabitqAdmitQuery {
    pub(crate) fn new(dim: usize, rot_seed: u64, query: &[f32]) -> Self {
        RabitqAdmitContext::new(dim, rot_seed).encode(query)
    }
}

/// One shared rotation + sign quantizer per vector column, for
/// hydration-time slab work over every summary instance.
fn admit_encoders(schema: &TableSchema) -> HashMap<FieldId, (RandomRotation, BitQuantizer, u64)> {
    schema
        .vector_configs()
        .iter()
        .filter_map(|vc| {
            Some((
                schema.id_of(&vc.column)?,
                (
                    RandomRotation::new(vc.dim, vc.rot_seed),
                    BitQuantizer::new(vc.dim),
                    vc.rot_seed,
                ),
            ))
        })
        .collect()
}

/// Read-only-consumer memory mode: for every uniquely-owned entry, build
/// each summary cell's 1-bit admit slab from its resident fp32 centroids
/// and then drop the fp32 vectors. One rotation + quantizer pair per
/// column, shared across all entries. Entries whose `Arc` is shared (a
/// previous snapshot or a loaded manifest part also references them) are
/// skipped — they were either stripped by the earlier load or belong to
/// maintenance state that needs fp32.
fn strip_summary_centroids(superfiles: &mut [Arc<SuperfileEntry>], schema: &TableSchema) {
    let encoders = admit_encoders(schema);
    if encoders.is_empty() {
        return;
    }
    for entry in superfiles.iter_mut() {
        let Some(entry) = Arc::get_mut(entry) else {
            continue;
        };
        for (column, summary) in entry.vector_summary.iter_mut() {
            let Some((rotation, quant, rot_seed)) = encoders.get(column) else {
                continue;
            };
            for cell in &mut summary.cells {
                if cell.clusters.dim as usize != quant.dim {
                    continue;
                }
                cell.clusters
                    .strip_centroids_after_slab(rotation, quant, *rot_seed);
            }
        }
    }
}

/// Pre-build every summary cell's 1-bit admit slab at hydration, in
/// parallel on the table's reader pool. The slab is otherwise built
/// lazily on first scan, which lands the whole encode on the first
/// (cold) query — measured +1.4 s on a 100M-doc cold search (~105K fine
/// centroids, one rotation+sign-pack each, single-threaded). Open
/// absorbs the same work in a rayon pass instead. Idempotent: stripped
/// or already-warm instances are `OnceLock` no-ops.
fn prewarm_summary_admit_slabs(
    superfiles: &[Arc<SuperfileEntry>],
    schema: &TableSchema,
    pool: &ThreadPool,
) {
    let encoders = admit_encoders(schema);
    if encoders.is_empty() {
        return;
    }
    pool.install(|| {
        superfiles.par_iter().for_each(|entry| {
            for (column, summary) in &entry.vector_summary {
                let Some((rotation, quant, rot_seed)) = encoders.get(column) else {
                    continue;
                };
                for cell in &summary.cells {
                    if cell.clusters.dim as usize != quant.dim || !cell.clusters.vectors_resident()
                    {
                        continue;
                    }
                    cell.clusters
                        .prewarm_admit_codes(rotation, quant, *rot_seed);
                }
            }
        });
    });
}

/// Pack a byte sign code into little-endian u64 words, zero-padding the
/// tail. Zero pad bits match on both sides of an XOR, so they never
/// contribute to the Hamming distance.
fn pack_code_bytes_to_words(code: &[u8]) -> Vec<u64> {
    let bytes_per_word = ADMIT_CODE_WORD_BITS / 8;
    code.chunks(bytes_per_word)
        .map(|chunk| {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            u64::from_le_bytes(word)
        })
        .collect()
}

/// XOR + popcount Hamming distance over packed sign codes. Safe Rust —
/// `count_ones` lowers to the POPCNT instruction on x86-64.
#[inline]
fn hamming_words(a: &[u64], b: &[u64]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Packed 1-bit sign codes for every centroid in a [`ClusterCentroids`],
/// plus per-centroid norms for the metric transforms. Computed wherever
/// the centroids are computed (commit staging, drain packs) and persisted
/// beside the fp32 in the summary wire blob, so hydration decodes the
/// slab instead of re-deriving one rotation per fine centroid; legacy
/// fp32-only blobs still derive it at hydration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RabitqAdmitCodes {
    pub(crate) rot_seed: u64,
    pub(crate) words_per_code: usize,
    /// `n_cent * words_per_code`, cluster-major.
    pub(crate) codes: Vec<u64>,
    /// `‖centroid[c]‖` per cluster.
    pub(crate) norms: Vec<f32>,
}

/// Per-cluster IVF centroids for one vector column, stored canonically as fp32
/// cluster-major (`n_cent * dim`) plus a derived block-transposed cache for hot
/// routing. Carried in the manifest so a query can rank every superfile's
/// clusters globally — without opening the superfile — and probe only the
/// globally-closest clusters. The 1-bit shortlist + rerank still run on the
/// superfile's on-disk compressed vectors; these drive cluster *selection* only.
///
/// Centroids are `n_cent * dim` (~1% of index bytes), so they are kept
/// fp32, no per-query dequant. (Rerank rows, the bulk of the index, stay
/// Sq8+ε; representation follows cardinality.) Every scan-shaped read —
/// [`Self::score_clusters_into`], [`Self::rank_cells`],
/// [`Self::nearest_cell`], boundary assignment — goes through the blocked
/// SIMD kernels in `superfile::vector::distance` over [`Self::transposed`],
/// the lazily-built block-transposed cache. [`Self::score_one`] stays a
/// zero-copy single-centroid [`distance`] probe.
///
/// The 1-bit admit prefilter ([`Self::estimate_min_admit_score`]) ranks
/// whole instances cheaply from packed sign codes; exact fp32 scoring then
/// runs only on the shortlisted cells, so final routing scores are always
/// exact.
#[derive(Debug, Default)]
pub struct ClusterCentroids {
    pub n_cent: u32,
    pub dim: u32,
    /// Per-cluster centroid, fp32, cluster-major (`n_cent * dim`).
    pub centroids: Vec<f32>,
    /// Per-cluster indexed doc count; length `n_cent`. Count-0 clusters
    /// are skipped by the selector.
    pub counts: Vec<u32>,
    /// Sum of `counts`, so callers don't walk every cluster.
    rows: u64,
    /// Lazily-built block-transposed centroid cache feeding the blocked
    /// SIMD scan kernels in `superfile::vector::distance`. Built once per
    /// instance on first scan; reset by `Clone` (a clone may mutate
    /// `centroids`, so it re-derives its own cache on first use).
    transposed: OnceLock<Vec<f32>>,
    /// Lazily-built packed sign codes for the 1-bit admit prefilter.
    admit_codes: OnceLock<RabitqAdmitCodes>,
}

impl Clone for ClusterCentroids {
    fn clone(&self) -> Self {
        // Preserve warm scan caches when present. Dropping the transposed
        // cache on every clone forced the query path (which historically
        // cloned the global grid / VectorCell strategy each search) to
        // rebuild the scalar block-transpose — milliseconds at dim=1024 —
        // before the SIMD scan could run. Callers that mutate `centroids`
        // after cloning must [`Self::invalidate_transposed`].
        let transposed = OnceLock::new();
        if let Some(cache) = self.transposed.get() {
            let _ = transposed.set(cache.clone());
        }
        let admit_codes = OnceLock::new();
        if let Some(cache) = self.admit_codes.get() {
            let _ = admit_codes.set(cache.clone());
        }
        Self {
            n_cent: self.n_cent,
            dim: self.dim,
            centroids: self.centroids.clone(),
            counts: self.counts.clone(),
            rows: self.rows,
            transposed,
            admit_codes,
        }
    }
}

impl PartialEq for ClusterCentroids {
    fn eq(&self, other: &Self) -> bool {
        self.n_cent == other.n_cent
            && self.dim == other.dim
            && self.centroids == other.centroids
            && self.counts == other.counts
    }
}

impl Eq for ClusterCentroids {}

fn sum_counts(counts: &[u32]) -> u64 {
    counts.iter().map(|&c| u64::from(c)).sum()
}

impl ClusterCentroids {
    /// The "no cluster centroids" value — a superfile without a vector
    /// index for the column.
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.n_cent == 0
    }

    /// Rows over all clusters: the sum of `counts`.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Zero-copy fp32 slice of cluster `c`'s centroid (length `dim`).
    pub fn centroid(&self, c: usize) -> &[f32] {
        // Same residency guard as `transposed()` / `build_admit_codes()`:
        // on a stripped summary this would otherwise fail as an
        // out-of-bounds slice, hiding the actual invariant breach.
        assert!(
            self.vectors_resident(),
            "centroid() on a stripped summary — fp32 centroids are not resident"
        );
        let d = self.dim as usize;
        let base = c * d;
        &self.centroids[base..base + d]
    }

    /// Cluster-major fp32 centroids (`n_cent * dim`) — a clone of the
    /// stored buffer.
    pub fn to_fp32(&self) -> Vec<f32> {
        self.centroids.clone()
    }

    /// Store fp32 cluster centroids (`centroids` is cluster-major,
    /// `n_cent * dim` floats) directly. Non-finite components are clamped
    /// to zero so routing distance stays well-defined.
    pub fn from_fp32(n_cent: u32, dim: u32, centroids: &[f32], counts: Vec<u32>) -> Self {
        let stored: Vec<f32> = centroids
            .iter()
            .map(|v| if v.is_finite() { *v } else { 0.0 })
            .collect();
        Self::from_decoded(n_cent, dim, stored, counts)
    }

    /// Wrap already-validated fp32 centroids (wire decode path — bytes were
    /// written by [`Self::from_fp32`], so the clamp already happened).
    pub(crate) fn from_decoded(
        n_cent: u32,
        dim: u32,
        centroids: Vec<f32>,
        counts: Vec<u32>,
    ) -> Self {
        // A grid must carry exactly one count and one centroid per cell. A
        // mismatch (e.g. counts left at the old length after a split) silently
        // passes in memory but truncates the wire encoding — counts and centroids
        // are serialized adjacently — so the grid fails to reopen from storage.
        // Assert here to catch the malformed construction at its source.
        debug_assert_eq!(
            counts.len(),
            n_cent as usize,
            "cluster grid counts ({}) must match n_cent ({n_cent})",
            counts.len()
        );
        debug_assert_eq!(
            centroids.len(),
            n_cent as usize * dim as usize,
            "cluster grid centroids ({}) must be n_cent*dim ({}*{})",
            centroids.len(),
            n_cent,
            dim
        );
        Self {
            n_cent,
            dim,
            centroids,
            rows: sum_counts(&counts),
            counts,
            transposed: OnceLock::new(),
            admit_codes: OnceLock::new(),
        }
    }

    /// The block-transposed centroid cache feeding the blocked SIMD scan
    /// kernels — built once per instance on first scan, shared by every
    /// scan-shaped method below and by boundary assignment. This is the ONLY
    /// sanctioned way to scan these centroids; do not hand-roll
    /// `(0..n_cent).map(distance)` loops against [`Self::centroid`].
    pub(crate) fn transposed(&self) -> &[f32] {
        assert!(
            self.vectors_resident(),
            "fp32 centroids were dropped (summary_centroids_from_superfiles); \
             exact scans must read the superfile centroid regions"
        );
        self.transposed.get_or_init(|| {
            transpose_centroids_cluster_major(
                &self.centroids,
                self.n_cent as usize,
                self.dim as usize,
            )
        })
    }

    /// Drop the transposed / admit-code scan caches after mutating
    /// [`Self::centroids`] (or `counts` / `n_cent` / `dim`) on a value that
    /// may already have been scanned. The next scan rebuilds them.
    ///
    /// Not called on the read path today (centroids are immutable after
    /// decode); kept for write/maintenance sites that mutate in place.
    #[allow(dead_code)]
    pub(crate) fn invalidate_transposed(&mut self) {
        self.transposed = OnceLock::new();
        self.admit_codes = OnceLock::new();
    }

    /// Whether the fp32 centroid vectors are resident. `false` only after
    /// [`Self::strip_centroids_after_slab`] (read-only consumer memory
    /// mode) — exact scans must then read the superfile centroid regions
    /// instead of this struct.
    pub(crate) fn vectors_resident(&self) -> bool {
        self.n_cent == 0 || !self.centroids.is_empty()
    }

    /// Build the packed 1-bit admit codes + norms from the resident fp32
    /// centroids. Shared by the lazy per-query cache fill and the eager
    /// hydration-time build that precedes a centroid strip.
    fn build_admit_codes(
        &self,
        rotation: &RandomRotation,
        quant: &BitQuantizer,
        rot_seed: u64,
    ) -> RabitqAdmitCodes {
        assert!(
            self.vectors_resident(),
            "admit codes need resident fp32 centroids; this summary was stripped"
        );
        let dim = self.dim as usize;
        let n_cent = self.n_cent as usize;
        let words_per_code = dim.div_ceil(ADMIT_CODE_WORD_BITS);
        let mut codes = vec![0u64; n_cent.saturating_mul(words_per_code)];
        let mut norms = vec![0.0f32; n_cent];
        let mut rotated = vec![0.0f32; dim];
        let mut byte_code = vec![0u8; quant.code_bytes()];
        for c in 0..n_cent {
            let centroid = self.centroid(c);
            norms[c] = dot(centroid, centroid).sqrt();
            rotation.apply(centroid, &mut rotated);
            quant.encode_rotated_into(&rotated, &mut byte_code);
            codes[c * words_per_code..(c + 1) * words_per_code]
                .copy_from_slice(&pack_code_bytes_to_words(&byte_code));
        }
        RabitqAdmitCodes {
            rot_seed,
            words_per_code,
            codes,
            norms,
        }
    }

    /// Read-only-consumer memory mode: eagerly build the 1-bit admit slab,
    /// then drop the fp32 centroid vectors (and the transposed cache) from
    /// memory. `counts`, `n_cent`, and `dim` stay resident — the flat
    /// cluster id math and posting budgets depend on them. Idempotent.
    pub(crate) fn strip_centroids_after_slab(
        &mut self,
        rotation: &RandomRotation,
        quant: &BitQuantizer,
        rot_seed: u64,
    ) {
        if self.n_cent == 0 || self.centroids.is_empty() {
            return;
        }
        let codes = self.build_admit_codes(rotation, quant, rot_seed);
        self.admit_codes = OnceLock::new();
        let _ = self.admit_codes.set(codes);
        self.centroids = Vec::new();
        self.transposed = OnceLock::new();
    }

    /// Packed sign codes for the 1-bit admit prefilter — built once per
    /// instance from the resident fp32 centroids with the query's shared
    /// rotation/quantizer (no per-instance rotation state). Pre-populated
    /// at hydration ([`prewarm_summary_admit_slabs`]) and by
    /// [`Self::strip_centroids_after_slab`] on stripped summaries.
    fn admit_codes(&self, admit: &RabitqAdmitQuery) -> &RabitqAdmitCodes {
        let cache = self.admit_codes.get_or_init(|| {
            self.build_admit_codes(admit.rotation.as_ref(), &admit.quant, admit.rot_seed)
        });
        // Release assert, mirroring the superfile reader's hard error on a
        // rot_seed mismatch: scoring a slab built under a different
        // rotation silently corrupts admit ranking (a recall bug with no
        // crash), which is strictly worse than failing loudly here.
        assert_eq!(
            cache.rot_seed, admit.rot_seed,
            "admit codes built with a different rot_seed"
        );
        cache
    }

    /// Hydration-time slab fill: build the packed admit codes now so the
    /// first query does not pay the encode. `OnceLock` no-op when already
    /// built (a reload reusing warm entries, or a stripped summary).
    pub(crate) fn prewarm_admit_codes(
        &self,
        rotation: &RandomRotation,
        quant: &BitQuantizer,
        rot_seed: u64,
    ) {
        let _ = self
            .admit_codes
            .get_or_init(|| self.build_admit_codes(rotation, quant, rot_seed));
    }

    /// The built admit slab, if any — the summary wire encoder persists it
    /// beside the fp32 centroids when present.
    pub(crate) fn admit_codes_built(&self) -> Option<&RabitqAdmitCodes> {
        self.admit_codes.get()
    }

    /// Wire-decode constructor for routing-only summary blocks (`CFR0`):
    /// no fp32 payload on the wire, so the instance lands directly in the
    /// stripped shape ([`Self::vectors_resident`] = false) with the admit
    /// slab seeded — the same state [`Self::strip_centroids_after_slab`]
    /// produces from a full instance.
    pub(crate) fn from_decoded_routing(
        n_cent: u32,
        dim: u32,
        counts: Vec<u32>,
        admit: RabitqAdmitCodes,
    ) -> Self {
        debug_assert_eq!(
            counts.len(),
            n_cent as usize,
            "routing cluster counts ({}) must match n_cent ({n_cent})",
            counts.len()
        );
        Self {
            n_cent,
            dim,
            centroids: Vec::new(),
            rows: sum_counts(&counts),
            counts,
            transposed: OnceLock::new(),
            admit_codes: {
                let lock = OnceLock::new();
                let _ = lock.set(admit);
                lock
            },
        }
    }

    /// 1-bit prefilter: the best (smallest) estimated admit score across
    /// this instance's populated clusters, from XOR+popcount over packed
    /// sign codes. `None` when no cluster is populated. Estimates rank
    /// cells for the exact-rescore shortlist only — they never feed
    /// routing or near-tie logic directly.
    pub(crate) fn estimate_min_admit_score(
        &self,
        metric: Metric,
        admit: &RabitqAdmitQuery,
    ) -> Option<f32> {
        let mut best: Option<f32> = None;
        self.estimate_admit_scores_into(metric, admit, |_, score| {
            best = Some(best.map_or(score, |b: f32| b.min(score)));
        });
        best
    }

    /// 1-bit prefilter shortlist over this instance's clusters: rank every
    /// populated cluster by its estimated admit score (same XOR+popcount
    /// estimator as [`Self::estimate_min_admit_score`]) and return the top
    /// `window` cluster ids, ascending by estimate. The write-side
    /// assignment prefilter: exact fp32 scoring then runs only on the
    /// returned ids, so the final placement is exact within the window.
    pub(crate) fn admit_shortlist(
        &self,
        metric: Metric,
        admit: &RabitqAdmitQuery,
        window: usize,
    ) -> Vec<(u32, f32)> {
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(window.saturating_add(1));
        self.estimate_admit_scores_into(metric, admit, |c, score| {
            insert_ranked(&mut top, window, c, score);
        });
        top
    }

    /// Emit every populated cluster's estimated admit score — the shared
    /// XOR+popcount estimator behind [`Self::estimate_min_admit_score`],
    /// [`Self::admit_shortlist`], and the user-path stripped-summary fine
    /// scoring (which ranks fragments on the resident 1-bit slab instead
    /// of fetching fp32 per (file, cell)).
    pub(crate) fn estimate_admit_scores_into(
        &self,
        metric: Metric,
        admit: &RabitqAdmitQuery,
        mut emit: impl FnMut(u32, f32),
    ) {
        debug_assert_eq!(admit.cos_table.len(), self.dim as usize + 1);
        let cache = self.admit_codes(admit);
        let w = cache.words_per_code;
        for c in 0..self.n_cent as usize {
            if self.counts[c] == 0 {
                continue;
            }
            let code = &cache.codes[c * w..(c + 1) * w];
            let h = hamming_words(&admit.q_words, code) as usize;
            let est_dot = admit.cos_table[h] * admit.q_norm * cache.norms[c];
            let score = match metric {
                Metric::Cosine => COSINE_DISTANCE_BASE - est_dot,
                Metric::NegDot => -est_dot,
                Metric::L2Sq => {
                    let c_norm = cache.norms[c];
                    admit.q_l2sq + c_norm * c_norm - L2_CROSS_TERM_COEFF * est_dot
                }
            };
            emit(c as u32, score);
        }
    }

    /// Score cluster `c` against `query`: [`distance`] on the fp32 centroid
    /// slice (zero-copy, no dequant). Single-centroid probe — for scans use
    /// [`Self::score_clusters_into`] / [`Self::rank_cells`].
    pub fn score_one(&self, metric: Metric, c: usize, query: &[f32]) -> f32 {
        debug_assert_eq!(query.len(), self.dim as usize);
        distance(metric, query, self.centroid(c))
    }

    /// Score every populated cluster via the blocked SIMD kernel over the
    /// cached transposed layout. Calls `emit(cluster_id, score)` in ascending
    /// cluster order for each cluster with a nonzero indexed count.
    pub fn score_clusters_into(
        &self,
        metric: Metric,
        query: &[f32],
        mut emit: impl FnMut(u32, f32),
    ) {
        debug_assert_eq!(query.len(), self.dim as usize);
        let n_cent = self.n_cent as usize;
        let scores = all_centroid_scores_transposed(
            metric,
            query,
            self.transposed(),
            n_cent,
            self.dim as usize,
        );
        for (c, &score) in scores.iter().enumerate() {
            if self.counts[c] == 0 {
                continue;
            }
            emit(c as u32, score);
        }
    }

    /// Rank every cell (including count-0 cells) against `query`: ascending
    /// score, ties broken by lower cell id. The full-ranking shape the cell
    /// routing cutoff consumes; scored by the blocked SIMD kernel.
    pub fn rank_cells(&self, metric: Metric, query: &[f32]) -> Vec<(u32, f32)> {
        debug_assert_eq!(query.len(), self.dim as usize);
        let n_cent = self.n_cent as usize;
        let scores = all_centroid_scores_transposed(
            metric,
            query,
            self.transposed(),
            n_cent,
            self.dim as usize,
        );
        let mut ranked: Vec<(u32, f32)> = scores
            .into_iter()
            .enumerate()
            .map(|(c, score)| (c as u32, score))
            .collect();
        ranked.sort_unstable_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked
    }

    /// Return the cell whose centroid is closest to `query` under `metric`
    /// (count-0 cells excluded; 0 when every cell is empty). Blocked SIMD
    /// top-1 over the cached transposed layout.
    pub fn nearest_cell(&self, metric: Metric, query: &[f32]) -> u32 {
        debug_assert_eq!(query.len(), self.dim as usize);
        nearest_k_centroids_transposed(
            metric,
            query,
            self.transposed(),
            self.n_cent as usize,
            self.dim as usize,
            Some(&self.counts),
            1,
        )
        .first()
        .map(|&(cell, _)| cell)
        .unwrap_or(0)
    }

    /// Assign each row in `vectors` to its nearest cell. Parallel over row
    /// chunks, each scored as a tile of rows; every assignment matches
    /// [`Self::nearest_cell`] on that row.
    pub fn assign_rows(&self, metric: Metric, vectors: &[f32], assignments: &mut [u32]) {
        let dim = self.dim as usize;
        assert_eq!(vectors.len() % dim, 0, "assign_rows: vectors len mismatch");
        let n = vectors.len() / dim;
        assert_eq!(
            assignments.len(),
            n,
            "assign_rows: assignments len mismatch"
        );
        if n == 0 {
            return;
        }
        assignments
            .par_chunks_mut(CENTROID_ASSIGN_ROWS_PER_TASK)
            .enumerate()
            .for_each(|(task, slots)| {
                let start = task * CENTROID_ASSIGN_ROWS_PER_TASK;
                let rows = &vectors[start * dim..(start + slots.len()) * dim];
                let tops = nearest_k_centroids_transposed_rows(
                    metric,
                    rows,
                    self.transposed(),
                    self.n_cent as usize,
                    dim,
                    Some(&self.counts),
                    1,
                );
                for (slot, top) in slots.iter_mut().zip(tops) {
                    *slot = top.first().map(|&(cell, _)| cell).unwrap_or(0);
                }
            });
    }
}

/// How a commit whose pointer write failed without an answer can tell
/// whether the write landed after all.
#[derive(Clone, Copy, Debug)]
enum Recheck {
    /// Its list records an idempotency token: the commit loop's retry reads
    /// the token back, so a moved pointer is contention.
    Token,
    /// It adds superfiles, under this commit token: the table's history back
    /// to its list tells, since a retry could list its rows twice.
    History(Uuid),
    /// Neither: a retry cannot list anything twice, so the error stands.
    ErrorStands,
}

/// Settle a pointer write that failed with something other than lost
/// contention, by reading the pointer back: the request may have landed
/// before the error reached us.
///
/// The pointer naming this commit's list means it landed, so an append that
/// landed never returns an error a caller would retry. The pointer where the
/// commit found it means it did not, and `error` stands. A pointer that moved
/// is settled by `recheck`, which applies only to a write that got no answer
/// (a timeout or a 5xx once retries ran out): an answered error, such as a
/// refusal, cannot have landed and reaches the caller as itself. A history
/// check whose reads fail, the read-back included, leaves the outcome
/// unknown: [`CommitError::OutcomeUnknown`], or the read's own error when it
/// was refused.
async fn settle_pointer_write(
    storage: &dyn StorageProvider,
    pointer: &PointerFile,
    expected_prev_etag: Option<&str>,
    recheck: Recheck,
    error: CommitError,
) -> Result<(), CommitError> {
    let unanswered = matches!(
        error,
        CommitError::Storage(StorageError::TransientExhausted { .. })
    );
    let recheck = if unanswered {
        recheck
    } else {
        Recheck::ErrorStands
    };
    let current = match read_pointer(storage).await {
        Ok(current) => current,
        Err(read_error) => {
            warn!(
                manifest_id = pointer.manifest_id,
                %error,
                %read_error,
                "pointer write failed and the read-back failed too; the commit is uncertain"
            );
            return match recheck {
                Recheck::History(_) if read_error.is_permission_denied() => {
                    Err(ManifestError::ManifestLoadError(read_error).into())
                }
                Recheck::History(commit_token) => {
                    Err(CommitError::OutcomeUnknown(UnknownOutcome::new(
                        (pointer.manifest_id, commit_token),
                        format!(
                            "the pointer write failed ({error}) and reading the pointer back \
                             failed too ({read_error})"
                        ),
                    )))
                }
                Recheck::Token | Recheck::ErrorStands => Err(error),
            };
        }
    };
    match current {
        Some((found, _)) if found == *pointer => {
            warn!(
                manifest_id = pointer.manifest_id,
                %error,
                "pointer write reported an error but landed; the commit stands"
            );
            Ok(())
        }
        None if expected_prev_etag.is_none() => Err(error),
        Some((_, meta))
            if expected_prev_etag.is_some() && meta.etag.as_deref() == expected_prev_etag =>
        {
            Err(error)
        }
        moved => match (recheck, moved) {
            (Recheck::Token, _) => {
                record("lost", "pointer");
                Err(CommitError::WriteContentionExhausted)
            }
            (Recheck::History(commit_token), Some((found, _))) => {
                settle_from_history(storage, &found, (pointer.manifest_id, commit_token), error)
                    .await
            }
            _ => Err(error),
        },
    }
}

/// Whether the commit's `landed` list is in the history behind `found`, the
/// list the pointer names now. `error` is what the pointer write returned.
async fn settle_from_history(
    storage: &dyn StorageProvider,
    found: &PointerFile,
    landed: (u64, Uuid),
    error: CommitError,
) -> Result<(), CommitError> {
    // An older list cannot be built on the landed one. Settled before any
    // read, so a failed read cannot turn a write that did not land into an
    // unknown outcome.
    if found.manifest_id < landed.0 {
        return Err(error);
    }
    let published =
        match read_lineage(storage, landed, found.manifest_id, &found.manifest_uri).await? {
            Some(current) => landed_list_published(storage, Some(current), landed).await?,
            None => answer_past_reclaimed_list(storage, found.manifest_id, landed).await?,
        };
    if published {
        warn!(
            manifest_id = landed.0,
            %error,
            "pointer write reported an error but landed and was built on; the commit stands"
        );
        return Ok(());
    }
    Err(error)
}

#[cfg(test)]
mod tests {
    use std::{
        cmp::Reverse,
        env::var_os,
        fs::{read, read_dir, read_to_string, remove_file},
        hint::black_box,
        mem::size_of,
        path::{Path, PathBuf},
        slice::from_ref,
        sync::Arc,
        time::Instant,
    };

    use arrow_array::{
        Array, Date32Array, Date64Array, Float64Array, Int64Array, Time64MicrosecondArray,
        TimestampMicrosecondArray,
    };
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use dashmap::DashMap;
    use datafusion::scalar::ScalarValue;
    use tempfile::TempDir;
    use tokio::{
        runtime::{Builder, Runtime},
        select,
        sync::OnceCell,
    };

    use super::{section_gate::Gate, *};
    use crate::{
        IndexSpec, connect,
        runtime_metrics::{io::UsageMeter, rss::purge_allocator},
        storage::LocalFsStorageProvider,
        superfile::{builder::FtsConfig, vector::distance::distance},
        supertable::{
            Supertable,
            manifest::{
                commit::{PartWriteResult, write_manifest_part, write_part_bytes},
                list::{CellRoutingParams, Manifest, PartitionStrategy},
                rollups::MANIFEST_ROLLUPS_DIR,
                summaries::{
                    MANIFEST_SUMMARIES_DIR, SummaryRow,
                    test_support::{budgeted_cache, sectioned_through},
                },
            },
            reader_cache::disk::HeapBudget,
            schema::LegacyNames,
        },
        test_helpers::{
            build_title_batch, default_supertable_options, default_tokenizer,
            fault_storage::{FaultOp, FaultStorage},
            fid,
        },
    };

    /// Deterministic synthetic fp32 centroids for cluster-scoring tests.
    fn synth_clusters(n_cent: u32, dim: u32, seed: u64) -> (ClusterCentroids, Vec<f32>) {
        let (nc, d) = (n_cent as usize, dim as usize);
        let mut centroids = vec![0f32; nc * d];
        for c in 0..nc {
            for j in 0..d {
                let v = ((seed + (c * d + j) as u64 * 2_654_435_761) % 1000) as f32 / 250.0 - 2.0
                    + c as f32 * 0.1;
                centroids[c * d + j] = v;
            }
        }
        let counts: Vec<u32> = (0..nc).map(|c| if c == nc / 2 { 0 } else { 10 }).collect();
        let cc = ClusterCentroids::from_fp32(n_cent, dim, &centroids, counts);
        (cc, centroids)
    }

    /// The one-pass bounds are the byte-order bounds, through every case
    /// the eight-byte keys could get wrong: shorter prefixes, values padded
    /// with NUL bytes, ties broken past the eighth byte, and every slice of
    /// the column (so each value is in turn the first one seen).
    #[test]
    fn string_min_max_matches_byte_order_bounds() {
        let values: Vec<Option<&str>> = vec![
            Some("en"),
            None,
            Some("de"),
            Some(""),
            Some("a"),
            Some("a\0"),
            Some("a\0\0"),
            Some("abcdefgh"),
            Some("abcdefghi"),
            Some("abcdefgh\0"),
            Some("abcdefghij"),
            Some("abcdefgha"),
            Some("zzzzzzzzzzzz"),
            Some("zzzzzzzzzzzy"),
            Some("Ä"),
            Some("é"),
            Some("en"),
            Some("abcdefghi"),
        ];
        let utf8 = StringArray::from(values.clone());
        let large = LargeStringArray::from(values.clone());
        for start in 0..values.len() {
            for len in 0..=values.len() - start {
                let slice = utf8.slice(start, len);
                assert_eq!(
                    string_min_max(&slice),
                    (agg::min_string(&slice), agg::max_string(&slice)),
                    "utf8 slice {start}+{len}"
                );
                let slice = large.slice(start, len);
                assert_eq!(
                    string_min_max(&slice),
                    (agg::min_string(&slice), agg::max_string(&slice)),
                    "large utf8 slice {start}+{len}"
                );
            }
        }
        let nulls = StringArray::from(vec![None::<&str>, None]);
        assert_eq!(string_min_max(&nulls), (None, None));
    }

    #[test]
    fn min_max_stats_record_and_fold_all_null_columns() {
        let arr = |vals: Vec<Option<i64>>| Arc::new(Int64Array::from(vals)) as ArrayRef;
        let scalar = |a: &ArrayRef| ScalarValue::try_from_array(a, 0).expect("decode");

        // All-null column still yields a stat, with null min/max (so the
        // null count is recorded and `IS [NOT] NULL` can prune on it).
        let (mn, mx) = column_min_max(&arr(vec![None, None])).expect("all-null stat");
        assert!(mn.is_null(0) && mx.is_null(0));

        // Populated column → real min/max, nulls ignored.
        let (mn, mx) = column_min_max(&arr(vec![Some(5), Some(2), None])).expect("stat");
        assert_eq!(scalar(&mn), ScalarValue::Int64(Some(2)));
        assert_eq!(scalar(&mx), ScalarValue::Int64(Some(5)));

        // Fold: a real bound wins over a null bound; both-null stays null.
        let null1 = arr(vec![None]);
        let (mn, mx) =
            merge_min_max_arrays(&null1, &arr(vec![Some(2)]), &null1, &arr(vec![Some(9)]))
                .expect("merge real over null");
        assert_eq!(scalar(&mn), ScalarValue::Int64(Some(2)));
        assert_eq!(scalar(&mx), ScalarValue::Int64(Some(9)));
        let (mn, mx) = merge_min_max_arrays(&null1, &null1, &null1, &null1).expect("merge null");
        assert!(mn.is_null(0) && mx.is_null(0));
    }

    /// Float bounds merge in total order, as Arrow's min and max of both
    /// sides' values would: a negative NaN is the smaller min and a positive
    /// NaN the larger max whichever side holds it, and a positive NaN min
    /// (every value a NaN) yields to a number, for both float widths.
    #[test]
    fn merge_min_max_keeps_a_nan_bound_from_either_side() {
        macro_rules! nan_case {
            ($arr:ty, $t:ty) => {{
                let one = |v: $t| Arc::new(<$arr>::from(vec![v])) as ArrayRef;
                let value =
                    |a: &ArrayRef| a.as_any().downcast_ref::<$arr>().expect("float").value(0);
                let numbers = (one(-1.0), one(1.0));
                let with_nans = (one(-<$t>::NAN), one(<$t>::NAN));
                let all_nan = (one(<$t>::NAN), one(<$t>::NAN));
                for (first, second) in [(&with_nans, &numbers), (&numbers, &with_nans)] {
                    let (min, max) = merge_min_max_arrays(&first.0, &second.0, &first.1, &second.1)
                        .expect("merge");
                    let (min, max) = (value(&min), value(&max));
                    assert!(min.is_nan() && min.is_sign_negative(), "{min}");
                    assert!(max.is_nan() && max.is_sign_positive(), "{max}");
                }
                for (first, second) in [(&all_nan, &numbers), (&numbers, &all_nan)] {
                    let (min, max) = merge_min_max_arrays(&first.0, &second.0, &first.1, &second.1)
                        .expect("merge");
                    let (min, max) = (value(&min), value(&max));
                    assert_eq!(min, -1.0);
                    assert!(max.is_nan() && max.is_sign_positive(), "{max}");
                }
            }};
        }
        nan_case!(Float64Array, f64);
        nan_case!(Float32Array, f32);
    }

    #[test]
    fn min_max_stats_cover_temporal_columns() {
        let scalar = |a: &ArrayRef| ScalarValue::try_from_array(a, 0).expect("decode");

        // Date32 (the ClickBench `EventDate` case that used to carry no stat):
        // numeric-backed, so min/max record and fold like an integer.
        let d: ArrayRef = Arc::new(Date32Array::from(vec![Some(20100), Some(19000), None]));
        let (mn, mx) = column_min_max(&d).expect("date stat");
        assert_eq!(scalar(&mn), ScalarValue::Date32(Some(19000)));
        assert_eq!(scalar(&mx), ScalarValue::Date32(Some(20100)));

        // Two superfiles' date bounds fold to the outer extremes.
        let lo: ArrayRef = Arc::new(Date32Array::from(vec![Some(19000)]));
        let hi: ArrayRef = Arc::new(Date32Array::from(vec![Some(20100)]));
        let olo: ArrayRef = Arc::new(Date32Array::from(vec![Some(18000)]));
        let ohi: ArrayRef = Arc::new(Date32Array::from(vec![Some(21000)]));
        let (mn, mx) = merge_min_max_arrays(&lo, &olo, &hi, &ohi).expect("date merge");
        assert_eq!(scalar(&mn), ScalarValue::Date32(Some(18000)));
        assert_eq!(scalar(&mx), ScalarValue::Date32(Some(21000)));

        // Timestamp keeps its timezone through both build and merge. A
        // naive-vs-zoned mismatch would fail the merge and silently drop the
        // stat, so assert the type survives, not just the value.
        let tz = "+05:30";
        let ts: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(200i64), Some(100)]).with_timezone(tz),
        );
        let zoned = DataType::Timestamp(TimeUnit::Microsecond, Some(tz.into()));
        let (mn, mx) = column_min_max(&ts).expect("ts stat");
        assert_eq!(mn.data_type(), &zoned);
        assert_eq!(
            scalar(&mn),
            ScalarValue::TimestampMicrosecond(Some(100), Some(tz.into()))
        );
        assert_eq!(
            scalar(&mx),
            ScalarValue::TimestampMicrosecond(Some(200), Some(tz.into()))
        );
        let (mmn, _mmx) = merge_min_max_arrays(&mn, &mn, &mx, &mx).expect("ts merge keeps tz");
        assert_eq!(mmn.data_type(), &zoned);

        // Date64 (ms-since-epoch) and Time64 ride the same `prim!` arm as
        // Date32; spot-check that each records and reconstructs to its type.
        let d64: ArrayRef = Arc::new(Date64Array::from(vec![Some(9i64), Some(2)]));
        assert_eq!(
            scalar(&column_min_max(&d64).expect("date64 stat").0),
            ScalarValue::Date64(Some(2))
        );
        let t64: ArrayRef = Arc::new(Time64MicrosecondArray::from(vec![Some(7i64), Some(3)]));
        assert_eq!(
            scalar(&column_min_max(&t64).expect("time64 stat").0),
            ScalarValue::Time64Microsecond(Some(3))
        );
    }

    /// Every supported column type must fold through `merge_min_max_arrays`
    /// keeping the smaller `min` and the larger `max`, and the merged bound
    /// must reconstruct to the column's own scalar type. A missing arm (or a
    /// type drift on reconstruction) fails the downcast and silently drops the
    /// stat, regressing the range prune for that type — so assert both the
    /// value fold and the reconstructed `ScalarValue` for each.
    #[test]
    fn merge_min_max_folds_every_supported_column_type() {
        let scalar = |a: &ArrayRef| ScalarValue::try_from_array(a, 0).expect("decode");
        // min-pair = (hi, lo) ⇒ lo survives; max-pair = (lo, hi) ⇒ hi survives.
        let fold =
            |lo: ArrayRef, hi: ArrayRef| merge_min_max_arrays(&hi, &lo, &lo, &hi).expect("merge");

        macro_rules! prim_case {
            ($arr:ty, $sv:path, $lo:expr, $hi:expr) => {{
                let lo: ArrayRef = Arc::new(<$arr>::from(vec![Some($lo)]));
                let hi: ArrayRef = Arc::new(<$arr>::from(vec![Some($hi)]));
                let (mn, mx) = fold(lo, hi);
                assert_eq!(
                    scalar(&mn),
                    $sv(Some($lo)),
                    concat!(stringify!($arr), " min")
                );
                assert_eq!(
                    scalar(&mx),
                    $sv(Some($hi)),
                    concat!(stringify!($arr), " max")
                );
            }};
        }

        prim_case!(UInt8Array, ScalarValue::UInt8, 1u8, 9u8);
        prim_case!(UInt16Array, ScalarValue::UInt16, 1u16, 9u16);
        prim_case!(UInt32Array, ScalarValue::UInt32, 1u32, 9u32);
        prim_case!(UInt64Array, ScalarValue::UInt64, 1u64, 9u64);
        prim_case!(Int8Array, ScalarValue::Int8, -3i8, 4i8);
        prim_case!(Int16Array, ScalarValue::Int16, -3i16, 4i16);
        prim_case!(Int32Array, ScalarValue::Int32, -3i32, 4i32);
        prim_case!(Float32Array, ScalarValue::Float32, -1.5f32, 2.5f32);
        prim_case!(Float64Array, ScalarValue::Float64, -1.5f64, 2.5f64);
        prim_case!(Date64Array, ScalarValue::Date64, 2i64, 9i64);
        prim_case!(Time32SecondArray, ScalarValue::Time32Second, 2i32, 9i32);
        prim_case!(
            Time32MillisecondArray,
            ScalarValue::Time32Millisecond,
            2i32,
            9i32
        );
        prim_case!(
            Time64NanosecondArray,
            ScalarValue::Time64Nanosecond,
            2i64,
            9i64
        );

        // `false < true`: min folds like AND, max like OR.
        let (mn, mx) = fold(
            Arc::new(BooleanArray::from(vec![Some(false)])),
            Arc::new(BooleanArray::from(vec![Some(true)])),
        );
        assert_eq!(scalar(&mn), ScalarValue::Boolean(Some(false)), "bool min");
        assert_eq!(scalar(&mx), ScalarValue::Boolean(Some(true)), "bool max");

        // Utf8 / LargeUtf8 fold lexicographically.
        let (mn, mx) = fold(
            Arc::new(StringArray::from(vec![Some("apple")])),
            Arc::new(StringArray::from(vec![Some("pear")])),
        );
        assert_eq!(
            scalar(&mn),
            ScalarValue::Utf8(Some("apple".into())),
            "utf8 min"
        );
        assert_eq!(
            scalar(&mx),
            ScalarValue::Utf8(Some("pear".into())),
            "utf8 max"
        );
        let (mn, mx) = fold(
            Arc::new(LargeStringArray::from(vec![Some("apple")])),
            Arc::new(LargeStringArray::from(vec![Some("pear")])),
        );
        assert_eq!(
            scalar(&mn),
            ScalarValue::LargeUtf8(Some("apple".into())),
            "largeutf8 min"
        );
        assert_eq!(
            scalar(&mx),
            ScalarValue::LargeUtf8(Some("pear".into())),
            "largeutf8 max"
        );

        // Decimal128 keeps precision/scale through the fold.
        let dec = |v: i128| -> ArrayRef {
            Arc::new(
                Decimal128Array::from(vec![Some(v)])
                    .with_precision_and_scale(10, 2)
                    .expect("decimal"),
            )
        };
        let (mn, mx) = fold(dec(125), dec(999));
        assert_eq!(
            scalar(&mn),
            ScalarValue::Decimal128(Some(125), 10, 2),
            "dec min"
        );
        assert_eq!(
            scalar(&mx),
            ScalarValue::Decimal128(Some(999), 10, 2),
            "dec max"
        );

        // Timestamp arms other than the Microsecond one covered above; a
        // naive (tz-less) timestamp must fold and reconstruct with `None` tz.
        let (mn, mx) = fold(
            Arc::new(TimestampSecondArray::from(vec![Some(100i64)])),
            Arc::new(TimestampSecondArray::from(vec![Some(200i64)])),
        );
        assert_eq!(
            scalar(&mn),
            ScalarValue::TimestampSecond(Some(100), None),
            "ts-sec min"
        );
        assert_eq!(
            scalar(&mx),
            ScalarValue::TimestampSecond(Some(200), None),
            "ts-sec max"
        );
        let (mn, _mx) = fold(
            Arc::new(TimestampNanosecondArray::from(vec![Some(100i64)])),
            Arc::new(TimestampNanosecondArray::from(vec![Some(200i64)])),
        );
        assert_eq!(
            scalar(&mn),
            ScalarValue::TimestampNanosecond(Some(100), None),
            "ts-nano min"
        );
    }

    /// Cloning a warm [`ClusterCentroids`] must keep the transposed cache so a
    /// subsequent scan does not pay the scalar transpose rebuild.
    #[test]
    fn clone_preserves_warm_transposed_cache() {
        let (cc, _) = synth_clusters(32, 128, 3);
        let warm = cc.transposed().as_ptr();
        assert!(cc.transposed.get().is_some());
        let cloned = cc.clone();
        assert!(
            cloned.transposed.get().is_some(),
            "clone must carry a warm transposed cache"
        );
        // Same bytes, distinct allocation (Vec clone) — pointer differs, length matches.
        assert_eq!(cloned.transposed().len(), cc.transposed().len());
        assert_ne!(
            cloned.transposed().as_ptr(),
            warm,
            "clone owns its own cache buffer"
        );
        let mut mutated = cc.clone();
        mutated.centroids[0] += 1.0;
        mutated.invalidate_transposed();
        assert!(mutated.transposed.get().is_none());
        let _ = mutated.transposed(); // rebuild
        assert!(mutated.transposed.get().is_some());
    }

    /// `from_storage_path` recovers a URI from a superfile object key and only
    /// from one: every other key shape a storage listing can yield (manifest
    /// parts, tombstone sidecars, in-flight tmps, foreign files) falls through,
    /// so GC can feed it every candidate it deletes.
    #[test]
    fn from_storage_path_parses_only_superfile_keys() {
        let uri = SuperfileUri::new_v4();
        assert_eq!(
            SuperfileUri::from_storage_path(&uri.storage_path()),
            Some(uri),
            "round-trips its own storage_path"
        );

        for key in [
            "manifests/manifest-42.json",
            "manifest-parts/ab12cd.part",
            "superfiles/seg-not-a-uuid.tombstones",
            &format!("superfiles/seg-{}.tombstones", uri.0), // valid uuid, sidecar dir
            &format!("data/seg-{}.sf.parquet.tmp", uri.0),
            &format!("seg-{}.sf.parquet", uri.0), // missing data/ prefix
            "data/seg-not-a-uuid.sf.parquet",
            "",
        ] {
            assert_eq!(
                SuperfileUri::from_storage_path(key),
                None,
                "must not parse: {key}"
            );
        }
    }

    /// A source-named key parses back to its uri by the uuid's fixed width,
    /// whatever the stem holds — and only when the separator is where the
    /// grammar puts it. A stem of `seg` is the unnamed shape exactly, and
    /// parses the same way.
    #[test]
    fn from_storage_path_parses_a_source_named_key() {
        let uri = SuperfileUri::new_v4();
        for stem in ["customers", "shard_00", "a", "seg", "x_2024_q1_final"] {
            let key = format!("data/{stem}-{}.sf.parquet", uri.0);
            assert_eq!(
                SuperfileUri::from_storage_path(&key),
                Some(uri),
                "named key parses: {key}"
            );
        }
        let text = uri.0.to_string();
        for key in [
            format!("data/customers{text}.sf.parquet"), // no separator
            format!("data/customers-{}.sf.parquet", &text[1..]), // uuid one char short
            format!("data/customers-{text}x.sf.parquet"), // uuid not at the end
            format!("data/customers-{text}.sf.parquet.tmp"), // in-flight tmp
            // A key nested under `data/`. Superfiles sit directly in `data/`,
            // and reading the uuid off the tail of a `<stem>-<uuid>` body
            // accepts any stem - so without the segment guard these parse as
            // live superfiles, and gc's keep-set and the cache sweep both
            // decide what to delete from this function.
            format!("data/nested/customers-{text}.sf.parquet"),
            format!("data/a/b/seg-{text}.sf.parquet"),
        ] {
            assert_eq!(
                SuperfileUri::from_storage_path(&key),
                None,
                "must not parse: {key}"
            );
        }
    }

    /// The stem is a key-safe label: lowercase `[a-z0-9]` with every other
    /// run folded to one `_`, trimmed, capped, and `None` when nothing
    /// survives — so it can never nest a key or carry the separator.
    #[test]
    fn superfile_stem_makes_a_key_safe_label() {
        assert_eq!(superfile_stem("customers"), Some("customers".into()));
        assert_eq!(
            superfile_stem("Customers 2024/Q1 (final).parquet"),
            Some("customers_2024_q1_final_parquet".into())
        );
        assert_eq!(superfile_stem("../../evil"), Some("evil".into()));
        assert_eq!(superfile_stem("Größe"), Some("gr_e".into()));
        assert_eq!(superfile_stem("shard-00"), Some("shard_00".into()));
        for empty in ["", "   ", "...", "-_-", "!!!"] {
            assert_eq!(superfile_stem(empty), None, "nothing survives {empty:?}");
        }
        let long = "a".repeat(MAX_STEM_CHARS * 3);
        let stem = superfile_stem(&long).expect("a long plain name still has a stem");
        assert_eq!(stem.len(), MAX_STEM_CHARS);
        // A cut that lands on a gap must not leave the separator dangling.
        let gappy = format!(
            "{}!{}",
            "b".repeat(MAX_STEM_CHARS - 1),
            "c".repeat(MAX_STEM_CHARS)
        );
        let stem = superfile_stem(&gappy).expect("stem");
        assert!(!stem.ends_with('_'), "trimmed after the cap: {stem}");
        // Deterministic: the same name always yields the same stem.
        assert_eq!(superfile_stem("Same Name"), superfile_stem("Same Name"));
    }

    /// An entry's object key carries its stem; without one it is the uri's
    /// unnamed key. Both round-trip through `from_storage_path` to the same
    /// uri, which is what lets GC evict either shape's cache copy.
    #[test]
    fn superfile_entry_storage_path_carries_the_stem() {
        let uri = SuperfileUri::new_v4();
        let unnamed = SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: Uuid::new_v4(),
            uri,
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        };
        assert_eq!(unnamed.storage_path(), uri.storage_path());

        let named = SuperfileEntry {
            physical_schema: None,
            stem: Some("customers".into()),
            ..unnamed.clone()
        };
        assert_eq!(
            named.storage_path(),
            format!("data/customers-{}.sf.parquet", uri.0)
        );
        assert_ne!(named.storage_path(), unnamed.storage_path());
        assert_eq!(
            SuperfileUri::from_storage_path(&named.storage_path()),
            Some(uri)
        );
        assert_eq!(
            SuperfileUri::from_storage_path(&unnamed.storage_path()),
            Some(uri)
        );
        // The cache name never learns about the stem.
        assert_eq!(named.uri.cache_filename(), unnamed.uri.cache_filename());
    }

    /// The 1-bit admit estimate must prefer the instance holding the
    /// query's true nearest centroid on separated fixtures, for every
    /// metric — the property the exact-rescore cell shortlist rides on.
    #[test]
    fn admit_estimate_prefers_matching_centroid_instance() {
        const DIM: usize = 128;
        const ROT_SEED: u64 = 7;
        // Two single-centroid instances on different axes.
        let mut near = vec![0.0f32; DIM];
        near[0] = 1.0;
        let mut far = vec![0.0f32; DIM];
        far[5] = 1.0;
        let a = ClusterCentroids::from_fp32(1, DIM as u32, &near, vec![1]);
        let b = ClusterCentroids::from_fp32(1, DIM as u32, &far, vec![1]);
        // Query beside `near`, small off-axis noise.
        let mut query = near.clone();
        query[1] = 0.05;
        let admit = RabitqAdmitQuery::new(DIM, ROT_SEED, &query);
        for metric in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
            let ea = a
                .estimate_min_admit_score(metric, &admit)
                .expect("a populated");
            let eb = b
                .estimate_min_admit_score(metric, &admit)
                .expect("b populated");
            assert!(
                ea < eb,
                "{metric:?}: matching instance must rank first ({ea} vs {eb})"
            );
        }
        // Count-0 clusters are skipped: an unpopulated instance has no
        // estimate to contribute.
        let unpopulated = ClusterCentroids::from_fp32(1, DIM as u32, &near, vec![0]);
        assert!(
            unpopulated
                .estimate_min_admit_score(Metric::Cosine, &admit)
                .is_none()
        );
        // Clone carries the warm admit-code slab.
        let cloned = a.clone();
        assert!(cloned.admit_codes.get().is_some());
    }

    /// Stripping keeps `counts`/`n_cent`/`dim` and the pre-built admit
    /// slab, drops the fp32 vectors, and stays idempotent; estimates keep
    /// serving from the slab afterward.
    #[test]
    fn strip_centroids_keeps_slab_and_counts() {
        const DIM: usize = 64;
        const ROT_SEED: u64 = 7;
        let mut flat = vec![0.0f32; 2 * DIM];
        flat[0] = 1.0;
        flat[DIM + 5] = 1.0;
        let mut cc = ClusterCentroids::from_fp32(2, DIM as u32, &flat, vec![3, 4]);
        let rotation = RandomRotation::new(DIM, ROT_SEED);
        let quant = BitQuantizer::new(DIM);
        cc.strip_centroids_after_slab(&rotation, &quant, ROT_SEED);
        assert!(!cc.vectors_resident());
        assert_eq!(cc.n_cent, 2);
        assert_eq!(cc.counts, vec![3, 4]);
        assert!(cc.centroids.is_empty());
        let mut query = vec![0.0f32; DIM];
        query[0] = 1.0;
        let admit = RabitqAdmitQuery::new(DIM, ROT_SEED, &query);
        assert!(
            cc.estimate_min_admit_score(Metric::Cosine, &admit)
                .is_some(),
            "estimates must keep serving from the pre-built slab"
        );
        // Idempotent (a reload may strip already-stripped clones).
        cc.strip_centroids_after_slab(&rotation, &quant, ROT_SEED);
        assert!(!cc.vectors_resident());
        // Clone carries the stripped state + slab.
        let cloned = cc.clone();
        assert!(!cloned.vectors_resident());
        assert!(cloned.admit_codes.get().is_some());
    }

    /// Exact scans on a stripped summary must fail loudly — the caller is
    /// required to route through the superfile centroid regions instead.
    #[test]
    #[should_panic(expected = "fp32 centroids were dropped")]
    fn transposed_on_stripped_summary_panics() {
        const DIM: usize = 64;
        const ROT_SEED: u64 = 7;
        let mut flat = vec![0.0f32; DIM];
        flat[0] = 1.0;
        let mut cc = ClusterCentroids::from_fp32(1, DIM as u32, &flat, vec![1]);
        cc.strip_centroids_after_slab(
            &RandomRotation::new(DIM, ROT_SEED),
            &BitQuantizer::new(DIM),
            ROT_SEED,
        );
        let _ = cc.transposed();
    }

    /// `score_clusters_into` must match [`distance`] on the fp32 centroid slice.
    #[test]
    fn score_clusters_into_matches_centroid_distance() {
        let (n_cent, dim) = (17u32, 96u32);
        let (cc, centroids) = synth_clusters(n_cent, dim, 7);
        let query: Vec<f32> = (0..dim)
            .map(|j| ((j as u64 * 40_503 + 11) % 997) as f32 / 500.0 - 1.0)
            .collect();

        for metric in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
            let mut scored: Vec<(u32, f32)> = Vec::new();
            cc.score_clusters_into(metric, &query, |c, s| {
                scored.push((c, s));
            });

            let mut reference: Vec<(u32, f32)> = Vec::new();
            for c in 0..n_cent as usize {
                if cc.counts[c] == 0 {
                    continue;
                }
                let d = distance(metric, &query, cc.centroid(c));
                // Single-cluster probe must equal the direct distance.
                assert_eq!(
                    cc.score_one(metric, c, &query),
                    d,
                    "{metric:?}: score_one c{c}"
                );
                reference.push((c as u32, d));
            }

            assert_eq!(
                scored.len(),
                reference.len(),
                "{metric:?}: cluster sets differ (count-0 skip)"
            );
            for ((sc, ss), (rc, rs)) in scored.iter().zip(&reference) {
                assert_eq!(sc, rc, "{metric:?}: cluster order");
                assert!(
                    (ss - rs).abs() <= 1e-5 * (1.0 + rs.abs()),
                    "{metric:?} cluster {sc}: {ss} vs {rs}"
                );
            }
        }

        // fp32 storage is lossless: to_fp32 returns the input centroids verbatim.
        let roundtrip = cc.to_fp32();
        for (i, (&got, &want)) in roundtrip.iter().zip(centroids.iter()).enumerate() {
            assert_eq!(got, want, "roundtrip[{i}]: {got} vs {want}");
        }
    }

    /// Microbench: Sq8+ε dequant + distance cluster scoring at supertable scale.
    #[test]
    #[ignore = "perf microbench, not a correctness gate"]
    fn score_clusters_microbench() {
        let (n_cent, dim) = (4096u32, 384u32);
        let iters = 50usize;
        let (cc, _) = synth_clusters(n_cent, dim, 99);
        let query: Vec<f32> = (0..dim).map(|j| (j as f32).sin()).collect();

        for metric in [Metric::Cosine, Metric::L2Sq] {
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut acc = 0f32;
                cc.score_clusters_into(metric, &query, |_, s| acc += s);
                black_box(acc);
            }
            let us = t0.elapsed().as_micros() as f64 / iters as f64;
            println!("score_clusters {metric:?}: {us:.0} µs/query");
        }
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]))
    }

    fn opts() -> Arc<SupertableOptions> {
        let _tk = default_tokenizer();
        Arc::new(
            SupertableOptions::new(schema(), vec![FtsConfig::new("title")], vec![])
                .expect("valid options"),
        )
    }

    fn seg_entry(uuid: Uuid, n_docs: u64) -> Arc<SuperfileEntry> {
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: uuid,
            uri: SuperfileUri(uuid),
            n_docs,
            id_min: 0,
            id_max: n_docs.saturating_sub(1) as i128,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    #[test]
    fn empty_manifest_starts_at_zero() {
        let m = ManifestSnapshot::empty(opts());
        assert_eq!(m.manifest_id, 0);
        assert_eq!(m.superfiles.len(), 0);
        assert_eq!(m.n_docs_total(), 0);
    }

    #[test]
    fn with_appended_increments_manifest_id_and_extends_superfiles() {
        let m0 = ManifestSnapshot::empty(opts());
        let entry = seg_entry(Uuid::new_v4(), 100);
        let m1 = m0.with_appended(vec![entry.clone()]);
        assert_eq!(m1.manifest_id, 1);
        assert_eq!(m1.superfiles.len(), 1);
        assert_eq!(m1.n_docs_total(), 100);
        // Original m0 unchanged — the immutability invariant.
        assert_eq!(m0.manifest_id, 0);
        assert_eq!(m0.superfiles.len(), 0);
        assert_eq!(m0.n_docs_total(), 0);
    }

    #[tokio::test]
    async fn update_refuses_a_superfile_already_listed() {
        // `update` refuses to list a superfile twice and names it; a fresh
        // entry still commits.
        let listed = seg_entry(Uuid::new_v4(), 10);
        let fresh = seg_entry(Uuid::new_v4(), 20);
        let m = ManifestSnapshot::empty(opts()).with_appended(vec![Arc::clone(&listed)]);
        match m.update(from_ref(&listed), &[]).await {
            Err(ManifestError::SuperfileAlreadyListed { superfile_id }) => {
                assert_eq!(superfile_id, listed.superfile_id);
            }
            Err(other) => panic!("expected SuperfileAlreadyListed, got {other:?}"),
            Ok(_) => panic!("a superfile was listed twice"),
        }
        let (after, _parts) = m.update(from_ref(&fresh), &[]).await.expect("fresh entry");
        assert_eq!(after.superfiles.len(), 2);
    }

    #[test]
    fn with_appended_chains_to_higher_manifest_ids() {
        let m0 = ManifestSnapshot::empty(opts());
        let m1 = m0.with_appended(vec![seg_entry(Uuid::new_v4(), 50)]);
        let m2 = m1.with_appended(vec![seg_entry(Uuid::new_v4(), 75)]);
        assert_eq!(m0.manifest_id, 0);
        assert_eq!(m1.manifest_id, 1);
        assert_eq!(m2.manifest_id, 2);
        assert_eq!(m0.superfiles.len(), 0);
        assert_eq!(m1.superfiles.len(), 1);
        assert_eq!(m2.superfiles.len(), 2);
        assert_eq!(m2.n_docs_total(), 50 + 75);
    }

    #[test]
    fn with_appended_shares_old_superfiles_via_arc() {
        // The new manifest's superfiles[0] should be the SAME Arc as
        // the original's superfiles[0] — copy-on-write doesn't
        // re-allocate per-superfile. (Verified by Arc::ptr_eq.)
        let entry = seg_entry(Uuid::new_v4(), 1);
        let m0 = ManifestSnapshot::empty(opts()).with_appended(vec![entry.clone()]);
        let m1 = m0.with_appended(vec![seg_entry(Uuid::new_v4(), 2)]);
        assert!(Arc::ptr_eq(&m0.superfiles[0], &m1.superfiles[0]));
    }

    #[test]
    fn with_appended_empty_input_still_bumps_manifest_id() {
        // Edge case: with_appended(vec![]) is a no-op for superfiles
        // but should still produce a new manifest_id. (Whether this
        // is a "should" decision or "ok behavior" is fine here —
        // the writer won't call it with empty input in practice;
        // the test pins the current behavior.)
        let m0 = ManifestSnapshot::empty(opts());
        let m1 = m0.with_appended(vec![]);
        assert_eq!(m1.manifest_id, 1);
        assert_eq!(m1.superfiles.len(), 0);
    }

    #[test]
    fn new_from_superfiles_builds_manifest_at_id_one_with_entries() {
        // `new_from_superfiles` is `empty(opts).with_appended(...)`:
        // one append hop off the empty manifest, so manifest_id lands
        // at 1 and the manifest carries exactly the entries handed in.
        let a = seg_entry(Uuid::new_v4(), 10);
        let b = seg_entry(Uuid::new_v4(), 20);
        let m = ManifestSnapshot::new_from_superfiles(opts(), vec![a.clone(), b.clone()]);
        assert_eq!(m.manifest_id, 1);
        assert_eq!(m.superfiles.len(), 2);
        assert_eq!(m.n_docs_total(), 30);
        // Copy-on-write shares the passed-in Arcs rather than
        // re-allocating per-superfile.
        assert!(Arc::ptr_eq(&m.superfiles[0], &a));
        assert!(Arc::ptr_eq(&m.superfiles[1], &b));
        // No storage attached, so it's an in-process-only manifest
        // (no Manifest / loader).
        assert!(m.is_in_process_only());
    }

    #[test]
    fn new_from_superfiles_with_empty_input_is_empty_at_id_one() {
        // Mirrors `with_appended(vec![])`: no superfiles, but the
        // single append hop still advances manifest_id to 1.
        let m = ManifestSnapshot::new_from_superfiles(opts(), vec![]);
        assert_eq!(m.manifest_id, 1);
        assert_eq!(m.superfiles.len(), 0);
        assert_eq!(m.n_docs_total(), 0);
    }

    #[test]
    fn get_next_manifest_id_is_current_plus_one() {
        let m0 = ManifestSnapshot::empty(opts());
        assert_eq!(m0.get_manifest_id(), 0);
        assert_eq!(m0.get_next_manifest_id(), 1);

        let m1 = m0.with_appended(vec![seg_entry(Uuid::new_v4(), 1)]);
        assert_eq!(m1.get_manifest_id(), 1);
        assert_eq!(m1.get_next_manifest_id(), 2);
    }

    #[test]
    fn get_next_manifest_id_is_a_pure_read() {
        // Querying the successor id is side-effect-free: the
        // manifest's own id is untouched and repeat calls are stable.
        let m = ManifestSnapshot::empty(opts());
        let _ = m.get_next_manifest_id();
        assert_eq!(m.get_manifest_id(), 0, "current id unchanged");
        assert_eq!(m.get_next_manifest_id(), m.get_next_manifest_id());
    }

    #[test]
    fn with_next_manifest_id_floor_skips_orphaned_ids() {
        // The floor stamp is the OCC retry loop's escape from a
        // crash-orphaned manifest list: the base's own id is unchanged
        // (the pointer-etag fence still validates), but every successor
        // derives past the occupied id.
        let m1 = ManifestSnapshot::empty(opts()).with_appended(vec![seg_entry(Uuid::new_v4(), 1)]);
        assert_eq!(m1.get_next_manifest_id(), 2);

        let floored = m1.with_next_manifest_id_floor(3);
        assert_eq!(floored.get_manifest_id(), 1, "base id unchanged");
        assert_eq!(floored.get_next_manifest_id(), 3, "successor skips id 2");

        let m3 = floored.with_appended(vec![seg_entry(Uuid::new_v4(), 1)]);
        assert_eq!(m3.get_manifest_id(), 3);
        assert_eq!(
            m3.get_next_manifest_id(),
            4,
            "an inert floor never skips again once passed"
        );
    }

    #[test]
    fn with_next_manifest_id_floor_is_monotonic_and_inert_below_next() {
        // Stamping a lower floor never lowers an existing one, and a
        // floor at or below the natural successor id changes nothing.
        let m1 = ManifestSnapshot::empty(opts()).with_appended(vec![seg_entry(Uuid::new_v4(), 1)]);
        let floored = m1
            .with_next_manifest_id_floor(5)
            .with_next_manifest_id_floor(3);
        assert_eq!(floored.get_next_manifest_id(), 5, "floor is monotonic");
        assert_eq!(
            m1.with_next_manifest_id_floor(2).get_next_manifest_id(),
            2,
            "floor at the natural successor is inert"
        );
    }

    #[test]
    fn superfile_uri_is_distinct_per_call() {
        let a = SuperfileUri::new_v4();
        let b = SuperfileUri::new_v4();
        assert_ne!(a, b);
    }

    // ============================================================
    // In-memory `ManifestSnapshot` with lazy-load parts — content-hash-
    // verified per-part fetch through an injected
    // `StorageProvider`, OnceCell coalescing on cold cells,
    // typed errors for missing loader / missing part / hash
    // mismatch.
    // ============================================================

    mod lazy_load {
        use std::{
            collections::HashMap,
            error::Error,
            ops::Range,
            slice::from_ref,
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering},
            },
            time::{Duration, SystemTime},
        };

        use arrow_schema::{DataType, Field, Schema};
        use async_trait::async_trait;
        use bytes::Bytes;
        use dashmap::DashMap;
        use tokio::{
            spawn,
            task::yield_now,
            time::{sleep, timeout},
        };
        use uuid::Uuid;

        use super::super::*;
        use crate::{
            storage::{ObjectMeta, StorageError, StorageProvider},
            supertable::{
                SupertableOptions,
                manifest::{
                    list::{FORMAT_VERSION as LIST_FORMAT_VERSION, Manifest, PartitionStrategy},
                    part::{self as part_mod, ContentHash, ManifestPart, PartId},
                },
            },
            test_helpers::slow_storage::SlowStorage,
        };

        /// How long the dropped-load test holds the part's read open, so the
        /// test can drop the caller while the load is in flight.
        const DROPPED_LOAD_READ_DELAY: Duration = Duration::from_millis(50);
        /// How long the test waits for that read to start.
        const DROPPED_LOAD_DEADLINE: Duration = Duration::from_secs(30);
        /// Poll cadence while it waits.
        const DROPPED_LOAD_POLL: Duration = Duration::from_millis(1);

        #[derive(Debug)]
        struct CountingMockStorage {
            objects: HashMap<String, Bytes>,
            get_calls: AtomicUsize,
            gets_in_flight: AtomicUsize,
            peak_gets_in_flight: AtomicUsize,
        }

        impl CountingMockStorage {
            fn new(objects: HashMap<String, Bytes>) -> Self {
                Self {
                    objects,
                    get_calls: AtomicUsize::new(0),
                    gets_in_flight: AtomicUsize::new(0),
                    peak_gets_in_flight: AtomicUsize::new(0),
                }
            }

            fn get_call_count(&self) -> usize {
                self.get_calls.load(Ordering::Acquire)
            }

            fn peak_gets_in_flight(&self) -> usize {
                self.peak_gets_in_flight.load(Ordering::Acquire)
            }
        }

        #[async_trait]
        impl StorageProvider for CountingMockStorage {
            async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
                match self.objects.get(uri) {
                    Some(b) => Ok(ObjectMeta {
                        size: b.len() as u64,
                        etag: Some("mock-etag".into()),
                        last_modified: SystemTime::UNIX_EPOCH,
                    }),
                    None => Err(StorageError::NotFound { uri: uri.into() }),
                }
            }

            async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
                self.get_calls.fetch_add(1, Ordering::AcqRel);
                let now = self.gets_in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                self.peak_gets_in_flight.fetch_max(now, Ordering::AcqRel);
                // Yield so concurrent gets overlap; otherwise each finishes
                // before the next is polled and the peak reads 1.
                yield_now().await;
                self.gets_in_flight.fetch_sub(1, Ordering::AcqRel);
                match self.objects.get(uri) {
                    Some(b) => Ok((
                        b.clone(),
                        ObjectMeta {
                            size: b.len() as u64,
                            etag: Some("mock-etag".into()),
                            last_modified: SystemTime::UNIX_EPOCH,
                        },
                    )),
                    None => Err(StorageError::NotFound { uri: uri.into() }),
                }
            }

            async fn get_range(
                &self,
                uri: &str,
                _range: Range<u64>,
            ) -> Result<Bytes, StorageError> {
                Err(permanent(uri, "get_range unimplemented for mock"))
            }

            async fn put_atomic(
                &self,
                uri: &str,
                _bytes: Bytes,
            ) -> Result<Option<String>, StorageError> {
                Err(permanent(uri, "put_atomic unimplemented for mock"))
            }

            async fn put_overwrite(&self, uri: &str, _bytes: Bytes) -> Result<(), StorageError> {
                Err(permanent(uri, "put_overwrite unimplemented for mock"))
            }

            async fn put_if_match(
                &self,
                uri: &str,
                _bytes: Bytes,
                _expected_etag: Option<&str>,
            ) -> Result<Option<String>, StorageError> {
                Err(permanent(uri, "put_if_match unimplemented for mock"))
            }

            async fn put_multipart(
                &self,
                uri: &str,
            ) -> Result<Box<dyn object_store::MultipartUpload>, StorageError> {
                Err(permanent(uri, "put_multipart unimplemented for mock"))
            }

            async fn delete(&self, _uri: &str) -> Result<(), StorageError> {
                Ok(())
            }
        }

        fn permanent(uri: &str, msg: &'static str) -> StorageError {
            let boxed: Box<dyn Error + Send + Sync> = msg.into();
            StorageError::Permanent {
                uri: uri.into(),
                source: boxed,
            }
        }

        fn make_test_part(seed: u8) -> ManifestPart {
            ManifestPart {
                format_version: part_mod::FORMAT_VERSION.into(),
                part_id: PartId(Uuid::from_bytes([seed; 16])),
                superfiles: vec![],
            }
        }

        fn encode_and_index(
            parts: &[ManifestPart],
        ) -> (HashMap<String, Bytes>, Vec<ManifestPartEntry>) {
            let mut objects = HashMap::new();
            let mut entries = Vec::new();
            for p in parts {
                let bytes = part_mod::encode(p);
                let hash = ContentHash::of(&bytes);
                let uri = format!("manifests/part-{}.avro.zst", hash.to_hex());
                let size_compressed = bytes.len() as u64;
                objects.insert(uri.clone(), Bytes::from(bytes));
                entries.push(ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: p.part_id,
                    uri,
                    n_superfiles: p.superfiles.len() as u64,
                    size_bytes_compressed: size_compressed,
                    size_bytes_uncompressed: size_compressed,
                    content_hash: hash,
                    routing: None,
                    id_range: (0, 0),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                });
            }
            (objects, entries)
        }

        fn fresh_list(entries: Vec<ManifestPartEntry>) -> Manifest {
            Manifest {
                drained_ranges: Default::default(),
                global_vector_index: None,
                tombstone_seqs: Default::default(),
                superseded_cells: Default::default(),
                split_checks: Default::default(),
                idempotency: Default::default(),
                format_version: LIST_FORMAT_VERSION.into(),
                manifest_id: 1,
                options_hash: ContentHash([0u8; 32]),
                schema: None,
                id_column: "doc_id".into(),
                commit_token: Uuid::nil(),
                parent_manifest_id: None,
                partition_strategy: PartitionStrategy::Hash {
                    column: "doc_id".into(),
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
                parts: entries,
            }
        }

        fn options_for_test() -> Arc<SupertableOptions> {
            let s = Arc::new(Schema::new(vec![Field::new(
                "title",
                DataType::LargeUtf8,
                false,
            )]));
            Arc::new(SupertableOptions::new(s, vec![], vec![]).expect("opts"))
        }

        fn build_manifest_with_loader(
            list: Manifest,
            storage: Arc<dyn StorageProvider>,
        ) -> ManifestSnapshot {
            let loader = Arc::new(ManifestPartLoader::new(Arc::clone(&storage), &list));
            ManifestSnapshot {
                superfile_list: SuperfileList::empty(options_for_test()),
                list: Some(list),
                parts: DashMap::new(),
                loader: Some(loader),
                stamped_partition_strategy: None,
                stamped_global_vector_index: None,
                stamped_drained_ranges: None,
                stamped_schema: None,
                derived_length_totals: Default::default(),
                inline_rollups_fit: Default::default(),
                let_go_members: Default::default(),
            }
        }

        #[test]
        fn split_checks_added_are_readable_and_replace_per_cell() {
            let storage = Arc::new(CountingMockStorage::new(HashMap::new()));
            let snapshot = build_manifest_with_loader(fresh_list(vec![]), storage);
            assert!(snapshot.get_split_checks().expect("list").is_empty());

            let mut additions = BTreeMap::new();
            additions.insert(
                5,
                list::CellSplitCheck {
                    fingerprint: 111,
                    version: 1,
                },
            );
            let with_five = snapshot.with_split_checks_added(&additions);
            assert_eq!(
                with_five.get_split_checks().expect("list").get(&5),
                Some(&list::CellSplitCheck {
                    fingerprint: 111,
                    version: 1,
                })
            );

            // A later verdict for the same cell replaces the earlier one.
            let mut replace = BTreeMap::new();
            replace.insert(
                5,
                list::CellSplitCheck {
                    fingerprint: 222,
                    version: 2,
                },
            );
            let replaced = with_five.with_split_checks_added(&replace);
            assert_eq!(
                replaced.get_split_checks().expect("list").get(&5),
                Some(&list::CellSplitCheck {
                    fingerprint: 222,
                    version: 2,
                })
            );
        }

        /// A snapshot load fans out over every part, and each one in flight
        /// holds its bytes, its decoded Avro tree and the entries built from
        /// them. Unbounded, the peak scales with the part count — tens of
        /// thousands on a table of small superfiles. Pin both halves of the
        /// contract: the cap is respected, and results still come back in the
        /// order the callers zip against.
        /// A commit inherits the decoded parts its new list still references.
        /// On an append-only table nothing is ever removed, so every part
        /// stays live and the decoded set grows with the table — each one
        /// holding its entries' inline open blobs. Carry forward only the
        /// tail the writer is about to touch; older parts must drop out of
        /// the resident map and still be readable on demand.
        #[tokio::test]
        async fn commit_carries_forward_only_a_bounded_tail_of_decoded_parts() {
            let n_parts = RESIDENT_PARTS_CARRIED_FORWARD * 3;
            let parts: Vec<ManifestPart> = (0..n_parts).map(|i| make_test_part(i as u8)).collect();
            let (objects, entries) = encode_and_index(&parts);
            let storage = Arc::new(CountingMockStorage::new(objects));
            let list = fresh_list(entries);

            // Storage-backed options: without a loader nothing could reload,
            // and the commit is then required to keep every part resident.
            let opts = Arc::new(
                SupertableOptions::new(
                    Arc::new(Schema::new(vec![Field::new(
                        "title",
                        DataType::LargeUtf8,
                        false,
                    )])),
                    vec![],
                    vec![],
                )
                .expect("opts")
                .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>),
            );

            // Every part starts decoded and resident, the state a long
            // ingest reaches.
            let parts_map = DashMap::new();
            for part in &parts {
                parts_map.insert(
                    part.part_id,
                    Arc::new(OnceCell::new_with(Some(Arc::new(part.clone())))),
                );
            }
            let dropped = parts[0].part_id;
            let before = ManifestSnapshot {
                superfile_list: SuperfileList {
                    manifest_id: 0,
                    options: Arc::clone(&opts),
                    superfiles: vec![],
                    vector_index_storage_prefix: None,
                    next_manifest_id_floor: 0,
                },
                list: Some(list.clone()),
                parts: parts_map,
                loader: Some(Arc::new(ManifestPartLoader::new(
                    Arc::clone(&storage) as Arc<dyn StorageProvider>,
                    &list,
                ))),
                stamped_partition_strategy: None,
                stamped_global_vector_index: None,
                stamped_drained_ranges: None,
                stamped_schema: None,
                derived_length_totals: Default::default(),
                inline_rollups_fit: Default::default(),
                let_go_members: Default::default(),
            };
            assert_eq!(before.parts.len(), n_parts, "all parts start resident");

            // `fresh_list` partitions by hash: the entry must carry a bucket
            // hint, and must NOT carry a key — commit assigns that.
            let added = super::make_superfile_entry_hinted(1, vec![], 0);
            let (after, _encoded) = before
                .update(from_ref(&added), &[])
                .await
                .expect("append commit");

            // The freshly written part is seeded on top of the carried tail.
            assert!(
                after.parts.len() <= RESIDENT_PARTS_CARRIED_FORWARD + 1,
                "a commit must not carry every decoded part forward; kept {} of {n_parts}",
                after.parts.len()
            );
            assert!(
                after.parts.len() > 1,
                "the tail the writer is about to touch must stay resident"
            );

            // Dropping residency must not lose the part: it reloads.
            assert!(
                !after.parts.contains_key(&dropped),
                "the oldest part must have been dropped from the resident map"
            );
            let reloaded = after
                .get_part_by_id(dropped)
                .await
                .expect("a dropped part reloads on demand");
            assert_eq!(reloaded.part_id, dropped);
        }

        /// Parts for the removal tests: more than two load waves, one
        /// superfile each, except the last, which holds two so removing one
        /// rebuilds it instead of dropping it. Part `i`'s superfiles were
        /// born at version `i`.
        fn removal_test_parts() -> Vec<ManifestPart> {
            let n_parts = MANIFEST_PART_LOAD_CONCURRENCY * 2 + 3;
            (0..n_parts)
                .map(|i| {
                    let n_superfiles = if i + 1 == n_parts { 2 } else { 1 };
                    ManifestPart {
                        superfiles: (0..n_superfiles)
                            .map(|_| {
                                Arc::new(SuperfileEntry {
                                    birth_version: i as u64,
                                    ..(*super::make_superfile_entry(1, vec![0])).clone()
                                })
                            })
                            .collect(),
                        ..make_test_part(i as u8)
                    }
                })
                .collect()
        }

        /// Record each part's birth-version range on its list entry, as a
        /// commit does.
        fn stamp_birth_ranges(parts: &[ManifestPart], entries: &mut [ManifestPartEntry]) {
            for (part, entry) in parts.iter().zip(entries) {
                entry.scalar_stats_agg =
                    aggregates::compute(&part.superfiles, None).scalar_stats_agg;
            }
        }

        /// What a removal produced: each list entry as (superfile count,
        /// hash if kept as is), and the superfile ids of every part written.
        type RemovalShape = (Vec<(u64, Option<ContentHash>)>, Vec<Vec<Uuid>>);

        fn removal_shape(
            after: &ManifestSnapshot,
            written: &[EncodedPart],
            original_hashes: &HashSet<ContentHash>,
        ) -> RemovalShape {
            let list = after
                .get_all_list_entries()
                .iter()
                .map(|e| {
                    let kept = original_hashes.contains(&e.content_hash);
                    (e.n_superfiles, kept.then_some(e.content_hash))
                })
                .collect();
            let written = written
                .iter()
                .map(|ep| ep.part.superfiles.iter().map(|s| s.superfile_id).collect())
                .collect();
            (list, written)
        }

        /// The removal applied over resident parts with no recorded ranges:
        /// the full scan every other run must match.
        async fn full_scan_removal(
            parts: &[ManifestPart],
            entries: &[ManifestPartEntry],
            removed: &[Arc<SuperfileEntry>],
        ) -> RemovalShape {
            let storage = Arc::new(CountingMockStorage::new(HashMap::new()));
            let unranged = entries
                .iter()
                .map(|e| ManifestPartEntry {
                    scalar_stats_agg: Default::default(),
                    ..e.clone()
                })
                .collect();
            let resident = build_manifest_with_loader(fresh_list(unranged), storage);
            for part in parts {
                resident.parts.insert(
                    part.part_id,
                    Arc::new(OnceCell::new_with(Some(Arc::new(part.clone())))),
                );
            }
            let (after, written) = resident
                .update_preserving_birth_versions(&[], removed, None)
                .await
                .expect("update over resident parts");
            let original_hashes = entries.iter().map(|e| e.content_hash).collect();
            removal_shape(&after, &written, &original_hashes)
        }

        /// Applying removals reads every part. Cold, those reads go to
        /// storage, so they must overlap (bounded) rather than run one after
        /// another, and each part is still fetched once. The result must
        /// match a run over resident parts, including a dropped part and a
        /// rebuilt one.
        #[tokio::test]
        async fn removal_loads_cold_parts_concurrently_and_bounded() {
            let parts = removal_test_parts();
            let n_parts = parts.len();
            let (objects, entries) = encode_and_index(&parts);
            let original_hashes: HashSet<ContentHash> =
                entries.iter().map(|e| e.content_hash).collect();
            let removed = vec![
                Arc::clone(&parts[0].superfiles[0]),
                Arc::clone(&parts[n_parts - 1].superfiles[0]),
            ];
            let expected = full_scan_removal(&parts, &entries, &removed).await;

            let cold_storage = Arc::new(CountingMockStorage::new(objects));
            let cold = build_manifest_with_loader(fresh_list(entries), cold_storage.clone());
            let (cold_after, cold_written) = cold
                .update_preserving_birth_versions(&[], &removed, None)
                .await
                .expect("update over cold parts");

            assert_eq!(
                cold_storage.get_call_count(),
                n_parts,
                "each part is fetched once"
            );
            let peak = cold_storage.peak_gets_in_flight();
            assert!(
                peak <= MANIFEST_PART_LOAD_CONCURRENCY,
                "at most {MANIFEST_PART_LOAD_CONCURRENCY} part loads may be in flight, saw {peak}"
            );
            assert!(peak > 1, "part loads must overlap, saw {peak} in flight");

            let cold_shape = removal_shape(&cold_after, &cold_written, &original_hashes);
            assert_eq!(cold_shape, expected);
            assert_eq!(
                cold_shape.0.len(),
                n_parts - 1,
                "the emptied part is dropped"
            );
            assert_eq!(cold_shape.1.len(), 1, "only the last part is rebuilt");
        }

        /// A part that cannot be loaded fails the removal at once with
        /// `UnknownPartId`, without first loading every other part or
        /// fetching the bad one a second time.
        #[tokio::test]
        async fn removal_stops_at_the_first_part_that_fails_to_load() {
            let parts = removal_test_parts();
            let (mut objects, entries) = encode_and_index(&parts);
            objects.remove(&entries[0].uri);
            let removed = vec![Arc::clone(&parts[1].superfiles[0])];

            let storage = Arc::new(CountingMockStorage::new(objects));
            let snapshot = build_manifest_with_loader(fresh_list(entries), storage.clone());
            let Err(err) = snapshot
                .update_preserving_birth_versions(&[], &removed, None)
                .await
            else {
                panic!("a missing part must fail the removal");
            };

            assert!(
                matches!(err, ManifestError::UnknownPartId(id) if id == parts[0].part_id),
                "expected UnknownPartId for the missing part, got {err:?}"
            );
            let gets = storage.get_call_count();
            assert!(
                gets <= MANIFEST_PART_LOAD_CONCURRENCY,
                "loading must stop with the first wave; saw {gets} of {} parts fetched",
                parts.len()
            );
        }

        /// A part whose recorded birth-version range holds none of the
        /// removed superfiles' versions is never loaded, and the result
        /// matches the full scan.
        #[tokio::test]
        async fn removal_skips_parts_whose_birth_range_excludes_every_removal() {
            let parts = removal_test_parts();
            let n_parts = parts.len();
            let (objects, mut entries) = encode_and_index(&parts);
            stamp_birth_ranges(&parts, &mut entries);
            let original_hashes: HashSet<ContentHash> =
                entries.iter().map(|e| e.content_hash).collect();
            let removed = vec![
                Arc::clone(&parts[5].superfiles[0]),
                Arc::clone(&parts[n_parts - 1].superfiles[0]),
            ];
            let expected = full_scan_removal(&parts, &entries, &removed).await;

            let storage = Arc::new(CountingMockStorage::new(objects));
            let snapshot = build_manifest_with_loader(fresh_list(entries), storage.clone());
            let (after, written) = snapshot
                .update_preserving_birth_versions(&[], &removed, None)
                .await
                .expect("update");

            assert_eq!(
                storage.get_call_count(),
                removed.len(),
                "only the parts holding a removed version are loaded"
            );
            assert_eq!(removal_shape(&after, &written, &original_hashes), expected);
        }

        /// A removed entry whose birth version is not the one its part
        /// recorded must still be removed: the skip finds too few, so every
        /// part is scanned.
        #[tokio::test]
        async fn removal_scans_every_part_when_a_birth_version_disagrees() {
            /// Newer than any part's range.
            const UNRECORDED_VERSION: u64 = 1_000;
            let parts = removal_test_parts();
            let (objects, mut entries) = encode_and_index(&parts);
            stamp_birth_ranges(&parts, &mut entries);
            let original_hashes: HashSet<ContentHash> =
                entries.iter().map(|e| e.content_hash).collect();
            let removed = vec![Arc::new(SuperfileEntry {
                birth_version: UNRECORDED_VERSION,
                ..(*parts[5].superfiles[0]).clone()
            })];
            let expected = full_scan_removal(&parts, &entries, &removed).await;

            let storage = Arc::new(CountingMockStorage::new(objects));
            let snapshot = build_manifest_with_loader(fresh_list(entries), storage.clone());
            let (after, written) = snapshot
                .update_preserving_birth_versions(&[], &removed, None)
                .await
                .expect("update");

            let shape = removal_shape(&after, &written, &original_hashes);
            assert_eq!(shape, expected);
            assert_eq!(
                shape.0.len(),
                parts.len() - 1,
                "the removed superfile's part is dropped"
            );
            assert_eq!(storage.get_call_count(), parts.len());
        }

        /// A complete flat view places each removed superfile in its part,
        /// so only those parts are loaded, even with no birth-version
        /// ranges recorded to skip by. The result matches the full scan.
        #[tokio::test]
        async fn removal_loads_only_the_parts_the_flat_view_places_it_in() {
            let parts = removal_test_parts();
            let n_parts = parts.len();
            let (objects, entries) = encode_and_index(&parts);
            let original_hashes: HashSet<ContentHash> =
                entries.iter().map(|e| e.content_hash).collect();
            let removed = vec![
                Arc::clone(&parts[5].superfiles[0]),
                Arc::clone(&parts[n_parts - 1].superfiles[0]),
            ];
            let expected = full_scan_removal(&parts, &entries, &removed).await;

            let storage = Arc::new(CountingMockStorage::new(objects));
            let mut snapshot = build_manifest_with_loader(fresh_list(entries), storage.clone());
            snapshot.superfile_list.superfiles = parts
                .iter()
                .flat_map(|part| part.superfiles.iter().cloned())
                .collect();
            let (after, written) = snapshot
                .update_preserving_birth_versions(&[], &removed, None)
                .await
                .expect("update");

            assert_eq!(
                storage.get_call_count(),
                removed.len(),
                "only the parts holding a removed superfile are loaded"
            );
            assert_eq!(removal_shape(&after, &written, &original_hashes), expected);
        }

        /// A flat view that places a removed superfile in the wrong part
        /// finds too few, so every part is scanned and it is still removed.
        #[tokio::test]
        async fn removal_scans_every_part_when_the_flat_view_misplaces_it() {
            let parts = removal_test_parts();
            let (objects, entries) = encode_and_index(&parts);
            let original_hashes: HashSet<ContentHash> =
                entries.iter().map(|e| e.content_hash).collect();
            let removed = vec![Arc::clone(&parts[5].superfiles[0])];
            let expected = full_scan_removal(&parts, &entries, &removed).await;

            let storage = Arc::new(CountingMockStorage::new(objects));
            let mut snapshot = build_manifest_with_loader(fresh_list(entries), storage.clone());
            let mut flat: Vec<_> = parts
                .iter()
                .flat_map(|part| part.superfiles.iter().cloned())
                .collect();
            // Parts 5 and 6 hold one superfile each; swapping them places
            // the removed one in part 6.
            flat.swap(5, 6);
            snapshot.superfile_list.superfiles = flat;
            let (after, written) = snapshot
                .update_preserving_birth_versions(&[], &removed, None)
                .await
                .expect("update");

            assert_eq!(removal_shape(&after, &written, &original_hashes), expected);
            assert_eq!(storage.get_call_count(), parts.len());
        }

        #[tokio::test]
        async fn part_load_is_bounded_and_order_preserving() {
            let in_flight = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let n = MANIFEST_PART_LOAD_CONCURRENCY * 3 + 7;

            let futs: Vec<_> = (0..n)
                .map(|i| {
                    let in_flight = Arc::clone(&in_flight);
                    let peak = Arc::clone(&peak);
                    async move {
                        let now = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                        peak.fetch_max(now, Ordering::AcqRel);
                        // Yield so every admitted future is genuinely
                        // concurrent; without it each could finish before the
                        // next is polled and the peak would read 1.
                        yield_now().await;
                        in_flight.fetch_sub(1, Ordering::AcqRel);
                        i
                    }
                })
                .collect();

            let out = load_parts_bounded(futs).await;
            assert_eq!(
                out,
                (0..n).collect::<Vec<_>>(),
                "results must stay in submission order — callers zip them against part ids"
            );
            let observed = peak.load(Ordering::Acquire);
            assert!(
                observed <= MANIFEST_PART_LOAD_CONCURRENCY,
                "at most {MANIFEST_PART_LOAD_CONCURRENCY} parts may decode at once, saw {observed}"
            );
            assert!(
                observed > 1,
                "the load must still overlap fetches, saw {observed} in flight"
            );
        }

        #[tokio::test]
        async fn part_first_touch_loads_and_caches() {
            let part = make_test_part(7);
            let (objects, entries) = encode_and_index(from_ref(&part));
            let storage = Arc::new(CountingMockStorage::new(objects));
            let list = fresh_list(entries);
            let manifest =
                build_manifest_with_loader(list, Arc::clone(&storage) as Arc<dyn StorageProvider>);

            let loaded = manifest.get_part_by_id(part.part_id).await.expect("load");
            assert_eq!(loaded.part_id, part.part_id);
            assert_eq!(storage.get_call_count(), 1, "exactly one storage.get");
        }

        #[tokio::test]
        async fn second_touch_hits_cache_zero_additional_gets() {
            let part = make_test_part(11);
            let (objects, entries) = encode_and_index(from_ref(&part));
            let storage = Arc::new(CountingMockStorage::new(objects));
            let list = fresh_list(entries);
            let manifest =
                build_manifest_with_loader(list, Arc::clone(&storage) as Arc<dyn StorageProvider>);

            let a = manifest
                .get_part_by_id(part.part_id)
                .await
                .expect("first load");
            let b = manifest
                .get_part_by_id(part.part_id)
                .await
                .expect("second load");
            assert!(Arc::ptr_eq(&a, &b), "second touch must return cached Arc");
            assert_eq!(storage.get_call_count(), 1, "cache hit ⇒ no extra get");
        }

        /// A load whose caller is dropped mid-read, as a cancelled query drops
        /// it, still lands in the part's cell: the next touch joins it rather
        /// than reading and decoding the part again. A second decode would
        /// claim the part's open blobs from the loader's budget a second time.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_load_whose_caller_is_dropped_still_lands_in_the_cell() {
            let part = make_test_part(17);
            let (objects, entries) = encode_and_index(from_ref(&part));
            let storage = Arc::new(CountingMockStorage::new(objects));
            let slow = SlowStorage::wrap(
                Arc::clone(&storage) as Arc<dyn StorageProvider>,
                DROPPED_LOAD_READ_DELAY,
            );
            let manifest = Arc::new(build_manifest_with_loader(
                fresh_list(entries),
                Arc::clone(&slow) as Arc<dyn StorageProvider>,
            ));

            let caller = spawn({
                let manifest = Arc::clone(&manifest);
                async move { manifest.get_part_by_id(part.part_id).await.map(|_| ()) }
            });
            timeout(DROPPED_LOAD_DEADLINE, async {
                while slow.reads() == 0 {
                    sleep(DROPPED_LOAD_POLL).await;
                }
            })
            .await
            .expect("the part's read starts");
            caller.abort();
            assert!(caller.await.expect_err("aborted").is_cancelled());

            let loaded = manifest.get_part_by_id(part.part_id).await.expect("load");
            assert_eq!(loaded.part_id, part.part_id);
            assert_eq!(
                slow.reads(),
                1,
                "the dropped caller's load was joined, not repeated"
            );
        }

        #[tokio::test]
        async fn concurrent_loaders_coalesce_to_one_get() {
            let part = make_test_part(13);
            let (objects, entries) = encode_and_index(from_ref(&part));
            let storage = Arc::new(CountingMockStorage::new(objects));
            let list = fresh_list(entries);
            let manifest = Arc::new(build_manifest_with_loader(
                list,
                Arc::clone(&storage) as Arc<dyn StorageProvider>,
            ));

            // 100 concurrent tasks on the same cold cell.
            let mut handles = Vec::with_capacity(100);
            for _ in 0..100 {
                let m = Arc::clone(&manifest);
                let pid = part.part_id;
                handles.push(spawn(async move { m.get_part_by_id(pid).await }));
            }
            let mut first: Option<Arc<ManifestPart>> = None;
            for h in handles {
                let p = h.await.expect("join").expect("load");
                match &first {
                    None => first = Some(p),
                    Some(f) => assert!(
                        Arc::ptr_eq(f, &p),
                        "all concurrent loaders must share the same Arc"
                    ),
                }
            }
            assert_eq!(
                storage.get_call_count(),
                1,
                "100 concurrent loaders on cold cell ⇒ exactly one storage.get"
            );
        }

        #[tokio::test]
        async fn content_hash_mismatch_surfaces_typed_error_without_refetch() {
            let part = make_test_part(17);
            let (mut objects, entries) = encode_and_index(from_ref(&part));
            // Tamper with the stored bytes — content_hash on
            // the list entry no longer matches.
            let bytes = objects.values().next().expect("one obj").clone();
            let mut tampered = bytes.to_vec();
            let last = tampered.len() - 1;
            tampered[last] ^= 0xff;
            let uri = entries[0].uri.clone();
            objects.insert(uri, Bytes::from(tampered));
            let (_, fresh_entries) = encode_and_index(from_ref(&part));
            let list = fresh_list(fresh_entries);

            let storage = Arc::new(CountingMockStorage::new(objects));
            let manifest =
                build_manifest_with_loader(list, Arc::clone(&storage) as Arc<dyn StorageProvider>);

            let err = manifest
                .get_part_by_id(part.part_id)
                .await
                .expect_err("must reject tampered bytes");
            assert!(
                matches!(err, ManifestLoadError::ContentHashMismatch { .. }),
                "expected ContentHashMismatch, got {err:?}"
            );
            // Bad bytes are NOT auto-refetched. Retry returns
            // the same error. OnceCell behavior on Err futures
            // is implementation-defined (cached vs re-issued);
            // load-bearing assertion is just that retry does
            // not magically succeed.
            let _pre = storage.get_call_count();
            let err2 = manifest
                .get_part_by_id(part.part_id)
                .await
                .expect_err("must reject on retry too");
            assert!(matches!(
                err2,
                ManifestLoadError::ContentHashMismatch { .. }
            ));
        }

        /// A list that names one part under a second id fails the load of that id, rather than
        /// file the part under an id it does not carry.
        #[tokio::test]
        async fn a_part_listed_under_another_id_fails_its_load() {
            let part = make_test_part(23);
            let (objects, mut entries) = encode_and_index(&[part]);
            let mut alias = entries[0].clone();
            alias.part_id = PartId(Uuid::from_bytes([24; 16]));
            entries.push(alias.clone());
            let storage = Arc::new(CountingMockStorage::new(objects));
            let manifest = build_manifest_with_loader(
                fresh_list(entries),
                Arc::clone(&storage) as Arc<dyn StorageProvider>,
            );
            let err = manifest
                .get_part_by_id(alias.part_id)
                .await
                .expect_err("must reject");
            assert!(
                matches!(err, ManifestLoadError::PartIdMismatch { .. }),
                "expected PartIdMismatch, got {err:?}"
            );
        }

        #[tokio::test]
        async fn part_id_not_in_list_surfaces_typed_error() {
            let part = make_test_part(19);
            let (objects, entries) = encode_and_index(&[part]);
            let storage = Arc::new(CountingMockStorage::new(objects));
            let list = fresh_list(entries);
            let manifest =
                build_manifest_with_loader(list, Arc::clone(&storage) as Arc<dyn StorageProvider>);

            let stranger = PartId(Uuid::from_bytes([0xff; 16]));
            let err = manifest
                .get_part_by_id(stranger)
                .await
                .expect_err("must reject");
            assert!(
                matches!(err, ManifestLoadError::PartNotInList { .. }),
                "expected PartNotInList, got {err:?}"
            );
            assert_eq!(
                storage.get_call_count(),
                0,
                "missing-id check happens before any storage.get"
            );
        }

        #[tokio::test]
        async fn disk_cache_hit_serves_second_loader_without_storage_get() {
            // Two independent loaders sharing one on-disk manifest cache
            // (models a fresh manifest snapshot, or a process restart):
            // the first populates the cache from storage, the second
            // reads the part bytes off local disk with zero storage GETs.
            let part = make_test_part(23);
            let (objects, entries) = encode_and_index(from_ref(&part));
            let storage = Arc::new(CountingMockStorage::new(objects));
            let storage_dyn = Arc::clone(&storage) as Arc<dyn StorageProvider>;
            let list = fresh_list(entries);

            let cache_root = std::env::temp_dir()
                .join("infino-manifest-cache-loader-test-disk_cache_hit_second_loader");
            let _ = std::fs::remove_dir_all(&cache_root);
            let cache = MetadataDiskCache::new(cache_root.clone(), 1 << 20, None).expect("cache");

            // Loader A: cold — one storage GET, cache populated.
            let loader_a = ManifestPartLoader::new_with_cache(
                Arc::clone(&storage_dyn),
                &list,
                Some(Arc::clone(&cache)),
            );
            let a = loader_a.load(part.part_id).await.expect("first load");
            assert_eq!(a.part_id, part.part_id);
            assert_eq!(storage.get_call_count(), 1, "first loader fetches once");
            assert_eq!(cache.stats().n_entries, 1, "part bytes cached on disk");

            // Loader B: fresh loader, same cache — disk hit, no new GET.
            let loader_b = ManifestPartLoader::new_with_cache(
                Arc::clone(&storage_dyn),
                &list,
                Some(Arc::clone(&cache)),
            );
            let b = loader_b.load(part.part_id).await.expect("second load");
            assert_eq!(b.part_id, part.part_id);
            assert_eq!(
                storage.get_call_count(),
                1,
                "disk-cache hit ⇒ no additional storage.get"
            );
            assert!(cache.stats().n_hits >= 1, "recorded a cache hit");

            let _ = std::fs::remove_dir_all(&cache_root);
        }

        #[tokio::test]
        async fn a_cache_smaller_than_the_list_grows_to_hold_every_part() {
            // A cache that starts at one byte must still hold the whole list,
            // so a second full load reads nothing from storage.
            let parts: Vec<ManifestPart> = (31..34).map(make_test_part).collect();
            let (objects, entries) = encode_and_index(&parts);
            let storage = Arc::new(CountingMockStorage::new(objects));
            let storage_dyn = Arc::clone(&storage) as Arc<dyn StorageProvider>;
            let list = fresh_list(entries);
            let cache_root = std::env::temp_dir()
                .join("infino-manifest-cache-loader-test-grows_to_hold_every_part");
            let _ = std::fs::remove_dir_all(&cache_root);
            let cache = MetadataDiskCache::new(cache_root.clone(), 1, None).expect("cache");

            for _ in 0..2 {
                let loader = ManifestPartLoader::new_with_cache(
                    Arc::clone(&storage_dyn),
                    &list,
                    Some(Arc::clone(&cache)),
                );
                for part in &parts {
                    loader.load(part.part_id).await.expect("load");
                }
            }
            assert_eq!(
                storage.get_call_count(),
                parts.len(),
                "the second load is served from the cache"
            );

            let _ = std::fs::remove_dir_all(&cache_root);
        }

        #[tokio::test]
        async fn a_smaller_list_evicts_the_parts_only_the_old_list_read() {
            // A list of four parts, then its successor of one new part: the
            // cache shrinks to the new list, and caching the new part makes
            // room by evicting the old list's parts.
            let old: Vec<ManifestPart> = (41..45).map(make_test_part).collect();
            let new = make_test_part(45);
            let (mut objects, old_entries) = encode_and_index(&old);
            let (new_objects, new_entries) = encode_and_index(from_ref(&new));
            objects.extend(new_objects);
            let storage = Arc::new(CountingMockStorage::new(objects)) as Arc<dyn StorageProvider>;
            let old_hashes: Vec<ContentHash> =
                old_entries.iter().map(|entry| entry.content_hash).collect();
            let new_hash = new_entries[0].content_hash;
            let cache_root =
                std::env::temp_dir().join("infino-manifest-cache-loader-test-smaller_list_evicts");
            let _ = std::fs::remove_dir_all(&cache_root);
            let cache = MetadataDiskCache::new(cache_root.clone(), 0, None).expect("cache");

            let old_list = fresh_list(old_entries);
            let loader = ManifestPartLoader::new_with_cache(
                Arc::clone(&storage),
                &old_list,
                Some(Arc::clone(&cache)),
            );
            for part in &old {
                loader.load(part.part_id).await.expect("load old");
            }
            for hash in &old_hashes {
                assert!(cache.contains(hash), "the old list is cached whole");
            }

            let new_list = fresh_list(new_entries);
            let loader = ManifestPartLoader::new_with_cache(
                Arc::clone(&storage),
                &new_list,
                Some(Arc::clone(&cache)),
            );
            loader.load(new.part_id).await.expect("load new");
            assert!(cache.contains(&new_hash), "the new part is cached");
            for hash in &old_hashes {
                assert!(!cache.contains(hash), "an old part made room");
            }
            assert!(cache.stats().current_bytes <= cache.budget_bytes());

            let _ = std::fs::remove_dir_all(&cache_root);
        }

        #[tokio::test]
        async fn loader_without_cache_always_hits_storage() {
            // Sanity: with no cache attached, each loader load is a
            // storage GET — confirms the cache is what removes them.
            let part = make_test_part(29);
            let (objects, entries) = encode_and_index(from_ref(&part));
            let storage = Arc::new(CountingMockStorage::new(objects));
            let storage_dyn = Arc::clone(&storage) as Arc<dyn StorageProvider>;
            let list = fresh_list(entries);

            let loader = ManifestPartLoader::new(Arc::clone(&storage_dyn), &list);
            loader.load(part.part_id).await.expect("load 1");
            loader.load(part.part_id).await.expect("load 2");
            assert_eq!(
                storage.get_call_count(),
                2,
                "no cache ⇒ every load round-trips to storage"
            );
        }

        #[tokio::test]
        async fn no_loader_attached_surfaces_typed_error() {
            // In-process-only manifest — ManifestSnapshot::empty has
            // no loader. Calling part() must error cleanly,
            // not panic.
            let manifest = ManifestSnapshot::empty(options_for_test());
            let err = manifest
                .get_part_by_id(PartId(Uuid::nil()))
                .await
                .expect_err("must error");
            assert!(
                matches!(err, ManifestLoadError::NoLoaderAttached),
                "expected NoLoaderAttached, got {err:?}"
            );
        }
    }

    // ============================================================
    // SuperfileUri path helpers, Debug formatters, and the
    // `add_sum_arrays` additive-sum helper (the scalar-stats build /
    // merge logic itself is tested on `ScalarStatsAgg` in `list.rs`).
    // ============================================================

    #[test]
    fn superfile_uri_path_helpers_share_the_same_uuid() {
        let uri = SuperfileUri(Uuid::from_u128(0x1234_5678));
        let id = uri.0;
        assert_eq!(uri.storage_path(), format!("data/seg-{id}.sf.parquet"));
        assert_eq!(uri.cache_filename(), format!("seg-{id}.sf.parquet"));
        assert_eq!(
            uri.cache_tmp_filename(42, 7),
            format!("seg-{id}.sf.parquet.42.7.tmp")
        );
        // Numbered tempfiles, and the shapes older builds left behind, all map back.
        for name in [
            uri.cache_tmp_filename(42, 7),
            format!("seg-{id}.sf.parquet.7.tmp"),
            format!("seg-{id}.sf.parquet.tmp"),
        ] {
            assert_eq!(SuperfileUri::from_cache_tmp_filename(&name), Some(uri));
        }
        // A non-numeric suffix is not one of ours.
        assert_eq!(
            SuperfileUri::from_cache_tmp_filename(&format!("seg-{id}.sf.parquet.x.tmp")),
            None
        );
    }

    #[test]
    fn manifest_debug_reports_counts() {
        let m = ManifestSnapshot::empty(opts()).with_appended(vec![seg_entry(Uuid::new_v4(), 3)]);
        let dbg = format!("{m:?}");
        assert!(dbg.contains("ManifestSnapshot"));
        assert!(dbg.contains("manifest_id"));
        assert!(dbg.contains("n_superfiles"));
        // No storage attached ⇒ has_loader false, has_list false.
        assert!(dbg.contains("has_loader"));
    }

    #[test]
    fn manifest_debug_with_list_reports_part_count() {
        // A ManifestSnapshot carrying a `list` exercises the Some-arm of the
        // `n_parts` closure in Debug (the empty-ManifestSnapshot test above
        // only hits the `unwrap_or(0)` None-arm).
        use list::{Manifest, PartitionStrategy};
        let entry = part::PartId::new_v4();
        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 1,
            options_hash: part::ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![list::ManifestPartEntry {
                rollups: Default::default(),
                part_id: entry,
                uri: "manifests/part-x".into(),
                n_superfiles: 0,
                size_bytes_compressed: 0,
                size_bytes_uncompressed: 0,
                content_hash: part::ContentHash([0u8; 32]),
                routing: None,
                id_range: (0, 0),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let m = ManifestSnapshot {
            superfile_list: SuperfileList::empty(opts()),
            list: Some(list),
            parts: DashMap::new(),
            loader: None,
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        };
        let dbg = format!("{m:?}");
        assert!(dbg.contains("n_parts: 1"), "{dbg}");
        assert!(dbg.contains("has_list: true"), "{dbg}");
    }

    #[test]
    fn cluster_centroids_empty_is_empty_and_default_matches() {
        let cc = ClusterCentroids::empty();
        assert!(cc.is_empty());
        assert_eq!(cc.n_cent, 0);
        // A populated one is not empty.
        let cc = ClusterCentroids::from_fp32(2, 4, &[0.0; 8], vec![1, 1]);
        assert!(!cc.is_empty());
        assert_eq!(cc.n_cent, 2);
        assert_eq!(cc.dim, 4);
    }

    #[test]
    fn add_sum_arrays_handles_each_type_and_overflow() {
        use arrow_array::{Float64Array, Int64Array, UInt64Array};
        // Int64 + Int64.
        let r = add_sum_arrays(
            &(Arc::new(Int64Array::from(vec![3])) as ArrayRef),
            &(Arc::new(Int64Array::from(vec![4])) as ArrayRef),
        )
        .expect("int sum");
        assert_eq!(
            r.as_any()
                .downcast_ref::<Int64Array>()
                .expect("test")
                .value(0),
            7
        );
        // UInt64 + UInt64.
        let r = add_sum_arrays(
            &(Arc::new(UInt64Array::from(vec![3u64])) as ArrayRef),
            &(Arc::new(UInt64Array::from(vec![4u64])) as ArrayRef),
        )
        .expect("uint sum");
        assert_eq!(
            r.as_any()
                .downcast_ref::<UInt64Array>()
                .expect("test")
                .value(0),
            7
        );
        // Float64 + Float64.
        let r = add_sum_arrays(
            &(Arc::new(Float64Array::from(vec![1.5])) as ArrayRef),
            &(Arc::new(Float64Array::from(vec![2.5])) as ArrayRef),
        )
        .expect("float sum");
        assert!(
            (r.as_any()
                .downcast_ref::<Float64Array>()
                .expect("test")
                .value(0)
                - 4.0)
                .abs()
                < 1e-9
        );
        // Overflow → None.
        let r = add_sum_arrays(
            &(Arc::new(Int64Array::from(vec![i64::MAX])) as ArrayRef),
            &(Arc::new(Int64Array::from(vec![1])) as ArrayRef),
        );
        assert!(r.is_none(), "i64 overflow drops the stat");
        // Type mismatch → None.
        let r = add_sum_arrays(
            &(Arc::new(Int64Array::from(vec![1])) as ArrayRef),
            &(Arc::new(UInt64Array::from(vec![1u64])) as ArrayRef),
        );
        assert!(r.is_none(), "type mismatch drops the stat");
    }

    // ---- ManifestSnapshot::update-------------------------------------------
    /// Base builder for a synthetic superfile entry. `pk` is the on-disk
    /// `partition_key`: pass a stamped key to model a prior-commit entry (as
    /// stored in an existing part), or `Vec::new()` for an unstamped entry
    /// destined for `update()`, which derives and stamps the key itself.
    fn make_entry(docs: u64, pk: Vec<u8>, hint: Option<u32>) -> Arc<SuperfileEntry> {
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: uuid::Uuid::new_v4(),
            uri: SuperfileUri::new_v4(),
            n_docs: docs,
            id_min: 0,
            id_max: docs as i128 - 1,
            scalar_stats: Default::default(),
            fts_summary: Default::default(),
            vector_summary: Default::default(),
            partition_key: pk,
            partition_hint: hint,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// Stamped prior-commit entry (non-empty `partition_key`), for placing
    /// into existing on-disk parts.
    fn make_superfile_entry(docs: u64, pk: Vec<u8>) -> Arc<SuperfileEntry> {
        make_entry(docs, pk, None)
    }

    /// Builds an UNSTAMPED entry (empty partition_key) for passing to
    /// `update()`, which derives and stamps the key. Entries that model a
    /// prior commit (placed into existing parts) keep `make_superfile_entry*`,
    /// which carries the already-stamped key.
    fn make_new_entry(docs: u64) -> Arc<SuperfileEntry> {
        make_entry(docs, Vec::new(), None)
    }

    fn hash_bucket_0_pk() -> Vec<u8> {
        // Hash partition with n_buckets=1 encodes to [0, 0, 0, 0] in little-endian
        vec![0, 0, 0, 0]
    }

    fn simple_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new(
            "text",
            DataType::LargeUtf8,
            false,
        )]))
    }

    fn make_opts() -> Arc<SupertableOptions> {
        SupertableOptions::new(simple_schema(), vec![], vec![])
            .map(Arc::new)
            .expect("valid options")
    }

    fn empty_manifest(opts: &Arc<SupertableOptions>) -> Arc<ManifestSnapshot> {
        Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList::empty(opts.clone()),
            list: Some(Manifest {
                drained_ranges: Default::default(),
                global_vector_index: None,
                tombstone_seqs: Default::default(),
                superseded_cells: Default::default(),
                split_checks: Default::default(),
                idempotency: Default::default(),
                format_version: list::FORMAT_VERSION.into(),
                manifest_id: 0,
                options_hash: ContentHash([0u8; 32]),
                schema: None,
                id_column: "_id".into(),
                commit_token: Uuid::nil(),
                parent_manifest_id: None,
                partition_strategy: PartitionStrategy::Hash {
                    column: "_id".into(),
                    n_buckets: 1,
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
                parts: vec![],
            }),
            parts: DashMap::new(),
            loader: None,
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        })
    }

    /// A membership change clears the centroid graph ref and keeps the last
    /// one stamped, so gc still knows the objects it names.
    #[tokio::test]
    async fn a_membership_change_keeps_the_last_centroid_graph_ref() {
        let opts = make_opts();
        let graph = RoutingRef {
            uri: "slow-vector-state/state-head.bin".into(),
            content_hash: ContentHash([7u8; 32]),
        };
        let stamped = empty_manifest(&opts)
            .with_slow_vector_state(
                "slow-vector-state/state-x.bin".into(),
                ContentHash([3u8; 32]),
                RoutingRef {
                    uri: "slow-vector-state/state-c.bin".into(),
                    content_hash: ContentHash([5u8; 32]),
                },
                None,
                Some(graph.clone()),
            )
            .with_centroid_graph_last(Some(graph.clone()));
        let new_entry = make_new_entry(100);
        let (updated, _parts) = stamped
            .update(from_ref(&new_entry), &[])
            .await
            .expect("update");
        assert!(updated.slow_vector_state_centroid_graph_blob().is_none());
        assert_eq!(
            updated.slow_vector_state_centroid_graph_last_blob(),
            Some(&graph)
        );
    }

    /// Slow-CAS section semantics: `with_slow_vector_state` stamps the ref
    /// (bumping manifest_id, preserving membership); `update` — the
    /// membership-change path — CLEARS it in the successor list; the
    /// deleted-ids stamper preserves it (list-only churn keeps residency).
    #[tokio::test]
    async fn slow_vector_state_ref_stamp_clear_and_preserve() {
        let opts = make_opts();
        let manifest = empty_manifest(&opts);
        assert!(manifest.slow_vector_state_blob().is_none());

        let hash = ContentHash([3u8; 32]);
        let centroids = RoutingRef {
            uri: "slow-vector-state/state-c.bin".into(),
            content_hash: ContentHash([5u8; 32]),
        };
        let stamped = manifest.with_slow_vector_state(
            "slow-vector-state/state-x.bin".into(),
            hash,
            centroids.clone(),
            None,
            None,
        );
        let (uri, got_hash) = stamped.slow_vector_state_blob().expect("ref stamped");
        assert_eq!(uri, "slow-vector-state/state-x.bin");
        assert_eq!(got_hash, hash);
        assert_eq!(
            stamped.slow_vector_state_centroids_blob(),
            Some(&centroids),
            "centroid-section sibling stamped with the state ref"
        );
        assert_eq!(stamped.get_manifest_id(), manifest.get_next_manifest_id());
        assert_eq!(
            stamped.get_all_superfiles().len(),
            manifest.get_all_superfiles().len(),
            "stamp must not change membership"
        );

        // A deleted-ids stamp (list-only churn: the user-delete path) must
        // NOT disturb the slow-state ref — this is the residency invariant.
        let deleted_stamped = stamped.with_deleted_user_ids(Vec::new());
        assert!(
            deleted_stamped.slow_vector_state_blob().is_some(),
            "deleted-ids stamp must preserve the slow-state ref"
        );
        assert!(
            deleted_stamped.slow_vector_state_centroids_blob().is_some(),
            "deleted-ids stamp must preserve the centroid-section ref"
        );

        // A membership change (update) must CLEAR the ref: the blob no
        // longer describes the new membership; only maintenance restamps.
        let new_entry = make_new_entry(100);
        let (updated, _parts) = stamped
            .update(from_ref(&new_entry), &[])
            .await
            .expect("update");
        assert!(
            updated.slow_vector_state_blob().is_none(),
            "membership change must clear the slow-state ref"
        );
        assert!(
            updated.slow_vector_state_centroids_blob().is_none(),
            "membership change must clear the centroid-section ref"
        );
    }

    /// Emptying one of several parts must DROP that part, not leave a
    /// zero-superfile stub behind. A merge that lifts all fragments out of a
    /// part would otherwise keep the empty part live in the list forever (it
    /// survives GC as still-referenced), inflating the part count and the
    /// open-time GET fan for no data. As long as another part survives, the
    /// list must gain no zero-superfile entry. Repro for the empty-part-stub bug.
    #[tokio::test]
    async fn removing_all_superfiles_from_a_part_drops_it() {
        let opts = make_opts();
        let (_dir, storage) = local_storage();

        // Two parts, one superfile each, resident in the parts cache.
        let sf_a = make_new_entry(100);
        let sf_b = make_new_entry(200);
        let part_a = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a.clone()],
        };
        let part_b = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_b.clone()],
        };
        let (pa_id, pb_id) = (part_a.part_id, part_b.part_id);

        let part_entry = |part_id| ManifestPartEntry {
            rollups: Default::default(),
            part_id,
            uri: String::new(),
            content_hash: ContentHash([0u8; 32]),
            routing: None,
            size_bytes_compressed: 0,
            size_bytes_uncompressed: 0,
            n_superfiles: 1,
            id_range: (0, 0),
            scalar_stats_agg: Default::default(),
            fts_summary_agg: Default::default(),
            fts_length_totals: None,
            summaries: None,
        };

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 2,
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
            parts: vec![part_entry(pa_id), part_entry(pb_id)],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(pa_id, Arc::new(OnceCell::new_with(Some(Arc::new(part_a)))));
        parts_map.insert(pb_id, Arc::new(OnceCell::new_with(Some(Arc::new(part_b)))));

        let manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_a.clone(), sf_b.clone()],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // Remove every superfile from part A only → A is emptied, B untouched.
        let (after, _parts) = manifest.update(&[], from_ref(&sf_a)).await.expect("remove");
        let entries = after.get_all_list_entries();

        assert!(
            entries.iter().all(|e| e.n_superfiles > 0),
            "an emptied part must not survive as a 0-superfile stub while another part lives, got n_superfiles {:?}",
            entries.iter().map(|e| e.n_superfiles).collect::<Vec<_>>(),
        );
        assert_eq!(
            entries.len(),
            1,
            "part A dropped, part B survives → exactly one part, got {}",
            entries.len(),
        );
    }

    /// A manifest whose list carries a slow-state ref hydrated its
    /// membership from the blob — hidden manifests write NO parts. The
    /// undrained load must trust the resident flat view there: summing
    /// `parts[].n_superfiles` gives zero, and the part fan it used to
    /// trigger flattened zero parts into zero entries, silently dropping
    /// every undrained superfile.
    #[tokio::test]
    async fn undrained_load_trusts_resident_view_with_slow_state_ref() {
        let opts = make_opts();
        let entries = vec![
            make_superfile_entry(100, hash_bucket_0_pk()),
            make_superfile_entry(50, hash_bucket_0_pk()),
        ];
        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 1,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
            },
            vector_index_storage_prefix: None,
            companions: Default::default(),
            deleted_user_ids_inline: None,
            slow_vector_state_uri: Some("slow-vector-state/state-abc.bin".into()),
            slow_vector_state_content_hash: Some(ContentHash([7u8; 32])),
            slow_vector_state_centroids: None,
            slow_vector_state_graphs: None,
            slow_vector_state_centroid_graph: None,
            slow_vector_state_centroid_graph_last: None,
            term_index: None,
            term_index_complete: false,
            parts: Vec::new(),
        };
        // Storage must be attached: `new` only keeps the list (and builds
        // the part loader this test's fan path needs) when it is.
        let (_dir, storage) = local_storage();
        let manifest = ManifestSnapshot::new(1, opts, entries.clone(), Some(storage), Some(list));
        let drained = list::DrainedVersionRanges::default();
        let got = manifest
            .get_undrained_superfiles_loaded(&drained)
            .await
            .expect("undrained load");
        assert_eq!(
            got.len(),
            entries.len(),
            "resident blob-hydrated membership must be returned, not the empty part fan"
        );
    }

    #[tokio::test]
    async fn update_fresh_start_cold_partition_should_create_entry() {
        let opts = make_opts();
        let old_manifest = empty_manifest(&opts);

        let new_entry = make_new_entry(100);
        let new_entries = vec![new_entry];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        assert_eq!(list_entries.len(), 1);
        assert_eq!(parts.len(), 1);
        assert_eq!(list_entries[0].n_superfiles, 1);
        assert_eq!(parts[0].part.superfiles.len(), 1);
        assert_eq!(parts[0].part.superfiles[0].n_docs, 100);
    }

    #[tokio::test]
    async fn update_fresh_start_multiple_cold_partitions_should_create_entries() {
        // Multiple new entries in a single commit all land in one table-level
        // part (well under the default target).
        let opts = make_opts();
        let old_manifest = empty_manifest(&opts);

        let entry1 = make_new_entry(100);
        let entry2 = make_new_entry(200);
        let new_entries = vec![entry1, entry2];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        assert_eq!(list_entries.len(), 1);
        assert_eq!(parts.len(), 1);
        assert_eq!(list_entries[0].n_superfiles, 2);
        assert_eq!(parts[0].part.superfiles.len(), 2);
        let total_docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 300);
    }

    /// A column counted exactly carries no sketch; the sketch the planner
    /// derives from its value table is the one the column would have had,
    /// register for register, so a table's estimate merges with a sketch's.
    /// The same whether the table is decoded or read from a section.
    #[test]
    fn a_value_table_s_sketch_is_the_column_s() {
        let strings: ArrayRef = Arc::new(StringArray::from(vec![
            "alpha", "bravo", "alpha", "charlie", "bravo", "alpha",
        ]));
        let integers: ArrayRef = Arc::new(Int64Array::from(vec![7, 7, 9, 11, 9]));
        let column_id = fid("counted");
        for column in [strings, integers] {
            let stats = ScalarStatsAgg::from_column(&column).expect("stats");
            assert!(
                stats.hll.is_none(),
                "counted exactly, so no sketch is stored"
            );
            let from_column = column_hll(from_ref(&column)).expect("a sketchable type");
            let decoded = ColumnStats::Inline(&stats)
                .values_sketch()
                .expect("a sketchable type");
            assert_eq!(decoded.as_bytes(), from_column.as_bytes());

            let bytes = SummariesSection::encode(
                PartId::new_v4(),
                &[Uuid::nil()],
                vec![SummaryRow {
                    column: column_id,
                    superfile: 0,
                    stats: ColumnStats::Inline(&stats),
                }],
            )
            .expect("encode");
            let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
            let sectioned = ColumnStats::Section(section.column(0, column_id).expect("the row"))
                .values_sketch()
                .expect("a sketchable type");
            assert_eq!(sectioned.as_bytes(), from_column.as_bytes());
        }
    }

    fn local_storage() -> (TempDir, Arc<dyn StorageProvider>) {
        let dir = TempDir::new().expect("tempdir");
        let store: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local"));
        (dir, store)
    }

    #[tokio::test]
    async fn a_failed_pointer_write_finding_the_pointer_moved_retries_only_a_tokened_commit() {
        // The pointer names another commit's list and its etag is not the
        // one this commit expected: it lost the slot, or landed and was
        // built on. A tokened commit whose write got no answer tells which
        // from the token on retry, so it is contention; a refusal, which
        // cannot have landed, keeps its error. A commit that adds superfiles
        // reads the history to tell. Here the list the pointer names is gone,
        // deleted by a later commit's reclaim, so the commit's own list is
        // read: gone too, it cannot tell; still stored, it was never
        // published, and the error stands.
        let (_dir, storage) = local_storage();
        let pointer = |manifest_id: u64| PointerFile {
            manifest_id,
            manifest_uri: format!("manifest-{manifest_id}"),
            content_hash: ContentHash::of(&manifest_id.to_le_bytes()),
        };
        write_pointer(storage.as_ref(), &pointer(3), None)
            .await
            .expect("another commit's pointer");
        let no_answer = || {
            CommitError::Storage(StorageError::TransientExhausted {
                uri: "the pointer write's own timeout".into(),
                source: "timed out".into(),
            })
        };
        let refused = || {
            CommitError::Storage(StorageError::PermissionDenied {
                uri: "the pointer write's own refusal".into(),
            })
        };
        let tokened = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::Token,
            no_answer(),
        )
        .await;
        assert!(
            matches!(tokened, Err(CommitError::WriteContentionExhausted)),
            "{tokened:?}"
        );
        let tokened_refused = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::Token,
            refused(),
        )
        .await;
        assert!(
            matches!(
                tokened_refused,
                Err(CommitError::Storage(StorageError::PermissionDenied { .. }))
            ),
            "a refusal reaches the caller as itself: {tokened_refused:?}"
        );
        let plain = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::History(Uuid::nil()),
            no_answer(),
        )
        .await;
        assert!(
            matches!(plain, Err(CommitError::OutcomeUnknown(_))),
            "a reclaimed list the pointer names: {plain:?}"
        );
        write_manifest(
            storage.as_ref(),
            &lineage_list(2, Some(1), Uuid::nil().as_u128()),
        )
        .await
        .expect("this commit's list, never published");
        let unpublished = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::History(Uuid::nil()),
            no_answer(),
        )
        .await;
        assert!(
            matches!(
                unpublished,
                Err(CommitError::Storage(
                    StorageError::TransientExhausted { .. }
                ))
            ),
            "a reclaimed list the pointer names, this commit's list stored: {unpublished:?}"
        );
        // A write that was answered, here with a permanent fault, did not
        // land, and a commit that adds no superfiles cannot list rows twice:
        // neither reads the history, and the error stands.
        let permanent = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::History(Uuid::nil()),
            CommitError::Storage(StorageError::Permanent {
                uri: "the pointer write's own fault".into(),
                source: "bad request".into(),
            }),
        )
        .await;
        assert!(
            matches!(
                permanent,
                Err(CommitError::Storage(StorageError::Permanent { .. }))
            ),
            "{permanent:?}"
        );
        let no_superfiles = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::ErrorStands,
            no_answer(),
        )
        .await;
        assert!(
            matches!(
                no_superfiles,
                Err(CommitError::Storage(
                    StorageError::TransientExhausted { .. }
                ))
            ),
            "{no_superfiles:?}"
        );
        let ours = settle_pointer_write(
            storage.as_ref(),
            &pointer(3),
            Some("seen"),
            Recheck::History(Uuid::nil()),
            no_answer(),
        )
        .await;
        assert!(
            ours.is_ok(),
            "the pointer names this commit: it landed: {ours:?}"
        );
        // A history that is there to read, the pointer naming a peer's list
        // built on this commit's: a write that got no answer landed, while
        // one that was answered with a permanent fault did not, and keeps its
        // error without reading the history.
        let (_dir, storage) = local_storage();
        write_manifest(
            storage.as_ref(),
            &lineage_list(2, Some(1), Uuid::nil().as_u128()),
        )
        .await
        .expect("this commit's list");
        let peer = lineage_list(4, Some(2), PEER_TOKEN);
        write_manifest(storage.as_ref(), &peer)
            .await
            .expect("the peer's list");
        let built_on = PointerFile {
            manifest_id: 4,
            manifest_uri: manifest_uri(4),
            content_hash: ContentHash::of(&4_u64.to_le_bytes()),
        };
        write_pointer(storage.as_ref(), &built_on, None)
            .await
            .expect("the peer's pointer");
        let landed = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::History(Uuid::nil()),
            no_answer(),
        )
        .await;
        assert!(landed.is_ok(), "built on, it landed: {landed:?}");
        let answered = settle_pointer_write(
            storage.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::History(Uuid::nil()),
            CommitError::Storage(StorageError::Permanent {
                uri: "the pointer write's own fault".into(),
                source: "bad request".into(),
            }),
        )
        .await;
        assert!(
            matches!(
                answered,
                Err(CommitError::Storage(StorageError::Permanent { .. }))
            ),
            "an answered write did not land: {answered:?}"
        );
        // The pointer names a list older than this commit's, which a read
        // cannot reach: the commit did not land, so the error stands rather
        // than an unknown outcome that would drop a buffered writer's rows.
        let (_dir, local) = local_storage();
        let older = lineage_list(1, None, PEER_TOKEN);
        write_manifest(local.as_ref(), &older)
            .await
            .expect("the older list");
        let behind = PointerFile {
            manifest_id: 1,
            manifest_uri: manifest_uri(1),
            content_hash: ContentHash::of(&1_u64.to_le_bytes()),
        };
        write_pointer(local.as_ref(), &behind, None)
            .await
            .expect("the older pointer");
        let faults = FaultStorage::wrap(local);
        faults.fail(FaultOp::Get, &manifest_uri(1), usize::MAX);
        let unread = settle_pointer_write(
            faults.as_ref(),
            &pointer(2),
            Some("seen"),
            Recheck::History(Uuid::nil()),
            no_answer(),
        )
        .await;
        assert!(
            matches!(
                unread,
                Err(CommitError::Storage(
                    StorageError::TransientExhausted { .. }
                ))
            ),
            "an older list settles without a read: {unread:?}"
        );
    }

    /// The variables of the handle measurement: a `file://` catalog root and
    /// a table in it.
    const MEASURE_CATALOG_ENV: &str = "INFINO_MEASURE_CATALOG";
    const MEASURE_TABLE_ENV: &str = "INFINO_MEASURE_TABLE";
    /// Bytes an HLL sketch holds ([`hll::HLL_REGISTERS`] one-byte registers).
    const HLL_BYTES: usize = hll::HLL_REGISTERS;
    /// Kibibytes in a mebibyte, for the kernel's memory lines.
    const KIB_PER_MIB: u64 = 1024;
    /// Bytes in a mebibyte, for the tallies.
    const BYTES_PER_MIB: usize = 1024 * 1024;

    /// This process's resident set in MiB, as the kernel reports it.
    fn resident_mib() -> u64 {
        let status = read_to_string("/proc/self/status").unwrap_or_default();
        status
            .lines()
            .find(|line| line.starts_with("VmRSS:"))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|kib| kib.parse::<u64>().ok())
            .unwrap_or(0)
            / KIB_PER_MIB
    }

    /// The resident set after a handle opened: as it stands, and once the
    /// allocator has returned the pages it freed, which is what the handle
    /// itself holds.
    fn report_resident(what: &str, before: u64) {
        let opened = resident_mib();
        purge_allocator();
        let settled = resident_mib();
        eprintln!(
            "{what}: resident {before} MiB before, {opened} MiB after opening, {settled} MiB \
             once free pages are returned"
        );
    }

    /// Bytes a scalar value holds beyond its enum slot: its string or
    /// binary payload.
    fn scalar_payload(value: &ScalarValue) -> usize {
        match value {
            ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => s.len(),
            ScalarValue::Binary(Some(b)) | ScalarValue::LargeBinary(Some(b)) => b.len(),
            _ => 0,
        }
    }

    /// Bytes a bound holds as a value: the scalar read out of its
    /// length-one array, with its payload.
    fn bound_value_bytes(array: &ArrayRef) -> usize {
        ScalarValue::try_from_array(array.as_ref(), 0)
            .map(|value| value.size())
            .unwrap_or(0)
    }

    /// What one per-column aggregate holds: bounds (as values, and as the
    /// arrays report themselves, which counts a shared decoded body once
    /// per array sliced from it), sketch, value table (entries and bytes),
    /// as resident bytes.
    #[derive(Default)]
    struct StatsTally {
        columns: usize,
        all_null: usize,
        bounds_value_bytes: usize,
        bounds_array_bytes: usize,
        sketches: usize,
        sketches_on_null_columns: usize,
        tables: usize,
        table_entries: usize,
        table_bytes: usize,
        sums: usize,
    }

    impl StatsTally {
        fn add(&mut self, stats: &HashMap<FieldId, ScalarStatsAgg>) {
            for agg in stats.values() {
                self.columns += 1;
                let all_null = agg.all_null();
                if all_null {
                    self.all_null += 1;
                }
                self.bounds_value_bytes +=
                    bound_value_bytes(&agg.min) + bound_value_bytes(&agg.max);
                self.bounds_array_bytes +=
                    agg.min.get_array_memory_size() + agg.max.get_array_memory_size();
                if agg.hll.is_some() {
                    self.sketches += 1;
                    if all_null {
                        self.sketches_on_null_columns += 1;
                    }
                }
                if agg.sum.is_some() {
                    self.sums += 1;
                }
                if let Some(table) = &agg.value_counts {
                    self.tables += 1;
                    for (value, _) in table.entries() {
                        self.table_entries += 1;
                        self.table_bytes += size_of::<(ScalarValue, u64)>() + scalar_payload(value);
                    }
                }
            }
        }

        fn report(&self, what: &str) {
            eprintln!(
                "{what}: {} column stats ({} null throughout); bounds {} KiB as values, {} MiB as \
                 the arrays report; {} sketches ({} MiB, {} on null columns); {} value tables, \
                 {} entries ({} MiB); {} sums",
                self.columns,
                self.all_null,
                self.bounds_value_bytes / 1024,
                self.bounds_array_bytes / BYTES_PER_MIB,
                self.sketches,
                self.sketches * HLL_BYTES / BYTES_PER_MIB,
                self.sketches_on_null_columns,
                self.tables,
                self.table_entries,
                self.table_bytes / BYTES_PER_MIB,
                self.sums,
            );
        }
    }

    /// What a handle's manifest holds, per superfile and per part: the
    /// column stats, sketches, value tables, blooms and physical schemas, as
    /// counts and bytes. Never a value.
    fn report_handle_components(manifest: &ManifestSnapshot) {
        let entries = &manifest.superfiles;
        eprintln!("{} superfiles in the flat view", entries.len());
        // The sections the entries read from, each once, as they stand
        // before the tally below decodes every group of them.
        let mut sections: HashMap<usize, usize> = HashMap::new();
        for entry in entries.iter() {
            if let Some(section) = entry.scalar_stats.section() {
                sections
                    .entry(Arc::as_ptr(section) as usize)
                    .or_insert_with(|| section.resident_bytes());
            }
        }
        eprintln!(
            "summaries sections: {} distinct, {} MiB resident before the tally",
            sections.len(),
            sections.values().sum::<usize>() / BYTES_PER_MIB
        );
        let mut per_superfile = StatsTally::default();
        let mut blooms = 0usize;
        let mut bloom_bytes = 0usize;
        let mut range_bytes = 0usize;
        let mut schemas: HashSet<usize> = HashSet::new();
        let mut schema_fields = 0usize;
        for entry in entries.iter() {
            per_superfile.add(&entry.scalar_stats.map());
            for summary in entry.fts_summary.values() {
                if let Some(bloom) = &summary.term_bloom {
                    blooms += 1;
                    bloom_bytes += bloom.to_bytes().len();
                }
                if let Some((lo, hi)) = &summary.term_range {
                    range_bytes += lo.len() + hi.len();
                }
            }
            if let Some(schema) = &entry.physical_schema
                && schemas.insert(Arc::as_ptr(schema) as usize)
            {
                schema_fields += schema.columns().len();
            }
        }
        per_superfile.report("flat view, all superfiles");
        let decoded: usize = entries
            .iter()
            .filter_map(|entry| entry.scalar_stats.section())
            .map(|section| (Arc::as_ptr(section) as usize, section.resident_bytes()))
            .collect::<HashMap<_, _>>()
            .values()
            .sum();
        eprintln!(
            "summaries sections: {} MiB resident with every group decoded",
            decoded / BYTES_PER_MIB
        );
        eprintln!(
            "flat view: {blooms} blooms ({} MiB), term ranges {} KiB, {} distinct physical \
             schemas holding {schema_fields} fields",
            bloom_bytes / BYTES_PER_MIB,
            range_bytes / 1024,
            schemas.len()
        );

        if let Some(list) = &manifest.list {
            let mut per_part = StatsTally::default();
            let mut part_blooms = 0usize;
            let mut part_bloom_bytes = 0usize;
            for part in &list.parts {
                per_part.add(&part.scalar_stats_agg);
                for summary in part.fts_summary_agg.values() {
                    if let Some(bloom) = &summary.term_bloom {
                        part_blooms += 1;
                        part_bloom_bytes += bloom.to_bytes().len();
                    }
                }
            }
            eprintln!("list: {} parts", list.parts.len());
            per_part.report("list rollups, all parts");
            eprintln!(
                "list rollups: {part_blooms} blooms ({} MiB)",
                part_bloom_bytes / BYTES_PER_MIB
            );
        }
    }

    /// When `INFINO_MEASURE_CATALOG` names a `file://` catalog and
    /// `INFINO_MEASURE_TABLE` a table in it, opens the table and prints the
    /// resident set before and after, then what the handle holds by
    /// component. Without the variables it does nothing.
    #[test]
    fn a_handle_s_manifest_memory_by_component() {
        let (Some(catalog), Some(table)) = (var_os(MEASURE_CATALOG_ENV), var_os(MEASURE_TABLE_ENV))
        else {
            return;
        };
        let catalog = catalog.to_string_lossy().to_string();
        let table = table.to_string_lossy().to_string();
        let before = resident_mib();
        let connection = connect(&catalog).expect("connect");
        let handle = connection.open_table_handle(&table).expect("open");
        report_resident(&table, before);
        report_handle_components(&handle.manifest_snapshot());
    }

    /// The synthetic wide table: the column mix of an event log with a few
    /// thousand flag and attribute columns, mostly null in any one commit,
    /// and a handful of prose columns, so a handle's resident cost can be
    /// measured per superfile with no data from outside the test.
    const WIDE_TABLE: &str = "wide";
    const WIDE_FLAG_COLUMNS: usize = 2_700;
    const WIDE_ATTRIBUTE_COLUMNS: usize = 1_200;
    const WIDE_PROSE_COLUMNS: usize = 14;
    /// Rows in each commit.
    const WIDE_ROWS_PER_COMMIT: usize = 1_100;
    /// One flag or attribute column in this many is set in a given commit;
    /// the rest are null throughout that superfile.
    const WIDE_ACTIVE_ONE_IN: usize = 3;
    /// Distinct attribute values, under the exact value-table cap.
    const WIDE_ATTRIBUTE_VALUES: usize = 32;
    /// Distinct prose words, and words in a prose cell.
    const WIDE_VOCABULARY: usize = 2_000;
    const WIDE_WORDS_PER_CELL: usize = 12;
    /// Fibonacci hashing multiplier: spreads a row and column index over the
    /// value space deterministically.
    const WIDE_MIX: usize = 2_654_435_761;
    /// Commits the wide-table measurement runs; unset, it does not run.
    const MEASURE_WIDE_COMMITS_ENV: &str = "INFINO_MEASURE_WIDE_COMMITS";
    /// Largest files the wide-table measurement lists.
    const WIDE_LARGEST_FILES: usize = 6;

    fn wide_mix(a: usize, b: usize) -> usize {
        a.wrapping_mul(WIDE_MIX).wrapping_add(b)
    }

    fn wide_schema() -> Arc<Schema> {
        let mut fields =
            Vec::with_capacity(WIDE_FLAG_COLUMNS + WIDE_ATTRIBUTE_COLUMNS + WIDE_PROSE_COLUMNS);
        for i in 0..WIDE_FLAG_COLUMNS {
            fields.push(Field::new(format!("flag_{i}"), DataType::Boolean, true));
        }
        for i in 0..WIDE_ATTRIBUTE_COLUMNS {
            fields.push(Field::new(format!("attr_{i}"), DataType::Utf8, true));
        }
        for i in 0..WIDE_PROSE_COLUMNS {
            fields.push(Field::new(format!("prose_{i}"), DataType::LargeUtf8, true));
        }
        Arc::new(Schema::new(fields))
    }

    /// The batch of one commit: a third of the flag and attribute columns
    /// set, the rest null throughout, and every prose cell a dozen words.
    fn wide_batch(schema: &Arc<Schema>, commit: usize) -> RecordBatch {
        let rows = WIDE_ROWS_PER_COMMIT;
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
        for c in 0..WIDE_FLAG_COLUMNS {
            let active = (c + commit).is_multiple_of(WIDE_ACTIVE_ONE_IN);
            let values: Vec<Option<bool>> = (0..rows)
                .map(|row| active.then(|| wide_mix(row, c).is_multiple_of(2)))
                .collect();
            columns.push(Arc::new(BooleanArray::from(values)));
        }
        for c in 0..WIDE_ATTRIBUTE_COLUMNS {
            let active = (c + commit).is_multiple_of(WIDE_ACTIVE_ONE_IN);
            let values: Vec<Option<String>> = (0..rows)
                .map(|row| {
                    active.then(|| format!("value_{}", wide_mix(row, c) % WIDE_ATTRIBUTE_VALUES))
                })
                .collect();
            columns.push(Arc::new(StringArray::from(values)));
        }
        for c in 0..WIDE_PROSE_COLUMNS {
            let values: Vec<String> = (0..rows)
                .map(|row| {
                    (0..WIDE_WORDS_PER_CELL)
                        .map(|j| {
                            format!(
                                "word{}",
                                wide_mix(wide_mix(row, c), j + commit) % WIDE_VOCABULARY
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect();
            columns.push(Arc::new(LargeStringArray::from(values)));
        }
        RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
    }

    /// Every file under `root` with its size.
    fn files_under(root: &Path, out: &mut Vec<(PathBuf, u64)>) {
        let Ok(entries) = read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                files_under(&path, out);
            } else if let Ok(meta) = entry.metadata() {
                out.push((path, meta.len()));
            }
        }
    }

    fn is_manifest_list(path: &Path) -> bool {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("manifest-") && name.ends_with(".json"))
    }

    /// Bytes of the newest manifest list under `root`.
    fn newest_manifest_list_bytes(root: &Path) -> u64 {
        let mut files = Vec::new();
        files_under(root, &mut files);
        files
            .into_iter()
            .filter(|(path, _)| is_manifest_list(path))
            .max_by(|a, b| a.0.cmp(&b.0))
            .map(|(_, bytes)| bytes)
            .unwrap_or(0)
    }

    /// What the table is on disk: bytes per kind of file, and the largest
    /// files.
    fn report_table_files(root: &Path) {
        let mut files = Vec::new();
        files_under(root, &mut files);
        let (mut lists, mut superfiles, mut other) = (0u64, 0u64, 0u64);
        let (mut n_lists, mut n_superfiles, mut n_other) = (0usize, 0usize, 0usize);
        for (path, bytes) in &files {
            let name = path.to_string_lossy();
            if is_manifest_list(path) {
                lists += bytes;
                n_lists += 1;
            } else if name.ends_with(".sf.parquet") {
                superfiles += bytes;
                n_superfiles += 1;
            } else {
                other += bytes;
                n_other += 1;
            }
        }
        eprintln!(
            "on disk: {n_lists} manifest lists {} MiB; {n_superfiles} superfiles {} MiB; \
             {n_other} other files {} MiB",
            lists / BYTES_PER_MIB as u64,
            superfiles / BYTES_PER_MIB as u64,
            other / BYTES_PER_MIB as u64
        );
        files.sort_by_key(|file| Reverse(file.1));
        for (path, bytes) in files.iter().take(WIDE_LARGEST_FILES) {
            let name = path.strip_prefix(root).unwrap_or(path);
            eprintln!("  {} KiB  {}", bytes / 1024, name.display());
        }
    }

    /// With `INFINO_MEASURE_WIDE_COMMITS=<n>`, builds the synthetic wide
    /// table in a temporary `file://` catalog with `n` commits and prints
    /// the resident set after each commit and the size of the manifest list
    /// it wrote, then what a fresh handle on the table holds, by component,
    /// and what the table is on disk. Without the variable it does nothing.
    #[test]
    fn a_wide_table_s_resident_cost_per_superfile() {
        let Some(commits) = var_os(MEASURE_WIDE_COMMITS_ENV) else {
            return;
        };
        let commits: usize = commits
            .to_string_lossy()
            .parse()
            .expect("a number of commits");
        let dir = TempDir::new().expect("tempdir");
        let uri = format!("file://{}", dir.path().display());
        let schema = wide_schema();
        let mut indexes = IndexSpec::new();
        for i in 0..WIDE_PROSE_COLUMNS {
            indexes = indexes.fts(format!("prose_{i}"));
        }
        let before = resident_mib();
        let connection = connect(&uri).expect("connect");
        let table = connection
            .create_table(WIDE_TABLE, Arc::clone(&schema), indexes)
            .expect("create");
        eprintln!(
            "wide table: {} columns, {WIDE_ROWS_PER_COMMIT} rows a commit; resident {before} MiB \
             before",
            schema.fields().len()
        );
        for commit in 0..commits {
            let batch = wide_batch(&schema, commit);
            let built = resident_mib();
            let started = Instant::now();
            table.append(&batch, None).expect("append");
            drop(batch);
            let seconds = started.elapsed().as_secs_f64();
            eprintln!(
                "commit {}: {seconds:.1} s; resident {built} MiB with the batch built, {} MiB \
                 after; list {} KiB",
                commit + 1,
                resident_mib(),
                newest_manifest_list_bytes(dir.path()) / 1024
            );
        }
        drop(table);
        drop(connection);
        purge_allocator();
        let closed = resident_mib();
        let connection = connect(&uri).expect("connect");
        let handle = connection.open_table_handle(WIDE_TABLE).expect("open");
        report_resident("fresh handle", closed);
        report_handle_components(&handle.manifest_snapshot());
        report_table_files(dir.path());
    }

    /// Persist one part (two entries) + a list referencing it + the pointer.
    /// `slow_ref` optionally stamps the list's slow-CAS section, letting the
    /// hydration tests choose a valid ref, a corrupt one, or none.
    async fn persist_two_entry_table(
        storage: &Arc<dyn StorageProvider>,
        slow_ref: Option<(String, ContentHash)>,
    ) -> Vec<Arc<SuperfileEntry>> {
        let entries = vec![
            make_superfile_entry(100, hash_bucket_0_pk()),
            make_superfile_entry(50, hash_bucket_0_pk()),
        ];
        let part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: entries.clone(),
        };
        let pw = write_manifest_part(storage.as_ref(), &part)
            .await
            .expect("write part");
        let (slow_uri, slow_hash) = match slow_ref {
            Some((u, h)) => (Some(u), Some(h)),
            None => (None, None),
        };
        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 1,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
            },
            vector_index_storage_prefix: None,
            companions: Default::default(),
            deleted_user_ids_inline: None,
            slow_vector_state_uri: slow_uri,
            slow_vector_state_content_hash: slow_hash,
            slow_vector_state_centroids: None,
            slow_vector_state_graphs: None,
            slow_vector_state_centroid_graph: None,
            slow_vector_state_centroid_graph_last: None,
            term_index: None,
            term_index_complete: false,
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 99),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let lw = write_manifest(storage.as_ref(), &list)
            .await
            .expect("write list");
        write_pointer(
            storage.as_ref(),
            &PointerFile {
                manifest_id: 1,
                manifest_uri: lw.uri,
                content_hash: lw.content_hash,
            },
            None,
        )
        .await
        .expect("write pointer");
        entries
    }

    /// Hydration: a list carrying a verified slow-state ref builds the flat
    /// view from the blob with ZERO part loads; the parts stay lazily
    /// loadable for maintenance.
    #[tokio::test]
    async fn load_hydrates_flat_view_from_slow_state_blob() {
        let opts = make_opts();
        let (_dir, storage) = local_storage();
        let entries = vec![
            make_superfile_entry(100, hash_bucket_0_pk()),
            make_superfile_entry(50, hash_bucket_0_pk()),
        ];
        let published = slow_vector_state::write_state(storage.as_ref(), None, &entries, None)
            .await
            .expect("write blob");
        let (blob_uri, blob_hash) = (published.uri, published.content_hash);
        // Rebuild the same membership durably with the ref stamped.
        let (_dir2, storage2) = local_storage();
        let _ = _dir2;
        drop(storage2); // single-storage test; helper writes to `storage`.
        let persisted = persist_two_entry_table(&storage, Some((blob_uri, blob_hash))).await;

        let loaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(opts))
            .await
            .expect("load");
        assert_eq!(loaded.superfiles.len(), 2);
        let want: HashSet<Uuid> = persisted.iter().map(|e| e.superfile_id).collect();
        let got: HashSet<Uuid> = loaded.superfiles.iter().map(|e| e.superfile_id).collect();
        assert_eq!(
            got.len(),
            2,
            "blob-hydrated flat view must carry both entries"
        );
        assert_eq!(want.len(), 2);
        assert_eq!(
            loaded.get_num_parts_loaded(),
            0,
            "hydration must not fetch any manifest part"
        );
        assert!(loaded.slow_vector_state_blob().is_some());
    }

    /// Dim for the routing-hydration fixture summaries.
    const ROUTING_TEST_DIM: usize = 16;
    /// Rot seed for the routing-hydration fixture slabs.
    const ROUTING_TEST_ROT_SEED: u64 = 5;

    /// Stamped entry carrying a one-cell vector summary whose admit slab is
    /// built — the shape drain-published entries have at republish time.
    fn make_summary_entry(docs: u64) -> Arc<SuperfileEntry> {
        let base = make_superfile_entry(docs, hash_bucket_0_pk());
        let mut entry = (*base).clone();
        let mut flat = vec![0.0f32; 2 * ROUTING_TEST_DIM];
        flat[0] = 1.0;
        flat[ROUTING_TEST_DIM + 1] = -1.0;
        let clusters = ClusterCentroids::from_fp32(2, ROUTING_TEST_DIM as u32, &flat, vec![3, 4]);
        clusters.prewarm_admit_codes(
            &RandomRotation::new(ROUTING_TEST_DIM, ROUTING_TEST_ROT_SEED),
            &BitQuantizer::new(ROUTING_TEST_DIM),
            ROUTING_TEST_ROT_SEED,
        );
        entry.vector_summary.insert(
            fid("emb"),
            VectorSummary {
                centroid: vec![0.5; ROUTING_TEST_DIM],
                cells: vec![CellVectorSummary {
                    cell_id: Some(0),
                    clusters,
                }],
            },
        );
        Arc::new(entry)
    }

    /// Two-object slow-CAS model: the state blob is routing-shaped, so
    /// EVERY consumer — knob on or off — hydrates stripped entries (no
    /// fp32) with the write-time slab seeded; exact centroid scores come
    /// from the published section. The fixture options carry no vector
    /// columns, so the hydration-time strip pass is inert — stripped
    /// entries can only have come from the blob's wire form itself.
    #[tokio::test]
    async fn state_blob_hydrates_stripped_for_all_consumers() {
        let (_dir, storage) = local_storage();
        let entries = vec![make_summary_entry(100), make_summary_entry(50)];
        let published = slow_vector_state::write_state(storage.as_ref(), None, &entries, None)
            .await
            .expect("write blobs");
        persist_two_entry_table(
            &storage,
            Some((published.uri.clone(), published.content_hash)),
        )
        .await;

        let consumer_opts = |knob: bool| {
            Arc::new(
                SupertableOptions::new(simple_schema(), vec![], vec![])
                    .expect("valid options")
                    .with_summary_centroids_from_superfiles(knob),
            )
        };
        let resident = |m: &ManifestSnapshot| {
            m.superfiles
                .iter()
                .map(|e| {
                    let clusters = &e.vector_summary[&fid("emb")].cells[0].clusters;
                    assert!(clusters.admit_codes_built().is_some(), "slab always rides");
                    clusters.vectors_resident()
                })
                .collect::<Vec<bool>>()
        };

        let knob_on = ManifestSnapshot::load(None, Arc::clone(&storage), Some(consumer_opts(true)))
            .await
            .expect("knob-on load");
        assert_eq!(
            resident(&knob_on),
            vec![false, false],
            "the routing-shaped state blob hydrates stripped entries"
        );

        let knob_off =
            ManifestSnapshot::load(None, Arc::clone(&storage), Some(consumer_opts(false)))
                .await
                .expect("knob-off load");
        assert_eq!(
            resident(&knob_off),
            vec![false, false],
            "knob-off hydrates the same routing-shaped blob — fp32 lives in the section"
        );
    }

    /// Persist a one-part table whose entries carry vector summaries. The
    /// part ships in both wire forms; `with_routing` controls whether the
    /// list entry stamps the sibling ref (absent models a pre-sibling
    /// manifest). No slow-state ref, so hydration goes through the part
    /// loader — the user-table shape.
    async fn persist_summary_part_table(storage: &Arc<dyn StorageProvider>, with_routing: bool) {
        let entries = vec![make_summary_entry(100), make_summary_entry(50)];
        let part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: entries,
        };
        let full = part::encode(&part);
        let full_hash = ContentHash::of(&full);
        let routing = part::encode_with_mode(&part, SummaryWireMode::RoutingOnly);
        let routing_hash = ContentHash::of(&routing);
        assert!(
            routing.len() < full.len(),
            "routing part must shed the fp32 payload ({} vs {} bytes)",
            routing.len(),
            full.len()
        );
        write_part_bytes(storage.as_ref(), Bytes::from(full.clone()))
            .await
            .expect("put full part");
        write_part_bytes(storage.as_ref(), Bytes::from(routing.clone()))
            .await
            .expect("put routing part");
        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 1,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: part.part_id,
                uri: part_uri(&full_hash),
                content_hash: full_hash,
                routing: with_routing.then(|| RoutingRef {
                    uri: part_uri(&routing_hash),
                    content_hash: routing_hash,
                }),
                size_bytes_compressed: full.len() as u64,
                size_bytes_uncompressed: full.len() as u64,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let lw = write_manifest(storage.as_ref(), &list)
            .await
            .expect("write list");
        write_pointer(
            storage.as_ref(),
            &PointerFile {
                manifest_id: 1,
                manifest_uri: lw.uri,
                content_hash: lw.content_hash,
            },
            None,
        )
        .await
        .expect("write pointer");
    }

    /// The user-table shape (no slow-state ref, hydration through the part
    /// loader): consumer memory mode loads each part's routing sibling —
    /// summaries arrive stripped with the write-time slab, without
    /// downloading the fp32 payload. Knob-off loads (writers) and knob-on
    /// loads of pre-sibling manifests keep the full part. The fixture
    /// options carry no vector columns, so the strip pass is inert and a
    /// stripped summary can only have come from the routing part.
    #[tokio::test]
    async fn consumer_mode_hydrates_parts_from_routing_sibling() {
        let consumer_opts = |knob: bool| {
            Arc::new(
                SupertableOptions::new(simple_schema(), vec![], vec![])
                    .expect("valid options")
                    .with_summary_centroids_from_superfiles(knob),
            )
        };
        // (fp32 resident, slab present) per entry. The routing wire is the
        // slab's ONLY home now: full-part decodes carry fp32 and no slab
        // (real tables rebuild writer-side slabs in the hydration prewarm;
        // this fixture declares no vector columns, so the prewarm is inert).
        let shape = |m: &ManifestSnapshot| {
            m.superfiles
                .iter()
                .map(|e| {
                    let clusters = &e.vector_summary[&fid("emb")].cells[0].clusters;
                    (
                        clusters.vectors_resident(),
                        clusters.admit_codes_built().is_some(),
                    )
                })
                .collect::<Vec<(bool, bool)>>()
        };

        let (_dir, storage) = local_storage();
        persist_summary_part_table(&storage, true).await;
        let knob_on = ManifestSnapshot::load(None, Arc::clone(&storage), Some(consumer_opts(true)))
            .await
            .expect("knob-on load");
        assert_eq!(
            shape(&knob_on),
            vec![(false, true), (false, true)],
            "knob-on consumer must hydrate stripped entries (slab riding) from the routing part"
        );
        let knob_off =
            ManifestSnapshot::load(None, Arc::clone(&storage), Some(consumer_opts(false)))
                .await
                .expect("knob-off load");
        assert_eq!(
            shape(&knob_off),
            vec![(true, false), (true, false)],
            "knob-off load must keep the full part's resident fp32 (slab rebuilt by prewarm \
             on real tables)"
        );

        // Pre-sibling manifest: knob-on falls back to the full part.
        let (_dir2, storage2) = local_storage();
        persist_summary_part_table(&storage2, false).await;
        let fallback =
            ManifestSnapshot::load(None, Arc::clone(&storage2), Some(consumer_opts(true)))
                .await
                .expect("fallback load");
        assert_eq!(
            shape(&fallback),
            vec![(true, false), (true, false)],
            "knob-on without a routing ref must fall back to the full part"
        );
    }

    /// A user part with no vector summaries encodes the same bytes in both
    /// wire forms, so its routing sibling is the part's own object: the
    /// commit PUTs it once, not twice under one key.
    #[tokio::test]
    async fn a_part_whose_sibling_is_its_own_bytes_is_written_once() {
        let (entry, encoded_part) =
            rebuild_part_and_entry(vec![], vec![make_new_entry(10)], None, false).expect("rebuild");
        let routing = entry.routing.expect("sibling stamped");
        assert_eq!(routing.uri, entry.uri, "no vector summaries: one encoding");
        // The sibling is taken from the full form rather than encoded: it
        // must be the bytes the routing form would encode to.
        assert_eq!(
            part::encode_with_mode(&encoded_part.part, SummaryWireMode::RoutingOnly),
            encoded_part.encoded.as_ref(),
        );
        assert_eq!(entry.content_hash, ContentHash::of(&encoded_part.encoded));
        let keys: Vec<String> = encoded_part.objects().into_iter().map(|(k, _)| k).collect();
        let distinct: HashSet<&String> = keys.iter().collect();
        assert_eq!(distinct.len(), keys.len(), "each object PUT once: {keys:?}");
        assert!(keys.contains(&entry.uri));
    }

    /// Adding a superfile to a part records the term range of every
    /// superfile in it, whatever the entry it replaces recorded: the whole
    /// range, one that leaves out an earlier superfile, or none.
    #[test]
    fn a_rebuilt_part_s_term_range_covers_every_superfile() {
        let with_title_terms = |min: &[u8], max: &[u8]| {
            let mut entry = (*make_new_entry(10)).clone();
            entry.fts_summary.insert(
                fid("title"),
                FtsSummaryAgg {
                    term_range: Some((min.to_vec(), max.to_vec())),
                    ..FtsSummaryAgg::default()
                },
            );
            Arc::new(entry)
        };
        let old = vec![
            with_title_terms(b"apple", b"fig"),
            with_title_terms(b"kiwi", b"mango"),
        ];
        let (written, _) =
            rebuild_part_and_entry(vec![], old.clone(), None, false).expect("first part");
        let whole = Arc::clone(&written.fts_summary_agg);
        let narrow = Arc::new(old[1].fts_summary.clone().into_iter().collect());
        for recorded in [whole, narrow, Arc::default()] {
            let mut base = written.clone();
            base.fts_summary_agg = recorded;
            let (rebuilt, _) = rebuild_part_and_entry(
                old.clone(),
                vec![with_title_terms(b"quince", b"zebra")],
                Some(&base),
                false,
            )
            .expect("rebuild");
            assert_eq!(
                rebuilt.fts_summary_agg[&fid("title")].term_range,
                Some((b"apple".to_vec(), b"zebra".to_vec())),
                "recorded before: {:?}",
                base.fts_summary_agg
            );
        }
    }

    /// A part with vector summaries encodes a slimmer routing form, so its
    /// sibling is an object of its own: the commit PUTs both.
    #[tokio::test]
    async fn a_part_whose_sibling_differs_writes_both() {
        let (entry, encoded_part) =
            rebuild_part_and_entry(vec![], vec![make_summary_entry(10)], None, false)
                .expect("rebuild");
        let routing = entry.routing.expect("sibling stamped");
        assert_ne!(routing.uri, entry.uri, "vector summaries: two encodings");
        // Each object is keyed by the hash of the bytes written under it.
        for (key, bytes) in encoded_part.objects() {
            if key.starts_with(commit::MANIFEST_PARTS_DIR) {
                assert_eq!(key, part_uri(&ContentHash::of(&bytes)));
            }
        }
        let keys: Vec<String> = encoded_part.objects().into_iter().map(|(k, _)| k).collect();
        assert!(keys.contains(&entry.uri), "the part is written: {keys:?}");
        assert!(
            keys.contains(&routing.uri),
            "the sibling is written: {keys:?}"
        );
    }

    /// [`rebuild_part_and_entry`] stamps the routing sibling on USER
    /// manifests: the entry's ref addresses exactly the sibling bytes
    /// returned for the commit PUT. Hidden (VectorCell) manifests write
    /// the part routing-shaped and skip the sibling entirely — the
    /// primary IS the slim form and fp32 lives in the slow-CAS section.
    #[tokio::test]
    async fn rebuild_part_and_entry_stamps_routing_sibling() {
        let (entry, encoded_part) =
            rebuild_part_and_entry(vec![], vec![make_summary_entry(10)], None, false)
                .expect("rebuild");
        let routing = entry.routing.expect("sibling stamped");
        let routing_encoded = encoded_part
            .routing_encoded
            .as_ref()
            .expect("user part carries sibling bytes");
        assert_eq!(
            routing.content_hash,
            ContentHash::of(routing_encoded),
            "entry ref must address the returned sibling bytes"
        );
        assert_eq!(routing.uri, part_uri(&routing.content_hash));
        assert_eq!(entry.content_hash, ContentHash::of(&encoded_part.encoded));
        assert!(
            routing_encoded.len() < encoded_part.encoded.len(),
            "sibling must shed the fp32 payload"
        );

        let (hidden_entry, hidden_encoded) =
            rebuild_part_and_entry(vec![], vec![make_summary_entry(10)], None, true)
                .expect("rebuild");
        assert!(
            hidden_entry.routing.is_none(),
            "hidden part must not stamp a sibling — its primary is routing-shaped"
        );
        assert!(
            hidden_encoded.routing_encoded.is_none(),
            "hidden part must not carry sibling bytes"
        );
        assert!(
            hidden_encoded.encoded.len() < encoded_part.encoded.len(),
            "hidden primary must shed the fp32 payload ({} vs {} bytes)",
            hidden_encoded.encoded.len(),
            encoded_part.encoded.len()
        );

        // A user part sections its statistics; a hidden part keeps them
        // inline, in the part and in its entries.
        assert!(entry.summaries.is_some() && encoded_part.summaries.is_some());
        assert!(
            encoded_part.part.superfiles[0]
                .scalar_stats
                .section()
                .is_some()
        );
        assert!(hidden_entry.summaries.is_none() && hidden_encoded.summaries.is_none());
        assert!(
            hidden_encoded.part.superfiles[0]
                .scalar_stats
                .section()
                .is_none()
        );
    }

    /// A column's statistics for the sectioning tests: a few integers.
    fn sectioned_stats(values: Vec<i64>) -> ScalarStatsAgg {
        let column: ArrayRef = Arc::new(Int64Array::from(values));
        ScalarStatsAgg::from_column(&column).expect("integer statistics")
    }

    /// A commit moves its entries' per-column statistics into the part's
    /// summaries section: the part carries none, the handle's entries
    /// read their row of the section, and a fresh load does the same.
    #[tokio::test]
    async fn a_commit_sections_its_entries_statistics_and_a_load_reads_them() {
        let opts = make_opts();
        let (_dir, storage) = local_storage();
        let amount = fid("amount");
        let first_stats = sectioned_stats(vec![3, 9, 4]);
        let second_stats = sectioned_stats(vec![10, 20]);
        let mut first = (*make_new_entry(3)).clone();
        first.scalar_stats = ScalarStats::Inline(HashMap::from([(amount, first_stats.clone())]));
        let mut second = (*make_new_entry(2)).clone();
        second.scalar_stats = ScalarStats::Inline(HashMap::from([(amount, second_stats.clone())]));
        let entries = vec![Arc::new(first), Arc::new(second)];

        let (committed, parts) = ManifestSnapshot::empty(Arc::clone(&opts))
            .update(&entries, &[])
            .await
            .expect("update");
        assert_eq!(parts.len(), 1);
        let (section_bytes, section_hash) = parts[0]
            .summaries
            .clone()
            .expect("a user part has a section");
        assert_eq!(section_hash, ContentHash::of(&section_bytes));
        let listed = &committed.get_all_list_entries()[0];
        let reference = listed
            .summaries
            .clone()
            .expect("the list names the section");
        assert_eq!(reference.uri, summaries_uri(&section_hash));
        assert_eq!(reference.content_hash, section_hash);

        // The part carries no statistics; the entries read the section.
        let decoded = part::decode(&parts[0].encoded, &LegacyNames::none()).expect("decode part");
        for entry in &decoded.superfiles {
            assert!(
                entry.scalar_stats.is_empty(),
                "the part holds no statistics"
            );
        }
        let in_memory = committed.get_all_superfiles();
        assert!(
            in_memory
                .iter()
                .all(|entry| entry.scalar_stats.section().is_some())
        );
        assert_eq!(
            in_memory[0].scalar_stats.get(amount),
            Some(first_stats.clone())
        );
        assert_eq!(
            in_memory[1].scalar_stats.get(amount),
            Some(second_stats.clone())
        );

        // Published and loaded fresh, the same.
        let objects: Vec<(String, Bytes)> = parts.iter().flat_map(|p| p.objects()).collect();
        committed
            .write(storage.as_ref(), None, &objects)
            .await
            .expect("write");
        let (stored, _) = storage
            .get(&reference.uri)
            .await
            .expect("the section is in storage");
        assert_eq!(ContentHash::of(&stored), section_hash);
        let loaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(opts))
            .await
            .expect("load");
        let loaded_entries = loaded.get_all_superfiles();
        assert_eq!(loaded_entries.len(), 2);
        assert!(
            loaded_entries
                .iter()
                .all(|entry| entry.scalar_stats.section().is_some())
        );
        assert_eq!(
            loaded_entries[0].scalar_stats.get(amount),
            Some(first_stats)
        );
        assert_eq!(
            loaded_entries[1].scalar_stats.get(amount),
            Some(second_stats)
        );
        assert!(loaded_entries[0].scalar_stats.get(fid("absent")).is_none());
    }

    /// Commit two entries with statistics and publish them, as the
    /// sectioning tests do: the storage, the options and the section the
    /// list names.
    async fn published_sectioned_table() -> (
        TempDir,
        Arc<dyn StorageProvider>,
        Arc<SupertableOptions>,
        SummariesRef,
    ) {
        let opts = make_opts();
        let (dir, storage) = local_storage();
        let (committed, objects) = sectioned_snapshot(&opts).await;
        committed
            .write(storage.as_ref(), None, &objects)
            .await
            .expect("write");
        let reference = committed.get_all_list_entries()[0]
            .summaries
            .clone()
            .expect("the list names the section");
        (dir, storage, opts, reference)
    }

    /// A snapshot of two parts whose statistics go to summaries sections, and
    /// the objects its commit writes.
    async fn sectioned_snapshot(
        opts: &Arc<SupertableOptions>,
    ) -> (ManifestSnapshot, Vec<(String, Bytes)>) {
        let amount = fid("amount");
        let mut first = (*make_new_entry(3)).clone();
        first.scalar_stats =
            ScalarStats::Inline(HashMap::from([(amount, sectioned_stats(vec![3, 9, 4]))]));
        let mut second = (*make_new_entry(2)).clone();
        second.scalar_stats =
            ScalarStats::Inline(HashMap::from([(amount, sectioned_stats(vec![10, 20]))]));
        let entries = vec![Arc::new(first), Arc::new(second)];
        let (committed, parts) = ManifestSnapshot::empty(Arc::clone(opts))
            .update(&entries, &[])
            .await
            .expect("update");
        let objects = parts.iter().flat_map(|p| p.objects()).collect();
        (committed, objects)
    }

    /// A list offers its parts to the metadata cache to retire, never a
    /// summaries section, which another cache over the same folder may hold
    /// pinned.
    #[tokio::test]
    async fn a_list_never_offers_a_summaries_section_to_retire() {
        let (committed, _) = sectioned_snapshot(&make_opts()).await;
        let list = committed.list.as_ref().expect("a list");
        let listed = listed_objects(list);
        for entry in &list.parts {
            assert!(listed.contains(&entry.content_hash));
            let section = entry.summaries.as_ref().expect("a section");
            assert!(!listed.contains(&section.content_hash));
        }
    }

    /// A list names each part's routing sibling and rollups object besides the part, so once a
    /// newer list stops naming them they leave the metadata cache at the next put.
    #[tokio::test]
    async fn a_parts_routing_sibling_and_rollups_retire_with_it() {
        let (committed, _) = sectioned_snapshot(&make_opts()).await;
        let mut list = committed.list.clone().expect("a list");
        let routing: &'static [u8] = b"routing sibling";
        let rollups: &'static [u8] = b"rollups";
        list.parts[0].routing = Some(RoutingRef {
            uri: "routing".into(),
            content_hash: ContentHash::of(routing),
        });
        list.parts[0].rollups = RollupsAt::Stored(RollupsRef {
            uri: "rollups".into(),
            content_hash: ContentHash::of(rollups),
            size_bytes: rollups.len() as u64,
        });
        let dir = TempDir::new().expect("tempdir");
        let cache = MetadataDiskCache::new(dir.path().to_path_buf(), 1 << 20, None).expect("cache");
        for bytes in [routing, rollups] {
            assert!(
                cache
                    .put(ContentHash::of(bytes), Bytes::from_static(bytes))
                    .await
            );
        }
        cache.note_listed(1, listed_objects(&list));

        let mut newer = list.clone();
        newer.parts[0].routing = None;
        newer.parts[0].rollups = RollupsAt::Inline;
        cache.note_listed(2, listed_objects(&newer));
        let next: &'static [u8] = b"a later part";
        assert!(
            cache
                .put(ContentHash::of(next), Bytes::from_static(next))
                .await
        );

        for (bytes, what) in [(routing, "routing sibling"), (rollups, "rollups")] {
            assert!(
                !cache.contains(&ContentHash::of(bytes)),
                "the replaced {what} went"
            );
        }
    }

    /// Room for every part and section of the test tables in a metadata
    /// cache.
    const SECTION_TEST_CACHE_BUDGET_BYTES: u64 = 1 << 20;
    /// A field id no test table has.
    const NO_SUCH_COLUMN: FieldId = FieldId(u32::MAX);

    /// The options of [`published_sectioned_table`] with a metadata disk
    /// cache under `dir`, as a table opened with a cache directory has.
    fn opts_with_cache(dir: &TempDir) -> (Arc<SupertableOptions>, Arc<MetadataDiskCache>) {
        let cache = MetadataDiskCache::new(
            dir.path().join("metadata-cache"),
            SECTION_TEST_CACHE_BUDGET_BYTES,
            None,
        )
        .expect("cache");
        let opts = SupertableOptions::new(simple_schema(), vec![], vec![])
            .expect("valid options")
            .with_metadata_disk_cache(Arc::clone(&cache));
        (Arc::new(opts), cache)
    }

    /// A handle with a metadata cache reads a section through it: the
    /// first load fetches the section and hands it to the cache, the next
    /// opens it from the cache's file. Neither holds the section's bytes,
    /// and the second needs the section in storage no more. A handle
    /// without a cache holds no bytes either: it reads the groups back by
    /// range from storage.
    #[tokio::test]
    async fn a_section_is_read_through_the_metadata_cache_and_not_held() {
        let (dir, storage, opts, reference) = published_sectioned_table().await;
        let amount = fid("amount");
        let expected = [
            sectioned_stats(vec![3, 9, 4]),
            sectioned_stats(vec![10, 20]),
        ];
        let (cached_opts, cache) = opts_with_cache(&dir);

        let without_cache = ManifestSnapshot::load(None, Arc::clone(&storage), Some(opts))
            .await
            .expect("load");
        for (row, entry) in without_cache.get_all_superfiles().iter().enumerate() {
            let section = entry.scalar_stats.section().expect("a section");
            assert!(!section.holds_bytes(), "the groups read back from storage");
            assert_eq!(
                entry.scalar_stats.get(amount).as_ref(),
                Some(&expected[row])
            );
        }

        let first =
            ManifestSnapshot::load(None, Arc::clone(&storage), Some(Arc::clone(&cached_opts)))
                .await
                .expect("load");
        assert!(
            cache.contains(&reference.content_hash),
            "the section is in the cache"
        );
        for (row, entry) in first.get_all_superfiles().iter().enumerate() {
            let section = entry.scalar_stats.section().expect("a section");
            assert!(!section.holds_bytes(), "the bytes went to the cache");
            assert_eq!(
                entry.scalar_stats.get(amount).as_ref(),
                Some(&expected[row])
            );
        }

        storage
            .delete(&reference.uri)
            .await
            .expect("delete the section from storage");
        let second = ManifestSnapshot::load(None, Arc::clone(&storage), Some(cached_opts))
            .await
            .expect("the cache serves the section");
        let entries = second.get_all_superfiles();
        let section = entries[0].scalar_stats.section().expect("a section");
        assert!(!section.holds_bytes());
        assert_eq!(section.resident_bytes(), 0, "nothing decoded yet");
        for (row, entry) in entries.iter().enumerate() {
            assert_eq!(
                entry.scalar_stats.get(amount).as_ref(),
                Some(&expected[row])
            );
        }
        assert!(section.resident_bytes() > 0, "the group read is resident");
        assert!(
            section.resident_bytes() < reference.size_bytes as usize,
            "less than the section"
        );
    }

    /// With no metadata cache the open reads only the section's header:
    /// the section object is never read whole, and the groups are read by
    /// range when a statistic first needs them.
    #[tokio::test]
    async fn a_section_open_without_a_cache_reads_only_its_header() {
        let (_dir, storage, opts, reference) = published_sectioned_table().await;
        let amount = fid("amount");
        let expected = [
            sectioned_stats(vec![3, 9, 4]),
            sectioned_stats(vec![10, 20]),
        ];
        let faults = FaultStorage::wrap(Arc::clone(&storage));
        let faulty: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        // A whole GET of the section is what the open used to do; make it
        // fail so a regression cannot hide.
        faults.fail(FaultOp::Get, &reference.uri, 1);
        let loaded = ManifestSnapshot::load(None, faulty, Some(opts))
            .await
            .expect("load");
        assert_eq!(faults.fired(), 0, "the section was read whole at open");

        for (row, entry) in loaded.get_all_superfiles().iter().enumerate() {
            let section = entry.scalar_stats.section().expect("a section");
            assert!(!section.holds_bytes(), "the groups read back from storage");
            assert_eq!(
                entry.scalar_stats.get(amount).as_ref(),
                Some(&expected[row])
            );
        }
        assert_eq!(faults.fired(), 0, "the groups read by range");
    }

    /// A refresh loads again a part a commit let go when a statistics group of
    /// that part failed to read, as a fresh open would, rather than keep its
    /// entries from the flat view without their statistics. A part whose
    /// statistics read stays taken from the flat view.
    #[tokio::test]
    async fn a_refresh_loads_a_seen_part_again_when_its_statistics_did_not_read() {
        /// Commits, one part each, before the handle's own commit lets the
        /// older parts go.
        const COMMITS: u64 = 8;
        let (_dir, storage) = local_storage();
        let faults = FaultStorage::wrap(Arc::clone(&storage));
        let faulty: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let mut opts = SupertableOptions::new(simple_schema(), vec![], vec![])
            .expect("valid options")
            .with_storage(Arc::clone(&faulty));
        opts.target_superfiles_per_part = 1;
        let opts = Arc::new(opts);
        let amount = fid("amount");
        let entry = |docs: u64| {
            let mut entry = (*make_new_entry(docs)).clone();
            entry.scalar_stats = ScalarStats::Inline(HashMap::from([(
                amount,
                sectioned_stats(vec![docs as i64]),
            )]));
            Arc::new(entry)
        };
        let mut committed = ManifestSnapshot::empty(Arc::clone(&opts));
        for docs in 1..=COMMITS {
            committed = commit_entries(committed, &faulty, vec![entry(docs)]).await;
        }
        // Opened as a handle opens, so the groups read back from storage, then
        // its own commit lets the older parts go.
        let opened = ManifestSnapshot::load(None, Arc::clone(&faulty), Some(Arc::clone(&opts)))
            .await
            .expect("open");
        let held = commit_entries(
            opened.with_next_manifest_id_floor(0),
            &faulty,
            vec![entry(COMMITS + 1)],
        )
        .await;
        let parts = held.get_all_list_entries();
        let (unread, read) = (parts[0].part_id, parts[1].part_id);
        assert!(
            held.get_cached_part_by_id(&unread).is_none()
                && held.get_cached_part_by_id(&read).is_none(),
            "the commit lets the older parts go"
        );
        let unread_entry = Arc::clone(&held.get_all_superfiles()[0]);
        faults.fail(FaultOp::GetRange, MANIFEST_SUMMARIES_DIR, usize::MAX);
        faults.fail(FaultOp::Get, MANIFEST_SUMMARIES_DIR, usize::MAX);
        assert!(unread_entry.scalar_stats.get(amount).is_none());
        assert!(faults.fired() > 0, "the statistics group read failed");
        faults.clear();
        assert!(
            unread_entry.scalar_stats.is_unavailable(),
            "the failed read stays recorded until a read works"
        );

        let other = ManifestSnapshot::load(None, Arc::clone(&faulty), Some(Arc::clone(&opts)))
            .await
            .expect("open");
        commit_entries(
            other.with_next_manifest_id_floor(0),
            &faulty,
            vec![entry(COMMITS + 2)],
        )
        .await;
        let refreshed =
            ManifestSnapshot::load(Some(Arc::new(held)), Arc::clone(&faulty), Some(opts))
                .await
                .expect("refresh");
        assert!(
            refreshed.get_cached_part_by_id(&unread).is_some(),
            "the part whose statistics did not read is loaded again"
        );
        assert!(
            refreshed.get_cached_part_by_id(&read).is_none(),
            "a part whose statistics read is taken from the flat view"
        );
        assert!(
            !refreshed.get_all_superfiles()[0]
                .scalar_stats
                .is_unavailable()
        );
        assert_eq!(
            refreshed.get_all_superfiles()[0].scalar_stats.get(amount),
            Some(sectioned_stats(vec![1]))
        );
    }

    /// Publish `entries` on top of `snapshot`, writing the parts the update
    /// encodes and the pointer that names them.
    async fn commit_entries(
        snapshot: ManifestSnapshot,
        storage: &Arc<dyn StorageProvider>,
        entries: Vec<Arc<SuperfileEntry>>,
    ) -> ManifestSnapshot {
        let (committed, parts) = snapshot.update(&entries, &[]).await.expect("update");
        let objects: Vec<(String, Bytes)> = parts.iter().flat_map(|p| p.objects()).collect();
        let etag = read_pointer(storage.as_ref())
            .await
            .expect("read pointer")
            .and_then(|(_, meta)| meta.etag);
        committed
            .write(storage.as_ref(), etag.as_deref(), &objects)
            .await
            .expect("write");
        committed
    }

    /// A commit keeps the open latest part's section resident instead of
    /// writing it to the metadata cache. The next commit therefore reads its
    /// statistics from memory, not back from the cache, and a split releases
    /// the part it sealed while keeping the new latest part's section.
    #[tokio::test]
    async fn the_open_latest_part_section_is_kept_until_the_part_is_sealed() {
        const SUPERFILES_PER_PART: u64 = 2;

        let (dir, storage) = local_storage();
        let cache = MetadataDiskCache::new(
            dir.path().join("metadata-cache"),
            SECTION_TEST_CACHE_BUDGET_BYTES,
            None,
        )
        .expect("cache");
        let mut opts = SupertableOptions::new(simple_schema(), vec![], vec![])
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
            .with_metadata_disk_cache(Arc::clone(&cache));
        opts.target_superfiles_per_part = SUPERFILES_PER_PART;
        let opts = Arc::new(opts);
        let amount = fid("amount");
        let entry = |docs: u64, values: Vec<i64>| {
            let mut entry = (*make_new_entry(docs)).clone();
            entry.scalar_stats =
                ScalarStats::Inline(HashMap::from([(amount, sectioned_stats(values))]));
            Arc::new(entry)
        };

        let first = commit_entries(
            ManifestSnapshot::empty(Arc::clone(&opts)),
            &storage,
            vec![entry(1, vec![1, 2])],
        )
        .await;
        let first_reference = first.get_all_list_entries()[0]
            .summaries
            .clone()
            .expect("first section ref");
        let first_section = first.get_all_superfiles()[0]
            .scalar_stats
            .section()
            .expect("first section")
            .clone();
        assert!(
            first_section.holds_bytes(),
            "the open latest section stays in memory"
        );
        assert!(
            !cache.contains(&first_reference.content_hash),
            "the open latest section is not written to the cache"
        );

        // The second commit rewrites the same open part. Its section must be
        // read from memory, not back from the cache.
        let before = cache.stats();
        let second = commit_entries(first, &storage, vec![entry(1, vec![3, 4])]).await;
        let after = cache.stats();
        assert_eq!(after.n_hits, before.n_hits, "no cache hit on the rewrite");
        assert_eq!(
            after.n_misses, before.n_misses,
            "no cache miss on the rewrite"
        );
        let second_reference = second.get_all_list_entries()[0]
            .summaries
            .clone()
            .expect("second section ref");
        let second_section = second.get_all_superfiles()[0]
            .scalar_stats
            .section()
            .expect("second section")
            .clone();
        assert!(second_section.holds_bytes());
        assert!(!cache.contains(&second_reference.content_hash));

        // A third entry exceeds the part target, so the second part is sealed
        // and the new entries start a fresh latest part.
        let third = commit_entries(second, &storage, vec![entry(1, vec![5, 6])]).await;
        let listed = third.get_all_list_entries();
        assert_eq!(listed.len(), 2, "the open part was sealed beside a new one");
        let sealed_reference = listed[0].summaries.clone().expect("sealed section ref");
        assert_eq!(
            sealed_reference.content_hash, second_reference.content_hash,
            "the sealed part is the one the second commit wrote"
        );
        assert!(
            !second_section.holds_bytes(),
            "the sealed section is released"
        );
        assert!(
            cache.contains(&sealed_reference.content_hash),
            "the sealed section is handed to the cache"
        );
        let open_section = third
            .get_all_superfiles()
            .last()
            .expect("open entry")
            .scalar_stats
            .section()
            .expect("open section")
            .clone();
        let open_reference = listed[1].summaries.clone().expect("open section ref");
        assert!(
            open_section.holds_bytes(),
            "the new open latest section stays in memory"
        );
        assert!(!cache.contains(&open_reference.content_hash));
    }

    /// The same release policy with no metadata cache: the open latest
    /// section stays in memory and a sealed section reads its groups back by
    /// range from storage.
    #[tokio::test]
    async fn the_open_latest_part_section_is_kept_without_a_metadata_cache() {
        const SUPERFILES_PER_PART: u64 = 1;

        let (_dir, storage) = local_storage();
        let mut opts = SupertableOptions::new(simple_schema(), vec![], vec![])
            .expect("valid options")
            .with_storage(Arc::clone(&storage));
        opts.target_superfiles_per_part = SUPERFILES_PER_PART;
        let opts = Arc::new(opts);
        let amount = fid("amount");
        let entry = |docs: u64, values: Vec<i64>| {
            let mut entry = (*make_new_entry(docs)).clone();
            entry.scalar_stats =
                ScalarStats::Inline(HashMap::from([(amount, sectioned_stats(values))]));
            Arc::new(entry)
        };

        let first = commit_entries(
            ManifestSnapshot::empty(Arc::clone(&opts)),
            &storage,
            vec![entry(1, vec![1, 2])],
        )
        .await;
        let first_section = first.get_all_superfiles()[0]
            .scalar_stats
            .section()
            .expect("first section")
            .clone();
        assert!(first_section.holds_bytes());

        let second = commit_entries(first, &storage, vec![entry(1, vec![3, 4])]).await;
        assert_eq!(second.get_all_list_entries().len(), 2);
        assert!(
            !first_section.holds_bytes(),
            "the sealed section reads its groups from storage"
        );
        let open_section = second
            .get_all_superfiles()
            .last()
            .expect("open entry")
            .scalar_stats
            .section()
            .expect("open section")
            .clone();
        assert!(open_section.holds_bytes());
    }

    /// A cache file that is not the section it is named for, as a crash
    /// that renamed a write ahead of its data could leave, is not read as
    /// the section: the loader fetches the section from storage again and
    /// reads its statistics, and caches it anew.
    #[tokio::test]
    async fn a_torn_section_cache_file_is_fetched_from_storage_again() {
        let (dir, storage, _, reference) = published_sectioned_table().await;
        let amount = fid("amount");
        let (cached_opts, cache) = opts_with_cache(&dir);
        drop(
            ManifestSnapshot::load(None, Arc::clone(&storage), Some(Arc::clone(&cached_opts)))
                .await
                .expect("load"),
        );
        let file = dir
            .path()
            .join("metadata-cache")
            .join(format!("part-{}.avro.zst", reference.content_hash.to_hex()));
        let length = std::fs::metadata(&file).expect("cached").len() as usize;
        std::fs::write(&file, vec![0xab; length]).expect("tear the file");

        let reloaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(cached_opts))
            .await
            .expect("load");
        let expected = [
            sectioned_stats(vec![3, 9, 4]),
            sectioned_stats(vec![10, 20]),
        ];
        for (row, entry) in reloaded.get_all_superfiles().iter().enumerate() {
            assert!(entry.scalar_stats.readable());
            assert_eq!(
                entry.scalar_stats.get(amount).as_ref(),
                Some(&expected[row])
            );
        }
        assert!(cache.contains(&reference.content_hash), "cached anew");
        assert_eq!(
            std::fs::read(&file).expect("cached").len(),
            length,
            "the section, not the torn bytes"
        );
    }

    /// A removal rebuilds the part's rollup from the survivors before the
    /// section writer checks that their statistics can be read. A group
    /// read that fails for one row and succeeds on that later check would
    /// leave the rollup without the row's bounds and null count, and the
    /// list-level pruner would skip the part for a value only that row
    /// holds. The rebuild is refused instead.
    #[tokio::test]
    async fn a_rebuild_refuses_a_rollup_folded_from_a_group_that_could_not_be_read() {
        let (_dir, storage, opts, reference) = published_sectioned_table().await;
        let amount = fid("amount");
        let faults = FaultStorage::wrap(Arc::clone(&storage));
        let faulty_storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let loaded = ManifestSnapshot::load(None, faulty_storage, Some(opts))
            .await
            .expect("load");
        let entries = loaded.get_all_superfiles();
        faults.fail(FaultOp::GetRange, &reference.uri, 1);

        assert!(matches!(
            rebuild_part_and_entry(vec![], entries.to_vec(), None, false),
            Err(ManifestError::StatisticsUnavailable { .. })
        ));
        assert_eq!(faults.fired(), 1);

        // The failure is not kept: once the group reads, the same rebuild
        // folds both rows' statistics.
        faults.clear();
        let (entry, _) =
            rebuild_part_and_entry(vec![], entries.to_vec(), None, false).expect("rebuild");
        let stats = entry.scalar_stats_agg.get(&amount).expect("amount rollup");
        let scalar = |a: &ArrayRef| ScalarValue::try_from_array(a, 0).expect("decode");
        assert_eq!(scalar(&stats.min), ScalarValue::Int64(Some(3)));
        assert_eq!(scalar(&stats.max), ScalarValue::Int64(Some(20)));
        assert_eq!(stats.null_count, Some(0));
    }

    /// Superfiles in the part a rebuild re-encodes: several, so a
    /// re-encode that read the part's group once per row would show it.
    const REBUILT_SUPERFILES: i64 = 6;

    /// A rebuild folds the part's rollup and re-encodes its section from
    /// the entries' statistics, row by row. It holds each group for both,
    /// so past the group line, where no group is kept, a group is decoded
    /// once for the part, not once per row, and leaves when the rebuild ends.
    #[tokio::test]
    async fn past_the_group_line_a_rebuild_decodes_a_group_once() {
        let amount = fid("amount");
        let plain: Vec<Arc<SuperfileEntry>> = (0..REBUILT_SUPERFILES)
            .map(|i| {
                let mut entry = (*make_new_entry(2)).clone();
                entry.scalar_stats = ScalarStats::Inline(HashMap::from([(
                    amount,
                    sectioned_stats(vec![i, i + REBUILT_SUPERFILES]),
                )]));
                Arc::new(entry)
            })
            .collect();
        let budget = HeapBudget::with_budget(None);
        budget.set_past_group_line(true);
        let cache = budgeted_cache(budget);
        let (entries, section) = sectioned_through(&cache.cache, &plain).await;

        let (rebuilt, _) = rebuild_part_and_entry(vec![], entries, None, false).expect("rebuild");
        assert_eq!(section.group_decodes(), 1, "one decode for the whole part");
        assert_eq!(
            section.kept_groups(),
            0,
            "the group leaves with the rebuild"
        );
        let stats = rebuilt
            .scalar_stats_agg
            .get(&amount)
            .expect("amount rollup");
        let scalar = |a: &ArrayRef| ScalarValue::try_from_array(a, 0).expect("decode");
        assert_eq!(scalar(&stats.min), ScalarValue::Int64(Some(0)));
        assert_eq!(
            scalar(&stats.max),
            ScalarValue::Int64(Some(2 * REBUILT_SUPERFILES - 1))
        );
    }

    /// `REBUILT_SUPERFILES` entries carrying `amount` from `first` on, as
    /// one section read through `cache`.
    async fn amount_section(cache: &Arc<MetadataDiskCache>, first: i64) -> Arc<SummariesSection> {
        let amount = fid("amount");
        let plain: Vec<Arc<SuperfileEntry>> = (first..first + REBUILT_SUPERFILES)
            .map(|i| {
                let mut entry = (*make_new_entry(2)).clone();
                entry.scalar_stats = ScalarStats::Inline(HashMap::from([(
                    amount,
                    sectioned_stats(vec![i, i + REBUILT_SUPERFILES]),
                )]));
                Arc::new(entry)
            })
            .collect();
        sectioned_through(cache, &plain).await.1
    }

    /// [`amount_section`], with its entries reading it.
    async fn amount_part(
        cache: &Arc<MetadataDiskCache>,
        first: i64,
    ) -> (Vec<Arc<SuperfileEntry>>, Arc<SummariesSection>) {
        let amount = fid("amount");
        let plain: Vec<Arc<SuperfileEntry>> = (first..first + REBUILT_SUPERFILES)
            .map(|i| {
                let mut entry = (*make_new_entry(2)).clone();
                entry.scalar_stats = ScalarStats::Inline(HashMap::from([(
                    amount,
                    sectioned_stats(vec![i, i + REBUILT_SUPERFILES]),
                )]));
                Arc::new(entry)
            })
            .collect();
        sectioned_through(cache, &plain).await
    }

    /// [`REBUILT_SUPERFILES`] entries carrying `amount`, an integer, and `price`, a float, so
    /// their rows sit in two groups, as one section read through `cache`.
    async fn amount_and_price_part(
        cache: &Arc<MetadataDiskCache>,
    ) -> (Vec<Arc<SuperfileEntry>>, Arc<SummariesSection>) {
        let plain: Vec<Arc<SuperfileEntry>> = (0..REBUILT_SUPERFILES)
            .map(|i| {
                let mut entry = (*make_new_entry(2)).clone();
                let price: ArrayRef = Arc::new(Float64Array::from(vec![i as f64]));
                entry.scalar_stats = ScalarStats::Inline(HashMap::from([
                    (fid("amount"), sectioned_stats(vec![i])),
                    (
                        fid("price"),
                        ScalarStatsAgg::from_column(&price).expect("float statistics"),
                    ),
                ]));
                Arc::new(entry)
            })
            .collect();
        sectioned_through(cache, &plain).await
    }

    /// A record of constants of each type a column takes reads back, after its bytes, as the
    /// statistics the columns were built with, in a timezone, a decimal scale, a wide string
    /// and an unsigned integer as much as a flag.
    #[test]
    fn constant_columns_of_every_type_read_back_as_written() {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(BooleanArray::from(vec![false; 3])),
            Arc::new(Int64Array::from(vec![-4; 3])),
            Arc::new(UInt64Array::from(vec![9; 3])),
            Arc::new(StringArray::from(vec!["eu"; 3])),
            Arc::new(LargeStringArray::from(vec!["us"; 3])),
            Arc::new(
                Decimal128Array::from(vec![1234; 3])
                    .with_precision_and_scale(10, 2)
                    .expect("decimal"),
            ),
            Arc::new(TimestampMicrosecondArray::from(vec![7; 3]).with_timezone("+05:30")),
            Arc::new(Int64Array::from(vec![None::<i64>; 3])),
            Arc::new(TimestampMicrosecondArray::from(vec![None; 3]).with_timezone("+05:30")),
            Arc::new(TimestampMicrosecondArray::from(vec![None; 3]).with_timezone("UTC")),
        ];
        let stats: HashMap<FieldId, ScalarStatsAgg> = columns
            .iter()
            .enumerate()
            .map(|(at, column)| {
                let stats = ScalarStatsAgg::from_column(column).expect("statistics");
                (FieldId(at as u32 + 1), stats)
            })
            .collect();
        let written = ConstantColumns::of_stats(&stats, 3).expect("constants");
        let read = ConstantColumns::from_bytes(written.to_bytes().to_vec(), 3);
        for (id, want) in &stats {
            let got = read.get(*id);
            if got.is_none() {
                // Only what the record could rebuild exactly is in it.
                assert!(!written.contains(*id), "{id:?}");
                continue;
            }
            assert_eq!(got, Some(want), "{id:?}");
        }
        assert!(read.contains(FieldId(1)) && read.contains(FieldId(4)));
        // One null in two zones is two groups: equal as values, not as statistics.
        assert!(read.contains(FieldId(9)) && read.contains(FieldId(10)));
    }

    /// A record that does not read back leaves its columns without statistics, which readers
    /// take as "cannot tell", rather than fail the part that carries it.
    #[test]
    fn an_unreadable_constant_record_reads_as_no_constants() {
        let flag = FieldId(1);
        let stats = HashMap::from([(
            flag,
            ScalarStatsAgg::from_column(
                &(Arc::new(BooleanArray::from(vec![false; 2])) as ArrayRef),
            )
            .expect("statistics"),
        )]);
        let good = ConstantColumns::of_stats(&stats, 2).expect("constants");
        assert!(good.contains(flag));
        let mut bytes = good.to_bytes().to_vec();
        let last = bytes.len() - 1;
        bytes.truncate(last);
        let bad = ConstantColumns::from_bytes(bytes, 2);
        assert!(!bad.contains(flag));
        assert_eq!(bad.columns().count(), 0);
        assert!(
            ConstantColumns::from_bytes(b"not a record".to_vec(), 2)
                .groups()
                .is_empty()
        );
    }

    /// A float column one value or null throughout a superfile is never recorded constant: its
    /// statistics keep their section row, which the scan's footer derive reads its bounds from.
    #[test]
    fn a_constant_float_is_not_recorded() {
        let price = fid("price");
        let prices: ArrayRef = Arc::new(Float64Array::from(vec![7.0, 7.0]));
        let stats = ScalarStatsAgg::from_column(&prices).expect("float statistics");
        assert_eq!(stats.constant_value(2), None);
        assert!(ConstantColumns::of_stats(&HashMap::from([(price, stats)]), 2).is_none());
        let null = ScalarStatsAgg::constant(&ScalarValue::Float64(None), 2).expect("null float");
        assert!(ConstantColumns::of_stats(&HashMap::from([(price, null)]), 2).is_none());
    }

    /// Past the group line, a walk whose entries ask for one column, then another, then the first
    /// again decodes each of the section's groups once: within a section it holds every column
    /// asked, not only the last entry's.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_walk_entering_more_columns_decodes_each_group_once() {
        let budget = HeapBudget::with_budget(None);
        budget.set_past_group_line(true);
        let cache = budgeted_cache(budget);
        let (entries, section) = amount_and_price_part(&cache.cache).await;
        let (amount, price) = (fid("amount"), fid("price"));
        assert!(entries.len() > 2, "the first column is asked again");
        let mut walk = SectionWalkHold::default();
        for (at, entry) in entries.iter().enumerate() {
            let column = if at % 2 == 0 { price } else { amount };
            walk.enter_more(entry, &[column]);
            assert!(entry.scalar_stats.column(column).is_some());
        }
        assert_eq!(section.group_decodes(), 2, "each group once");
        assert_eq!(
            section.held_groups(),
            2,
            "both held while the walk is on the section"
        );
        drop(walk);
        assert_eq!(section.held_groups(), 0);
    }

    /// Moving to another section lets the last one's groups go, even when the new entry asks for
    /// no column.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_walk_entering_another_section_lets_the_last_one_go() {
        let budget = HeapBudget::with_budget(None);
        budget.set_past_group_line(true);
        let cache = budgeted_cache(budget);
        let (first, first_section) = amount_and_price_part(&cache.cache).await;
        let (second, _) = amount_part(&cache.cache, REBUILT_SUPERFILES).await;
        let mut walk = SectionWalkHold::default();
        walk.enter_more(&first[0], &[fid("amount"), fid("price")]);
        assert_eq!(first_section.held_groups(), 2);
        walk.enter_more(&second[0], &[]);
        assert_eq!(
            first_section.held_groups(),
            0,
            "the first section's groups go"
        );
    }

    /// Parts a dropped load is over: two per thread a warm-up reads on, so each of its tasks has
    /// a section after the one it is reading.
    const DROPPED_LOAD_PARTS_PER_THREAD: usize = 2;

    /// A real warm-up, or a part's load, dropped while its blocking tasks read: each task finishes
    /// the section it is on and reads no further one, and nothing stays held.
    #[test]
    fn a_load_dropped_mid_read_reads_no_further_section() {
        let amount = fid("amount");
        let threads = available_parallelism().map_or(1, NonZeroUsize::get);
        let count = DROPPED_LOAD_PARTS_PER_THREAD * threads;
        for one_part in [false, true] {
            let runtime = Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("runtime");
            let budget = HeapBudget::with_budget(None);
            let cache = budgeted_cache(budget);
            let (entries, sections) = runtime.block_on(async {
                let mut entries = Vec::new();
                let mut sections = Vec::new();
                for part in 0..count {
                    let first = part as i64 * REBUILT_SUPERFILES;
                    let (part_entries, section) = amount_part(&cache.cache, first).await;
                    entries.extend(part_entries);
                    sections.push(section);
                }
                (entries, sections)
            });
            let gate = Gate::over(&sections);
            runtime.block_on(async {
                let load = async {
                    match one_part {
                        true => drop(
                            load_part_groups(&entries, &[amount], &StopOnDrop::default()).await,
                        ),
                        false => warm_section_groups(&entries, &[amount]).await,
                    }
                };
                let waiting = Arc::clone(&gate);
                let parked = spawn_blocking(move || waiting.wait_for_a_read());
                select! {
                    () = load => panic!("one_part {one_part}: the load ended while parked"),
                    parked = parked => parked.expect("the wait"),
                }
            });
            // The load is dropped, so its stop is raised before any task leaves the gate.
            gate.open();
            // Dropping the runtime waits for its blocking tasks.
            drop(runtime);
            let read = sections
                .iter()
                .filter(|section| section.group_decodes() > 0)
                .count();
            // A load visits the gate after a section it found already read, too.
            assert!(read <= gate.reads(), "one_part {one_part}");
            match one_part {
                true => assert_eq!(read, 1, "the part's one task stopped after one section"),
                false => assert!(
                    read <= count / DROPPED_LOAD_PARTS_PER_THREAD,
                    "each task stopped after one section: {read} of {count}"
                ),
            }
            for section in &sections {
                assert_eq!(section.held_groups(), 0, "one_part {one_part}");
            }
        }
    }

    /// A load's blocking task checks its stop before each section, whose
    /// groups it fetches in one batch: once the statement that started it
    /// is dropped, it fetches and decodes nothing more. Past the group line,
    /// a load of what fits reads nothing: it would keep none of it.
    #[tokio::test]
    async fn a_stopped_load_reads_no_further_section() {
        let amount = fid("amount");
        let budget = HeapBudget::with_budget(None);
        let cache = budgeted_cache(budget);
        let first = amount_section(&cache.cache, 0).await;
        let second = amount_section(&cache.cache, REBUILT_SUPERFILES).await;

        let load = StopOnDrop::default();
        let stop = load.flag();
        let held = hold_sections(from_ref(&first), &[amount], Hold::Everything, &stop);
        assert_eq!(first.group_decodes(), 1, "read while the statement runs");
        drop(load);
        let after = hold_sections(from_ref(&second), &[amount], Hold::Everything, &stop);
        assert_eq!(second.group_decodes(), 0, "nothing read once it is dropped");
        drop((held, after));

        budget.set_past_group_line(true);
        let third = amount_section(&cache.cache, 2 * REBUILT_SUPERFILES).await;
        let fourth = amount_section(&cache.cache, 3 * REBUILT_SUPERFILES).await;
        let stop = AtomicBool::new(false);
        let held = hold_sections(
            &[Arc::clone(&third), Arc::clone(&fourth)],
            &[amount],
            Hold::Nothing,
            &stop,
        );
        assert_eq!(third.group_decodes(), 0, "past the line it reads nothing");
        assert_eq!(fourth.group_decodes(), 0);
        assert_eq!(third.kept_groups(), 0);
        drop(held);
    }

    /// A query path loads the groups of the columns it will read before
    /// it reads them: after the load the section holds those groups
    /// decoded, read back from the cache off the runtime, and the readers
    /// answer from them. A column nobody named is not loaded.
    #[tokio::test]
    async fn the_groups_a_query_names_are_loaded_before_it_reads_them() {
        let (dir, storage, _, _) = published_sectioned_table().await;
        let amount = fid("amount");
        let (cached_opts, _cache) = opts_with_cache(&dir);
        let loaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(cached_opts))
            .await
            .expect("load");
        let entries = loaded.get_all_superfiles();
        let section = Arc::clone(entries[0].scalar_stats.section().expect("a section"));

        warm_section_groups(entries, &[]).await;
        assert_eq!(section.resident_bytes(), 0, "no column, nothing loaded");
        warm_section_groups(entries, &[NO_SUCH_COLUMN]).await;
        assert_eq!(section.resident_bytes(), 0, "a column no group holds");

        assert!(!section.groups_of_read(&[amount]));
        warm_section_groups(entries, &[amount]).await;
        assert!(
            section.groups_of_read(&[amount]),
            "a warm handle loads nothing"
        );
        let loaded_bytes = section.resident_bytes();
        assert!(loaded_bytes > 0, "the column's group is decoded");
        assert_eq!(
            entries[1].scalar_stats.get(amount).as_ref(),
            Some(&sectioned_stats(vec![10, 20]))
        );
        assert_eq!(
            section.resident_bytes(),
            loaded_bytes,
            "the read found the group decoded"
        );
    }

    /// A synchronous reader on a multi-thread runtime's worker loads the
    /// groups of its columns as the async load does; one on a
    /// current-thread runtime, which cannot hand its worker's tasks off,
    /// decodes them where it stands. Either way the groups are read after.
    #[test]
    fn a_synchronous_reader_loads_its_groups_before_it_reads_them() {
        for multi_thread in [true, false] {
            let runtime = match multi_thread {
                true => tokio::runtime::Builder::new_multi_thread(),
                false => tokio::runtime::Builder::new_current_thread(),
            }
            .enable_all()
            .build()
            .expect("runtime");
            runtime.block_on(async {
                let (dir, storage, _, _) = published_sectioned_table().await;
                let amount = fid("amount");
                let (cached_opts, _cache) = opts_with_cache(&dir);
                let loaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(cached_opts))
                    .await
                    .expect("load");
                let entries = loaded.get_all_superfiles();
                let section = Arc::clone(entries[0].scalar_stats.section().expect("a section"));
                assert!(!section.groups_of_read(&[amount]));
                warm_section_groups_blocking(entries, &[amount]);
                assert!(
                    section.groups_of_read(&[amount]),
                    "multi_thread: {multi_thread}"
                );
                assert_eq!(
                    entries[0].scalar_stats.get(amount).as_ref(),
                    Some(&sectioned_stats(vec![3, 9, 4]))
                );
            });
        }
    }

    /// A section whose cache file is gone when its groups are first read
    /// reads as no statistics, and the handle will not write the part
    /// anew from that: a commit refuses to section the entries, and an
    /// append goes beside the part, which keeps its section. A fresh
    /// handle reads the section from storage again.
    #[tokio::test]
    async fn a_section_whose_cache_file_is_gone_is_not_rewritten() {
        let (dir, storage, _, reference) = published_sectioned_table().await;
        let amount = fid("amount");
        let (cached_opts, cache) = opts_with_cache(&dir);
        let loaded =
            ManifestSnapshot::load(None, Arc::clone(&storage), Some(Arc::clone(&cached_opts)))
                .await
                .expect("load");
        let entries = loaded.get_all_superfiles();
        assert!(
            entries
                .iter()
                .all(|entry| !entry.scalar_stats.is_unavailable())
        );

        // Evict the section while the handle is open; nothing has read a
        // group yet.
        cache.remove(&reference.content_hash);
        for entry in entries.iter() {
            assert!(entry.scalar_stats.get(amount).is_none());
            assert!(entry.scalar_stats.is_unavailable());
            assert!(!entry.scalar_stats.readable());
        }
        assert!(matches!(
            section_entries(entries.to_vec(), PartId::new_v4()),
            Err(ManifestError::StatisticsUnavailable { .. })
        ));

        let before = loaded.get_all_list_entries().to_vec();
        let mut third = (*make_new_entry(4)).clone();
        third.scalar_stats =
            ScalarStats::Inline(HashMap::from([(amount, sectioned_stats(vec![30, 40]))]));
        let (committed, parts) = loaded
            .update(&[Arc::new(third)], &[])
            .await
            .expect("the append is not refused");
        let after = committed.get_all_list_entries();
        assert_eq!(after.len(), 2, "a part of its own for the new superfile");
        assert_eq!(after[0].summaries, before[0].summaries);
        assert!(after[1].summaries.is_some());

        let objects: Vec<(String, Bytes)> = parts.iter().flat_map(|p| p.objects()).collect();
        let (_, meta) = read_pointer(storage.as_ref())
            .await
            .expect("read pointer")
            .expect("pointer present");
        let etag = meta.etag.expect("localfs pointer etag");
        committed
            .write(storage.as_ref(), Some(etag.as_str()), &objects)
            .await
            .expect("write");
        let fresh = ManifestSnapshot::load(None, Arc::clone(&storage), Some(cached_opts))
            .await
            .expect("load");
        let fresh_entries = fresh.get_all_superfiles();
        assert_eq!(fresh_entries.len(), 3);
        assert!(
            fresh_entries
                .iter()
                .all(|entry| entry.scalar_stats.get(amount).is_some())
        );
    }

    /// A section that cannot be read — corrupted, or gone — does not keep
    /// the table from opening: the part's superfiles read as having no
    /// statistics, which every prune keeps.
    #[tokio::test]
    async fn a_section_that_cannot_be_read_leaves_the_part_without_statistics() {
        let (_dir, storage, opts, reference) = published_sectioned_table().await;
        let amount = fid("amount");

        storage
            .put_overwrite(&reference.uri, Bytes::from_static(b"not a section"))
            .await
            .expect("corrupt the section");
        let loaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(Arc::clone(&opts)))
            .await
            .expect("a corrupt section does not fail the load");
        let entries = loaded.get_all_superfiles();
        assert_eq!(entries.len(), 2);
        for entry in entries {
            assert!(entry.scalar_stats.section().is_none());
            assert!(entry.scalar_stats.get(amount).is_none());
        }

        storage
            .delete(&reference.uri)
            .await
            .expect("delete the section");
        let loaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(opts))
            .await
            .expect("a missing section does not fail the load");
        assert!(
            loaded
                .get_all_superfiles()
                .iter()
                .all(|entry| entry.scalar_stats.get(amount).is_none())
        );
    }

    /// The sectioned table's options for a handle opened without statistics, whose parts load
    /// lazily, one by one, when `lazy`.
    fn statistics_free_opts(lazy: bool) -> Arc<SupertableOptions> {
        let mut opts = SupertableOptions::new(simple_schema(), vec![], vec![])
            .expect("valid options")
            .without_statistics();
        if lazy {
            opts.eager_load_threshold_parts = 0;
        }
        Arc::new(opts)
    }

    /// A snapshot loaded without statistics reads them in place: every part's entries get their
    /// section rows, whether its parts were loaded at open or are loaded after.
    #[tokio::test]
    async fn a_snapshot_without_statistics_reads_them_in_place_eager_or_lazy() {
        let (_dir, storage, _, _) = published_sectioned_table().await;
        let amount = fid("amount");
        for lazy in [false, true] {
            let loaded = ManifestSnapshot::load(
                None,
                Arc::clone(&storage),
                Some(statistics_free_opts(lazy)),
            )
            .await
            .expect("load");
            assert!(!loaded.statistics_loaded());
            let upgraded = loaded.with_statistics().await.expect("read the statistics");
            assert!(upgraded.statistics_loaded());
            let part_id = upgraded.get_all_list_entries()[0].part_id;
            let part = upgraded.get_part_by_id(part_id).await.expect("part");
            assert!(
                part.superfiles
                    .iter()
                    .all(|entry| entry.scalar_stats.get(amount).is_some()),
                "lazy: {lazy}"
            );
            // An eager snapshot's flat entries are what SQL pruning and aggregates read, so they
            // carry the statistics too, not only the part cache.
            if !lazy {
                let flat = upgraded.get_all_superfiles();
                assert_eq!(flat.len(), part.superfiles.len());
                assert!(
                    flat.iter()
                        .all(|entry| entry.scalar_stats.get(amount).is_some())
                );
            }
        }
    }

    /// A section that cannot be read when a snapshot reads its statistics in place leaves its part
    /// without them, as a load with them would, and does not fail the read.
    #[tokio::test]
    async fn a_section_that_cannot_be_read_in_place_leaves_its_part_without_statistics() {
        let (_dir, storage, _, reference) = published_sectioned_table().await;
        let loaded = ManifestSnapshot::load(
            None,
            Arc::clone(&storage),
            Some(statistics_free_opts(false)),
        )
        .await
        .expect("load");
        storage
            .put_overwrite(&reference.uri, Bytes::from_static(b"not a section"))
            .await
            .expect("corrupt the section");
        let upgraded = loaded
            .with_statistics()
            .await
            .expect("a corrupt section does not fail the read");
        assert!(upgraded.statistics_loaded());
        assert!(
            upgraded
                .get_all_superfiles()
                .iter()
                .all(|entry| entry.scalar_stats.is_unavailable())
        );
    }

    /// A part whose section this handle could not read is never rewritten
    /// from what the handle sees: an append goes to a part of its own,
    /// the old part keeps its section reference, and a commit that would
    /// section the unreadable entries is refused. The statistics are
    /// still there for a handle that reads the section.
    #[tokio::test]
    async fn a_part_whose_section_could_not_be_read_is_not_rewritten() {
        let (_dir, storage, opts, reference) = published_sectioned_table().await;
        let amount = fid("amount");
        let (section_bytes, _) = storage
            .get(&reference.uri)
            .await
            .expect("the section is in storage");
        storage
            .put_overwrite(&reference.uri, Bytes::from_static(b"not a section"))
            .await
            .expect("corrupt the section");
        let loaded = ManifestSnapshot::load(None, Arc::clone(&storage), Some(Arc::clone(&opts)))
            .await
            .expect("a corrupt section does not fail the load");
        let entries = loaded.get_all_superfiles();
        assert!(
            entries
                .iter()
                .all(|entry| entry.scalar_stats.is_unavailable())
        );
        let before = loaded.get_all_list_entries().to_vec();
        assert_eq!(before.len(), 1);

        // A commit over the unreadable entries themselves is refused.
        assert!(matches!(
            section_entries(entries.to_vec(), PartId::new_v4()),
            Err(ManifestError::StatisticsUnavailable { .. })
        ));

        // An append goes beside the part, which carries over untouched.
        let mut third = (*make_new_entry(4)).clone();
        third.scalar_stats =
            ScalarStats::Inline(HashMap::from([(amount, sectioned_stats(vec![30, 40]))]));
        let (committed, parts) = loaded
            .update(&[Arc::new(third)], &[])
            .await
            .expect("the append is not refused");
        let after = committed.get_all_list_entries();
        assert_eq!(after.len(), 2, "a part of its own for the new superfile");
        assert_eq!(after[0].part_id, before[0].part_id);
        assert_eq!(after[0].summaries, before[0].summaries);
        assert_eq!(after[1].n_superfiles, 1);
        assert!(after[1].summaries.is_some());
        assert_eq!(parts.len(), 1);

        // With the section back in storage, a fresh handle reads every
        // statistic the table ever had.
        storage
            .put_overwrite(&reference.uri, section_bytes)
            .await
            .expect("restore the section");
        let objects: Vec<(String, Bytes)> = parts.iter().flat_map(|p| p.objects()).collect();
        let (_, meta) = read_pointer(storage.as_ref())
            .await
            .expect("read pointer")
            .expect("pointer present");
        let etag = meta.etag.expect("localfs pointer etag");
        committed
            .write(storage.as_ref(), Some(etag.as_str()), &objects)
            .await
            .expect("write");
        let fresh = ManifestSnapshot::load(None, Arc::clone(&storage), Some(opts))
            .await
            .expect("load");
        let fresh_entries = fresh.get_all_superfiles();
        assert_eq!(fresh_entries.len(), 3);
        assert!(
            fresh_entries
                .iter()
                .all(|entry| entry.scalar_stats.get(amount).is_some())
        );
    }

    /// The section a part reads must be its own: written for its id, and
    /// holding its superfiles row for row.
    #[test]
    fn a_section_is_checked_against_its_part() {
        let entries = vec![make_summary_entry(10), make_summary_entry(20)];
        let own = PartId::new_v4();
        let (sectioned, bytes) = section_entries(entries.clone(), own).expect("section");
        let (bytes, _) = bytes.expect("a section");
        let section = SummariesSection::parse(bytes).expect("parse");
        let part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: own,
            superfiles: sectioned.clone(),
        };
        assert!(section_matches_part(&section, &part).is_ok());

        let other = ManifestPart {
            part_id: PartId::new_v4(),
            ..part.clone()
        };
        assert!(matches!(
            section_matches_part(&section, &other),
            Err(SummariesError::Malformed(_))
        ));
        let fewer = ManifestPart {
            superfiles: sectioned[..1].to_vec(),
            ..part.clone()
        };
        assert!(section_matches_part(&section, &fewer).is_err());
        let reordered = ManifestPart {
            superfiles: vec![Arc::clone(&sectioned[1]), Arc::clone(&sectioned[0])],
            ..part
        };
        assert!(section_matches_part(&section, &reordered).is_err());
    }

    /// Two rebuilds of the same superfiles write two sections: the part's
    /// id is in the bytes, so the content hashes differ and a rebuild never
    /// names a section an earlier version wrote, which a sweep may be about
    /// to delete. The list entry records the section's size.
    #[test]
    fn a_rebuild_of_the_same_superfiles_writes_a_new_section() {
        let entry = make_summary_entry(10);
        let (first, first_encoded) =
            rebuild_part_and_entry(vec![], vec![Arc::clone(&entry)], None, false).expect("rebuild");
        let (second, _) =
            rebuild_part_and_entry(vec![], vec![entry], None, false).expect("rebuild again");
        let first_section = first.summaries.expect("a section");
        let second_section = second.summaries.expect("a section");
        assert_ne!(first_section.content_hash, second_section.content_hash);
        assert_ne!(first_section.uri, second_section.uri);
        let (bytes, hash) = first_encoded.summaries.expect("section bytes");
        assert_eq!(first_section.content_hash, hash);
        assert_eq!(first_section.size_bytes, bytes.len() as u64);
        assert_eq!(
            SummariesSection::parse(bytes).expect("parse").part_id(),
            Some(first.part_id)
        );
    }

    /// The latest part's section counts toward the split cap with the
    /// part's own bytes: a commit to the part rewrites both, and on a wide
    /// table the section is most of the weight. Here the part alone is
    /// under the cap and the section tips it, so the appended superfile
    /// goes to a fresh part.
    #[tokio::test]
    async fn the_latest_part_splits_when_its_section_reaches_the_size_cap() {
        let (_dir, storage) = local_storage();
        let sf1 = make_superfile_entry(100, hash_bucket_0_pk());
        let sf2 = make_superfile_entry(150, hash_bucket_0_pk());
        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf1.clone(), sf2.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 10_000;
        // One byte past the part's own size: the part alone stays under
        // the cap, the part with its section does not.
        base_opts.part_size_threshold_bytes = pw.size_bytes_compressed + 1;
        let opts = Arc::new(base_opts);

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri.clone(),
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: Some(SummariesRef {
                    uri: summaries_uri(&ContentHash([7u8; 32])),
                    content_hash: ContentHash([7u8; 32]),
                    size_bytes: 1,
                }),
            }],
        };
        let frozen_part_id = pw.part_id;
        let loader = ManifestPartLoader::new(storage, &list);
        let parts = DashMap::new();
        parts.insert(
            pw.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf1, sf2],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let (new_manifest, parts) = old_manifest
            .update(&[make_new_entry(75)], &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();
        assert_eq!(
            list_entries.len(),
            2,
            "the section's bytes put the latest part at its cap; the new superfile goes to a fresh part"
        );
        assert_eq!(parts.len(), 1);
        assert_eq!(list_entries[0].part_id, frozen_part_id);
        assert_eq!(list_entries[1].n_superfiles, 1);
    }

    /// Residency invariant: a refresh whose slow-state ref is unchanged
    /// (list-only churn — here a deleted-ids stamp) reuses the decoded
    /// entries — same `Arc`s, zero part loads, zero blob refetch.
    #[tokio::test]
    async fn refresh_with_unchanged_slow_ref_reuses_entries() {
        let opts = make_opts();
        let (_dir, storage) = local_storage();
        let entries = vec![
            make_superfile_entry(100, hash_bucket_0_pk()),
            make_superfile_entry(50, hash_bucket_0_pk()),
        ];
        let published = slow_vector_state::write_state(storage.as_ref(), None, &entries, None)
            .await
            .expect("write blob");
        let (blob_uri, blob_hash) = (published.uri, published.content_hash);
        persist_two_entry_table(&storage, Some((blob_uri, blob_hash))).await;

        let a = ManifestSnapshot::load(None, Arc::clone(&storage), Some(Arc::clone(&opts)))
            .await
            .expect("load A");
        // List-only churn: stamp deleted-ids (preserves the slow ref) and
        // publish it so the pointer advances past A.
        let (_, meta) = read_pointer(storage.as_ref())
            .await
            .expect("read pointer")
            .expect("pointer present");
        let etag = meta.etag.expect("localfs pointer etag");
        let stamped = a.with_deleted_user_ids(Vec::new());
        stamped
            .write(storage.as_ref(), Some(etag.as_str()), &[])
            .await
            .expect("stamp publish");

        let b = ManifestSnapshot::load(Some(Arc::clone(&a)), Arc::clone(&storage), None)
            .await
            .expect("refresh");
        assert_eq!(b.get_manifest_id(), a.get_manifest_id() + 1);
        assert!(b.slow_vector_state_blob().is_some(), "ref preserved");
        assert_eq!(b.superfiles.len(), a.superfiles.len());
        for (be, ae) in b.superfiles.iter().zip(a.superfiles.iter()) {
            assert!(
                Arc::ptr_eq(be, ae),
                "unchanged ref must reuse the SAME decoded entries — \
                 the centroid state never leaves memory on list-only churn"
            );
        }
        assert_eq!(
            b.get_num_parts_loaded(),
            0,
            "refresh with unchanged ref must not fetch parts"
        );
    }

    /// A list that carries a slow-state ref whose blob is missing or
    /// corrupt is a CORRUPT manifest: the load must raise
    /// [`ManifestLoadError::SlowStateHydration`] — never silently degrade
    /// to the part fan. (The old quiet fallback concealed hydration
    /// defects behind normal-looking, slower opens.)
    #[tokio::test]
    async fn load_with_corrupt_slow_ref_raises_hydration_error() {
        let opts = make_opts();
        let (_dir, storage) = local_storage();
        let bogus = (
            "slow-vector-state/state-missing.bin".to_string(),
            ContentHash([9u8; 32]),
        );
        persist_two_entry_table(&storage, Some(bogus)).await;

        let err = ManifestSnapshot::load(None, Arc::clone(&storage), Some(opts))
            .await
            .expect_err("corrupt slow-state ref must fail the load loudly");
        assert!(
            matches!(err, ManifestLoadError::SlowStateHydration(_)),
            "expected SlowStateHydration, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn update_add_to_existing_partition_rewrites_part() {
        // Adding a new entry to the single existing part rewrites it in place.
        let opts = make_opts();

        let (_dir, storage) = local_storage();

        let old_superfile = make_superfile_entry(100, hash_bucket_0_pk());
        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![old_superfile.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 1,
                id_range: (0, 99),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let loader = ManifestPartLoader::new(storage, &list);

        let parts = DashMap::new();
        parts.insert(
            pw.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![old_superfile],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // Add new entry to the SAME partition (not a new/cold partition)
        let new_entry = make_new_entry(50);
        let new_entries = vec![new_entry];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Should have 1 list entry (rewritten old one)
        assert_eq!(list_entries.len(), 1);
        // Should have 1 new part (the rewritten one)
        assert_eq!(parts.len(), 1);

        assert_eq!(list_entries[0].n_superfiles, 2);

        // Part should have combined superfiles
        assert_eq!(parts[0].part.superfiles.len(), 2);
        let total_docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 150);
    }

    #[tokio::test]
    async fn update_leaves_unchanged_parts_untouched() {
        // Start with three parts, two superfiles each, forming one table-level
        // lineage in list order: [part_0, part_1, part_2]. New entries append to
        // the LAST part (the latest), which here has room for one more superfile
        // (target = 3, so 2 + 1 = 3 stays within target → rewrite, no split). We
        // commit a single new superfile. After update ONLY the last part
        // changes; the two earlier parts must carry over byte-for-byte — same
        // part_id, uri, and content_hash — and must NOT be re-emitted into
        // `parts_to_write` (no re-encode, no PUT).
        const SUPERFILES_PER_PART: u64 = 2;
        const TARGET_SUPERFILES_PER_PART: u64 = 3;

        let (_dir, storage) = local_storage();

        // Attach storage so the manifests `update` derives also carry
        // a loader — the second (removal) phase loads carried-over parts
        // (part_0, part_1) back from storage.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = TARGET_SUPERFILES_PER_PART;
        let opts = Arc::new(base_opts.with_storage(storage.clone()));

        let pk_a = hash2_pk(0);
        let pk_b = hash2_pk(1);

        // Helper: build a 2-superfile part for a partition and persist it.
        async fn two_superfile_part(
            storage: &dyn StorageProvider,
            pk: &[u8],
            hint: u32,
            docs: [u64; 2],
        ) -> (ManifestPart, PartWriteResult) {
            let part = ManifestPart {
                format_version: part::FORMAT_VERSION.into(),
                part_id: PartId::new_v4(),
                superfiles: vec![
                    make_superfile_entry_hinted(docs[0], pk.to_vec(), hint),
                    make_superfile_entry_hinted(docs[1], pk.to_vec(), hint),
                ],
            };
            let pw = write_manifest_part(storage, &part)
                .await
                .expect("write part");
            (part, pw)
        }

        let (part_a_old, pw_a_old) =
            two_superfile_part(storage.as_ref(), &pk_a, 0, [100, 110]).await;
        let (_part_a_latest, pw_a_latest) =
            two_superfile_part(storage.as_ref(), &pk_a, 0, [120, 130]).await;
        let (part_b, pw_b) = two_superfile_part(storage.as_ref(), &pk_b, 1, [200, 210]).await;

        // Build a list entry mirroring a persisted part.
        let entry_for = |pw: &PartWriteResult| -> ManifestPartEntry {
            ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri.clone(),
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: SUPERFILES_PER_PART,
                id_range: (0, 0),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }
        };

        // List order: [part_0, part_1, part_2]. part_2 is the last
        // (rewrite candidate under option-B); part_0 and part_1 are
        // frozen earlier parts.
        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 2,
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
            parts: vec![
                entry_for(&pw_a_old),
                entry_for(&pw_a_latest),
                entry_for(&pw_b),
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);

        // Only the latest (last) part is needed in-cache for the rewrite to
        // load + combine; the loader serves the rest from storage.
        let parts_map = DashMap::new();
        parts_map.insert(
            part_b.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_b.clone())))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: part_a_old
                    .superfiles
                    .iter()
                    .chain(part_b.superfiles.iter())
                    .cloned()
                    .collect(),
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // Commit one new superfile. Keep `new_entry` around — the second
        // phase below removes it again.
        let new_entry = make_new_entry_hinted(140, 0);
        let (new_manifest, parts_to_write) = old_manifest
            .update(from_ref(&new_entry), &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Three list entries remain (part_0 carried over, part_1 carried over,
        // part_2 rewritten in place), and only ONE part is re-emitted for
        // writing — the rewritten last part.
        assert_eq!(list_entries.len(), 3, "list entry count");
        assert_eq!(
            parts_to_write.len(),
            1,
            "only the rewritten last part should be re-emitted; \
             unchanged parts must not be re-encoded/PUT",
        );

        // Locate the carried-over entries by their original part_id and
        // assert they are byte-for-byte identical to what was persisted.
        let find = |part_id: PartId| {
            list_entries
                .iter()
                .find(|e| e.part_id == part_id)
                .unwrap_or_else(|| panic!("entry for part {part_id:?} missing after update"))
        };

        // part_0 carries over unchanged.
        let part0_after = find(pw_a_old.part_id);
        assert_eq!(part0_after.uri, pw_a_old.uri, "carried-over part_0 uri");
        assert_eq!(
            part0_after.content_hash, pw_a_old.content_hash,
            "carried-over part_0 content_hash",
        );
        assert_eq!(part0_after.n_superfiles, SUPERFILES_PER_PART);

        // part_1 carries over unchanged too.
        let part1_after = find(pw_a_latest.part_id);
        assert_eq!(part1_after.uri, pw_a_latest.uri, "carried-over part_1 uri");
        assert_eq!(
            part1_after.content_hash, pw_a_latest.content_hash,
            "carried-over part_1 content_hash",
        );
        assert_eq!(part1_after.n_superfiles, SUPERFILES_PER_PART);

        // The one re-emitted part is the rewritten last part: it now holds the
        // original two superfiles plus the new one.
        assert_eq!(
            parts_to_write[0].part.superfiles.len(),
            (SUPERFILES_PER_PART + 1) as usize,
            "rewritten last part should hold its 2 superfiles + the new one",
        );
        // And the original last part_id is gone from the list (it was
        // rewritten, not carried over).
        assert!(
            !list_entries.iter().any(|e| e.part_id == pw_b.part_id),
            "the rewritten last part is replaced, so its old part_id must not survive",
        );
        // The rewritten (last) entry is the one that is neither of the two
        // carried-over parts — it holds the combined superfiles.
        let rewritten_after = list_entries
            .iter()
            .find(|e| e.part_id != pw_a_old.part_id && e.part_id != pw_a_latest.part_id)
            .expect("rewritten last entry present after the add");
        assert_eq!(rewritten_after.n_superfiles, SUPERFILES_PER_PART + 1);

        // ---- Second phase: remove the superfile we just added --------
        //
        // The new superfile lives in the rewritten last part. Remove it. Only
        // that part should change. The two earlier parts never held the removed
        // superfile — both must carry over byte-for-byte.
        //
        // Capture the rewritten last part's identity (the part the removal will
        // legitimately rebuild).
        let rewritten_v1_part_id = rewritten_after.part_id;

        let (after_removal, removal_parts) = new_manifest
            .update(&[], from_ref(&new_entry))
            .await
            .expect("update removal");
        let entries_after = after_removal.get_all_list_entries();

        assert_eq!(entries_after.len(), 3, "list entry count after removal");

        // The part we removed from MUST change: its v1 part_id is gone.
        assert!(
            !entries_after
                .iter()
                .any(|e| e.part_id == rewritten_v1_part_id),
            "the part we removed a superfile from must be rebuilt (new part_id)",
        );

        // part_0 held none of the removed superfile — same part identity.
        let part0_after_removal = entries_after
            .iter()
            .find(|e| e.part_id == pw_a_old.part_id)
            .expect("part_0 must survive the removal unchanged");
        assert_eq!(
            part0_after_removal.uri, pw_a_old.uri,
            "part_0 uri after removal",
        );
        assert_eq!(
            part0_after_removal.content_hash, pw_a_old.content_hash,
            "part_0 content_hash after removal",
        );

        // part_1 held none of the removed superfile — same part identity.
        let part1_after_removal = entries_after
            .iter()
            .find(|e| e.part_id == pw_a_latest.part_id)
            .expect("part_1 must survive the removal unchanged");
        assert_eq!(
            part1_after_removal.uri, pw_a_latest.uri,
            "part_1 uri after removal",
        );
        assert_eq!(
            part1_after_removal.content_hash, pw_a_latest.content_hash,
            "part_1 content_hash after removal",
        );

        // Only the part that actually lost a superfile should be
        // re-emitted for writing.
        assert_eq!(
            removal_parts.len(),
            1,
            "only the part we removed from should be rewritten; unchanged parts \
             must not be re-encoded/PUT",
        );
    }

    #[tokio::test]
    async fn update_rewrite_partition_within_target() {
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 3;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        let sf1 = make_superfile_entry(100, hash_bucket_0_pk());
        let sf2 = make_superfile_entry(150, hash_bucket_0_pk());

        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf1.clone(), sf2.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let loader = ManifestPartLoader::new(storage, &list);

        let parts = DashMap::new();
        parts.insert(
            pw.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf1, sf2],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // Add 1 new superfile to same partition (2 + 1 = 3, within target)
        let new_entry = make_new_entry(75);
        let new_entries = vec![new_entry];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Rewrite case: 1 list entry (old entry replaced), 1 new part
        assert_eq!(list_entries.len(), 1);
        assert_eq!(parts.len(), 1);

        assert_eq!(list_entries[0].n_superfiles, 3);

        // Part should have all 3 superfiles combined
        let part = &parts[0];
        assert_eq!(part.part.superfiles.len(), 3);
        // Verify combined doc count
        let total_docs: u64 = part.part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 325); // 100 + 150 + 75
    }

    #[tokio::test]
    async fn update_split_partition_exceeds_target() {
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 2;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        let sf1 = make_superfile_entry(100, hash_bucket_0_pk());
        let sf2 = make_superfile_entry(150, hash_bucket_0_pk());

        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf1.clone(), sf2.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let loader = ManifestPartLoader::new(storage, &list);

        let parts = DashMap::new();
        parts.insert(
            pw.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf1, sf2],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // Add 2 new superfiles to same partition (2 + 2 = 4, exceeds target of 2)
        let new_entry1 = make_new_entry(75);
        let new_entry2 = make_new_entry(80);
        let new_entries = vec![new_entry1, new_entry2];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Split case: 2 list entries (old + fresh for split), 1 new part (fresh)
        assert_eq!(list_entries.len(), 2);
        assert_eq!(parts.len(), 1);

        // First entry is the carried-over existing part; the second is the
        // fresh split part holding the new superfiles.

        // First entry (old) should still have original superfiles
        assert_eq!(list_entries[0].n_superfiles, 2);

        // Second entry (fresh) should have the new superfiles
        assert_eq!(list_entries[1].n_superfiles, 2);

        // The one new part should have exactly the 2 new superfiles
        let part = &parts[0];
        assert_eq!(part.part.superfiles.len(), 2);
        let total_docs: u64 = part.part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 155); // 75 + 80
    }

    /// Hinted counterpart to [`make_superfile_entry`] — stamped, with a
    /// routing `partition_hint`.
    fn make_superfile_entry_hinted(docs: u64, pk: Vec<u8>, hint: u32) -> Arc<SuperfileEntry> {
        make_entry(docs, pk, Some(hint))
    }

    /// Hinted counterpart to [`make_new_entry`] — UNSTAMPED (empty
    /// partition_key), carrying a routing `partition_hint` for `update()` to
    /// derive the key from.
    fn make_new_entry_hinted(docs: u64, hint: u32) -> Arc<SuperfileEntry> {
        make_entry(docs, Vec::new(), Some(hint))
    }

    fn hash2_pk(bucket: u32) -> Vec<u8> {
        bucket.to_le_bytes().to_vec()
    }

    #[tokio::test]
    async fn update_split_partition_exceeds_size_threshold() {
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 10_000;
        // Any real encoded part is bigger than 1 byte, so the latest part is
        // always considered at-cap.
        base_opts.part_size_threshold_bytes = 1;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        let sf1 = make_superfile_entry(100, hash_bucket_0_pk());
        let sf2 = make_superfile_entry(150, hash_bucket_0_pk());

        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf1.clone(), sf2.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri.clone(),
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let frozen_part_id = pw.part_id;
        let frozen_hash = pw.content_hash;
        let loader = ManifestPartLoader::new(storage, &list);

        let parts = DashMap::new();
        parts.insert(
            pw.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf1, sf2],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // 2 + 1 = 3 superfiles — far under the 10_000 count target, so only
        // the size cap can force the split.
        let new_entries = vec![make_new_entry(75)];
        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        assert_eq!(
            list_entries.len(),
            2,
            "size-capped latest part must freeze; new entries go to a fresh part"
        );
        assert_eq!(parts.len(), 1, "only the fresh part is encoded + written");

        // The frozen part carries over byte-identical: same id, same hash —
        // no re-encode, no re-PUT.
        assert_eq!(list_entries[0].part_id, frozen_part_id);
        assert_eq!(list_entries[0].content_hash, frozen_hash);
        assert_eq!(list_entries[0].n_superfiles, 2);

        // The fresh part holds exactly the new superfile.
        assert_eq!(list_entries[1].n_superfiles, 1);
        assert_eq!(parts[0].part.superfiles.len(), 1);
        assert_eq!(parts[0].part.superfiles[0].n_docs, 75);
    }

    #[tokio::test]
    async fn update_older_entry_preserved_when_latest_rewritten() {
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 2;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        let sf_old = make_superfile_entry(100, hash_bucket_0_pk());
        let sf_latest = make_superfile_entry(150, hash_bucket_0_pk());

        let part_old = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_old.clone()],
        };
        let pw_old = write_manifest_part(storage.as_ref(), &part_old)
            .await
            .expect("write part_old");

        let part_latest = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_latest.clone()],
        };
        let pw_latest = write_manifest_part(storage.as_ref(), &part_latest)
            .await
            .expect("write part_latest");

        // Old manifest with TWO entries for same partition (result of prior split)
        // Second one is the "latest" for that partition
        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_old.part_id,
                    uri: pw_old.uri.clone(),
                    content_hash: pw_old.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_old.size_bytes_compressed,
                    size_bytes_uncompressed: pw_old.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 99),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_latest.part_id,
                    uri: pw_latest.uri,
                    content_hash: pw_latest.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_latest.size_bytes_compressed,
                    size_bytes_uncompressed: pw_latest.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 149),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);

        let parts = DashMap::new();
        parts.insert(
            part_latest.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_latest)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_old, sf_latest],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // Add one new entry for the partition
        let new_entries = vec![make_new_entry(75)];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Expect: old entry (preserved) + latest entry (rewritten) = 2 list entries
        // Expect: 1 new part (latest rewrite)
        assert_eq!(list_entries.len(), 2);
        assert_eq!(parts.len(), 1);

        // First entry should carry over the old one unchanged
        assert_eq!(list_entries[0].n_superfiles, 1);
        // URI should be exactly the same as the original written part
        assert_eq!(list_entries[0].uri, pw_old.uri);

        // Second entry should be the rewritten latest (1 + 1 = 2 superfiles)
        assert_eq!(list_entries[1].n_superfiles, 2);

        // New part should have the combined latest + new
        assert_eq!(parts[0].part.superfiles.len(), 2);
        let total_docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 225); // 150 + 75
    }

    // ---- cross-partition tests --------------------------------------------

    #[tokio::test]
    async fn update_two_partitions_both_touched() {
        // Two existing parts hold superfiles tagged with different partition
        // hints. New entries carrying both hints are added in one commit. Parts
        // are a single table-level lineage now, so the new entries all append to
        // the LAST existing part (the latest); the earlier part carries over
        // unchanged. Each superfile keeps its own partition_hint/partition_key.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 3;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        let sf_a = make_superfile_entry_hinted(100, hash2_pk(0), 0);
        let part_a = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a.clone()],
        };
        let pw_a = write_manifest_part(storage.as_ref(), &part_a)
            .await
            .expect("write part_a");

        let sf_b = make_superfile_entry_hinted(200, hash2_pk(1), 1);
        let part_b = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_b.clone()],
        };
        let pw_b = write_manifest_part(storage.as_ref(), &part_b)
            .await
            .expect("write part_b");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 2,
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
            parts: vec![
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a.part_id,
                    uri: pw_a.uri,
                    content_hash: pw_a.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 99),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_b.part_id,
                    uri: pw_b.uri,
                    content_hash: pw_b.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_b.size_bytes_compressed,
                    size_bytes_uncompressed: pw_b.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 199),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            part_a.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a)))),
        );
        parts_map.insert(
            part_b.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_b)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_a, sf_b],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let new_entries = vec![make_new_entry_hinted(50, 0), make_new_entry_hinted(80, 1)];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Single lineage: the earlier part carries over, the latest part is
        // rewritten with both new entries appended. 2 list entries, 1 new part.
        assert_eq!(list_entries.len(), 2);
        assert_eq!(parts.len(), 1);

        // [0] The earlier part carries over unchanged — original part_id
        // preserved, still its single original superfile.
        assert_eq!(list_entries[0].part_id, pw_a.part_id);
        assert_eq!(list_entries[0].n_superfiles, 1);
        assert_eq!(list_entries[0].content_hash, pw_a.content_hash);

        // [1] The latest part is rewritten: its 1 existing superfile + both new
        // ones = 3 superfiles.
        assert_eq!(list_entries[1].n_superfiles, 3);
        assert_eq!(parts[0].part.superfiles.len(), 3);
        let total_docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 330); // 200 (existing B) + 50 + 80

        // Each new superfile kept its own partition_hint (the routing tag is
        // independent of the part's table-level grouping key).
        let hints: Vec<_> = parts[0]
            .part
            .superfiles
            .iter()
            .map(|s| s.partition_hint)
            .collect();
        assert!(hints.contains(&Some(0)), "hint-0 new entry preserved");
        assert!(hints.contains(&Some(1)), "hint-1 new entry preserved");
    }

    #[tokio::test]
    async fn update_two_partitions_one_touched_exact_carry_over() {
        // One new entry is committed. Parts are a single table-level lineage, so
        // it appends to the LAST existing part (the latest), which is rewritten;
        // the earlier part carries over with the exact URI and content_hash that
        // were written — no re-encode, no PUT.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 3;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        let sf_a = make_superfile_entry_hinted(100, hash2_pk(0), 0);
        let part_a = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a.clone()],
        };
        let pw_a = write_manifest_part(storage.as_ref(), &part_a)
            .await
            .expect("write part_a");

        let sf_b = make_superfile_entry_hinted(200, hash2_pk(1), 1);
        let part_b = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_b.clone()],
        };
        let pw_b = write_manifest_part(storage.as_ref(), &part_b)
            .await
            .expect("write part_b");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 2,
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
            parts: vec![
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a.part_id,
                    uri: pw_a.uri.clone(),
                    content_hash: pw_a.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 99),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_b.part_id,
                    uri: pw_b.uri,
                    content_hash: pw_b.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_b.size_bytes_compressed,
                    size_bytes_uncompressed: pw_b.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 199),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            part_a.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a)))),
        );
        parts_map.insert(
            part_b.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_b)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_a, sf_b],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // Only touch partition A
        let new_entries = vec![make_new_entry_hinted(50, 0)];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // 2 list entries (earlier part carried over, latest rewritten), 1 new part
        assert_eq!(list_entries.len(), 2);
        assert_eq!(parts.len(), 1);

        // [0] Earlier part: exact carry-over — part_id and content_hash unchanged.
        assert_eq!(list_entries[0].part_id, pw_a.part_id);
        assert_eq!(list_entries[0].n_superfiles, 1);
        assert_eq!(list_entries[0].content_hash, pw_a.content_hash);

        // [1] Latest part: rewritten with its existing superfile + the new one =
        // 2 superfiles, 250 docs.
        assert_eq!(list_entries[1].n_superfiles, 2);
        assert_eq!(parts[0].part.superfiles.len(), 2);
        let docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(docs, 250); // 200 (existing B) + 50 (new)
    }

    #[tokio::test]
    async fn update_two_partitions_each_with_prior_split() {
        // Four existing parts from prior splits, in one table-level lineage:
        // [p0, p1, p2, p3]. Two new entries (different partition hints) are
        // committed. They append to the LAST part (p3, the latest); p3 already
        // holds 1 superfile so 1 + 2 = 3 exceeds the target of 2 — a split. The
        // split keeps p3 as-is and emits a fresh part holding just the 2 new
        // entries. p0..p2 carry over unchanged. Each superfile keeps its own
        // partition_hint.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 2;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        // Partition A: two parts
        let sf_a_old = make_superfile_entry_hinted(100, hash2_pk(0), 0);
        let part_a_old = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a_old.clone()],
        };
        let pw_a_old = write_manifest_part(storage.as_ref(), &part_a_old)
            .await
            .expect("write part_a_old");

        let sf_a_latest = make_superfile_entry_hinted(150, hash2_pk(0), 0);
        let part_a_latest = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a_latest.clone()],
        };
        let pw_a_latest = write_manifest_part(storage.as_ref(), &part_a_latest)
            .await
            .expect("write part_a_latest");

        // Partition B: two parts
        let sf_b_old = make_superfile_entry_hinted(200, hash2_pk(1), 1);
        let part_b_old = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_b_old.clone()],
        };
        let pw_b_old = write_manifest_part(storage.as_ref(), &part_b_old)
            .await
            .expect("write part_b_old");

        let sf_b_latest = make_superfile_entry_hinted(250, hash2_pk(1), 1);
        let part_b_latest = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_b_latest.clone()],
        };
        let pw_b_latest = write_manifest_part(storage.as_ref(), &part_b_latest)
            .await
            .expect("write part_b_latest");

        // List order: [a_old, a_latest, b_old, b_latest]
        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 2,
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
            parts: vec![
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a_old.part_id,
                    uri: pw_a_old.uri.clone(),
                    content_hash: pw_a_old.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a_old.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a_old.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 99),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a_latest.part_id,
                    uri: pw_a_latest.uri.clone(),
                    content_hash: pw_a_latest.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a_latest.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a_latest.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 149),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_b_old.part_id,
                    uri: pw_b_old.uri.clone(),
                    content_hash: pw_b_old.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_b_old.size_bytes_compressed,
                    size_bytes_uncompressed: pw_b_old.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 199),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_b_latest.part_id,
                    uri: pw_b_latest.uri.clone(),
                    content_hash: pw_b_latest.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_b_latest.size_bytes_compressed,
                    size_bytes_uncompressed: pw_b_latest.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 249),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            part_a_latest.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a_latest)))),
        );
        parts_map.insert(
            part_b_latest.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_b_latest)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_a_old, sf_a_latest, sf_b_old, sf_b_latest],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let new_entries = vec![make_new_entry_hinted(75, 0), make_new_entry_hinted(90, 1)];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // 5 list entries: the 4 existing parts all carry over, plus 1 fresh
        // split part holding the 2 new entries.
        assert_eq!(list_entries.len(), 5);
        // 1 new part: the fresh split.
        assert_eq!(parts.len(), 1);

        // [0..=3] The four existing parts carry over unchanged — original
        // part_ids preserved, one superfile each.
        assert_eq!(list_entries[0].part_id, pw_a_old.part_id);
        assert_eq!(list_entries[0].uri, pw_a_old.uri);
        assert_eq!(list_entries[0].content_hash, pw_a_old.content_hash);

        assert_eq!(list_entries[1].part_id, pw_a_latest.part_id);

        assert_eq!(list_entries[2].part_id, pw_b_old.part_id);
        assert_eq!(list_entries[2].uri, pw_b_old.uri);
        assert_eq!(list_entries[2].content_hash, pw_b_old.content_hash);

        assert_eq!(list_entries[3].part_id, pw_b_latest.part_id);

        for e in &list_entries[0..4] {
            assert_eq!(e.n_superfiles, 1);
        }

        // [4] Fresh split part: the 2 new entries. 165 docs (75 + 90).
        assert_eq!(list_entries[4].n_superfiles, 2);
        assert_eq!(parts[0].part.superfiles.len(), 2);
        let docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(docs, 165); // 75 (hint 0) + 90 (hint 1)

        // The new superfiles kept their own partition hints.
        let hints: Vec<_> = parts[0]
            .part
            .superfiles
            .iter()
            .map(|s| s.partition_hint)
            .collect();
        assert!(hints.contains(&Some(0)), "hint-0 new entry preserved");
        assert!(hints.contains(&Some(1)), "hint-1 new entry preserved");
    }

    #[tokio::test]
    async fn update_multiple_partitions_land_in_one_lineage() {
        // A single commit of several new superfiles carrying DIFFERENT
        // partition hints (well under the target) produces ONE table-level part
        // holding ALL of them. Each superfile keeps its own partition_hint —
        // the routing tag is independent of the part's table-level grouping.
        // Under the default single-bucket Hash strategy the commit-time
        // partition_key stamped on every entry is bucket 0, regardless of hint.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 8;
        let opts = Arc::new(base_opts);

        let old_manifest = empty_manifest(&opts);

        let hints = [0u32, 1, 2, 3];
        let new_entries: Vec<_> = hints
            .iter()
            .enumerate()
            .map(|(i, &h)| make_new_entry_hinted(100 + i as u64, h))
            .collect();

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, &[])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // One part holding all four.
        assert_eq!(list_entries.len(), 1);
        assert_eq!(parts.len(), 1);
        assert_eq!(list_entries[0].n_superfiles, hints.len() as u64);
        assert_eq!(parts[0].part.superfiles.len(), hints.len());

        // Every original superfile is present, each kept its own
        // partition_hint, and each carries the commit-time partition_key
        // stamped by `update` — bucket 0 under the single-bucket Hash default.
        for (&h, expected) in hints.iter().zip(new_entries.iter()) {
            let landed = parts[0]
                .part
                .superfiles
                .iter()
                .find(|s| s.superfile_id == expected.superfile_id)
                .unwrap_or_else(|| panic!("superfile with hint {h} landed in the part"));
            assert_eq!(landed.partition_hint, Some(h), "partition_hint preserved");
            assert_eq!(
                landed.partition_key,
                hash2_pk(0),
                "single-bucket Hash stamps bucket 0 on every entry"
            );
        }
    }

    // ---- removal tests ---------------------------------------------------

    #[tokio::test]
    async fn update_remove_one_superfile_from_partition() {
        // Partition has 2 superfiles; remove one. Verifies the part is
        // rewritten containing only the superfile that was not removed.
        let opts = make_opts();
        let (_dir, storage) = local_storage();

        let sf_keep = make_superfile_entry(100, hash_bucket_0_pk());
        let sf_remove = make_superfile_entry(150, hash_bucket_0_pk());

        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_keep.clone(), sf_remove.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            existing_part.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_keep.clone(), sf_remove.clone()],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let (new_manifest, parts) = old_manifest
            .update(&[], from_ref(&sf_remove))
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Part rewritten with 1 superfile; no cold entries.
        assert_eq!(list_entries.len(), 1);
        assert_eq!(parts.len(), 1);
        assert_eq!(list_entries[0].n_superfiles, 1);
        assert_eq!(parts[0].part.superfiles.len(), 1);
        assert_eq!(
            parts[0].part.superfiles[0].superfile_id,
            sf_keep.superfile_id
        );
        let total_docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 100);
    }

    #[tokio::test]
    async fn update_add_and_remove_in_same_partition() {
        // One new superfile is added while one existing superfile is removed
        // in the same partition. The resulting part should contain the
        // surviving existing superfile plus the new one — not the removed one.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 3;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        let sf_keep = make_superfile_entry(100, hash_bucket_0_pk());
        let sf_remove = make_superfile_entry(150, hash_bucket_0_pk());

        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_keep.clone(), sf_remove.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            existing_part.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_keep.clone(), sf_remove.clone()],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let sf_new = make_new_entry(75);
        let new_entries = vec![sf_new.clone()];

        let (new_manifest, parts) = old_manifest
            .update(&new_entries, from_ref(&sf_remove))
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Net result: 1 list entry, 1 part — sf_keep + sf_new, sf_remove absent
        assert_eq!(list_entries.len(), 1);
        assert_eq!(parts.len(), 1);
        assert_eq!(list_entries[0].n_superfiles, 2);
        assert_eq!(parts[0].part.superfiles.len(), 2);

        let ids: Vec<_> = parts[0]
            .part
            .superfiles
            .iter()
            .map(|s| s.superfile_id)
            .collect();
        assert!(ids.contains(&sf_keep.superfile_id));
        assert!(ids.contains(&sf_new.superfile_id));
        assert!(!ids.contains(&sf_remove.superfile_id));

        let total_docs: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_docs, 175); // 100 + 75
    }

    #[tokio::test]
    async fn update_remove_from_one_partition_other_carried_over_exactly() {
        // Two parts. The removed superfile lives only in the first part. Removals
        // are checked against every part: the first part matches and is
        // rewritten; the second holds no matching id and carries over with the
        // exact URI and content_hash — no re-encode, no PUT.
        let opts = make_opts();
        let (_dir, storage) = local_storage();

        let sf_a_keep = make_superfile_entry_hinted(100, hash2_pk(0), 0);
        let sf_a_remove = make_superfile_entry_hinted(150, hash2_pk(0), 0);
        let part_a = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a_keep.clone(), sf_a_remove.clone()],
        };
        let pw_a = write_manifest_part(storage.as_ref(), &part_a)
            .await
            .expect("write part_a");

        let sf_b = make_superfile_entry_hinted(200, hash2_pk(1), 1);
        let part_b = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_b.clone()],
        };
        let pw_b = write_manifest_part(storage.as_ref(), &part_b)
            .await
            .expect("write part_b");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 2,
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
            parts: vec![
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a.part_id,
                    uri: pw_a.uri,
                    content_hash: pw_a.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a.size_bytes_uncompressed,
                    n_superfiles: 2,
                    id_range: (0, 149),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_b.part_id,
                    uri: pw_b.uri.clone(),
                    content_hash: pw_b.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_b.size_bytes_compressed,
                    size_bytes_uncompressed: pw_b.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 199),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            part_a.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a)))),
        );
        parts_map.insert(
            part_b.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_b)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf_a_keep.clone(), sf_a_remove.clone(), sf_b.clone()],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let (new_manifest, parts) = old_manifest
            .update(&[], from_ref(&sf_a_remove))
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // 2 list entries, 1 new part (only the first part was rewritten)
        assert_eq!(list_entries.len(), 2);
        assert_eq!(parts.len(), 1);

        // First part: rewritten with 1 surviving superfile.
        assert_eq!(list_entries[0].n_superfiles, 1);
        assert_eq!(parts[0].part.superfiles.len(), 1);
        assert_eq!(
            parts[0].part.superfiles[0].superfile_id,
            sf_a_keep.superfile_id
        );
        let docs_a: u64 = parts[0].part.superfiles.iter().map(|s| s.n_docs).sum();
        assert_eq!(docs_a, 100);

        // Second part: exact carry-over — URI and content_hash unchanged.
        assert_eq!(list_entries[1].n_superfiles, 1);
        assert_eq!(list_entries[1].uri, pw_b.uri);
        assert_eq!(list_entries[1].content_hash, pw_b.content_hash);
    }

    #[tokio::test]
    async fn update_remove_from_latest_part_in_split_partition() {
        // Two parts from a prior split: part_a_old (1 sf) and part_a_latest
        // (2 sfs). We remove sf_a_latest_remove, which lives in the SECOND
        // (latest) part. The removal set is checked against every part:
        // part_a_old holds no matching id and carries over unchanged, while
        // part_a_latest matches and is rewritten with only its surviving
        // superfile.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 2;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        // part_a_old: frozen entry from a prior split
        let sf_a_old = make_superfile_entry(100, hash_bucket_0_pk());
        let part_a_old = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a_old.clone()],
        };
        let pw_a_old = write_manifest_part(storage.as_ref(), &part_a_old)
            .await
            .expect("write part_a_old");

        // part_a_latest: current mutable entry; contains the sf to remove
        let sf_a_latest_keep = make_superfile_entry(150, hash_bucket_0_pk());
        let sf_a_latest_remove = make_superfile_entry(200, hash_bucket_0_pk());
        let part_a_latest = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a_latest_keep.clone(), sf_a_latest_remove.clone()],
        };
        let pw_a_latest = write_manifest_part(storage.as_ref(), &part_a_latest)
            .await
            .expect("write part_a_latest");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a_old.part_id,
                    uri: pw_a_old.uri.clone(),
                    content_hash: pw_a_old.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a_old.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a_old.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 99),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a_latest.part_id,
                    uri: pw_a_latest.uri.clone(),
                    content_hash: pw_a_latest.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a_latest.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a_latest.size_bytes_uncompressed,
                    n_superfiles: 2,
                    id_range: (0, 199),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            part_a_old.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a_old)))),
        );
        parts_map.insert(
            part_a_latest.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a_latest)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![
                    sf_a_old.clone(),
                    sf_a_latest_keep.clone(),
                    sf_a_latest_remove.clone(),
                ],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let (new_manifest, parts_to_write) = old_manifest
            .update(&[], from_ref(&sf_a_latest_remove))
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        assert_eq!(list_entries.len(), 2);
        // Only the part that actually held the removed superfile is rewritten;
        // the other carries over untouched.
        assert_eq!(parts_to_write.len(), 1);

        // [0] part_a_old carried over. [1] part_a_latest rewritten.

        // sf_a_old survives (in one of the output parts)
        // sf_a_latest_keep survives (in one of the output parts)
        // sf_a_latest_remove is absent from every output part
        let all_ids: Vec<_> = parts_to_write
            .iter()
            .flat_map(|ep| ep.part.superfiles.iter())
            .map(|s| s.superfile_id)
            .collect();
        assert!(
            all_ids.contains(&sf_a_latest_keep.superfile_id),
            "sf_a_latest_keep must survive"
        );
        assert!(
            !all_ids.contains(&sf_a_latest_remove.superfile_id),
            "sf_a_latest_remove must be absent"
        );

        // Each rewritten part has exactly 1 superfile
        assert_eq!(list_entries[0].n_superfiles, 1);
        assert_eq!(list_entries[1].n_superfiles, 1);
    }

    #[tokio::test]
    async fn update_remove_all_superfiles_drops_the_emptied_part() {
        // Every superfile in the only part is removed. The part must be dropped
        // from the list rather than kept as a zero-superfile stub: an empty stub
        // survives GC as still-referenced and inflates the part count (and the
        // open-time GET fan) forever. Exercises the PartWriter-produced path,
        // complementing `removing_all_superfiles_from_a_part_drops_it`.
        let opts = make_opts();
        let (_dir, storage) = local_storage();

        let sf1 = make_superfile_entry(100, hash_bucket_0_pk());
        let sf2 = make_superfile_entry(150, hash_bucket_0_pk());

        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf1.clone(), sf2.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            existing_part.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf1.clone(), sf2.clone()],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let (new_manifest, parts) = old_manifest
            .update(&[], &[sf1.clone(), sf2.clone()])
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        // Both superfiles removed → the emptied part is dropped entirely, so the
        // list has no entries and no parts remain (no zero-superfile stub).
        assert!(list_entries.is_empty());
        assert!(parts.is_empty());
    }

    #[tokio::test]
    async fn update_remove_nonexistent_superfile_id_is_noop() {
        // entries_to_remove contains a superfile_id that is not present in any
        // part. The filter matches nothing and both original superfiles survive.
        // The part is still rewritten (the removal loop doesn't skip parts where
        // no removal matched), so n_superfiles stays at 2.
        let opts = make_opts();
        let (_dir, storage) = local_storage();

        let sf1 = make_superfile_entry(100, hash_bucket_0_pk());
        let sf2 = make_superfile_entry(150, hash_bucket_0_pk());

        let existing_part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf1.clone(), sf2.clone()],
        };
        let pw = write_manifest_part(storage.as_ref(), &existing_part)
            .await
            .expect("write part");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![ManifestPartEntry {
                rollups: Default::default(),
                part_id: pw.part_id,
                uri: pw.uri,
                content_hash: pw.content_hash,
                routing: None,
                size_bytes_compressed: pw.size_bytes_compressed,
                size_bytes_uncompressed: pw.size_bytes_uncompressed,
                n_superfiles: 2,
                id_range: (0, 149),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            }],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            existing_part.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(existing_part)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![sf1.clone(), sf2.clone()],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        // sf_ghost was never added to any part; its superfile_id won't match anything
        let sf_ghost = make_superfile_entry(50, hash_bucket_0_pk());

        let (new_manifest, parts_to_write) = old_manifest
            .update(&[], from_ref(&sf_ghost))
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        assert_eq!(list_entries.len(), 1);
        assert_eq!(parts_to_write.len(), 0);
        assert_eq!(list_entries[0].n_superfiles, 2);
    }

    #[tokio::test]
    async fn update_remove_from_older_frozen_part_in_split_partition() {
        // Two parts from a prior split: part_a_old (2 sfs: sf_a_old_keep +
        // sf_a_old_remove) and part_a_latest (1 sf). We remove sf_a_old_remove,
        // which lives in the FIRST (older) part. The removal set is checked
        // against every part: part_a_old matches and is rewritten without the
        // removed superfile; part_a_latest holds no matching id and carries over
        // unchanged. sf_a_old_keep and sf_a_latest survive.
        let mut base_opts =
            SupertableOptions::new(simple_schema(), vec![], vec![]).expect("valid options");
        base_opts.target_superfiles_per_part = 2;
        let opts = Arc::new(base_opts);

        let (_dir, storage) = local_storage();

        // part_a_old: frozen entry — contains the sf to remove
        let sf_a_old_keep = make_superfile_entry(100, hash_bucket_0_pk());
        let sf_a_old_remove = make_superfile_entry(150, hash_bucket_0_pk());
        let part_a_old = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a_old_keep.clone(), sf_a_old_remove.clone()],
        };
        let pw_a_old = write_manifest_part(storage.as_ref(), &part_a_old)
            .await
            .expect("write part_a_old");

        // part_a_latest: mutable entry — does not contain the sf to remove
        let sf_a_latest = make_superfile_entry(200, hash_bucket_0_pk());
        let part_a_latest = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![sf_a_latest.clone()],
        };
        let pw_a_latest = write_manifest_part(storage.as_ref(), &part_a_latest)
            .await
            .expect("write part_a_latest");

        let list = Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 0,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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
            parts: vec![
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a_old.part_id,
                    uri: pw_a_old.uri,
                    content_hash: pw_a_old.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a_old.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a_old.size_bytes_uncompressed,
                    n_superfiles: 2,
                    id_range: (0, 149),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
                ManifestPartEntry {
                    rollups: Default::default(),
                    part_id: pw_a_latest.part_id,
                    uri: pw_a_latest.uri,
                    content_hash: pw_a_latest.content_hash,
                    routing: None,
                    size_bytes_compressed: pw_a_latest.size_bytes_compressed,
                    size_bytes_uncompressed: pw_a_latest.size_bytes_uncompressed,
                    n_superfiles: 1,
                    id_range: (0, 199),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries: None,
                },
            ],
        };
        let loader = ManifestPartLoader::new(storage, &list);
        let parts_map = DashMap::new();
        parts_map.insert(
            part_a_old.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a_old)))),
        );
        parts_map.insert(
            part_a_latest.part_id,
            Arc::new(OnceCell::new_with(Some(Arc::new(part_a_latest)))),
        );
        let old_manifest = Arc::new(ManifestSnapshot {
            superfile_list: SuperfileList {
                manifest_id: 0,
                options: opts.clone(),
                superfiles: vec![
                    sf_a_old_keep.clone(),
                    sf_a_old_remove.clone(),
                    sf_a_latest.clone(),
                ],
                vector_index_storage_prefix: None,
                next_manifest_id_floor: 0,
            },
            list: Some(list),
            parts: parts_map,
            loader: Some(Arc::new(loader)),
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        });

        let (new_manifest, parts_to_write) = old_manifest
            .update(&[], from_ref(&sf_a_old_remove))
            .await
            .expect("update");
        let list_entries = new_manifest.get_all_list_entries();

        assert_eq!(list_entries.len(), 2);
        // Only the part that held the removed superfile is rewritten; the other
        // carries over untouched.
        assert_eq!(parts_to_write.len(), 1);

        // [0] part_a_old rewritten. [1] part_a_latest carried over.

        // sf_a_old_keep and sf_a_latest survive; sf_a_old_remove is absent
        let all_ids: Vec<_> = parts_to_write
            .iter()
            .flat_map(|ep| ep.part.superfiles.iter())
            .map(|s| s.superfile_id)
            .collect();
        assert!(
            all_ids.contains(&sf_a_old_keep.superfile_id),
            "sf_a_old_keep must survive"
        );
        assert!(
            !all_ids.contains(&sf_a_old_remove.superfile_id),
            "sf_a_old_remove must be absent"
        );

        // Old part now has 1 sf (sf_a_old_remove was removed)
        assert_eq!(list_entries[0].n_superfiles, 1);
        // Latest part still has 1 sf (removal did not touch it)
        assert_eq!(list_entries[1].n_superfiles, 1);
    }

    /// Build a single-part `Manifest` carrying `n_parts` placeholder
    /// entries — enough to exercise the list-aware `ManifestSnapshot` accessors
    /// without attaching storage.
    fn list_with_parts(n_parts: usize) -> list::Manifest {
        use list::{Manifest, ManifestPartEntry, PartitionStrategy};
        let parts = (0..n_parts)
            .map(|i| ManifestPartEntry {
                rollups: Default::default(),
                part_id: part::PartId(Uuid::from_u128(i as u128 + 1)),
                uri: format!("manifests/part-{i}"),
                n_superfiles: 0,
                size_bytes_compressed: 0,
                size_bytes_uncompressed: 0,
                content_hash: part::ContentHash([0u8; 32]),
                routing: None,
                id_range: (0, 0),
                scalar_stats_agg: Default::default(),
                fts_summary_agg: Default::default(),
                fts_length_totals: None,
                summaries: None,
            })
            .collect();
        Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: list::FORMAT_VERSION.into(),
            manifest_id: 1,
            options_hash: part::ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 1,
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

    fn manifest_with_list(list: list::Manifest) -> ManifestSnapshot {
        ManifestSnapshot {
            superfile_list: SuperfileList::empty(opts()),
            list: Some(list),
            parts: DashMap::new(),
            loader: None,
            stamped_partition_strategy: None,
            stamped_global_vector_index: None,
            stamped_drained_ranges: None,
            stamped_schema: None,
            derived_length_totals: Default::default(),
            inline_rollups_fit: Default::default(),
            let_go_members: Default::default(),
        }
    }

    /// FTS column present in every part that has totals.
    const LENGTH_COLUMN: FieldId = FieldId(1);
    /// FTS column present only in the recorded part.
    const SPARSE_COLUMN: FieldId = FieldId(2);
    /// Column no part has tokens for.
    const ABSENT_COLUMN: FieldId = FieldId(3);

    fn length_stats(total_tokens: u64, n_scored_docs: u64) -> ColumnLengthStats {
        ColumnLengthStats {
            total_tokens,
            n_scored_docs,
        }
    }

    /// `part_column_length` reads the same entry `part_length_totals`
    /// hands out whole, for each kind of part: recorded totals, derived
    /// totals, derived as unknown, and not derived yet.
    #[test]
    fn part_column_length_matches_part_length_totals() {
        let mut list = list_with_parts(4);
        list.parts[0].fts_length_totals = Some(Arc::new(BTreeMap::from([
            (LENGTH_COLUMN, length_stats(10, 2)),
            (SPARSE_COLUMN, length_stats(4, 1)),
        ])));
        let m = manifest_with_list(list);
        let entries = m.get_all_list_entries();
        m.derived_length_totals.insert(
            entries[1].part_id,
            Some(Arc::new(BTreeMap::from([(
                LENGTH_COLUMN,
                length_stats(6, 3),
            )]))),
        );
        m.derived_length_totals.insert(entries[2].part_id, None);

        for entry in entries.iter() {
            for column in [LENGTH_COLUMN, SPARSE_COLUMN, ABSENT_COLUMN] {
                assert_eq!(
                    m.part_column_length(entry, column),
                    m.part_length_totals(entry)
                        .map(|totals| totals.get(&column).copied()),
                    "part {:?}, column {column:?}",
                    entry.part_id,
                );
            }
        }
        assert_eq!(
            m.part_column_length(&entries[0], LENGTH_COLUMN),
            Some(Some(length_stats(10, 2)))
        );
        assert_eq!(m.part_column_length(&entries[1], SPARSE_COLUMN), Some(None));
        assert_eq!(m.part_column_length(&entries[2], LENGTH_COLUMN), None);
        assert_eq!(m.part_column_length(&entries[3], LENGTH_COLUMN), None);
    }

    /// `get_num_parts` / `get_all_list_entries` read straight off the
    /// attached `Manifest` (the Some-arm of both accessors).
    #[test]
    fn list_accessors_read_from_attached_list() {
        let m = manifest_with_list(list_with_parts(3));
        assert_eq!(m.get_num_parts(), 3);
        assert_eq!(m.get_all_list_entries().len(), 3);
        assert_eq!(m.get_num_parts_loaded(), 0, "nothing eagerly loaded");
        assert!(!m.is_in_process_only(), "a list is attached");

        // No-list manifest takes the None-arms.
        let empty = ManifestSnapshot::empty(opts());
        assert_eq!(empty.get_num_parts(), 0);
        assert!(empty.get_all_list_entries().is_empty());
        assert!(empty.is_in_process_only());
    }

    #[test]
    fn complete_flat_superfiles_rejects_partial_part_view() {
        let mut list = list_with_parts(1);
        list.parts[0].n_superfiles = 1;
        let mut manifest = manifest_with_list(list);
        assert!(
            manifest.complete_flat_superfiles().is_none(),
            "empty resident view cannot represent one listed superfile"
        );

        manifest
            .superfile_list
            .superfiles
            .push(seg_entry(Uuid::new_v4(), 4));
        let complete = manifest
            .complete_flat_superfiles()
            .expect("resident count now matches list");
        assert_eq!(complete.len(), 1);
    }

    /// `get_cached_part_by_id` / `get_cached_part_by_list_idx` return
    /// `None` before any part is fetched into the per-part cache; the
    /// list-index variant resolves the index to a `PartId` first.
    #[test]
    fn cached_part_lookups_miss_before_load() {
        let m = manifest_with_list(list_with_parts(2));
        let known_id = part::PartId(Uuid::from_u128(1));
        assert!(m.get_cached_part_by_id(&known_id).is_none());
        assert!(m.get_cached_part_by_list_idx(0).is_none());
        assert!(m.get_cached_part_by_list_idx(1).is_none());

        // A manifest with no list has no parts to resolve by index.
        let empty = ManifestSnapshot::empty(opts());
        assert!(empty.get_cached_part_by_list_idx(0).is_none());
    }

    /// `ManifestSnapshot::new` with no storage/list takes the in-process-only
    /// constructor branch (loader + list both `None`).
    #[test]
    fn manifest_new_without_storage_is_in_process_only() {
        let m = ManifestSnapshot::new(7, opts(), vec![seg_entry(Uuid::new_v4(), 4)], None, None);
        assert_eq!(m.get_manifest_id(), 7);
        assert!(m.is_in_process_only());
        assert_eq!(m.get_num_parts(), 0);
        assert_eq!(m.superfiles.len(), 1);
    }

    /// `ClusterCentroids::from_fp32` clamps non-finite components to zero.
    #[test]
    fn from_fp32_handles_non_finite_components() {
        let centroids = [f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0];
        let cc = ClusterCentroids::from_fp32(1, 4, &centroids, vec![1]);
        let out = cc.centroid(0);
        assert!(out.iter().all(|v| v.is_finite()));
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[3], 1.0);
    }

    /// `decode_part_off_thread` decodes valid part bytes on the blocking pool
    /// back to a part equal to the original, and surfaces a typed error (not a
    /// panic / task-join failure) on garbage input.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn decode_part_off_thread_roundtrips_and_rejects_garbage() {
        let id = Uuid::new_v4();
        let seg = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 3,
            id_min: -5,
            id_max: 7,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        });
        let part = ManifestPart {
            format_version: part::FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles: vec![seg],
        };
        let bytes = part::encode(&part);

        let decoded = decode_part_off_thread(
            Bytes::from(bytes),
            Arc::new(OpenBlobBudget::unlimited()),
            Arc::new(LegacyNames::none()),
        )
        .await
        .expect("valid part decodes off-thread");
        assert_eq!(decoded.part_id, part.part_id, "part_id round-trips");
        assert_eq!(decoded.superfiles.len(), 1);
        assert_eq!(decoded.superfiles[0].superfile_id, id);
        assert_eq!(decoded.superfiles[0].id_min, -5);
        assert_eq!(decoded.superfiles[0].id_max, 7);

        // Garbage bytes surface a typed error, not a panic.
        let err = decode_part_off_thread(
            Bytes::from_static(b"not-a-valid-part-blob"),
            Arc::new(OpenBlobBudget::unlimited()),
            Arc::new(LegacyNames::none()),
        )
        .await
        .expect_err("garbage bytes must fail to decode");
        assert!(
            matches!(err, ManifestLoadError::Parse(_)),
            "expected a parse error, got {err:?}"
        );
    }

    /// Superfiles per part, so a few commits spread over several parts.
    const SUPERFILES_PER_PART: u64 = 2;
    /// Commits in the fixture: three parts at two superfiles a part.
    const COMMITS: usize = 5;
    /// Commits, one part each, enough that a handle lets several go: it keeps
    /// only its newest few decoded.
    const LET_GO_COMMITS: usize = 8;

    fn commit_titles(st: &Supertable, titles: &[&str]) {
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(titles)).expect("append");
        w.commit().expect("commit");
    }

    /// A table whose superfiles span several manifest parts.
    fn multi_part_table() -> (TempDir, Supertable) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(
            default_supertable_options()
                .with_target_superfiles_per_part(SUPERFILES_PER_PART)
                .with_storage(storage),
        )
        .expect("create");
        for i in 0..COMMITS {
            commit_titles(&st, &[&format!("title {i}")]);
        }
        (dir, st)
    }

    /// A commit carries each part it leaves alone into the next list by
    /// sharing that part's rollups and full-text summaries and length totals,
    /// not copying them, gives the part it writes its own that cover the new
    /// superfile, and the list it then holds encodes to the same bytes as the
    /// one a fresh open reads back.
    #[test]
    fn a_commit_shares_untouched_parts_aggregates_and_encodes_the_list_it_stored() {
        let (dir, st) = multi_part_table();
        let before = st.inner().manifest.load_full();
        commit_titles(&st, &["one more title"]);
        let after = st.inner().manifest.load_full();
        let written: Vec<&ManifestPartEntry> = after
            .get_all_list_entries()
            .iter()
            .filter(|new| {
                !before
                    .get_all_list_entries()
                    .iter()
                    .any(|old| old.part_id == new.part_id)
            })
            .collect();
        assert_eq!(written.len(), 1, "the commit writes one part");
        let written = written[0];
        assert!(
            !before
                .get_all_list_entries()
                .iter()
                .any(|old| Arc::ptr_eq(&old.scalar_stats_agg, &written.scalar_stats_agg)),
            "the written part's rollups are its own"
        );
        assert!(
            !before
                .get_all_list_entries()
                .iter()
                .any(|old| Arc::ptr_eq(&old.fts_summary_agg, &written.fts_summary_agg)),
            "the written part's full-text summaries are its own"
        );
        let totals = written
            .fts_length_totals
            .as_ref()
            .expect("written with totals");
        assert!(
            !before.get_all_list_entries().iter().any(|old| old
                .fts_length_totals
                .as_ref()
                .is_some_and(|old| Arc::ptr_eq(old, totals))),
            "the written part's length totals are its own"
        );
        assert_eq!(
            written.birth_version_range().map(|(_, newest)| newest),
            Some(st.manifest_id()),
            "the written part's rollups cover the new superfile"
        );
        let kept: Vec<(&ManifestPartEntry, &ManifestPartEntry)> = before
            .get_all_list_entries()
            .iter()
            .filter_map(|old| {
                let new = after
                    .get_all_list_entries()
                    .iter()
                    .find(|new| new.part_id == old.part_id)?;
                Some((old, new))
            })
            .collect();
        assert!(kept.len() > 1, "the commit leaves older parts alone");
        for (old, new) in &kept {
            assert!(!old.scalar_stats_agg.is_empty(), "the part records rollups");
            assert!(
                Arc::ptr_eq(&old.scalar_stats_agg, &new.scalar_stats_agg),
                "part {:?}: rollups shared, not copied",
                old.part_id
            );
            assert!(
                Arc::ptr_eq(&old.fts_summary_agg, &new.fts_summary_agg),
                "part {:?}: full-text summaries shared, not copied",
                old.part_id
            );
            let (Some(old_totals), Some(new_totals)) =
                (&old.fts_length_totals, &new.fts_length_totals)
            else {
                panic!("part {:?}: length totals recorded", old.part_id);
            };
            assert!(
                Arc::ptr_eq(old_totals, new_totals),
                "part {:?}: length totals shared, not copied",
                old.part_id
            );
        }

        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let reopened = Supertable::open(
            default_supertable_options()
                .with_target_superfiles_per_part(SUPERFILES_PER_PART)
                .with_storage(storage),
        )
        .expect("open");
        let held = list::encode(after.list.as_ref().expect("a stored list")).expect("encode");
        let stored = list::encode(
            reopened
                .inner()
                .manifest
                .load()
                .list
                .as_ref()
                .expect("a stored list"),
        )
        .expect("encode");
        assert_eq!(held, stored, "the held list encodes as the stored one");
    }

    /// A commit shares the full-text summaries of each part it leaves alone.
    /// A part per commit, so each part holds summaries to share.
    #[test]
    fn a_commit_shares_untouched_parts_full_text_summaries() {
        let dir = TempDir::new().expect("tempdir");
        let st = Supertable::create(part_per_commit(&dir)).expect("create");
        for i in 0..COMMITS {
            commit_titles(&st, &[&format!("title {i}")]);
        }
        let before = st.inner().manifest.load_full();
        commit_titles(&st, &["one more title"]);
        let after = st.inner().manifest.load_full();
        for old in before.get_all_list_entries() {
            let new = after
                .get_all_list_entries()
                .iter()
                .find(|new| new.part_id == old.part_id)
                .expect("a part per commit leaves every older part alone");
            assert!(
                !old.fts_summary_agg.is_empty(),
                "part {:?}: records full-text summaries",
                old.part_id
            );
            assert!(
                Arc::ptr_eq(&old.fts_summary_agg, &new.fts_summary_agg),
                "part {:?}: full-text summaries shared, not copied",
                old.part_id
            );
        }
    }

    /// A list written without length totals gets them derived on the next
    /// commit, which persists each untouched part's derived totals by sharing
    /// them, and the commit after that shares them again.
    #[test]
    fn a_commit_persists_derived_length_totals_by_sharing_them() {
        let (dir, st) = multi_part_table();
        drop(st);
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let runtime = test_runtime();
        let (pointer, _) = runtime
            .block_on(read_pointer(storage.as_ref()))
            .expect("read pointer")
            .expect("pointer");
        let (bytes, _) = runtime
            .block_on(storage.get(&pointer.manifest_uri))
            .expect("list");
        let mut stripped = list::decode(&bytes, &LegacyNames::none()).expect("decode");
        for part in &mut stripped.parts {
            part.fts_length_totals = None;
        }
        let encoded = list::encode(&stripped).expect("encode");
        runtime
            .block_on(storage.put_overwrite(&pointer.manifest_uri, Bytes::from(encoded)))
            .expect("rewrite list");

        let st = Supertable::open(
            default_supertable_options()
                .with_target_superfiles_per_part(SUPERFILES_PER_PART)
                .with_storage(storage),
        )
        .expect("open");
        let before = st.inner().manifest.load_full();
        commit_titles(&st, &["one more title"]);
        let first = st.inner().manifest.load_full();
        commit_titles(&st, &["and one more"]);
        let second = st.inner().manifest.load_full();

        let mut kept = 0;
        for old in before.get_all_list_entries() {
            let (Some(a), Some(b)) = (
                first
                    .get_all_list_entries()
                    .iter()
                    .find(|e| e.part_id == old.part_id),
                second
                    .get_all_list_entries()
                    .iter()
                    .find(|e| e.part_id == old.part_id),
            ) else {
                continue;
            };
            kept += 1;
            let derived = first
                .derived_length_totals
                .get(&old.part_id)
                .and_then(|d| d.value().clone())
                .expect("totals derived for the stripped part");
            let persisted = a.fts_length_totals.as_ref().expect("persisted");
            assert!(
                Arc::ptr_eq(&derived, persisted),
                "part {:?}: the commit persists the derived totals, not a copy",
                old.part_id
            );
            assert!(
                Arc::ptr_eq(
                    persisted,
                    b.fts_length_totals.as_ref().expect("still recorded")
                ),
                "part {:?}: the next commit shares them again",
                old.part_id
            );
        }
        assert!(kept > 1, "both commits leave older parts alone");
    }

    /// Options for a table at `dir` whose every commit writes its own part.
    fn part_per_commit(dir: &TempDir) -> SupertableOptions {
        default_supertable_options()
            .with_part_size_threshold_bytes(1)
            .with_storage(Arc::new(
                LocalFsStorageProvider::new(dir.path()).expect("provider"),
            ))
    }

    /// A runtime for the async calls these tests make outside a handle.
    fn test_runtime() -> Runtime {
        Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("runtime")
    }

    /// The superfile ids of `manifest`'s flat view, in order.
    fn ids_in_order(manifest: &ManifestSnapshot) -> Vec<Uuid> {
        manifest
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect()
    }

    /// A refresh takes a part a commit let go from the flat view only when the
    /// view can stand for it. Here one part's recorded superfile ids do not
    /// match the view, another's entries carry no statistics, as after a
    /// section that failed to read, a third is held under other bytes than
    /// the list names, and a fourth's record lists fewer superfiles than the
    /// part holds: all four are loaded again, held decoded without a record,
    /// and the handle ends with what a fresh open reads.
    #[test]
    fn a_refresh_loads_a_seen_part_again_when_the_flat_view_cannot_stand_for_it() {
        // Opened with statistics, or without and read in later, as the
        // catalog does: either way the snapshot is what says they are loaded.
        for upgraded in [false, true] {
            let dir = TempDir::new().expect("tempdir");
            let st = if upgraded {
                drop(Supertable::create(part_per_commit(&dir)).expect("create"));
                let st = Supertable::open(part_per_commit(&dir).without_statistics())
                    .expect("open without statistics");
                st.load_statistics().expect("read statistics in");
                st
            } else {
                Supertable::create(part_per_commit(&dir)).expect("create")
            };
            for i in 0..LET_GO_COMMITS {
                commit_titles(&st, &[&format!("title {i}")]);
            }
            let held = st.inner().manifest.load_full();
            let let_go: Vec<PartId> = held
                .get_all_list_entries()
                .iter()
                .map(|e| e.part_id)
                .filter(|id| held.get_cached_part_by_id(id).is_none())
                .collect();
            assert!(let_go.len() >= 4, "a commit lets older parts go");
            let (mismatched, unread, rehashed, short) =
                (let_go[0], let_go[1], let_go[2], let_go[3]);
            let unread_ids = Arc::clone(&held.let_go_members[&unread]);
            let mut edited = held.with_next_manifest_id_floor(0);
            let mut members = (*edited.let_go_members).clone();
            members.insert(mismatched, Arc::from([Uuid::new_v4()]));
            members.insert(short, Arc::from(Vec::new()));
            edited.let_go_members = Arc::new(members);
            let list = edited.list.as_mut().expect("a stored list");
            let other_bytes = list.parts.last().expect("a part").content_hash;
            for part in &mut list.parts {
                if part.part_id == rehashed {
                    part.content_hash = other_bytes;
                }
            }
            for entry in &mut edited.superfile_list.superfiles {
                if unread_ids.contains(&entry.superfile_id) {
                    *entry = Arc::new(SuperfileEntry {
                        scalar_stats: ScalarStats::Unavailable,
                        ..(**entry).clone()
                    });
                }
            }
            st.inner().manifest.store(Arc::new(edited));

            let other = Supertable::open(part_per_commit(&dir)).expect("open");
            commit_titles(&other, &["from the other writer"]);
            test_runtime()
                .block_on(st.inner().refresh())
                .expect("refresh");
            let refreshed = st.inner().manifest.load_full();
            for part in [mismatched, unread, rehashed, short] {
                assert!(
                    refreshed.get_cached_part_by_id(&part).is_some(),
                    "upgraded={upgraded}: part {part:?} is loaded again"
                );
                assert!(
                    !refreshed.let_go_members.contains_key(&part),
                    "upgraded={upgraded}: part {part:?} is held, so its record is dropped"
                );
            }
            assert!(
                refreshed
                    .get_all_superfiles()
                    .iter()
                    .all(|e| !e.scalar_stats.is_unavailable()),
                "every entry carries its statistics again"
            );
            let fresh = Supertable::open(part_per_commit(&dir)).expect("open");
            assert_eq!(
                ids_in_order(&refreshed),
                ids_in_order(&fresh.inner().manifest.load())
            );
        }
    }

    /// The parts `held` let go, after asserting that exactly they are
    /// recorded, each with the superfile ids it holds in the flat view.
    fn recorded_let_go_parts(held: &ManifestSnapshot, step: &str) -> HashSet<PartId> {
        let let_go: HashSet<PartId> = held
            .get_all_list_entries()
            .iter()
            .map(|e| e.part_id)
            .filter(|id| held.get_cached_part_by_id(id).is_none())
            .collect();
        assert_eq!(
            held.let_go_members.keys().copied().collect::<HashSet<_>>(),
            let_go,
            "{step}: exactly the parts let go are recorded"
        );
        let flat = held.get_all_superfiles();
        for (part, (start, entry)) in flat_offsets(held.get_all_list_entries()) {
            if let Some(members) = held.let_go_members.get(&part) {
                let ids = flat[start..start + entry.n_superfiles as usize]
                    .iter()
                    .map(|e| e.superfile_id);
                assert!(
                    ids.eq(members.iter().copied()),
                    "{step}: {part:?} records what it held"
                );
            }
        }
        let_go
    }

    /// A part's superfile ids are recorded only when a commit lets the part
    /// go, from what it held, and the record stays through refreshes and the
    /// handle's later commits. A handle that only reads keeps every part
    /// decoded and records nothing, before a refresh or after one.
    #[test]
    fn a_part_is_recorded_only_when_a_commit_lets_it_go() {
        let dir = TempDir::new().expect("tempdir");
        let writer = Supertable::create(part_per_commit(&dir)).expect("create");
        for i in 0..LET_GO_COMMITS {
            commit_titles(&writer, &[&format!("title {i}")]);
        }
        let first = recorded_let_go_parts(&writer.inner().manifest.load_full(), "after commits");
        assert!(!first.is_empty(), "a commit lets older parts go");

        let reader = Supertable::open(part_per_commit(&dir)).expect("open");
        let opened = reader.inner().manifest.load_full();
        assert!(
            opened.let_go_members.is_empty(),
            "a handle that only reads records nothing"
        );
        assert_eq!(opened.get_num_parts_loaded(), opened.get_num_parts());

        let other = Supertable::open(part_per_commit(&dir)).expect("open");
        let runtime = test_runtime();
        commit_titles(&other, &["from the other writer"]);
        runtime.block_on(writer.inner().refresh()).expect("refresh");
        recorded_let_go_parts(&writer.inner().manifest.load_full(), "after a refresh");
        commit_titles(&writer, &["its own commit"]);
        recorded_let_go_parts(&writer.inner().manifest.load_full(), "after its own commit");
        commit_titles(&other, &["again from the other writer"]);
        runtime.block_on(writer.inner().refresh()).expect("refresh");
        let last = recorded_let_go_parts(
            &writer.inner().manifest.load_full(),
            "after another refresh",
        );
        assert!(
            first.is_subset(&last),
            "the parts let go first stay recorded"
        );

        runtime.block_on(reader.inner().refresh()).expect("refresh");
        assert!(
            reader.inner().manifest.load().let_go_members.is_empty(),
            "a handle that only reads records nothing after a refresh"
        );
    }

    fn ids(manifest: &ManifestSnapshot) -> HashSet<Uuid> {
        manifest
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect()
    }

    /// Integer columns enough that a part's rollups pass the inline cap.
    const ROLLUPS_WIDE_COLUMNS: usize = 600;
    /// Rows in each commit of the wide fixture.
    const ROLLUPS_WIDE_ROWS: usize = 3;
    /// Spreads one commit's values from the next: commit `c` writes values
    /// from `c` times this up.
    const ROLLUPS_COMMIT_STRIDE: i64 = 10_000;
    /// Cells of the grid a list is stamped with to read as a hidden one.
    const HIDDEN_CELLS: u32 = 2;
    /// Dimension of that grid's centroids.
    const HIDDEN_DIM: u32 = 4;
    /// Seed of that grid's synthetic centroids.
    const HIDDEN_SEED: u64 = 7;

    /// A title to index and [`ROLLUPS_WIDE_COLUMNS`] nullable integers.
    fn rollups_wide_schema() -> Arc<Schema> {
        let mut fields = vec![Field::new("title", DataType::LargeUtf8, false)];
        fields.extend(
            (0..ROLLUPS_WIDE_COLUMNS).map(|i| Field::new(format!("c_{i}"), DataType::Int64, true)),
        );
        Arc::new(Schema::new(fields))
    }

    /// Options for the wide fixture over `storage`, two superfiles a part.
    fn rollups_wide_options(storage: &Arc<dyn StorageProvider>) -> SupertableOptions {
        SupertableOptions::new(rollups_wide_schema(), vec![FtsConfig::new("title")], vec![])
            .expect("options")
            .with_target_superfiles_per_part(SUPERFILES_PER_PART)
            .with_storage(Arc::clone(storage))
    }

    /// Commit `commit`'s rows: every column its own values, apart from the
    /// next commit's.
    fn commit_wide(st: &Supertable, commit: usize) {
        let schema = rollups_wide_schema();
        let base = i64::try_from(commit).expect("a few commits") * ROLLUPS_COMMIT_STRIDE;
        let mut columns: Vec<ArrayRef> = vec![Arc::new(LargeStringArray::from_iter_values(
            (0..ROLLUPS_WIDE_ROWS).map(|row| format!("title {commit} {row}")),
        ))];
        for c in 0..ROLLUPS_WIDE_COLUMNS {
            let c = i64::try_from(c).expect("a few columns");
            columns.push(Arc::new(Int64Array::from_iter_values(
                (0..ROLLUPS_WIDE_ROWS as i64).map(|row| base + c + row),
            )));
        }
        let batch = RecordBatch::try_new(schema, columns).expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }

    /// A wide table whose superfiles span several parts, and its storage.
    fn wide_rollups_table() -> (TempDir, Arc<dyn StorageProvider>, Supertable) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(rollups_wide_options(&storage)).expect("create");
        for commit in 0..COMMITS {
            commit_wide(&st, commit);
        }
        (dir, storage, st)
    }

    /// The text of the newest manifest list under `root`.
    fn newest_manifest_list(root: &Path) -> String {
        let mut files = Vec::new();
        files_under(root, &mut files);
        let newest = files
            .into_iter()
            .filter(|(path, _)| is_manifest_list(path))
            .max_by(|a, b| a.0.cmp(&b.0))
            .expect("a list");
        read_to_string(newest.0).expect("read the list")
    }

    /// On a wide table every part's rollups live in an object of their own
    /// beside the part, the list names each and carries none, and a fresh
    /// handle reads them back as the commits folded them: equal to rollups
    /// recomputed from the part's superfiles.
    #[test]
    fn a_wide_table_s_rollups_live_beside_its_parts() {
        let (dir, storage, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let written = st.inner().manifest.load_full();
        let entries = written.get_all_list_entries();
        assert!(entries.len() > 1, "the fixture spans several parts");
        for entry in entries {
            let RollupsAt::Stored(reference) = &entry.rollups else {
                panic!("part {} keeps its rollups inline", entry.part_id);
            };
            assert!(
                dir.path().join(&reference.uri).exists(),
                "{}",
                reference.uri
            );
            let part = rt
                .block_on(written.get_part_by_id(entry.part_id))
                .expect("part");
            assert_eq!(
                entry.scalar_stats_agg,
                aggregates::compute(&part.superfiles, None).scalar_stats_agg,
                "part {}: the folded rollups are the part's",
                entry.part_id
            );
        }
        let list = newest_manifest_list(dir.path());
        assert!(!list.contains("scalar_stats_agg_ipc"), "no rollups inline");
        assert!(
            !list.contains("term_range_union") && !list.contains("fts_length_totals"),
            "no full-text facts inline"
        );

        drop(st);
        let fresh = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let read = fresh.inner().manifest.load_full();
        assert_eq!(read.get_all_list_entries().len(), entries.len());
        for (back, entry) in read.get_all_list_entries().iter().zip(entries) {
            assert_eq!(back.rollups, entry.rollups);
            assert_eq!(back.scalar_stats_agg, entry.scalar_stats_agg);
            assert_text_facts_kept(back, entry);
        }
        assert_eq!(
            read.fts_length_stats("title"),
            written.fts_length_stats("title"),
            "the table's token totals, without reading a part"
        );
    }

    /// `back` holds the full-text facts `entry` was written with.
    fn assert_text_facts_kept(back: &ManifestPartEntry, entry: &ManifestPartEntry) {
        assert!(
            !entry.fts_summary_agg.is_empty() && entry.fts_length_totals.is_some(),
            "part {}: the fixture records full-text facts: {} superfiles, {} term summaries, \
             token totals {:?}, rollups {:?}",
            entry.part_id,
            entry.n_superfiles,
            entry.fts_summary_agg.len(),
            entry.fts_length_totals,
            entry.rollups
        );
        assert_eq!(back.fts_summary_agg, entry.fts_summary_agg);
        assert_eq!(back.fts_length_totals, entry.fts_length_totals);
    }

    /// A wide table opened without statistics reads none of its rollups
    /// objects; reading the statistics in place reads each once, and fills
    /// every part's rollups as the commits folded them.
    #[test]
    fn a_wide_table_without_statistics_reads_each_rollups_object_once_in_place() {
        let (dir, _, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let written = st.inner().manifest.load_full();
        let stored: HashSet<String> = written
            .get_all_list_entries()
            .iter()
            .map(|entry| {
                entry
                    .rollups
                    .reference()
                    .expect("stored rollups")
                    .uri
                    .clone()
            })
            .collect();
        assert!(stored.len() > 1, "the fixture spans several parts");
        // A meter of its own: the process-wide one counts every other test's reads too.
        let meter = UsageMeter::new();
        let traced: Arc<dyn StorageProvider> = Arc::new(
            LocalFsStorageProvider::new_with_meter(dir.path(), Arc::clone(&meter))
                .expect("provider"),
        );
        let rollups_gets = || {
            meter
                .take_trace()
                .into_iter()
                .filter(|get| get.uri.contains(MANIFEST_ROLLUPS_DIR))
                .map(|get| get.uri)
                .collect::<Vec<_>>()
        };

        meter.start_trace();
        let fresh =
            Supertable::open(rollups_wide_options(&traced).without_statistics()).expect("open");
        assert_eq!(rollups_gets(), Vec::<String>::new(), "no rollups at open");

        let loaded = fresh.inner().manifest.load_full();
        meter.start_trace();
        let upgraded = rt
            .block_on(loaded.with_statistics())
            .expect("read the statistics");
        let read = rollups_gets();
        assert_eq!(read.len(), stored.len(), "one read per object: {read:?}");
        assert_eq!(read.into_iter().collect::<HashSet<_>>(), stored);
        for (back, entry) in upgraded
            .get_all_list_entries()
            .iter()
            .zip(written.get_all_list_entries())
        {
            assert_eq!(back.scalar_stats_agg, entry.scalar_stats_agg);
        }
    }

    /// A refresh after another writer's commit reads only the rollups of
    /// parts it has not seen: with the objects it already read gone from
    /// storage, it still holds those parts' rollups.
    #[test]
    fn a_refresh_reuses_the_rollups_it_read() {
        let (dir, storage, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let reader = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let before = reader.inner().manifest.load_full();
        for entry in before.get_all_list_entries() {
            let reference = entry.rollups.reference().expect("stored rollups");
            remove_file(dir.path().join(&reference.uri)).expect("remove");
        }
        commit_wide(&st, COMMITS);
        assert!(rt.block_on(reader.refresh()).expect("refresh"), "advanced");
        let after = reader.inner().manifest.load_full();
        let mut kept = 0;
        for entry in after.get_all_list_entries() {
            assert!(
                matches!(entry.rollups, RollupsAt::Stored(_)),
                "part {}: {:?}",
                entry.part_id,
                entry.rollups
            );
            if let Some(seen) = before
                .get_all_list_entries()
                .iter()
                .find(|seen| seen.part_id == entry.part_id)
            {
                assert_eq!(entry.scalar_stats_agg, seen.scalar_stats_agg);
                assert_text_facts_kept(entry, seen);
                kept += 1;
            }
        }
        assert!(kept > 0, "the commit left some parts as they were");
    }

    /// A rollups object that cannot be read leaves its part unread: the
    /// table opens, the part carries no rollups, so every prune keeps it,
    /// and the next commit puts its superfiles in a part of their own rather
    /// than fold rollups that would leave out the part's earlier superfiles.
    /// The token totals queries score with come from the part itself, so they
    /// are what they were.
    #[test]
    fn an_unreadable_rollups_object_leaves_its_part_unread_and_unrewritten() {
        let (dir, storage, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let written = st.inner().manifest.load_full();
        let latest = written
            .get_all_list_entries()
            .last()
            .expect("a part")
            .clone();
        let totals = written.fts_length_stats("title");
        assert!(totals.is_some(), "the fixture knows its token totals");
        drop(st);
        let reference = latest.rollups.reference().expect("stored rollups").clone();
        remove_file(dir.path().join(&reference.uri)).expect("remove");

        let reopened = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let opened = reopened.inner().manifest.load_full();
        let unread = opened
            .get_all_list_entries()
            .last()
            .expect("a part")
            .clone();
        assert_eq!(unread.part_id, latest.part_id);
        assert_eq!(unread.rollups, RollupsAt::Unread(reference.clone()));
        assert!(
            unread.scalar_stats_agg.is_empty() && unread.fts_summary_agg.is_empty(),
            "kept by every prune"
        );
        rt.block_on(opened.derive_length_totals())
            .expect("the part's own totals");
        assert_eq!(opened.fts_length_stats("title"), totals);

        commit_wide(&reopened, COMMITS);
        let committed = reopened.inner().manifest.load_full();
        let entries = committed.get_all_list_entries();
        assert_eq!(
            entries.len(),
            opened.get_all_list_entries().len() + 1,
            "the commit's superfiles have a part of their own"
        );
        assert!(
            entries.iter().any(|entry| entry.part_id == latest.part_id
                && entry.rollups == RollupsAt::Unread(reference.clone())),
            "the unread part is carried over as it was"
        );
        assert_eq!(committed.get_all_superfiles().len(), COMMITS + 1);
    }

    /// Publish `manifest` with every part's rollups inline, as a list before
    /// major 4 carries them, over the pointer `storage` holds now.
    fn publish_with_inline_rollups(
        rt: &Runtime,
        storage: &Arc<dyn StorageProvider>,
        manifest: &ManifestSnapshot,
    ) {
        let inline = manifest.with_list_edited(true, |list| {
            for entry in &mut list.parts {
                entry.rollups = RollupsAt::Inline;
            }
        });
        publish(rt, storage, &inline, &[]);
    }

    /// Publish `manifest` as each part's rollups object held the bounds
    /// alone and its list carried the full-text facts, over the pointer
    /// `storage` holds now.
    fn publish_with_bounds_only_rollups(
        rt: &Runtime,
        storage: &Arc<dyn StorageProvider>,
        manifest: &ManifestSnapshot,
    ) {
        let mut objects = Vec::new();
        let earlier = manifest.with_list_edited(true, |list| {
            for entry in &mut list.parts {
                let bytes = rollups::encode_bounds_only(entry.part_id, &entry.scalar_stats_agg);
                let content_hash = ContentHash::of(&bytes);
                let uri = rollups_uri(&content_hash);
                entry.rollups = RollupsAt::StoredBounds(RollupsRef {
                    uri: uri.clone(),
                    content_hash,
                    size_bytes: bytes.len() as u64,
                });
                objects.push((uri, Bytes::from(bytes)));
            }
        });
        publish(rt, storage, &earlier, &objects);
    }

    /// Publish `manifest` and `objects` over the pointer `storage` holds now.
    fn publish(
        rt: &Runtime,
        storage: &Arc<dyn StorageProvider>,
        manifest: &ManifestSnapshot,
        objects: &[(String, Bytes)],
    ) {
        let (_, meta) = rt
            .block_on(read_pointer(storage.as_ref()))
            .expect("read pointer")
            .expect("pointer present");
        let etag = meta.etag.expect("localfs pointer etag");
        rt.block_on(manifest.write(storage.as_ref(), Some(etag.as_str()), objects))
            .expect("publish the list");
    }

    /// A table whose rollups objects hold the bounds alone, its full-text
    /// facts in the list: it opens with both, and the next commit moves each
    /// part's into one object, after which the list carries neither, a second
    /// move finds nothing, and a fresh handle reads back what the parts had.
    #[test]
    fn a_commit_moves_full_text_facts_an_earlier_list_carried_into_objects() {
        let (dir, storage, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let written = st.inner().manifest.load_full();
        drop(st);
        publish_with_bounds_only_rollups(&rt, &storage, &written);
        assert!(
            newest_manifest_list(dir.path()).contains("term_range_union"),
            "the fixture's list carries its full-text facts"
        );

        let reopened = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let earlier = reopened.inner().manifest.load_full();
        for (back, entry) in earlier
            .get_all_list_entries()
            .iter()
            .zip(written.get_all_list_entries())
        {
            assert!(
                matches!(back.rollups, RollupsAt::StoredBounds(_)),
                "part {}: {:?}",
                back.part_id,
                back.rollups
            );
            assert_eq!(back.scalar_stats_agg, entry.scalar_stats_agg);
            assert_text_facts_kept(back, entry);
        }

        commit_wide(&reopened, COMMITS);
        let list = newest_manifest_list(dir.path());
        assert!(
            !list.contains("term_range_union") && !list.contains("fts_length_totals"),
            "no full-text facts inline after the commit"
        );
        let committed = reopened.inner().manifest.load_full();
        assert!(
            committed
                .with_list_edited(false, |_| {})
                .store_inline_rollups()
                .expect("move")
                .is_empty(),
            "a second move finds nothing inline"
        );

        drop(reopened);
        let fresh = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let read = fresh.inner().manifest.load_full();
        let mut untouched = 0;
        for back in read.get_all_list_entries() {
            assert!(
                matches!(back.rollups, RollupsAt::Stored(_)),
                "part {}: {:?}",
                back.part_id,
                back.rollups
            );
            if let Some(was) = written
                .get_all_list_entries()
                .iter()
                .find(|was| was.part_id == back.part_id)
            {
                assert_eq!(back.scalar_stats_agg, was.scalar_stats_agg);
                assert_text_facts_kept(back, was);
                untouched += 1;
            }
        }
        assert!(untouched > 0, "the commit left some parts as they were");
    }

    /// A rollups object written while its part's token totals were unknown
    /// is replaced by the first commit that derives them, so later handles
    /// read them instead of the part.
    #[test]
    fn a_commit_stores_the_length_totals_an_object_lacked() {
        let (_dir, storage, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let written = st.inner().manifest.load_full();
        drop(st);
        let mut without = written.with_list_edited(true, |list| {
            for entry in &mut list.parts {
                entry.fts_length_totals = None;
                entry.rollups = RollupsAt::Inline;
            }
        });
        let objects = without.store_inline_rollups().expect("move");
        assert!(!objects.is_empty(), "the fixture stores its rollups");
        publish(&rt, &storage, &without, &objects);

        let reopened = Supertable::open(rollups_wide_options(&storage)).expect("open");
        assert!(
            reopened
                .inner()
                .manifest
                .load_full()
                .get_all_list_entries()
                .iter()
                .all(|entry| entry.rollups.holds_text() && entry.fts_length_totals.is_none()),
            "stored, and without totals"
        );
        commit_wide(&reopened, COMMITS);
        drop(reopened);

        let fresh = Supertable::open(rollups_wide_options(&storage)).expect("open");
        for entry in fresh.inner().manifest.load_full().get_all_list_entries() {
            assert!(entry.rollups.holds_text(), "part {}", entry.part_id);
            assert!(
                entry.fts_length_totals.is_some(),
                "part {}: totals stored",
                entry.part_id
            );
        }
    }

    /// A wide table whose list carries its parts' rollups inline, as a list
    /// before major 4 does: the next commit moves every part's rollups into
    /// an object of its own, byte for byte what a fresh encode of them
    /// writes, the list after it names them and carries none, and a fresh
    /// handle reads back the rollups the inline list held. Moving them again
    /// moves nothing, and a retried move names the same objects.
    #[test]
    fn a_commit_moves_rollups_an_earlier_list_left_inline_into_objects() {
        let (dir, storage, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let written = st.inner().manifest.load_full();
        drop(st);
        publish_with_inline_rollups(&rt, &storage, &written);
        assert!(
            newest_manifest_list(dir.path()).contains("scalar_stats_agg_ipc"),
            "the fixture's list carries its rollups inline"
        );

        let reopened = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let inline = reopened.inner().manifest.load_full();
        assert!(
            inline
                .get_all_list_entries()
                .iter()
                .all(|entry| entry.rollups == RollupsAt::Inline),
            "the reopened list reads as inline"
        );
        commit_wide(&reopened, COMMITS);
        let committed = reopened.inner().manifest.load_full();
        let mut moved = 0;
        for entry in committed.get_all_list_entries() {
            let RollupsAt::Stored(reference) = &entry.rollups else {
                panic!("part {} keeps its rollups inline", entry.part_id);
            };
            let bytes = read(dir.path().join(&reference.uri)).expect("the rollups object");
            if let Some(was) = inline
                .get_all_list_entries()
                .iter()
                .find(|was| was.part_id == entry.part_id)
            {
                let fresh = rollups::encode(
                    was.part_id,
                    &was.scalar_stats_agg,
                    &was.fts_summary_agg,
                    was.fts_length_totals.as_deref(),
                )
                .expect("one-row bounds")
                .expect("past the inline cap");
                assert_eq!(
                    bytes, fresh,
                    "part {}: the object a fresh encode of its inline rollups writes",
                    entry.part_id
                );
                moved += 1;
            }
        }
        assert!(moved > 0, "the commit moved parts it did not rebuild");
        assert!(
            !newest_manifest_list(dir.path()).contains("scalar_stats_agg_ipc"),
            "no rollups inline after the commit"
        );

        fn named(snapshot: &ManifestSnapshot) -> Vec<(PartId, RollupsAt)> {
            snapshot
                .get_all_list_entries()
                .iter()
                .map(|entry| (entry.part_id, entry.rollups.clone()))
                .collect()
        }
        let mut again = committed.with_list_edited(false, |_| {});
        assert!(
            again.store_inline_rollups().expect("move").is_empty(),
            "a second move finds nothing inline"
        );
        assert_eq!(named(&again), named(&committed), "and changes no entry");
        let first = inline
            .with_list_edited(false, |_| {})
            .store_inline_rollups()
            .expect("move");
        let retried = inline
            .with_list_edited(false, |_| {})
            .store_inline_rollups()
            .expect("move");
        assert!(!first.is_empty());
        assert_eq!(first, retried, "a retried move writes the same objects");

        drop(reopened);
        let fresh = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let read = fresh.inner().manifest.load_full();
        assert_eq!(
            read.get_all_list_entries().len(),
            committed.get_all_list_entries().len()
        );
        let mut untouched = 0;
        for back in read.get_all_list_entries() {
            assert!(
                matches!(back.rollups, RollupsAt::Stored(_)),
                "part {}: {:?}",
                back.part_id,
                back.rollups
            );
            if let Some(was) = inline
                .get_all_list_entries()
                .iter()
                .find(|was| was.part_id == back.part_id)
            {
                assert_eq!(
                    back.scalar_stats_agg, was.scalar_stats_agg,
                    "part {}: the rollups the inline list held",
                    back.part_id
                );
                untouched += 1;
            }
        }
        assert!(untouched > 0, "the commit left some parts as they were");
    }

    /// Rollups under the inline cap stay inline: a narrow table's commit
    /// writes no rollups object and its list still carries them. The commit
    /// remembers each part it found under the cap, so the next one does not
    /// encode it again, and forgets a part once a list no longer holds it.
    #[test]
    fn a_commit_leaves_rollups_under_the_cap_inline() {
        let (dir, st) = multi_part_table();
        commit_titles(&st, &["one more title"]);
        let committed = st.inner().manifest.load_full();
        assert!(committed.get_all_list_entries().len() > 1);
        assert!(
            committed
                .get_all_list_entries()
                .iter()
                .all(|entry| entry.rollups == RollupsAt::Inline),
            "narrow rollups stay inline"
        );
        let mut files = Vec::new();
        files_under(dir.path(), &mut files);
        assert!(
            !files
                .iter()
                .any(|(path, _)| path.to_string_lossy().contains(MANIFEST_ROLLUPS_DIR)),
            "no rollups object written"
        );

        for entry in committed.get_all_list_entries() {
            assert!(
                committed.rollups_known_to_fit(entry.part_id),
                "part {} is remembered under the cap",
                entry.part_id
            );
        }
        let mut dropped = None;
        let mut smaller = committed.with_list_edited(false, |list| {
            dropped = list.parts.pop().map(|entry| entry.part_id);
        });
        let dropped = dropped.expect("a part to drop");
        assert!(
            smaller.store_inline_rollups().expect("move").is_empty(),
            "nothing to move"
        );
        assert!(
            !committed.rollups_known_to_fit(dropped),
            "a part the list no longer holds is forgotten"
        );
    }

    /// A hidden manifest keeps every part's rollups inline, past the cap or
    /// not: moving them writes nothing and changes no entry.
    #[test]
    fn a_hidden_manifest_keeps_its_rollups_inline() {
        let (_dir, storage, st) = wide_rollups_table();
        let rt = Runtime::new().expect("runtime");
        let written = st.inner().manifest.load_full();
        drop(st);
        publish_with_inline_rollups(&rt, &storage, &written);
        let reopened = Supertable::open(rollups_wide_options(&storage)).expect("open");
        let (clusters, _) = synth_clusters(HIDDEN_CELLS, HIDDEN_DIM, HIDDEN_SEED);
        let mut hidden = reopened
            .inner()
            .manifest
            .load_full()
            .with_list_edited(false, |list| {
                list.partition_strategy = PartitionStrategy::VectorCell {
                    column: "emb".into(),
                    clusters,
                    routing: CellRoutingParams::default(),
                };
            });
        assert!(
            hidden.store_inline_rollups().expect("move").is_empty(),
            "nothing written"
        );
        assert!(
            hidden
                .get_all_list_entries()
                .iter()
                .all(|entry| entry.rollups == RollupsAt::Inline),
            "every entry kept inline"
        );
    }

    #[test]
    fn a_retry_reuses_the_parts_an_earlier_attempt_rebuilt() {
        let (_dir, st) = multi_part_table();
        let rt = Runtime::new().expect("runtime");
        let base = st.inner().manifest.load_full();
        assert!(
            base.get_all_list_entries().len() > 1,
            "the fixture spans several parts"
        );
        // One superfile out of the first part, which keeps the other.
        let removed: Vec<Arc<SuperfileEntry>> = vec![Arc::clone(&base.get_all_superfiles()[0])];

        // Each rebuild mints a new part id, so without the cache two
        // attempts never produce the same part.
        let (_, once) = rt
            .block_on(base.update_preserving_birth_versions(&[], &removed, None))
            .expect("update");
        let (_, twice) = rt
            .block_on(base.update_preserving_birth_versions(&[], &removed, None))
            .expect("update");
        assert_ne!(once[0].part.part_id, twice[0].part.part_id);

        let mut rebuilt = RebuiltParts::default();
        let (_, first) = rt
            .block_on(base.update_preserving_birth_versions(&[], &removed, Some(&mut rebuilt)))
            .expect("first attempt");
        assert_eq!(first.len(), 1, "only the first part is rebuilt");

        // Another commit lands; it touches only the last part.
        commit_titles(&st, &["winner"]);
        let winner = st.inner().manifest.load_full();
        let (successor, retry) = rt
            .block_on(winner.update_preserving_birth_versions(&[], &removed, Some(&mut rebuilt)))
            .expect("retry");

        assert_eq!(retry.len(), 1);
        assert_eq!(
            retry[0].part.part_id, first[0].part.part_id,
            "the retry reuses the rebuilt part"
        );
        assert_eq!(
            retry[0].encoded.as_ptr(),
            first[0].encoded.as_ptr(),
            "the retry shares the first attempt's bytes rather than copying them"
        );
        let mut expected = ids(&winner);
        expected.remove(&removed[0].superfile_id);
        assert_eq!(
            ids(&successor),
            expected,
            "the winner's superfile is kept, the removed one dropped"
        );

        // Other removals rebuild the part again.
        let other: Vec<Arc<SuperfileEntry>> = vec![Arc::clone(&base.get_all_superfiles()[1])];
        let (_, fresh) = rt
            .block_on(winner.update_preserving_birth_versions(&[], &other, Some(&mut rebuilt)))
            .expect("other removals");
        assert_ne!(fresh[0].part.part_id, first[0].part.part_id);
    }

    /// Removals load only the parts the flat view places them in, so the
    /// flat view must stay in part order through appends, part splits and
    /// removals.
    #[test]
    fn the_flat_view_places_each_superfile_in_its_part() {
        let (_dir, st) = multi_part_table();
        let rt = Runtime::new().expect("runtime");
        let base = st.inner().manifest.load_full();
        let removed: Vec<Arc<SuperfileEntry>> = vec![Arc::clone(&base.get_all_superfiles()[0])];
        let (after_removal, _) = rt
            .block_on(base.update_preserving_birth_versions(&[], &removed, None))
            .expect("update");

        for manifest in [&*base, &after_removal] {
            for entry in manifest.get_all_list_entries() {
                let part = rt
                    .block_on(manifest.get_part_by_id(entry.part_id))
                    .expect("part");
                let in_part: HashSet<Uuid> =
                    part.superfiles.iter().map(|s| s.superfile_id).collect();
                assert_eq!(
                    manifest.parts_holding(&in_part),
                    Some(HashSet::from([entry.part_id])),
                );
            }
        }
    }

    #[test]
    fn rebuilt_parts_past_the_cap_are_rebuilt_on_retry() {
        let (_dir, st) = multi_part_table();
        let rt = Runtime::new().expect("runtime");
        let base = st.inner().manifest.load_full();
        let superfiles = base.get_all_superfiles();
        // The whole first part, and one superfile of the second.
        let removed: Vec<Arc<SuperfileEntry>> = [0, 1, 2]
            .iter()
            .map(|&i| Arc::clone(&superfiles[i]))
            .collect();
        // No room for any rebuilt part's bytes.
        let mut rebuilt = RebuiltParts {
            max_bytes: 0,
            ..RebuiltParts::default()
        };
        let (_, first) = rt
            .block_on(base.update_preserving_birth_versions(&[], &removed, Some(&mut rebuilt)))
            .expect("first attempt");
        assert_eq!(first.len(), 1, "only the second part is rebuilt");
        assert_eq!(rebuilt.bytes, 0, "nothing past the cap is kept");
        // Outcomes that hold no bytes are kept whatever the cap. The third
        // part's birth versions hold no removal, so it is skipped unloaded
        // and nothing records it.
        let kept = |want: fn(&RebuiltPart) -> bool| rebuilt.by_source.values().any(want);
        assert!(kept(|o| matches!(o, RebuiltPart::Dropped)));
        assert!(!kept(|o| matches!(o, RebuiltPart::Unchanged)));
        assert!(!kept(|o| matches!(o, RebuiltPart::Rebuilt(_))));

        let (successor, retry) = rt
            .block_on(base.update_preserving_birth_versions(&[], &removed, Some(&mut rebuilt)))
            .expect("retry");
        assert_ne!(
            retry[0].part.part_id, first[0].part.part_id,
            "rebuilt again"
        );
        let mut expected = ids(&base);
        for entry in &removed {
            expected.remove(&entry.superfile_id);
        }
        assert_eq!(ids(&successor), expected);
    }

    #[test]
    fn a_retry_rebuilds_a_part_the_winner_changed() {
        let (_dir, st) = multi_part_table();
        let rt = Runtime::new().expect("runtime");
        let base = st.inner().manifest.load_full();
        let removed: Vec<Arc<SuperfileEntry>> = vec![Arc::clone(&base.get_all_superfiles()[0])];
        let mut rebuilt = RebuiltParts::default();
        let (_, first) = rt
            .block_on(base.update_preserving_birth_versions(&[], &removed, Some(&mut rebuilt)))
            .expect("first attempt");

        // The winner removes the other superfile of the same part, so the
        // part the first attempt rebuilt is no longer the base's.
        let other = Arc::clone(&base.get_all_superfiles()[1]);
        let (changed, _) = rt
            .block_on(base.update(&[], &[Arc::clone(&other)]))
            .expect("winner");
        let (successor, retry) = rt
            .block_on(changed.update_preserving_birth_versions(&[], &removed, Some(&mut rebuilt)))
            .expect("retry");

        assert!(
            retry
                .iter()
                .all(|p| p.part.part_id != first[0].part.part_id),
            "the stale rebuild is not reused"
        );
        let successor_ids = ids(&successor);
        assert!(!successor_ids.contains(&removed[0].superfile_id));
        assert!(
            !successor_ids.contains(&other.superfile_id),
            "the winner's removal stands"
        );
    }

    /// Ids a superfile's constant groups take: a lone id, a sparse handful spanning roaring
    /// containers, and a short run with holes.
    const ID_SET_SHAPES: &[&[u32]] = &[&[7], &[3, 900, 70_000], &[1, 2, 4, 5, 6, 8, 9, 10]];

    /// A set of ids reads back as the same ids in either form, keeps the smaller one, and
    /// bytes that are not a set are refused rather than read as one.
    #[test]
    fn id_sets_round_trip_in_their_smaller_form() {
        let dense: Vec<u32> = (100..7_000).filter(|id| id % 97 != 0).collect();
        let full: Vec<u32> = (0..70_000).collect();
        let shapes = ID_SET_SHAPES
            .iter()
            .map(|ids| ids.to_vec())
            .chain([dense.clone(), full]);
        for ids in shapes {
            let bitmap: RoaringBitmap = ids.iter().copied().collect();
            let plain_bytes = bitmap.serialized_size();
            let set = IdSet::of(bitmap);
            assert!(set.bits.serialized_size() <= plain_bytes, "{ids:?}");
            let read = IdSet::from_bytes(&set.to_bytes()).expect("read back");
            assert_eq!(read, set);
            assert_eq!(read.iter().collect::<Vec<_>>(), ids);
            let (lo, hi) = (ids[0], ids[ids.len() - 1]);
            for id in lo.saturating_sub(2)..=hi + 2 {
                assert_eq!(read.contains(id), ids.binary_search(&id).is_ok(), "{id}");
            }
        }
        assert!(IdSet::of(dense.iter().copied().collect()).complement);
        assert!(!IdSet::of([3, 900, 70_000].into_iter().collect()).complement);
        let good = IdSet::of([1, 5].into_iter().collect()).to_bytes();
        let mut bad_form = good.clone();
        bad_form[0] = 2;
        let mut inverted = good.clone();
        inverted[1..1 + size_of::<u32>()].copy_from_slice(&9u32.to_le_bytes());
        let mut too_wide = IdSet::of([0, 1].into_iter().collect()).to_bytes();
        too_wide[1 + size_of::<u32>()..ID_SET_HEADER_BYTES]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        for bytes in [
            &good[..3],
            &bad_form[..],
            &inverted[..],
            &too_wide[..],
            &good[..good.len() - 1],
        ] {
            assert!(IdSet::from_bytes(bytes).is_err(), "{bytes:?}");
        }
    }

    /// Lists in the history the walk tests build, so a walk from the newest
    /// back to the landed list takes many steps.
    const WALK_HISTORY_LISTS: u64 = 40;
    /// The id of the list a commit attempt landed in those tests.
    const LANDED_ID: u64 = 5;
    /// Commit tokens of the lists in those tests: the commit's own, and every
    /// other writer's.
    const OWN_TOKEN: u128 = 0xA11CE;
    const PEER_TOKEN: u128 = 0xB0B;

    /// The list the walk tests' commit landed.
    fn landed() -> (u64, Uuid) {
        (LANDED_ID, Uuid::from_u128(OWN_TOKEN))
    }

    /// A list at `id`, built on `parent`, carrying `token`.
    fn lineage_list(id: u64, parent: Option<u64>, token: u128) -> list::Manifest {
        let mut list = list_with_parts(0);
        list.manifest_id = id;
        list.parent_manifest_id = parent;
        list.commit_token = Uuid::from_u128(token);
        list
    }

    /// Lists 1..=`WALK_HISTORY_LISTS`, each built on the one before except
    /// where `parent_of` says otherwise and carrying `token_of` its id, on
    /// metered local storage behind a [`FaultStorage`]. Returns the lineage of
    /// the list at `current_at`, as a reload would hold it in memory; the meter
    /// traces the reads from then on.
    async fn stored_history(
        directory: &TempDir,
        parent_of: impl Fn(u64) -> Option<u64>,
        token_of: impl Fn(u64) -> u128,
        current_at: u64,
    ) -> (Arc<FaultStorage>, Arc<UsageMeter>, ListLineage) {
        let meter = UsageMeter::new();
        let local: Arc<dyn StorageProvider> = Arc::new(
            LocalFsStorageProvider::new_with_meter(directory.path(), Arc::clone(&meter))
                .expect("provider"),
        );
        for id in 1..=WALK_HISTORY_LISTS {
            let list = lineage_list(id, parent_of(id), token_of(id));
            write_manifest(local.as_ref(), &list)
                .await
                .expect("write list");
        }
        let current = ListLineage::of(&lineage_list(
            current_at,
            parent_of(current_at),
            token_of(current_at),
        ));
        meter.start_trace();
        (FaultStorage::wrap(local), meter, current)
    }

    /// The token of every list but the landed one.
    fn peer_token_but_landed(id: u64) -> u128 {
        if id == LANDED_ID {
            OWN_TOKEN
        } else {
            PEER_TOKEN
        }
    }

    /// The objects read since the last call, in order.
    fn reads(meter: &UsageMeter) -> Vec<String> {
        meter.take_trace().into_iter().map(|get| get.uri).collect()
    }

    #[tokio::test]
    async fn the_walk_finds_the_landed_list_far_back_past_lists_off_the_history() {
        // Lists 6 and 20 landed but lost their swaps, so the history steps
        // over both. From the reloaded list at the head, the walk reaches the
        // landed list at 5 reading one list per step on the history, and
        // neither of those.
        const ORPHANS: [u64; 2] = [LANDED_ID + 1, 20];
        let directory = TempDir::new().expect("tempdir");
        let (faults, meter, current) = stored_history(
            &directory,
            |id| {
                let stepped_over = ORPHANS
                    .iter()
                    .any(|&orphan| id == orphan || id == orphan + 1);
                id.checked_sub(if stepped_over { 2 } else { 1 })
            },
            peer_token_but_landed,
            WALK_HISTORY_LISTS,
        )
        .await;
        for unread in ORPHANS {
            faults.fail(FaultOp::Get, &manifest_uri(unread), usize::MAX);
        }
        assert!(
            landed_list_published(faults.as_ref(), Some(current), landed())
                .await
                .expect("the history is whole")
        );
        assert_eq!(faults.fired(), 0, "no list off the history was read");
        let expected: Vec<String> = (LANDED_ID..WALK_HISTORY_LISTS)
            .filter(|id| !ORPHANS.contains(id))
            .rev()
            .map(manifest_uri)
            .collect();
        assert_eq!(reads(&meter), expected);
    }

    #[tokio::test]
    async fn the_reloaded_list_settles_the_usual_cases_without_a_read() {
        // A reload holding no list, or one short of the landed list, means
        // nothing was published; the landed list itself means the commit's own
        // swap went through; a list built on one older than the landed list
        // means a peer stepped over it. None of these reads a list.
        let built_on_one_before = |id: u64| id.checked_sub(1);
        let peer_stepped_over = |id: u64| id.checked_sub(if id == LANDED_ID + 1 { 2 } else { 1 });
        let cases: [(&str, &dyn Fn(u64) -> Option<u64>, Option<u64>, bool); 4] = [
            ("no list loaded", &built_on_one_before, None, false),
            (
                "loaded short of the landed list",
                &built_on_one_before,
                Some(LANDED_ID - 1),
                false,
            ),
            (
                "loaded the landed list",
                &built_on_one_before,
                Some(LANDED_ID),
                true,
            ),
            (
                "a peer stepped over it",
                &peer_stepped_over,
                Some(LANDED_ID + 1),
                false,
            ),
        ];
        for (case, parent_of, current_at, published) in cases {
            let directory = TempDir::new().expect("tempdir");
            let (faults, meter, current) = stored_history(
                &directory,
                parent_of,
                peer_token_but_landed,
                current_at.unwrap_or(LANDED_ID),
            )
            .await;
            let current = current_at.map(|_| current);
            let answer = landed_list_published(faults.as_ref(), current, landed())
                .await
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            assert_eq!(answer, published, "{case}");
            assert_eq!(reads(&meter), Vec::<String>::new(), "{case}");
        }
    }

    #[tokio::test]
    async fn the_walk_checks_the_token_of_the_list_at_the_landed_id() {
        // A list built on the landed list's id is read back and its token
        // checked: a sweep may have reclaimed the landed list, never published,
        // and a peer's commit taken its id since. A landed list no longer
        // stored at all may have been published and deleted by a later
        // commit's reclaim, so the commit cannot tell (`None`).
        for (case, token_at_landed, published) in [
            ("the landed list", Some(OWN_TOKEN), Some(true)),
            ("a peer's list at its id", Some(PEER_TOKEN), Some(false)),
            ("nothing stored at its id", None, None),
        ] {
            let directory = TempDir::new().expect("tempdir");
            let (faults, meter, current) = stored_history(
                &directory,
                |id| id.checked_sub(1),
                |id| match token_at_landed {
                    Some(token) if id == LANDED_ID => token,
                    _ => PEER_TOKEN,
                },
                LANDED_ID + 1,
            )
            .await;
            if token_at_landed.is_none() {
                remove_file(directory.path().join(manifest_uri(LANDED_ID)))
                    .expect("reclaim the landed list");
            }
            let answer = landed_list_published(faults.as_ref(), Some(current), landed()).await;
            match (&answer, published) {
                (Ok(answer), Some(published)) if *answer == published => {}
                (Err(CommitError::OutcomeUnknown(_)), None) => {}
                _ => panic!("{case}: expected {published:?}, got {answer:?}"),
            }
            let read: Vec<String> = token_at_landed
                .map(|_| manifest_uri(LANDED_ID))
                .into_iter()
                .collect();
            assert_eq!(reads(&meter), read, "{case}");
        }
    }

    #[tokio::test]
    async fn the_walk_answers_where_the_history_stops() {
        // Where the table's history ends short of the landed list at a list
        // written before lists named their parent, the walk says not
        // published, so the commit retries as it did before lists named their
        // parent. Where storage fails a list read, the commit cannot tell.
        // Where a reclaim has deleted a list the walk needs, the landed list
        // is read instead: still stored, it was never published, as a reclaim
        // deletes older lists first; gone, or another writer's list in its
        // place, the commit cannot tell.
        const PARENTLESS_ID: u64 = 30;
        const UNREADABLE_ID: u64 = 35;
        const RECLAIMED_ID: u64 = 38;
        let directory = TempDir::new().expect("tempdir");
        let (faults, _meter, current) = stored_history(
            &directory,
            |id| (id != PARENTLESS_ID).then(|| id - 1),
            peer_token_but_landed,
            WALK_HISTORY_LISTS,
        )
        .await;
        let walk = || landed_list_published(faults.as_ref(), Some(current), landed());
        let parentless = walk().await;
        assert!(matches!(parentless, Ok(false)), "{parentless:?}");
        let unknown_at = |answer: Result<bool, CommitError>, id: u64| match answer {
            Err(CommitError::OutcomeUnknown(unknown)) => {
                assert_eq!(unknown.list, landed());
                assert!(
                    unknown.to_string().contains(&format!("list {id}")),
                    "{unknown}"
                )
            }
            other => panic!("expected an unknown outcome at {id}, got {other:?}"),
        };
        faults.fail(FaultOp::Get, &manifest_uri(UNREADABLE_ID), usize::MAX);
        unknown_at(walk().await, UNREADABLE_ID);
        faults.clear();
        faults
            .delete(&manifest_uri(RECLAIMED_ID))
            .await
            .expect("reclaim a list");
        let landed_stored = walk().await;
        assert!(matches!(landed_stored, Ok(false)), "{landed_stored:?}");
        faults
            .delete(&manifest_uri(LANDED_ID))
            .await
            .expect("reclaim the landed list");
        unknown_at(walk().await, LANDED_ID);
        write_manifest(
            faults.as_ref(),
            &lineage_list(LANDED_ID, Some(LANDED_ID - 1), PEER_TOKEN),
        )
        .await
        .expect("a writer retakes the landed id");
        unknown_at(walk().await, LANDED_ID);
    }

    #[tokio::test]
    async fn the_walk_stops_at_a_list_whose_parent_is_not_older() {
        // A list built on itself, or on a later list, would send the walk
        // round the same lists for ever; the commit cannot tell instead.
        const BROKEN_ID: u64 = 33;
        for (case, broken_parent) in [("itself", BROKEN_ID), ("a later list", BROKEN_ID + 3)] {
            let directory = TempDir::new().expect("tempdir");
            let (faults, _meter, current) = stored_history(
                &directory,
                |id| {
                    Some(if id == BROKEN_ID {
                        broken_parent
                    } else {
                        id - 1
                    })
                },
                |_| PEER_TOKEN,
                WALK_HISTORY_LISTS,
            )
            .await;
            match landed_list_published(faults.as_ref(), Some(current), landed()).await {
                Err(CommitError::OutcomeUnknown(unknown)) => assert!(
                    unknown
                        .to_string()
                        .contains(&format!("list {BROKEN_ID}: its parent is not older")),
                    "{case}: {unknown}"
                ),
                other => panic!("{case}: expected an unknown outcome, got {other:?}"),
            }
        }
    }
}
