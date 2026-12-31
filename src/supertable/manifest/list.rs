// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `Manifest` — the top-tier of the two-tier hierarchical manifest.
//! A small JSON document (~MB even at 1M superfiles) that references one or
//! more [`ManifestPart`] files by URI + content hash, carries the
//! table-level metadata (schema, column configs, partition strategy), and
//! surfaces per-part aggregate skip summaries that drive list-level pruning.
//!
//! Format: compact JSON in a fixed field order, so equal content encodes
//! to equal bytes. Every commit rewrites the list whole, so it carries no
//! whitespace.
//!
//! [`ManifestPart`]: super::part::ManifestPart

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, hash_map::Entry},
    hash::{Hash, Hasher},
    mem, slice,
    sync::Arc,
};

use arrow::compute::concat;
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, RecordBatch, UInt64Array,
    cast::AsArray,
    types::{
        Decimal128Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
        UInt32Type, UInt64Type,
    },
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use datafusion::scalar::ScalarValue;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use uuid::Uuid;

use crate::{
    superfile::fts::reader::ColumnLengthStats,
    supertable::{
        idempotency::Idempotency,
        manifest::{
            HEAD_BYTES, add_sum_arrays,
            bloom::Bloom,
            column_hll, column_min_max, column_sum,
            encoding::{
                DecodeError, EncodeError, decode_cluster_centroids, decode_length1_array,
                decode_scalar_stats, decode_value_counts, detach_bound, encode_cluster_centroids,
                encode_scalar_stats, require_single_row_bounds,
            },
            head8,
            hll::{HLL_REGISTERS, HllSketch},
            merge_min_max_arrays,
            part::{BLAKE3_DIGEST_BYTES, BLAKE3_HEX_LEN, ContentHash, PartId},
            rollups::{RollupsAt, RollupsRef, TextFacts},
            scale_sum,
            summaries::{SummariesRef, table_sketch},
            term_range::prefix_overlaps_range,
        },
        opann::RERANK_LAW_POOL_CELLS,
        schema::{FieldId, LegacyNames, TableSchema, field_id_of, parse_wire_key, wire_key},
    },
    utils::names::{Positions, positions_by_name},
};

/// Wire format version for the manifest list.
///
/// The major this engine writes; it reads this one and the two before
/// it ([`FORMAT_MAJOR_INLINE`], [`FORMAT_MAJOR_NAMED`]), and refuses any
/// other, as the [`super::part::FORMAT_VERSION`] policy does for parts.
/// Minor differences are accepted.
///
/// Major 3 moves a part's per-column statistics into a summaries section
/// the list entry names, and carries the part's rollups as one Arrow IPC
/// batch (`scalar_stats_agg_ipc`) in place of one IPC stream per bound.
/// A reader of major 2 knows neither: it finds every sectioned superfile
/// without statistics and the rollups empty, which reads correctly, but
/// writing, it folds the latest part's rollup from its own appends alone
/// and rewrites the list without the section references. The part-level
/// pruner then drops superfiles that match, and the sections are lost.
/// So a major 2 engine must refuse the list rather than open it, which
/// the major bump makes it do.
///
/// Major 4 moves a part's rollups, when they are larger than
/// [`super::rollups::INLINE_ROLLUPS_MAX_BYTES`], into an object of their
/// own the list entry names ([`super::rollups`]). A reader of major 3 finds
/// those parts without rollups, which reads correctly, but writing, it
/// folds the latest part's rollups from its own appends alone and rewrites
/// the list without the rollups references: the list-level pruner then
/// drops parts that match. So a major 3 engine must refuse the list too.
/// The object holds the part's full-text facts too, which did not move the
/// major: a major 4 engine from before that refuses the object itself, and
/// answers right without it ([`super::rollups`]).
///
/// A list holding idempotency tokens is written at
/// [`FORMAT_VERSION_TOKENS`] instead; one holding none is written at this
/// version, unchanged.
pub const FORMAT_VERSION: &str = "4.0";

/// Wire format version for a list that holds idempotency tokens
/// ([`Manifest::idempotency`]).
///
/// A reader of major 4 decodes such a list and ignores the field it does not
/// know, but writing, it rewrites the list without it. A retry of a write
/// that had committed then finds no token and commits the rows a second
/// time. So a major 4 engine must refuse a list holding tokens, which this
/// major makes it do. A list stays at major 4 while it holds none, so a
/// table whose writers never pass a token stays readable by engines without
/// them; one whose tokens have all expired returns to major 4.
///
/// Every reader and writer of a table must run an engine that knows this
/// major before any caller passes a token to it: an older engine refuses
/// the table from the first token until a commit after the last one
/// expires, by default seven days later. A list holding fence tokens is
/// written at [`FORMAT_VERSION_FENCES`] instead.
///
/// The expiry watermark ([`Idempotency::expired_through_ms`]) outlives the
/// tokens and rides a major 4 list, where a major 4 engine's commit drops
/// it. It is best effort on a fleet that mixes versions: once dropped, a
/// status call reports a token that expired as absent rather than expired.
pub const FORMAT_VERSION_TOKENS: &str = "5.0";

/// Wire format version for a list that holds fence tokens
/// ([`Idempotency::fences`]), or whose table has had an update or delete
/// planned under a token ([`Idempotency::mutation_tokens`]).
///
/// A reader of major 5 decodes such a list and ignores the fences it does
/// not know, but writing, it rewrites the list without them. The writer a
/// fence replaced then commits again, and a retry of a fenced write that
/// had committed commits its rows a second time. Nor does it know the
/// token a mutation's WAL carries, so its recovery sweep replays an update
/// plan another attempt of the update superseded, and the rows land twice.
/// So a major 5 engine must refuse such a list, which this major makes it
/// do. A list holding no fence, on a table never mutated under a token,
/// stays at major 5 (or 4), so tables whose writers pass neither stay
/// readable by engines without them.
///
/// A fence entry above epoch zero never expires, and the mutation flag is
/// never cleared, so once a fence above epoch zero commits, or a mutation
/// is planned under a token, the table stays at this major. Every reader
/// and writer of a table must run an engine that knows it before any
/// caller passes a fence, or a token to an update or delete. The next
/// incompatible change to the list takes major 7.
pub const FORMAT_VERSION_FENCES: &str = "6.0";

/// The major before rollups objects: every part's rollups inline in the
/// list. Read, never written.
const FORMAT_MAJOR_SECTIONS: &str = "3";

/// The major before summaries sections: statistics inline in the parts,
/// rollups as one IPC stream per bound. Read, never written.
const FORMAT_MAJOR_INLINE: &str = "2";

/// The major this engine wrote before summary keys became field ids. Lists
/// at this major key their aggregates by column name, which
/// [`decode`] resolves through the table's [`LegacyNames`].
const FORMAT_MAJOR_NAMED: &str = "1";
/// A first guess at a column's distinct values when counting them, so the
/// count of a column with a few hundred never grows its map. An allocation
/// hint only: what a superfile keeps is decided by bytes
/// ([`VALUE_TABLES_BUDGET_BYTES`]).
const COUNT_MAP_INITIAL_CAPACITY: usize = 1024;

/// Cells probed per query — exactly one, the grid-nearest. The p=1 read
/// shape is the design point (one cell fetch, ~fine_nprobe × 2 MiB runs).
///
/// This is the SHARED fallback: every path that has no stamped law and
/// no caller override lands here, drained or not. The undrained probe
/// needs to reach further than one cell on real embeddings, but that is
/// scoped to the undrained routing branch itself
/// (`UNDRAINED_CELL_NPROBE_MAX` in `supertable::query::vector`) rather
/// than widened here, so a drained table that stamped a width of one
/// cell keeps its single cell.
const DEFAULT_CELL_NPROBE_MIN: usize = 1;
/// Hard cap on cells probed per query. Equal to the floor: adaptive
/// widening is off by default — see [`DEFAULT_CELL_NPROBE_MIN`] for
/// where the undrained path opts into a wider cap.
const DEFAULT_CELL_NPROBE_MAX: usize = 1;
/// Margin on the distance-ratio probe threshold (`τ = d*·(1+slack)`).
/// With `nprobe_max > nprobe_min` this is what decides how far the probe
/// set actually widens: cliff geometry stops at the first cell, diffuse
/// real-embedding geometry follows its near-ties to the cap.
const DEFAULT_CELL_SLACK: f32 = 1.0;

// ---------- Public in-memory shapes ----------

/// Top-level manifest list. The wire format is the JSON
/// produced by [`encode`]; this struct is the in-memory
/// shape callers (the supertable's load/refresh path and
/// the writer's commit path) consume.
#[derive(Debug, Clone)]
pub struct Manifest {
    /// `[FORMAT_VERSION]` constant at encode time; rejected
    /// at decode time if major mismatch.
    pub format_version: String,
    /// Monotonically-increasing version of this supertable.
    /// `0` is the initial empty manifest; each successful
    /// commit increments by 1.
    pub manifest_id: u64,
    /// Content hash of the canonicalized `SupertableOptions`
    /// — guards against schema/column-config drift across
    /// process restarts.
    pub options_hash: ContentHash,
    /// The table's schema document: its columns with their ids, types and
    /// indexes. `None` on a list written before the list carried it; the
    /// options then derive the schema from the catalog's creation record,
    /// and the first commit fills the slot.
    pub schema: Option<Arc<TableSchema>>,
    /// Name of the user-supplied id column.
    pub id_column: String,
    /// Minted fresh for every list a commit writes, so a writer whose
    /// pointer swap went through but whose response was lost can recognise
    /// its own list on reload. Nil on a list written before tokens.
    pub commit_token: Uuid,
    /// The id of the list this one was built on. A commit whose pointer swap
    /// went through but whose response was lost walks these links back from
    /// the current list to learn whether its own list was ever published:
    /// a compaction may have merged its superfiles away since, so the current
    /// list need not name them. `None` on a table's first list and on a list
    /// written before lists recorded it.
    pub parent_manifest_id: Option<u64>,
    /// How superfiles are grouped into manifest parts. Locked
    /// at supertable creation; see
    /// [`crate::supertable::options::SupertableOptions::effective_partition_strategy`]
    /// for how the field is resolved.
    pub partition_strategy: PartitionStrategy,
    /// Object-storage prefix for the hidden vector-index sibling
    /// supertable (e.g. `_infino_<uuid>_vector_index/`). Set at
    /// create when vector columns are configured; immutable.
    pub vector_index_storage_prefix: Option<String>,
    /// Hidden companion tables beside this one, by purpose: each purpose
    /// maps to the object-storage prefix its companion lives at
    /// (`_infino_<uuid>_<purpose>`). Set at create from the companions the
    /// table was declared with and carried on every commit after. Empty on
    /// every other table, and then absent from the wire, so a list without
    /// companions encodes exactly as before the field existed.
    pub companions: BTreeMap<String, String>,
    /// Global vector cell-index coordination state, owned by THIS (the user)
    /// table. Source of truth for the immutable cell grids trained from the
    /// first committed batch: `grid` at `hidden_cell_count` cells (read
    /// verbatim by the drain, which writes it as the hidden sibling's
    /// `PartitionStrategy::VectorCell` with live per-cell counts on top) and
    /// the optional finer `user_grid` at `user_cell_count` cells (user-side
    /// packing + pre-drain routing only). `None` until the first commit with
    /// vectors, and on tables without vector columns.
    pub global_vector_index: Option<GlobalVectorIndex>,
    /// Drained user commit-versions — **hidden manifest only** (empty on the
    /// user manifest). The hidden-index drain advances this as it consumes user
    /// commits into cells; see [`DrainedVersionRanges`].
    pub drained_ranges: DrainedVersionRanges,
    /// The deleted-`_id` set's encoded bytes carried INLINE in the list —
    /// so the set rides the pointer payload and consulting it never costs
    /// a GET.
    pub deleted_user_ids_inline: Option<Vec<u8>>,
    /// Slow-CAS section: content-addressed blob holding this table's
    /// superfile entries verbatim (the drain-owned routing/centroid state).
    /// Present only on the hidden vector-index table, stamped exclusively by
    /// drain / hidden compaction; the user table's slow section stays `None`
    /// (the inverse of the hidden manifest — same format, no special paths).
    /// `ManifestSnapshot::update` deliberately does NOT carry these into its
    /// successor list: any membership change invalidates the blob, and only
    /// maintenance republishes it. Every consumer keys on ref presence,
    /// never on table kind.
    pub slow_vector_state_uri: Option<String>,
    pub slow_vector_state_content_hash: Option<ContentHash>,
    /// Centroid-section sibling: every visible entry's fp32 fine centroids
    /// concatenated contiguously in `(entry, column, cell)` order. The
    /// stripped-summary admit rescore hydrates it in one fetch on the
    /// first cold query (NVMe-spilled, page-cache-evictable) instead of
    /// fanning one block GET per shortlisted cell per query — measured 53
    /// then 43 GETs on the first two post-drain cold queries at 1M/256.
    /// Stamped and cleared together with the full ref; absent on older
    /// manifests (consumers fall back to per-superfile centroid reads).
    pub slow_vector_state_centroids: Option<RoutingRef>,
    /// Graph-sections sibling of the slow-CAS state: one content-addressed
    /// blob holding the persisted `hnsw` HNSW graphs — the per-row
    /// data graph (present only when the table was within the data-graph
    /// scale ceiling at drain) and the fp32 centroid graph (any scale).
    /// Stamped and cleared together with the centroid ref; absent on older
    /// manifests and above the scale ceiling (consumers fall back to the
    /// lazy build or the scan path).
    pub slow_vector_state_graphs: Option<RoutingRef>,
    /// Centroid-router-graph sibling of the slow-CAS state: one
    /// content-addressed blob holding the HNSW over the fp32 fine centroids
    /// (topology + `(superfile, flat cluster)` node map) used by
    /// `ivf_router = centroid_graph`. Membership-dependent — its node map
    /// indexes the visible superfile set — so it is CLEARED on every
    /// membership change (like the centroid section) and the settle restamps
    /// it for the new generation, never carried forward. Absent on older
    /// manifests, when the router is off at drain, or on a build failure
    /// (consumers reconstruct it in memory).
    pub slow_vector_state_centroid_graph: Option<RoutingRef>,
    /// The last centroid graph ref stamped, kept across membership changes
    /// so gc keeps the objects it names while the ref above is cleared.
    pub slow_vector_state_centroid_graph_last: Option<RoutingRef>,
    /// The table-level term index root (`manifest::term_index`), when
    /// one has been built. Carried across every commit: its postings are
    /// per superfile, so a removal leaves it valid (a reader ignores
    /// postings for superfiles no longer live).
    pub term_index: Option<RoutingRef>,
    /// Whether `term_index` lists every live superfile. A table whose first
    /// index was built after it already held superfiles (an upgrade) is
    /// incomplete until maintenance indexes the rest; a query then routes parts
    /// by their summaries rather than by the index.
    pub term_index_complete: bool,
    /// Entries — one per manifest part referenced by this
    /// list. Ordered by insertion order (commit order); the
    /// list-level pruner walks them in order.
    pub parts: Vec<ManifestPartEntry>,
    /// Per-superfile tombstone-sidecar version: `superfile_id →` the
    /// `manifest_id` of the commit whose tombstone phase last changed
    /// that superfile's sidecar. The mutation pipeline stamps this map
    /// (a fresh list + pointer CAS) right after its sidecar CAS-PUTs
    /// land, so a reader that refreshes the manifest learns *which*
    /// sidecars changed without polling each one — cross-process
    /// delete visibility is bounded by the read-consistency window,
    /// not a sidecar cache TTL. The map is authoritative for sidecar
    /// *existence* too: a superfile absent from it has no sidecar, so
    /// readers skip the storage GET entirely. Entries are dropped when
    /// their superfile leaves the manifest (compaction/removal).
    pub tombstone_seqs: BTreeMap<Uuid, u64>,
    /// Per superfile, the set of cell-ids whose on-disk blocks were
    /// superseded by an in-place cell split. The reader skips these
    /// blocks and merge drops them; the entry leaves the manifest when
    /// its superfile is merged away (mirrors [`Self::tombstone_seqs`]).
    pub superseded_cells: BTreeMap<Uuid, BTreeSet<u32>>,
    /// Per cell, the last split-check verdict and a fingerprint of the
    /// contents it ran against. Lets maintenance skip re-checking a cell whose
    /// contents are unchanged. Self-invalidating: a cell's fingerprint moves
    /// when its superfiles change, and an unknown cell is simply re-checked.
    pub split_checks: BTreeMap<u32, CellSplitCheck>,
    /// The idempotency tokens committed to this table and not yet expired.
    /// Carried to every later list; recorded by the commit that carries the
    /// token, in the same list as its rows.
    pub idempotency: Idempotency,
}

impl Manifest {
    /// Make this list the next generation: it takes `manifest_id` and a
    /// fresh commit token.
    pub(crate) fn start_generation(&mut self, manifest_id: u64) {
        self.parent_manifest_id = Some(self.manifest_id);
        self.manifest_id = manifest_id;
        self.commit_token = Uuid::new_v4();
    }
}

/// A cached split-check result for one cell. `fingerprint` identifies the
/// contents the check ran on; a mismatch — or a `version` bump when the check
/// logic changes — re-checks the cell. Only "left whole" verdicts are stored;
/// a split replaces the cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellSplitCheck {
    pub fingerprint: u64,
    pub version: u32,
}

/// Content-addressed reference to a sibling object of a manifest
/// artifact: a manifest part's routing form ([`ManifestPartEntry::routing`],
/// same entries with each vector summary's cluster blocks encoded as
/// counts + 1-bit admit slab, no fp32 payload) or the slow-CAS centroid
/// section ([`Manifest::slow_vector_state_centroids`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutingRef {
    pub uri: String,
    pub content_hash: ContentHash,
}

/// Global vector cell-index state owned by the user-table manifest (see
/// [`Manifest::global_vector_index`]). Distinct from
/// [`PartitionStrategy`]: it describes the *global grid the table's vectors are
/// indexed into*, not how this table partitions its own superfiles (user
/// superfiles are append-only and span all cells).
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalVectorIndex {
    /// Vector column this grid indexes.
    pub column: String,
    /// Immutable cell centroids trained at first commit at
    /// `hidden_cell_count` cells. This is the grid the drain reads verbatim
    /// to build the hidden cell index. When `user_grid` is absent it also
    /// serves the user side (packing + pre-drain routing).
    pub grid: super::ClusterCentroids,
    /// Optional finer grid trained at the same first commit at
    /// `user_cell_count` cells. Used only on the user side: cell-packing
    /// user superfiles at commit and routing the pre-drain query. The drain
    /// never reads it. `None` on tables created before it existed (and when
    /// `user_cell_count == hidden_cell_count`) — consumers fall back to
    /// `grid` via [`Self::into_user_grid`].
    pub user_grid: Option<super::ClusterCentroids>,
}

impl GlobalVectorIndex {
    /// The grid the user side (commit packing + pre-drain routing) uses:
    /// `user_grid` when trained, else `grid`. Cell tags stamped into user
    /// superfiles and the query's cell ranking must come from this one grid.
    pub fn into_user_grid(self) -> super::ClusterCentroids {
        self.user_grid.unwrap_or(self.grid)
    }

    /// Borrowing form of [`Self::into_user_grid`] for the query path.
    ///
    /// Callers that only need to score/rank must use this (or
    /// [`crate::supertable::manifest::ManifestSnapshot::global_vector_index`])
    /// instead of cloning the index: [`super::ClusterCentroids`]'s transposed
    /// SIMD cache is per-instance, and a clone that drops it forces a full
    /// scalar transpose rebuild on the next scan.
    pub fn user_grid(&self) -> &super::ClusterCentroids {
        self.user_grid.as_ref().unwrap_or(&self.grid)
    }
}

/// Normalized set of drained user commit-versions, stored **only on the hidden
/// manifest**. Tracks which user `manifest_id`s the hidden-index drain has
/// consumed into cells, so repeated/incremental drains skip already-drained
/// commits. Intervals are inclusive `[lo, hi]`, sorted, disjoint, and
/// adjacent-merged.
///
/// The maximal contiguous drained prefix from genesis is just the first
/// interval; out-of-order completions from **parallel drainers** appear as
/// extra intervals that merge as the gaps between them fill. Interval count is
/// bounded by in-flight drain concurrency — not corpus size — so it stays tiny.
/// Empty on the user manifest (which never drains).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrainedVersionRanges {
    ranges: Vec<(u64, u64)>,
}

impl DrainedVersionRanges {
    /// Rebuild from persisted intervals (normalizes defensively).
    ///
    /// Rejects inverted intervals (`lo > hi`) instead of admitting them:
    /// this decodes remote manifest state, and a malformed interval would
    /// make `contains`/`covers` lie in release builds — versions could be
    /// skipped or re-drained. Corruption fails the manifest load loudly.
    pub fn from_intervals(intervals: Vec<(u64, u64)>) -> Result<Self, ListParseError> {
        let mut s = Self { ranges: Vec::new() };
        for (lo, hi) in intervals {
            if lo > hi {
                return Err(ListParseError::BadFieldValue(
                    "drained_ranges",
                    format!("inverted interval [{lo}, {hi}]"),
                ));
            }
            s.insert_range(lo, hi);
        }
        Ok(s)
    }

    /// The normalized intervals, for serialization.
    pub fn intervals(&self) -> &[(u64, u64)] {
        &self.ranges
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Is `version` covered by a drained interval?
    pub fn contains(&self, version: u64) -> bool {
        self.ranges
            .iter()
            .any(|&(lo, hi)| lo <= version && version <= hi)
    }

    /// Is every version in inclusive `[lo, hi]` covered by one drained run?
    pub fn covers(&self, lo: u64, hi: u64) -> bool {
        self.ranges
            .iter()
            .any(|&(drained_lo, drained_hi)| drained_lo <= lo && hi <= drained_hi)
    }

    /// End of the maximal contiguous drained run anchored at genesis (0), or
    /// `None` if version 0 isn't covered (no genesis-anchored prefix yet). The
    /// drain uses this to extend the prefix over **vacuous version gaps** —
    /// commit-versions that added no superfile (deletes, compaction outputs that
    /// carry an older birth_version, empty commits). Those versions are never
    /// reused, so folding them into the prefix keeps the set from fragmenting
    /// permanently around every superfile-less commit.
    pub fn prefix_end(&self) -> Option<u64> {
        match self.ranges.first() {
            Some(&(0, hi)) => Some(hi),
            _ => None,
        }
    }

    /// Mark a single version drained (merging into the normalized set).
    pub fn insert(&mut self, version: u64) {
        self.insert_range(version, version);
    }

    /// Mark an inclusive `[lo, hi]` interval drained, keeping the set
    /// normalized (sorted, disjoint, adjacent-merged). Adjacent means
    /// gap-free: `[1,3]` + `[4,6]` → `[1,6]` (version 4 = 3+1, no hole),
    /// whereas `[1,3]` + `[5,6]` stays split (version 4 is undrained).
    pub fn insert_range(&mut self, lo: u64, hi: u64) {
        debug_assert!(lo <= hi);
        self.ranges.push((lo, hi));
        self.ranges.sort_unstable_by_key(|&(l, _)| l);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.ranges.len());
        for &(l, h) in &self.ranges {
            match merged.last_mut() {
                Some(last) if l <= last.1.saturating_add(1) => last.1 = last.1.max(h),
                _ => merged.push((l, h)),
            }
        }
        self.ranges = merged;
    }
}

/// Canonical `k` points the drain calibrates the probe-width law at.
/// Chosen log-spaced so query-time log-interpolation between neighbors
/// stays within one decade of a measured point.
pub(crate) const WIDTH_LAW_KS: [usize; 4] = [1, 10, 100, 1000];

/// The largest calibrated `k` knot — the accumulator cap every law walk
/// shares. A const, not `.last().expect(..)`: the knot table is never
/// empty by construction, and src/ stays panic-free.
pub(crate) const WIDTH_LAW_MAX_K: usize = WIDTH_LAW_KS[WIDTH_LAW_KS.len() - 1];

/// Adaptive cell-probe tuning for the hidden VectorCell index.
/// Calibrated per table; persisted in the manifest list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellRoutingParams {
    /// Nearest cells always probed (recall floor).
    pub nprobe_min: usize,
    /// Hard cap on cells probed per query (GET budget).
    pub nprobe_max: usize,
    /// Margin on the distance-ratio probe threshold (`τ = d*·(1+slack)`).
    pub slack: f32,
    /// Floor on fine IVF centroids probed per selected hidden cell. The
    /// actual probe is `max(this, floor(pct × the cell's fine-cluster count))`.
    pub fine_nprobe: usize,
    /// Per-table probe-width law: cells (in grid-nearest order) needed for
    /// mean 0.99 coverage of the exact top-k, measured by the drain at each
    /// [`WIDTH_LAW_KS`] point on a held-out row sample. `0` = uncalibrated
    /// point; all zeros = no law (pre-law manifests, or drain calibration
    /// skipped). How many cells the true top-k spreads over is a property
    /// of the data — synthetic clustered corpora calibrate narrow, real
    /// text embeddings wide (measured on Cohere-1M/768d: ~30 cells of 256
    /// at k=100 under a converged grid, ~1 at k=1) — so the default cannot
    /// be a constant; it has to be measured per table.
    pub width_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Per-table fine-depth law: fine runs (in fine-centroid-rank order)
    /// needed per probed cell for mean 0.99 coverage of the exact top-k,
    /// measured by the same drain calibration at the same [`WIDTH_LAW_KS`]
    /// points. `0` = uncalibrated. Consumed as a FLOOR on the unfiltered
    /// default path (`max(config floor, this)`); pinned sweeps read every
    /// run regardless. Absent on older manifests (all-zero).
    pub fine_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Per-table rerank law: TOTAL 1-bit-estimate survivors (rows) needed
    /// for 0.99 containment of the exact top-k, measured by the same
    /// calibration at the same [`WIDTH_LAW_KS`] points. `0` = uncalibrated.
    /// Consumed on the unfiltered hidden path as a measured replacement
    /// for the `k x rerank_mult` constant (expressed as the equivalent
    /// multiplier, `ceil(N / k)`). Absent on older manifests (all-zero).
    pub rerank_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Per-knot distractor-pool size (cells) each rerank point was
    /// measured against. A point is valid only while the stamped width
    /// at its knot stays within ITS pool; the clear/repair machinery
    /// keys on it per knot, because a merge can keep points from
    /// calibrations with different pools (an old narrow-pool point
    /// surviving next to fresh wide-pool ones). Pre-provenance
    /// manifests decode to the legacy floor.
    pub rerank_pool_cells: [u32; WIDTH_LAW_KS.len()],
    /// Per-table centroid-graph router fanout: the number of fine clusters the
    /// `ivf_router = centroid_graph` selection reads GLOBALLY, per `k`,
    /// calibrated at the same [`WIDTH_LAW_KS`] points. The drain's third
    /// calibration stage measures it directly — the smallest number of nearest
    /// GLOBAL fine centroids whose coverage of the exact top-k meets the recall
    /// target — capped at the `width_for_k × fine_for_k` prior. A `0` means "no
    /// fanout at this `k`": EITHER uncalibrated (older manifests, router off at
    /// drain, or a `k` the sample can't support) OR "GFC loses" (the crossing
    /// needs more than the prior — the grid already routes at least as tightly).
    /// Both resolve to `None` in [`Self::fanout_for_k_at`], so the reader falls
    /// back to the `vector.global_fine_fanout` constant and `auto` picks
    /// stamped. Set only by a FULL calibration (which overwrites in either
    /// direction, clearing a stale win or loss); an incremental drain, whose
    /// partial centroid set can't measure a global fanout, carries it forward.
    /// The router derives its graph `ef` from a positive fanout (×2).
    pub fanout_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Row count at the last full recalibration. `optimize` uses it to
    /// recalibrate only after the corpus grows by a set fraction, not on
    /// every drain. Set by recalibration; the drain's incremental widen
    /// leaves it alone. `0` on a fresh table or an older manifest, which
    /// recalibrates once on the next optimize.
    pub last_recal_rows: u64,
}

impl Default for CellRoutingParams {
    fn default() -> Self {
        Self {
            nprobe_min: DEFAULT_CELL_NPROBE_MIN,
            nprobe_max: DEFAULT_CELL_NPROBE_MAX,
            slack: DEFAULT_CELL_SLACK,
            fine_nprobe: crate::config::global().vector.fine_nprobe_floor,
            width_for_k: [0; WIDTH_LAW_KS.len()],
            fine_for_k: [0; WIDTH_LAW_KS.len()],
            rerank_for_k: [0; WIDTH_LAW_KS.len()],
            rerank_pool_cells: [RERANK_LAW_POOL_CELLS as u32; WIDTH_LAW_KS.len()],
            fanout_for_k: [0; WIDTH_LAW_KS.len()],
            last_recal_rows: 0,
        }
    }
}

impl CellRoutingParams {
    /// A calibrated width law whose rerank points were CLEARED — the
    /// stamped width outgrew the pool that measured the budget, so the
    /// default path is falling back to the constant `rerank_mult` — AND
    /// a recalibration could do better: `achievable_pool` (the pool a
    /// fresh calibration would size for this geometry) exceeds the
    /// recorded one. The second condition keeps the repair trigger off
    /// tables whose zeros are UNSUPPORTED rather than cleared (a small
    /// corpus cannot measure high-k knots at any pool; re-firing there
    /// would buy a full-sweep recalibration per optimize for nothing).
    pub(crate) fn rerank_law_lags_pool(&self, achievable_pool: u32) -> bool {
        self.width_for_k
            .iter()
            .zip(self.rerank_for_k.iter())
            .zip(self.rerank_pool_cells.iter())
            .any(|((w, r), pool)| *w > 0 && *r == 0 && *w > *pool && achievable_pool > *pool)
    }

    /// Resolve the calibrated probe width for a query's `k`, or `None`
    /// when no usable law is persisted (all-zero, or every point at or
    /// around `k` is uncalibrated).
    ///
    /// Interpolates log-linearly in `k` between the two calibrated
    /// [`WIDTH_LAW_KS`] points bracketing the query's `k` (zero entries
    /// are skipped), clamping to the nearest calibrated point outside
    /// the calibrated range. Width is rounded up: under-probing costs
    /// recall, over-probing costs one cell's read.
    pub(crate) fn width_for_k_at(&self, k: usize) -> Option<usize> {
        Self::law_at(&self.width_for_k, k)
    }

    /// The fine-depth law at this query's `k` — same log-linear
    /// interpolation and clamping as [`Self::width_for_k_at`].
    pub(crate) fn fine_for_k_at(&self, k: usize) -> Option<usize> {
        Self::law_at(&self.fine_for_k, k)
    }

    /// The stamped centroid-graph router fanout at this query's `k` — same
    /// log-linear interpolation and clamping as [`Self::width_for_k_at`].
    /// `None` when uncalibrated (all-zero), so the router falls back to the
    /// `vector.global_fine_fanout` constant.
    pub(crate) fn fanout_for_k_at(&self, k: usize) -> Option<usize> {
        // Unlike width/fine, the fanout law does NOT skip zeros: a `0` at (or
        // bracketing) the query's `k` means "no fanout applies at this k" —
        // either uncalibrated or "GFC loses" — so it must resolve to `None`
        // (reader → constant, `auto` → stamped), never interpolate a positive
        // value across the gap. Only a k whose bracketing knots are BOTH
        // calibrated returns an interpolated fanout.
        let law = &self.fanout_for_k;
        let k = k.max(1);
        // An exact knot match resolves to that knot directly.
        if let Some(i) = WIDTH_LAW_KS.iter().position(|&kp| kp == k) {
            return (law[i] > 0).then_some(law[i] as usize);
        }
        // At/below the first knot, or at/above the last: clamp to that knot.
        if k <= WIDTH_LAW_KS[0] {
            return (law[0] > 0).then_some(law[0] as usize);
        }
        let last = WIDTH_LAW_KS.len() - 1;
        if k >= WIDTH_LAW_KS[last] {
            return (law[last] > 0).then_some(law[last] as usize);
        }
        // Strictly between two knots: log-linear interpolation, but only when
        // BOTH ends of the bracket are calibrated.
        let hi = WIDTH_LAW_KS.iter().position(|&kp| kp >= k)?;
        let (w0, w1) = (law[hi - 1], law[hi]);
        if w0 == 0 || w1 == 0 {
            return None;
        }
        let x = (k as f64).ln();
        let x0 = (WIDTH_LAW_KS[hi - 1] as f64).ln();
        let x1 = (WIDTH_LAW_KS[hi] as f64).ln();
        let t = (x - x0) / (x1 - x0);
        Some((f64::from(w0) + t * (f64::from(w1) - f64::from(w0))).ceil() as usize)
    }

    /// The rerank law at this query's `k` — same log-linear interpolation
    /// as [`Self::width_for_k_at`] within the calibrated range, but NO
    /// clamp above it. The rerank law is an absolute survivor budget, not
    /// a per-`k` multiplier: a high-`k` point is zeroed when the stamped
    /// width outgrows the calibration pool, and clamping such a `k` down
    /// to the last calibrated point would serve it with a budget certified
    /// for a `k` orders of magnitude smaller (k=1000 under a k=100 budget
    /// is ~85x fewer survivors than the default). Beyond the last
    /// calibrated knot, `None` falls back to the configured `rerank_mult`,
    /// which scales with `k`. (Width and fine depth keep the clamp: they
    /// grow sub-linearly in `k`, so the boundary value is a sane floor.)
    pub(crate) fn rerank_for_k_at(&self, k: usize) -> Option<usize> {
        let last_calibrated = WIDTH_LAW_KS
            .iter()
            .zip(self.rerank_for_k.iter())
            .filter(|(_, w)| **w > 0)
            .map(|(k_pt, _)| *k_pt)
            .next_back()?;
        if k > last_calibrated {
            return None;
        }
        Self::law_at(&self.rerank_for_k, k)
    }

    fn law_at(law: &[u32; WIDTH_LAW_KS.len()], k: usize) -> Option<usize> {
        // Calibrated (ln k, width) points, gathered on the stack — at most
        // `WIDTH_LAW_KS.len()` of them, resolved once per query, so no
        // per-query heap allocation.
        let mut pts = [(0f64, 0f64); WIDTH_LAW_KS.len()];
        let mut n = 0;
        for (k_pt, w) in WIDTH_LAW_KS.iter().zip(law.iter()) {
            if *w > 0 {
                pts[n] = ((*k_pt as f64).ln(), f64::from(*w));
                n += 1;
            }
        }
        let pts = &pts[..n];
        let (first, last) = (pts.first()?, pts.last()?);
        let x = (k.max(1) as f64).ln();
        if x <= first.0 {
            return Some(first.1.ceil() as usize);
        }
        if x >= last.0 {
            return Some(last.1.ceil() as usize);
        }
        let hi = pts.iter().position(|(px, _)| *px >= x)?;
        let (x0, w0) = pts[hi - 1];
        let (x1, w1) = pts[hi];
        let t = (x - x0) / (x1 - x0);
        Some((w0 + t * (w1 - w0)).ceil() as usize)
    }
}

/// How superfiles are routed into manifest parts. Stamped into
/// the list on first commit; immutable thereafter (changes
/// require external compaction).
// `VectorCell` carries the live cell grid plus the calibrated routing
// laws — intrinsically bigger than the scalar strategies. Boxing it
// would put a pointer chase on every routing read to shrink an enum
// that lives once inside the manifest snapshot, not in per-row state.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum PartitionStrategy {
    TimeRange {
        column: String,
        granularity_secs: i64,
    },
    Hash {
        column: String,
        n_buckets: u32,
    },
    /// Boundaries are Arrow-IPC bytes of length-1 RecordBatch
    /// values (one bytes per boundary), keeping
    /// `ManifestSettings` DataFusion-free.
    ColumnRange {
        column: String,
        boundaries: Vec<Vec<u8>>,
    },
    /// Partition by vector distance to fixed global centroids.
    /// Each row is assigned to the cell whose centroid is nearest.
    VectorCell {
        column: String,
        clusters: super::ClusterCentroids,
        routing: CellRoutingParams,
    },
    IngestionTime {
        granularity_secs: i64,
    },
}

#[derive(Debug, Clone)]
pub struct ManifestPartEntry {
    pub part_id: PartId,
    /// Storage URI for the part. Typically
    /// `manifest-parts/part-<hash>.avro.zst`. Content-addressed so
    /// two identical lists share part files.
    pub uri: String,
    pub n_superfiles: u64,
    pub size_bytes_compressed: u64,
    pub size_bytes_uncompressed: u64,
    pub content_hash: ContentHash,
    /// Routing-only sibling of this part (same entries, vector summaries
    /// as counts + 1-bit admit slab, no fp32). Consumer opens with
    /// `summary_centroids_from_superfiles` load it instead of `uri` —
    /// the user table's fp32 fine centroids stay in storage. Absent on
    /// parts written before the sibling existed (loads fall back to the
    /// full part).
    pub routing: Option<RoutingRef>,
    /// Aggregate id range across this part's superfiles. `i128`
    /// matches the supertable-injected `_id` column type
    /// (`Decimal128(38, 0)`); signed-int comparison gives
    /// time-ordered skip-pruning because the high bit stays
    /// 0 for any plausible current-era timestamp.
    pub id_range: (i128, i128),
    /// Per-scalar-column aggregate min/max across all
    /// superfiles in this part. An empty map is interpreted as
    /// "always-keep" by the list-level pruner. Shared, not copied: a part's
    /// rollups never change, and every commit carries each untouched part's
    /// entry forward into the next list, which on a wide table would copy
    /// one min/max per column per part. Replace the map, never edit it:
    /// `Arc::make_mut` on a shared map copies it, and brings that copy back.
    pub scalar_stats_agg: Arc<HashMap<FieldId, ScalarStatsAgg>>,
    /// Where those rollups live: inline in the list, or in an object of
    /// their own that the loader reads into `scalar_stats_agg`
    /// ([`super::rollups`]).
    pub rollups: RollupsAt,
    /// Per-FTS-column aggregate bloom-union + range-union.
    /// Empty → always-keep. Shared like `scalar_stats_agg`, and replaced
    /// whole, never edited.
    pub fts_summary_agg: Arc<BTreeMap<FieldId, FtsSummaryAgg>>,
    /// Per-FTS-column length totals, summed exactly over every superfile in
    /// this part, so table-wide scoring statistics fold from the list
    /// without loading a part. A column no superfile here carries is
    /// absent. `None` on an entry written without them; the first FTS
    /// query or commit derives them from the part, and that commit
    /// persists them. Shared like `scalar_stats_agg`.
    pub fts_length_totals: Option<Arc<BTreeMap<FieldId, ColumnLengthStats>>>,
    /// The summaries section holding every superfile's per-column scalar
    /// statistics, when the part was written with one (see
    /// [`crate::supertable::manifest::summaries`]). `None` on parts from
    /// before, whose entries carry their statistics inline.
    pub summaries: Option<SummariesRef>,
}

impl ManifestPartEntry {
    /// Inclusive birth-version range for list-level drain pruning.
    pub(crate) fn birth_version_range(&self) -> Option<(u64, u64)> {
        let aggregate = self.scalar_stats_agg.get(&FieldId::BIRTH_VERSION)?;
        let min = aggregate.min.as_any().downcast_ref::<UInt64Array>()?;
        let max = aggregate.max.as_any().downcast_ref::<UInt64Array>()?;
        Some((min.value(0), max.value(0)))
    }
}

/// Aggregate scalar stats across a part's superfiles. Min/max and exact sums
/// use Arrow arrays; low-cardinality columns may additionally carry a capped
/// exact value-frequency table. This is the same in-memory shape the
/// per-superfile `SuperfileEntry.scalar_stats` map uses. Stats are decoded once
/// when the manifest list is loaded, so the list-level scalar prune
/// ([`crate::supertable::query::prune`]) compares against them
/// without a per-query Arrow-IPC decode. The JSON wire form still
/// stores them as base64 Arrow-IPC bytes (see [`ScalarStatsAggDto`]).
#[derive(Debug, Clone)]
pub struct ScalarStatsAgg {
    pub min: ArrayRef,
    pub max: ArrayRef,
    /// Σ null_count across the part's segments; `None` when any
    /// segment lacks the stat (total unknowable, never zero).
    pub null_count: Option<u64>,
    /// Part-wide exact sum as a length-1 [`ArrayRef`] (same typing
    /// as the per-segment scalar-stats `sum`); `None` when any
    /// segment lacks it or the fold overflowed.
    pub sum: Option<ArrayRef>,
    /// Merged HLL distinct sketch (raw registers); `None` when any
    /// segment lacks one.
    pub hll: Option<Vec<u8>>,
    /// Exact non-null value frequencies, when the column's table fits a
    /// superfile's budget ([`VALUE_TABLES_BUDGET_BYTES`]).
    pub(crate) value_counts: Option<ScalarValueCounts>,
}

/// The order a value table's entries and an `=` or `IN`'s literals are sorted in. Values of one
/// counted type always compare; `Equal` for two that don't keeps a sort from panicking.
pub(crate) fn value_order(left: &ScalarValue, right: &ScalarValue) -> Ordering {
    left.partial_cmp(right).unwrap_or(Ordering::Equal)
}

/// The rows a value table holds for asked values, the table's `entries` and the `asked` values each
/// distinct and sorted in one order: `order(entry, value)` compares an entry with an asked value by
/// index, and `rows(entry)` is the entry's count. `None` when the sum passes u64.
pub(crate) fn held_rows(
    entries: usize,
    asked: usize,
    order: impl Fn(usize, usize) -> Ordering,
    rows: impl Fn(usize) -> u64,
) -> Option<u64> {
    let (short, long) = (asked.min(entries), asked.max(entries));
    if short == 0 {
        return Some(0);
    }
    let mut held: u64 = 0;
    // Both sides are sorted. Searching the longer side for each value of the shorter costs about
    // `short * log2(long)` comparisons, walking the two side by side `short + long`: the cheaper
    // is taken.
    if short * long.ilog2() as usize >= short + long {
        let (mut entry, mut value) = (0, 0);
        while entry < entries && value < asked {
            match order(entry, value) {
                Ordering::Less => entry += 1,
                Ordering::Greater => value += 1,
                Ordering::Equal => {
                    held = held.checked_add(rows(entry))?;
                    entry += 1;
                    value += 1;
                }
            }
        }
    } else if asked <= entries {
        for value in 0..asked {
            if let Some(entry) = sorted_position(entries, |entry| order(entry, value)) {
                held = held.checked_add(rows(entry))?;
            }
        }
    } else {
        for entry in 0..entries {
            if sorted_position(asked, |value| order(entry, value).reverse()).is_some() {
                held = held.checked_add(rows(entry))?;
            }
        }
    }
    Some(held)
}

/// The index in `0..len` of the item looked for, the items sorted: `order(at)` compares the item at
/// `at` with the one looked for.
fn sorted_position(len: usize, order: impl Fn(usize) -> Ordering) -> Option<usize> {
    let (mut low, mut high) = (0, len);
    while low < high {
        let middle = low + (high - low) / 2;
        match order(middle) {
            Ordering::Less => low = middle + 1,
            Ordering::Greater => high = middle,
            Ordering::Equal => return Some(middle),
        }
    }
    None
}

/// A column's exact value table. The entries are shared: a table is never
/// changed once built, and a superfile's stats are copied whole as an entry
/// moves into a part and its summaries, so a copy of a table is a count, not
/// the values it holds. Its entries are distinct, sorted by value, of one counted type and
/// comparable pairwise, with no null value or zero count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScalarValueCounts {
    entries: Arc<[(ScalarValue, u64)]>,
}

impl ScalarValueCounts {
    /// Exact non-null value counts for one column, split into `pieces`. `None`
    /// when the type has no counts or the table would take more than `limit`
    /// bytes stored, at most [`VALUE_TABLES_BUDGET_BYTES`], more than a
    /// superfile keeps.
    fn from_pieces(pieces: &[ArrayRef], limit: usize) -> Option<Self> {
        counter(pieces.first()?.data_type())?(pieces, limit)
    }

    /// [`ScalarValueCounts::count`] for a primitive column of type `T`.
    fn primitive<T: ArrowPrimitiveType>(pieces: &[ArrayRef], limit: usize) -> Option<Self>
    where
        T::Native: Hash + Eq,
    {
        Self::count(
            pieces,
            |piece| Some(non_null(piece.as_primitive_opt::<T>()?.iter())),
            |_| size_of::<T::Native>(),
            limit,
        )
    }

    /// Counts each piece's `(row, value)` pairs by value, then turns each
    /// distinct value into a `ScalarValue` from the row it first showed up in.
    ///
    /// Counting on the plain value matters: a `ScalarValue` per row, hashed
    /// into a map, cost more than every other column stat put together.
    ///
    /// `stored` is the bytes a value takes stored, as [`stored_value_bytes`]
    /// measures its `ScalarValue`. Counting stops once the table's entries
    /// take more than `limit`, at most [`VALUE_TABLES_BUDGET_BYTES`]: no
    /// superfile keeps a table that large, so a high-cardinality column
    /// costs at most the rows it takes to fill the budget. A superfile's
    /// build passes less, the most its budget can still keep of the column
    /// ([`ValueTableBudget::keepable_bytes`]).
    fn count<'a, V: Hash + Eq, I: Iterator<Item = (usize, V)>>(
        pieces: &'a [ArrayRef],
        values: impl Fn(&'a ArrayRef) -> Option<I>,
        stored: impl Fn(&V) -> usize,
        limit: usize,
    ) -> Option<Self> {
        // value -> (count, the piece and row it first showed up in)
        let rows: usize = pieces.iter().map(|piece| piece.len()).sum();
        let mut counts: FxHashMap<V, (u64, usize, usize)> = FxHashMap::with_capacity_and_hasher(
            rows.min(COUNT_MAP_INITIAL_CAPACITY),
            Default::default(),
        );
        // What the table's entries take stored, as `value_bytes` adds them up.
        let mut bytes = 0usize;
        for (at, piece) in pieces.iter().enumerate() {
            for (row, value) in values(piece)? {
                match counts.entry(value) {
                    Entry::Occupied(mut seen) => {
                        let count = &mut seen.get_mut().0;
                        *count = count.checked_add(1)?;
                    }
                    Entry::Vacant(new) => {
                        bytes += stored(new.key()) + size_of::<u64>();
                        if bytes > limit {
                            return None;
                        }
                        new.insert((1, at, row));
                    }
                }
            }
        }
        let entries = counts
            .into_values()
            .map(|(count, at, row)| {
                Some((ScalarValue::try_from_array(&pieces[at], row).ok()?, count))
            })
            .collect::<Option<Vec<_>>>()?;
        Self::from_distinct_entries(entries)
    }

    /// The table of entries whose values are already distinct, as
    /// [`Self::count`] and [`Self::from_entries`] leave them. `None` when there
    /// are none, when a value is null or a count zero, when the values are not
    /// all of one counted type, or when two of them do not compare.
    fn from_distinct_entries(mut entries: Vec<(ScalarValue, u64)>) -> Option<Self> {
        if entries.is_empty() {
            return None;
        }
        if !exact_value_counts_type(&entries[0].0.data_type()) {
            return None;
        }
        if entries
            .iter()
            .any(|(value, count)| value.is_null() || *count == 0)
        {
            return None;
        }
        if entries
            .iter()
            .any(|(value, _)| value.data_type() != entries[0].0.data_type())
        {
            return None;
        }
        entries.sort_by(|left, right| value_order(&left.0, &right.0));
        if entries
            .windows(2)
            .any(|pair| pair[0].0.partial_cmp(&pair[1].0).is_none())
        {
            return None;
        }
        Some(Self {
            entries: entries.into(),
        })
    }

    /// The table of `entries`, with the counts of a value that shows up more
    /// than once added together. `None` when the entries cannot make a table:
    /// see [`Self::from_distinct_entries`]. Any number of entries makes one:
    /// what bounds a table is who builds it, a superfile by its budget and a
    /// table-wide sum by its own limit.
    pub(crate) fn from_entries(entries: Vec<(ScalarValue, u64)>) -> Option<Self> {
        let mut merged: HashMap<ScalarValue, u64> = HashMap::with_capacity(entries.len());
        for (value, count) in entries {
            // A zero count folded into a nonzero one for the same value
            // would no longer show, so it is refused here, before the fold.
            if count == 0 {
                return None;
            }
            let total = merged.entry(value).or_default();
            *total = total.checked_add(count)?;
        }
        Self::from_distinct_entries(merged.into_iter().collect())
    }

    /// Fold `other`'s rows into this table, as one superfile holding both
    /// would count them, and say whether it did. The table is left as it was
    /// when the two would make no table: past [`VALUE_TABLES_BUDGET_BYTES`],
    /// which no superfile keeps, or where [`Self::from_entries`] would refuse
    /// their entries together (values of two types, a count past `u64`).
    ///
    /// Both tables are sorted and distinct, so they merge in one pass over
    /// each, with no hashing and no sort. A merge folds a table into its
    /// output's once per batch, so the first pass only checks the result
    /// and stops as soon as it passes the budget, and the second moves this
    /// table's values into the result rather than copying them, unless
    /// another copy of the table is held.
    pub(crate) fn merge_from(&mut self, other: &Self) -> bool {
        let Some(distinct) = self.merged_len(other) else {
            return false;
        };
        let left = Arc::make_mut(&mut self.entries);
        let right = other.entries();
        let mut merged = Vec::with_capacity(distinct);
        let (mut l, mut r) = (0, 0);
        while l < left.len() || r < right.len() {
            // `merged_len` has compared every pair compared here, and added
            // every pair of counts added here, so neither fails.
            let order = match (left.get(l), right.get(r)) {
                (Some((lv, _)), Some((rv, _))) => lv.partial_cmp(rv).unwrap_or(Ordering::Less),
                (Some(_), None) => Ordering::Less,
                _ => Ordering::Greater,
            };
            match order {
                Ordering::Less => {
                    merged.push(take_entry(&mut left[l]));
                    l += 1;
                }
                Ordering::Greater => {
                    merged.push(right[r].clone());
                    r += 1;
                }
                Ordering::Equal => {
                    let (value, count) = take_entry(&mut left[l]);
                    merged.push((value, count.saturating_add(right[r].1)));
                    l += 1;
                    r += 1;
                }
            }
        }
        self.entries = merged.into();
        true
    }

    /// How many distinct values this table and `other` hold together, when
    /// they make one table within [`VALUE_TABLES_BUDGET_BYTES`]: the checks
    /// of [`Self::merge_from`], which [`Self::from_entries`] makes on their
    /// entries together, in one pass that stops at the budget.
    fn merged_len(&self, other: &Self) -> Option<usize> {
        let (left, right) = (self.entries(), other.entries());
        if let (Some((lv, _)), Some((rv, _))) = (left.first(), right.first())
            && lv.data_type() != rv.data_type()
        {
            return None;
        }
        let (mut l, mut r, mut distinct, mut bytes) = (0, 0, 0usize, 0usize);
        while l < left.len() || r < right.len() {
            let value = match (left.get(l), right.get(r)) {
                (Some((lv, lc)), Some((rv, rc))) => match lv.partial_cmp(rv)? {
                    Ordering::Less => {
                        l += 1;
                        lv
                    }
                    Ordering::Greater => {
                        r += 1;
                        rv
                    }
                    Ordering::Equal => {
                        lc.checked_add(*rc)?;
                        l += 1;
                        r += 1;
                        lv
                    }
                },
                (Some((lv, _)), None) => {
                    l += 1;
                    lv
                }
                (None, Some((rv, _))) => {
                    r += 1;
                    rv
                }
                (None, None) => break,
            };
            distinct += 1;
            bytes += stored_value_bytes(value) + size_of::<u64>();
            if bytes > VALUE_TABLES_BUDGET_BYTES {
                return None;
            }
        }
        (distinct > 0).then_some(distinct)
    }

    /// The counts of a column that holds no value at all: every row null, or
    /// no rows. Only a table-wide sum is ever empty; a superfile's own table
    /// is absent instead.
    pub(crate) fn empty() -> Self {
        Self {
            entries: Arc::from([]),
        }
    }

    pub(crate) fn entries(&self) -> &[(ScalarValue, u64)] {
        &self.entries
    }

    /// The rows the table holds for `values`: distinct, in [`value_order`], of one type. `None`
    /// when that type is not the table's, so the values don't compare, or the sum passes u64.
    pub(crate) fn rows_holding(&self, values: &[ScalarValue]) -> Option<u64> {
        let (first, _) = self.entries.first()?;
        if values.first()?.data_type() != first.data_type() {
            return None;
        }
        debug_assert!(
            values
                .windows(2)
                .all(|pair| value_order(&pair[0], &pair[1]) == Ordering::Less
                    && pair[1].data_type() == first.data_type()),
            "asked values are distinct, sorted and of one type"
        );
        held_rows(
            self.entries.len(),
            values.len(),
            |entry, value| value_order(&self.entries[entry].0, &values[value]),
            |entry| self.entries[entry].1,
        )
    }

    /// About the bytes the table's entries take stored: each value's own
    /// bytes and its count.
    pub(crate) fn value_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|(value, _)| stored_value_bytes(value) + size_of::<u64>())
            .sum()
    }
}

/// The most bytes a superfile's exact value tables may take stored, all
/// together, not counting tables no larger than the distinct sketch (see
/// [`ValueTableBudget`]). It is the only bound on a superfile's tables: a
/// column is counted exactly whatever its number of distinct values, while
/// its table fits, so the bound is what a table costs, its bytes.
///
/// A table copies the values it counts, so on a table of thousands of
/// sparse columns, whose few values in a superfile are all counted, the
/// tables were most of what a commit added to the manifest: about the bytes
/// it wrote. A budget per superfile bounds that by the superfile, whatever
/// its width, while a superfile of a few columns, a small commit's, keeps
/// every table it has: 128 KiB holds fifty tables of a hundred distinct
/// 16-byte strings.
pub(crate) const VALUE_TABLES_BUDGET_BYTES: usize = 128 * 1024;

/// Which of one superfile's exact value tables it keeps.
///
/// A table no larger than the sketch that stands in for a column without
/// one ([`HLL_REGISTERS`] bytes) is always kept: it costs no more than the
/// sketch. The larger ones are kept smallest first while they fit
/// [`VALUE_TABLES_BUDGET_BYTES`] together, so the budget keeps as many
/// columns counted exactly as it can; the rest carry the sketch instead,
/// as a column whose table alone passes the budget does. Ties go to the lower
/// column id. Which tables are kept does not depend on the order they are
/// admitted in, so a build that counts its columns one at a time holds at
/// most the budget and one table, not every column's.
#[derive(Default)]
struct ValueTableBudget {
    /// The kept tables larger than the sketch, as `(bytes, column)`, the
    /// largest on top.
    kept: BinaryHeap<(usize, FieldId)>,
    /// What the tables in `kept` take.
    bytes: usize,
    /// The smallest table dropped so far, as `(bytes, column)`.
    first_dropped: Option<(usize, FieldId)>,
}

impl ValueTableBudget {
    /// Admit `column`'s table of `bytes`, and hand each column whose table no
    /// longer fits, `column` itself included, to `drop`.
    fn admit(&mut self, column: FieldId, bytes: usize, mut drop: impl FnMut(FieldId)) {
        if bytes <= HLL_REGISTERS {
            return;
        }
        self.kept.push((bytes, column));
        self.bytes += bytes;
        while self.bytes > VALUE_TABLES_BUDGET_BYTES {
            let Some((largest, column)) = self.kept.pop() else {
                break;
            };
            self.bytes -= largest;
            let dropped = (largest, column);
            self.first_dropped = Some(
                self.first_dropped
                    .map_or(dropped, |first| first.min(dropped)),
            );
            drop(column);
        }
    }

    /// The most bytes `column`'s table, not yet admitted, can take and still
    /// be kept. A larger table would be dropped as it is admitted, and stay
    /// dropped, so counting `column` can stop past it. Never less than the
    /// sketch, as such a table is always kept.
    ///
    /// The kept tables are the longest run of the admitted ones, in
    /// `(bytes, column)` order, that fits the budget, so a table is kept
    /// while it and every admitted table before it fit together. Admitting
    /// more tables only adds to what comes before it. A table after one
    /// already dropped is dropped, as the tables up to that one already
    /// pass the budget. Before it, the tables before it are the kept ones,
    /// so the table is kept when it and those fit the budget; the larger the
    /// table, the more come before it, so the tables that are kept are those
    /// up to the bytes returned.
    fn keepable_bytes(&self, column: FieldId) -> usize {
        let mut kept: Vec<(usize, FieldId)> = self.kept.iter().copied().collect();
        kept.sort_unstable();
        // The most bytes that still put `(bytes, column)` before `next`.
        let below = |(bytes, id): (usize, FieldId)| match column < id {
            true => bytes,
            false => bytes - 1,
        };
        let ceiling = self.first_dropped.map_or(VALUE_TABLES_BUDGET_BYTES, below);
        // Try `column` after each prefix of the kept tables, the largest
        // table that fits there, after the longest prefix it can follow.
        let mut keepable = HLL_REGISTERS;
        let mut before = 0usize;
        for at in 0..=kept.len() {
            let after = match at {
                0 => 0,
                _ => below(kept[at - 1]) + 1,
            };
            let most = kept
                .get(at)
                .map_or(usize::MAX, |&next| below(next))
                .min(ceiling)
                .min(VALUE_TABLES_BUDGET_BYTES.saturating_sub(before));
            if most >= after {
                keepable = keepable.max(most);
            }
            if let Some(&(bytes, _)) = kept.get(at) {
                before += bytes;
            }
        }
        keepable
    }
}

/// The bytes `value` takes stored: a string's or a binary's length, a
/// fixed-width value's width.
fn stored_value_bytes(value: &ScalarValue) -> usize {
    match value {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => s.len(),
        ScalarValue::Binary(Some(b))
        | ScalarValue::LargeBinary(Some(b))
        | ScalarValue::BinaryView(Some(b)) => b.len(),
        other => other
            .data_type()
            .primitive_width()
            .unwrap_or(size_of::<u64>()),
    }
}

/// A table entry moved out of a table being merged away, a null left in
/// its place.
fn take_entry(entry: &mut (ScalarValue, u64)) -> (ScalarValue, u64) {
    (mem::replace(&mut entry.0, ScalarValue::Null), entry.1)
}

/// `(row, value)` for each non-null value of an Arrow array iterator.
fn non_null<V>(values: impl Iterator<Item = Option<V>>) -> impl Iterator<Item = (usize, V)> {
    values
        .enumerate()
        .filter_map(|(row, value)| Some((row, value?)))
}

/// A string counted by value. Its first eight bytes and its length are
/// hashed and compared as numbers, and only the bytes past the eighth as
/// bytes, so the short values of a low-cardinality column are counted
/// without a byte comparison per row.
#[derive(Clone, Copy)]
struct CountedStr<'a> {
    head: u64,
    len: usize,
    value: &'a str,
}

impl<'a> CountedStr<'a> {
    #[inline]
    fn new(value: &'a str) -> Self {
        let bytes = value.as_bytes();
        Self {
            head: u64::from_le_bytes(head8(bytes)),
            len: bytes.len(),
            value,
        }
    }

    #[inline]
    fn of_row((row, value): (usize, &'a str)) -> (usize, Self) {
        (row, Self::new(value))
    }

    #[inline]
    fn tail(&self) -> &'a [u8] {
        self.value.as_bytes().get(HEAD_BYTES..).unwrap_or_default()
    }
}

impl PartialEq for CountedStr<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // Equal heads and lengths already settle a value of at most eight
        // bytes. Comparing its empty tails anyway cost a `memcmp` call per
        // row, which on a short low-cardinality column was most of the
        // column's stats.
        self.head == other.head
            && self.len == other.len
            && (self.len <= HEAD_BYTES || self.tail() == other.tail())
    }
}

impl Eq for CountedStr<'_> {}

impl Hash for CountedStr<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.head);
        state.write_usize(self.len);
        state.write(self.tail());
    }
}

/// Counts one column's values, for [`ScalarValueCounts::from_pieces`].
type Counter = fn(&[ArrayRef], usize) -> Option<ScalarValueCounts>;

/// The counter for a column type, or `None` when the type carries no exact
/// value counts. This is the one list of counted types.
fn counter(data_type: &DataType) -> Option<Counter> {
    let counter: Counter = match data_type {
        DataType::Boolean => |pieces, limit| {
            ScalarValueCounts::count(
                pieces,
                |piece| Some(non_null(piece.as_boolean_opt()?.iter())),
                |_| size_of::<u64>(),
                limit,
            )
        },
        DataType::Int8 => ScalarValueCounts::primitive::<Int8Type>,
        DataType::Int16 => ScalarValueCounts::primitive::<Int16Type>,
        DataType::Int32 => ScalarValueCounts::primitive::<Int32Type>,
        DataType::Int64 => ScalarValueCounts::primitive::<Int64Type>,
        DataType::UInt8 => ScalarValueCounts::primitive::<UInt8Type>,
        DataType::UInt16 => ScalarValueCounts::primitive::<UInt16Type>,
        DataType::UInt32 => ScalarValueCounts::primitive::<UInt32Type>,
        DataType::UInt64 => ScalarValueCounts::primitive::<UInt64Type>,
        DataType::Decimal128(_, _) => ScalarValueCounts::primitive::<Decimal128Type>,
        DataType::Utf8 => |pieces, limit| {
            ScalarValueCounts::count(
                pieces,
                |piece| {
                    Some(non_null(piece.as_string_opt::<i32>()?.iter()).map(CountedStr::of_row))
                },
                |value: &CountedStr<'_>| value.len,
                limit,
            )
        },
        DataType::LargeUtf8 => |pieces, limit| {
            ScalarValueCounts::count(
                pieces,
                |piece| {
                    Some(non_null(piece.as_string_opt::<i64>()?.iter()).map(CountedStr::of_row))
                },
                |value: &CountedStr<'_>| value.len,
                limit,
            )
        },
        _ => return None,
    };
    Some(counter)
}

/// Whether a column type carries exact value counts.
fn exact_value_counts_type(data_type: &DataType) -> bool {
    counter(data_type).is_some()
}

impl PartialEq for ScalarStatsAgg {
    /// Equality compares the Arrow array contents (via [`ArrayRef::to_data`])
    /// rather than pointer identity, so two independently-built aggregates
    /// carrying the same values compare equal — the behaviour the round-trip
    /// tests rely on. `ArrayRef` is not `Eq` (floats), so this type only
    /// implements `PartialEq`.
    fn eq(&self, other: &Self) -> bool {
        let sum_eq = match (&self.sum, &other.sum) {
            (Some(a), Some(b)) => a.to_data() == b.to_data(),
            (None, None) => true,
            _ => false,
        };
        self.min.to_data() == other.min.to_data()
            && self.max.to_data() == other.max.to_data()
            && self.null_count == other.null_count
            && sum_eq
            && self.hll == other.hll
            && self.value_counts == other.value_counts
    }
}

/// Each of a schema's columns in each of several batches, found by name once per batch shape:
/// a batch in another column order, or one that does not carry a column, never has one
/// column's values counted as another's.
struct BatchColumns<'a> {
    batches: &'a [&'a RecordBatch],
    /// Where each of the schema's columns sits, once per run of batches of one schema: a
    /// commit's batches share their stored schema, so this holds one entry, not one per append.
    shapes: Vec<Positions>,
    /// Per batch, its entry in `shapes`.
    shape_of: Vec<usize>,
}

impl<'a> BatchColumns<'a> {
    fn new(schema: &Schema, batches: &'a [&'a RecordBatch]) -> Self {
        let mut shapes = Vec::new();
        let mut shape_of = Vec::with_capacity(batches.len());
        let mut last: Option<&SchemaRef> = None;
        for batch in batches {
            let shape = batch.schema_ref();
            if last.is_none_or(|l| !Arc::ptr_eq(l, shape) && l != shape) {
                shapes.push(positions_by_name(
                    schema.fields().iter().map(|f| f.name().as_str()),
                    shape.fields().iter().map(|f| f.name().as_str()),
                ));
                last = Some(shape);
            }
            shape_of.push(shapes.len() - 1);
        }
        Self {
            batches,
            shapes,
            shape_of,
        }
    }

    /// The schema's column `at` in every batch, `None` if a batch lacks it.
    fn of(&self, at: usize) -> Option<Vec<ArrayRef>> {
        self.batches
            .iter()
            .zip(&self.shape_of)
            .map(|(batch, &shape)| {
                self.shapes[shape]
                    .get(at)
                    .map(|i| Arc::clone(batch.column(i)))
            })
            .collect()
    }
}

impl ScalarStatsAgg {
    /// These statistics with each bound and sum in a buffer of its own (see
    /// [`detach_bound`]), so a copy kept past a summaries section's residency
    /// does not pin the group it was read from. One that cannot be copied
    /// stays as it is: only the memory it pins differs.
    pub(crate) fn detached(self) -> Self {
        let detach = |array: ArrayRef| detach_bound(&array).unwrap_or(array);
        Self {
            min: detach(self.min),
            max: detach(self.max),
            sum: self.sum.map(detach),
            ..self
        }
    }

    /// The statistics of a column that holds `value` (a value, or a typed
    /// null) in each of `rows` rows: what a superfile's statistics answer
    /// for a column its entry records as constant ([`super::ConstantColumns`])
    /// rather than carrying a row for it in its summaries section. `None`
    /// when `rows` is zero or the type keeps no statistics.
    ///
    /// Built from one row, with what grows with the row count (the null
    /// count, the value's count, an integer sum) scaled to `rows`. A writer
    /// records a column as constant only when this equals the statistics it
    /// built from the column itself ([`super::ConstantColumns::of_stats`]),
    /// so a column whose statistics this cannot reproduce, such as a float
    /// sum, keeps its row.
    pub(crate) fn constant(value: &ScalarValue, rows: u64) -> Option<Self> {
        if rows == 0 {
            return None;
        }
        let one = Self::from_column(&value.to_array().ok()?)?;
        if value.is_null() {
            return Some(Self {
                null_count: Some(rows),
                ..one
            });
        }
        let sum = match &one.sum {
            Some(sum) => Some(scale_sum(sum, rows)?),
            None => None,
        };
        Some(Self {
            null_count: Some(0),
            sum,
            value_counts: Some(ScalarValueCounts::from_entries(vec![(
                value.clone(),
                rows,
            )])?),
            ..one
        })
    }

    /// The one value of a column that holds it in every one of `rows` rows:
    /// a typed null for a column null throughout, or the value of a column
    /// with no nulls whose exact value table has one entry. `None` for any
    /// other column, and for one whose table was replaced by a sketch.
    pub(crate) fn constant_value(&self, rows: u64) -> Option<ScalarValue> {
        if rows == 0 {
            return None;
        }
        if self.null_count == Some(rows) {
            return ScalarValue::try_from(self.min.data_type()).ok();
        }
        if self.null_count != Some(0) {
            return None;
        }
        match self.value_counts.as_ref()?.entries.as_ref() {
            [(value, count)] if *count == rows => Some(value.clone()),
            _ => None,
        }
    }

    /// Whether the column had no non-null value: the min bound is null
    /// only when nothing fed it.
    pub(crate) fn all_null(&self) -> bool {
        ScalarValue::try_from_array(self.min.as_ref(), 0)
            .map(|value| value.is_null())
            .unwrap_or(false)
    }

    /// Build the aggregate for one column from a resident Arrow array.
    ///
    /// Returns `None` for types without a well-defined ordering (anything
    /// other than integer / float / boolean / utf8 / decimal) — those carry
    /// no min/max, so there's nothing to prune on. An all-null column of a
    /// supported type still returns an aggregate: null min/max plus the
    /// null count, so `IS [NOT] NULL` can prune on it. When present, every
    /// companion stat (null count, exact sum, HLL sketch) is computed in the
    /// same pass; sum/HLL/value counts stay `None` for unsupported types, and
    /// value counts when the column's table would pass the budget.
    pub fn from_column(column: &ArrayRef) -> Option<ScalarStatsAgg> {
        Self::from_pieces(slice::from_ref(column))
    }

    /// [`ScalarStatsAgg::from_column`] for one column split into `pieces`, the
    /// same stats as on their concat without copying them into one array.
    fn from_pieces(pieces: &[ArrayRef]) -> Option<ScalarStatsAgg> {
        Self::from_pieces_within(pieces, VALUE_TABLES_BUDGET_BYTES)
    }

    /// [`ScalarStatsAgg::from_pieces`] with no value table past `limit`
    /// bytes, the column's sketch in its place.
    fn from_pieces_within(pieces: &[ArrayRef], limit: usize) -> Option<ScalarStatsAgg> {
        // The min of the pieces' mins, and the max of their maxes, through the
        // same Arrow min/max, so nulls and NaN are ordered as on the concat.
        let bounds = pieces
            .iter()
            .map(column_min_max)
            .collect::<Option<Vec<_>>>()?;
        let (mins, maxes): (Vec<&dyn Array>, Vec<&dyn Array>) = bounds
            .iter()
            .map(|(min, max)| (min.as_ref(), max.as_ref()))
            .unzip();
        let (min, _) = column_min_max(&concat(&mins).ok()?)?;
        let (_, max) = column_min_max(&concat(&maxes).ok()?)?;
        let null_count = pieces.iter().try_fold(0u64, |total, piece| {
            total.checked_add(u64::try_from(piece.null_count()).ok()?)
        });
        // A column whose distinct values fit the exact table is counted by
        // the table; a sketch beside it would say the same thing less
        // precisely for a kilobyte per column per superfile. On a table of
        // thousands of flag and attribute columns the sketches alone were
        // 4 MiB per superfile. A column null throughout has nothing to
        // count and gets no sketch either: its null bounds and null count
        // say it all, and on that table two columns in three are null in
        // any one superfile, each carrying an empty kilobyte. The planner's
        // distinct estimate sketches a table's values where there is one,
        // reads the sketch where there is not, and nothing from a null
        // column.
        //
        // A table larger than the whole budget for a superfile's tables is
        // never kept, and counting stops there, or at `limit` when the
        // superfile's budget can keep less of the column; the rest are kept
        // or not by the superfile's budget (see [`ValueTableBudget`]).
        let non_null: usize = pieces
            .iter()
            .map(|piece| piece.len() - piece.null_count())
            .sum();
        let value_counts = ScalarValueCounts::from_pieces(pieces, limit);
        let hll = if value_counts.is_some() || non_null == 0 {
            None
        } else {
            column_hll(pieces).map(|s| s.as_bytes().to_vec())
        };

        Some(ScalarStatsAgg {
            min,
            max,
            null_count,
            sum: column_sum(pieces),
            hll,
            value_counts,
        })
    }

    /// Build a per-column aggregate table across several `RecordBatch`es.
    ///
    /// Each column's stats are computed across the batches without copying the
    /// column into one array, and match its stats on the concat. A column whose
    /// type differs between batches is skipped; the prune planner treats
    /// missing stats as "can't prune", the safe default. An empty `batches`
    /// slice yields an empty table.
    pub fn from_batches(
        scalar_schema: &Schema,
        batches: &[&RecordBatch],
    ) -> HashMap<FieldId, ScalarStatsAgg> {
        if batches.is_empty() {
            return HashMap::new();
        }
        // The batches are one superfile's rows, so its tables share one
        // budget, applied as each column is counted. A column is counted
        // only as far as the budget can still keep its table: once the
        // budget is full, a wide table's later columns stop where their
        // tables would be dropped, and carry the sketch they would have
        // been given.
        let mut stats = HashMap::new();
        let mut budget = ValueTableBudget::default();
        let columns = BatchColumns::new(scalar_schema, batches);
        for (at, field) in scalar_schema.fields().iter().enumerate() {
            let Some(id) = field_id_of(field) else {
                continue;
            };
            let limit = budget.keepable_bytes(id);
            let Some((id, agg)) = ScalarStatsAgg::for_field(field, columns.of(at), limit) else {
                continue;
            };
            let bytes = agg.value_table_bytes();
            stats.insert(id, agg);
            if let Some(bytes) = bytes {
                budget.admit(id, bytes, |dropped| {
                    if let Some(agg) = stats.get_mut(&dropped) {
                        agg.sketch_value_table();
                    }
                });
            }
        }
        stats
    }

    /// [`ScalarStatsAgg::from_batches`] for some of one superfile's rows,
    /// with its value tables not held to the superfile's budget: which
    /// tables a superfile keeps depends on all of its rows, so whoever folds
    /// these stats fits the folded tables once
    /// ([`ScalarStatsAgg::fit_value_tables`]). A table past the budget alone
    /// is still dropped, as it would be from the whole.
    pub(crate) fn from_batches_unbudgeted(
        scalar_schema: &Schema,
        batches: &[&RecordBatch],
    ) -> HashMap<FieldId, ScalarStatsAgg> {
        if batches.is_empty() {
            return HashMap::new();
        }
        let columns = BatchColumns::new(scalar_schema, batches);
        scalar_schema
            .fields()
            .iter()
            .enumerate()
            // A field without an id gets no stats, so its arrays are not gathered.
            .filter(|(_, field)| field_id_of(field).is_some())
            .filter_map(|(at, field)| {
                ScalarStatsAgg::for_field(field, columns.of(at), VALUE_TABLES_BUDGET_BYTES)
            })
            .collect()
    }

    /// [`ScalarStatsAgg::from_batches`] with one column per task on the current
    /// rayon pool, so a build that leaves cores idle can use them for its stats.
    ///
    /// Call it from the reader pool. Anywhere else it runs on rayon's global
    /// pool, which the build paths don't use.
    pub(crate) fn from_batches_par(
        scalar_schema: &Schema,
        batches: &[&RecordBatch],
    ) -> HashMap<FieldId, ScalarStatsAgg> {
        if batches.is_empty() {
            return HashMap::new();
        }
        let columns = BatchColumns::new(scalar_schema, batches);
        let mut stats = scalar_schema
            .fields()
            .par_iter()
            .enumerate()
            // A field without an id gets no stats, so its arrays are not gathered.
            .filter(|(_, field)| field_id_of(field).is_some())
            .filter_map(|(at, field)| {
                ScalarStatsAgg::for_field(field, columns.of(at), VALUE_TABLES_BUDGET_BYTES)
            })
            .collect();
        Self::fit_value_tables(&mut stats);
        stats
    }

    /// Keep one superfile's exact value tables within their budget (see
    /// [`ValueTableBudget`]), each table past it replaced by the sketch of
    /// its values. For statistics folded from parts of the superfile's rows,
    /// as a merge's are, whose tables grow as they fold.
    pub(crate) fn fit_value_tables(stats: &mut HashMap<FieldId, ScalarStatsAgg>) {
        let mut tables: Vec<(usize, FieldId)> = stats
            .iter()
            .filter_map(|(id, agg)| Some((agg.value_table_bytes()?, *id)))
            .collect();
        tables.sort_unstable();
        let mut budget = ValueTableBudget::default();
        for (bytes, id) in tables {
            budget.admit(id, bytes, |dropped| {
                if let Some(agg) = stats.get_mut(&dropped) {
                    agg.sketch_value_table();
                }
            });
        }
    }

    /// The bytes the exact value table takes stored, when there is one.
    fn value_table_bytes(&self) -> Option<usize> {
        self.value_counts
            .as_ref()
            .map(ScalarValueCounts::value_bytes)
    }

    /// Replace the exact value table with the sketch of its values, which
    /// is the column's sketch: a table's values hash as the column's do.
    fn sketch_value_table(&mut self) {
        if let Some(table) = self.value_counts.take() {
            self.hll = table_sketch(&table).map(|sketch| sketch.as_bytes().to_vec());
        }
    }

    /// One column's stats across its `pieces`, one per batch ([`BatchColumns::of`]), keyed by
    /// its field id, with no value table past `limit` bytes. `None` when the field has no id, a
    /// batch doesn't have the column, or the column's type has no stats.
    fn for_field(
        field: &Field,
        pieces: Option<Vec<ArrayRef>>,
        limit: usize,
    ) -> Option<(FieldId, ScalarStatsAgg)> {
        // Stats are keyed by the field id stamped on the stored schema;
        // a field without one is not a column the table tracks.
        let id = field_id_of(field)?;
        // A column absent from any batch gets no stats, which the prune
        // planner treats as "can't prune".
        Some((id, ScalarStatsAgg::from_pieces_within(&pieces?, limit)?))
    }

    /// Merge `other` into `self` for the same column.
    ///
    /// On success, min/max keep the extremes across both sides and the
    /// additive stats (null count, sum, HLL) combine **only when both sides
    /// carry them** — a side missing the stat makes the total unknowable, so
    /// the merged entry drops to `None` (consumers treat missing as "no
    /// statistics", never as zero).
    ///
    /// Returns [`ScalarStatsMergeError`] (leaving `self` **untouched**) when
    /// the two min/max arrays have incompatible Arrow types. The bounds can't
    /// be combined soundly, and silently keeping `self`'s bounds would
    /// under-cover `other`'s values — making the pruner drop matching rows
    /// (a false prune). In a well-formed table a column has a single type, so
    /// this signals corruption or a logic bug; the caller decides how to
    /// degrade (see [`ScalarStatsAgg::merge_tables`]).
    pub fn merge_with(&mut self, other: &ScalarStatsAgg) -> Result<(), ScalarStatsMergeError> {
        // Read before the bounds below are overwritten.
        let (self_has_values, other_has_values) = (self.has_values(), other.has_values());
        // Resolve the bounds first; bail before mutating anything so a failed
        // merge can't leave half-updated, internally-inconsistent stats.
        let Some((min, max)) = merge_min_max_arrays(&self.min, &other.min, &self.max, &other.max)
        else {
            return Err(ScalarStatsMergeError {
                left: self.min.data_type().clone(),
                right: other.min.data_type().clone(),
            });
        };
        self.min = min;
        self.max = max;
        self.null_count = match (self.null_count, other.null_count) {
            (Some(a), Some(b)) => a.checked_add(b),
            _ => None,
        };
        self.sum = match (&self.sum, &other.sum) {
            (Some(a), Some(b)) => add_sum_arrays(a, b),
            _ => None,
        };
        // A side with no non-null values has no counts to give, and adds
        // nothing to the other side's.
        // A table that does not survive is put back, for the sketch below.
        let merged_table = match (self.value_counts.take(), &other.value_counts) {
            (Some(mut left), Some(right)) => match left.merge_from(right) {
                true => Some(left),
                false => {
                    self.value_counts = Some(left);
                    None
                }
            },
            (counts, None) if !other_has_values => counts,
            (None, counts) if !self_has_values => counts.clone(),
            (counts, _) => {
                self.value_counts = counts;
                None
            }
        };
        // Where no table survives, the sketch stands in: each side's own,
        // or its table's values sketched as the column sketch hashes them,
        // so two tables whose union passes the budget, or a table beside a
        // sketch, still give a distinct estimate. A side with no values
        // adds nothing; a side with values and neither sketch nor table
        // leaves the estimate unknown.
        self.hll = if merged_table.is_some() {
            None
        } else {
            match (
                distinct_sketch(self, self_has_values),
                distinct_sketch(other, other_has_values),
            ) {
                (Ok(Some(mut merged)), Ok(Some(other_sketch))) => {
                    merged.merge(&other_sketch);
                    Some(merged.as_bytes().to_vec())
                }
                (Ok(Some(sketch)), Ok(None)) | (Ok(None), Ok(Some(sketch))) => {
                    Some(sketch.as_bytes().to_vec())
                }
                _ => None,
            }
        };
        self.value_counts = merged_table;
        Ok(())
    }

    /// Whether the column holds any non-null value: min/max are null only
    /// when it holds none.
    fn has_values(&self) -> bool {
        self.min.null_count() < self.min.len()
    }

    /// Merge two per-column scalar-stats tables
    /// (`HashMap<FieldId, ScalarStatsAgg>`), folding `other` into `into`.
    ///
    /// Column **union**: a column present only in `other` is inserted; a
    /// column present in both is merged per-column via
    /// [`ScalarStatsAgg::merge`]. Folding this over a set of per-superfile
    /// tables yields the part-level aggregate.
    ///
    /// If a shared column's min/max types are incompatible (merge errors), the
    /// column is **dropped** from `into` rather than kept with stale bounds —
    /// an absent column is "no info" to the pruner (always keep), which is
    /// conservative; keeping unsound bounds could drop matching rows.
    pub fn merge(
        into: &mut HashMap<FieldId, ScalarStatsAgg>,
        other: &HashMap<FieldId, ScalarStatsAgg>,
    ) {
        for (col, other_agg) in other {
            if let Some(existing) = into.get_mut(col) {
                if existing.merge_with(other_agg).is_err() {
                    into.remove(col);
                }
            } else {
                into.insert(*col, other_agg.clone());
            }
        }
    }

    /// Test-only constructor for an aggregate carrying only min/max bounds
    /// (no null count, sum, or HLL) — the shape many skip-pruning tests
    /// build directly.
    #[cfg(test)]
    pub(crate) fn from_min_max(min: ArrayRef, max: ArrayRef) -> Self {
        Self {
            min,
            max,
            null_count: None,
            sum: None,
            hll: None,
            value_counts: None,
        }
    }
}

/// One side's contribution to a merged distinct estimate: its sketch, or
/// its table's values sketched; `Ok(None)` for a side with no values,
/// which adds nothing; `Err(())` for a side with values whose distinct
/// count is unknown, which makes the merged estimate unknown too.
fn distinct_sketch(agg: &ScalarStatsAgg, has_values: bool) -> Result<Option<HllSketch>, ()> {
    if !has_values {
        return Ok(None);
    }
    match (&agg.hll, &agg.value_counts) {
        (Some(bytes), _) => HllSketch::from_bytes(bytes).map(Some).ok_or(()),
        (None, Some(table)) => table_sketch(table).map(Some).ok_or(()),
        (None, None) => Err(()),
    }
}

/// Two aggregates for the same column carry incompatible min/max Arrow types,
/// so their bounds can't be combined into a sound merged bound. Returned by
/// [`ScalarStatsAgg::merge`] instead of silently keeping stale bounds (which
/// could make pruning drop matching rows). In a well-formed table a column
/// has one type, so this signals corruption or a logic bug.
#[derive(Debug, Error)]
#[error("incompatible scalar-stats min/max types: {left:?} vs {right:?}")]
pub struct ScalarStatsMergeError {
    left: DataType,
    right: DataType,
}

/// FTS skip summary for one column. Used both per-superfile
/// (`SuperfileEntry.fts_summary`) and as the per-part aggregate
/// (`ManifestPartEntry.fts_summary_agg`) — the per-part value is the
/// bloom-union + range-union across the part's superfiles.
///
/// The bloom is held as a decoded [`Bloom`] (cheap `Arc<[u64]>` clone) so
/// the prune hot path can call `term_bloom.contains(..)` without a
/// per-query `Bloom::from_bytes` copy; the JSON/byte wire form stores the
/// bloom bytes (see [`FtsSummaryAggDto`] / [`super::encoding`]). The
/// `Default` shape — `term_bloom: None`, no range — is treated as
/// "always-keep" by the list-level pruner (correctness preserved;
/// selectivity 0).
#[derive(Debug, Clone, Default)]
pub struct FtsSummaryAgg {
    /// Term-presence bloom. `None` means "no bloom info" — the list-level
    /// pruner treats it as always-keep. `Bloom` carries its own block
    /// count, so no separate `n_blocks` field is needed.
    pub term_bloom: Option<Bloom>,
    /// HyperLogLog-estimated distinct term count. `0` for the `Default`
    /// shape; a part-level rollup takes its largest superfile's count, a
    /// lower bound for the part.
    pub n_terms_distinct: u64,
    /// `(min, max)` lex term range. `None` if the term dictionary was empty for
    /// this column (per-superfile) or every superfile's term dictionary was
    /// empty (part).
    pub term_range: Option<(Vec<u8>, Vec<u8>)>,
    /// This column's token total and count of documents carrying
    /// tokens. Unlike the rest of this struct these drive *scoring*,
    /// not skip-pruning: summed over the manifest they give the
    /// table-wide collection size a query weights terms with and the
    /// table-wide average document length the next superfile is written
    /// at, so a document scores the same way regardless of which
    /// superfile it happens to live in.
    ///
    /// Every persisted per-superfile summary carries them; `None` means
    /// unknown, and an unknown side makes any fold over it unknown.
    pub length_stats: Option<ColumnLengthStats>,
    /// The average document length this superfile's column was built at,
    /// which its stored score bounds assume. A query scoring at the table's
    /// average scales those bounds by it before opening the file. `None` on
    /// a summary written without it, and on a part's aggregate, where it
    /// has no meaning.
    pub baked_avgdl: Option<f32>,
}

impl PartialEq for FtsSummaryAgg {
    /// `Bloom` is not `PartialEq`, so compare it by its serialized bytes
    /// (the round-trip tests rely on value equality). Mirrors the manual
    /// `PartialEq` on [`ScalarStatsAgg`].
    fn eq(&self, other: &Self) -> bool {
        let bloom_eq = match (&self.term_bloom, &other.term_bloom) {
            (Some(a), Some(b)) => a.to_bytes() == b.to_bytes(),
            (None, None) => true,
            _ => false,
        };
        bloom_eq
            && self.n_terms_distinct == other.n_terms_distinct
            && self.term_range == other.term_range
            && self.length_stats == other.length_stats
            && self.baked_avgdl == other.baked_avgdl
    }
}

impl FtsSummaryAgg {
    /// Merge `other` into `self` — the union the part-level aggregate forms
    /// across a part's superfiles:
    ///
    /// - **bloom**: bit-OR of the two filters at the smaller one's block count
    ///   (see [`Bloom::union_all`]); a term in either is in the union.
    /// - **term range**: widened to span both — `(min(mins), max(maxes))` lex.
    /// - **distinct count**: a deferred planner hint; takes the larger side.
    ///
    /// **An absent bloom on either side makes the merged bloom absent.** A
    /// superfile written to storage since the table-level term index carries
    /// no bloom — the index routes for it — and its terms are therefore
    /// unknown to any bloom the part could keep. The prune tier reads
    /// `term_bloom: None` as "no info, always keep", so absent is the only
    /// sound union of a known bloom with an unknown one; keeping the known
    /// side would let a part prune away terms that live only in its
    /// bloom-less superfiles. The term range keeps the identity rule: an
    /// absent range means an empty column, which widens nothing.
    ///
    /// The rollup in [`crate::supertable::manifest::aggregates`] folds a
    /// part's superfiles through this, so `n_terms_distinct` there is the
    /// largest side's too.
    pub fn merge_with(&mut self, other: &FtsSummaryAgg) {
        self.term_bloom = match (self.term_bloom.take(), other.term_bloom.as_ref()) {
            (Some(a), Some(b)) => Bloom::union_all(&[&a, b]),
            _ => None,
        };
        self.term_range = match (self.term_range.take(), other.term_range.as_ref()) {
            (Some((amin, amax)), Some((bmin, bmax))) => {
                let min = if &amin <= bmin { amin } else { bmin.clone() };
                let max = if &amax >= bmax { amax } else { bmax.clone() };
                Some((min, max))
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };
        self.n_terms_distinct = self.n_terms_distinct.max(other.n_terms_distinct);
        // See `ColumnLengthStats::fold` for why an unknown side wins.
        self.length_stats = ColumnLengthStats::fold(self.length_stats, other.length_stats);
        // A merged summary covers files built at different averages.
        self.baked_avgdl = None;
    }

    /// Merge two per-FTS-column summary tables
    /// (`BTreeMap<String, FtsSummaryAgg>`), folding `other` into `into`.
    ///
    /// Column **union**: a column present only in `other` is inserted; a
    /// column present in both is merged per-column via
    /// [`FtsSummaryAgg::merge_with`], the fold
    /// [`crate::supertable::manifest::aggregates`] runs over a part's
    /// superfiles. Folding this over a set of per-part tables yields the
    /// table-level aggregate.
    ///
    /// A merged column whose bloom is absent stays, as `merge_with` leaves
    /// it: the pruner reads the absent bloom as no information and still
    /// prunes on the term range. A storage-backed table writes no blooms, so
    /// dropping such a column took every term range out of a part the moment
    /// a commit added a superfile to it.
    pub fn merge(
        into: &mut BTreeMap<FieldId, FtsSummaryAgg>,
        other: &BTreeMap<FieldId, FtsSummaryAgg>,
    ) {
        for (col, other_agg) in other {
            if let Some(existing) = into.get_mut(col) {
                existing.merge_with(other_agg);
            } else {
                into.insert(*col, other_agg.clone());
            }
        }
    }

    /// Build the per-superfile summary for one column from its freshly-built
    /// bloom, distinct-term count, `(min, max)` lex term range, and the
    /// column's document-length totals.
    ///
    /// Adapts the per-superfile shape to this type: the bloom is always
    /// present (`Some`); the count widens `u32` → `u64`; and an empty
    /// `(min, max)` range (a 0-term column) becomes `None` — the same
    /// "no range" signal the pruner already understands.
    /// `term_bloom` is `None` for a superfile whose term membership the
    /// table-level term index answers exactly; readers treat an absent
    /// bloom as "no info" and keep the superfile, so the two routes compose.
    pub fn new_with_params(
        term_bloom: Option<Bloom>,
        n_terms_distinct: u32,
        term_range: (Vec<u8>, Vec<u8>),
        length_stats: ColumnLengthStats,
        baked_avgdl: Option<f32>,
    ) -> Self {
        let term_range = if term_range.0.is_empty() && term_range.1.is_empty() {
            None
        } else {
            Some(term_range)
        };
        Self {
            term_bloom,
            n_terms_distinct: u64::from(n_terms_distinct),
            term_range,
            length_stats: Some(length_stats),
            baked_avgdl,
        }
    }

    /// Whether this summary's bloom *may* contain `term` (a `false` is
    /// definitive: the term is absent). A `None` bloom is "no info", so it
    /// conservatively returns `true` (keep). This is the per-term primitive
    /// both the superfile-level (`fts_bloom_skip`) and list-level
    /// (`part_matches_terms`) bloom skips build on.
    pub fn may_contain(&self, term: &[u8]) -> bool {
        self.term_bloom.as_ref().is_none_or(|b| b.contains(term))
    }

    /// Whether this summary's lex term range *could* contain a term starting
    /// with `prefix` (i.e. `[prefix, upper)` overlaps the range), given
    /// `upper`, the prefix's `prefix_upper_bound`, which the caller computes
    /// once for every summary it checks.
    /// A `None` range means no term, except possibly the empty one: a keyword
    /// column whose values are all `''` records no range. So a non-empty
    /// prefix returns `false` (prune). An empty prefix matches every term,
    /// the empty one included, so it returns `true`. The superfile-level
    /// prefix skip (`fts_prefix_skip`) builds on it. The list-level one
    /// (`part_overlaps_prefix`) runs the same overlap check,
    /// `prefix_overlaps_range`.
    pub fn may_match_prefix(&self, prefix: &[u8], upper: Option<&[u8]>) -> bool {
        if prefix.is_empty() {
            return true;
        }
        match self.term_range.as_ref() {
            Some((min, max)) => prefix_overlaps_range(prefix, upper, min, max),
            None => false,
        }
    }
}

// ---------- Errors ----------

#[derive(Debug, Error)]
pub enum ListParseError {
    #[error("json parse failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error("base64 decode failed for {field}: {source}")]
    Base64 {
        field: &'static str,
        source: base64::DecodeError,
    },
    #[error("bad content_hash: {0}")]
    BadContentHash(String),
    #[error("bad part_id: {0}")]
    BadPartId(String),
    #[error("bad value for field {0}: {1:?}")]
    BadFieldValue(&'static str, String),
    #[error("scalar stats decode failed for {field}: {source}")]
    ScalarStats {
        field: &'static str,
        source: DecodeError,
    },
    /// A non-empty `term_bloom_union` payload didn't decode to a valid
    /// `Bloom` layout (`n_blocks × BLOCK_BYTES`, power-of-two). Surfaced
    /// rather than silently dropped to "no bloom", so on-disk corruption
    /// isn't masked as a valid always-keep summary.
    #[error("invalid term bloom layout: {0} bytes")]
    InvalidBloom(usize),
    #[error("incompatible major version: got {got}, supported {supported}")]
    IncompatibleMajorVersion { got: String, supported: String },
}

#[derive(Debug, Error)]
pub enum ListEncodeError {
    #[error("json encode failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error("scalar stats encode failed for {field}: {source}")]
    ScalarStats {
        field: &'static str,
        source: EncodeError,
    },
}

// ---------- Wire (serde) types ----------

/// JSON wire shape — DTO that owns the base64 transformations.
///
/// Field ordering here is the JSON-output order: serde_json keeps
/// declaration order, so the output is deterministic.
#[derive(Serialize, Deserialize)]
struct ManifestDto {
    format_version: String,
    manifest_id: u64,
    options_hash: String, // "blake3:<64hex>"
    /// The schema document; a string or null on a list written before it.
    #[serde(default)]
    schema: Value,
    id_column: String,
    #[serde(default)]
    commit_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent_manifest_id: Option<u64>,
    #[serde(default)]
    vector_index_storage_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    companions: BTreeMap<String, String>,
    #[serde(default)]
    deleted_user_ids_inline_b64: Option<String>, // base64 of encoded id set
    #[serde(default)]
    slow_vector_state_uri: Option<String>,
    #[serde(default)]
    slow_vector_state_content_hash: Option<String>, // "blake3:<64hex>"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_centroids_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_centroids_content_hash: Option<String>, // "blake3:<64hex>"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_graphs_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_graphs_content_hash: Option<String>, // "blake3:<64hex>"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_centroid_graph_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_centroid_graph_content_hash: Option<String>, // "blake3:<64hex>"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_centroid_graph_last_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slow_vector_state_centroid_graph_last_content_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    term_index_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    term_index_content_hash: Option<String>, // "blake3:<64hex>"
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    term_index_complete: bool,
    partition_strategy: PartitionStrategyDto,
    #[serde(default)]
    global_vector_index: Option<GlobalVectorIndexDto>,
    #[serde(default)]
    drained_ranges: Vec<(u64, u64)>,
    parts: Vec<ManifestPartEntryDto>,
    tombstone_seqs: BTreeMap<String, u64>,        // UUID keys
    superseded_cells: BTreeMap<String, Vec<u32>>, // UUID keys
    #[serde(default)]
    split_checks: BTreeMap<u32, CellSplitCheck>,
    #[serde(default, skip_serializing_if = "Idempotency::is_empty")]
    idempotency: Idempotency,
}

#[derive(Serialize, Deserialize)]
struct GlobalVectorIndexDto {
    column: String,
    grid_b64: String,
    /// Absent on manifests written before the user-side grid existed.
    #[serde(default)]
    user_grid_b64: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PartitionStrategyDto {
    TimeRange {
        column: String,
        granularity_secs: i64,
    },
    Hash {
        column: String,
        n_buckets: u32,
    },
    ColumnRange {
        column: String,
        boundaries: Vec<String>, // base64 per boundary
    },
    VectorCell {
        column: String,
        clusters_b64: String,
        #[serde(default)]
        routing: Option<CellRoutingParamsDto>,
    },
    IngestionTime {
        granularity_secs: i64,
    },
}

#[derive(Serialize, Deserialize, Default)]
struct CellRoutingParamsDto {
    #[serde(default)]
    nprobe_min: usize,
    #[serde(default)]
    nprobe_max: usize,
    /// `Option` rather than a zero sentinel: `slack = 0.0` is a meaningful
    /// persisted value (no near-tie widening — τ = d* exactly), so absence
    /// must be distinguishable from explicit zero. The `usize` knobs keep
    /// the zero sentinel — zero probes/fine-runs is not a valid config.
    #[serde(default)]
    slack: Option<f32>,
    #[serde(default)]
    fine_nprobe: usize,
    /// Probe-width law measured at the [`WIDTH_LAW_KS`] points; zero
    /// entries are uncalibrated. Absent on pre-law manifests (defaults
    /// to all-zero = no law).
    #[serde(default)]
    width_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Fine-depth law; absent on pre-depth-law manifests (all-zero).
    #[serde(default)]
    fine_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Rerank law; absent on pre-rerank-law manifests (all-zero).
    #[serde(default)]
    rerank_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Per-knot rerank measuring pools; absent on pre-provenance
    /// manifests (decodes to the legacy floor, which is what stamped
    /// them).
    #[serde(default = "legacy_rerank_pool")]
    rerank_pool_cells: [u32; WIDTH_LAW_KS.len()],
    /// Centroid-graph router fanout law; absent on manifests stamped before
    /// it existed (all-zero = no stamp, reader falls back to the constant).
    #[serde(default)]
    fanout_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Row count at the last full recalibration; `0` on older manifests.
    #[serde(default)]
    last_recal_rows: u64,
}

/// Serde default for [`CellRoutingParamsDto::rerank_pool_cells`]: every
/// stamp before pool provenance existed measured at the legacy floor.
fn legacy_rerank_pool() -> [u32; WIDTH_LAW_KS.len()] {
    [RERANK_LAW_POOL_CELLS as u32; WIDTH_LAW_KS.len()]
}

impl From<CellRoutingParams> for CellRoutingParamsDto {
    fn from(r: CellRoutingParams) -> Self {
        Self {
            nprobe_min: r.nprobe_min,
            nprobe_max: r.nprobe_max,
            slack: Some(r.slack),
            fine_nprobe: r.fine_nprobe,
            width_for_k: r.width_for_k,
            fine_for_k: r.fine_for_k,
            rerank_for_k: r.rerank_for_k,
            rerank_pool_cells: r.rerank_pool_cells,
            fanout_for_k: r.fanout_for_k,
            last_recal_rows: r.last_recal_rows,
        }
    }
}

impl From<CellRoutingParamsDto> for CellRoutingParams {
    fn from(d: CellRoutingParamsDto) -> Self {
        let mut r = CellRoutingParams::default();
        if d.nprobe_min > 0 {
            r.nprobe_min = d.nprobe_min;
        }
        if d.nprobe_max > 0 {
            r.nprobe_max = d.nprobe_max;
        }
        if let Some(slack) = d.slack {
            r.slack = slack;
        }
        if d.fine_nprobe > 0 {
            r.fine_nprobe = d.fine_nprobe;
        }
        r.width_for_k = d.width_for_k;
        r.fine_for_k = d.fine_for_k;
        r.rerank_for_k = d.rerank_for_k;
        r.rerank_pool_cells = d.rerank_pool_cells.map(|p| p.max(1));
        r.fanout_for_k = d.fanout_for_k;
        r.last_recal_rows = d.last_recal_rows;
        r.nprobe_max = r.nprobe_max.max(r.nprobe_min);
        r
    }
}

#[derive(Serialize, Deserialize)]
struct ManifestPartEntryDto {
    part_id: String, // UUID
    uri: String,
    n_superfiles: u64,
    size_bytes_compressed: u64,
    size_bytes_uncompressed: u64,
    content_hash: String, // "blake3:<hex>"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    routing_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    routing_content_hash: Option<String>, // "blake3:<hex>"
    // i128 stringified as decimal — JSON numbers are bounded
    // to f64 precision (~53 bits) so we can't round-trip a
    // 128-bit value as a JSON number without loss. Decimal
    // strings keep the manifest list debuggable in `jq`
    // (`echo '...' | jq '.parts[0].id_range'` shows real
    // values) and avoid base64 ambiguity.
    id_range: (String, String),
    /// Per-column rollups, one IPC stream per bound: how lists before
    /// major 3 carry them. Written empty since; read when present.
    scalar_stats_agg: BTreeMap<String, ScalarStatsAggDto>,
    /// The rollups as one Arrow IPC batch (base64), the wire form the
    /// parts use per superfile (`encode_scalar_stats`): at four thousand
    /// columns a part's rollups went from 5.3 MB to well under one, and
    /// the list was rewritten whole at every commit. Absent when the
    /// rollups live in their own object (`rollups_*`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scalar_stats_agg_ipc: Option<String>,
    /// The part's rollups object, when its rollups live in one: the address
    /// halves and the size, all three or none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rollups_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rollups_content_hash: Option<String>, // "blake3:<hex>"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rollups_size_bytes: Option<u64>,
    /// Empty when the part's rollups object holds the full-text facts, as is
    /// `fts_length_totals`.
    fts_summary_agg: BTreeMap<String, FtsSummaryAggDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fts_length_totals: Option<BTreeMap<String, ColumnLengthStatsDto>>,
    /// The part's summaries section: the address halves both or neither,
    /// the size beside them (absent on an entry written before the size
    /// was recorded, which then counts no section bytes toward its cap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summaries_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summaries_content_hash: Option<String>, // "blake3:<hex>"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summaries_size_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct ScalarStatsAggDto {
    min: String, // base64
    max: String, // base64
    /// `None` ↔ field absent in JSON (parts written before the stat
    /// existed decode cleanly).
    #[serde(default)]
    null_count: Option<u64>,
    #[serde(default)]
    sum: Option<String>, // base64
    #[serde(default)]
    hll: Option<String>, // base64
    #[serde(default, skip_serializing_if = "Option::is_none")]
    value_counts: Option<String>, // base64 Arrow IPC
}

#[derive(Serialize, Deserialize)]
struct FtsSummaryAggDto {
    /// base64 of `Bloom::to_bytes()`; empty string ↔ no bloom (`None`).
    /// The block count is inferred from the byte length at decode, so no
    /// separate `n_blocks` field is carried. (Older manifests that still
    /// carry `term_bloom_n_blocks` decode cleanly — serde ignores it.)
    term_bloom_union: String,
    n_terms_distinct: u64,
    /// `None` ↔ field absent in JSON, not a `null`. Cleaner
    /// `jq` shape and avoids the
    /// `null`-vs-`{"min":"","max":""}` ambiguity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    term_range_union: Option<TermRangeUnionDto>,
    /// Token total and count of documents carrying tokens, for scoring
    /// rather than pruning. `None` ↔ field absent: the part's fold met an
    /// unknown side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    length_stats: Option<ColumnLengthStatsDto>,
}

/// A part's full-text facts in its rollups object: the list entry's two
/// fields under their own names.
#[derive(Serialize, Deserialize)]
struct TextFactsDto {
    fts_summary_agg: BTreeMap<String, FtsSummaryAggDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fts_length_totals: Option<BTreeMap<String, ColumnLengthStatsDto>>,
}

#[derive(Serialize, Deserialize)]
struct ColumnLengthStatsDto {
    total_tokens: u64,
    n_scored_docs: u64,
}

#[derive(Serialize, Deserialize)]
struct TermRangeUnionDto {
    min: String, // base64
    max: String, // base64
}

// ---------- DTO conversions ----------

fn encode_hash(h: &ContentHash) -> String {
    format!("blake3:{}", h.to_hex())
}

fn decode_hash(s: &str) -> Result<ContentHash, ListParseError> {
    let hex = s
        .strip_prefix("blake3:")
        .ok_or_else(|| ListParseError::BadContentHash(s.into()))?;
    if hex.len() != BLAKE3_HEX_LEN {
        return Err(ListParseError::BadContentHash(s.into()));
    }
    let mut out = [0u8; BLAKE3_DIGEST_BYTES];
    for i in 0..BLAKE3_DIGEST_BYTES {
        let byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
            .map_err(|_| ListParseError::BadContentHash(s.into()))?;
        out[i] = byte;
    }
    Ok(ContentHash(out))
}

fn encode_b64(b: &[u8]) -> String {
    BASE64.encode(b)
}

fn decode_b64(s: &str, field: &'static str) -> Result<Vec<u8>, ListParseError> {
    BASE64
        .decode(s)
        .map_err(|source| ListParseError::Base64 { field, source })
}

/// A part's per-column full-text summaries in their wire form, by field id.
fn fts_summaries_to_dto(
    summaries: &BTreeMap<FieldId, FtsSummaryAgg>,
) -> BTreeMap<String, FtsSummaryAggDto> {
    summaries
        .iter()
        .map(|(k, v)| {
            (
                wire_key(*k),
                FtsSummaryAggDto {
                    term_bloom_union: v
                        .term_bloom
                        .as_ref()
                        .map(|b| encode_b64(&b.to_bytes()))
                        .unwrap_or_default(),
                    n_terms_distinct: v.n_terms_distinct,
                    term_range_union: v.term_range.as_ref().map(|(mn, mx)| TermRangeUnionDto {
                        min: encode_b64(mn),
                        max: encode_b64(mx),
                    }),
                    length_stats: v.length_stats.as_ref().map(length_stats_to_dto),
                },
            )
        })
        .collect()
}

/// The reverse of [`fts_summaries_to_dto`]; a key that names no column is
/// left out.
fn fts_summaries_from_dto(
    dto: BTreeMap<String, FtsSummaryAggDto>,
    legacy: Option<&LegacyNames>,
) -> Result<BTreeMap<FieldId, FtsSummaryAgg>, ListParseError> {
    let mut fts_summary_agg = BTreeMap::new();
    for (k, v) in dto {
        let Some(id) = parse_wire_key(&k, legacy) else {
            continue;
        };
        fts_summary_agg.insert(
            id,
            FtsSummaryAgg {
                term_bloom: {
                    let bytes = decode_b64(&v.term_bloom_union, "term_bloom_union")?;
                    // Empty ⇒ no bloom (the pruner conservatively keeps the
                    // part). Non-empty but malformed ⇒ on-disk corruption,
                    // surfaced as a parse error rather than masked as a valid
                    // "always-keep" summary.
                    if bytes.is_empty() {
                        None
                    } else {
                        Some(
                            Bloom::from_bytes(&bytes)
                                .ok_or(ListParseError::InvalidBloom(bytes.len()))?,
                        )
                    }
                },
                n_terms_distinct: v.n_terms_distinct,
                term_range: match v.term_range_union {
                    None => None,
                    Some(tr) => Some((
                        decode_b64(&tr.min, "term_range_union.min")?,
                        decode_b64(&tr.max, "term_range_union.max")?,
                    )),
                },
                length_stats: v.length_stats.map(length_stats_from_dto),
                baked_avgdl: None,
            },
        );
    }
    Ok(fts_summary_agg)
}

/// A part's per-column token totals in their wire form, by field id.
fn length_totals_to_dto(
    totals: &BTreeMap<FieldId, ColumnLengthStats>,
) -> BTreeMap<String, ColumnLengthStatsDto> {
    totals
        .iter()
        .map(|(k, ls)| (wire_key(*k), length_stats_to_dto(ls)))
        .collect()
}

/// The reverse of [`length_totals_to_dto`]; a key that names no column is
/// left out.
fn length_totals_from_dto(
    dto: BTreeMap<String, ColumnLengthStatsDto>,
    legacy: Option<&LegacyNames>,
) -> BTreeMap<FieldId, ColumnLengthStats> {
    dto.into_iter()
        .filter_map(|(k, ls)| Some((parse_wire_key(&k, legacy)?, length_stats_from_dto(ls))))
        .collect()
}

fn length_stats_to_dto(stats: &ColumnLengthStats) -> ColumnLengthStatsDto {
    ColumnLengthStatsDto {
        total_tokens: stats.total_tokens,
        n_scored_docs: stats.n_scored_docs,
    }
}

fn length_stats_from_dto(dto: ColumnLengthStatsDto) -> ColumnLengthStats {
    ColumnLengthStats {
        total_tokens: dto.total_tokens,
        n_scored_docs: dto.n_scored_docs,
    }
}

/// A part's full-text facts as they lie in its rollups object
/// ([`super::rollups`]): the two maps the list carries inline, one JSON
/// value. The same facts encode to the same bytes.
pub(super) fn encode_text_facts(
    summaries: &BTreeMap<FieldId, FtsSummaryAgg>,
    length_totals: Option<&BTreeMap<FieldId, ColumnLengthStats>>,
) -> Result<Vec<u8>, serde_json::Error> {
    serde_json::to_vec(&TextFactsDto {
        fts_summary_agg: fts_summaries_to_dto(summaries),
        fts_length_totals: length_totals.map(length_totals_to_dto),
    })
}

/// The reverse of [`encode_text_facts`].
pub(super) fn decode_text_facts(bytes: &[u8]) -> Result<TextFacts, ListParseError> {
    let dto: TextFactsDto = serde_json::from_slice(bytes)?;
    Ok(TextFacts {
        summaries: Arc::new(fts_summaries_from_dto(dto.fts_summary_agg, None)?),
        length_totals: dto
            .fts_length_totals
            .map(|totals| Arc::new(length_totals_from_dto(totals, None))),
    })
}

fn entry_to_dto(e: &ManifestPartEntry) -> Result<ManifestPartEntryDto, ListEncodeError> {
    // Rollups that live in their own object are named, not carried: the
    // object was written with the part, and a handle that could not read
    // it still names it, so the list never loses it.
    let stored = e.rollups.reference();
    // The batch encoder takes the arrays as they are; a bound that is not
    // one row is refused here, as a typed error, before anything is written.
    let carried = if stored.is_some() {
        None
    } else {
        Some(&e.scalar_stats_agg)
    };
    if let Some(rollups) = carried {
        require_single_row_bounds(rollups).map_err(|e| ListEncodeError::ScalarStats {
            field: e.bound,
            source: e.source,
        })?;
    }
    Ok(ManifestPartEntryDto {
        part_id: e.part_id.0.to_string(),
        uri: e.uri.clone(),
        n_superfiles: e.n_superfiles,
        size_bytes_compressed: e.size_bytes_compressed,
        size_bytes_uncompressed: e.size_bytes_uncompressed,
        content_hash: encode_hash(&e.content_hash),
        routing_uri: e.routing.as_ref().map(|r| r.uri.clone()),
        routing_content_hash: e.routing.as_ref().map(|r| encode_hash(&r.content_hash)),
        summaries_uri: e.summaries.as_ref().map(|s| s.uri.clone()),
        summaries_content_hash: e.summaries.as_ref().map(|s| encode_hash(&s.content_hash)),
        summaries_size_bytes: e.summaries.as_ref().map(|s| s.size_bytes),
        id_range: (e.id_range.0.to_string(), e.id_range.1.to_string()),
        scalar_stats_agg: BTreeMap::new(),
        scalar_stats_agg_ipc: carried.map(|rollups| encode_b64(&encode_scalar_stats(rollups))),
        rollups_uri: stored.map(|r| r.uri.clone()),
        rollups_content_hash: stored.map(|r| encode_hash(&r.content_hash)),
        rollups_size_bytes: stored.map(|r| r.size_bytes),
        // Full-text facts in the part's rollups object are named with it.
        fts_summary_agg: if e.rollups.holds_text() {
            BTreeMap::new()
        } else {
            fts_summaries_to_dto(&e.fts_summary_agg)
        },
        fts_length_totals: if e.rollups.holds_text() {
            None
        } else {
            e.fts_length_totals.as_deref().map(length_totals_to_dto)
        },
    })
}

fn entry_from_dto(
    d: ManifestPartEntryDto,
    legacy: Option<&LegacyNames>,
) -> Result<ManifestPartEntry, ListParseError> {
    let part_id =
        PartId(Uuid::parse_str(&d.part_id).map_err(|e| ListParseError::BadPartId(e.to_string()))?);
    let content_hash = decode_hash(&d.content_hash)?;
    // A rollups object is named by all three fields or none, and a part
    // that names one carries no rollups inline, in either inline form (the
    // one batch, or the per-bound map of the majors before it). The loader
    // reads the object into the entry; until it has, the part counts as
    // unread and carries no bounds, so nothing prunes on or folds rollups
    // this handle has not seen.
    let carries_inline = d.scalar_stats_agg_ipc.is_some() || !d.scalar_stats_agg.is_empty();
    let rollups = match (
        d.rollups_uri,
        d.rollups_content_hash.as_deref(),
        d.rollups_size_bytes,
    ) {
        (None, None, None) => RollupsAt::Inline,
        (Some(uri), Some(hash), Some(size_bytes)) if !carries_inline => {
            RollupsAt::Unread(RollupsRef {
                uri,
                content_hash: decode_hash(hash)?,
                size_bytes,
            })
        }
        (uri, hash, size) => {
            return Err(ListParseError::BadFieldValue(
                "rollups",
                format!(
                    "uri {}, hash {}, size {}, inline {}: a rollups object is named by all three \
                     or none, and never beside inline rollups",
                    uri.as_deref().unwrap_or("absent"),
                    hash.unwrap_or("absent"),
                    size.map_or("absent".to_string(), |size| size.to_string()),
                    carries_inline
                ),
            ));
        }
    };
    let mut scalar_stats_agg = match d.scalar_stats_agg_ipc.as_deref() {
        Some(encoded) => decode_scalar_stats(&decode_b64(encoded, "scalar_stats_agg_ipc")?, legacy)
            .map_err(|source| ListParseError::ScalarStats {
                field: "scalar_stats_agg_ipc",
                source,
            })?,
        None => HashMap::new(),
    };
    for (k, v) in d.scalar_stats_agg {
        let min = decode_length1_array(&decode_b64(&v.min, "scalar_stats_agg.min")?).map_err(
            |source| ListParseError::ScalarStats {
                field: "scalar_stats_agg.min",
                source,
            },
        )?;
        let max = decode_length1_array(&decode_b64(&v.max, "scalar_stats_agg.max")?).map_err(
            |source| ListParseError::ScalarStats {
                field: "scalar_stats_agg.max",
                source,
            },
        )?;
        let sum = match v.sum.as_deref() {
            None => None,
            Some(s) => Some(
                decode_length1_array(&decode_b64(s, "scalar_stats_agg.sum")?).map_err(
                    |source| ListParseError::ScalarStats {
                        field: "scalar_stats_agg.sum",
                        source,
                    },
                )?,
            ),
        };
        let Some(id) = parse_wire_key(&k, legacy) else {
            continue;
        };
        scalar_stats_agg.insert(
            id,
            ScalarStatsAgg {
                min,
                max,
                null_count: v.null_count,
                sum,
                hll: v
                    .hll
                    .as_deref()
                    .map(|s| decode_b64(s, "scalar_stats_agg.hll"))
                    .transpose()?,
                value_counts: v
                    .value_counts
                    .as_deref()
                    .map(|encoded| {
                        decode_value_counts(&decode_b64(encoded, "scalar_stats_agg.value_counts")?)
                            .map_err(|source| ListParseError::ScalarStats {
                                field: "scalar_stats_agg.value_counts",
                                source,
                            })
                    })
                    .transpose()?,
            },
        );
    }
    Ok(ManifestPartEntry {
        part_id,
        uri: d.uri,
        n_superfiles: d.n_superfiles,
        size_bytes_compressed: d.size_bytes_compressed,
        size_bytes_uncompressed: d.size_bytes_uncompressed,
        content_hash,
        // Require both halves, mirroring the slow-state routing ref: a
        // part carrying only one is treated as having no sibling.
        routing: match (d.routing_uri, d.routing_content_hash.as_deref()) {
            (Some(uri), Some(hash)) => Some(RoutingRef {
                uri,
                content_hash: decode_hash(hash)?,
            }),
            _ => None,
        },
        // The three fields are written together; a part carrying some of
        // them is a list something has damaged, not a part without a
        // section, and it is refused rather than read as one (which would
        // also drop the section from the keep-set GC sweeps by).
        summaries: match (
            d.summaries_uri,
            d.summaries_content_hash.as_deref(),
            d.summaries_size_bytes,
        ) {
            (Some(uri), Some(hash), Some(size_bytes)) => Some(SummariesRef {
                uri,
                content_hash: decode_hash(hash)?,
                size_bytes,
            }),
            (None, None, None) => None,
            (uri, hash, size) => {
                return Err(ListParseError::BadFieldValue(
                    "summaries",
                    format!(
                        "uri {}, hash {}, size {}: a section is named by all three or none",
                        uri.as_deref().unwrap_or("absent"),
                        hash.unwrap_or("absent"),
                        size.map_or("absent".to_string(), |size| size.to_string())
                    ),
                ));
            }
        },
        rollups,
        id_range: {
            let lo =
                d.id_range.0.parse::<i128>().map_err(|_| {
                    ListParseError::BadFieldValue("id_range[0]", d.id_range.0.clone())
                })?;
            let hi =
                d.id_range.1.parse::<i128>().map_err(|_| {
                    ListParseError::BadFieldValue("id_range[1]", d.id_range.1.clone())
                })?;
            (lo, hi)
        },
        scalar_stats_agg: Arc::new(scalar_stats_agg),
        fts_summary_agg: Arc::new(fts_summaries_from_dto(d.fts_summary_agg, legacy)?),
        fts_length_totals: d
            .fts_length_totals
            .map(|totals| Arc::new(length_totals_from_dto(totals, legacy))),
    })
}

fn strategy_to_dto(s: &PartitionStrategy) -> PartitionStrategyDto {
    match s {
        PartitionStrategy::TimeRange {
            column,
            granularity_secs,
        } => PartitionStrategyDto::TimeRange {
            column: column.clone(),
            granularity_secs: *granularity_secs,
        },
        PartitionStrategy::Hash { column, n_buckets } => PartitionStrategyDto::Hash {
            column: column.clone(),
            n_buckets: *n_buckets,
        },
        PartitionStrategy::ColumnRange { column, boundaries } => {
            PartitionStrategyDto::ColumnRange {
                column: column.clone(),
                boundaries: boundaries.iter().map(|b| encode_b64(b)).collect(),
            }
        }
        PartitionStrategy::VectorCell {
            column,
            clusters,
            routing,
        } => {
            let enc = encode_cluster_centroids(clusters);
            PartitionStrategyDto::VectorCell {
                column: column.clone(),
                clusters_b64: encode_b64(&enc),
                routing: Some(CellRoutingParamsDto::from(*routing)),
            }
        }
        PartitionStrategy::IngestionTime { granularity_secs } => {
            PartitionStrategyDto::IngestionTime {
                granularity_secs: *granularity_secs,
            }
        }
    }
}

fn strategy_from_dto(d: PartitionStrategyDto) -> Result<PartitionStrategy, ListParseError> {
    Ok(match d {
        PartitionStrategyDto::TimeRange {
            column,
            granularity_secs,
        } => PartitionStrategy::TimeRange {
            column,
            granularity_secs,
        },
        PartitionStrategyDto::Hash { column, n_buckets } => {
            PartitionStrategy::Hash { column, n_buckets }
        }
        PartitionStrategyDto::ColumnRange { column, boundaries } => {
            let mut bs = Vec::with_capacity(boundaries.len());
            for b in boundaries {
                bs.push(decode_b64(&b, "partition_strategy.boundaries")?);
            }
            PartitionStrategy::ColumnRange {
                column,
                boundaries: bs,
            }
        }
        PartitionStrategyDto::VectorCell {
            column,
            clusters_b64,
            routing,
        } => {
            let bytes = decode_b64(&clusters_b64, "partition_strategy.clusters")?;
            let clusters = decode_cluster_centroids(&bytes).map_err(|e| {
                ListParseError::BadFieldValue("partition_strategy.clusters", e.to_string())
            })?;
            PartitionStrategy::VectorCell {
                column,
                clusters,
                routing: routing.map(CellRoutingParams::from).unwrap_or_default(),
            }
        }
        PartitionStrategyDto::IngestionTime { granularity_secs } => {
            PartitionStrategy::IngestionTime { granularity_secs }
        }
    })
}

fn list_to_dto(l: &Manifest) -> Result<ManifestDto, ListEncodeError> {
    let parts = l
        .parts
        .iter()
        .map(entry_to_dto)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ManifestDto {
        // Stamped at the one wire exit, whatever the decoded list carried, so
        // no construction site can write id-keyed aggregates under the older
        // name-keyed major. A maintenance publish (term index, schema stamp)
        // clones a decoded list and edits it in place; carrying its version
        // forward would label new content with the old major, and the next
        // decode would resolve id keys as column names and silently drop
        // every aggregate. Mirrors `part::encode_with_mode`.
        format_version: if l.idempotency.needs_fences_major() {
            FORMAT_VERSION_FENCES
        } else if l.idempotency.holds_tokens() {
            FORMAT_VERSION_TOKENS
        } else {
            FORMAT_VERSION
        }
        .to_owned(),
        manifest_id: l.manifest_id,
        options_hash: encode_hash(&l.options_hash),
        schema: l.schema.as_ref().map_or(Value::Null, |s| s.to_json()),
        id_column: l.id_column.clone(),
        commit_token: Some(l.commit_token.to_string()),
        parent_manifest_id: l.parent_manifest_id,
        partition_strategy: strategy_to_dto(&l.partition_strategy),
        vector_index_storage_prefix: l.vector_index_storage_prefix.clone(),
        companions: l.companions.clone(),
        global_vector_index: l
            .global_vector_index
            .as_ref()
            .map(|g| GlobalVectorIndexDto {
                column: g.column.clone(),
                grid_b64: encode_b64(&encode_cluster_centroids(&g.grid)),
                user_grid_b64: g
                    .user_grid
                    .as_ref()
                    .map(|grid| encode_b64(&encode_cluster_centroids(grid))),
            }),
        drained_ranges: l.drained_ranges.intervals().to_vec(),
        deleted_user_ids_inline_b64: l.deleted_user_ids_inline.as_deref().map(encode_b64),
        slow_vector_state_uri: l.slow_vector_state_uri.clone(),
        slow_vector_state_content_hash: l.slow_vector_state_content_hash.as_ref().map(encode_hash),
        slow_vector_state_centroids_uri: l
            .slow_vector_state_centroids
            .as_ref()
            .map(|r| r.uri.clone()),
        slow_vector_state_centroids_content_hash: l
            .slow_vector_state_centroids
            .as_ref()
            .map(|r| encode_hash(&r.content_hash)),
        slow_vector_state_graphs_uri: l.slow_vector_state_graphs.as_ref().map(|r| r.uri.clone()),
        slow_vector_state_graphs_content_hash: l
            .slow_vector_state_graphs
            .as_ref()
            .map(|r| encode_hash(&r.content_hash)),
        slow_vector_state_centroid_graph_uri: l
            .slow_vector_state_centroid_graph
            .as_ref()
            .map(|r| r.uri.clone()),
        slow_vector_state_centroid_graph_content_hash: l
            .slow_vector_state_centroid_graph
            .as_ref()
            .map(|r| encode_hash(&r.content_hash)),
        slow_vector_state_centroid_graph_last_uri: l
            .slow_vector_state_centroid_graph_last
            .as_ref()
            .map(|r| r.uri.clone()),
        slow_vector_state_centroid_graph_last_content_hash: l
            .slow_vector_state_centroid_graph_last
            .as_ref()
            .map(|r| encode_hash(&r.content_hash)),
        term_index_uri: l.term_index.as_ref().map(|r| r.uri.clone()),
        term_index_content_hash: l.term_index.as_ref().map(|r| encode_hash(&r.content_hash)),
        term_index_complete: l.term_index_complete,
        parts,
        tombstone_seqs: l
            .tombstone_seqs
            .iter()
            .map(|(id, seq)| (id.to_string(), *seq))
            .collect(),
        superseded_cells: l
            .superseded_cells
            .iter()
            .map(|(id, cells)| (id.to_string(), cells.iter().copied().collect()))
            .collect(),
        split_checks: l.split_checks.clone(),
        idempotency: l.idempotency.clone(),
    })
}

fn list_from_dto(d: ManifestDto, legacy: &LegacyNames) -> Result<Manifest, ListParseError> {
    check_major(&d.format_version)?;
    // A list from before field ids keys its aggregates by column name.
    let legacy = (d.format_version.split('.').next() == Some(FORMAT_MAJOR_NAMED)).then_some(legacy);
    let options_hash = decode_hash(&d.options_hash)?;
    let schema = match &d.schema {
        Value::Object(_) => Some(Arc::new(
            TableSchema::from_json(&d.schema)
                .map_err(|e| ListParseError::BadFieldValue("schema", e))?,
        )),
        _ => None,
    };
    let commit_token = parse_commit_token(d.commit_token.as_deref())?;
    let mut parts = Vec::with_capacity(d.parts.len());
    for entry in d.parts {
        parts.push(entry_from_dto(entry, legacy)?);
    }
    Ok(Manifest {
        format_version: d.format_version,
        manifest_id: d.manifest_id,
        options_hash,
        schema,
        id_column: d.id_column,
        commit_token,
        parent_manifest_id: d.parent_manifest_id,
        partition_strategy: strategy_from_dto(d.partition_strategy)?,
        vector_index_storage_prefix: d.vector_index_storage_prefix,
        companions: d.companions,
        global_vector_index: d
            .global_vector_index
            .map(|g| -> Result<GlobalVectorIndex, ListParseError> {
                let bytes = decode_b64(&g.grid_b64, "global_vector_index.grid")?;
                let grid = decode_cluster_centroids(&bytes).map_err(|e| {
                    ListParseError::BadFieldValue("global_vector_index.grid", e.to_string())
                })?;
                let user_grid = g
                    .user_grid_b64
                    .as_deref()
                    .map(|b64| -> Result<_, ListParseError> {
                        let bytes = decode_b64(b64, "global_vector_index.user_grid")?;
                        decode_cluster_centroids(&bytes).map_err(|e| {
                            ListParseError::BadFieldValue(
                                "global_vector_index.user_grid",
                                e.to_string(),
                            )
                        })
                    })
                    .transpose()?;
                Ok(GlobalVectorIndex {
                    column: g.column,
                    grid,
                    user_grid,
                })
            })
            .transpose()?,
        drained_ranges: DrainedVersionRanges::from_intervals(d.drained_ranges)?,
        deleted_user_ids_inline: d
            .deleted_user_ids_inline_b64
            .as_deref()
            .map(|b64| decode_b64(b64, "deleted_user_ids_inline"))
            .transpose()?,
        // Atomic pair: unlike the centroids section below (whose contract is
        // fall-back-to-None), the slow-state ref is required where present —
        // a half-written ref is corruption, not an absent section.
        slow_vector_state_uri: match (&d.slow_vector_state_uri, &d.slow_vector_state_content_hash) {
            (Some(_), None) | (None, Some(_)) => {
                return Err(ListParseError::BadFieldValue(
                    "slow_vector_state",
                    "uri and content_hash must be present together".into(),
                ));
            }
            _ => d.slow_vector_state_uri,
        },
        slow_vector_state_content_hash: d
            .slow_vector_state_content_hash
            .as_deref()
            .map(decode_hash)
            .transpose()?,
        // Require both halves: a manifest carrying only one is treated as
        // having no section (consumers fall back to per-superfile reads)
        // rather than failing the whole list decode.
        slow_vector_state_centroids: match (
            d.slow_vector_state_centroids_uri,
            d.slow_vector_state_centroids_content_hash.as_deref(),
        ) {
            (Some(uri), Some(hash)) => Some(RoutingRef {
                uri,
                content_hash: decode_hash(hash)?,
            }),
            _ => None,
        },
        // Same both-halves discipline as the centroid ref above.
        slow_vector_state_graphs: match (
            d.slow_vector_state_graphs_uri,
            d.slow_vector_state_graphs_content_hash.as_deref(),
        ) {
            (Some(uri), Some(hash)) => Some(RoutingRef {
                uri,
                content_hash: decode_hash(hash)?,
            }),
            _ => None,
        },
        // Same both-halves discipline as the refs above.
        slow_vector_state_centroid_graph: match (
            d.slow_vector_state_centroid_graph_uri,
            d.slow_vector_state_centroid_graph_content_hash.as_deref(),
        ) {
            (Some(uri), Some(hash)) => Some(RoutingRef {
                uri,
                content_hash: decode_hash(hash)?,
            }),
            _ => None,
        },
        slow_vector_state_centroid_graph_last: match (
            d.slow_vector_state_centroid_graph_last_uri,
            d.slow_vector_state_centroid_graph_last_content_hash
                .as_deref(),
        ) {
            (Some(uri), Some(hash)) => Some(RoutingRef {
                uri,
                content_hash: decode_hash(hash)?,
            }),
            _ => None,
        },
        term_index: match (d.term_index_uri, d.term_index_content_hash.as_deref()) {
            (Some(uri), Some(hash)) => Some(RoutingRef {
                uri,
                content_hash: decode_hash(hash)?,
            }),
            _ => None,
        },
        term_index_complete: d.term_index_complete,
        parts,
        tombstone_seqs: d
            .tombstone_seqs
            .into_iter()
            .map(|(id, seq)| {
                Uuid::parse_str(&id)
                    .map(|u| (u, seq))
                    .map_err(|_| ListParseError::BadFieldValue("tombstone_seqs", id))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?,
        superseded_cells: d
            .superseded_cells
            .into_iter()
            .map(|(id, cells)| {
                Uuid::parse_str(&id)
                    .map(|u| (u, cells.into_iter().collect::<BTreeSet<u32>>()))
                    .map_err(|_| ListParseError::BadFieldValue("superseded_cells", id))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?,
        split_checks: d.split_checks,
        idempotency: d.idempotency,
    })
}

// ---------- Encode / decode ----------

/// JSON-encode a manifest list, compact. Field order is the declaration
/// order in `ManifestDto` and child types, so equal content encodes to
/// equal bytes.
pub fn encode(list: &Manifest) -> Result<Vec<u8>, ListEncodeError> {
    let dto = list_to_dto(list)?;
    Ok(serde_json::to_vec(&dto)?)
}

/// JSON-decode a manifest list. Verifies major-version
/// compatibility; allows unknown minor versions.
pub fn decode(bytes: &[u8], legacy: &LegacyNames) -> Result<Manifest, ListParseError> {
    let dto: ManifestDto = serde_json::from_slice(bytes)?;
    list_from_dto(dto, legacy)
}

/// The schema document a list carries, and nothing else of the list: the
/// part entries, their aggregates and the rest are skipped over, so a
/// describe of a table with thousands of columns and hundreds of parts
/// pays for the document alone. `None` on a list written before the
/// document was carried; the caller then derives the schema from the
/// creation record, as a full load does.
pub fn decode_schema(bytes: &[u8]) -> Result<Option<Arc<TableSchema>>, ListParseError> {
    #[derive(Deserialize)]
    struct SchemaDto {
        format_version: String,
        #[serde(default)]
        schema: Value,
    }
    let dto: SchemaDto = serde_json::from_slice(bytes)?;
    check_major(&dto.format_version)?;
    match &dto.schema {
        Value::Object(_) => Ok(Some(Arc::new(
            TableSchema::from_json(&dto.schema)
                .map_err(|e| ListParseError::BadFieldValue("schema", e))?,
        ))),
        _ => Ok(None),
    }
}

/// Where a list sits among the lists a table has published: see
/// [`decode_lineage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ListLineage {
    pub(crate) manifest_id: u64,
    pub(crate) parent_manifest_id: Option<u64>,
    pub(crate) commit_token: Uuid,
}

impl ListLineage {
    /// The lineage of a list already decoded.
    pub(crate) fn of(list: &Manifest) -> Self {
        Self {
            manifest_id: list.manifest_id,
            parent_manifest_id: list.parent_manifest_id,
            commit_token: list.commit_token,
        }
    }
}

/// A list's id, the id of the list it was built on, and its commit token,
/// and nothing else of the list: like [`decode_schema`], it skips the part
/// entries rather than building them. The bytes are still the whole list.
pub(crate) fn decode_lineage(bytes: &[u8]) -> Result<ListLineage, ListParseError> {
    #[derive(Deserialize)]
    struct LineageDto {
        format_version: String,
        manifest_id: u64,
        #[serde(default)]
        commit_token: Option<String>,
        #[serde(default)]
        parent_manifest_id: Option<u64>,
    }
    let dto: LineageDto = serde_json::from_slice(bytes)?;
    check_major(&dto.format_version)?;
    Ok(ListLineage {
        manifest_id: dto.manifest_id,
        parent_manifest_id: dto.parent_manifest_id,
        commit_token: parse_commit_token(dto.commit_token.as_deref())?,
    })
}

/// A list's commit token as the wire carries it: nil when absent, on a list
/// written before tokens.
fn parse_commit_token(token: Option<&str>) -> Result<Uuid, ListParseError> {
    match token {
        None => Ok(Uuid::nil()),
        Some(token) => Uuid::parse_str(token)
            .map_err(|e| ListParseError::BadFieldValue("commit_token", e.to_string())),
    }
}

fn check_major(fv: &str) -> Result<(), ListParseError> {
    let supported_major = FORMAT_VERSION
        .split('.')
        .next()
        .expect("constant has a dot");
    let tokens_major = FORMAT_VERSION_TOKENS
        .split('.')
        .next()
        .expect("constant has a dot");
    let fences_major = FORMAT_VERSION_FENCES
        .split('.')
        .next()
        .expect("constant has a dot");
    let got_major = fv.split('.').next().unwrap_or("");
    if got_major != supported_major
        && got_major != tokens_major
        && got_major != fences_major
        && got_major != FORMAT_MAJOR_SECTIONS
        && got_major != FORMAT_MAJOR_INLINE
        && got_major != FORMAT_MAJOR_NAMED
    {
        return Err(ListParseError::IncompatibleMajorVersion {
            got: fv.to_string(),
            supported: FORMAT_VERSION.to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! JSON round-trip tests for `Manifest`.
    //!
    //! Covers: empty / N-entry round-trip; every
    //! `PartitionStrategy` variant; aggregate skip summaries
    //! survive round-trip including the `term_range_union:
    //! None` "field absent in JSON" shape; schema bytes
    //! round-trip via base64 (binary-safe); same logical
    //! content → byte-equal JSON; format_version
    //! major/minor compat; part reuse across versions
    //! decodes to bit-equal entries; top-level JSON keys are
    //! jq-friendly.
    use std::{
        collections::{BTreeMap, HashMap, HashSet},
        slice::from_ref,
        str::from_utf8,
        sync::Arc,
        time::Duration,
    };

    use arrow_array::{
        BinaryArray, BooleanArray, Decimal128Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, LargeStringArray, StringArray, StructArray,
        TimestampMicrosecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Fields};
    use uuid::Uuid;

    use super::{
        super::{
            ClusterCentroids,
            bloom::BloomBuilder,
            encoding::{encode_length1_array, encode_value_counts},
            part::{ContentHash, PartId},
            rollups::rollups_uri,
        },
        *,
    };
    use crate::{
        supertable::{
            idempotency::{IdempotencyToken, MAX_KEY_ENTRIES},
            manifest::term_range::prefix_upper_bound,
            schema::{FieldId, LegacyNames, TableSchema, with_field_id},
        },
        test_helpers::fid,
    };

    /// Rows in each column the value-count tests build.
    const COUNTED_ROWS: usize = 1_000;
    /// Distinct values in those columns, a table well under the budget.
    const COUNTED_DISTINCT: usize = 13;
    /// Decimal precision and scale for the value-count tests.
    const DECIMAL_PRECISION: u8 = 18;
    const DECIMAL_SCALE: i8 = 4;

    /// `ScalarStatsAgg::constant` is what `from_column` gives a column that
    /// holds one value throughout, for every type with statistics, so a
    /// file's statistics read the same whether a column's are kept as a row
    /// or recorded as constant. `constant_value` finds exactly those
    /// columns: one with a second value, or a value beside nulls, is not
    /// constant. A sum the rebuild cannot reproduce (past `i64`) gives no
    /// rebuilt statistics, which keeps such a column's row.
    #[test]
    fn constant_stats_match_those_of_a_constant_column() {
        let columns = |rows: usize| -> Vec<(ArrayRef, ScalarValue)> {
            vec![
                (
                    Arc::new(BooleanArray::from(vec![false; rows])),
                    ScalarValue::Boolean(Some(false)),
                ),
                (
                    Arc::new(BooleanArray::from(vec![true; rows])),
                    ScalarValue::Boolean(Some(true)),
                ),
                (
                    Arc::new(Int64Array::from(vec![-7_i64; rows])),
                    ScalarValue::Int64(Some(-7)),
                ),
                (
                    Arc::new(Int32Array::from(vec![3_i32; rows])),
                    ScalarValue::Int32(Some(3)),
                ),
                (
                    Arc::new(UInt64Array::from(vec![9_u64; rows])),
                    ScalarValue::UInt64(Some(9)),
                ),
                (
                    Arc::new(StringArray::from(vec!["eu"; rows])),
                    ScalarValue::Utf8(Some("eu".into())),
                ),
                (
                    Arc::new(LargeStringArray::from(vec!["eu"; rows])),
                    ScalarValue::LargeUtf8(Some("eu".into())),
                ),
                (
                    Arc::new(Int64Array::from(vec![None::<i64>; rows])),
                    ScalarValue::Int64(None),
                ),
                (
                    Arc::new(BooleanArray::from(vec![None::<bool>; rows])),
                    ScalarValue::Boolean(None),
                ),
                (
                    Arc::new(StringArray::from(vec![None::<&str>; rows])),
                    ScalarValue::Utf8(None),
                ),
                (
                    Arc::new(Float64Array::from(vec![None::<f64>; rows])),
                    ScalarValue::Float64(None),
                ),
            ]
        };
        for rows in [1usize, 3, COUNTED_ROWS] {
            for (column, value) in columns(rows) {
                let built = ScalarStatsAgg::from_column(&column).expect("stats");
                assert_eq!(
                    built.constant_value(rows as u64),
                    Some(value.clone()),
                    "{value:?} x {rows}"
                );
                assert_eq!(
                    ScalarStatsAgg::constant(&value, rows as u64),
                    Some(built),
                    "{value:?} x {rows}"
                );
            }
        }
        let not_constant: Vec<ArrayRef> = vec![
            Arc::new(BooleanArray::from(vec![Some(false), None])),
            Arc::new(BooleanArray::from(vec![Some(false), Some(true)])),
            Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
            Arc::new(StringArray::from(vec![Some("eu"), None])),
        ];
        for column in not_constant {
            let built = ScalarStatsAgg::from_column(&column).expect("stats");
            assert_eq!(
                built.constant_value(column.len() as u64),
                None,
                "{column:?}"
            );
        }
        // One value whose sum the rebuild cannot hold: no rebuilt statistics.
        assert_eq!(
            ScalarStatsAgg::constant(&ScalarValue::Int64(Some(i64::MAX)), 2),
            None
        );
    }

    /// A low-cardinality value for row `i`: `0..COUNTED_DISTINCT`, shuffled.
    fn low(i: usize) -> i64 {
        (i * 7 % COUNTED_DISTINCT) as i64
    }

    /// Exact value counts built the slow way, one `ScalarValue` per row, and
    /// kept while the table fits the budget: the reference the native-type
    /// counting must match.
    fn counts_per_row(column: &ArrayRef) -> Option<ScalarValueCounts> {
        if !exact_value_counts_type(column.data_type()) {
            return None;
        }
        let mut counts: HashMap<ScalarValue, u64> = HashMap::new();
        for row in (0..column.len()).filter(|&row| column.is_valid(row)) {
            let value = ScalarValue::try_from_array(column, row).ok()?;
            *counts.entry(value).or_default() += 1;
        }
        ScalarValueCounts::from_entries(counts.into_iter().collect())
            .filter(|table| table.value_bytes() <= VALUE_TABLES_BUDGET_BYTES)
    }

    /// The most distinct values of `width` bytes one table holds within the
    /// budget: each entry stores its value and its 8-byte count.
    fn most_distinct(width: usize) -> usize {
        VALUE_TABLES_BUDGET_BYTES / (width + size_of::<u64>())
    }

    /// The most distinct `i64` values one table holds within the budget.
    const MOST_DISTINCT_I64: usize = VALUE_TABLES_BUDGET_BYTES / (2 * size_of::<u64>());

    /// Build a per-column aggregate from a plain `i64` array (no nulls).
    fn agg_i64(vals: Vec<i64>) -> ScalarStatsAgg {
        let arr: ArrayRef = Arc::new(Int64Array::from(vals));
        ScalarStatsAgg::from_column(&arr).expect("i64 is orderable")
    }

    /// Read the single value out of a length-1 `Int64` aggregate array.
    fn i64_at0(arr: &ArrayRef) -> i64 {
        arr.as_any()
            .downcast_ref::<Int64Array>()
            .expect("int64 array")
            .value(0)
    }

    /// A part's rollups travel as one Arrow IPC batch: the per-bound map
    /// is written empty, the batch round-trips every field.
    #[test]
    fn a_part_s_rollups_travel_as_one_batch() {
        let entry = rich_entry(1);
        let dto = entry_to_dto(&entry).expect("encode");
        assert!(dto.scalar_stats_agg.is_empty(), "no per-bound streams");
        assert!(dto.scalar_stats_agg_ipc.is_some(), "one batch");
        let back = entry_from_dto(dto, None).expect("decode");
        assert_eq!(back.scalar_stats_agg, entry.scalar_stats_agg);
    }

    /// A list written before the batch form, one IPC stream per bound,
    /// decodes to the same rollups.
    #[test]
    fn rollups_in_the_per_bound_form_still_decode() {
        let entry = rich_entry(2);
        let mut dto = entry_to_dto(&entry).expect("encode");
        dto.scalar_stats_agg_ipc = None;
        for (id, agg) in entry.scalar_stats_agg.iter() {
            let key = wire_key(*id);
            let bound = |array: &ArrayRef| {
                encode_b64(&encode_length1_array(&key, array).expect("a length-one array"))
            };
            dto.scalar_stats_agg.insert(
                key.clone(),
                ScalarStatsAggDto {
                    min: bound(&agg.min),
                    max: bound(&agg.max),
                    null_count: agg.null_count,
                    sum: agg.sum.as_ref().map(bound),
                    hll: agg.hll.as_deref().map(encode_b64),
                    value_counts: agg
                        .value_counts
                        .as_ref()
                        .map(|counts| encode_b64(&encode_value_counts(counts).expect("encode"))),
                },
            );
        }
        let back = entry_from_dto(dto, None).expect("decode");
        assert_eq!(back.scalar_stats_agg, entry.scalar_stats_agg);
    }

    /// `birth_version_range` reads the UInt64 min/max of the birth-version
    /// aggregate; an entry lacking that aggregate has no range.
    #[test]
    fn birth_version_range_reads_uint64_bounds() {
        use arrow_array::UInt64Array;
        let mut entry = rich_entry(1);
        let mut stats = HashMap::new();
        stats.insert(
            FieldId::BIRTH_VERSION,
            ScalarStatsAgg {
                min: Arc::new(UInt64Array::from(vec![10u64])) as ArrayRef,
                max: Arc::new(UInt64Array::from(vec![20u64])) as ArrayRef,
                null_count: None,
                sum: None,
                hll: None,
                value_counts: None,
            },
        );
        entry.scalar_stats_agg = Arc::new(stats);
        assert_eq!(entry.birth_version_range(), Some((10, 20)));

        let mut bare = rich_entry(2);
        bare.scalar_stats_agg = Default::default();
        assert_eq!(bare.birth_version_range(), None);
    }

    #[test]
    fn scalar_agg_from_column_computes_min_max_sum_nullcount() {
        let arr: ArrayRef = Arc::new(Int64Array::from(vec![Some(3), None, Some(7), Some(1)]));
        let agg = ScalarStatsAgg::from_column(&arr).expect("orderable");
        assert_eq!(i64_at0(&agg.min), 1);
        assert_eq!(i64_at0(&agg.max), 7);
        assert_eq!(agg.null_count, Some(1));
        assert_eq!(i64_at0(agg.sum.as_ref().expect("sum")), 11); // 3 + 7 + 1
        assert!(
            agg.hll.is_none(),
            "counted exactly by the value table, so no sketch beside it"
        );
        assert_eq!(
            agg.value_counts
                .as_ref()
                .expect("low-cardinality counts")
                .entries(),
            &[
                (ScalarValue::Int64(Some(1)), 1),
                (ScalarValue::Int64(Some(3)), 1),
                (ScalarValue::Int64(Some(7)), 1),
            ]
        );
    }

    /// Strings are counted by value whatever their length: values that
    /// share their first eight bytes, differ only past them, or differ only
    /// by trailing NUL bytes are told apart, and equal values are folded.
    #[test]
    fn string_value_counts_match_a_plain_count() {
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
        let mut expected: BTreeMap<&str, u64> = Default::default();
        for value in values.iter().flatten() {
            *expected.entry(value).or_default() += 1;
        }
        let expected: Vec<(ScalarValue, u64)> = expected
            .into_iter()
            .map(|(value, count)| (ScalarValue::Utf8(Some(value.to_string())), count))
            .collect();
        let column: ArrayRef = Arc::new(StringArray::from(values.clone()));
        let counts = ScalarStatsAgg::from_column(&column)
            .expect("utf8 stats")
            .value_counts
            .expect("under cap");
        assert_eq!(counts.entries(), expected.as_slice());
        // Split into pieces, the same table.
        let pieces = [column.slice(0, 7), column.slice(7, values.len() - 7)];
        let split =
            ScalarValueCounts::from_pieces(&pieces, VALUE_TABLES_BUDGET_BYTES).expect("under cap");
        assert_eq!(split.entries(), expected.as_slice());
        let large: ArrayRef = Arc::new(LargeStringArray::from(values.clone()));
        let large =
            ScalarValueCounts::from_pieces(&[large], VALUE_TABLES_BUDGET_BYTES).expect("under cap");
        assert_eq!(large.entries().len(), expected.len());
        for ((value, count), (want, want_count)) in large.entries().iter().zip(&expected) {
            assert_eq!(value.to_string(), want.to_string());
            assert_eq!(count, want_count);
        }
    }

    #[test]
    fn scalar_value_counts_are_exact_and_within_the_budget() {
        let repeated: ArrayRef = Arc::new(StringArray::from(vec![
            Some("rust"),
            Some("go"),
            Some("rust"),
            None,
        ]));
        let counts = ScalarStatsAgg::from_column(&repeated)
            .expect("utf8 stats")
            .value_counts
            .expect("under cap");
        assert_eq!(
            counts.entries(),
            &[
                (ScalarValue::Utf8(Some("go".into())), 1),
                (ScalarValue::Utf8(Some("rust".into())), 2),
            ]
        );

        let at_the_budget: ArrayRef =
            Arc::new(Int64Array::from_iter_values(0..MOST_DISTINCT_I64 as i64));
        let at_the_budget = ScalarStatsAgg::from_column(&at_the_budget).expect("int stats");
        let table = at_the_budget
            .value_counts
            .as_ref()
            .expect("a table of exactly the budget is kept");
        assert_eq!(table.entries().len(), MOST_DISTINCT_I64);
        assert_eq!(table.value_bytes(), VALUE_TABLES_BUDGET_BYTES);
        assert!(at_the_budget.hll.is_none(), "counted exactly, so no sketch");

        let high_cardinality: ArrayRef =
            Arc::new(Int64Array::from_iter_values(0..=MOST_DISTINCT_I64 as i64));
        let past_the_budget = ScalarStatsAgg::from_column(&high_cardinality).expect("int stats");
        assert!(
            past_the_budget.value_counts.is_none(),
            "one more distinct value takes the table past the budget"
        );
        assert!(
            past_the_budget.hll.is_some(),
            "and the sketch takes its place"
        );
    }

    #[test]
    fn scalar_agg_from_batch_builds_each_column() {
        let schema = {
            let user = Schema::new(vec![
                Field::new("x", DataType::Int64, true),
                Field::new("y", DataType::Int64, true),
            ]);
            (*TableSchema::from_user_schema(&user).stamp_field_ids(&user, "_id")).clone()
        };
        let batch = RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int64Array::from(vec![3, 7, 1])) as ArrayRef,
                Arc::new(Int64Array::from(vec![20, 5, 9])) as ArrayRef,
            ],
        )
        .expect("batch");
        let table = ScalarStatsAgg::from_batches(&schema, &[&batch]);
        assert_eq!(table.len(), 2);
        assert_eq!(i64_at0(&table[&FieldId(1)].min), 1);
        assert_eq!(i64_at0(&table[&FieldId(1)].max), 7);
        assert_eq!(i64_at0(&table[&FieldId(2)].min), 5);
        assert_eq!(i64_at0(&table[&FieldId(2)].max), 20);
    }

    #[test]
    fn scalar_agg_from_batches_aggregates_across_batches() {
        let schema = {
            let user = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
            (*TableSchema::from_user_schema(&user).stamp_field_ids(&user, "_id")).clone()
        };
        let b1 = RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![Arc::new(Int64Array::from(vec![10, 50])) as ArrayRef],
        )
        .expect("b1");
        let b2 = RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![Arc::new(Int64Array::from(vec![5, 200])) as ArrayRef],
        )
        .expect("b2");
        let table = ScalarStatsAgg::from_batches(&schema, &[&b1, &b2]);
        assert_eq!(i64_at0(&table[&FieldId(1)].min), 5);
        assert_eq!(i64_at0(&table[&FieldId(1)].max), 200);
        assert_eq!(i64_at0(table[&FieldId(1)].sum.as_ref().expect("sum")), 265); // 10+50+5+200

        // Empty input yields an empty table.
        assert!(ScalarStatsAgg::from_batches(&schema, &[]).is_empty());
    }

    #[test]
    fn scalar_agg_merge_keeps_extremes_and_adds_additive() {
        let mut a = agg_i64(vec![10, 50]); // min 10, max 50, sum 60, nulls 0
        let b = agg_i64(vec![5, 30]); // min 5,  max 30, sum 35, nulls 0
        a.merge_with(&b).expect("same type merges");
        assert_eq!(i64_at0(&a.min), 5);
        assert_eq!(i64_at0(&a.max), 50);
        assert_eq!(i64_at0(a.sum.as_ref().expect("sum")), 95); // 60 + 35
        assert_eq!(a.null_count, Some(0));
        assert!(a.hll.is_none(), "both sides are counted exactly");
        assert_eq!(
            a.value_counts
                .as_ref()
                .expect("merged counts")
                .entries()
                .len(),
            4
        );
    }

    /// Two tables whose union passes the budget drop the table, and the
    /// sketch of their values takes its place: the sketch the whole
    /// column would have had, register for register. A table beside a
    /// sketch merges the same way.
    #[test]
    fn scalar_agg_merge_drops_value_counts_past_the_budget() {
        let left: ArrayRef = Arc::new(Int64Array::from_iter_values(
            0..=(MOST_DISTINCT_I64 / 2) as i64,
        ));
        let right: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (MOST_DISTINCT_I64 / 2 + 1) as i64..=MOST_DISTINCT_I64 as i64,
        ));
        let whole: ArrayRef = Arc::new(Int64Array::from_iter_values(0..=MOST_DISTINCT_I64 as i64));
        let want = column_hll(from_ref(&whole)).expect("sketchable");
        let mut merged = ScalarStatsAgg::from_column(&left).expect("left stats");
        let right = ScalarStatsAgg::from_column(&right).expect("right stats");
        assert!(
            merged.hll.is_none() && right.hll.is_none(),
            "both counted exactly"
        );
        merged.merge_with(&right).expect("same type");
        assert!(merged.value_counts.is_none());
        assert_eq!(merged.hll.as_deref(), Some(want.as_bytes()));

        // A table beside a sketch: the sketch of the whole column too.
        let mut sketched = ScalarStatsAgg::from_column(&whole).expect("whole stats");
        assert!(sketched.hll.is_some() && sketched.value_counts.is_none());
        let doubled: ArrayRef = Arc::new(Int64Array::from_iter_values(
            0..=(2 * MOST_DISTINCT_I64) as i64,
        ));
        let want = column_hll(from_ref(&doubled)).expect("sketchable");
        let upper: ArrayRef = Arc::new(Int64Array::from_iter_values(
            (MOST_DISTINCT_I64 + 1) as i64..=(2 * MOST_DISTINCT_I64) as i64,
        ));
        let upper = ScalarStatsAgg::from_column(&upper).expect("upper stats");
        assert!(upper.value_counts.is_some());
        sketched.merge_with(&upper).expect("same type");
        assert_eq!(sketched.hll.as_deref(), Some(want.as_bytes()));
        assert!(sketched.value_counts.is_none());
    }

    /// The table of `left`'s and `right`'s entries together, built the slow
    /// way: every entry hashed into one map, then sorted, and kept while it
    /// fits the budget. The reference [`ScalarValueCounts::merge_from`] must
    /// match.
    fn merged_per_entry(
        left: &ScalarValueCounts,
        right: &ScalarValueCounts,
    ) -> Option<ScalarValueCounts> {
        ScalarValueCounts::from_entries(
            left.entries()
                .iter()
                .chain(right.entries())
                .cloned()
                .collect(),
        )
        .filter(|table| table.value_bytes() <= VALUE_TABLES_BUDGET_BYTES)
    }

    /// Fold `right` into a copy of `left` and check it against
    /// [`merged_per_entry`]: the same table, counts included, when there is
    /// one, and the copy as it was when there is none. `left` itself shares
    /// its entries with the copy, and must be left as it was either way.
    /// Returns the merged table, if any.
    fn assert_merges_like_counting_both(
        left: &ScalarValueCounts,
        right: &ScalarValueCounts,
    ) -> Option<ScalarValueCounts> {
        let before = left.entries().to_vec();
        let want = merged_per_entry(left, right);
        let mut merged = left.clone();
        assert_eq!(merged.merge_from(right), want.is_some());
        match &want {
            Some(want) => assert_eq!(&merged, want),
            None => assert_eq!(&merged, left),
        }
        assert_eq!(left.entries(), &before[..]);
        want
    }

    /// An `Int64` table of `(value, count)` entries.
    fn i64_table(entries: impl IntoIterator<Item = (i64, u64)>) -> ScalarValueCounts {
        ScalarValueCounts::from_entries(
            entries
                .into_iter()
                .map(|(value, count)| (ScalarValue::Int64(Some(value)), count))
                .collect(),
        )
        .expect("a table")
    }

    /// A `Utf8` table of `(value, count)` entries.
    fn utf8_table<'a>(entries: impl IntoIterator<Item = (&'a str, u64)>) -> ScalarValueCounts {
        ScalarValueCounts::from_entries(
            entries
                .into_iter()
                .map(|(value, count)| (ScalarValue::Utf8(Some(value.to_string())), count))
                .collect(),
        )
        .expect("a table")
    }

    /// Two sorted tables merged in one pass make the table their entries
    /// make counted together, counts included: overlapping, disjoint,
    /// interleaved and equal tables of every shape of counted value.
    #[test]
    fn merge_from_matches_counting_both_tables_together() {
        let counted = |range: std::ops::Range<i64>, scale: u64| {
            i64_table(range.map(move |value| (value, value.unsigned_abs() * scale + 1)))
        };
        let pairs = [
            // Overlapping, each side holding values the other does not.
            (counted(0..100, 1), counted(50..150, 3)),
            // Disjoint, either side first.
            (counted(0..10, 1), counted(10..20, 2)),
            (counted(10..20, 2), counted(0..10, 1)),
            // Interleaved, every other value from each side.
            (
                i64_table((0..50).map(|v| (2 * v, 1))),
                i64_table((0..50).map(|v| (2 * v + 1, 2))),
            ),
            // The same values on both sides.
            (counted(-30..30, 1), counted(-30..30, 5)),
            // One side inside the other.
            (counted(0..200, 1), counted(90..110, 7)),
            (counted(90..110, 7), counted(0..200, 1)),
            // A single value against many.
            (i64_table([(i64::MIN, 4)]), counted(-5..5, 1)),
            (counted(-5..5, 1), i64_table([(i64::MAX, 4)])),
        ];
        for (left, right) in &pairs {
            let merged = assert_merges_like_counting_both(left, right).expect("within the budget");
            let total =
                |table: &ScalarValueCounts| table.entries().iter().map(|e| e.1).sum::<u64>();
            assert_eq!(total(&merged), total(left) + total(right));
        }

        // Strings of several lengths, the empty one among them.
        let left = utf8_table([("", 1), ("go", 2), ("rust", 3), ("zig", 1)]);
        let right = utf8_table([("a", 4), ("go", 1), ("python", 2), ("zig", 6)]);
        assert_merges_like_counting_both(&left, &right).expect("within the budget");
        let wide = ScalarValueCounts::from_entries(
            (0..40)
                .map(|i| (ScalarValue::LargeUtf8(Some("x".repeat(i))), i as u64 + 1))
                .collect(),
        )
        .expect("a table");
        let narrow = ScalarValueCounts::from_entries(
            (20..60)
                .map(|i| (ScalarValue::LargeUtf8(Some("x".repeat(i))), 2))
                .collect(),
        )
        .expect("a table");
        assert_merges_like_counting_both(&wide, &narrow).expect("within the budget");

        // Booleans, and decimals of one precision and scale.
        let flags = |entries: &[(bool, u64)]| {
            ScalarValueCounts::from_entries(
                entries
                    .iter()
                    .map(|&(value, count)| (ScalarValue::Boolean(Some(value)), count))
                    .collect(),
            )
            .expect("a table")
        };
        assert_merges_like_counting_both(&flags(&[(true, 3)]), &flags(&[(false, 1), (true, 2)]))
            .expect("within the budget");
        let decimals = |values: std::ops::Range<i128>| {
            ScalarValueCounts::from_entries(
                values
                    .map(|v| {
                        (
                            ScalarValue::Decimal128(
                                Some(v * 125),
                                DECIMAL_PRECISION,
                                DECIMAL_SCALE,
                            ),
                            1,
                        )
                    })
                    .collect(),
            )
            .expect("a table")
        };
        assert_merges_like_counting_both(&decimals(-10..10), &decimals(0..30))
            .expect("within the budget");

        // Pairs of every overlap and size, from a fixed seed.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        for _ in 0..200 {
            let side = |next: &mut dyn FnMut(u64) -> u64| {
                let start = next(400) as i64;
                let len = next(300) as i64 + 1;
                let step = next(3) as i64 + 1;
                i64_table((0..len).map(|i| (start + i * step, next(1_000) + 1)))
            };
            let left = side(&mut next);
            let right = side(&mut next);
            assert_merges_like_counting_both(&left, &right).expect("within the budget");
        }
    }

    /// A merge makes no table where counting both tables' entries together
    /// makes none, and leaves the table it would fold into as it was: past
    /// the budget, across two types, or past a `u64` count. Up to the budget
    /// it makes the table, an empty side adding nothing.
    #[test]
    fn merge_from_refuses_what_counting_both_tables_together_refuses() {
        let below = |end: usize| i64_table((0..end as i64).map(|value| (value, 1)));
        let above = |start: usize| {
            i64_table((start as i64..MOST_DISTINCT_I64 as i64).map(|value| (value, 1)))
        };
        // Exactly the budget between them, overlapping or not, then one past.
        let fits = assert_merges_like_counting_both(&below(5_000), &above(3_000)).expect("fits");
        assert_eq!(fits.value_bytes(), VALUE_TABLES_BUDGET_BYTES);
        assert_merges_like_counting_both(
            &below(MOST_DISTINCT_I64 / 2),
            &above(MOST_DISTINCT_I64 / 2),
        )
        .expect("fits");
        let past = i64_table([(MOST_DISTINCT_I64 as i64, 1)]);
        assert!(assert_merges_like_counting_both(&below(MOST_DISTINCT_I64), &past).is_none());
        assert!(assert_merges_like_counting_both(&past, &below(MOST_DISTINCT_I64)).is_none());
        // Two tables each at the budget pass it together, as does one of
        // them and a single value more.
        let half = i64_table((0..MOST_DISTINCT_I64 as i64).map(|value| (2 * value, 1)));
        let odd = i64_table((0..MOST_DISTINCT_I64 as i64).map(|value| (2 * value + 1, 1)));
        assert!(assert_merges_like_counting_both(&half, &odd).is_none());
        assert!(assert_merges_like_counting_both(&half, &i64_table([(-1, 1)])).is_none());

        // Two types: a table of `Int32` values beside one of `Int64` values.
        let int32 = ScalarValueCounts::from_entries(vec![(ScalarValue::Int32(Some(1)), 1)])
            .expect("a table");
        assert!(assert_merges_like_counting_both(&i64_table([(1, 1)]), &int32).is_none());
        assert!(assert_merges_like_counting_both(&int32, &i64_table([(1, 1)])).is_none());

        // A count past `u64`, and one that just reaches it.
        let full = i64_table([(1, u64::MAX - 1), (2, 1)]);
        assert!(assert_merges_like_counting_both(&full, &i64_table([(1, 2)])).is_none());
        let topped = assert_merges_like_counting_both(&full, &i64_table([(1, 1), (3, 1)]))
            .expect("a count of u64::MAX fits");
        assert_eq!(topped.entries()[0].1, u64::MAX);

        // An empty table adds nothing, and two make no table.
        let some = i64_table([(4, 2), (9, 1)]);
        let empty = ScalarValueCounts::empty();
        assert_eq!(
            assert_merges_like_counting_both(&empty, &some),
            Some(some.clone())
        );
        assert_eq!(
            assert_merges_like_counting_both(&some, &empty),
            Some(some.clone())
        );
        assert!(assert_merges_like_counting_both(&empty, &empty).is_none());
    }

    /// A column's stats folded batch by batch keep the table of the whole
    /// column, counted at once, and drop it at the batch that takes it past
    /// the budget.
    #[test]
    fn scalar_agg_merge_folds_batches_into_the_whole_columns_table() {
        for (rows, distinct) in [
            (10_000, 1_200),
            (20_000, MOST_DISTINCT_I64),
            (20_000, MOST_DISTINCT_I64 + 1),
        ] {
            let whole: ArrayRef = Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|row| (row * 7_919 % distinct) as i64),
            ));
            let mut folded: Option<ScalarStatsAgg> = None;
            for start in (0..rows).step_by(1_337) {
                let batch = whole.slice(start, 1_337.min(rows - start));
                let batch = ScalarStatsAgg::from_column(&batch).expect("batch stats");
                match folded.as_mut() {
                    Some(folded) => folded.merge_with(&batch).expect("same type"),
                    None => folded = Some(batch),
                }
            }
            let folded = folded.expect("rows");
            assert_eq!(
                folded.value_counts,
                counts_per_row(&whole),
                "{distinct} distinct"
            );
            let want_hll = folded
                .value_counts
                .is_none()
                .then(|| column_hll(from_ref(&whole)).expect("sketchable"));
            assert_eq!(
                folded.hll.as_deref(),
                want_hll.as_ref().map(|hll| hll.as_bytes())
            );
        }
    }

    #[test]
    fn scalar_agg_merge_drops_additive_when_one_side_missing() {
        let mut a = agg_i64(vec![1, 2]);
        let mut b = agg_i64(vec![3, 4]);
        // Simulate a contributor that never computed the additive stats.
        b.sum = None;
        b.null_count = None;
        b.hll = None;
        b.value_counts = None;
        a.merge_with(&b).expect("same type merges");
        // min/max still merge (union semantics over the bounds).
        assert_eq!(i64_at0(&a.min), 1);
        assert_eq!(i64_at0(&a.max), 4);
        // Additive stats become unknowable when any contributor lacks them.
        assert!(a.sum.is_none());
        assert!(a.null_count.is_none());
        assert!(a.hll.is_none());
        assert!(a.value_counts.is_none());
    }

    /// The table of `entries`, which must make one.
    fn table_of(entries: Vec<(ScalarValue, u64)>) -> ScalarValueCounts {
        ScalarValueCounts::from_entries(entries).expect("a table")
    }

    #[test]
    fn a_table_counts_asked_values() {
        // Tables of strings, decimals, booleans and integers, asked for fewer values than they hold
        // (each asked value is searched in the table), for more (each table value is searched),
        // and for about as many (both are walked side by side).
        //  - Held values add their rows; absent ones add nothing.
        //  - Values of another type, or counts whose sum passes u64, give no count.
        // This test pins all three ways the in-memory table is searched.
        let s = |v: &str| ScalarValue::Utf8(Some(v.to_string()));
        let strings = table_of(vec![(s("a"), 2), (s("c"), 3), (s("e"), 4)]);
        assert_eq!(strings.rows_holding(&[s("c")]), Some(3));
        assert_eq!(strings.rows_holding(&[s("b"), s("e")]), Some(4));
        assert_eq!(
            strings.rows_holding(&[s("a"), s("b"), s("c"), s("d"), s("e")]),
            Some(9)
        );
        assert_eq!(
            strings.rows_holding(&[s("b"), s("d"), s("f"), s("g")]),
            Some(0)
        );
        let d = |v: i128| ScalarValue::Decimal128(Some(v), 10, 2);
        let decimals = table_of(vec![(d(150), 5), (d(200), 6)]);
        assert_eq!(decimals.rows_holding(&[d(150)]), Some(5));
        assert_eq!(
            decimals.rows_holding(&[d(100), d(150), d(175), d(200)]),
            Some(11)
        );
        let b = |v: bool| ScalarValue::Boolean(Some(v));
        let flags = table_of(vec![(b(true), 7)]);
        assert_eq!(flags.rows_holding(&[b(true)]), Some(7));
        assert_eq!(flags.rows_holding(&[b(false), b(true)]), Some(7));
        assert_eq!(flags.rows_holding(&[b(false)]), Some(0));
        let i = |v: i64| ScalarValue::Int64(Some(v));
        let one = table_of(vec![(i(1), 1)]);
        assert_eq!(one.rows_holding(&[ScalarValue::Int32(Some(1))]), None);
        let full = table_of(vec![(i(1), u64::MAX), (i(2), 1)]);
        assert_eq!(full.rows_holding(&[i(1), i(2)]), None);
        assert_eq!(full.rows_holding(&[i(0), i(1), i(2)]), None);
        let walked = table_of(vec![(i(1), 2), (i(3), 3), (i(5), 4), (i(7), 5)]);
        assert_eq!(walked.rows_holding(&[i(0), i(3), i(5), i(8)]), Some(7));
        assert_eq!(walked.rows_holding(&[i(0), i(2), i(4), i(6)]), Some(0));
        let walked_full = table_of(vec![(i(1), u64::MAX), (i(2), 1), (i(3), 1), (i(4), 1)]);
        assert_eq!(walked_full.rows_holding(&[i(1), i(2), i(3), i(4)]), None);
    }

    /// A side with no non-null values (an all-null batch of the column)
    /// adds nothing to exact value counts, so merging it keeps them.
    #[test]
    fn scalar_agg_merge_keeps_value_counts_across_an_all_null_side() {
        let values: ArrayRef = Arc::new(StringArray::from(vec!["rust", "go", "rust"]));
        let nulls: ArrayRef = Arc::new(StringArray::from(vec![None::<&str>, None]));
        let counted = ScalarStatsAgg::from_column(&values).expect("utf8 stats");
        let all_null = ScalarStatsAgg::from_column(&nulls).expect("utf8 stats");
        assert!(all_null.value_counts.is_none());
        let want = [
            (ScalarValue::Utf8(Some("go".into())), 1),
            (ScalarValue::Utf8(Some("rust".into())), 2),
        ];
        for (mut left, right) in [
            (counted.clone(), all_null.clone()),
            (all_null.clone(), counted.clone()),
        ] {
            left.merge_with(&right).expect("same type merges");
            assert_eq!(
                left.value_counts.expect("counts kept").entries(),
                &want,
                "an all-null side adds nothing"
            );
            assert_eq!(left.null_count, Some(2));
        }
        let mut both = all_null.clone();
        both.merge_with(&all_null).expect("same type merges");
        assert!(both.value_counts.is_none(), "no values on either side");
    }

    #[test]
    fn merge_tables_unions_columns_and_merges_shared() {
        let mut t1: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        t1.insert(fid("a"), agg_i64(vec![10, 50]));

        let mut t2: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        t2.insert(fid("a"), agg_i64(vec![5, 30]));
        t2.insert(fid("b"), agg_i64(vec![100, 200]));

        ScalarStatsAgg::merge(&mut t1, &t2);
        assert_eq!(t1.len(), 2);
        // Shared column "a" is merged per-column (extremes kept).
        assert_eq!(i64_at0(&t1[&fid("a")].min), 5);
        assert_eq!(i64_at0(&t1[&fid("a")].max), 50);
        // Column "b", present only in t2, is inserted.
        assert_eq!(i64_at0(&t1[&fid("b")].min), 100);
        assert_eq!(i64_at0(&t1[&fid("b")].max), 200);
    }

    // ---- from_column: per-type branch coverage ----

    #[test]
    fn scalar_agg_from_column_utf8_has_minmax_and_hll_but_no_sum() {
        // Utf8 is orderable (min/max) and hashable (HLL) but not summable.
        // Past the value-table budget the column is sketched, not counted:
        // every value takes at least 9 bytes and its count 8.
        let values: Vec<String> = (0..=most_distinct(9))
            .map(|i| format!("value{i:04}"))
            .collect();
        let arr: ArrayRef = Arc::new(StringArray::from(values));
        let agg = ScalarStatsAgg::from_column(&arr).expect("utf8 is orderable");
        assert_eq!(agg.min.len(), 1);
        assert_eq!(agg.max.len(), 1);
        assert!(agg.sum.is_none(), "utf8 is not summable");
        assert!(agg.hll.is_some(), "utf8 supports HLL");
        assert!(agg.value_counts.is_none(), "past the budget");
        assert_eq!(agg.null_count, Some(0));
    }

    #[test]
    fn scalar_agg_from_column_null_throughout_has_bounds_and_null_count_only() {
        let arr: ArrayRef = Arc::new(StringArray::from(vec![None::<&str>, None, None]));
        let agg = ScalarStatsAgg::from_column(&arr).expect("utf8 stats");
        assert!(agg.all_null());
        assert_eq!(agg.null_count, Some(3));
        assert!(agg.hll.is_none(), "nothing to sketch");
        assert!(agg.value_counts.is_none(), "nothing to count");
    }

    #[test]
    fn scalar_agg_from_column_under_the_budget_is_counted_not_sketched() {
        let arr: ArrayRef = Arc::new(StringArray::from(vec!["alpha", "delta", "bravo"]));
        let agg = ScalarStatsAgg::from_column(&arr).expect("utf8 is orderable");
        assert_eq!(
            agg.value_counts
                .as_ref()
                .expect("under the budget")
                .entries()
                .len(),
            3
        );
        assert!(agg.hll.is_none(), "the table counts the column exactly");
    }

    /// A superfile keeps its exact tables while they fit its budget: every
    /// table no larger than the sketch, and the larger ones smallest first,
    /// lower column ids first among equals. A table past the budget carries
    /// the sketch of its values, the column's sketch. The same tables are
    /// kept whether the columns are counted in turn, in parallel, or folded
    /// from parts of the rows and fitted after.
    #[test]
    fn a_superfile_keeps_its_exact_tables_within_its_budget() {
        // 200 distinct integers: 3,200 bytes stored, past the sketch.
        const DISTINCT: i64 = 200;
        const TABLE_BYTES: usize = DISTINCT as usize * 16;
        const LARGE: usize = 100;
        const SMALL: usize = 300;
        let user = Schema::new(
            (0..LARGE)
                .map(|c| format!("large{c:03}"))
                .chain((0..SMALL).map(|c| format!("small{c:03}")))
                .map(|name| Field::new(name, DataType::Int64, true))
                .collect::<Vec<_>>(),
        );
        let schema = TableSchema::from_user_schema(&user).stamp_field_ids(&user, "_id");
        // Every value once, as a unique id column in a small commit; the
        // small columns hold 40 values, 640 bytes, under the sketch.
        let column = |c: usize, rows: std::ops::Range<i64>| -> ArrayRef {
            let distinct = if c < LARGE { DISTINCT } else { 40 };
            Arc::new(Int64Array::from_iter_values(
                rows.map(|r| (r % distinct) + 1_000 * c as i64),
            ))
        };
        let batch = |rows: std::ops::Range<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                (0..LARGE + SMALL)
                    .map(|c| column(c, rows.clone()))
                    .collect(),
            )
            .expect("batch")
        };
        let whole = batch(0..DISTINCT);
        let id =
            |name: &str| field_id_of(schema.field_with_name(name).expect("field")).expect("id");

        let fits = VALUE_TABLES_BUDGET_BYTES / TABLE_BYTES;
        assert!(fits < LARGE, "the large tables together pass the budget");
        let stats = ScalarStatsAgg::from_batches(&schema, &[&whole]);
        for c in 0..LARGE {
            let agg = &stats[&id(&format!("large{c:03}"))];
            if c < fits {
                assert_eq!(
                    agg.value_counts
                        .as_ref()
                        .expect("within the budget")
                        .entries()
                        .len(),
                    DISTINCT as usize
                );
                assert!(agg.hll.is_none());
            } else {
                assert!(agg.value_counts.is_none(), "large{c:03} is past the budget");
                let want = column_hll(&[column(c, 0..DISTINCT)]).expect("sketchable");
                assert_eq!(
                    agg.hll.as_deref(),
                    Some(want.as_bytes()),
                    "the sketch of the table's values is the column's"
                );
            }
        }
        for c in 0..SMALL {
            assert!(
                stats[&id(&format!("small{c:03}"))].value_counts.is_some(),
                "a table no larger than the sketch is always kept"
            );
        }

        assert_eq!(ScalarStatsAgg::from_batches_par(&schema, &[&whole]), stats);

        // Folded from halves, as a merge folds its batches, then fitted.
        let mut folded = ScalarStatsAgg::from_batches(&schema, &[&batch(0..DISTINCT / 2)]);
        ScalarStatsAgg::merge(
            &mut folded,
            &ScalarStatsAgg::from_batches(&schema, &[&batch(DISTINCT / 2..DISTINCT)]),
        );
        ScalarStatsAgg::fit_value_tables(&mut folded);
        assert_eq!(folded, stats);

        // One column alone keeps its table: its values all differ, as a
        // small commit's ids do.
        let alone = ScalarStatsAgg::from_column(&column(0, 0..DISTINCT)).expect("int stats");
        assert!(alone.value_counts.is_some());
        assert!(alone.hll.is_none());
    }

    /// The tables a budget keeps of `admitted`, admitted in that order, with
    /// `column`'s table of `bytes` admitted after them.
    fn keeps_after(admitted: &[(usize, FieldId)], (bytes, column): (usize, FieldId)) -> bool {
        let mut budget = ValueTableBudget::default();
        let mut dropped = HashSet::new();
        for &(bytes, id) in admitted.iter().chain([&(bytes, column)]) {
            budget.admit(id, bytes, |id| {
                dropped.insert(id);
            });
        }
        !dropped.contains(&column)
    }

    /// A column's table is kept exactly when it takes no more than the
    /// bytes the budget says it can still keep, so a build that stops
    /// counting a column there drops no table the budget would keep. A
    /// table past them stays dropped whatever is admitted after it.
    #[test]
    fn a_budget_keeps_a_table_exactly_up_to_the_bytes_it_can_still_keep() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        for _ in 0..500 {
            // Tables around the sketch's size and up to past the budget,
            // some of equal size, so ties fall to the column id.
            let mut tables: Vec<(usize, FieldId)> = (1..=next(30) as u32 + 2)
                .map(|id| {
                    let bytes = match next(4) {
                        0 => HLL_REGISTERS - 64 + next(128) as usize,
                        1 => 16_000 + 16 * next(3) as usize,
                        2 => HLL_REGISTERS + next(VALUE_TABLES_BUDGET_BYTES as u64 / 2) as usize,
                        _ => VALUE_TABLES_BUDGET_BYTES - 64 + next(128) as usize,
                    };
                    (bytes, FieldId(id))
                })
                .collect();
            for at in (1..tables.len()).rev() {
                tables.swap(at, next(at as u64 + 1) as usize);
            }
            let column = tables.pop().expect("at least two tables").1;
            let (admitted, later) = tables.split_at(next(tables.len() as u64 + 1) as usize);

            let mut budget = ValueTableBudget::default();
            for &(bytes, id) in admitted {
                budget.admit(id, bytes, |_| {});
            }
            let keepable = budget.keepable_bytes(column);
            assert!(keepable >= HLL_REGISTERS);
            assert!(keepable <= VALUE_TABLES_BUDGET_BYTES);
            assert!(keeps_after(admitted, (keepable, column)), "{admitted:?}");
            assert!(
                !keeps_after(admitted, (keepable + 1, column)),
                "{admitted:?}"
            );
            for _ in 0..20 {
                let bytes = next(VALUE_TABLES_BUDGET_BYTES as u64 + 2) as usize;
                assert_eq!(
                    keeps_after(admitted, (bytes, column)),
                    bytes <= keepable,
                    "{bytes} bytes after {admitted:?}"
                );
            }

            // Dropped as it is admitted, the table stays dropped.
            let mut budget = ValueTableBudget::default();
            let mut dropped = HashSet::new();
            for &(bytes, id) in admitted
                .iter()
                .chain([&(keepable + 1, column)])
                .chain(later)
            {
                budget.admit(id, bytes, |id| {
                    dropped.insert(id);
                });
            }
            assert!(dropped.contains(&column), "{admitted:?} then {later:?}");
        }
    }

    /// A superfile's build counts each column only as far as its budget can
    /// still keep the column's table, and keeps the same tables, and the
    /// same sketches in place of the rest, as counting every column whole
    /// and fitting the tables after. Wide tables of columns whose tables
    /// pass the budget together, of integers and of text, some past the
    /// budget alone, split over batches.
    #[test]
    fn a_superfile_build_keeps_the_tables_counting_every_column_whole_keeps() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        const ROWS: i64 = 9_000;
        // The widths the build was slow on, 1,000 to 1,440 values a column,
        // then columns of every size.
        let cycling: Vec<u64> = (0..24).map(|c| 1_000 + (c * 61) % 441).collect();
        let shapes = [cycling]
            .into_iter()
            .chain((0..6).map(|_| {
                (0..next(24) + 8)
                    .map(|_| match next(5) {
                        0 => next(60) + 1,
                        1 => next(1_000) + 60,
                        2 => next(3_000) + 1_000,
                        3 => 8_190 + next(4),
                        _ => 1_000 + next(441),
                    })
                    .collect()
            }))
            .collect::<Vec<Vec<u64>>>();
        for (shape, distinct) in shapes.into_iter().enumerate() {
            let text: Vec<bool> = distinct.iter().map(|_| next(3) == 0).collect();
            let user = Schema::new(
                (0..distinct.len())
                    .map(|c| {
                        let data_type = match text[c] {
                            true => DataType::Utf8,
                            false => DataType::Int64,
                        };
                        Field::new(format!("c{c:03}"), data_type, true)
                    })
                    .collect::<Vec<_>>(),
            );
            let schema = TableSchema::from_user_schema(&user).stamp_field_ids(&user, "_id");
            let batch = |rows: std::ops::Range<i64>| {
                let columns = (0..distinct.len())
                    .map(|c| -> ArrayRef {
                        let values = rows
                            .clone()
                            .map(|row| (row * 7_919 + c as i64) % distinct[c] as i64);
                        match text[c] {
                            true => Arc::new(StringArray::from_iter_values(
                                values.map(|value| format!("v{value}")),
                            )),
                            false => Arc::new(Int64Array::from_iter_values(values)),
                        }
                    })
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch")
            };
            let split = next(ROWS as u64 - 1) as i64 + 1;
            let (first, second) = (batch(0..split), batch(split..ROWS));
            let batches = [&first, &second];

            let mut whole = ScalarStatsAgg::from_batches_unbudgeted(&schema, &batches);
            ScalarStatsAgg::fit_value_tables(&mut whole);
            let built = ScalarStatsAgg::from_batches(&schema, &batches);
            assert_eq!(built, whole, "{distinct:?}");
            assert_eq!(ScalarStatsAgg::from_batches_par(&schema, &batches), whole);
            if shape == 0 {
                let kept = whole
                    .values()
                    .filter(|agg| agg.value_counts.is_some())
                    .count();
                assert!(
                    kept > 0 && kept < distinct.len(),
                    "the budget keeps some of these tables and drops the rest"
                );
            }
        }
    }

    #[test]
    fn scalar_agg_from_column_boolean_has_no_sum_no_hll() {
        // Boolean has min/max but neither a sum nor an HLL sketch.
        let arr: ArrayRef = Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)]));
        let agg = ScalarStatsAgg::from_column(&arr).expect("bool is orderable");
        assert!(agg.sum.is_none(), "bool not summable");
        assert!(agg.hll.is_none(), "bool not in the HLL type set");
        assert_eq!(agg.null_count, Some(1));
    }

    #[test]
    fn scalar_agg_from_column_unorderable_type_is_none() {
        // Binary has no meaningful ordering, so it isn't in `column_min_max`'s
        // supported set → no stats at all. (Temporal types now *are* supported;
        // see `min_max_stats_cover_temporal_columns` in the parent module.)
        let arr: ArrayRef = Arc::new(BinaryArray::from(vec![&b"a"[..], b"b", b"c"]));
        assert!(ScalarStatsAgg::from_column(&arr).is_none());
    }

    // ---- from_batches: skip branches ----

    #[test]
    fn scalar_agg_from_batches_skips_unorderable_column() {
        let schema = Schema::new(vec![Field::new("d", DataType::Binary, true)]);
        let batch = RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![Arc::new(BinaryArray::from(vec![&b"a"[..], b"b"])) as ArrayRef],
        )
        .expect("batch");
        let table = ScalarStatsAgg::from_batches(&schema, &[&batch]);
        assert!(table.is_empty(), "unorderable column yields no entry");
    }

    #[test]
    fn scalar_agg_from_batches_skips_column_on_type_mismatch() {
        // Two batches whose column `x` differs in type: the column is skipped.
        let schema = {
            let user = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
            (*TableSchema::from_user_schema(&user).stamp_field_ids(&user, "_id")).clone()
        };
        let b1 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)])),
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        )
        .expect("b1");
        let b2 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Utf8, true)])),
            vec![Arc::new(StringArray::from(vec!["a"])) as ArrayRef],
        )
        .expect("b2");
        let table = ScalarStatsAgg::from_batches(&schema, &[&b1, &b2]);
        assert!(table.is_empty(), "a type mismatch skips the column");
    }

    #[test]
    fn scalar_agg_from_batches_skips_column_missing_from_a_batch() {
        // The schema names two columns, but the second batch carries only
        // the first. The lookup for column index 1 must skip, not panic via
        // `RecordBatch::column`.
        let schema = {
            let user = Schema::new(vec![
                Field::new("x", DataType::Int64, true),
                Field::new("y", DataType::Int64, true),
            ]);
            (*TableSchema::from_user_schema(&user).stamp_field_ids(&user, "_id")).clone()
        };
        let b1 = RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Int64Array::from(vec![3, 4])) as ArrayRef,
            ],
        )
        .expect("b1");
        let b2 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)])),
            vec![Arc::new(Int64Array::from(vec![5])) as ArrayRef],
        )
        .expect("b2");
        let table = ScalarStatsAgg::from_batches(&schema, &[&b1, &b2]);
        // "x" is in both batches → aggregated; "y" is absent from b2 → skipped.
        assert!(table.contains_key(&FieldId(1)));
        assert!(
            !table.contains_key(&FieldId(2)),
            "a column missing from a batch is skipped, not panicked"
        );
    }

    /// Columns are found by name: batches in another column order, a struct column among them,
    /// give the same stats as the same batches in the table's order, on every build path.
    #[test]
    fn scalar_agg_from_batches_finds_columns_by_name_in_any_order() {
        let inner = Fields::from(vec![Field::new("a", DataType::Int64, true)]);
        let fields = vec![
            Field::new("x", DataType::Int64, true),
            Field::new("y", DataType::Utf8, true),
            Field::new("n", DataType::Struct(inner.clone()), true),
            Field::new("z", DataType::Float64, true),
        ];
        let schema = {
            let user = Schema::new(fields.clone());
            (*TableSchema::from_user_schema(&user).stamp_field_ids(&user, "_id")).clone()
        };
        let columns = |base: i64| -> Vec<ArrayRef> {
            let a: ArrayRef = Arc::new(Int64Array::from(vec![base, base + 1]));
            vec![
                Arc::new(Int64Array::from(vec![base, base * 3])),
                Arc::new(StringArray::from(vec![format!("s{base}"), "t".to_owned()])),
                Arc::new(StructArray::new(inner.clone(), vec![a], None)),
                Arc::new(Float64Array::from(vec![base as f64 / 2.0, 0.5])),
            ]
        };
        let in_order = |base| {
            RecordBatch::try_new(Arc::new(Schema::new(fields.clone())), columns(base))
                .expect("in order")
        };
        let reversed = |base| {
            let (mut f, mut c) = (fields.clone(), columns(base));
            f.reverse();
            c.reverse();
            RecordBatch::try_new(Arc::new(Schema::new(f)), c).expect("reversed")
        };
        let (b1, b2, r2) = (in_order(1), in_order(10), reversed(10));
        let expected = ScalarStatsAgg::from_batches(&schema, &[&b1, &b2]);
        assert!(expected.len() >= 3, "x, y and z have stats: {expected:?}");
        assert_eq!(ScalarStatsAgg::from_batches(&schema, &[&b1, &r2]), expected);
        assert_eq!(
            ScalarStatsAgg::from_batches_unbudgeted(&schema, &[&b1, &r2]),
            ScalarStatsAgg::from_batches_unbudgeted(&schema, &[&b1, &b2])
        );
        assert_eq!(
            ScalarStatsAgg::from_batches_par(&schema, &[&b1, &r2]),
            expected
        );
        // A run of batches of one schema shares one map, as a commit of many appends hands
        // them over: what the build holds does not grow with the appends.
        let many: Vec<RecordBatch> = (0..100).map(in_order).collect();
        let many: Vec<&RecordBatch> = many.iter().collect();
        assert_eq!(BatchColumns::new(&schema, &many).shapes.len(), 1);
        assert_eq!(BatchColumns::new(&schema, &[&b1, &r2, &b2]).shapes.len(), 3);
    }

    // ---- merge: per-field branch coverage ----

    #[test]
    fn scalar_agg_merge_type_mismatch_errors_and_leaves_self_unchanged() {
        let mut a = agg_i64(vec![10, 50]); // Int64 bounds + sum
        let sum_present_before = a.sum.is_some();
        let b = {
            let arr: ArrayRef = Arc::new(StringArray::from(vec!["m", "z"]));
            ScalarStatsAgg::from_column(&arr).expect("utf8")
        };
        // Incompatible min/max types: merge must error rather than silently
        // keep stale bounds (which could cause a false prune).
        assert!(a.merge_with(&b).is_err(), "incompatible types must error");
        // `self` is left fully untouched — no half-merged state.
        assert_eq!(i64_at0(&a.min), 10);
        assert_eq!(i64_at0(&a.max), 50);
        assert_eq!(
            a.sum.is_some(),
            sum_present_before,
            "additive stats untouched on error"
        );
    }

    #[test]
    fn scalar_agg_merge_sum_overflow_drops_sum() {
        let mut a = agg_i64(vec![i64::MAX]); // sum = i64::MAX
        let b = agg_i64(vec![1]); // sum = 1
        a.merge_with(&b).expect("same type merges");
        assert!(a.sum.is_none(), "i64 sum overflow → None");
        // min/max still merge correctly.
        assert_eq!(i64_at0(&a.min), 1);
        assert_eq!(i64_at0(&a.max), i64::MAX);
    }

    #[test]
    fn scalar_agg_merge_invalid_hll_bytes_drops_hll() {
        // Columns past the value-table budget, so both sides carry a sketch.
        let past_the_budget = |from: i64| (from..from + MOST_DISTINCT_I64 as i64 + 1).collect();
        let mut a = agg_i64(past_the_budget(0)); // valid HLL
        let mut b = agg_i64(past_the_budget(1_000));
        assert!(a.hll.is_some() && b.hll.is_some(), "sketched, not counted");
        b.hll = Some(vec![1, 2, 3]); // not a valid sketch
        a.merge_with(&b).expect("same type merges");
        assert!(a.hll.is_none(), "unparseable HLL bytes → None");
    }

    #[test]
    fn scalar_agg_merge_null_count_overflow_drops() {
        let mut a = agg_i64(vec![1]);
        a.null_count = Some(u64::MAX);
        let mut b = agg_i64(vec![2]);
        b.null_count = Some(1);
        a.merge_with(&b).expect("same type merges");
        assert!(a.null_count.is_none(), "null_count overflow → None");
    }

    #[test]
    fn merge_tables_keeps_columns_only_in_self() {
        let mut t1: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        t1.insert(fid("a"), agg_i64(vec![1, 5]));
        t1.insert(fid("c"), agg_i64(vec![7, 9]));
        let mut t2: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        t2.insert(fid("a"), agg_i64(vec![0, 3]));

        ScalarStatsAgg::merge(&mut t1, &t2);
        // "c" exists only in self → untouched.
        assert_eq!(i64_at0(&t1[&fid("c")].min), 7);
        assert_eq!(i64_at0(&t1[&fid("c")].max), 9);
        // "a" merged.
        assert_eq!(i64_at0(&t1[&fid("a")].min), 0);
        assert_eq!(i64_at0(&t1[&fid("a")].max), 5);
    }

    #[test]
    fn merge_tables_drops_shared_column_on_type_mismatch() {
        // Same column name, incompatible Arrow types across the two tables.
        // The column must be dropped (→ "no info", always keep) rather than
        // kept with stale, under-covering bounds.
        let mut t1: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        t1.insert(fid("x"), agg_i64(vec![1, 10]));
        let mut t2: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        let utf8: ArrayRef = Arc::new(StringArray::from(vec!["a", "z"]));
        t2.insert(fid("x"), ScalarStatsAgg::from_column(&utf8).expect("utf8"));

        ScalarStatsAgg::merge(&mut t1, &t2);
        assert!(
            !t1.contains_key(&fid("x")),
            "type-mismatched column is dropped, not kept with stale bounds"
        );
    }

    // ---- PartialEq: every inequality branch ----

    #[test]
    fn scalar_agg_partial_eq_detects_each_field() {
        let base = agg_i64(vec![1, 10]);
        assert_eq!(base, base.clone());

        let mut d = base.clone();
        d.min = Arc::new(Int64Array::from(vec![0])) as ArrayRef;
        assert_ne!(base, d, "min differs");

        let mut d = base.clone();
        d.max = Arc::new(Int64Array::from(vec![999])) as ArrayRef;
        assert_ne!(base, d, "max differs");

        let mut d = base.clone();
        d.null_count = Some(42);
        assert_ne!(base, d, "null_count differs");

        let mut d = base.clone();
        d.sum = None;
        assert_ne!(base, d, "sum Some vs None");

        let mut d = base.clone();
        d.sum = Some(Arc::new(Int64Array::from(vec![123])) as ArrayRef);
        assert_ne!(base, d, "sum Some vs different Some");

        let mut d = base.clone();
        d.hll = Some(vec![9, 9, 9, 9]);
        assert_ne!(base, d, "hll differs");

        // Both sides with sum == None compare equal on that field.
        let mut a = base.clone();
        a.sum = None;
        let mut b = base.clone();
        b.sum = None;
        assert_eq!(a, b, "both sum None → equal");
    }

    // ---- encode / decode error propagation through the list ----

    #[test]
    fn encode_rejects_non_single_row_scalar_agg() {
        // A min array with more than one row violates the length-1 contract;
        // encode must surface ListEncodeError::ScalarStats, not panic.
        let mut list = empty_list();
        let mut entry = rich_entry(1);
        let bad: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        Arc::make_mut(&mut entry.scalar_stats_agg)
            .get_mut(&fid("ts"))
            .expect("ts present")
            .min = bad;
        list.parts = vec![entry];
        let err = encode(&list).expect_err("non-length-1 min must fail encode");
        assert!(
            matches!(
                err,
                ListEncodeError::ScalarStats {
                    field: "scalar_stats_agg.min",
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn decode_surfaces_scalar_stats_error_on_corrupt_rollups() {
        // Encode a valid list, then replace a part's rollup batch with valid
        // base64 of non-IPC bytes; decode must surface a typed error.
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let mut v: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        assert!(v["parts"][0]["scalar_stats_agg_ipc"].is_string());
        let garbage_b64 = BASE64.encode(b"not arrow ipc");
        v["parts"][0]["scalar_stats_agg_ipc"] = serde_json::Value::String(garbage_b64);
        let tampered = serde_json::to_vec(&v).expect("reserialize");
        let err =
            decode(&tampered, &LegacyNames::none()).expect_err("corrupt rollups must fail decode");
        assert!(
            matches!(
                err,
                ListParseError::ScalarStats {
                    field: "scalar_stats_agg_ipc",
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    fn empty_list() -> Manifest {
        Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: FORMAT_VERSION.into(),
            manifest_id: 0,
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
            parts: vec![],
        }
    }

    fn rich_entry(seed: u8) -> ManifestPartEntry {
        // Several columns (inserted out of sorted order) so the JSON
        // round-trip and byte-equality tests actually exercise the
        // HashMap → BTreeMap re-sort that keeps the wire form
        // deterministic for content-addressing.
        let mut scalar = HashMap::new();
        for col in ["ts", "amount", "_id"] {
            scalar.insert(
                fid(col),
                ScalarStatsAgg {
                    min: Arc::new(Int64Array::from(vec![i64::from(seed)])) as ArrayRef,
                    max: Arc::new(Int64Array::from(vec![i64::from(seed) + 1_000])) as ArrayRef,
                    null_count: Some(u64::from(seed)),
                    sum: Some(Arc::new(Int64Array::from(vec![i64::from(seed) * 7])) as ArrayRef),
                    hll: Some(vec![seed; 4]),
                    value_counts: ScalarValueCounts::from_entries(vec![(
                        ScalarValue::Int64(Some(i64::from(seed))),
                        1,
                    )]),
                },
            );
        }

        let mut fts = BTreeMap::new();
        let mut title_bloom = BloomBuilder::with_n_blocks(16);
        title_bloom.insert(format!("title_{seed}").as_bytes());
        fts.insert(
            fid("title"),
            FtsSummaryAgg {
                term_bloom: Some(title_bloom.finish()),
                n_terms_distinct: 1_048_576,
                term_range: Some((b"alpha".to_vec(), b"zulu".to_vec())),
                length_stats: Some(ColumnLengthStats {
                    total_tokens: 1_234_567,
                    n_scored_docs: 9_800,
                }),
                baked_avgdl: None,
            },
        );
        // "body": no bloom info, no range (the all-None / always-keep shape).
        fts.insert(
            fid("body"),
            FtsSummaryAgg {
                term_bloom: None,
                n_terms_distinct: 0,
                term_range: None,
                length_stats: None,
                baked_avgdl: None,
            },
        );

        ManifestPartEntry {
            rollups: Default::default(),
            part_id: PartId(Uuid::from_bytes([seed; 16])),
            uri: format!("manifests/part-{seed:02x}.avro.zst"),
            n_superfiles: 9_847,
            size_bytes_compressed: 10_485_760,
            size_bytes_uncompressed: 26_214_400,
            content_hash: ContentHash([seed; 32]),
            // Alternate present/absent so the round-trip covers both the
            // stamped sibling and the pre-sibling (legacy) shape.
            routing: (seed % 2 == 1).then(|| RoutingRef {
                uri: format!("manifests/part-{seed:02x}-routing.avro.zst"),
                content_hash: ContentHash([seed ^ 0xff; 32]),
            }),
            id_range: (0, 245_678_901),
            scalar_stats_agg: Arc::new(scalar),
            fts_summary_agg: Arc::new(fts),
            fts_length_totals: None,
            summaries: Some(SummariesRef {
                uri: format!("manifest-summaries/summ-{seed:02x}.bin"),
                content_hash: ContentHash([seed; 32]),
                size_bytes: 4_096 * seed as u64,
            }),
        }
    }

    fn rich_list(n_parts: u8) -> Manifest {
        let mut list = empty_list();
        list.manifest_id = 42;
        list.options_hash = ContentHash([0xab; 32]);
        list.schema = Some(Arc::new(TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("amount", DataType::Int64, true),
        ]))));
        list.commit_token = Uuid::from_u128(0xC0FFEE);
        list.partition_strategy = PartitionStrategy::TimeRange {
            column: "ts".into(),
            granularity_secs: 86_400,
        };
        list.parts = (0..n_parts).map(rich_entry).collect();
        list
    }

    fn assert_entries_equal(a: &ManifestPartEntry, b: &ManifestPartEntry) {
        assert_eq!(a.part_id, b.part_id, "part_id");
        assert_eq!(a.uri, b.uri, "uri");
        assert_eq!(a.n_superfiles, b.n_superfiles, "n_superfiles");
        assert_eq!(
            a.size_bytes_compressed, b.size_bytes_compressed,
            "size_bytes_compressed"
        );
        assert_eq!(
            a.size_bytes_uncompressed, b.size_bytes_uncompressed,
            "size_bytes_uncompressed"
        );
        assert_eq!(a.content_hash, b.content_hash, "content_hash");
        assert_eq!(a.routing, b.routing, "routing");
        assert_eq!(a.summaries, b.summaries, "summaries");
        assert_eq!(a.id_range, b.id_range, "id_range");
        assert_eq!(a.scalar_stats_agg, b.scalar_stats_agg, "scalar_stats_agg");
        assert_eq!(a.fts_summary_agg, b.fts_summary_agg, "fts_summary_agg");
    }

    fn assert_lists_equal(a: &Manifest, b: &Manifest) {
        assert_eq!(a.format_version, b.format_version);
        assert_eq!(a.manifest_id, b.manifest_id);
        assert_eq!(a.options_hash, b.options_hash);
        assert_eq!(a.schema, b.schema);
        assert_eq!(a.id_column, b.id_column);
        assert_eq!(a.commit_token, b.commit_token);
        assert_eq!(a.vector_index_storage_prefix, b.vector_index_storage_prefix);
        assert_eq!(a.companions, b.companions);
        assert_eq!(a.partition_strategy, b.partition_strategy);
        assert_eq!(a.parts.len(), b.parts.len());
        for (a_e, b_e) in a.parts.iter().zip(b.parts.iter()) {
            assert_entries_equal(a_e, b_e);
        }
    }

    #[test]
    fn empty_list_roundtrip() {
        let list = empty_list();
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_lists_equal(&decoded, &list);
    }

    /// Version compat: a manifest serialized before the hnsw graph feature has
    /// no `slow_vector_state_graphs_*` fields. The ref is `None`, so the wire
    /// form omits them (skip_serializing_if) — byte-identical to a pre-feature
    /// manifest — and it must decode back to `None`, never a missing-field
    /// error. Older tables then fall back to ivf and rebuild on first drain.
    #[test]
    fn manifest_without_graph_ref_decodes_to_none() {
        let list = empty_list();
        assert!(list.slow_vector_state_graphs.is_none());
        let bytes = encode(&list).expect("encode");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        assert!(
            json.get("slow_vector_state_graphs_uri").is_none(),
            "absent graph ref must be omitted from the wire form (pre-feature shape)"
        );
        let decoded =
            decode(&bytes, &LegacyNames::none()).expect("pre-feature manifest must decode");
        assert!(decoded.slow_vector_state_graphs.is_none());
    }

    #[test]
    fn rich_list_roundtrip_multiple_parts() {
        let list = rich_list(5);
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_lists_equal(&decoded, &list);
    }

    #[test]
    fn centroid_graph_last_roundtrip() {
        let mut list = empty_list();
        list.slow_vector_state_centroid_graph_last = Some(RoutingRef {
            uri: "slow-vector-state/state-head.bin".into(),
            content_hash: ContentHash([7; 32]),
        });
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(
            decoded.slow_vector_state_centroid_graph_last,
            list.slow_vector_state_centroid_graph_last
        );
    }

    #[test]
    fn tombstone_seqs_roundtrip() {
        let mut list = empty_list();
        list.tombstone_seqs.insert(Uuid::from_u128(0x42), 7);
        list.tombstone_seqs.insert(Uuid::from_u128(0x43), 9);
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.tombstone_seqs, list.tombstone_seqs);
    }

    #[test]
    fn superseded_cells_roundtrip() {
        let mut list = empty_list();
        list.superseded_cells
            .insert(Uuid::from_u128(0x42), [3u32, 7].into_iter().collect());
        list.superseded_cells
            .insert(Uuid::from_u128(0x43), [1u32].into_iter().collect());
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.superseded_cells, list.superseded_cells);
    }

    #[test]
    fn split_checks_roundtrip() {
        let mut list = empty_list();
        list.split_checks.insert(
            3,
            CellSplitCheck {
                fingerprint: 0xABCD_1234_5678_9F01,
                version: 2,
            },
        );
        list.split_checks.insert(
            7,
            CellSplitCheck {
                fingerprint: 1,
                version: 1,
            },
        );
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.split_checks, list.split_checks);
    }

    #[test]
    fn split_checks_absent_decodes_empty() {
        // A manifest written before the field existed carries no `split_checks`
        // key; `#[serde(default)]` must decode it to an empty memo, not fail.
        let list = empty_list();
        let mut value: serde_json::Value =
            serde_json::from_slice(&encode(&list).expect("encode")).expect("parse");
        value
            .as_object_mut()
            .expect("object")
            .remove("split_checks");
        let bytes = serde_json::to_vec(&value).expect("reserialize");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode legacy manifest");
        assert!(decoded.split_checks.is_empty());
    }

    #[test]
    fn partition_strategy_time_range_roundtrip() {
        let mut list = empty_list();
        list.partition_strategy = PartitionStrategy::TimeRange {
            column: "event_ts".into(),
            granularity_secs: 3600,
        };
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.partition_strategy, list.partition_strategy);
    }

    #[test]
    fn partition_strategy_hash_roundtrip() {
        let mut list = empty_list();
        list.partition_strategy = PartitionStrategy::Hash {
            column: "user_id".into(),
            n_buckets: 1024,
        };
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.partition_strategy, list.partition_strategy);
    }

    /// An explicitly-persisted `slack = 0.0` must survive the round-trip:
    /// the DTO once used zero as its "field absent" sentinel, so reopening
    /// a manifest silently widened the probe threshold back to the default
    /// slack — a routing behavior change on tables that intentionally
    /// persist no near-tie widening. Absent stays default.
    #[test]
    fn cell_routing_params_zero_slack_roundtrip() {
        let mut list = empty_list();
        list.partition_strategy = PartitionStrategy::VectorCell {
            column: "emb".into(),
            clusters: ClusterCentroids::from_fp32(1, 4, &[0.5, 0.5, 0.5, 0.5], vec![1]),
            routing: CellRoutingParams {
                slack: 0.0,
                ..CellRoutingParams::default()
            },
        };
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        let PartitionStrategy::VectorCell { routing, .. } = &decoded.partition_strategy else {
            panic!("VectorCell strategy must survive the round-trip");
        };
        assert_eq!(
            routing.slack, 0.0,
            "explicit zero slack must not decode back to the default"
        );
        // A JSON body without the field still lands on the default.
        let s = from_utf8(&bytes).expect("utf8");
        let stripped = s.replace("\"slack\":0.0,", "");
        assert_ne!(stripped, s, "fixture must actually strip the field");
        let legacy =
            decode(stripped.as_bytes(), &LegacyNames::none()).expect("decode without slack");
        let PartitionStrategy::VectorCell { routing, .. } = &legacy.partition_strategy else {
            panic!("VectorCell strategy must survive the stripped decode");
        };
        assert_eq!(
            routing.slack,
            CellRoutingParams::default().slack,
            "absent slack keeps the default"
        );
    }

    /// The probe-width law round-trips through the list encoding, and a
    /// JSON body without the field (pre-law manifests) decodes to no law.
    #[test]
    fn cell_routing_width_law_roundtrip_and_legacy_default() {
        let mut list = empty_list();
        list.partition_strategy = PartitionStrategy::VectorCell {
            column: "emb".into(),
            clusters: ClusterCentroids::from_fp32(1, 4, &[0.5, 0.5, 0.5, 0.5], vec![1]),
            routing: CellRoutingParams {
                width_for_k: [1, 2, 30, 48],
                fine_for_k: [1, 3, 6, 9],
                rerank_for_k: [2, 20, 200, 2000],
                fanout_for_k: [1, 6, 180, 432],
                ..CellRoutingParams::default()
            },
        };
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        let PartitionStrategy::VectorCell { routing, .. } = &decoded.partition_strategy else {
            panic!("VectorCell strategy must survive the round-trip");
        };
        assert_eq!(routing.width_for_k, [1, 2, 30, 48]);
        assert_eq!(routing.fine_for_k, [1, 3, 6, 9]);
        assert_eq!(routing.rerank_for_k, [2, 20, 200, 2000]);
        assert_eq!(routing.fanout_for_k, [1, 6, 180, 432]);

        // Strip the whole `"width_for_k": [...]` member, structurally: from
        // the comma preceding the key through the closing bracket.
        let mut stripped = from_utf8(&bytes).expect("utf8").to_string();
        for field in [
            "\"width_for_k\"",
            "\"fine_for_k\"",
            "\"rerank_for_k\"",
            "\"fanout_for_k\"",
        ] {
            let key = stripped.find(field).expect("field present in encoding");
            let comma = stripped[..key].rfind(',').expect("preceding member comma");
            let close = key + stripped[key..].find(']').expect("array close") + 1;
            stripped = format!("{}{}", &stripped[..comma], &stripped[close..]);
        }
        let legacy =
            decode(stripped.as_bytes(), &LegacyNames::none()).expect("decode without either law");
        let PartitionStrategy::VectorCell { routing, .. } = &legacy.partition_strategy else {
            panic!("VectorCell strategy must survive the stripped decode");
        };
        assert_eq!(
            routing.width_for_k,
            [0; WIDTH_LAW_KS.len()],
            "absent law decodes to all-zero (no law)"
        );
        assert_eq!(
            routing.fine_for_k,
            [0; WIDTH_LAW_KS.len()],
            "absent fine law decodes to all-zero (no law)"
        );
        assert_eq!(
            routing.rerank_for_k,
            [0; WIDTH_LAW_KS.len()],
            "absent rerank law decodes to all-zero (no law)"
        );
        assert_eq!(
            routing.fanout_for_k,
            [0; WIDTH_LAW_KS.len()],
            "absent fanout law decodes to all-zero (falls back to the constant)"
        );
        assert_eq!(routing.width_for_k_at(100), None, "no law resolves None");
        assert_eq!(
            routing.fine_for_k_at(100),
            None,
            "no fine law resolves None"
        );
        assert_eq!(
            routing.rerank_for_k_at(100),
            None,
            "no rerank law resolves None"
        );
        assert_eq!(
            routing.fanout_for_k_at(100),
            None,
            "no fanout law resolves None (reader falls back to the constant)"
        );
    }

    #[test]
    fn cell_routing_last_recal_rows_roundtrip_and_legacy_default() {
        let mut list = empty_list();
        list.partition_strategy = PartitionStrategy::VectorCell {
            column: "emb".into(),
            clusters: ClusterCentroids::from_fp32(1, 4, &[0.5, 0.5, 0.5, 0.5], vec![1]),
            routing: CellRoutingParams {
                last_recal_rows: 12_345_678,
                ..CellRoutingParams::default()
            },
        };
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        let PartitionStrategy::VectorCell { routing, .. } = &decoded.partition_strategy else {
            panic!("VectorCell strategy must survive the round-trip");
        };
        assert_eq!(
            routing.last_recal_rows, 12_345_678,
            "the recalibration watermark round-trips"
        );

        // An older manifest without the field: strip it and confirm it
        // decodes to zero.
        let mut stripped = from_utf8(&bytes).expect("utf8").to_string();
        let key = stripped
            .find("\"last_recal_rows\"")
            .expect("field present in encoding");
        let comma = stripped[..key].rfind(',').expect("preceding member comma");
        let end = key + stripped[key..].find([',', '}']).expect("member end");
        stripped = format!("{}{}", &stripped[..comma], &stripped[end..]);
        let legacy =
            decode(stripped.as_bytes(), &LegacyNames::none()).expect("decode without the field");
        let PartitionStrategy::VectorCell { routing, .. } = &legacy.partition_strategy else {
            panic!("VectorCell strategy must survive the stripped decode");
        };
        assert_eq!(
            routing.last_recal_rows, 0,
            "absent watermark decodes to zero (grown-from-zero: recalibrate once)"
        );
    }

    /// Width-law resolution: log-interpolation between calibrated points,
    /// clamping outside the calibrated range, skipping zero entries, and
    /// `None` for an absent law.
    #[test]
    fn width_for_k_at_interpolates_clamps_and_skips_zeros() {
        let law = |w: [u32; WIDTH_LAW_KS.len()]| CellRoutingParams {
            width_for_k: w,
            ..CellRoutingParams::default()
        };
        // Calibrated at all four points: k = 1, 10, 100, 1000.
        let full = law([1, 2, 30, 48]);
        assert_eq!(full.width_for_k_at(1), Some(1));
        assert_eq!(full.width_for_k_at(10), Some(2));
        assert_eq!(full.width_for_k_at(100), Some(30));
        assert_eq!(full.width_for_k_at(1000), Some(48));
        // Clamped outside the calibrated range (k=0 treated as 1).
        assert_eq!(full.width_for_k_at(0), Some(1));
        assert_eq!(full.width_for_k_at(100_000), Some(48));
        // Interpolated between points, rounded up (under-probing costs
        // recall): halfway in log-k between 10 and 100.
        let mid = full.width_for_k_at(32).expect("interpolated");
        assert!(
            (2..=30).contains(&mid) && mid > 2,
            "k=32 interpolates strictly between the k=10 and k=100 widths, got {mid}"
        );
        // Zero (uncalibrated) points are skipped: with only the k=100
        // point calibrated, every k clamps to it.
        let single = law([0, 0, 30, 0]);
        assert_eq!(single.width_for_k_at(1), Some(30));
        assert_eq!(single.width_for_k_at(100), Some(30));
        assert_eq!(single.width_for_k_at(5000), Some(30));
        // All-zero = no law.
        assert_eq!(law([0; WIDTH_LAW_KS.len()]).width_for_k_at(10), None);
    }

    /// `fine_for_k_at` runs the same shared resolution (`law_at`) over the
    /// depth points: calibrated points resolve exactly, zeros skip, and an
    /// absent law resolves `None`.
    #[test]
    fn fine_for_k_at_delegates_to_shared_resolution() {
        let law = |f: [u32; WIDTH_LAW_KS.len()]| CellRoutingParams {
            fine_for_k: f,
            ..CellRoutingParams::default()
        };
        let full = law([1, 4, 8, 12]);
        assert_eq!(full.fine_for_k_at(1), Some(1));
        assert_eq!(full.fine_for_k_at(10), Some(4));
        assert_eq!(full.fine_for_k_at(1000), Some(12));
        assert_eq!(full.fine_for_k_at(100_000), Some(12), "clamps above range");
        assert_eq!(law([0, 0, 8, 0]).fine_for_k_at(1), Some(8), "zeros skip");
        assert_eq!(law([0; WIDTH_LAW_KS.len()]).fine_for_k_at(10), None);
    }

    /// The read side resolves fanout as
    /// `fanout_for_k_at(k).unwrap_or(global_fine_fanout)`: a stamped law wins,
    /// an unstamped (all-zero) one falls back to the constant.
    #[test]
    fn fanout_for_k_at_resolves_and_falls_back() {
        const CONSTANT: usize = 512;
        let stamped = CellRoutingParams {
            fanout_for_k: [1, 6, 180, 432],
            ..CellRoutingParams::default()
        };
        // Stamped: the per-table value is used, not the constant.
        assert_eq!(stamped.fanout_for_k_at(1), Some(1));
        assert_eq!(stamped.fanout_for_k_at(1000), Some(432));
        assert_eq!(
            stamped.fanout_for_k_at(100).unwrap_or(CONSTANT),
            180,
            "stamp wins over the constant"
        );
        // Unstamped: resolution yields None → the constant.
        let bare = CellRoutingParams::default();
        assert_eq!(bare.fanout_for_k_at(100), None);
        assert_eq!(
            bare.fanout_for_k_at(100).unwrap_or(CONSTANT),
            CONSTANT,
            "no stamp falls back to the constant"
        );

        // A per-k `0` (uncalibrated or "GFC loses") is HONORED at that k — it
        // must NOT interpolate/clamp into a positive value across the gap.
        let partial = CellRoutingParams {
            fanout_for_k: [2, 5, 0, 0],
            ..CellRoutingParams::default()
        };
        assert_eq!(partial.fanout_for_k_at(1), Some(2), "calibrated knot k=1");
        assert_eq!(partial.fanout_for_k_at(10), Some(5), "calibrated knot k=10");
        assert_eq!(
            partial.fanout_for_k_at(100),
            None,
            "a 0 at knot k=100 resolves None, not clamped to k=10's 5"
        );
        assert_eq!(
            partial.fanout_for_k_at(1000),
            None,
            "a 0 at knot k=1000 resolves None, not clamped up"
        );
        assert_eq!(
            partial.fanout_for_k_at(50),
            None,
            "a bracket [k=10:5, k=100:0] with a 0 end resolves None"
        );
        // A leading 0 at the first knot: below/at k=1 resolves None; the
        // bracket to the next knot also has a 0 end.
        let leading_zero = CellRoutingParams {
            fanout_for_k: [0, 5, 30, 48],
            ..CellRoutingParams::default()
        };
        assert_eq!(leading_zero.fanout_for_k_at(1), None, "0 at the first knot");
        assert_eq!(
            leading_zero.fanout_for_k_at(5),
            None,
            "bracket [k=1:0, k=10:5] with a 0 end resolves None"
        );
        assert_eq!(leading_zero.fanout_for_k_at(10), Some(5), "calibrated knot");
        // Fully calibrated: interpolation still works between two nonzero knots.
        let full = CellRoutingParams {
            fanout_for_k: [2, 6, 30, 48],
            ..CellRoutingParams::default()
        };
        assert!(
            matches!(full.fanout_for_k_at(50), Some(v) if (6..=30).contains(&v)),
            "interpolates between calibrated knots"
        );
    }

    /// The repair predicate fires exactly on the cleared-law signature:
    /// a calibrated width past the measuring pool with a zeroed rerank
    /// point — not on healthy laws, not on merely-unsupported points,
    /// and not once the pool provenance covers the width.
    #[test]
    fn rerank_law_lags_pool_matches_the_cleared_signature() {
        // `achievable` mirrors what a 256-cell grid's fresh calibration
        // would pool for these widths (2x widest, grid-capped).
        let mut r = CellRoutingParams::default();
        // Uncalibrated table: no lag at any achievable pool.
        assert!(!r.rerank_law_lags_pool(208));
        // The measured vdbb-main state: widths past the 64 pools, rerank
        // cleared at those knots, and a 208 pool achievable.
        r.width_for_k = [33, 79, 97, 104];
        r.rerank_for_k = [70, 0, 0, 0];
        assert!(r.rerank_law_lags_pool(208));
        // Small grid: nothing better is achievable — the zeros are
        // unsupported, not repairable; never re-fire.
        assert!(!r.rerank_law_lags_pool(64));
        // Repaired MIXED-ORIGIN state: the old k=1 point keeps its
        // narrow pool while fresh points carry the wide one — no lag,
        // even though pools differ per knot (the scalar-provenance
        // design cleared fresh points against the old pool here).
        r.rerank_pool_cells = [64, 208, 208, 208];
        r.rerank_for_k = [70, 900, 2400, 0];
        assert!(
            !r.rerank_law_lags_pool(208),
            "a zero at a knot WITHIN its pool is 'unsupported', not cleared"
        );
        // Width outgrew one knot's recorded pool again AND the geometry
        // affords a bigger one.
        r.width_for_k = [33, 79, 97, 300];
        assert!(r.rerank_law_lags_pool(256));
    }

    /// `rerank_for_k_at` never clamps ABOVE its calibrated range: the law
    /// is an absolute survivor budget, so a `k` past the last calibrated
    /// knot (a zeroed point — the stamped width outgrew the calibration
    /// pool — or simply `k` beyond the knot table) must fall back to the
    /// configured `rerank_mult` (`None`), not be served a budget certified
    /// for a far smaller `k`.
    #[test]
    fn rerank_for_k_at_returns_none_beyond_last_calibrated_knot() {
        let law = |r: [u32; WIDTH_LAW_KS.len()]| CellRoutingParams {
            rerank_for_k: r,
            ..CellRoutingParams::default()
        };
        // Fully calibrated: resolves inside the knot range, clamps LOW
        // (over-provision is safe), and refuses to serve k past the last
        // knot with the k=1000 budget.
        let full = law([40, 320, 2400, 16000]);
        assert_eq!(full.rerank_for_k_at(1), Some(40));
        assert_eq!(full.rerank_for_k_at(0), Some(40), "clamps low end");
        assert_eq!(full.rerank_for_k_at(1000), Some(16000));
        assert_eq!(full.rerank_for_k_at(2000), None, "no clamp past range");
        // High-k point cleared (stamped width outgrew the pool): k at or
        // below the last calibrated knot resolves, anything above falls
        // back to the default budget instead of clamping down to n(100).
        let cleared = law([40, 320, 2400, 0]);
        assert_eq!(cleared.rerank_for_k_at(100), Some(2400));
        assert_eq!(cleared.rerank_for_k_at(101), None);
        assert_eq!(cleared.rerank_for_k_at(1000), None);
        // All-zero = no law.
        assert_eq!(law([0; WIDTH_LAW_KS.len()]).rerank_for_k_at(10), None);
    }

    #[test]
    fn partition_strategy_column_range_roundtrip() {
        let mut list = empty_list();
        list.partition_strategy = PartitionStrategy::ColumnRange {
            column: "category".into(),
            boundaries: vec![
                vec![0x01, 0x02, 0x03],
                vec![0xff, 0xfe, 0xfd, 0xfc],
                vec![0x00, 0x80, 0xff],
            ],
        };
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.partition_strategy, list.partition_strategy);
    }

    #[test]
    fn partition_strategy_vector_cell_roundtrip() {
        use super::super::ClusterCentroids;
        let mut list = empty_list();
        list.partition_strategy = PartitionStrategy::VectorCell {
            column: "emb".into(),
            clusters: ClusterCentroids::from_fp32(
                2,
                4,
                &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                vec![1, 1],
            ),
            routing: CellRoutingParams::default(),
        };
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.partition_strategy, list.partition_strategy);
    }

    #[test]
    fn global_vector_index_roundtrip() {
        use super::super::ClusterCentroids;
        let mut list = empty_list();
        list.global_vector_index = Some(GlobalVectorIndex {
            column: "emb".into(),
            grid: ClusterCentroids::from_fp32(
                2,
                4,
                &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                vec![3, 5],
            ),
            user_grid: None,
        });
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.global_vector_index, list.global_vector_index);
        // With no user grid, the user side falls back to the drain grid.
        let fallback = decoded
            .global_vector_index
            .clone()
            .expect("index present")
            .into_user_grid();
        assert_eq!(
            Some(&fallback),
            list.global_vector_index.as_ref().map(|g| &g.grid)
        );

        // Finer user-side grid rides along and decodes distinct from `grid`.
        let user_grid = ClusterCentroids::from_fp32(1, 4, &[8.0, 9.0, 10.0, 11.0], vec![7]);
        if let Some(g) = list.global_vector_index.as_mut() {
            g.user_grid = Some(user_grid.clone());
        }
        let bytes = encode(&list).expect("encode with user grid");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode with user grid");
        assert_eq!(decoded.global_vector_index, list.global_vector_index);
        assert_eq!(
            *decoded
                .global_vector_index
                .as_ref()
                .expect("index present")
                .user_grid(),
            user_grid
        );
        // Absent by default (back-compat: old manifests without the field).
        assert!(empty_list().global_vector_index.is_none());
    }

    #[test]
    fn slow_vector_state_ref_roundtrip() {
        let mut list = empty_list();
        list.slow_vector_state_uri = Some("slow-vector-state/state-abc.bin".into());
        list.slow_vector_state_content_hash = Some(ContentHash([7u8; 32]));
        list.slow_vector_state_centroids = Some(RoutingRef {
            uri: "slow-vector-state/state-def.centroids.bin".into(),
            content_hash: ContentHash([8u8; 32]),
        });
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.slow_vector_state_uri, list.slow_vector_state_uri);
        assert_eq!(
            decoded.slow_vector_state_content_hash,
            list.slow_vector_state_content_hash
        );
        assert_eq!(
            decoded.slow_vector_state_centroids,
            list.slow_vector_state_centroids
        );
        // Absent by default (user tables and old manifests without the field).
        let plain = empty_list();
        let bytes = encode(&plain).expect("encode");
        assert!(
            !from_utf8(&bytes)
                .expect("utf8")
                .contains("slow_vector_state_centroids"),
            "absent section ref must not serialize null fields"
        );
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert!(decoded.slow_vector_state_uri.is_none());
        assert!(decoded.slow_vector_state_content_hash.is_none());
        assert!(decoded.slow_vector_state_centroids.is_none());
    }

    /// A slow-state hash that isn't `blake3:<64hex>` is rejected with
    /// `BadContentHash` (same `decode_hash` used by every other hash field).
    #[test]
    fn slow_vector_state_bad_hash_rejected() {
        let mut list = empty_list();
        list.slow_vector_state_uri = Some("slow-vector-state/state-abc.bin".into());
        list.slow_vector_state_content_hash = Some(ContentHash([9u8; 32]));
        let bytes = encode(&list).expect("encode");
        let s = from_utf8(&bytes).expect("utf8");
        let full = "09".repeat(BLAKE3_DIGEST_BYTES);
        let tampered = s.replacen(&format!("blake3:{full}"), "blake3:xyz", 1);
        assert_ne!(tampered, s, "tamper must change the bytes");
        let err =
            decode(tampered.as_bytes(), &LegacyNames::none()).expect_err("bad slow-state hash");
        assert!(
            matches!(err, ListParseError::BadContentHash(_)),
            "expected BadContentHash, got {err:?}"
        );
    }

    /// A list carrying a key this engine does not know still decodes, and
    /// re-encoding drops the key, so tables written by other engine versions
    /// keep opening.
    #[test]
    fn unknown_keys_are_ignored_on_decode() {
        let bytes = encode(&empty_list()).expect("encode");
        let text = from_utf8(&bytes).expect("utf8");
        let with_unknown = text.replacen('{', r#"{"not_a_manifest_key": "value","#, 1);
        let decoded =
            decode(with_unknown.as_bytes(), &LegacyNames::none()).expect("decode with unknown key");
        assert_eq!(encode(&decoded).expect("re-encode"), bytes);
    }

    #[test]
    fn term_index_ref_round_trips_and_requires_both_halves() {
        let mut list = empty_list();
        list.term_index = Some(RoutingRef {
            uri: "term-index/root-abc.bin".into(),
            content_hash: ContentHash([7u8; 32]),
        });
        list.term_index_complete = true;
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.term_index, list.term_index);
        assert!(
            decoded.term_index_complete,
            "the completeness flag rides along"
        );
        // A manifest without the fields decodes to no reference and an
        // incomplete index (older writers), and writes neither on the wire.
        let empty_bytes = encode(&empty_list()).expect("encode empty");
        let s = from_utf8(&empty_bytes).expect("utf8");
        assert!(
            !s.contains("term_index"),
            "absent ref and false flag must not appear on the wire (older manifests stay byte-identical)"
        );
        let empty = decode(&empty_bytes, &LegacyNames::none()).expect("decode empty");
        assert!(empty.term_index.is_none());
        assert!(!empty.term_index_complete);
        // One half without the other is treated as no ref, like the
        // centroid/graph refs.
        let with_ref = from_utf8(&bytes).expect("utf8");
        let uri_only = with_ref.replacen("term_index_content_hash", "term_index_ignored", 1);
        assert!(
            decode(uri_only.as_bytes(), &LegacyNames::none())
                .expect("decode uri-only")
                .term_index
                .is_none()
        );
    }

    #[test]
    fn drained_version_ranges_merge_and_contains() {
        let mut d = DrainedVersionRanges::default();
        assert!(!d.contains(1));
        // Contiguous inserts merge into one interval.
        d.insert(1);
        d.insert(2);
        d.insert(3);
        assert_eq!(d.intervals(), &[(1, 3)]);
        // A gap stays split.
        d.insert(5);
        assert_eq!(d.intervals(), &[(1, 3), (5, 5)]);
        assert!(d.contains(2) && d.contains(5) && !d.contains(4));
        // Filling the gap merges everything.
        d.insert(4);
        assert_eq!(d.intervals(), &[(1, 5)]);
        // Out-of-order inserts (the parallel-drainer case) coalesce as holes fill.
        d.insert_range(10, 12);
        d.insert(8);
        assert_eq!(d.intervals(), &[(1, 5), (8, 8), (10, 12)]);
        d.insert(9);
        assert_eq!(d.intervals(), &[(1, 5), (8, 12)]);
        // from_intervals normalizes unsorted/overlapping input.
        let d2 = DrainedVersionRanges::from_intervals(vec![(5, 7), (1, 3), (4, 4)])
            .expect("valid intervals");
        assert_eq!(d2.intervals(), &[(1, 7)]);
    }

    #[test]
    fn drained_ranges_prefix_absorbs_vacuous_gaps() {
        // The drain's lo logic: extend the genesis-anchored prefix over
        // commit-versions that have no superfile (deletes, etc.).
        let mut p = DrainedVersionRanges::default();
        assert_eq!(p.prefix_end(), None);
        p.insert_range(0, 3);
        assert_eq!(p.prefix_end(), Some(3));
        // Versions 4..6 are vacuous (no superfiles); next drained superfile is v7.
        // The drain inserts [prefix_end+1 ..= 7] = [4..=7], folding the gap.
        let lo = p.prefix_end().map(|e| e + 1).unwrap_or(0);
        p.insert_range(lo, 7);
        assert_eq!(
            p.intervals(),
            &[(0, 7)],
            "vacuous gap [4..6] must fold into the prefix, not fragment"
        );
        assert_eq!(p.prefix_end(), Some(7));
        // A set not anchored at genesis (e.g. a parallel high-slice) has no prefix.
        assert_eq!(
            DrainedVersionRanges::from_intervals(vec![(5, 7)])
                .expect("valid intervals")
                .prefix_end(),
            None
        );
    }

    #[test]
    fn drained_ranges_roundtrip() {
        let mut list = empty_list();
        list.drained_ranges =
            DrainedVersionRanges::from_intervals(vec![(1, 4), (7, 9)]).expect("valid intervals");
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.drained_ranges, list.drained_ranges);
        assert!(empty_list().drained_ranges.is_empty());
    }

    #[test]
    fn drained_ranges_cover_only_complete_intervals() {
        let ranges =
            DrainedVersionRanges::from_intervals(vec![(1, 4), (7, 9)]).expect("valid intervals");
        assert!(ranges.covers(2, 4));
        assert!(!ranges.covers(3, 7));
        assert!(!ranges.covers(5, 6));
    }

    #[test]
    fn term_range_union_none_is_absent_from_json() {
        // term_range_union is #[serde(skip_serializing_if =
        // "Option::is_none")], so None must produce field
        // absence, not `"term_range_union": null`.
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let s = from_utf8(&bytes).expect("utf8");
        let body_fts = serde_json::from_slice::<serde_json::Value>(&bytes).expect("json");
        let fts_agg = &body_fts["parts"][0]["fts_summary_agg"][wire_key(fid("body"))];
        assert!(
            fts_agg.get("term_range_union").is_none(),
            "term_range_union must be absent in json when None; got body fts_agg = {body_fts:#}"
        );
        let title_agg = &body_fts["parts"][0]["fts_summary_agg"][wire_key(fid("title"))];
        assert!(title_agg.get("term_range_union").is_some());
        assert!(s.contains("\"term_bloom_union\""));
        let _ = decode(&bytes, &LegacyNames::none()).expect("decode still works");
    }

    fn fts_agg(terms: &[&[u8]], n_blocks: usize, range: Option<(&[u8], &[u8])>) -> FtsSummaryAgg {
        let mut b = BloomBuilder::with_n_blocks(n_blocks);
        for t in terms {
            b.insert(t);
        }
        FtsSummaryAgg {
            term_bloom: Some(b.finish()),
            n_terms_distinct: terms.len() as u64,
            term_range: range.map(|(mn, mx)| (mn.to_vec(), mx.to_vec())),
            length_stats: None,
            baked_avgdl: None,
        }
    }

    #[test]
    fn fts_agg_merge_unions_blooms_widens_range_and_takes_max_distinct() {
        let mut a = fts_agg(&[b"alpha"], 16, Some((b"alpha", b"mango")));
        a.n_terms_distinct = 3;
        let b = fts_agg(&[b"omega"], 16, Some((b"beta", b"zulu")));
        // b.n_terms_distinct == 1 (one term)
        a.merge_with(&b);

        let bloom = a.term_bloom.as_ref().expect("union bloom");
        assert!(
            bloom.contains(b"alpha"),
            "term from self survives the union"
        );
        assert!(bloom.contains(b"omega"), "term from other joins the union");
        // Range widened to span both: (min(alpha,beta), max(mango,zulu)).
        assert_eq!(a.term_range, Some((b"alpha".to_vec(), b"zulu".to_vec())));
        assert_eq!(a.n_terms_distinct, 3, "distinct hint takes the larger side");
    }

    /// A contributor without a bloom (a superfile the term index routes for)
    /// makes the merged bloom absent in either order — the prune tier then
    /// keeps the part — while the term range still adopts the known side.
    #[test]
    fn fts_agg_merge_with_an_absent_bloom_is_absent() {
        let mut a = fts_agg(&[b"x"], 16, Some((b"a", b"m")));
        a.merge_with(&FtsSummaryAgg::default());
        assert!(
            a.term_bloom.is_none(),
            "a known bloom plus an unknown one is unknown"
        );
        assert_eq!(a.term_range, Some((b"a".to_vec(), b"m".to_vec())));

        let mut none_side = FtsSummaryAgg::default();
        none_side.merge_with(&fts_agg(&[b"y"], 16, Some((b"n", b"z"))));
        assert!(none_side.term_bloom.is_none(), "in either order");
        assert_eq!(none_side.term_range, Some((b"n".to_vec(), b"z".to_vec())));
    }

    #[test]
    fn fts_agg_merge_bloom_shape_mismatch_folds_and_unions() {
        // Different block counts are reconciled by folding the larger down to
        // the smaller, so the part-level bloom is preserved (not dropped).
        let mut a = fts_agg(&[b"a"], 16, None);
        let b = fts_agg(&[b"b"], 8, None);
        a.merge_with(&b);
        let bloom = a.term_bloom.as_ref().expect("folded union bloom");
        assert_eq!(
            bloom.n_blocks(),
            8,
            "union folds to the smaller block count"
        );
        assert!(bloom.contains(b"a"), "self term survives fold+union");
        assert!(bloom.contains(b"b"), "other term joins fold+union");
    }

    #[test]
    fn merging_summaries_sums_their_length_totals() {
        // These are corpus totals, so the rollup is a plain sum — unlike
        // the bloom and the range, which union.
        let mut a = fts_agg(&[b"alpha"], 16, Some((b"alpha", b"mango")));
        a.length_stats = Some(ColumnLengthStats {
            total_tokens: 100,
            n_scored_docs: 10,
        });
        let mut b = fts_agg(&[b"omega"], 16, Some((b"beta", b"zulu")));
        b.length_stats = Some(ColumnLengthStats {
            total_tokens: 50,
            n_scored_docs: 15,
        });
        a.merge_with(&b);
        let got = a.length_stats.expect("both sides known");
        assert_eq!(got.total_tokens, 150);
        assert_eq!(got.n_scored_docs, 25);
    }

    #[test]
    fn one_summary_without_totals_makes_the_rollup_unknown() {
        // Folding an unknown side in as zero would quietly shrink both
        // the average and the collection size, so unknown on either side
        // means unknown.
        let mut a = fts_agg(&[b"alpha"], 16, Some((b"alpha", b"mango")));
        a.length_stats = Some(ColumnLengthStats {
            total_tokens: 100,
            n_scored_docs: 10,
        });
        let mut unknown = fts_agg(&[b"omega"], 16, Some((b"beta", b"zulu")));
        unknown.length_stats = None;

        let mut known_then_unknown = a.clone();
        known_then_unknown.merge_with(&unknown);
        assert_eq!(known_then_unknown.length_stats, None);

        // And in the other order, so the fold cannot depend on which
        // superfile the manifest happens to list first.
        let mut unknown_then_known = unknown.clone();
        unknown_then_known.merge_with(&a);
        assert_eq!(unknown_then_known.length_stats, None);

        // The bloom and range still merge — only the totals go unknown.
        assert!(known_then_unknown.term_bloom.is_some());
        assert!(known_then_unknown.term_range.is_some());
    }

    #[test]
    fn fts_agg_from_superfile_adapts_per_superfile_shape() {
        let mut b = BloomBuilder::with_n_blocks(16);
        b.insert(b"alpha");
        let agg = FtsSummaryAgg::new_with_params(
            Some(b.finish()),
            7,
            (b"a".to_vec(), b"z".to_vec()),
            ColumnLengthStats::default(),
            None,
        );
        assert!(
            agg.term_bloom
                .as_ref()
                .expect("bloom present")
                .contains(b"alpha")
        );
        assert_eq!(agg.n_terms_distinct, 7u64); // u32 → u64
        assert_eq!(agg.term_range, Some((b"a".to_vec(), b"z".to_vec())));

        // A 0-term column: empty (min, max) → `None` range, but a built bloom
        // is still present.
        let empty = FtsSummaryAgg::new_with_params(
            Some(BloomBuilder::with_n_blocks(16).finish()),
            0,
            (Vec::new(), Vec::new()),
            ColumnLengthStats::default(),
            None,
        );
        assert_eq!(empty.term_range, None);
        assert!(
            empty.term_bloom.is_some(),
            "constructed with Some, kept as given"
        );
    }

    #[test]
    fn fts_agg_may_contain() {
        let mut b = BloomBuilder::with_n_blocks(16);
        b.insert(b"present");
        let agg = FtsSummaryAgg {
            term_bloom: Some(b.finish()),
            n_terms_distinct: 1,
            term_range: None,
            length_stats: None,
            baked_avgdl: None,
        };
        assert!(agg.may_contain(b"present"));
        assert!(!agg.may_contain(b"definitely-absent-term"));
        // No bloom info → conservatively keep.
        assert!(FtsSummaryAgg::default().may_contain(b"anything"));
    }

    #[test]
    fn fts_agg_may_match_prefix() {
        let agg = FtsSummaryAgg {
            term_bloom: None,
            n_terms_distinct: 0,
            term_range: Some((b"bravo".to_vec(), b"mango".to_vec())),
            length_stats: None,
            baked_avgdl: None,
        };
        let may_match = |agg: &FtsSummaryAgg, p: &[u8]| {
            agg.may_match_prefix(p, prefix_upper_bound(p).as_deref())
        };
        assert!(may_match(&agg, b"echo"), "prefix inside [bravo, mango]");
        assert!(!may_match(&agg, b"zulu"), "above max → no overlap");
        assert!(!may_match(&agg, b"alpha"), "below min → no overlap");
        // No range (no term but possibly the empty one) → a non-empty
        // prefix matches nothing → prune.
        assert!(!may_match(&FtsSummaryAgg::default(), b"echo"));
        // An empty prefix matches every term, the empty one included.
        assert!(may_match(&FtsSummaryAgg::default(), b""));
        assert!(may_match(&agg, b""));
    }

    #[test]
    fn same_logical_content_produces_byte_equal_json() {
        // Two lists built from identical inputs must produce
        // bit-identical JSON output.
        let list_a = rich_list(3);
        let list_b = rich_list(3);
        let bytes_a = encode(&list_a).expect("encode a");
        let bytes_b = encode(&list_b).expect("encode b");
        assert_eq!(bytes_a, bytes_b, "byte-equal JSON for byte-equal input");
    }

    /// Rewrite the stamped version in encoded list bytes. `encode` always
    /// stamps the current version, so a test that needs another one patches
    /// the wire bytes rather than the struct.
    fn restamped(list: &Manifest, version: &str) -> Vec<u8> {
        let mut json: Value = serde_json::from_slice(&encode(list).expect("encode")).expect("json");
        assert_eq!(
            json["format_version"], FORMAT_VERSION,
            "encode stamps {FORMAT_VERSION}"
        );
        json["format_version"] = Value::from(version);
        serde_json::to_vec(&json).expect("re-encode")
    }

    #[test]
    fn incompatible_major_version_rejected() {
        let bytes = restamped(&empty_list(), "7.0");
        let err = decode(&bytes, &LegacyNames::none()).expect_err("major 7 must reject");
        assert!(
            matches!(err, ListParseError::IncompatibleMajorVersion { .. }),
            "expected IncompatibleMajorVersion, got {err:?}"
        );
    }

    fn with_tokens(mut list: Manifest) -> Manifest {
        let week = Duration::from_secs(7 * 24 * 60 * 60);
        list.idempotency.record(
            &IdempotencyToken::Key("k").to_owned_token(4),
            3,
            1_000,
            week,
        );
        list.idempotency.record(
            &IdempotencyToken::Sequence { scope: "w", seq: 7 }.to_owned_token(4),
            3,
            1_000,
            week,
        );
        list
    }

    /// A list holding tokens is written at the tokens major, which an engine
    /// that knows only the majors before it refuses rather than rewriting
    /// the list without them; it decodes back with every token.
    #[test]
    fn a_list_holding_tokens_is_written_at_the_tokens_major() {
        let list = with_tokens(empty_list());
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.format_version, FORMAT_VERSION_TOKENS);
        assert_ne!(
            FORMAT_VERSION_TOKENS.split('.').next(),
            FORMAT_VERSION.split('.').next(),
            "the tokens major is one an engine without tokens does not accept"
        );
        assert_eq!(decoded.idempotency, list.idempotency);
        assert!(decoded.idempotency.holds_tokens());
    }

    /// A list holding a fence is written at the fences major, which an engine
    /// that knows only the tokens major refuses rather than rewriting the list
    /// without its fences; it decodes back with every token.
    #[test]
    fn a_list_holding_a_fence_is_written_at_the_fences_major() {
        let mut list = with_tokens(empty_list());
        list.idempotency.record(
            &IdempotencyToken::Fence {
                scope: "shard",
                epoch: 2,
                seq: 0,
            }
            .to_owned_token(0),
            3,
            1_000,
            Duration::from_secs(7 * 24 * 60 * 60),
        );
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.format_version, FORMAT_VERSION_FENCES);
        assert_ne!(
            FORMAT_VERSION_FENCES.split('.').next(),
            FORMAT_VERSION_TOKENS.split('.').next(),
            "the fences major is one an engine without fences does not accept"
        );
        assert_eq!(decoded.idempotency, list.idempotency);
        assert!(decoded.idempotency.holds_fences());
    }

    /// A list whose table has had a mutation planned under a token is written
    /// at the fences major, holding no fence and no token: an engine that
    /// does not know WAL tokens must not open it. The flag decodes back.
    #[test]
    fn a_list_marked_for_mutation_tokens_is_written_at_the_fences_major() {
        let mut list = empty_list();
        list.idempotency.mutation_tokens = true;
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.format_version, FORMAT_VERSION_FENCES);
        assert!(decoded.idempotency.mutation_tokens);
        assert!(!decoded.idempotency.holds_tokens());
    }

    /// A list with no tokens is encoded as it was before tokens existed: the
    /// current major, and no `idempotency` field for any reader to see.
    #[test]
    fn a_list_without_tokens_stays_at_the_current_major_with_no_token_field() {
        let bytes = encode(&empty_list()).expect("encode");
        let text = std::str::from_utf8(&bytes).expect("utf8");
        assert!(!text.contains("idempotency"), "no token field: {text}");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.format_version, FORMAT_VERSION);
        assert!(decoded.idempotency.is_empty());
    }

    /// Once retention empties the map, the list returns to the current major,
    /// keeping only the watermark that lets a status call report `Expired`.
    #[test]
    fn an_emptied_token_map_returns_the_list_to_the_current_major() {
        let mut list = with_tokens(empty_list());
        list.idempotency
            .expire(1_000 + 8 * 24 * 60 * 60 * 1000, MAX_KEY_ENTRIES, 4);
        assert!(!list.idempotency.holds_tokens());
        let decoded =
            decode(&encode(&list).expect("encode"), &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.format_version, FORMAT_VERSION);
        assert_eq!(decoded.idempotency.expired_through_ms, Some(1_000));
    }

    /// A list of a major before tokens decodes to an empty map.
    #[test]
    fn a_list_of_a_major_before_tokens_decodes_to_an_empty_map() {
        for version in ["4.0", "3.0", "1.0"] {
            let decoded =
                decode(&restamped(&empty_list(), version), &LegacyNames::none()).expect("decode");
            assert!(decoded.idempotency.is_empty(), "{version}");
        }
    }

    /// An entry's rollups in the per-column map the majors before the one
    /// batch carried: one length-one IPC stream per bound, keyed by column.
    /// This engine's encoder never writes it, so the tests that need the
    /// shape build it here.
    fn per_bound_rollups(entry: &ManifestPartEntry) -> BTreeMap<String, ScalarStatsAggDto> {
        entry
            .scalar_stats_agg
            .iter()
            .map(|(id, agg)| {
                let key = wire_key(*id);
                let bound = |array: &ArrayRef| {
                    encode_b64(&encode_length1_array(&key, array).expect("a length-one array"))
                };
                let dto = ScalarStatsAggDto {
                    min: bound(&agg.min),
                    max: bound(&agg.max),
                    null_count: agg.null_count,
                    sum: agg.sum.as_ref().map(bound),
                    hll: agg.hll.as_deref().map(encode_b64),
                    value_counts: agg
                        .value_counts
                        .as_ref()
                        .map(|counts| encode_b64(&encode_value_counts(counts).expect("encode"))),
                };
                (key, dto)
            })
            .collect()
    }

    /// A list of the major before summaries sections, in the shape that
    /// major wrote: rollups as one IPC stream per bound in the per-column
    /// map, no batch and no section fields. It decodes to the same rollups
    /// and to parts without sections, whose entries carry their statistics
    /// inline. The shape is built by hand, since this engine's encoder
    /// never writes it.
    #[test]
    fn a_list_of_the_major_before_sections_decodes_from_its_own_shape() {
        let list = rich_list(2);
        let mut dto = list_to_dto(&list).expect("encode");
        dto.format_version = "2.0".into();
        for (part, entry) in dto.parts.iter_mut().zip(&list.parts) {
            part.scalar_stats_agg_ipc = None;
            part.summaries_uri = None;
            part.summaries_content_hash = None;
            part.summaries_size_bytes = None;
            part.scalar_stats_agg = per_bound_rollups(entry);
        }
        let bytes = serde_json::to_vec_pretty(&dto).expect("json");
        let text = from_utf8(&bytes).expect("utf8");
        assert!(
            !text.contains("scalar_stats_agg_ipc") && !text.contains("summaries_"),
            "the shape a major 2 engine wrote: no batch, no section fields"
        );
        let decoded = decode(&bytes, &LegacyNames::none()).expect("major 2 decodes");
        assert_eq!(decoded.format_version, "2.0");
        assert_eq!(decoded.parts.len(), 2);
        for (back, original) in decoded.parts.iter().zip(&list.parts) {
            assert!(back.summaries.is_none(), "no section before major 3");
            assert_eq!(back.scalar_stats_agg, original.scalar_stats_agg);
        }
        assert!(
            FORMAT_VERSION.starts_with("4."),
            "this engine writes major 4"
        );
    }

    /// A list of the major before rollups objects, every part's rollups
    /// inline, still decodes to them. The bytes are this encoder's, restamped:
    /// a part with inline rollups writes exactly what major 3 wrote, which
    /// holds only while it writes no rollups-object field, so that is
    /// asserted before the decode.
    #[test]
    fn a_list_of_the_major_before_rollups_objects_decodes() {
        let list = rich_list(2);
        let bytes = restamped(&list, "3.0");
        let text = from_utf8(&bytes).expect("utf8");
        assert!(
            !text.contains("rollups_"),
            "the shape a major 3 engine wrote: no rollups-object field"
        );
        let decoded = decode(&bytes, &LegacyNames::none()).expect("major 3 decodes");
        for (back, original) in decoded.parts.iter().zip(&list.parts) {
            assert_eq!(back.rollups, RollupsAt::Inline);
            assert_eq!(back.scalar_stats_agg, original.scalar_stats_agg);
        }
    }

    /// The address of a rollups object, for the tests that name one.
    fn rollups_ref() -> RollupsRef {
        let hash = ContentHash::of(b"a part's rollups");
        RollupsRef {
            uri: rollups_uri(&hash),
            content_hash: hash,
            size_bytes: 42,
        }
    }

    /// A part whose rollups live in their own object is written naming it
    /// and carrying none, and decodes as not yet read, its rollups empty:
    /// the loader reads them, and until it has, nothing folds them.
    #[test]
    fn a_part_s_stored_rollups_are_named_not_carried() {
        let mut list = rich_list(1);
        list.parts[0].rollups = RollupsAt::Stored(rollups_ref());
        let bytes = encode(&list).expect("encode");
        let text = from_utf8(&bytes).expect("utf8");
        assert!(!text.contains("scalar_stats_agg_ipc"), "no rollups carried");
        assert!(text.contains(&rollups_ref().uri), "the object is named");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.parts[0].rollups, RollupsAt::Unread(rollups_ref()));
        assert!(decoded.parts[0].scalar_stats_agg.is_empty());
        assert!(!list.parts[0].fts_summary_agg.is_empty());
        assert!(
            decoded.parts[0].fts_summary_agg.is_empty()
                && decoded.parts[0].fts_length_totals.is_none(),
            "no full-text facts carried"
        );
    }

    /// A part whose object holds its bounds alone keeps its full-text facts
    /// in the list, whether or not this handle could read the object.
    #[test]
    fn full_text_facts_outside_the_object_stay_in_the_list() {
        for at in [RollupsAt::StoredBounds, RollupsAt::Unread] {
            let mut list = rich_list(1);
            list.parts[0].rollups = at(rollups_ref());
            let bytes = encode(&list).expect("encode");
            let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
            assert_eq!(decoded.parts[0].rollups, RollupsAt::Unread(rollups_ref()));
            assert_eq!(
                decoded.parts[0].fts_summary_agg,
                list.parts[0].fts_summary_agg
            );
        }
    }

    /// A part naming a rollups object by some of its three fields, or one
    /// beside inline rollups in either form (the one batch, or the
    /// per-column map of the earlier majors), is a damaged list, refused.
    /// Decoded, a named part beside inline bounds would read as unread yet
    /// carry bounds, and the list pruner could drop it on them.
    #[test]
    fn a_part_naming_a_rollups_object_halfway_or_beside_inline_ones_is_refused() {
        let mut list = rich_list(1);
        list.parts[0].rollups = RollupsAt::Stored(rollups_ref());
        let named = list_to_dto(&list).expect("encode");

        let mut half = list_to_dto(&list).expect("encode");
        half.parts[0].rollups_size_bytes = None;
        let inline = list_to_dto(&rich_list(1)).expect("encode");
        let mut both = list_to_dto(&rich_list(1)).expect("encode");
        both.parts[0].rollups_uri = named.parts[0].rollups_uri.clone();
        both.parts[0].rollups_content_hash = named.parts[0].rollups_content_hash.clone();
        both.parts[0].rollups_size_bytes = named.parts[0].rollups_size_bytes;
        assert!(inline.parts[0].scalar_stats_agg_ipc.is_some());
        let mut beside_map = list_to_dto(&list).expect("encode");
        beside_map.parts[0].scalar_stats_agg = per_bound_rollups(&list.parts[0]);
        assert!(
            beside_map.parts[0].scalar_stats_agg_ipc.is_none()
                && !beside_map.parts[0].scalar_stats_agg.is_empty(),
            "the object named beside the per-column map alone"
        );

        for damaged in [half, both, beside_map] {
            let bytes = serde_json::to_vec(&damaged).expect("json");
            assert!(matches!(
                decode(&bytes, &LegacyNames::none()),
                Err(ListParseError::BadFieldValue("rollups", _))
            ));
        }
    }

    /// A part naming a section by some of its three fields is a damaged
    /// list, refused, not a part without a section.
    #[test]
    fn a_part_naming_half_a_section_is_refused() {
        let list = rich_list(1);
        let mut dto = list_to_dto(&list).expect("encode");
        dto.parts[0].summaries_size_bytes = None;
        let bytes = serde_json::to_vec(&dto).expect("json");
        assert!(matches!(
            decode(&bytes, &LegacyNames::none()),
            Err(ListParseError::BadFieldValue("summaries", _))
        ));
    }

    #[test]
    fn minor_version_compatible() {
        let bytes = restamped(&empty_list(), "1.99");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("minor 99 must accept");
        assert_eq!(decoded.format_version, "1.99");
    }

    /// A list decoded from the name-keyed major and re-encoded must come back
    /// at the id-keyed major, because the encoder always writes id keys. The
    /// maintenance publishes (term index, schema stamp) clone a decoded list
    /// and edit it, so this is the shape they take.
    #[test]
    fn a_re_encoded_legacy_list_carries_the_current_major() {
        let bytes = restamped(&empty_list(), "1.0");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode the old major");
        assert_eq!(decoded.format_version, "1.0", "decode keeps what it read");
        let round = encode(&decoded).expect("re-encode");
        let again = decode(&round, &LegacyNames::none()).expect("decode the re-encode");
        assert_eq!(
            again.format_version, FORMAT_VERSION,
            "a re-encode stamps the major its own keys are written in"
        );
    }

    #[test]
    fn part_reuse_across_versions() {
        // Two manifest lists at different manifest_ids that
        // both reference the same entry must round-trip into
        // bit-equal entries — the property that lets readers
        // Arc::clone the part from the prior in-memory
        // ManifestSnapshot into the new one.
        let entry = rich_entry(99);

        let mut list_v42 = empty_list();
        list_v42.manifest_id = 42;
        list_v42.parts = vec![entry.clone()];

        let mut list_v43 = empty_list();
        list_v43.manifest_id = 43;
        list_v43.parts = vec![entry.clone()];

        let b_v42 = encode(&list_v42).expect("encode v42");
        let b_v43 = encode(&list_v43).expect("encode v43");
        let d_v42 = decode(&b_v42, &LegacyNames::none()).expect("decode v42");
        let d_v43 = decode(&b_v43, &LegacyNames::none()).expect("decode v43");

        assert_eq!(d_v42.parts.len(), 1);
        assert_eq!(d_v43.parts.len(), 1);
        assert_entries_equal(&d_v42.parts[0], &d_v43.parts[0]);
        assert_ne!(d_v42.manifest_id, d_v43.manifest_id);
    }

    #[test]
    fn json_top_level_keys_are_jq_friendly() {
        // ManifestSnapshot list is the operator's debugging surface;
        // the top-level keys are the contract.
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let v: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        let obj = v.as_object().expect("object");
        let expected = [
            "format_version",
            "manifest_id",
            "options_hash",
            "schema",
            "id_column",
            "commit_token",
            "vector_index_storage_prefix",
            "partition_strategy",
            "parts",
        ];
        for key in expected {
            assert!(obj.contains_key(key), "missing top-level key {key}");
        }
        assert!(
            obj["options_hash"]
                .as_str()
                .unwrap_or("")
                .starts_with("blake3:"),
            "options_hash should be 'blake3:<hex>' for jq-debuggability"
        );
    }

    #[test]
    fn vector_index_storage_prefix_roundtrip() {
        let mut list = empty_list();
        list.vector_index_storage_prefix = Some("_infino_deadbeef_vector_index".into());
        let got = decode(&encode(&list).expect("encode"), &LegacyNames::none()).expect("decode");
        assert_eq!(
            got.vector_index_storage_prefix,
            list.vector_index_storage_prefix
        );
    }

    /// Companion prefixes survive the wire, and a list without companions
    /// carries no key for them. Serde writes the other fields in
    /// declaration order either way, so a list without companions is the
    /// bytes it was before the field existed.
    #[test]
    fn companions_roundtrip_and_absent_when_empty() {
        let mut list = empty_list();
        let without = encode(&list).expect("encode");
        let v: serde_json::Value = serde_json::from_slice(&without).expect("json");
        assert!(
            !v.as_object().expect("object").contains_key("companions"),
            "no companions writes no key"
        );
        list.companions
            .insert("sync".into(), "_infino_deadbeef_sync".into());
        list.companions
            .insert("audit".into(), "_infino_feedface_audit".into());
        let got = decode(&encode(&list).expect("encode"), &LegacyNames::none()).expect("decode");
        assert_eq!(got.companions, list.companions);
        // A list written by an engine without the field reads as none.
        assert!(
            decode(&without, &LegacyNames::none())
                .expect("decode")
                .companions
                .is_empty()
        );
    }

    /// The schema slot carries the document as JSON and the commit token
    /// rides next to it; a list written before either (an empty string
    /// where the document goes, no token) reads back with neither.
    #[test]
    fn schema_document_and_commit_token_round_trip_and_default_when_absent() {
        let list = rich_list(0);
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.schema, list.schema);
        assert_eq!(decoded.commit_token, Uuid::from_u128(0xC0FFEE));
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        assert_eq!(json["schema"]["fields"][0]["name"], "title");

        let mut legacy = json;
        legacy["schema"] = serde_json::Value::from("");
        legacy
            .as_object_mut()
            .expect("object")
            .remove("commit_token");
        let legacy = serde_json::to_vec(&legacy).expect("json");
        let decoded = decode(&legacy, &LegacyNames::none()).expect("decode");
        assert!(decoded.schema.is_none(), "an empty slot is no document");
        assert!(decoded.commit_token.is_nil());
    }

    /// A describe decodes the document and skips the rest of the list: the
    /// same document a full decode yields, and no document where the full
    /// decode has none.
    #[test]
    fn decode_schema_reads_the_document_alone() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let document = decode_schema(&bytes).expect("decode");
        assert_eq!(document, list.schema);
        assert_eq!(
            document,
            decode(&bytes, &LegacyNames::none()).expect("decode").schema
        );

        let mut legacy: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        legacy["schema"] = serde_json::Value::Null;
        let legacy = serde_json::to_vec(&legacy).expect("json");
        assert!(
            decode_schema(&legacy).expect("decode").is_none(),
            "a list without a document has none to read"
        );

        let bytes = restamped(&list, "7.0");
        let err = decode_schema(&bytes).expect_err("major 7 must reject");
        assert!(
            matches!(err, ListParseError::IncompatibleMajorVersion { .. }),
            "expected IncompatibleMajorVersion, got {err:?}"
        );
    }

    /// A new generation names the list it was built on, and the header decode
    /// a commit's history walk uses reads the id, parent and token a full
    /// decode reads. A list with no parent, a table's first, carries no key,
    /// and one written before lists named parents reads with none.
    #[test]
    fn parent_id_round_trips_and_the_lineage_decode_matches_the_full_one() {
        let first = rich_list(1);
        let first_json: Value =
            serde_json::from_slice(&encode(&first).expect("encode")).expect("json");
        assert!(first_json.get("parent_manifest_id").is_none());

        let mut list = first.clone();
        list.start_generation(first.manifest_id + 1);
        assert_eq!(list.parent_manifest_id, Some(first.manifest_id));
        let bytes = encode(&list).expect("encode");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.parent_manifest_id, Some(first.manifest_id));
        assert_eq!(
            decode_lineage(&bytes).expect("lineage"),
            ListLineage {
                manifest_id: list.manifest_id,
                parent_manifest_id: Some(first.manifest_id),
                commit_token: decoded.commit_token,
            }
        );

        let mut legacy: Value = serde_json::from_slice(&bytes).expect("json");
        legacy
            .as_object_mut()
            .expect("object")
            .remove("parent_manifest_id");
        let legacy = serde_json::to_vec(&legacy).expect("json");
        assert_eq!(
            decode(&legacy, &LegacyNames::none())
                .expect("decode")
                .parent_manifest_id,
            None
        );
        assert_eq!(
            decode_lineage(&legacy).expect("lineage").parent_manifest_id,
            None
        );

        let err = decode_lineage(&restamped(&list, "7.0")).expect_err("major 7 must reject");
        assert!(
            matches!(err, ListParseError::IncompatibleMajorVersion { .. }),
            "expected IncompatibleMajorVersion, got {err:?}"
        );
    }

    /// The list is written compact, and a list an older engine wrote
    /// pretty-printed still reads, as the same list.
    #[test]
    fn a_pretty_list_reads_as_the_compact_one() {
        let compact = encode(&rich_list(1)).expect("encode");
        assert!(!compact.contains(&b'\n'), "the list is written compact");
        let value: Value = serde_json::from_slice(&compact).expect("json");
        let pretty = serde_json::to_vec_pretty(&value).expect("pretty");
        assert_ne!(pretty, compact);
        let read = decode(&pretty, &LegacyNames::none()).expect("decode pretty");
        assert_eq!(encode(&read).expect("encode"), compact);
    }

    #[test]
    fn malformed_base64_surfaces_typed_error() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let s = from_utf8(&bytes).expect("utf8");
        assert!(
            s.contains("\"min\":\""),
            "the fixture carries a base64 field"
        );
        let tampered = s.replacen("\"min\":\"", "\"min\":\"!!!!", 1);
        let err = decode(tampered.as_bytes(), &LegacyNames::none()).expect_err("must fail");
        assert!(
            matches!(err, ListParseError::Base64 { .. }),
            "expected Base64 error, got {err:?}"
        );
    }

    /// A schema document that is an object but not a document is a typed
    /// error on the slot, never an empty slot.
    #[test]
    fn malformed_schema_document_surfaces_typed_error() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let mut json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        json["schema"] = serde_json::json!({ "fields": [] });
        let err = decode(
            &serde_json::to_vec(&json).expect("json"),
            &LegacyNames::none(),
        )
        .expect_err("must fail");
        assert!(
            matches!(err, ListParseError::BadFieldValue("schema", _)),
            "expected a schema error, got {err:?}"
        );
    }

    /// A non-empty `term_bloom_union` that doesn't decode to a valid
    /// `Bloom` layout is on-disk corruption: surface it as
    /// `InvalidBloom`, not a silent `None` that the pruner would read as
    /// a valid "always-keep" summary. (An empty string stays `None` —
    /// that's the legitimate no-bloom encoding, covered by round-trip.)
    #[test]
    fn malformed_term_bloom_surfaces_typed_error() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let s = from_utf8(&bytes).expect("utf8");
        // rich_entry's "body" column has term_bloom = None ⇒ "". Swap it
        // for base64 of 3 bytes ("abc") — non-empty, but not a valid
        // `n_blocks × BLOCK_BYTES` bloom layout.
        let tampered = s.replacen(
            "\"term_bloom_union\":\"\"",
            "\"term_bloom_union\":\"YWJj\"",
            1,
        );
        assert_ne!(
            tampered, s,
            "test fixture must contain an empty bloom union"
        );
        let err = decode(tampered.as_bytes(), &LegacyNames::none()).expect_err("malformed bloom");
        assert!(
            matches!(err, ListParseError::InvalidBloom(3)),
            "expected InvalidBloom(3), got {err:?}"
        );
    }

    /// A `content_hash` lacking the `blake3:` prefix is rejected with a
    /// `BadContentHash` error (`decode_hash`'s prefix-strip branch).
    #[test]
    fn options_hash_without_blake3_prefix_rejected() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let s = from_utf8(&bytes).expect("utf8");
        // rich_list stamps options_hash = blake3:abab...; drop the prefix.
        let tampered = s.replacen("\"blake3:", "\"nothex:", 1);
        let err = decode(tampered.as_bytes(), &LegacyNames::none()).expect_err("missing prefix");
        assert!(
            matches!(err, ListParseError::BadContentHash(_)),
            "expected BadContentHash, got {err:?}"
        );
    }

    /// A `content_hash` whose hex payload is the wrong length is rejected
    /// (`decode_hash`'s length-check branch).
    #[test]
    fn content_hash_wrong_hex_length_rejected() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let s = from_utf8(&bytes).expect("utf8");
        // The first per-part content_hash is 64 hex chars of 'c' (seed 0
        // ⇒ ContentHash([0;32]) ⇒ all "00"). Shorten it to 2 chars.
        let full = "0".repeat(BLAKE3_HEX_LEN);
        let tampered = s.replacen(&format!("blake3:{full}"), "blake3:00", 1);
        assert_ne!(tampered, s, "tamper must change the bytes");
        let err = decode(tampered.as_bytes(), &LegacyNames::none()).expect_err("short hash");
        assert!(
            matches!(err, ListParseError::BadContentHash(_)),
            "expected BadContentHash, got {err:?}"
        );
    }

    /// A non-numeric `id_range` value surfaces a `BadFieldValue` error
    /// (`entry_from_dto`'s `i128::parse` branch).
    #[test]
    fn non_numeric_id_range_rejected() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let mut v: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        v["parts"][0]["id_range"][0] = serde_json::Value::String("not-an-int".into());
        let tampered = serde_json::to_vec(&v).expect("reencode");
        let err = decode(&tampered, &LegacyNames::none()).expect_err("bad id_range");
        assert!(
            matches!(err, ListParseError::BadFieldValue("id_range[0]", _)),
            "expected BadFieldValue, got {err:?}"
        );
    }

    /// The upper id_range bound is validated independently of the lower
    /// one (`entry_from_dto`'s second `i128::parse` branch).
    #[test]
    fn non_numeric_id_range_upper_bound_rejected() {
        let list = rich_list(1);
        let bytes = encode(&list).expect("encode");
        let mut v: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        v["parts"][0]["id_range"][1] = serde_json::Value::String("xyz".into());
        let tampered = serde_json::to_vec(&v).expect("reencode");
        let err = decode(&tampered, &LegacyNames::none()).expect_err("bad id_range upper");
        assert!(
            matches!(err, ListParseError::BadFieldValue("id_range[1]", _)),
            "expected BadFieldValue, got {err:?}"
        );
    }

    // ----- Tests for FtsSummaryAgg::merge_tables -----

    #[test]
    fn fts_merge_empty_into_and_empty_other() {
        let mut into = BTreeMap::new();
        let other = BTreeMap::new();
        FtsSummaryAgg::merge(&mut into, &other);
        assert!(into.is_empty());
    }

    #[test]
    fn fts_merge_empty_into_adopts_other() {
        let mut into = BTreeMap::new();
        let mut other = BTreeMap::new();
        let mut b = super::super::bloom::BloomBuilder::with_n_blocks(16);
        b.insert(b"test");
        let bloom = b.finish();
        let summary = FtsSummaryAgg {
            term_bloom: Some(bloom),
            n_terms_distinct: 42,
            term_range: Some((b"apple".to_vec(), b"zebra".to_vec())),
            length_stats: None,
            baked_avgdl: None,
        };
        other.insert(fid("col1"), summary.clone());
        FtsSummaryAgg::merge(&mut into, &other);
        assert_eq!(into.len(), 1);
        assert_eq!(into[&fid("col1")], summary);
    }

    #[test]
    fn fts_merge_preserves_columns_only_in_into() {
        let mut into = BTreeMap::new();
        let other = BTreeMap::new();
        let mut b = super::super::bloom::BloomBuilder::with_n_blocks(16);
        b.insert(b"test");
        let bloom = b.finish();
        let summary = FtsSummaryAgg {
            term_bloom: Some(bloom),
            n_terms_distinct: 10,
            term_range: Some((b"a".to_vec(), b"z".to_vec())),
            length_stats: None,
            baked_avgdl: None,
        };
        into.insert(fid("only_in_into"), summary.clone());
        FtsSummaryAgg::merge(&mut into, &other);
        assert_eq!(into.len(), 1);
        assert_eq!(into[&fid("only_in_into")], summary);
    }

    #[test]
    fn fts_merge_tables_merges_shared_columns() {
        let mut into = BTreeMap::new();
        let mut other = BTreeMap::new();
        let mut b1 = super::super::bloom::BloomBuilder::with_n_blocks(16);
        b1.insert(b"test1");
        let bloom1 = b1.finish();
        let mut b2 = super::super::bloom::BloomBuilder::with_n_blocks(16);
        b2.insert(b"test2");
        let bloom2 = b2.finish();
        let summary1 = FtsSummaryAgg {
            term_bloom: Some(bloom1),
            n_terms_distinct: 10,
            term_range: Some((b"apple".to_vec(), b"mango".to_vec())),
            length_stats: None,
            baked_avgdl: None,
        };
        let summary2 = FtsSummaryAgg {
            term_bloom: Some(bloom2),
            n_terms_distinct: 15,
            term_range: Some((b"banana".to_vec(), b"zebra".to_vec())),
            length_stats: None,
            baked_avgdl: None,
        };
        into.insert(fid("shared"), summary1);
        other.insert(fid("shared"), summary2);
        FtsSummaryAgg::merge(&mut into, &other);
        assert_eq!(into.len(), 1);
        // After merge: ranges should widen, distinct count should be max
        let merged = &into[&fid("shared")];
        assert_eq!(merged.n_terms_distinct, 15);
        assert_eq!(
            merged.term_range.as_ref().expect("should be present").0,
            b"apple"
        ); // min
        assert_eq!(
            merged.term_range.as_ref().expect("should be present").1,
            b"zebra"
        ); // max
    }

    #[test]
    fn fts_merge_folds_column_on_bloom_shape_mismatch() {
        let mut into = BTreeMap::new();
        let mut other = BTreeMap::new();
        let mut b1 = super::super::bloom::BloomBuilder::with_n_blocks(16);
        b1.insert(b"test1");
        let bloom1 = b1.finish();
        let mut b2 = super::super::bloom::BloomBuilder::with_n_blocks(8);
        b2.insert(b"test2");
        let bloom2 = b2.finish();
        let summary1 = FtsSummaryAgg {
            term_bloom: Some(bloom1),
            n_terms_distinct: 10,
            term_range: Some((b"a".to_vec(), b"z".to_vec())),
            length_stats: None,
            baked_avgdl: None,
        };
        let summary2 = FtsSummaryAgg {
            term_bloom: Some(bloom2),
            n_terms_distinct: 15,
            term_range: Some((b"a".to_vec(), b"z".to_vec())),
            length_stats: None,
            baked_avgdl: None,
        };
        into.insert(fid("col"), summary1);
        other.insert(fid("col"), summary2);
        FtsSummaryAgg::merge(&mut into, &other);
        // Mismatched shapes fold to the smaller and union — the column survives.
        let merged = into.get(&fid("col")).expect("column kept via fold+union");
        let bloom = merged.term_bloom.as_ref().expect("folded union bloom");
        assert_eq!(bloom.n_blocks(), 8, "folded to the smaller block count");
        assert!(bloom.contains(b"test1"));
        assert!(bloom.contains(b"test2"));
    }

    #[test]
    fn fts_merge_union_of_columns() {
        let mut into = BTreeMap::new();
        let mut other = BTreeMap::new();
        let mut b = super::super::bloom::BloomBuilder::with_n_blocks(16);
        b.insert(b"test");
        let bloom = b.finish();
        into.insert(
            fid("col1"),
            FtsSummaryAgg {
                term_bloom: Some(bloom.clone()),
                n_terms_distinct: 10,
                term_range: Some((b"a".to_vec(), b"z".to_vec())),
                length_stats: None,
                baked_avgdl: None,
            },
        );
        other.insert(
            fid("col2"),
            FtsSummaryAgg {
                term_bloom: Some(bloom),
                n_terms_distinct: 20,
                term_range: Some((b"a".to_vec(), b"z".to_vec())),
                length_stats: None,
                baked_avgdl: None,
            },
        );
        FtsSummaryAgg::merge(&mut into, &other);
        assert_eq!(into.len(), 2);
        assert!(into.contains_key(&fid("col1")));
        assert!(into.contains_key(&fid("col2")));
    }

    #[test]
    fn fts_merge_with_none_blooms() {
        let mut into = BTreeMap::new();
        let mut other = BTreeMap::new();
        let summary1 = FtsSummaryAgg {
            term_bloom: None,
            n_terms_distinct: 0,
            term_range: None,
            length_stats: None,
            baked_avgdl: None,
        };
        let summary2 = FtsSummaryAgg {
            term_bloom: None,
            n_terms_distinct: 0,
            term_range: None,
            length_stats: None,
            baked_avgdl: None,
        };
        into.insert(fid("col"), summary1);
        other.insert(fid("col"), summary2);
        FtsSummaryAgg::merge(&mut into, &other);
        let merged = into.get(&fid("col")).expect("the column stays");
        assert!(merged.term_bloom.is_none(), "no bloom on either side");
    }

    /// Two bloom-less summaries, as a storage-backed table writes them, merge
    /// into one that keeps the widened term range and the summed totals.
    #[test]
    fn fts_merge_without_blooms_keeps_the_term_range() {
        let summary = |min: &[u8], max: &[u8], tokens: u64| FtsSummaryAgg {
            term_bloom: None,
            n_terms_distinct: 2,
            term_range: Some((min.to_vec(), max.to_vec())),
            length_stats: Some(ColumnLengthStats {
                total_tokens: tokens,
                n_scored_docs: 1,
            }),
            baked_avgdl: None,
        };
        let mut into = BTreeMap::from([(fid("col"), summary(b"b", b"d", 3))]);
        let other = BTreeMap::from([(fid("col"), summary(b"a", b"c", 4))]);
        FtsSummaryAgg::merge(&mut into, &other);
        let merged = into.get(&fid("col")).expect("the column stays");
        assert_eq!(merged.term_range, Some((b"a".to_vec(), b"d".to_vec())));
        assert_eq!(
            merged.length_stats,
            Some(ColumnLengthStats {
                total_tokens: 7,
                n_scored_docs: 2,
            })
        );
    }

    /// The same columns counted two ways: on the native type, and with one
    /// `ScalarValue` per row (how counts were built before):
    ///   - every type that carries counts, plus a float column that doesn't;
    ///   - nulls, an all-null column, and every column sliced, so the rows
    ///     counted don't start at zero;
    ///   - exactly as many distinct values as a table holds within the budget,
    ///     and one more.
    /// This test pins that counting on the native type gives the same counts,
    /// each built from a row that holds its value.
    #[test]
    fn value_counts_match_a_per_row_count_for_every_type() {
        let rows = 0..COUNTED_ROWS;
        let decimals = Decimal128Array::from_iter_values(rows.clone().map(|i| i128::from(low(i))))
            .with_precision_and_scale(DECIMAL_PRECISION, DECIMAL_SCALE)
            .expect("valid decimal");
        let columns: Vec<ArrayRef> = vec![
            Arc::new(BooleanArray::from_iter(
                rows.clone().map(|i| (i % 5 != 0).then_some(i % 3 == 0)),
            )),
            Arc::new(Int8Array::from_iter(
                rows.clone()
                    .map(|i| (i % 4 != 0).then_some(low(i) as i8 - 6)),
            )),
            Arc::new(Int16Array::from_iter_values(
                rows.clone().map(|i| low(i) as i16 * -300),
            )),
            Arc::new(Int32Array::from_iter(
                rows.clone().map(|i| (i % 9 != 0).then_some(low(i) as i32)),
            )),
            Arc::new(Int64Array::from_iter_values(
                rows.clone().map(|i| low(i) - 6),
            )),
            Arc::new(UInt8Array::from_iter_values(
                rows.clone().map(|i| low(i) as u8),
            )),
            Arc::new(UInt16Array::from_iter(
                rows.clone().map(|i| (i % 2 == 0).then_some(low(i) as u16)),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.clone().map(|i| low(i) as u32 * 1_000),
            )),
            Arc::new(UInt64Array::from_iter_values(
                rows.clone().map(|i| u64::MAX - low(i) as u64),
            )),
            Arc::new(decimals),
            Arc::new(StringArray::from_iter(
                rows.clone()
                    .map(|i| (i % 6 != 0).then(|| format!("v{}", low(i)))),
            )),
            Arc::new(LargeStringArray::from_iter_values(
                rows.clone().map(|i| format!("w{}", low(i))),
            )),
            Arc::new(Float64Array::from_iter_values(
                rows.clone().map(|i| low(i) as f64),
            )),
            Arc::new(Int32Array::from(vec![None::<i32>; COUNTED_DISTINCT])),
        ];
        for column in &columns {
            let sliced = column.slice(1, column.len() - 2);
            for column in [column, &sliced] {
                assert_eq!(
                    ScalarValueCounts::from_pieces(
                        slice::from_ref(column),
                        VALUE_TABLES_BUDGET_BYTES
                    ),
                    counts_per_row(column),
                    "{} rows of {}",
                    column.len(),
                    column.data_type()
                );
            }
        }

        let most = most_distinct(size_of::<i32>()) as i32;
        let at_cap: ArrayRef = Arc::new(Int32Array::from_iter_values(0..most));
        let past_cap: ArrayRef = Arc::new(Int32Array::from_iter_values(0..=most));
        assert_eq!(
            ScalarValueCounts::from_pieces(slice::from_ref(&at_cap), VALUE_TABLES_BUDGET_BYTES),
            counts_per_row(&at_cap)
        );
        assert!(
            ScalarValueCounts::from_pieces(slice::from_ref(&at_cap), VALUE_TABLES_BUDGET_BYTES)
                .is_some()
        );
        assert!(
            ScalarValueCounts::from_pieces(slice::from_ref(&past_cap), VALUE_TABLES_BUDGET_BYTES)
                .is_none()
        );
    }

    #[test]
    fn stats_over_pieces_match_stats_on_their_concat() {
        // One column at a time, split into pieces, its stats compared with the
        // stats of the same column as one array:
        //  - Int64 with nulls, an all-null piece and an empty piece.
        //  - Float64 with a NaN in one piece only.
        //  - Utf8, Decimal128, Boolean, a zoned Timestamp, and Binary (no stats).
        //  - Int32 with exactly as many distinct values as a table holds within
        //    the budget, and one more, each piece under it.
        // This test pins that skipping the concat changes no stat.
        let half = most_distinct(size_of::<i32>()) as i32 / 2;
        let decimal = |values: Vec<Option<i128>>| -> ArrayRef {
            Arc::new(
                Decimal128Array::from(values)
                    .with_precision_and_scale(DECIMAL_PRECISION, DECIMAL_SCALE)
                    .expect("valid decimal"),
            )
        };
        let zoned = |values: Vec<Option<i64>>| -> ArrayRef {
            Arc::new(TimestampMicrosecondArray::from(values).with_timezone("+05:30"))
        };
        let cases: Vec<Vec<ArrayRef>> = vec![
            vec![
                Arc::new(Int64Array::from(vec![Some(3), None, Some(-7)])),
                Arc::new(Int64Array::from(vec![None, None])),
                Arc::new(Int64Array::from(Vec::<i64>::new())),
                Arc::new(Int64Array::from(vec![Some(100), Some(3)])),
            ],
            vec![
                Arc::new(Float64Array::from(vec![Some(1.5), Some(2.0)])),
                Arc::new(Float64Array::from(vec![Some(f64::NAN), Some(-4.0)])),
                Arc::new(Float64Array::from(vec![Some(0.5), None])),
            ],
            vec![
                Arc::new(StringArray::from(vec![Some("b"), Some("a")])),
                Arc::new(StringArray::from(vec![None::<&str>])),
                Arc::new(StringArray::from(vec![Some("z"), Some("a")])),
            ],
            vec![
                decimal(vec![Some(123), Some(-5)]),
                decimal(vec![Some(7), None]),
            ],
            vec![
                Arc::new(BooleanArray::from(vec![Some(true)])),
                Arc::new(BooleanArray::from(vec![Some(false), None])),
            ],
            vec![zoned(vec![Some(1), Some(2)]), zoned(vec![None, Some(5)])],
            vec![
                Arc::new(BinaryArray::from_iter_values([b"x"])),
                Arc::new(BinaryArray::from_iter_values([b"y"])),
            ],
            vec![
                Arc::new(Int32Array::from_iter_values(0..half)),
                Arc::new(Int32Array::from_iter_values(half..2 * half)),
            ],
            vec![
                Arc::new(Int32Array::from_iter_values(0..half)),
                Arc::new(Int32Array::from_iter_values(half..=2 * half)),
            ],
        ];
        for pieces in &cases {
            let arrays: Vec<&dyn Array> = pieces.iter().map(AsRef::as_ref).collect();
            let whole = concat(&arrays).expect("pieces of one type");
            assert_eq!(
                ScalarStatsAgg::from_pieces(pieces),
                ScalarStatsAgg::from_column(&whole),
                "{}",
                whole.data_type()
            );
        }
    }

    /// Strings of at most eight bytes are told apart by their heads and
    /// lengths alone, so these pin the cases a head could blur: a trailing
    /// NUL, which pads the same as the bytes it extends, and values either
    /// side of the eighth byte.
    #[test]
    fn counted_strings_are_equal_exactly_when_their_values_are() {
        let values = [
            "",
            "\0",
            "a",
            "a\0",
            "ab",
            "abcdefgh",
            "abcdefg\0",
            "abcdefghi",
            "abcdefghj",
            "abcdefgh\0",
            "abcdefghijklmnop",
            "abcdefghijklmnoq",
        ];
        for left in values {
            for right in values {
                assert_eq!(
                    CountedStr::new(left) == CountedStr::new(right),
                    left == right,
                    "{left:?} vs {right:?}"
                );
            }
        }
    }

    /// Two batches with the same columns, their stats built one column at a
    /// time and split over columns:
    ///   - an `Int16`, a low-cardinality `Utf8`, and a `Binary` column that
    ///     gets no stats.
    /// This test pins that splitting the stats over columns changes nothing.
    #[test]
    fn parallel_stats_match_serial_stats() {
        let schema = Arc::new(Schema::new(vec![
            with_field_id(&Field::new("a", DataType::Int16, true), fid("a")),
            with_field_id(&Field::new("b", DataType::Utf8, true), fid("b")),
            with_field_id(&Field::new("c", DataType::Binary, true), fid("c")),
        ]));
        let batch = |first: i16| {
            let values = first..first + COUNTED_DISTINCT as i16 * 4;
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int16Array::from_iter_values(values.clone())) as ArrayRef,
                    Arc::new(StringArray::from_iter_values(
                        values.clone().map(|v| format!("s{}", v % 7)),
                    )),
                    Arc::new(BinaryArray::from_iter_values(values.map(|_| b"x"))),
                ],
            )
            .expect("valid batch")
        };
        let (first, second) = (batch(0), batch(40));

        let serial = ScalarStatsAgg::from_batches(&schema, &[&first, &second]);
        let parallel = ScalarStatsAgg::from_batches_par(&schema, &[&first, &second]);
        assert_eq!(serial.len(), 2, "`a` and `b` get stats, `c` doesn't");
        assert_eq!(parallel, serial);
    }
}
