// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Vector kNN fan-out on [`Supertable`](super::super::Supertable).
//!
//! ## Public API
//!
//! The sync, user-facing entry points live on
//! [`Supertable`](super::super::Supertable):
//!
//! ```ignore
//! let opts = VectorSearchOptions::new();
//! // Bare call: `_id` + `score` only — no scalar decode.
//! let ids: Vec<RecordBatch> = table.vector_search("emb", &query_vec, 10, opts, None, None)?;
//! // Materialize row data by naming the columns to decode.
//! let rows: Vec<RecordBatch> = table.vector_search(
//!     "emb",
//!     &query_vec,
//!     10,
//!     opts,
//!     None,
//!     Some(&["_id", "title", "score"]),
//! )?;
//! ```
//!
//! Internally these drive the async kernel on the snapshot-pinned
//! [`SupertableReader`], whose `vector_search` (rows) / `vector_hits`
//! ([`SuperfileHit`], superfile-local) methods are the engine-facing
//! surface. Results are sorted by distance *ascending* — smaller is
//! closer (cosine: `1 - dot`, L2-sq: squared distance).
//!
//! ## Strategy
//!
//! Internally pins a snapshot reader and drives the async
//! kernel to completion via the sync→async bridge. The reader
//! holds a pinned `Arc<ManifestSnapshot>`; for each visible superfile we:
//!
//!   1. Fetch the superfile's `SuperfileReader` from the store.
//!   2. Delegate to `SuperfileReader::vector_search`
//!      (cluster-aware IVF + 1-bit RaBitQ shortlist + full-precision
//!      rerank, all inside one superfile).
//!   3. Tag each `(local_doc_id, distance)` with the superfile URI.
//!   4. Concatenate across superfiles and global-top-k by distance.
//!
//! Unlike BM25, vector distances are inherently comparable across
//! superfiles — both cosine and L2-sq are functions of the query
//! and the per-doc vector only, not of superfile-scoped statistics.
//! So the per-superfile top-k → concatenate → global top-k pattern
//! recovers exact recall (modulo each per-superfile IVF's nprobe-
//! driven recall tradeoff, which is identical to the single-
//! superfile case).
//!
//! Fan-out uses centroid pruning:
//!
//!   1. **Score & sort** — compute `distance(query, centroid)`
//!      for each superfile (SIMD-accelerated: AVX-512 / AVX2 /
//!      NEON) and sort ascending. This is free — centroids are
//!      manifest metadata, no S3 GETs.
//!   2. **Search closest** — search the top `k*2` (min 3)
//!      superfiles in parallel (`tokio::spawn` per superfile).
//!      Merge results via bounded heap.
//!
//! Every skipped superfile is a batch of GET requests the
//! object-store-native engine never issues. For cold queries
//! this is the difference between seconds and milliseconds.

#[cfg(test)]
use std::cell::RefCell;
use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet},
    future::Future,
    iter::repeat_n,
    mem,
    ops::Range,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{self, AtomicU64},
    },
    time::Instant,
};

use arrow::record_batch::RecordBatch;
use arrow_array::{Array, Decimal128Array};
use arrow_schema::Schema;
use datafusion::logical_expr::Expr;
use futures::{StreamExt, TryStreamExt, stream};
use rayon::{ThreadPool, prelude::*};
use roaring::RoaringBitmap;
use rustc_hash::FxHashSet;
use tokio::{join, sync::OnceCell};
use tracing::{Instrument, debug, warn};
use uuid::Uuid;
use xxhash_rust::xxh3::xxh3_128;

pub use crate::superfile::reader::VectorSearchOptions;
#[cfg(test)]
use crate::supertable::handle::PausePoint;
#[cfg(feature = "test-helpers")]
use crate::test_helpers::{admit_trace, check_hits_probe, served_shortlist_probe};
#[cfg(feature = "detailed-tracing")]
use crate::utils::trace::OpOrigin;
use crate::{
    config,
    memory::ConnectionMemoryBudget,
    runtime_bridge::run_on_pool,
    runtime_metrics::op_stats::{self, OpStatsCollector},
    storage::{StorageProvider, io_counters},
    superfile::{
        SuperfileReader,
        error::{ReadError, VectorError},
        fts::reader::{BoolMode, QueryDict},
        id_space::{Admitted, row_bitmap},
        reader::IdSidecar,
        vector::{
            cell_posting::EncodedCellRow,
            distance::{
                Metric, dequantize_sq16_adaptive_into, distance, normalize, relative_score_window,
            },
            flat::Sq4FlatIndex,
            hnsw::{
                self, Fp32Scorer, Hnsw, HnswParams, NodeScorer, Plane, SignScorer, Sq4Scorer,
                Sq16Scorer, encode_hnsw,
            },
            layout::VectorLayout,
            reader::{
                EMPTY_FILTER_SELECTIVITY_MULT, ProbeTally, ScanCandidate, ScanOutcome,
                selectivity_mult_from_counts,
            },
        },
    },
    supertable::{
        SupertableOptions,
        error::{BuildError, QueryError},
        handle::{Supertable, SupertableReader},
        manifest::{
            CellVectorSummary, ManifestSnapshot, RABITQ_ADMIT_CELL_SHORTLIST_FRACTION,
            RABITQ_ADMIT_CELL_SHORTLIST_MIN, RabitqAdmitQuery, SuperfileEntry, SuperfileUri,
            VectorSummary,
            list::{CellRoutingParams, PartitionStrategy, RoutingRef},
        },
        opann::REPLICA_CLOSURE_DISTANCE_RATIO,
        options::{GappedPlacementCell, GappedPlacementIndex, SortedPlacementIndex},
        query::{
            SuperfileHit,
            candidate::{BranchesByWord, CandidatePlan, CandidateScope, RankScope, SetSpace},
            dispatch,
            exec::common::{
                SCORE_COLUMN, id_score_batch, resolve_hits_named, take_rows_byte_source,
            },
            fine_graph_cache::{self, FineNodeKey, GraphRole},
            fine_graph_follow, fine_graph_publish,
            fine_graph_store::{GraphHead, KeyedGraph},
            fts::{IndexedSuperfile, PlanLocations, memo_from_locations, memos_for_plan},
            provider::prune_leaves_for_filters,
            prune::{PruneLeaf, select_superfiles},
            superfile_reader::{OpenTierCounts, superfile_rows_tiered},
            widening::next_want,
        },
        reader_cache::ReadIntent,
        schema::FieldId,
        slow_vector_state::{
            CentroidSection, ResidentIndexKind, ResidentVectorIndex, WalkPlaneRequest,
            fetch_centroid_section, fetch_resident_index_blob, hydrate_resident_index,
            write_resident_index_blob,
        },
        tombstones::SidecarCache,
        writer::{maint_pool, places_replicas},
    },
    utils::{
        join::try_join_bounded,
        trace::{self, detail_span, tiered_span},
    },
};

/// A calibrated law width at or below this resolves to `None`: one cell
/// is exactly the fine-first default's sweep, so the law only engages
/// when it demands a WIDER read than the default already performs.
const LAW_WIDTH_WITHIN_DEFAULT: usize = 1;

/// Oversample factor on the per-sweep rerank budget. Dividing
/// `k x rerank_mult` evenly across the sweep under-serves the nearest
/// cells (they hold most true neighbors, and the 1-bit estimate ranks
/// some of them deep within their cell): an even split measured
/// 0.9695 recall@100 on Cohere-1M vs 0.9937 for undivided caps, and 2x
/// headroom still only 0.9865. 4x holds the bar while keeping the total
/// survivor budget well below the undivided width sweep.
const WIDTH_BUDGET_OVERSAMPLE: usize = 4;

/// A filtered search on the hidden index reads the cells that hold matching
/// rows, instead of the cells near the query, when those cells hold at most
/// this many times the rows the routed search would read. Cell routing is
/// blind to the filter, so matching rows can sit entirely in cells the
/// query never reads.
const MATCHING_CELLS_READ_FACTOR: u64 = 2;

/// A filter that keeps at least this share of the vector index's rows is
/// served by checking hits ([`SupertableReader::drained_hits_by_check`])
/// instead of mapping its rows into the index. Mapping reads every index
/// row's `_id` whatever the filter keeps; checking instead ranks about
/// `k ÷ share` hits, so it wins when the share is broad. Measured on a 1M-row
/// table, checking won at half the rows kept and lost at a tenth for
/// k = 100. Mapping grows with the table and checking does not, so this
/// share is conservative on larger tables: it never picks checking where
/// mapping is cheaper.
const CHECK_HITS_MIN_SHARE: f64 = 0.5;

/// Hits asked for on top of `k ÷ share kept`, so that a round with an
/// unlucky pass rate still finds k passing hits.
const CHECK_HITS_SLACK: f64 = 1.5;

/// The check gives up and maps the filter's rows when a round's pass rate is
/// below the filter's share kept divided by this. Such a filter is tied to
/// the vectors, keeping few rows near the query, and more rounds would only
/// add cost.
const CHECK_HITS_GIVE_UP_FACTOR: f64 = 4.0;

#[cfg(test)]
thread_local! {
    /// The hits each delete-refill round asked for, in order. A sync search drives its future on
    /// the caller's thread, so a test reads back exactly its own searches' refill sizes.
    static REFILL_REQUESTS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Rounds of checking before the filter's rows are mapped instead.
const CHECK_HITS_MAX_ROUNDS: usize = 3;

/// Rows of a cell checked first when all its hits failed the filter, spread
/// evenly over the cell, before the rest. A filter that keeps rows at random
/// keeps one of these with near certainty (all 16 fail with odds 1 in 65,536
/// at half the rows kept), so only a cell the filter really wipes out has
/// every row checked.
const CHECK_CELL_SAMPLE_ROWS: usize = 16;

test_visible! {
/// Fallback fine-probe scale for untagged (pre-grid) user manifests, and
/// the widest explicit coarse sweep benches exercise. The routed user path
/// no longer defaults to this: unfiltered queries with no caller `nprobe`
/// use the same bounded cell routing as the hidden index (one grid-nearest
/// cell, slack-widened on near-ties) and span every commit fragment holding
/// the selected cell.
const USER_COARSE_CELLS: usize = 16;
}

test_visible! {
/// Fine IVF runs probed per (superfile, cell) fragment on the user path.
/// A fragment's fine runs are ranked by centroid distance and only the
/// closest runs are probed, so the 16-cell coarse sweep does not multiply
/// per-fragment read volume the way probing every run would.
const USER_FINE_RUNS_PER_FRAGMENT: usize = 8;
}

/// Filtered-default cell probe width: the same user-table search with the
/// allow-set pushed down, probing a fixed 4 grid cells instead of the
/// fine-first single cell. The nearest MATCHING rows sit deeper in the
/// unfiltered ranking (~rank k/selectivity) and spread across more cells,
/// so p=1 under-reaches (measured 0.489 @ 3.3 ms at 1M/256 with ~10%
/// selectivity) while wide sweeps pay latency far past parity (32 cells:
/// 0.827 @ 18 ms). Fine-run coverage inside a probed cell is already
/// complete at 4 runs (drain-diag: p4=1.000) and the default keeps 8.
/// Explicit caller `nprobe` overrides; the per-run width sweep keeps the
/// trade measured.
const FILTERED_USER_CELL_NPROBE: usize = 4;
/// Cells the UNDRAINED probe may widen to under the near-tie slack,
/// COSINE columns only.
///
/// Bounds the one path with no measurement behind it: until the drain
/// stamps a width law, nothing has looked at this table's geometry, and
/// the shared one-cell default is calibrated for planted clusters.
/// Real embeddings need more — recall@10 0.623 -> 0.932 at 9.4M Cohere,
/// 0.367 -> 0.844 at 200K, both cosine — and the widening is bounded so
/// an undrained table cannot fan out across the grid while it waits for
/// `optimize()`. Non-cosine metrics keep the one-cell default: the
/// near-tie window is metric-sensitive, and under L2 it admits second
/// cells on decisive geometry (measured +100% warm p90 on synthetic
/// l2sq for zero recall gain). Drained serving never reads this: it
/// pins the stamped width.
const UNDRAINED_CELL_NPROBE_MAX: usize = 8;

// The admit window keeps the shared
// `manifest::RABITQ_ADMIT_CELL_SHORTLIST_FRACTION` (20%) slice of the
// ranked tagged cells for exact fp32 rescoring, floored by
// [`RABITQ_ADMIT_CELL_SHORTLIST_MIN`]. A cell's rank is its best fine
// centroid's 1-bit estimate, and every fine inside a kept cell is
// rescored exactly — so the window only has to land the exact-best cell
// (plus near-tie companions) *somewhere* inside it. 20% keeps the same
// coverage class as the recall-validated 48-of-256 window (post-drain
// recall matched the exact-everything scan at 0.995) while scaling with
// the ranked population — a fixed 48 under-covers larger grids (under
// 5% of 1024 cells). Applies identically to hidden cells and user
// commit fragments (one code path).

// The window floor is the shared
// `manifest::RABITQ_ADMIT_CELL_SHORTLIST_MIN` (48): below it the
// prefilter degenerates to scoring everything — identical to the exact
// path — and it is the validated absolute window at the 256-cell shapes,
// so small tables never see a narrower window than the measured one.

/// Minimum fine-ranked picks in the union cell selection used by the
/// non-default paths (filtered search, explicit caller nprobe). The fine
/// ranking's second pick closes the last coverage gap when the grid is
/// very coarse — measured at 10M/64c: fine p1 coverage 0.919 (union recall
/// landed exactly on it at 0.921) vs fine p2 coverage 0.997. An explicit
/// caller probe width larger than this takes precedence.
const UNION_FINE_PICKS_MIN: usize = 2;

/// Cell-probe floor for filtered (allow-set) queries over the hidden cell
/// index. The manifest's default routing (fine-first p=1) is calibrated
/// for unfiltered search, where fine p1 cell coverage measures 1.000; an
/// allow-set thins each cell's matching postings (~10% selectivity in the
/// bench), so the nearest *matching* neighbors spread past the top cell
/// and a narrow probe caps filtered recall well below the unfiltered
/// number. Consolidated cells make width nearly free under a filter
/// (allow-first shortlist + bounded rerank): width is nearly free
/// because the probe cost is carried by matching rows, not cells. The
/// 1M/256 sweep at 16-fine depth measured 6 cells → 0.873 @ 1.36 ms,
/// 128 → 0.940 @ 1.48 ms; the 10M/256 sweep measured 160 → 0.902 @
/// 4.16 ms, 224 → 0.933 @ 4.91 ms, 256 → 0.933 @ 5.16 ms. The full
/// grid buys the recall plateau for ~1 ms over the 128 default at 10M,
/// so filtered sweeps every cell — the residual loss is in-cell depth
/// ([`FILTERED_HIDDEN_FINE_NPROBE`]), not width. NOTE: absolute width
/// (= the whole pinned 256-cell grid); if the grid grows past it the
/// dial becomes a fraction.
const FILTERED_HIDDEN_CELL_NPROBE: usize = 256;

/// Fine-run probe depth inside each hidden cell for filtered queries.
/// The unfiltered default (8) is calibrated for top-10 neighbors, whose
/// fine-run coverage saturates at 4 (drain-diag p4 = 1.000); a filter's
/// nearest MATCHING rows sit at unfiltered rank ~k/selectivity and live
/// in deeper runs — the width sweep's 0.856 plateau across 6..16 cells
/// is in-cell loss, recovered by probing deeper, not wider.
const FILTERED_HIDDEN_FINE_NPROBE: usize = 16;

/// Fraction of the pooled warm survivors kept for the global exact rerank,
/// as a percent. The true top-10 sit within the top ~2-3% of the pool by
/// the 1-bit estimate (dummy-assign probe + placement model); 3% is the
/// recall-neutral cut versus a full rerank, and cutting below it drops true
/// neighbours (the #821 warm-recall inversion).
const GLOBAL_FINE_SHORTLIST_POOL_PCT: usize = 3;

/// Fold one probe's work tallies into the op's collector.
///
/// Three fan-out sites produce the same five tallies — the stamped scan
/// (as a [`ScanOutcome`], via [`ScanOutcome::work`]), the filtered scan
/// (as a [`ProbeTally`] directly), and the global-fine scan. All three
/// must price the same field set; the global-fine path once folded only
/// the CPU leg, which left its cells, candidates, cluster-index/block
/// ranges and rerank rows unpriced while the stamped path counted them.
/// One function, so a sixth tally cannot be wired up at only one site.
fn fold_probe_work(op_stats: &Option<Arc<OpStatsCollector>>, work: &ProbeTally) {
    let Some(stats) = op_stats else {
        return;
    };
    // Exhaustive on purpose: a field added to `ProbeTally` fails to
    // compile here until someone decides how it is priced.
    let ProbeTally {
        cells_scanned,
        candidates_scanned,
        ranges_requested,
        rows_reranked,
        kernel_cpu_ns,
    } = *work;
    stats.add_vector_scan(cells_scanned, candidates_scanned);
    // Request-shaped ranges only (cluster index + prefixes/blocks + Sq8
    // meta). Rerank rows are diagnostics; their cost rides the priced CPU
    // watermark.
    stats.add_planned_read_ranges(ranges_requested);
    stats.add_vector_rows_reranked(rows_reranked);
    stats.add_kernel_cpu_ns(kernel_cpu_ns);
}

/// Build the fine-cluster probe set, then refill globally (best score first)
/// toward `gated_target` postings. Candidates without a cell go to `scored`
/// for the flat (non-cell) path.
///
/// The floor's grouping key depends on `generation_of`:
///
/// * `Some(birth_versions)` — the hidden drain path. A drain wave writes one
///   packed superfile per shard, each spanning several cells, all sharing the
///   wave's `birth_version`. Keep `max(keep_floor, floor(keep_pct × runs))`
///   runs **per drain wave, pooled across every cell and shard that wave
///   wrote** — so depth scales with the wave's fine-run count. A freshly
///   drained delta wave keeps its share of the shortlist beside the large base
///   wave, yet read volume tracks the number of drain waves — not the
///   probed-cell count, which the older per-`(cell, superfile)` key multiplied
///   against.
/// * `None` — the user/pre-drain path. Keep the same proportional amount per
///   `(cell, superfile)`: an undrained cell's rows scatter across every commit
///   fragment, so each fragment of a selected cell is probed (accepted read
///   amplification), and a small fragment is not crowded out by a larger
///   sibling in the same cell.
fn gate_fine_candidates_by_fragment(
    candidates: Vec<(usize, u32, f32, Option<u32>, u64)>,
    selected: &HashSet<u32>,
    selected_ordered: &[u32],
    keep_floor: usize,
    keep_pct: f64,
    gated_target: u64,
    candidate_counts: &HashMap<(usize, u32), u64>,
    scored: &mut Vec<(usize, u32, f32)>,
    generation_of: Option<&[u64]>,
    extension_depth: Option<(&HashSet<u32>, usize)>,
) -> Vec<(usize, u32, f32)> {
    // Fine runs kept per group scale with the group's size: a fraction of its
    // fine-cluster count, never below the floor. So large cells (more fine
    // clusters) are probed proportionally deeper while small cells hold at the
    // floor.
    //
    // `extension_depth`: #515 serve-window extension cells and their bounded
    // floor. On the law-pinned arm `keep_floor` is MAX (a probed law cell is
    // read in full — that coverage is what the law certified), but cells the
    // serve window added past the law's width are evidence picks, not law
    // picks: they keep the bounded pre-pin depth so extending the served set
    // never buys whole-cell reads. Only the per-`(cell, fragment)` arm
    // consults it — the wave-pooled arm's depth is already bounded per wave.
    let fine_keep = |available: usize, floor: usize| -> usize {
        ((keep_pct * available as f64).floor() as usize)
            .max(floor)
            .max(1)
            .min(available)
    };
    // Shared global refill: append best-scored leftovers until the shortlist
    // holds `gated_target` postings.
    let refill = |mut gated: Vec<(usize, u32, f32)>,
                  mut remaining: Vec<(usize, u32, f32, u64)>|
     -> Vec<(usize, u32, f32)> {
        let mut postings: u64 = gated
            .iter()
            .map(|(si, cluster, _)| candidate_counts.get(&(*si, *cluster)).copied().unwrap_or(0))
            .sum();
        if postings < gated_target {
            remaining.sort_unstable_by(|a, b| {
                a.2.partial_cmp(&b.2)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
            });
            for (si, cluster, score, count) in remaining {
                gated.push((si, cluster, score));
                postings += count;
                if postings >= gated_target {
                    break;
                }
            }
        }
        gated
    };
    if let Some(gen_of) = generation_of {
        // Pool a drain wave's fine runs across all its cells and shards, keyed
        // by `birth_version`, and keep the closest `fine_keep(runs)` per wave.
        let mut fine_by_generation: HashMap<u64, Vec<(usize, u32, f32, u64)>> = HashMap::new();
        for (si, cluster, score, cell, count) in candidates {
            match cell {
                Some(cell) if selected.contains(&cell) => {
                    let generation = gen_of.get(si).copied().unwrap_or(0);
                    fine_by_generation
                        .entry(generation)
                        .or_default()
                        .push((si, cluster, score, count));
                }
                Some(_) => {}
                None => scored.push((si, cluster, score)),
            }
        }
        let mut gated = Vec::new();
        let mut remaining = Vec::new();
        let mut generations: Vec<u64> = fine_by_generation.keys().copied().collect();
        generations.sort_unstable();
        for generation in generations {
            let Some(mut fine) = fine_by_generation.remove(&generation) else {
                continue;
            };
            fine.sort_unstable_by(|a, b| {
                a.2.partial_cmp(&b.2)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
            });
            let keep = fine_keep(fine.len(), keep_floor);
            let tail = fine.split_off(keep);
            gated.extend(
                fine.into_iter()
                    .map(|(si, cluster, score, _)| (si, cluster, score)),
            );
            remaining.extend(tail);
        }
        return refill(gated, remaining);
    }
    let mut fine_by_fragment: HashMap<(u32, usize), Vec<(u32, f32, u64)>> = HashMap::new();
    for (si, cluster, score, cell, count) in candidates {
        match cell {
            Some(cell) if selected.contains(&cell) => fine_by_fragment
                .entry((cell, si))
                .or_default()
                .push((cluster, score, count)),
            Some(_) => {}
            None => scored.push((si, cluster, score)),
        }
    }
    let mut gated = Vec::new();
    let mut remaining = Vec::new();
    for &cell in selected_ordered {
        let cell_floor = match extension_depth {
            Some((extension, depth)) if extension.contains(&cell) => depth,
            _ => keep_floor,
        };
        let mut fragment_ids: Vec<usize> = fine_by_fragment
            .keys()
            .filter_map(|(candidate_cell, si)| (*candidate_cell == cell).then_some(*si))
            .collect();
        fragment_ids.sort_unstable();
        for si in fragment_ids {
            let Some(mut fine) = fine_by_fragment.remove(&(cell, si)) else {
                continue;
            };
            fine.sort_unstable_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let keep = fine_keep(fine.len(), cell_floor);
            let tail = fine.split_off(keep);
            gated.extend(
                fine.into_iter()
                    .map(|(cluster, score, _)| (si, cluster, score)),
            );
            remaining.extend(
                tail.into_iter()
                    .map(|(cluster, score, count)| (si, cluster, score, count)),
            );
        }
    }
    refill(gated, remaining)
}

/// Rank cells by their best (minimum) fine-run score among the query's
/// candidates — the fine-centroid cell ranking. Ascending score, ties broken
/// by lower cell id; cells with no candidate fine run are absent (they hold
/// no committed rows for this query's fan-out and cannot be probed anyway).
fn cells_ranked_by_fine_score(
    candidates: &[(usize, u32, f32, Option<u32>, u64)],
) -> Vec<(u32, f32)> {
    let mut best: HashMap<u32, f32> = HashMap::new();
    for &(_, _, score, cell, _) in candidates {
        if let Some(cell) = cell {
            best.entry(cell)
                .and_modify(|s| *s = s.min(score))
                .or_insert(score);
        }
    }
    let mut ranked: Vec<(u32, f32)> = best.into_iter().collect();
    ranked.sort_unstable_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked
}

/// Rows a summary cell indexes: the sum of its fine-cluster counts.
fn cell_rows(cell: &CellVectorSummary) -> u64 {
    cell.clusters.rows()
}

/// Whether an in-place split retired this cell of `superfile_id`. Its
/// on-disk blocks are dead; the split's successor cells hold the live rows.
fn cell_is_superseded(
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
    superfile_id: Uuid,
    cell_id: Option<u32>,
) -> bool {
    cell_id.is_some_and(|id| {
        superseded
            .get(&superfile_id)
            .is_some_and(|s| s.contains(&id))
    })
}

/// The stamped width law at `k`, or `None` when it is absent or no wider
/// than the one-cell default.
fn stamped_law_width(routing: Option<CellRoutingParams>, k: usize) -> Option<usize> {
    routing
        .and_then(|r| r.width_for_k_at(k))
        .filter(|w| *w > LAW_WIDTH_WITHIN_DEFAULT)
}

/// Fine runs per cell group the filtered hidden search keeps: the filtered
/// floor, raised by the stamped fine-depth law.
fn filtered_fine_floor(routing: CellRoutingParams, k: usize) -> usize {
    routing
        .fine_nprobe
        .max(FILTERED_HIDDEN_FINE_NPROBE)
        .max(routing.fine_for_k_at(k).unwrap_or(0))
}

/// Rows the routed filtered search on the hidden index reads when a width
/// law is stamped: `law_width` whole cells, at the average cell size of
/// `postings_by_cell` (rows per cell, over the superfiles holding matches).
fn law_read_rows(postings_by_cell: &HashMap<u32, u64>, law_width: usize) -> u64 {
    let cells = postings_by_cell.len();
    if cells == 0 {
        return 0;
    }
    let rows: u64 = postings_by_cell.values().sum();
    rows.div_ceil(cells as u64)
        .saturating_mul(law_width.min(cells) as u64)
}

/// Rows the routed filtered search on the hidden index reads when no width
/// law is stamped. It keeps the `fine_floor` nearest fine runs per drain
/// wave, pooled across the wave's cells (see
/// `gate_fine_candidates_by_fragment`), so it reads about `fine_floor`
/// average-size runs per wave, over the superfiles holding matches.
fn wave_read_rows(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    allow: &HashMap<SuperfileUri, Arc<RoaringBitmap>>,
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
    fine_floor: usize,
) -> u64 {
    // (fine runs, rows) per drain wave.
    let mut waves: HashMap<u64, (u64, u64)> = HashMap::new();
    for entry in superfiles.iter().filter(|e| allow.contains_key(&e.uri)) {
        let Some(summary) = entry.vector_summary.get(&column) else {
            continue;
        };
        let wave = waves.entry(entry.birth_version).or_default();
        for cell in &summary.cells {
            if !cell_is_superseded(superseded, entry.superfile_id, cell.cell_id) {
                wave.0 += u64::from(cell.clusters.n_cent);
                wave.1 += cell_rows(cell);
            }
        }
    }
    waves
        .values()
        .filter(|(runs, _)| *runs > 0)
        .map(|&(runs, rows)| {
            let keep = (fine_floor as u64).min(runs);
            rows.saturating_mul(keep).div_ceil(runs)
        })
        .sum()
}

/// A live (not superseded) summary cell of a superfile that holds allowed
/// rows, from [`allowed_cells`].
struct AllowedCell {
    /// Index into the fan-out's superfile list.
    superfile: usize,
    cell_id: Option<u32>,
    /// First flat cluster id of the cell.
    flat_base: u32,
    /// Fine clusters in the cell.
    n_cent: u32,
    /// Rows the cell indexes.
    rows: u64,
    /// Allowed rows in the cell.
    matches: u64,
}

/// Every live cell of each superfile in `allow`, with its allowed row
/// count. `None` when a summary is missing, so the caller routes as usual.
///
/// A cell's file-local ids follow the cells in directory order, as the
/// summary lists them, and its flat cluster ids follow the same order (see
/// `score_fine_candidates`).
fn allowed_cells(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    allow: &HashMap<SuperfileUri, Arc<RoaringBitmap>>,
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
) -> Option<Vec<AllowedCell>> {
    let mut cells = Vec::new();
    for (si, entry) in superfiles.iter().enumerate() {
        let Some(bm) = allow.get(&entry.uri) else {
            continue;
        };
        let summary = entry.vector_summary.get(&column)?;
        let mut doc_base = 0u32;
        let mut flat_base = 0u32;
        for cell in &summary.cells {
            let rows = cell_rows(cell);
            let doc_end = doc_base.checked_add(u32::try_from(rows).ok()?)?;
            let n_cent = cell.clusters.n_cent;
            if !cell_is_superseded(superseded, entry.superfile_id, cell.cell_id) {
                cells.push(AllowedCell {
                    superfile: si,
                    cell_id: cell.cell_id,
                    flat_base,
                    n_cent,
                    rows,
                    matches: bm.range_cardinality(doc_base..doc_end),
                });
            }
            doc_base = doc_end;
            flat_base = flat_base.saturating_add(n_cent);
        }
    }
    Some(cells)
}

/// Allowed rows per cell id, summed over superfiles. Cells without an
/// allowed row are left out.
fn matching_rows_by_cell(cells: &[AllowedCell]) -> HashMap<u32, u64> {
    let mut by_cell = HashMap::new();
    for cell in cells.iter().filter(|c| c.matches > 0) {
        if let Some(id) = cell.cell_id {
            *by_cell.entry(id).or_default() += cell.matches;
        }
    }
    by_cell
}

/// returns the k value that a filtered vector search should use. This is needed
/// because in case of filtered vector searches, each cell has less matches
/// compared to an unfiltered vector search. To account for this, the `k` is scaled
/// based on the selectivity of a filter. A sparse filter ( 0.1% - 1 match for
/// every 1000 rows) causes a greater increase in k ( 1000 ). A dense filter ( 10% -
/// 10 results every 100 rows) causes a smaller increase in k ( 10 ).
fn filtered_k(k: usize, matches: u64, rows: u64) -> usize {
    if matches == 0 {
        return k;
    }
    let scaled = (k as u64).saturating_mul(rows).div_ceil(matches);
    usize::try_from(scaled).unwrap_or(usize::MAX).max(k)
}

/// Hits to ask for so that, at `pass_rate`, about `k` x [`CHECK_HITS_SLACK`]
/// of them pass. At least `k`; the float-to-int cast saturates.
fn hits_for_pass_rate(k: usize, pass_rate: f64) -> usize {
    ((k as f64 / pass_rate * CHECK_HITS_SLACK).ceil() as usize).max(k)
}

/// The hits the next check round asks for, after a round that asked for
/// `want`, got `returned` and found `passed < k` of them kept; `None` gives
/// up. It gives up when another round cannot help (the index returned fewer
/// hits than asked, or `want` already covers every row) or would cost too
/// much (the pass rate is below `share ÷ CHECK_HITS_GIVE_UP_FACTOR`, so the
/// rows near the query are mostly filtered out). Otherwise it asks for
/// enough hits at the pass rate seen, less one pass so a lucky round does
/// not undersize the next, and at least double, so rounds stay few.
fn next_check_want(
    k: usize,
    want: usize,
    returned: usize,
    passed: usize,
    share: f64,
    max_want: usize,
) -> Option<usize> {
    let pass_rate = passed as f64 / returned.max(1) as f64;
    if returned < want || want >= max_want || pass_rate < share / CHECK_HITS_GIVE_UP_FACTOR {
        return None;
    }
    let cautious_rate = passed.saturating_sub(1).max(1) as f64 / returned as f64;
    Some(
        hits_for_pass_rate(k, cautious_rate)
            .max(want.saturating_mul(2))
            .min(max_want),
    )
}

/// Each cell that gave a hit, and whether the filter kept any of its hits.
/// `cells[i]` is hit i's cell (see [`hit_cells`]) and `passed[i]` whether
/// the filter kept it; a hit in an untagged cell names no cell.
fn cell_passes(cells: &[Option<u32>], passed: &[bool]) -> HashMap<u32, bool> {
    let mut by_cell: HashMap<u32, bool> = HashMap::new();
    for (cell, &pass) in cells.iter().zip(passed) {
        if let Some(cell) = cell {
            *by_cell.entry(*cell).or_default() |= pass;
        }
    }
    by_cell
}

/// The cell of each hit, from `layout`. `None` for a hit in an untagged or
/// superseded cell, or in a superfile outside `layout`.
fn hit_cells(hits: &[SuperfileHit], layout: &CellLayout) -> Vec<Option<u32>> {
    let by_uri: HashMap<SuperfileUri, &[(Option<u32>, Range<u32>)]> = layout
        .iter()
        .map(|(uri, cells)| (*uri, cells.as_slice()))
        .collect();
    hits.iter()
        .map(|hit| {
            by_uri
                .get(&hit.superfile)?
                .iter()
                .find(|(_, rows)| rows.contains(&hit.local_doc_id))?
                .0
        })
        .collect()
}

/// The k a filtered query reads the width and depth laws at:
/// [`filtered_k`] over `matching` (allowed rows per cell) and every live
/// row of `superfiles`. Each drain wave puts its rows into the same cells,
/// so a superfile without matches still fills the cells the search reads.
fn filtered_route_k(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
    matching: &HashMap<u32, u64>,
    k: usize,
) -> usize {
    let (all_rows, _) = postings_by_cell_from_summaries(superfiles, column, None, superseded);
    filtered_k(k, matching.values().sum(), all_rows.values().sum())
}

/// Every fine cluster of each cell that holds an allowed row, as
/// `(superfile index, flat cluster)`. `None` when those cells hold more
/// than `max_rows` rows, so the caller routes as usual.
fn matching_cell_clusters(cells: &[AllowedCell], max_rows: u64) -> Option<Vec<(usize, u32)>> {
    let mut clusters = Vec::new();
    let mut read_rows = 0u64;
    for cell in cells.iter().filter(|c| c.matches > 0) {
        read_rows += cell.rows;
        if read_rows > max_rows {
            return None;
        }
        let end = cell.flat_base.saturating_add(cell.n_cent);
        clusters.extend((cell.flat_base..end).map(|c| (cell.superfile, c)));
    }
    Some(clusters)
}

/// Sum indexed row counts per cell from manifest vector summaries — no
/// distance work. Drives posting-widen and "does this cell exist?" checks
/// before fine centroid scoring.
fn postings_by_cell_from_summaries(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    allow: Option<&HashMap<SuperfileUri, Arc<RoaringBitmap>>>,
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
) -> (HashMap<u32, u64>, bool) {
    let mut postings: HashMap<u32, u64> = HashMap::new();
    let mut any_tagged = false;
    for entry in superfiles {
        if allow.is_some_and(|m| !m.contains_key(&entry.uri)) {
            continue;
        }
        let Some(vs) = entry.vector_summary.get(&column) else {
            continue;
        };
        for cell in &vs.cells {
            let Some(cell_id) = cell.cell_id else {
                continue;
            };
            // Superseded cells are never routed to, scored, or fetched.
            if cell_is_superseded(superseded, entry.superfile_id, Some(cell_id)) {
                continue;
            }
            any_tagged = true;
            *postings.entry(cell_id).or_default() += cell_rows(cell);
        }
    }
    (postings, any_tagged)
}

/// Each superfile's cells in summary order, with the local ids each holds:
/// a superfile's rows follow its cells in that order (see [`allowed_cells`]).
/// A superseded cell names no cell, as the search never reads it.
type CellLayout = Vec<(SuperfileUri, Vec<(Option<u32>, Range<u32>)>)>;

/// The [`CellLayout`] of `superfiles` for `column`, off the summaries alone,
/// so no superfile is opened. A superfile with no summary for `column` is
/// absent. `None` when a superfile's cells hold more rows than a local id
/// can number.
fn cell_layout(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
) -> Option<CellLayout> {
    let mut layout = Vec::new();
    for entry in superfiles {
        let Some(summary) = entry.vector_summary.get(&column) else {
            continue;
        };
        let mut cells = Vec::with_capacity(summary.cells.len());
        let mut doc_base = 0u32;
        for cell in &summary.cells {
            let doc_end = doc_base.checked_add(u32::try_from(cell_rows(cell)).ok()?)?;
            let cell_id = cell
                .cell_id
                .filter(|_| !cell_is_superseded(superseded, entry.superfile_id, cell.cell_id));
            cells.push((cell_id, doc_base..doc_end));
            doc_base = doc_end;
        }
        layout.push((entry.uri, cells));
    }
    Some(layout)
}

/// Every row of `layout`, by superfile, except the rows of the cells in
/// `left_out`. A superfile with no row left is absent, which the search
/// reads as no admitted row.
fn indexed_rows_outside(
    layout: &CellLayout,
    left_out: &HashSet<u32>,
) -> HashMap<SuperfileUri, Arc<RoaringBitmap>> {
    let mut rows = HashMap::new();
    for (uri, cells) in layout {
        let mut bm = RoaringBitmap::new();
        for (cell_id, cell_rows) in cells {
            if !cell_id.is_some_and(|id| left_out.contains(&id)) {
                bm.insert_range(cell_rows.clone());
            }
        }
        if !bm.is_empty() {
            rows.insert(*uri, Arc::new(bm));
        }
    }
    rows
}

/// Where each of `cells` keeps its rows in `layout`: per superfile, in
/// layout order, the local ids it holds. A cell with no row is absent.
fn cell_row_ranges(
    layout: &CellLayout,
    cells: &HashSet<u32>,
) -> HashMap<u32, Vec<(SuperfileUri, Range<u32>)>> {
    let mut ranges: HashMap<u32, Vec<(SuperfileUri, Range<u32>)>> = HashMap::new();
    for (uri, layout_cells) in layout {
        for (cell_id, cell_rows) in layout_cells {
            if let Some(id) = cell_id.filter(|id| cells.contains(id))
                && !cell_rows.is_empty()
            {
                ranges
                    .entry(id)
                    .or_default()
                    .push((*uri, cell_rows.clone()));
            }
        }
    }
    ranges
}

/// Up to `n` rows of a cell laid out as `ranges`, spread evenly over all of
/// them (every row when the cell has `n` or fewer), as hits to check
/// against a filter; their scores are unused. Spread rather than the first
/// `n`: a cell's rows run oldest superfile first, so a filter on time would
/// fail a prefix of them.
fn spread_row_hits(ranges: &[(SuperfileUri, Range<u32>)], n: usize) -> Vec<SuperfileHit> {
    let total: usize = ranges.iter().map(|(_, rows)| rows.len()).sum();
    let step = total.div_ceil(n.max(1)).max(1);
    ranges
        .iter()
        .flat_map(|(uri, rows)| {
            rows.clone().map(move |local_doc_id| SuperfileHit {
                superfile: *uri,
                local_doc_id,
                score: 0.0,
                stable_id: None,
            })
        })
        .step_by(step)
        .collect()
}

/// 1-bit admit window for `ranked_cells` distinct tagged cells: the
/// write-side
/// [`crate::supertable::manifest::RABITQ_ADMIT_CELL_SHORTLIST_FRACTION`]
/// slice of the ranked population, floored by
/// [`RABITQ_ADMIT_CELL_SHORTLIST_MIN`] — the same window pre-#515
/// serving always used. This is only round 0 of admission: on the
/// law-served default path the #515 self-measured admit loop
/// ([`admit_extension_round`]) extends it from the query's own
/// evidence, with no query-side fraction of its own.
fn admit_shortlist_window(ranked_cells: usize) -> usize {
    let scaled = (ranked_cells as f64 * RABITQ_ADMIT_CELL_SHORTLIST_FRACTION).ceil() as usize;
    scaled.max(RABITQ_ADMIT_CELL_SHORTLIST_MIN)
}

/// One round of the #515 self-measured admit extension: which
/// not-yet-admitted cells could plausibly hold an exact fine score
/// inside the serve window, judged by their 1-bit estimate shifted by
/// the most favorable estimate-to-exact residual OBSERVED ON THIS
/// QUERY. The shift is an empirical extrapolation, not a proven
/// over-admit bound: the residual is SIGNED and measured only on the
/// already-scored (best-estimate) cells, so a distant truth cell whose
/// estimate is unusually pessimistic can sit outside the extension —
/// the measured under-admit tail (the #515 diag reads 99% full admit
/// coverage, not 100%). What does hold: the stamped width stays a
/// served floor, so admission is expected/measured ≥ the stamped-width
/// baseline, never below it. Decisive geometry: estimates cliff,
/// nothing qualifies, admission stays at the write window. Flat-scored
/// queries (question-vs-passage retrieval): the tie run qualifies and
/// admission follows the evidence. The caller iterates — newly
/// admitted cells' exact scores tighten/widen the measurement — until
/// a round admits nothing; each round admits ≥ 1 new cell, so
/// termination is bounded by the populated-cell count.
fn admit_extension_round(
    admit_ranking: &[(u32, f32)],
    admitted: &HashSet<u32>,
    exact_best_by_cell: &HashMap<u32, f32>,
    serve_threshold: f32,
) -> Vec<u32> {
    let mut residual_floor = f32::INFINITY;
    for (cell, estimate) in admit_ranking {
        if let Some(exact) = exact_best_by_cell.get(cell) {
            residual_floor = residual_floor.min(exact - estimate);
        }
    }
    if !residual_floor.is_finite() {
        return Vec::new();
    }
    admit_ranking
        .iter()
        .filter(|(cell, _)| !admitted.contains(cell))
        .filter(|(_, estimate)| estimate + residual_floor <= serve_threshold)
        .map(|(cell, _)| *cell)
        .collect()
}

/// Cell selection for the law-served DEFAULT arm (#515): the stamped
/// width is a SERVED FLOOR — the drain certified that many cells are
/// needed for its coverage target, and serving fewer would break the
/// law contract (planted-neighbor tests pin exactly the case where
/// truth spans cells whose fine scores are not tied). Past the floor,
/// selection follows the exact-fine ranking while the query's own
/// scores stay inside the serve window; those extension cells are read
/// at the bounded pre-pin depth (cells inside the floor keep
/// whole-cell depth — that is what the walk certified). Returns the
/// served cells in probe order (grid picks first, then fine) plus the
/// extension set.
fn law_floor_serve_selection(
    fine_ranked: &[(u32, f32)],
    grid_cells: &[u32],
    fine_base: usize,
    serve_threshold: f32,
) -> (Vec<u32>, HashSet<u32>) {
    let fine_cells: Vec<u32> = fine_ranked
        .iter()
        .enumerate()
        .take_while(|(rank, (_, score))| *rank < fine_base || *score <= serve_threshold)
        .map(|(_, (cell, _))| *cell)
        .collect();
    let extension: HashSet<u32> = fine_cells
        .iter()
        .skip(fine_base)
        .copied()
        .filter(|cell| !grid_cells.contains(cell))
        .collect();
    (union_cell_selection(grid_cells, &fine_cells), extension)
}

/// One admit fine-centroid candidate:
/// `(superfile index, flat cluster id, score, cell id, indexed doc count)`.
type FineCandidate = (usize, u32, f32, Option<u32>, u64);

/// A summary cell selected for exact scoring whose fp32 centroids were
/// dropped at hydration (`summary_centroids_from_superfiles`): its exact
/// scores are read from the superfile's on-disk centroid region through
/// the reader cache instead.
struct DeferredCellRescore {
    si: usize,
    cell_id: Option<u32>,
    flat_base: u32,
}

// Stripped summary cells (fp32 dropped at hydration) always DEFER to an
// exact rescore — 1-bit estimates in routing measurably cost recall
// (filtered measured 0.722 against the 0.95 bar when the user path ranked
// on estimates). The rescore is cheap in both regimes: hidden manifests
// read the slow-CAS centroid-section spill; user manifests hydrate fp32
// once per generation from the FULL manifest parts (the user table's
// content-addressed fp32 store). See `rescore_deferred_cells`.

/// Validate one superfile's vector summary for `column` (present,
/// non-empty, dims matching the query) and hand it back. Shared by the
/// prefilter and exact passes of [`score_fine_candidates`].
fn eligible_summary<'e>(
    entry: &'e SuperfileEntry,
    column: &str,
    column_id: Option<FieldId>,
    query_dim: usize,
) -> Result<Option<&'e VectorSummary>, QueryError> {
    // A file written before the column existed holds no vectors for it
    // and contributes nothing; a file that declares the column and has no
    // summary is a malformed build.
    if column_id.is_some_and(|id| !entry.holds_vector_column(id)) {
        return Ok(None);
    }
    match column_id.and_then(|id| entry.vector_summary.get(&id)) {
        Some(vs) if !vs.cells.is_empty() => {
            for cell in &vs.cells {
                if cell.clusters.dim as usize != query_dim {
                    return Err(QueryError::Internal(format!(
                        "vector summary dimension {} for column `{column}` on superfile {} \
                         does not match query dimension {query_dim}",
                        cell.clusters.dim, entry.superfile_id,
                    )));
                }
            }
            Ok(Some(vs))
        }
        Some(_) => Err(QueryError::Internal(format!(
            "superfile {} has no cluster centroids in its vector summary for \
             column `{column}` — malformed build; refusing to degrade to a \
             blind per-superfile probe",
            entry.superfile_id
        ))),
        None => Err(QueryError::Internal(format!(
            "superfile {} has no vector summary for column `{column}` — \
             malformed build; refusing to degrade to a blind per-superfile \
             probe",
            entry.superfile_id
        ))),
    }
}

/// Rank every eligible tagged cell by its best ESTIMATED fine-centroid
/// score (1-bit XOR+popcount over the summary codes), ascending —
/// better first, ties on lower cell id. The estimates never leave the
/// admit stage: they bound which cells get exact-scored, and (#515)
/// they carry the self-measured admit extension — the caller compares
/// them against exact scores it already computed to measure this
/// table's estimate-to-exact residual per query.
fn estimate_admit_ranking(
    superfiles: &[Arc<SuperfileEntry>],
    column: &str,
    column_id: Option<FieldId>,
    query_len: usize,
    metric: Metric,
    admit_q: &RabitqAdmitQuery,
    allow: Option<&HashMap<SuperfileUri, Arc<RoaringBitmap>>>,
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
) -> Result<Vec<(u32, f32)>, QueryError> {
    let eligible = |entry: &Arc<SuperfileEntry>| allow.is_none_or(|m| m.contains_key(&entry.uri));
    let is_superseded = |entry: &Arc<SuperfileEntry>, cell_id: u32| {
        cell_is_superseded(superseded, entry.superfile_id, Some(cell_id))
    };
    let mut cell_best: HashMap<u32, f32> = HashMap::new();
    for entry in superfiles.iter().filter(|e| eligible(e)) {
        let Some(vs) = eligible_summary(entry, column, column_id, query_len)? else {
            continue;
        };
        for cell in &vs.cells {
            let Some(cell_id) = cell.cell_id else {
                continue;
            };
            if is_superseded(entry, cell_id) {
                continue;
            }
            let Some(est) = cell.clusters.estimate_min_admit_score(metric, admit_q) else {
                continue;
            };
            cell_best
                .entry(cell_id)
                .and_modify(|best| {
                    if est < *best {
                        *best = est;
                    }
                })
                .or_insert(est);
        }
    }
    let mut ranked: Vec<(u32, f32)> = cell_best.into_iter().collect();
    ranked.sort_unstable_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(ranked)
}

/// Score fine IVF centroids in the eligible superfile summaries.
///
/// With `admit` set (an explicit admitted-cell set), the exact fp32
/// scan skips instances outside that set; the caller owns admission
/// (write-window slice of [`estimate_admit_ranking`] plus grid picks,
/// extended by the #515 self-measured admit loop). Every *emitted*
/// score is exact fp32, so routing and near-tie logic never see 1-bit
/// noise. Untagged (`cell_id: None`) summaries are exact-scored when
/// `include_untagged` is set — round 0 only, so admit-extension rounds
/// never re-emit them.
fn score_fine_candidates(
    superfiles: &[Arc<SuperfileEntry>],
    column: &str,
    column_id: Option<FieldId>,
    query: &[f32],
    metric: Metric,
    admit: Option<&HashSet<u32>>,
    include_untagged: bool,
    allow: Option<&HashMap<SuperfileUri, Arc<RoaringBitmap>>>,
    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
) -> Result<(Vec<FineCandidate>, Vec<DeferredCellRescore>), QueryError> {
    let eligible = |entry: &Arc<SuperfileEntry>| allow.is_none_or(|m| m.contains_key(&entry.uri));
    // A cell superseded by an in-place split carries dead on-disk blocks. Skip
    // it in both the admit shortlist and the scoring/defer loop below, so its
    // blocks are never fine-scored, gated, or fetched — the same guard
    // `postings_by_cell_from_summaries` applies to routing. The split's
    // successor cells hold the live rows.
    let is_superseded = |entry: &Arc<SuperfileEntry>, cell_id: u32| {
        cell_is_superseded(superseded, entry.superfile_id, Some(cell_id))
    };
    let shortlist: Option<&HashSet<u32>> = admit;

    let mut candidates: Vec<FineCandidate> = Vec::new();
    let mut deferred: Vec<DeferredCellRescore> = Vec::new();
    for (si, entry) in superfiles.iter().enumerate() {
        if !eligible(entry) {
            continue;
        }
        let Some(vs) = eligible_summary(entry, column, column_id, query.len())? else {
            continue;
        };
        let mut flat_base = 0u32;
        for cell in &vs.cells {
            // Flat cluster ids must stay identical whether or not a cell is
            // skipped, so flat_base always advances.
            let skipped = cell.cell_id.is_some_and(|cid| is_superseded(entry, cid))
                || (cell.cell_id.is_none() && !include_untagged)
                || shortlist
                    .is_some_and(|keep| cell.cell_id.is_some_and(|cid| !keep.contains(&cid)));
            if !skipped {
                if cell.clusters.vectors_resident() {
                    cell.clusters
                        .score_clusters_into(metric, query, |local, score| {
                            let count = cell
                                .clusters
                                .counts
                                .get(local as usize)
                                .copied()
                                .unwrap_or(0) as u64;
                            candidates.push((si, flat_base + local, score, cell.cell_id, count));
                        });
                } else {
                    deferred.push(DeferredCellRescore {
                        si,
                        cell_id: cell.cell_id,
                        flat_base,
                    });
                }
            }
            flat_base = flat_base.saturating_add(cell.clusters.n_cent);
        }
    }
    Ok((candidates, deferred))
}

/// Union of the grid-ranked and fine-ranked cell selections, in probe
/// priority order: grid picks first, then fine picks not already selected.
///
/// The two rankings fail in opposite regimes, so probing their union holds
/// the coverage floor at every measured scale. Small cells make fine
/// centroids noisy — grid ranking wins. Large cells make the single grid
/// centroid a poor proxy — fine ranking wins. Used for filtered search and
/// explicit caller `nprobe`; default unfiltered stays fine-first.
fn union_cell_selection(grid: &[u32], fine: &[u32]) -> Vec<u32> {
    let mut selected: Vec<u32> = Vec::with_capacity(grid.len() + fine.len());
    for &cell in grid.iter().chain(fine) {
        if !selected.contains(&cell) {
            selected.push(cell);
        }
    }
    selected
}

/// In-memory centroid router: an HNSW over the pooled fp32 fine centroids,
/// used by `ivf_router = centroid_graph` to select the top-`fanout` clusters
/// globally, bypassing the grid. Experimental, validation-grade — built from
/// the resident centroid section and cached per manifest generation (see
/// [`StampedCentroidRouter`]). Each distinct centroid is one graph node, which
/// maps to every `(superfile index, flat cluster id)` holding rows of it: a
/// cluster that grows over several superfiles is one node to the search.
pub(crate) struct CentroidRouterGraph {
    scorer: crate::superfile::vector::hnsw::Fp32Scorer,
    graph: Arc<crate::superfile::vector::hnsw::Hnsw>,
    /// The clusters each selected node is read from.
    pub(crate) clusters: NodeClusters,
    /// Graph nodes that are not holes: the total selectable centroids, which
    /// sizes the fanout ladder and caps a query's fanout.
    pub(crate) live_nodes: usize,
    /// The column metric the scorer ranks by — set at build and reproduced on
    /// load. The query is transformed into the same space before the walk
    /// ([`gfc_prepare_for_metric`]), so build-time and query-time scoring agree.
    metric: Metric,
    /// Set when the graph came from its stored base and steps, so the next
    /// version can start from this one.
    stored: Option<fine_graph_follow::Loaded>,
    /// The centroid id of each cluster, by superfile, when the graph was
    /// loaded: the next load reads only superfiles missing here.
    centroid_ids: HashMap<Uuid, SuperfileCentroidIds>,
}

/// Each flat cluster of a superfile with its [`centroid_content_id`].
type SuperfileCentroidIds = Arc<Vec<(u32, Uuid)>>;

/// The `(superfile index, per-superfile flat cluster)` entries behind each node
/// of a router graph. A hole has none.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct NodeClusters {
    /// Where each node's entries end in `entries`; they start where the node
    /// before ends.
    ends: Vec<usize>,
    entries: Vec<(usize, u32)>,
}

impl NodeClusters {
    /// Add the next node's entries.
    fn push(&mut self, clusters: &[(usize, u32)]) {
        self.entries.extend_from_slice(clusters);
        self.ends.push(self.entries.len());
    }

    /// The entries of `node`, none for a node past the last.
    pub(crate) fn of(&self, node: u32) -> &[(usize, u32)] {
        let node = node as usize;
        let Some(&end) = self.ends.get(node) else {
            return &[];
        };
        let start = node.checked_sub(1).map_or(0, |before| self.ends[before]);
        &self.entries[start..end]
    }
}

/// Distinct centroids in the order they were first added, each with the
/// clusters that hold it.
#[derive(Default)]
struct DistinctCentroids {
    index: HashMap<Uuid, usize>,
    ids: Vec<Uuid>,
    /// Prepared for the column's metric.
    vecs: Vec<Vec<f32>>,
    clusters: Vec<Vec<(usize, u32)>>,
}

impl DistinctCentroids {
    /// Add the clusters of superfile `si`, as `(flat cluster, centroid)`.
    fn add(&mut self, si: usize, metric: Metric, mut clusters: Vec<(u32, Vec<f32>)>) {
        let ids = prepare_centroids(metric, &mut clusters);
        for ((flat, vec), id) in clusters.into_iter().zip(ids) {
            let at = *self.index.entry(id).or_insert(self.ids.len());
            if at == self.ids.len() {
                self.ids.push(id);
                self.vecs.push(vec);
                self.clusters.push(Vec::new());
            }
            self.clusters[at].push((si, flat));
        }
    }
}

/// Prepare each centroid for `metric` and return its id.
fn prepare_centroids(metric: Metric, clusters: &mut [(u32, Vec<f32>)]) -> Vec<Uuid> {
    clusters
        .par_iter_mut()
        .map(|(_, vec)| {
            gfc_prepare_for_metric(metric, vec);
            centroid_content_id(vec)
        })
        .collect()
}

/// A [`CentroidRouterGraph`] stamped with the `(generation, column)` its nodes
/// were built for: the hidden manifest generation (`manifest_id`) and the
/// vector column the graph indexes. The load site reuses the entry only when
/// BOTH match the query's own pinned manifest generation and queried column,
/// and rebuilds otherwise. The generation covers structural change — a drain
/// or compaction advances it and renumbers the fine clusters, so an entry
/// stamped at an older generation (including a stale in-flight build that
/// stored late) is rejected and rebuilt. The column covers the shared slot: a
/// table with several vector columns caches through the one slot, and a graph
/// built for column A carries A's flat cluster ids, so it must never serve a
/// query on column B.
pub(crate) struct StampedCentroidRouter {
    pub(crate) generation: u64,
    pub(crate) column: String,
    pub(crate) graph: CentroidRouterGraph,
}

/// Drain-side placement over the centroid-router HNSW: the graph plus a
/// node -> global-cell map. Built by
/// [`SupertableReader::build_global_fine_assign_router`] from the pre-commit
/// manifest and shared read-only across the per-row assign. Placing a row in
/// the cell of its nearest fine centroid (found by walking this graph) matches
/// how queries route (they walk the same graph), so placement and routing agree
/// at every scale.
pub(crate) struct FineAssignRouter {
    router: Arc<StampedCentroidRouter>,
    /// `node_to_cell[node]` = global cell owning graph node `node`; `u32::MAX`
    /// for a node whose cell could not be resolved (skipped at assign time).
    node_to_cell: Vec<u32>,
    /// Where each live cell's stored centroids sit, `None` for a router built
    /// without its section.
    existing: Option<CellCentroidBlocks>,
    /// Sign codes of the graph's centroids, held when rows are placed through
    /// them (see [`placement_signs`]).
    signs: Option<SignScorer>,
}

/// The section a placement router was built from, and per live cell the
/// `(superfile, cell)` blocks holding that cell's fine centroids.
struct CellCentroidBlocks {
    section: Arc<CentroidSection>,
    column_id: FieldId,
    dim: usize,
    blocks: HashMap<u32, Vec<(Uuid, Option<u32>)>>,
}

/// Smallest dimension placed through sign codes: one bit per coordinate of a
/// shorter vector is too coarse to find its nearest centroid.
const SIGN_PLACEMENT_MIN_DIM: usize = 512;

/// Beam of the sign-code placement walk.
const SIGN_PLACEMENT_EF: usize = 128;

/// Nearest centroids by sign code that placement scores exactly.
const SIGN_PLACEMENT_RESCORE: usize = 32;

/// The sign codes to place rows with, or `None` to walk on the exact
/// centroids: sign codes serve cosine columns of at least
/// [`SIGN_PLACEMENT_MIN_DIM`], and find only a row's own cell, not the cells
/// its replicas would go to.
fn placement_signs(exact: &Fp32Scorer, metric: Metric, replicas: bool) -> Option<SignScorer> {
    (metric == Metric::Cosine && exact.dim() >= SIGN_PLACEMENT_MIN_DIM && !replicas)
        .then(|| SignScorer::from_fp32(exact))
}

impl FineAssignRouter {
    /// The live cell holding the centroid nearest `q` (metric-prepared): the
    /// graph is walked on `signs` and the best candidates are scored exactly.
    fn nearest_cell(&self, signs: &SignScorer, q: &[f32], n_cent: usize) -> Option<u32> {
        let graph = &self.router.graph;
        let exact = graph.scorer.prepare(q);
        graph
            .graph
            .search(signs, q, SIGN_PLACEMENT_RESCORE, SIGN_PLACEMENT_EF)
            .into_iter()
            .filter_map(|(node, _)| {
                let cell = *self.node_to_cell.get(node as usize)?;
                ((cell as usize) < n_cent).then(|| (graph.scorer.score(&exact, node), cell))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, cell)| cell)
    }

    /// The live cell holding the centroid nearest `q` (metric-prepared), found
    /// by scoring every one. Serves a row whose graph walk met no live cell.
    fn nearest_cell_by_scan(&self, q: &[f32], n_cent: usize) -> Option<u32> {
        let scorer = &self.router.graph.scorer;
        let prepared = scorer.prepare(q);
        (0u32..)
            .zip(&self.node_to_cell)
            .filter(|&(_, &cell)| (cell as usize) < n_cent)
            .map(|(node, &cell)| (scorer.score(&prepared, node), cell))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, cell)| cell)
    }

    /// The fine centroids cell `cell` already holds, as stored (not
    /// metric-prepared), each distinct centroid once; `None` when it holds none.
    pub(crate) fn existing_cell_centroids(&self, cell: u32) -> Option<Vec<f32>> {
        let existing = self.existing.as_ref()?;
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        let mut out = Vec::new();
        for &(superfile_id, cell_id) in existing.blocks.get(&cell)? {
            let Ok(Some(bytes)) =
                existing
                    .section
                    .read_cell_bytes(superfile_id, existing.column_id, cell_id)
            else {
                continue;
            };
            for centroid in bytes.chunks_exact(existing.dim * size_of::<f32>()) {
                let bits: Vec<u32> = centroid
                    .chunks_exact(size_of::<f32>())
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                if bits.iter().all(|&b| b & 0x7fff_ffff == 0) || !seen.insert(bits.clone()) {
                    continue;
                }
                out.extend(bits.into_iter().map(f32::from_bits));
            }
        }
        (!out.is_empty()).then_some(out)
    }

    /// Place one row: walk the centroid-router HNSW to the nearest fine
    /// centroids, resolve each to its owning cell, dedup (several fine centroids
    /// collapse into one cell), and BOUNDS-CHECK every resolved cell against the
    /// live `clusters` grid — a cell id `>= clusters.n_cent` (a split landed on a
    /// newer manifest than the one the router was built from) or a node with no
    /// resolvable cell (`u32::MAX`) is dropped, so no out-of-range cell is ever
    /// emitted. The PRIMARY is the cell of the nearest fine centroid (walk
    /// order, so placement follows the router). The replica cells are then
    /// re-scored EXACTLY against `clusters` and fed through the shared
    /// [`boundary_from_ranked`] closure, so their margins are the coarse path's
    /// Voronoi-boundary margins (comparable in the shared replica budget) and
    /// the closure distance gate is applied — not raw HNSW score gaps.
    ///
    /// A row whose walk meets no valid cell takes the nearest one by a scan.
    /// `None` only when no node of the graph has a valid cell. Thread-safe: the
    /// HNSW search and the `clusters` reads are read-only per call, so this runs
    /// under the writer pool. With [`signs`](Self::signs) only the primary is
    /// found.
    pub(crate) fn assign_row_to_cells(
        &self,
        clusters: &crate::supertable::manifest::ClusterCentroids,
        metric: Metric,
        vector: &[f32],
    ) -> Option<crate::supertable::opann::BoundaryAssignment> {
        use crate::supertable::opann::{REPLICA_CLOSURE_MAX_REPLICAS, boundary_from_ranked};
        let graph = &self.router.graph;
        let mut q = vector.to_vec();
        gfc_prepare_for_metric(graph.metric, &mut q);
        if let Some(signs) = &self.signs {
            let n_cent = clusters.n_cent as usize;
            let cell = self
                .nearest_cell(signs, &q, n_cent)
                .or_else(|| self.nearest_cell_by_scan(&q, n_cent))?;
            let ranked = [(cell, clusters.score_one(metric, cell as usize, vector))];
            return Some(boundary_from_ranked(clusters, metric, &ranked));
        }
        // Over-fetch graph nodes so the primary + replica CELLS survive the
        // dedup when several fine centroids share a cell.
        let n_place = ((REPLICA_CLOSURE_MAX_REPLICAS + 1) * 8).min(graph.live_nodes.max(1));
        let ef = n_place.saturating_mul(2).max(n_place);
        let hits = graph.graph.search(&graph.scorer, &q, n_place, ef);
        let n_cent = clusters.n_cent as usize;
        // Distinct, bounds-checked cells in walk order. `[0]` is the primary
        // (nearest fine centroid's cell); the rest are replica candidates.
        // Capped at the closure width so the ranked list handed to
        // `boundary_from_ranked` never overflows its fixed replica array.
        let mut cells: Vec<u32> = Vec::with_capacity(REPLICA_CLOSURE_MAX_REPLICAS + 1);
        for (node, _score) in hits {
            let Some(&cell) = self.node_to_cell.get(node as usize) else {
                continue;
            };
            if cell == u32::MAX || (cell as usize) >= n_cent || cells.contains(&cell) {
                continue;
            }
            cells.push(cell);
            if cells.len() == REPLICA_CLOSURE_MAX_REPLICAS + 1 {
                break;
            }
        }
        if cells.is_empty() {
            cells.push(self.nearest_cell_by_scan(&q, n_cent)?);
        }
        let (&primary, rest) = cells.split_first()?;
        // Primary first (verbatim — placement follows the router), then the
        // replica candidates ascending by exact cell score so the closure loop's
        // early break is valid. Scores use the RAW vector via `score_one`, the
        // same orientation the coarse assigner feeds `boundary_from_ranked`.
        let mut ranked: Vec<(u32, f32)> = Vec::with_capacity(cells.len());
        ranked.push((
            primary,
            clusters.score_one(metric, primary as usize, vector),
        ));
        let mut rest_scored: Vec<(u32, f32)> = rest
            .iter()
            .map(|&cell| (cell, clusters.score_one(metric, cell as usize, vector)))
            .collect();
        rest_scored.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        ranked.extend(rest_scored);
        Some(boundary_from_ranked(clusters, metric, &ranked))
    }
}

/// The column the eager centroid-router build should target, or `None` when
/// the router is disabled or no column is eligible. The single-slot cache
/// serves one column, so the eager path pre-warms the first vector column (any
/// metric — the router now scores per-metric, and single-vector-column tables
/// are the common case). Pure and config-injected so the gating predicate and
/// column pick are unit-testable without the process-global router config.
///
/// Fires for `auto` as well as `centroid_graph`: the settle-side calibration is
/// what STAMPS the per-table `fanout_for_k`, and `auto_router_choice` needs that
/// stamp as its input. Gate `auto` off here and a table run only under `auto`
/// never calibrates, so its stamped fanout stays `None` and `auto` forever
/// resolves to `stamped` — the graph would never engage. The serving-side eager
/// build additionally resolves `auto` (see [`auto_prefers_centroid_graph`]) so
/// it does not pin a resident graph for an `auto` table that routes `stamped`.
pub(crate) fn select_eager_router_column(
    search_mode: config::VectorSearchMode,
    ivf_router: config::IvfRouter,
    vector_columns: &[crate::superfile::builder::VectorConfig],
) -> Option<String> {
    let router_engaged = matches!(
        ivf_router,
        config::IvfRouter::CentroidGraph | config::IvfRouter::Auto
    );
    // Whether the router engages is decided by `ivf_router` alone. The fanout
    // value does not gate the eager build: `global_fine_fanout` (including a
    // configured `0`) selects HOW WIDE the engaged graph reads, never WHETHER it
    // engages.
    if search_mode != config::VectorSearchMode::Ivf || !router_engaged {
        return None;
    }
    vector_columns.first().map(|vc| vc.column.clone())
}

/// Whether an `auto` table's stamped state resolves to `centroid_graph` for at
/// least one calibrated `k` — the serving-side eager-build gate. The query path
/// resolves `auto` per the query's own `k` ([`auto_router_choice`]); the eager
/// pre-warm has no single `k`, so it pins the resident graph when ANY calibrated
/// anchor would route to it. That never skips a pin a real query needs (the
/// stamped fanout is non-decreasing in `k`, so the concentration test is
/// loosest at the smallest anchor), and skips the pin only for `auto` tables
/// that route `stamped` at every `k` — the wasteful case this guards against.
/// Resident inputs only (no I/O), matching the query-path gate.
/// Whether this table's vector `column` is served by the centroid-graph
/// router under the current config. Used by optimize to skip split /
/// recalibration — the graph path walks fine centroids, not the coarse grid,
/// so growing or recalibrating the grid is dead-weight (and the grid is frozen
/// at its create-time size by design). Mirrors the query-time router choice.
pub(crate) fn serves_via_graph(manifest: &ManifestSnapshot, column: &str) -> bool {
    let vcfg = &config::global().vector;
    if vcfg.search_mode != config::VectorSearchMode::Ivf {
        return false;
    }
    match vcfg.ivf_router {
        config::IvfRouter::CentroidGraph => true,
        config::IvfRouter::Stamped => false,
        config::IvfRouter::Auto => auto_prefers_centroid_graph(manifest, column, vcfg),
    }
}

pub(crate) fn auto_prefers_centroid_graph(
    manifest: &ManifestSnapshot,
    column: &str,
    vcfg: &config::VectorSettings,
) -> bool {
    let Some(routing) = manifest.vector_cell_routing() else {
        return false;
    };
    let total = total_fine_clusters(manifest, column);
    let n_docs = manifest.n_docs_total();
    crate::supertable::manifest::list::WIDTH_LAW_KS
        .iter()
        .any(|&k| {
            auto_router_choice(
                routing.fanout_for_k_at(k),
                total,
                n_docs,
                vcfg.centroid_graph_concentration_ratio,
                vcfg.centroid_graph_scale_floor_docs,
            ) == config::IvfRouter::CentroidGraph
        })
}

/// The configured [`Metric`] for `column`, or `None` when the column is not a
/// declared vector column.
fn column_metric(
    vector_columns: &[crate::superfile::builder::VectorConfig],
    column: &str,
) -> Option<Metric> {
    vector_columns
        .iter()
        .find(|vc| vc.column == column)
        .map(|vc| vc.metric)
}

/// Resolve `ivf_router = auto` for one hidden-vector table. Pure, so the
/// scale/concentration policy is unit-testable without a live table; only ever
/// returns [`config::IvfRouter::Stamped`] or [`config::IvfRouter::CentroidGraph`],
/// never `Auto`. Explicit `stamped` / `centroid_graph` never reach here — they
/// are honored verbatim.
///
/// `centroid_graph` iff BOTH:
/// - CONCENTRATION — the calibrated fanout selects a real subset of the fine
///   clusters (`stamped_fanout < ratio × total_fine_clusters`). A fanout that
///   clamped to ≈ the total has no subset to concentrate on, so the graph buys
///   nothing. An unstamped table (`None`) carries no concentration signal →
///   `stamped`.
/// - SCALE — `n_docs >= scale_floor_docs`. The selected clusters coalesce into
///   a cold-read win only at large N (the graph measured a win at 10M+, a loss
///   at 1M, where the selection is spread too thin across cells to coalesce).
pub(crate) fn auto_router_choice(
    stamped_fanout: Option<usize>,
    total_fine_clusters: usize,
    n_docs: u64,
    concentration_ratio: f64,
    scale_floor_docs: u64,
) -> config::IvfRouter {
    let concentrated = match stamped_fanout {
        Some(fanout) if total_fine_clusters > 0 => {
            (fanout as f64) < concentration_ratio * (total_fine_clusters as f64)
        }
        _ => false,
    };
    let at_scale = n_docs >= scale_floor_docs;
    if concentrated && at_scale {
        config::IvfRouter::CentroidGraph
    } else {
        config::IvfRouter::Stamped
    }
}

/// The router a query actually uses. Only `auto` consults the per-table gate
/// (`auto`, evaluated lazily so its inputs are computed only when needed); every
/// explicit mode is returned verbatim — `stamped` and `centroid_graph` are
/// never overridden by the gate.
fn resolve_ivf_router(
    configured: config::IvfRouter,
    auto: impl FnOnce() -> config::IvfRouter,
) -> config::IvfRouter {
    match configured {
        config::IvfRouter::Auto => auto(),
        explicit => explicit,
    }
}

/// The centroid router's node count for `column`, reconstructed from the
/// resident manifest — the `auto` gate's concentration denominator. Resident,
/// no I/O.
///
/// This must be the SAME quantity the fanout was calibrated against, i.e.
/// `router.live_nodes`, not the nominal `n_cent` sum. The router's node walk
/// ([`CentroidSection::fine_cluster_vectors`]) skips cells with no indexed
/// docs (`n_docs == 0 || n_cent == 0`), so a cell that summarizes to a nominal
/// `n_cent` while holding no live rows contributes zero router nodes. Summing
/// the nominal `n_cent` over those empty cells inflates the denominator and
/// biases the `fanout < ratio × total` concentration test toward `true`,
/// selecting `centroid_graph` where the calibrated fanout is not actually a
/// concentrated subset of the routable clusters. Counting only cells with at
/// least one indexed doc realigns the denominator with the calibration input.
/// Coefficient `c` in the deterministic coverage fanout `c·√n_fine` for the
/// centroid-graph path — fit to deep1b's coverage knee (`c·√115000 ≈ 1024` at
/// 1B, the validated point). PROVISIONAL: being finalized from the 1M/10M/1B
/// coverage-knee sweep.
const CENTROID_GRAPH_FANOUT_SQRT_COEFF: f64 = 3.0;
/// Minimum deterministic graph fanout, so small tables still scan enough fine
/// clusters for coverage (clamped to the cluster count for tiny tables).
const CENTROID_GRAPH_FANOUT_FLOOR: usize = 32;

/// Vector width the centroid-graph rerank depth is stated at.
const GRAPH_RERANK_REFERENCE_DIM: f64 = 768.0;
/// Rows a scanned fine cluster keeps for exact rerank at the reference width
/// and the reference `k`.
const GRAPH_RERANK_REFERENCE_ROWS: f64 = 15.0;
/// `k` the reference depth is stated at; a smaller `k` keeps the same depth.
const GRAPH_RERANK_REFERENCE_K: usize = 10;
/// Fewest rows a scanned fine cluster keeps for exact rerank, whatever the
/// vector width, unless `k` is larger.
const GRAPH_RERANK_MIN_ROWS: usize = 30;
/// Most rows one query keeps for exact rerank across all scanned clusters,
/// unless the per-cluster minimum needs more.
const GRAPH_RERANK_MAX_TOTAL_ROWS: usize = 500_000;
/// Rows one query exact-reranks after the per-cluster pool is cut to the best
/// 1-bit estimates, at the reference width and the reference `k`.
const GRAPH_RERANK_REFERENCE_SHORTLIST: f64 = 5_000.0;

/// Rows each scanned fine cluster keeps for exact rerank on the
/// centroid-graph path. A 1-bit code ranks rows less accurately as the
/// vector narrows, so the depth grows with the square of the width ratio; it
/// grows with the square root of `k` above the reference `k`. The depth
/// shrinks so that `fanout` clusters together keep at most
/// `GRAPH_RERANK_MAX_TOTAL_ROWS`. Every cluster keeps at least `k` rows, and
/// never fewer than `GRAPH_RERANK_MIN_ROWS`.
fn graph_rerank_rows_per_cluster(dim: usize, k: usize, fanout: usize) -> usize {
    let width = GRAPH_RERANK_REFERENCE_DIM / dim.max(1) as f64;
    let k_scale = (k.max(GRAPH_RERANK_REFERENCE_K) as f64 / GRAPH_RERANK_REFERENCE_K as f64).sqrt();
    let depth = (GRAPH_RERANK_REFERENCE_ROWS * width * width * k_scale).ceil() as usize;
    depth
        .min(GRAPH_RERANK_MAX_TOTAL_ROWS / fanout.max(1))
        .max(k.max(GRAPH_RERANK_MIN_ROWS))
}

/// Rows the centroid-graph path exact-reranks per query: the per-cluster
/// pool is cut to this many best 1-bit estimates. Below the reference width
/// it grows with the square of the width ratio, and it grows with the square
/// root of `k` above the reference `k`. Wider vectors keep the reference size
/// rather than shrinking it, because recall above the reference width is not
/// measured. It is never under `k`. Unlike the per-cluster depth it has no
/// total cap: at low widths the 1-bit estimate is weak and the cut must stay
/// deep. A non-zero `configured` value is used as is.
fn graph_rerank_shortlist(configured: usize, dim: usize, k: usize) -> usize {
    if configured > 0 {
        return configured.max(k);
    }
    let width = (GRAPH_RERANK_REFERENCE_DIM / dim.max(1) as f64).max(1.0);
    let k_scale = (k.max(GRAPH_RERANK_REFERENCE_K) as f64 / GRAPH_RERANK_REFERENCE_K as f64).sqrt();
    ((GRAPH_RERANK_REFERENCE_SHORTLIST * width * width * k_scale).ceil() as usize).max(k)
}

/// Rerank depth per scanned fine cluster as a multiple of `k`: the caller's
/// `rerank_mult` wins, then a non-zero configured one, else the multiple
/// that covers `graph_rerank_rows_per_cluster`.
fn graph_rerank_mult(
    caller_mult: Option<usize>,
    configured_mult: usize,
    dim: usize,
    k: usize,
    fanout: usize,
) -> usize {
    caller_mult
        .or((configured_mult > 0).then_some(configured_mult))
        .unwrap_or_else(|| graph_rerank_rows_per_cluster(dim, k, fanout).div_ceil(k.max(1)))
}

/// Deterministic coverage fanout for the centroid-graph path: scan about
/// `CENTROID_GRAPH_FANOUT_SQRT_COEFF · √n_fine` fine clusters, clamped to
/// `[floor, n_fine]`. Replaces the calibrated `fanout_for_k` stamp — optimize
/// no longer recalibrates under graph serving — so fanout needs no per-table
/// measurement. The coverage knee scales ~√(fine clusters) (measured: ~56% of
/// clusters at 1M, ~22% at 10M, ~1.8% at 1B); the coefficient is fit to the
/// hard case (deep1b) so easier data is over-provisioned — recall met, a
/// little more latency, the safe direction.
fn graph_fanout_for_fine_clusters(n_fine: usize) -> usize {
    if n_fine == 0 {
        return CENTROID_GRAPH_FANOUT_FLOOR;
    }
    let f = (CENTROID_GRAPH_FANOUT_SQRT_COEFF * (n_fine as f64).sqrt()).round() as usize;
    f.clamp(CENTROID_GRAPH_FANOUT_FLOOR.min(n_fine), n_fine)
}

pub(crate) fn total_fine_clusters(manifest: &ManifestSnapshot, column: &str) -> usize {
    let Some(id) = manifest.field_id(column) else {
        return 0;
    };
    manifest
        .get_all_superfiles()
        .iter()
        .filter_map(|e| e.vector_summary.get(&id))
        .flat_map(|s| s.cells.iter())
        .filter(|c| c.clusters.n_cent > 0 && c.clusters.counts.iter().any(|&n| n > 0))
        .map(|c| c.clusters.n_cent as usize)
        .sum()
}

/// Unit-normalize in place so the centroid graph's `−dot` scorer ranks by
/// cosine (the fine centroids are means of unit vectors, not themselves unit).
fn gfc_unit_normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Transform a centroid or query vector into the space the column metric's
/// scorer expects before it enters (or queries) the centroid graph: `Cosine`
/// needs unit vectors (so the `−dot` scorer ranks by cosine); `NegDot` and
/// `L2Sq` score raw magnitudes and pass through untouched. Build and load apply
/// this to centroids, and the query path applies it to the query, so the graph
/// is always scored in one consistent space.
fn gfc_prepare_for_metric(metric: Metric, v: &mut [f32]) {
    if metric == Metric::Cosine {
        gfc_unit_normalize(v);
    }
}

/// The nodes of a placement graph, in key order.
struct PlacementNodes {
    keys: Vec<FineNodeKey>,
    /// Whether a cell that is not superseded holds the node's centroid.
    lives: Vec<bool>,
    /// The centroids, prepared for the column's metric.
    vecs: Vec<Vec<f32>>,
    /// The `(superfile, cell)` blocks that are not superseded.
    owners: BTreeSet<(Uuid, Option<u32>)>,
}

/// Gathers a placement graph's nodes: one per distinct centroid of a cell,
/// keyed by the centroid's own bytes, so a merge that carries it unchanged into
/// a new superfile, or a new superfile that repeats it, leaves its node as it is.
struct PlacementCollector<'a> {
    metric: Metric,
    superseded: &'a BTreeMap<Uuid, BTreeSet<u32>>,
    /// Most nodes whose centroids are kept.
    max_nodes: usize,
    owners: BTreeSet<(Uuid, Option<u32>)>,
    distinct: BTreeMap<FineNodeKey, (Vec<f32>, bool)>,
}

impl<'a> PlacementCollector<'a> {
    fn new(
        metric: Metric,
        superseded: &'a BTreeMap<Uuid, BTreeSet<u32>>,
        max_nodes: usize,
    ) -> Self {
        Self {
            metric,
            superseded,
            max_nodes,
            owners: BTreeSet::new(),
            distinct: BTreeMap::new(),
        }
    }

    fn add(&mut self, superfile_id: Uuid, cell_id: Option<u32>, mut centroid: Vec<f32>) {
        gfc_prepare_for_metric(self.metric, &mut centroid);
        let live = cell_id.is_some_and(|c| {
            !self
                .superseded
                .get(&superfile_id)
                .is_some_and(|cells| cells.contains(&c))
        });
        if live {
            self.owners.insert((superfile_id, cell_id));
        }
        let key = (centroid_content_id(&centroid), cell_id, 0);
        // Past the limit nodes are only counted, for the error to report.
        let full = self.distinct.len() >= self.max_nodes;
        self.distinct
            .entry(key)
            .or_insert_with(|| (if full { Vec::new() } else { centroid }, false))
            .1 |= live;
    }

    /// The nodes in key order, or how many there are when they pass the limit.
    fn into_nodes(self) -> Result<PlacementNodes, usize> {
        if self.distinct.len() > self.max_nodes {
            return Err(self.distinct.len());
        }
        let mut nodes = PlacementNodes {
            keys: Vec::with_capacity(self.distinct.len()),
            lives: Vec::with_capacity(self.distinct.len()),
            vecs: Vec::with_capacity(self.distinct.len()),
            owners: self.owners,
        };
        for (key, (v, live)) in self.distinct {
            nodes.keys.push(key);
            nodes.lives.push(live);
            nodes.vecs.push(v);
        }
        Ok(nodes)
    }
}

/// Slots a placement graph can hold per centroid: an updated graph keeps the
/// slots of removed centroids until they outnumber the ones in use.
const PLACEMENT_SLOTS_PER_NODE: u64 = 2;

/// Bytes a placement graph holds per centroid beside its vector and sign code:
/// the links of the graph and of its cached copy (up to 32 four-byte links each
/// on the base layer), their list headers, and the centroid's keys.
const PLACEMENT_NODE_OVERHEAD_BYTES: u64 = 1024;

/// Bytes a placement graph over `dim`-dimensional centroids holds per centroid.
fn placement_node_bytes(dim: usize) -> u64 {
    let vector = (dim * size_of::<f32>()) as u64;
    let sign_code = dim.div_ceil(u8::BITS as usize) as u64;
    PLACEMENT_SLOTS_PER_NODE * (vector + sign_code) + PLACEMENT_NODE_OVERHEAD_BYTES
}

/// An id for a centroid's exact bytes: equal centroids share it.
fn centroid_content_id(centroid: &[f32]) -> Uuid {
    let bytes: Vec<u8> = centroid.iter().flat_map(|x| x.to_le_bytes()).collect();
    Uuid::from_u128(xxh3_128(&bytes))
}

/// Walk the resident centroid section and collect the distinct fp32 fine
/// centroids of every superfile, prepared for `metric`, with the clusters that
/// hold each. The section lists each superfile's cells as the file does, so the
/// flat ids match the scan path and no superfile is opened.
fn centroid_router_walk(
    superfiles: &[Arc<SuperfileEntry>],
    column_id: FieldId,
    section: &crate::supertable::slow_vector_state::CentroidSection,
    metric: Metric,
    superseded: Option<&BTreeMap<Uuid, BTreeSet<u32>>>,
) -> Result<DistinctCentroids, QueryError> {
    let mut distinct = DistinctCentroids::default();
    for (si, sf) in superfiles.iter().enumerate() {
        let sfid = sf.superfile_id;
        // Exclude this superfile's split-superseded cells, matching the scan
        // path — their fine centroids are dead and must not seed graph nodes.
        let cell_superseded = superseded.and_then(|m| m.get(&sfid));
        let clusters = section
            .fine_cluster_vectors(sfid, column_id, cell_superseded)
            .map_err(|error| VectorError::Read(ReadError::Io(error)))?;
        distinct.add(si, metric, clusters);
    }
    Ok(distinct)
}

/// Build the in-memory centroid router from the resident centroid section — the
/// legacy fallback for a generation that carries no persisted centroid-graph
/// section (older tables, router-off-at-drain, or a build failure). `metric` is
/// the column's configured metric: it selects the scorer's ranking and the
/// centroid transform, so the graph is built in the metric's own space.
///
/// `serial` inserts on one thread instead of the rayon pool. Every production
/// caller only ranks clusters with this graph and passes `false`; the drain's
/// placement graph is built by
/// [`SupertableReader::build_global_fine_assign_router`].
fn build_centroid_router(
    superfiles: &[Arc<SuperfileEntry>],
    column: &str,
    column_id: FieldId,
    section: &crate::supertable::slow_vector_state::CentroidSection,
    dim: usize,
    metric: Metric,
    serial: bool,
    superseded: Option<&BTreeMap<Uuid, BTreeSet<u32>>>,
) -> Result<CentroidRouterGraph, QueryError> {
    let DistinctCentroids {
        ids,
        mut vecs,
        clusters,
        ..
    } = centroid_router_walk(superfiles, column_id, section, metric, superseded)?;
    // Key each node by its centroid's bytes, so the previous build of this
    // table's graph is updated only where centroids came or went.
    let mut keyed: Vec<(FineNodeKey, usize)> = ids
        .into_iter()
        .enumerate()
        .map(|(i, id)| (router_key(id), i))
        .collect();
    keyed.sort_unstable_by_key(|(key, _)| *key);
    let (keys, walk_index): (Vec<FineNodeKey>, Vec<usize>) = keyed.into_iter().unzip();
    let (graph, scorer, order, source) = fine_graph_cache::cached_graph(
        GraphRole::Router,
        column_id,
        dim,
        metric,
        superfiles.iter().map(|sf| sf.superfile_id).collect(),
        &keys,
        !serial,
        |order| {
            let ordered: Vec<Vec<f32>> = order
                .iter()
                .map(|i| i.map_or_else(|| vec![0.0; dim], |i| mem::take(&mut vecs[walk_index[i]])))
                .collect();
            Fp32Scorer::from_vectors(&ordered, dim, metric)
        },
    );
    debug!(
        column,
        ?source,
        nodes = order.len(),
        "centroid router graph"
    );
    let mut node_clusters = NodeClusters::default();
    for i in &order {
        node_clusters.push(i.map_or(&[], |i| &clusters[walk_index[i]]));
    }
    Ok(CentroidRouterGraph {
        scorer,
        graph: Arc::new(graph),
        clusters: node_clusters,
        live_nodes: keys.len(),
        metric,
        stored: None,
        centroid_ids: HashMap::new(),
    })
}

/// The key of the router node for the centroid with id `id`.
fn router_key(id: Uuid) -> FineNodeKey {
    (id, None, 0)
}

/// The key of each node of `router`, `None` for a hole.
fn router_keys(router: &CentroidRouterGraph) -> Vec<Option<FineNodeKey>> {
    (0..router.graph.len() as u32)
        .into_par_iter()
        .map(|node| {
            (!router.graph.is_hole(node))
                .then(|| router_key(centroid_content_id(router.scorer.row(node))))
        })
        .collect()
}

/// Magic + version for the persisted centroid-router section. A new field is
/// additive after the topology; a bad magic or an unknown layout decodes to
/// `None`, so a query falls back to the in-memory build rather than panicking.
const CENTROID_ROUTER_SECTION_MAGIC: &[u8; 8] = b"INFCGR01";

/// Serialize the centroid router to a versioned, self-describing section: magic
/// + `dim`, the key of each graph node, then the graph topology
/// ([`Hnsw::to_bytes`]). A key names a centroid by its bytes, so the load path
/// finds the clusters that hold it whatever order the settle-time and
/// query-time superfile arrays have. The fp32 centroids are NOT stored —
/// they already live in the mmap'd centroid section and are re-derived on load
/// — so the section stays small (topology + node map, KBs at typical cluster
/// counts) regardless of corpus size, even at ~500 MB of centroids.
fn encode_centroid_router_section(router: &CentroidRouterGraph, dim: usize) -> Vec<u8> {
    // The section holds live nodes only: a hole has no centroid to name, and
    // no list names a hole, so dropping them renumbers the graph unchanged.
    let (graph, kept) = router.graph.without_holes();
    let topology = graph.to_bytes();
    let mut out = Vec::with_capacity(8 + 4 + 8 + kept.len() * 20 + 8 + topology.len());
    out.extend_from_slice(CENTROID_ROUTER_SECTION_MAGIC);
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    out.extend_from_slice(&(kept.len() as u64).to_le_bytes());
    for &node in &kept {
        let (id, _, flat) = router_key(centroid_content_id(router.scorer.row(node)));
        out.extend_from_slice(id.as_bytes());
        out.extend_from_slice(&flat.to_le_bytes());
    }
    out.extend_from_slice(&(topology.len() as u64).to_le_bytes());
    out.extend_from_slice(&topology);
    out
}

/// Reconstruct a centroid router from a section written by
/// [`encode_centroid_router_section`]. The graph topology comes from the
/// section; the fp32 scorer is rebuilt from the resident centroids, one vector
/// per node IN THE PERSISTED NODE-MAP ORDER (so scorer node `i` lines up with
/// topology node `i` by construction, independent of how the current superfile
/// array is ordered). Returns `None` — so the caller falls back to a full
/// in-memory build — on a bad/absent frame, a `dim` mismatch, an
/// `n`/topology-node-count disagreement, or a persisted centroid no cluster of
/// the current membership holds, never a panic.
///
/// The membership guarantee is the clearing invariant: `ManifestSnapshot::update`
/// clears the centroid-graph ref on EVERY membership commit and the settle
/// restamps it, so a section can only ever be read against the exact membership
/// it was built for. The id-resolution + cluster-presence checks here are
/// index-level defense-in-depth on top of that invariant.
fn decode_centroid_router_section(
    bytes: &[u8],
    superfiles: &[Arc<SuperfileEntry>],
    column_id: FieldId,
    section: &crate::supertable::slow_vector_state::CentroidSection,
    dim: usize,
    metric: Metric,
) -> Option<CentroidRouterGraph> {
    if bytes.get(..CENTROID_ROUTER_SECTION_MAGIC.len())? != CENTROID_ROUTER_SECTION_MAGIC {
        return None;
    }
    let mut pos = CENTROID_ROUTER_SECTION_MAGIC.len();
    let sec_dim = u32::from_le_bytes(bytes.get(pos..pos + 4)?.try_into().ok()?) as usize;
    pos += 4;
    if sec_dim != dim {
        return None;
    }
    let n = u64::from_le_bytes(bytes.get(pos..pos + 8)?.try_into().ok()?) as usize;
    pos += 8;
    // Bound the node-map allocation by the bytes actually present before
    // reserving, so a corrupt count can't drive a huge `Vec`. Each entry is a
    // 16-byte centroid id + 4 bytes the router key leaves at zero.
    let node_map_bytes = n.checked_mul(20)?;
    let end = pos.checked_add(node_map_bytes)?;
    let mut nodes: Vec<Option<FineNodeKey>> = Vec::with_capacity(n);
    for _ in 0..n {
        let id = Uuid::from_slice(bytes.get(pos..pos + 16)?).ok()?;
        let flat = u32::from_le_bytes(bytes.get(pos + 16..pos + 20)?.try_into().ok()?);
        nodes.push(Some((id, None, flat)));
        pos += 20;
    }
    debug_assert_eq!(pos, end);
    let topo_len = u64::from_le_bytes(bytes.get(pos..pos + 8)?.try_into().ok()?) as usize;
    pos += 8;
    let topology = bytes.get(pos..pos.checked_add(topo_len)?)?;
    let graph = Hnsw::from_bytes(topology)?;
    assemble_centroid_router(
        Arc::new(graph),
        &nodes,
        superfiles,
        column_id,
        section,
        dim,
        metric,
        None,
    )
}

/// Build the router from a stored graph and the key of each node (`None` for a
/// hole). A node with the same key as in `previous` takes its centroid from
/// there, so only superfiles `previous` did not cover, or that hold a centroid
/// it lacks, are read. `None` if the graph and `nodes` disagree or no cluster
/// of the current superfiles holds a node's centroid.
fn assemble_centroid_router(
    graph: Arc<Hnsw>,
    nodes: &[Option<FineNodeKey>],
    superfiles: &[Arc<SuperfileEntry>],
    column_id: FieldId,
    section: &crate::supertable::slow_vector_state::CentroidSection,
    dim: usize,
    metric: Metric,
    previous: Option<&CentroidRouterGraph>,
) -> Option<CentroidRouterGraph> {
    if graph.len() != nodes.len() {
        return None;
    }
    let previous = previous
        .filter(|previous| previous.metric == metric)
        .and_then(|previous| Some((previous, &previous.stored.as_ref()?.graph.keys)));
    let kept = |node: usize, key: FineNodeKey| -> Option<&[f32]> {
        let (previous, keys) = previous?;
        (*keys.get(node)? == Some(key)).then(|| previous.scorer.row(node as u32))
    };
    let to_read: HashSet<Uuid> = nodes
        .iter()
        .enumerate()
        .filter_map(|(node, key)| key.filter(|&key| kept(node, key).is_none()))
        .map(|(id, _, _)| id)
        .collect();
    // No superseded filter here: only the stored nodes are looked up, the
    // settle composed those with superseded cells already excluded, and a
    // query drops a superseded cell's clusters before it reads them.
    let mut found: HashMap<Uuid, Vec<f32>> = HashMap::new();
    let mut centroid_ids: HashMap<Uuid, SuperfileCentroidIds> = HashMap::new();
    let mut holders: HashMap<Uuid, Vec<(usize, u32)>> = HashMap::new();
    for (si, sf) in superfiles.iter().enumerate() {
        let sfid = sf.superfile_id;
        let known = previous
            .and_then(|(previous, _)| previous.centroid_ids.get(&sfid))
            .filter(|ids| ids.iter().all(|(_, id)| !to_read.contains(id)));
        let ids = match known {
            Some(ids) => Arc::clone(ids),
            None => {
                // A failed read only rejects the stored router: the caller
                // rebuilds it through `centroid_router_walk`, which fails on
                // that read instead.
                let mut clusters = section.fine_cluster_vectors(sfid, column_id, None).ok()?;
                let ids = prepare_centroids(metric, &mut clusters);
                let mut named = Vec::with_capacity(ids.len());
                for ((flat, vec), id) in clusters.into_iter().zip(ids) {
                    named.push((flat, id));
                    if to_read.contains(&id) {
                        found.entry(id).or_insert(vec);
                    }
                }
                Arc::new(named)
            }
        };
        for &(flat, id) in ids.iter() {
            holders.entry(id).or_default().push((si, flat));
        }
        centroid_ids.insert(sfid, ids);
    }
    let mut rows: Vec<f32> = Vec::with_capacity(nodes.len() * dim);
    let mut clusters = NodeClusters::default();
    for (node, key) in nodes.iter().enumerate() {
        if graph.is_hole(node as u32) != key.is_none() {
            return None;
        }
        let Some(key) = *key else {
            rows.resize(rows.len() + dim, 0.0);
            clusters.push(&[]);
            continue;
        };
        let row = match kept(node, key) {
            Some(row) => row,
            None => found.get(&key.0)?.as_slice(),
        };
        if row.len() != dim {
            return None;
        }
        rows.extend_from_slice(row);
        clusters.push(holders.get(&key.0)?);
    }
    let scorer = Fp32Scorer::from_rows(rows, dim, metric);
    let live_nodes = graph.live_len();
    Some(CentroidRouterGraph {
        scorer,
        graph,
        clusters,
        live_nodes,
        metric,
        stored: None,
        centroid_ids,
    })
}

/// Load the router from stored bytes: either the whole router in one section,
/// or the head of a graph stored as a base plus steps. `last` is the graph
/// loaded before, if any.
async fn centroid_router_from_stored(
    bytes: &[u8],
    storage: &dyn StorageProvider,
    superfiles: &[Arc<SuperfileEntry>],
    column_id: FieldId,
    section: &crate::supertable::slow_vector_state::CentroidSection,
    dim: usize,
    metric: Metric,
    previous: Option<&CentroidRouterGraph>,
) -> Option<CentroidRouterGraph> {
    let Some(head) = GraphHead::from_bytes(bytes) else {
        return decode_centroid_router_section(bytes, superfiles, column_id, section, dim, metric);
    };
    if head.role != GraphRole::Router || head.column != column_id || head.dim as usize != dim {
        return None;
    }
    let last = previous.and_then(|previous| previous.stored.as_ref());
    let loaded = fine_graph_follow::load(storage, &head, last).await?;
    let mut router = assemble_centroid_router(
        Arc::clone(&loaded.graph.graph),
        &loaded.graph.keys,
        superfiles,
        column_id,
        section,
        dim,
        metric,
        previous,
    )?;
    router.stored = Some(loaded);
    Some(router)
}

/// Build the centroid router for the settled generation and store it,
/// returning the ref the manifest stamps. With `centroid_graph_as_steps` the
/// graph is stored as a base plus steps; otherwise, or when that cannot be
/// written, as one section. `None` when membership is empty or a step fails
/// (the settle then stamps no ref). The caller has already resolved
/// `column`/`dim` via [`select_eager_router_column`].
pub(crate) async fn publish_centroid_router_section(
    storage: &dyn StorageProvider,
    manifest: &ManifestSnapshot,
    entries: &[Arc<SuperfileEntry>],
    section: &crate::supertable::slow_vector_state::CentroidSection,
    column: &str,
    dim: usize,
    as_steps: bool,
) -> Option<RoutingRef> {
    if entries.is_empty() {
        return None;
    }
    let metric = column_metric(&manifest.vector_configs(), column)?;
    // Built once and persisted; every later load decodes the SAME topology, so
    // the parallel build's non-determinism does not reach placement (which loads
    // these fixed bytes). Parallel keeps the one-time publish cheap.
    let column_id = manifest.field_id(column)?;
    let router = match build_centroid_router(
        entries,
        column,
        column_id,
        section,
        dim,
        metric,
        false,
        manifest.get_superseded_cells(),
    ) {
        Ok(router) => router,
        Err(error) => {
            tracing::warn!(%error, "centroid-router publish: build failed");
            return None;
        }
    };
    if as_steps {
        let keys = router_keys(&router);
        let superfiles: HashSet<Uuid> = entries.iter().map(|entry| entry.superfile_id).collect();
        let graph = KeyedGraph::shared(keys, Arc::clone(&router.graph));
        let written = fine_graph_publish::write(
            storage,
            GraphRole::Router,
            column_id,
            dim as u32,
            superfiles.clone(),
            graph,
        )
        .await;
        if written.is_some() {
            return written;
        }
        fine_graph_cache::forget(GraphRole::Router, column_id, superfiles.iter());
    }
    write_resident_index_blob(storage, encode_centroid_router_section(&router, dim))
        .await
        .map_err(|error| warn!(%error, "centroid-router publish: section write failed"))
        .ok()
}

/// Build the in-memory centroid router from superfiles' OWN resident fine
/// centroids — no [`CentroidSection`] fetch. This is the recalibration-side
/// build (the settle path uses [`build_centroid_router`] from the published
/// section). It holds the same nodes as [`centroid_router_walk`] finds, one per
/// distinct centroid, metric-prepared and indexed by [`HnswParams::default`],
/// the parity the carried-forward fanout stamp relies on.
///
/// Takes the centroids as already-extracted `(si, flat, centroid)` tuples in
/// node order rather than opening readers itself, so the caller can stream the
/// superfiles — extract each one's fine centroids, drop the (whole-superfile)
/// reader, then build from the small centroid projection alone — instead of
/// holding a resident reader per superfile (which would pin the entire hidden
/// index in memory). Pass the tuples in superfile × `resident_fine_cluster_vectors`
/// order.
///
/// [`CentroidSection`]: crate::supertable::slow_vector_state::CentroidSection
pub(crate) fn build_centroid_router_from_cluster_vectors(
    cluster_vectors: Vec<(usize, u32, Vec<f32>)>,
    dim: usize,
    metric: Metric,
) -> Result<CentroidRouterGraph, QueryError> {
    use crate::superfile::vector::hnsw::{Fp32Scorer, Hnsw, HnswParams};
    let mut distinct = DistinctCentroids::default();
    for (si, flat, vec) in cluster_vectors {
        distinct.add(si, metric, vec![(flat, vec)]);
    }
    let scorer = Fp32Scorer::from_vectors(&distinct.vecs, dim, metric);
    let graph = Hnsw::build(&scorer, HnswParams::default());
    let live_nodes = distinct.ids.len();
    let mut clusters = NodeClusters::default();
    for holders in &distinct.clusters {
        clusters.push(holders);
    }
    Ok(CentroidRouterGraph {
        scorer,
        graph: Arc::new(graph),
        clusters,
        live_nodes,
        metric,
        stored: None,
        centroid_ids: HashMap::new(),
    })
}

/// Fixed seed for the fanout calibration's held-out query jitter, so a
/// re-calibrated identical membership perturbs the same queries the same way
/// and stamps the same fanout.
const ROUTER_CALIB_JITTER_SEED: u64 = 0x_FA_11_00_07_CA_11_B0_00;

/// Per-component jitter applied to a calibration query when the router selects
/// its fine clusters, so measured recall reflects true off-node search rather
/// than a corpus row's trivial self-route into its own home cluster. Expressed
/// as a fraction of the query's own L2 norm: the query is kept RAW (the router
/// prepares the metric space), so a fixed absolute step would be negligible
/// against a raw-magnitude L2Sq/NegDot row (components ~100) — the query would
/// route into its own rank-0 cluster and stamp a too-small fanout. Scaling by
/// the norm makes the perturbation meaningful at every metric while leaving the
/// ~unit Cosine case (its later normalize divides the norm out) unchanged.
const ROUTER_CALIB_QUERY_JITTER: f32 = 0.05;

/// Small, fast splitmix64 step for the calibration's jitter draws —
/// deterministic across processes so a re-calibrated identical membership
/// perturbs the same queries and stamps the same fanout.
fn router_calib_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Build the per-superfile fine-cluster selection the recalibration scan tags
/// prefix rows with: for each RAW calibration query, jitter a norm-relative
/// COPY (so a corpus row does not trivially self-route into its own home
/// cluster), metric-prepare it, select the top-`max_fanout` fine clusters via
/// the router graph, and record each selected cluster's ascending-distance
/// rank. Returns `(selected_by_si, max_fanout, register_floor, parity_gap)`
/// where `selected_by_si[si][qi]` maps superfile `si`'s selected flat clusters
/// → rank for query `qi`, plus the ladder ceiling and the knee-policy floors —
/// everything the scan and [`WidthLawCalibration::finish`] need for the fanout
/// law. `queries_raw` is a flat `nq × dim` buffer of dequantized reservoir
/// queries (the width-law sample), kept RAW exactly as the width walk holds
/// them; only the jittered COPY here enters the router, so the width/fine/rerank
/// derivations are untouched.
#[allow(clippy::type_complexity)]
pub(crate) fn build_router_fanout_selection(
    router: &CentroidRouterGraph,
    queries_raw: &[f32],
    dim: usize,
    n_superfiles: usize,
    metric: Metric,
) -> (Vec<Vec<HashMap<u32, u32>>>, usize, f64, f64) {
    let vcfg = &config::global().vector;
    let total_fine = router.live_nodes;
    let max_fanout = vcfg.centroid_graph_max_fanout.max(1).min(total_fine.max(1));
    let nq = queries_raw.len().checked_div(dim).unwrap_or(0);
    // Search width: the configured graph ef, floored to cover the fanout, or
    // twice the fanout when unset — the same rule the served path uses.
    let graph_ef = if vcfg.global_fine_graph_ef > 0 {
        vcfg.global_fine_graph_ef.max(max_fanout)
    } else {
        max_fanout.saturating_mul(2)
    };
    let mut selected_by_si: Vec<Vec<HashMap<u32, u32>>> = (0..n_superfiles)
        .map(|_| vec![HashMap::new(); nq])
        .collect();
    let mut jrng = ROUTER_CALIB_JITTER_SEED ^ 0xD1B5_4A32_D192_ED03;
    for qi in 0..nq {
        let mut q = queries_raw[qi * dim..(qi + 1) * dim].to_vec();
        // Norm-relative jitter on a COPY: a degenerate zero vector has no scale
        // to perturb and is left as-is.
        let norm = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        let jitter_scale = norm * ROUTER_CALIB_QUERY_JITTER;
        if jitter_scale > 0.0 {
            for x in &mut q {
                // Uniform [0,1) → [-1,1) scaled by the norm-relative fraction.
                let u = (router_calib_rand(&mut jrng) >> 40) as f32 / (1u64 << 24) as f32;
                *x += (u * 2.0 - 1.0) * jitter_scale;
            }
        }
        gfc_prepare_for_metric(metric, &mut q);
        let mut hits = router
            .graph
            .search(&router.scorer, &q, max_fanout, graph_ef);
        // Nearest first — assign the selection rank by ascending distance.
        hits.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (rank, (node, _)) in hits.iter().enumerate() {
            for &(si, flat) in router.clusters.of(*node) {
                if si < selected_by_si.len() {
                    selected_by_si[si][qi].insert(flat, rank as u32);
                }
            }
        }
    }
    (
        selected_by_si,
        max_fanout,
        vcfg.hnsw_register_floor,
        vcfg.centroid_graph_parity_gap,
    )
}

/// Open one entry's [`SuperfileReader`] through a table's store + caches.
async fn open_reader_from_options(
    options: &SupertableOptions,
    entry: &SuperfileEntry,
) -> Result<Arc<SuperfileReader>, QueryError> {
    dispatch::open_reader(
        &options.store,
        options.disk_cache.as_ref(),
        options.storage.as_ref(),
        entry,
        ReadIntent::Stream,
    )
    .await
}

/// Widen a grid cell cutoff so the probed cells' indexed row counts cover at
/// least `k`. `grid_cell_cutoff`'s slack window stops at the nearest near-tie
/// cluster — a single cell for a query blended between two clusters — so a
/// top-k request that spans cells could otherwise probe one undersized cell and
/// return fewer than `k` rows. Walks the cell ranking past `cutoff`, adding each
/// cell's indexed row count (from `postings_by_cell`) until coverage reaches `k`
/// or the ranking is exhausted. A no-op once the already-probed cells hold `k`
/// (the common single-cluster case, and every cell large relative to `k` at
/// scale), so a sufficient query is never widened.
fn cover_k_cell_cutoff(
    cutoff: usize,
    ranked: &[(u32, f32)],
    postings_by_cell: &HashMap<u32, u64>,
    k: usize,
) -> usize {
    let cell_rows = |cell: u32| postings_by_cell.get(&cell).copied().unwrap_or(0);
    let mut covered: u64 = ranked[..cutoff].iter().map(|(c, _)| cell_rows(*c)).sum();
    let mut cut = cutoff;
    while cut < ranked.len() && covered < k as u64 {
        covered += cell_rows(ranked[cut].0);
        cut += 1;
    }
    cut
}

// Serve-time near-tie window on the exact-fine cell ranking (#515),
// law-pinned default path only. Past the law's width, selection keeps
// following the ranking while each next cell's best exact fine score
// stays within this relative window of the winner's. On decisive
// geometry (synthetic, Cohere) fine scores cliff after the law's picks
// and the window never opens — serving is byte-identical to the pin.
// On flat-scored corpora (question-vs-passage retrieval: BioASQ
// measured its truth cells at exact-fine ranks ≤ 48, already inside
// the exactly-rescored admit window) the query's own evidence extends
// the served set. Bounds are the evidence itself and the admit window
// (only admitted cells are ranked) — deliberately no artificial cap: a
// constant ceiling would silently truncate exactly the tail queries
// this serves. Cost stays bounded per cell instead: extension cells
// are read at the pre-pin fine depth (the stamped law's runs-per-cell
// floor), never the pin's whole-cell depth. The window value comes
// from `config.yaml` (`vector.serve_near_tie_slack`, default = the
// measured real-query truth-cell slack p99, 0.287–0.294 across the
// #515 BioASQ diag configs; the dial grid read 0.9617 at 0.25 vs
// 0.9657 at 0.30 on the diag metric, Cohere controls unchanged at
// both) — a config default rather than a per-table drain stamp
// because the drain sample is corpus rows, which measure a different
// slack distribution than real queries (the same mismatch that
// under-stamped the width law on question-vs-passage corpora).

/// Default-path cell selection, shared by the hidden (post-drain) and user
/// (pre-drain) branches: probe the fine-ranked top cell, adding the grid's
/// top cell only when its own fine score is a genuine near-tie of the fine
/// winner (same relative window replica closure uses at drain time, so
/// probing and replication agree on what counts as a boundary). At the
/// shipped grid shapes (256/1024 cells) fine p1 coverage measures 1.000
/// (drain-diag, 1M–100M) on row-like queries. The #515 serve window
/// deliberately does NOT apply here: this arm gates wave-pooled, where
/// widening the cell sweep alone cannot deepen the read, so following
/// the ranking would add cells without adding recall.
fn fine_first_cell_selection(fine_ranked: &[(u32, f32)], grid_top: Option<u32>) -> Vec<u32> {
    let Some(&(fine_top, fine_top_score)) = fine_ranked.first() else {
        return grid_top.into_iter().collect();
    };
    let mut cells = vec![fine_top];
    if let Some(grid_top) = grid_top
        && grid_top != fine_top
    {
        let tie_threshold =
            relative_score_window(fine_top_score, REPLICA_CLOSURE_DISTANCE_RATIO - 1.0);
        let grid_top_fine_score = fine_ranked
            .iter()
            .find(|(cell, _)| *cell == grid_top)
            .map(|(_, score)| *score);
        if grid_top_fine_score.is_some_and(|score| score <= tie_threshold) {
            cells.push(grid_top);
        }
    }
    cells
}

/// An optional text-predicate filter for vector kNN search. When
/// supplied, kNN is ranked only among rows matching the predicate
/// (pushdown, not post-filter). Built from an FTS-indexed column, a
/// query string, and a [`BoolMode`].
pub struct VectorFilter<'a> {
    /// FTS-indexed column the predicate applies to.
    pub column: &'a str,
    /// Query string — tokenized with the index tokenizer.
    pub query: &'a str,
    /// Token matching mode (AND / OR).
    pub mode: BoolMode,
}

/// Prepared per-superfile allow-set for filtered vector kNN.
///
/// When `use_hidden_index` is true, `allow_by_uri` is keyed by hidden-index
/// superfile URIs (file-local ids). Otherwise it is keyed by user-table URIs.
#[derive(Clone)]
#[cfg(feature = "test-helpers")]
pub struct PreparedGlobalAllow {
    use_hidden_index: bool,
    allow_by_uri: HashMap<SuperfileUri, Arc<RoaringBitmap>>,
}

/// Prepared per-superfile allow-set for filtered vector kNN.
///
/// When `use_hidden_index` is true, `allow_by_uri` is keyed by hidden-index
/// superfile URIs (file-local ids). Otherwise it is keyed by user-table URIs.
#[derive(Clone)]
#[cfg(not(feature = "test-helpers"))]
pub(crate) struct PreparedGlobalAllow {
    use_hidden_index: bool,
    allow_by_uri: HashMap<SuperfileUri, Arc<RoaringBitmap>>,
}

/// Resolve stable user ids to their Parquet `(superfile, local_doc_id)`.
///
/// Contiguous id-ordered files use arithmetic. Cell-packed/gapped files are
/// read concurrently and each `_id` column is decoded at most once for the
/// entire top-k. The previous per-hit lookup could decode the same full column
/// twice per hit: once to identify its owner and again to locate its row.
/// Every id must be a row; the tests that pin placement use it.
#[cfg(test)]
async fn lookup_user_placements_by_id(
    manifest: &ManifestSnapshot,
    user_row_ids: &[i128],
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Vec<(Arc<SuperfileEntry>, u32)>, QueryError> {
    lookup_user_placements_by_id_opt(manifest, user_row_ids, op_stats)
        .await?
        .into_iter()
        .enumerate()
        .map(|(index, placement)| {
            placement.ok_or_else(|| {
                QueryError::Internal(format!("no user superfile owns id {}", user_row_ids[index]))
            })
        })
        .collect()
}

/// Resolve stable user ids to their Parquet `(superfile, local_doc_id)`, as
/// `lookup_user_placements_by_id` does, for ids that may no longer be rows —
/// `None` for one no live superfile owns (see [`MissingRow`]).
pub(crate) async fn lookup_user_placements_by_id_opt(
    manifest: &ManifestSnapshot,
    user_row_ids: &[i128],
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Vec<Option<(Arc<SuperfileEntry>, u32)>>, QueryError> {
    lookup_user_placements_in(manifest, user_row_ids, op_stats, |_| true).await
}

/// [`lookup_user_placements_by_id_opt`] over only the live superfiles
/// `searched` accepts: an id that only other superfiles own is `None`, and
/// their `_id` columns are never read nor indexed.
async fn lookup_user_placements_in(
    manifest: &ManifestSnapshot,
    user_row_ids: &[i128],
    op_stats: &Option<Arc<OpStatsCollector>>,
    searched: impl Fn(&SuperfileEntry) -> bool,
) -> Result<Vec<Option<(Arc<SuperfileEntry>, u32)>>, QueryError> {
    if user_row_ids.is_empty() {
        return Ok(Vec::new());
    }
    let id_column = manifest.options.id_column.as_str();
    let entries = manifest
        .get_all_superfiles_loaded()
        .await
        .map_err(QueryError::ManifestLoad)?;
    let mut placements: Vec<Option<(Arc<SuperfileEntry>, u32)>> = vec![None; user_row_ids.len()];
    // The ids' positions in id order, so each superfile finds the ids inside
    // its `[id_min, id_max]` span by binary search instead of scanning every
    // id: O(files x log ids) rather than O(files x ids).
    let mut by_id: Vec<usize> = (0..user_row_ids.len()).collect();
    by_id.sort_unstable_by_key(|&index| user_row_ids[index]);
    let in_span = |entry: &SuperfileEntry| {
        let start = by_id.partition_point(|&index| user_row_ids[index] < entry.id_min);
        let end = by_id.partition_point(|&index| user_row_ids[index] <= entry.id_max);
        &by_id[start..end.max(start)]
    };
    let mut gapped = Vec::new();
    // Uris in the current fresh read list, to evict cache entries for superfiles
    // that have since been superseded/GC'd (keeps the cache bounded to the live
    // set, no process-lifetime growth).
    let mut live_uris: HashSet<SuperfileUri> = HashSet::new();

    for entry in entries {
        live_uris.insert(entry.uri);
        if !searched(&entry) {
            continue;
        }
        let matching: Vec<usize> = in_span(&entry)
            .iter()
            .copied()
            .filter(|&index| placements[index].is_none())
            .collect();
        if matching.is_empty() {
            continue;
        }
        if row_id_from_manifest_entry(&entry, 0).is_some() {
            for index in matching {
                let local = u32::try_from(user_row_ids[index] - entry.id_min).map_err(|_| {
                    QueryError::Internal(format!(
                        "local_doc_id out of range for id {}",
                        user_row_ids[index]
                    ))
                })?;
                placements[index] = Some((Arc::clone(&entry), local));
            }
        } else {
            gapped.push(entry);
        }
    }

    // Resolve ids still unplaced (they live in GAPPED superfiles) via a
    // read-time cache: one immutable `stable_id -> local` index per gapped
    // superfile, keyed by (immutable) uri. Contiguous entries were
    // placed by arithmetic above and are never cached, so an all-contiguous
    // table caches nothing. A data change only builds the NEW superfiles;
    // unchanged ones stay cached and are never stale (#556).
    if !gapped.is_empty() {
        let slot = Arc::clone(&manifest.options.gapped_id_placement_cache);
        let version = manifest.get_manifest_id();
        // Under one short lock: prune MONOTONICALLY (only a generation at least
        // as new as the last prune may evict, so an older concurrent snapshot
        // never drops a newer snapshot's freshly-built maps — which would thrash
        // rebuilds under load), then take/create the per-uri single-flight cell
        // for each gapped superfile. Holding the `Arc<OnceCell>` keeps a
        // concurrent prune from dropping the cell out from under the build.
        let cells: Vec<(Arc<SuperfileEntry>, GappedPlacementCell)> = {
            let mut cache = slot.lock().await;
            // `>` not `>=`: a generation equal to the last prune has already
            // been pruned, and re-running `retain` for it walks the whole map
            // under this lock on EVERY projected query of a steady-state table
            // (the common case — the generation only moves on commit/compact).
            // The monotonic guarantee is unchanged: an older snapshot still
            // never evicts a newer one's freshly built maps.
            if version > cache.pruned_through {
                cache.entries.retain(|uri, _| live_uris.contains(uri));
                cache.pruned_through = version;
            }
            gapped
                .iter()
                .map(|e| {
                    let cell = Arc::clone(
                        cache
                            .entries
                            .entry(e.uri)
                            .or_insert_with(|| Arc::new(OnceCell::new())),
                    );
                    (Arc::clone(e), cell)
                })
                .collect()
        };
        // Build outside the lock. Each cell single-flights its superfile's index
        // (a second concurrent cold query for the same uri awaits this build,
        // not a duplicate one); the CPU inversion runs on the reader pool, not
        // the tokio blocking pool. `try_join_bounded` preserves `cells` order, so
        // the probe below stays deterministic in manifest order.
        // `unbuilt` is how many of those maps this call waits on: every gapped
        // file on a freshly started process, none once the cache is warm.
        let span = detail_span!(
            "vector.resolve_placement",
            gapped = cells.len(),
            unbuilt = cells.iter().filter(|(_, cell)| !cell.initialized()).count(),
        );
        let found: Vec<(Arc<SuperfileEntry>, Vec<(i128, Option<u32>)>)> = try_join_bounded(
            cells.into_iter().map(|(entry, cell)| {
                let mut ids: Vec<i128> = in_span(&entry)
                    .iter()
                    .map(|&index| user_row_ids[index])
                    .collect();
                ids.dedup();
                async move {
                    let index = cell
                        .get_or_try_init(|| {
                            build_gapped_placement_index(manifest, &entry, id_column, op_stats)
                        })
                        .await?;
                    let locals =
                        find_locals(manifest, &entry, index, ids, id_column, op_stats).await?;
                    Ok::<_, QueryError>((entry, locals))
                }
            }),
            manifest.options.superfiles_in_flight,
        )
        .instrument(span)
        .await?;
        // Probe in manifest (gapped) order: if an id is resident in two live
        // superfiles — an updated row's tombstoned-old copy plus its live copy,
        // both physical rows to `read_ids_for_locals` — first-wins resolves it to
        // the same superfile the pre-cache full scan did.
        for (entry, locals) in &found {
            for &i in in_span(entry) {
                if placements[i].is_none()
                    && let Ok(at) = locals.binary_search_by_key(&user_row_ids[i], |&(id, _)| id)
                    && let Some(local) = locals[at].1
                {
                    placements[i] = Some((Arc::clone(entry), local));
                }
            }
        }
    }

    Ok(placements)
}

/// Extract the `_id` column (column 0, Decimal128) of `batch` as `Vec<i128>`.
fn id_values_from_batch(batch: &RecordBatch) -> Result<Vec<i128>, QueryError> {
    batch
        .column(0)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .map(|a| a.values().to_vec())
        .ok_or_else(|| QueryError::Internal("_id column missing".into()))
}

/// The local row in `entry` of each of `ids` (ascending, distinct), paired
/// with it, found through `index`.
async fn find_locals(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    index: &GappedPlacementIndex,
    ids: Vec<i128>,
    id_column: &str,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Vec<(i128, Option<u32>)>, QueryError> {
    let by_search = |sorted: &SortedPlacementIndex, ids: Vec<i128>| {
        ids.into_iter()
            .map(|id| (id, sorted.local_for(id)))
            .collect()
    };
    let sidecar = match index {
        GappedPlacementIndex::Sorted(sorted) => return Ok(by_search(sorted, ids)),
        GappedPlacementIndex::Packed(kept) => match kept.get() {
            Some(sidecar) => Ok(Some(sidecar.clone())),
            None => {
                let reader = open_rows_for_ids(manifest, entry).await?;
                if let Some(stats) = op_stats {
                    stats.add_planned_read_ranges(1);
                }
                let sidecar = reader.fetch_id_sidecar().await;
                if let Ok(Some(sidecar)) = &sidecar {
                    keep_unless_local(&reader, sidecar, kept);
                }
                sidecar
            }
        },
    };
    let found = match sidecar {
        Ok(Some(sidecar)) => {
            let ids = ids.clone();
            let (found, search_ns) = run_on_pool(
                Some(&manifest.options.reader_pool),
                "id sidecar search",
                move || {
                    op_stats::timed_section(|| {
                        sidecar
                            .find(&ids)
                            .map(|locals| ids.into_iter().zip(locals).collect::<Vec<_>>())
                    })
                },
            )
            .await
            .map_err(|e| QueryError::Internal(e.to_string()))?;
            if let Some(stats) = op_stats {
                stats.add_kernel_cpu_ns(search_ns);
            }
            found
        }
        Ok(None) => Err(ReadError::MalformedKv(
            "the stable-id sidecar is gone".into(),
        )),
        Err(error) => Err(error),
    };
    match found {
        Ok(found) => Ok(found),
        // The column holds the same ids, so this lookup still answers.
        Err(error) => {
            warn!(
                uri = ?entry.uri,
                %error,
                "finding rows through the _id column this time, the id sidecar could not be searched"
            );
            let sorted = sorted_placement_index(manifest, entry, id_column, op_stats).await?;
            Ok(by_search(&sorted, ids))
        }
    }
}

/// Keep a copy of `sidecar` in `kept` when `reader`, which it was read from,
/// would download it again: without a disk cache, past its budget, or once the
/// file has left it.
fn keep_unless_local(reader: &SuperfileReader, sidecar: &IdSidecar, kept: &OnceCell<IdSidecar>) {
    if !reader.id_sidecar_is_local() {
        // Another lookup may have kept the same bytes first.
        let _ = kept.set(sidecar.detached());
    }
}

/// Open `entry` to read its ids alone.
async fn open_rows_for_ids(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
) -> Result<Arc<SuperfileReader>, QueryError> {
    superfile_rows_tiered(
        &manifest.options.store,
        manifest.options.disk_cache.as_ref(),
        manifest.options.storage.as_ref(),
        &entry.uri,
        &entry.storage_path(),
        entry.subsection_offsets.as_ref(),
        ReadIntent::Stream,
    )
    .await
    .map(|(reader, _)| reader)
    .map_err(QueryError::store)
}

/// Decide how one gapped superfile's rows are found by id (#556): through its
/// packed id sidecar once that passes its checks, else through a sorted copy of
/// its `_id` column. Memoized per uri by the caller's single-flight cell, so the
/// checks run once.
async fn build_gapped_placement_index(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    id_column: &str,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Arc<GappedPlacementIndex>, QueryError> {
    let reader = open_rows_for_ids(manifest, entry).await?;
    if reader.id_sidecar_is_packed() && id_column == reader.id_column() {
        let checked =
            with_checked_sidecar(manifest, entry, &reader, op_stats, |sidecar, _| Ok(sidecar))
                .await?;
        if let Some(sidecar) = checked {
            let kept = OnceCell::new();
            keep_unless_local(&reader, &sidecar, &kept);
            return Ok(Arc::new(GappedPlacementIndex::Packed(kept)));
        }
    }
    let sorted = sorted_placement_index(manifest, entry, id_column, op_stats).await?;
    Ok(Arc::new(GappedPlacementIndex::Sorted(sorted)))
}

/// One gapped superfile's sorted `stable_id -> local` index: read its `_id`
/// column once, then sort + dedup on the reader pool.
///
/// The index's RESIDENT bytes are deliberately not charged to the connection
/// memory budget, only its transient build scratch is. The budget gates
/// MANDATORY work: ingest reserves through `reserve_build_scratch`
/// (`writer.rs`) and HARD-FAILS when refused. A discretionary, rebuildable read
/// cache that pins budget bytes for as long as its superfile stays live can
/// push ingest over the ceiling and keep it there until compaction supersedes
/// that superfile, so the cache stays out of the accounted set. Resident cost
/// is bounded by the live gapped corpus (~20 B/row), the same
/// proportional-to-corpus class as the transposed-code cache, and every entry
/// is reconstructible from immutable bytes.
async fn sorted_placement_index(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    id_column: &str,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<SortedPlacementIndex, QueryError> {
    let locals = Arc::new((0..entry.n_docs as u32).collect::<Vec<u32>>());
    // Every row, so never the inline region: it is stored per cell, so
    // reading all of it costs one small read per cell, each rounded up to a
    // whole cache block. A cold file serves every row from its stable-id
    // sidecar in one range; see `read_ids_for_locals`.
    let ids = read_ids_for_locals(manifest, entry, &locals, id_column, false, op_stats).await?;
    // Build scratch only, released the moment the sorted arrays are extracted.
    // The transient peak holds all three vectors at once — the decoded `ids`
    // and `locals` are still alive while the `(i128, u32)` pairs they zip into
    // are built — so account for the sum rather than the pair vector alone
    // (which undercounts the real high-water mark by ~2.6x). Refusal degrades
    // to an unaccounted build rather than failing the query — the vector scan
    // degrades the same way.
    let scratch_bytes = ids.len()
        * (std::mem::size_of::<i128>()
            + std::mem::size_of::<u32>()
            + std::mem::size_of::<(i128, u32)>());
    let scratch = manifest
        .options
        .connection_memory_budget
        .try_reserve(scratch_bytes)
        .ok();
    let pool = Arc::clone(&manifest.options.reader_pool);
    let index = run_on_pool(Some(&pool), "gapped id-map", move || {
        let mut pairs: Vec<(i128, u32)> = ids.into_iter().zip(locals.iter().copied()).collect();
        // Sort by id, ties by local, so dedup keeps the SMALLEST local for a
        // repeated id — first-wins in Parquet row order, matching the old scan.
        pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        pairs.dedup_by_key(|p| p.0);
        let mut sorted_ids = Vec::with_capacity(pairs.len());
        let mut sorted_locals = Vec::with_capacity(pairs.len());
        for (id, local) in pairs {
            sorted_ids.push(id);
            sorted_locals.push(local);
        }
        // Scratch is dead here; release before the index outlives it.
        drop(scratch);
        SortedPlacementIndex::new(sorted_ids, sorted_locals)
    })
    .await
    .map_err(|e| QueryError::Internal(e.to_string()))?;
    Ok(index)
}

/// Resolve a stable row id from manifest span arithmetic when the superfile
/// body stores rows in contiguous id order. `None` when the id span is gapped
/// (not a single contiguous append), so the caller must read the `_id` column.
pub(crate) fn row_id_from_manifest_entry(
    entry: &SuperfileEntry,
    local_doc_id: u32,
) -> Option<i128> {
    if entry.vector_layout == VectorLayout::MultiCellIvf {
        return None;
    }
    let n_docs = i128::from(entry.n_docs);
    let span = entry.id_max.checked_sub(entry.id_min)?.checked_add(1)?;
    if n_docs == 0 || span != n_docs {
        return None;
    }
    Some(entry.id_min + i128::from(local_doc_id))
}

/// Stable `_id` for every row in `entry` (`local` → `id_min + local` when the
/// manifest span is contiguous, else targeted column reads). Same tier order as
/// [`hidden_hits_user_ids`]: span arithmetic → resident `take_by_local_doc_ids`
/// → [`read_ids_for_locals`].
pub(crate) async fn stable_ids_by_local_for_routing(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    reader: &SuperfileReader,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Vec<i128>, QueryError> {
    if row_id_from_manifest_entry(entry, 0).is_some() {
        return Ok((0..entry.n_docs as u32)
            .map(|local| entry.id_min + i128::from(local))
            .collect());
    }
    let locals = Arc::new((0..reader.n_docs() as u32).collect::<Vec<u32>>());
    // Hidden cell superfiles inline the stable `_id` in the IVF blob — resolve
    // straight from it (resident; no scalar `_id` column read) before falling
    // back to the column.
    if let Some(ids) = reader
        .vec()
        .and_then(|v| v.inline_stable_ids_for_locals(&locals))
    {
        return Ok(ids);
    }
    let id_column = reader.id_column();
    if reader.parquet_bytes().is_some() {
        let batch = reader.take_by_local_doc_ids(&locals, &[id_column])?;
        return id_values_from_batch(&batch);
    }
    read_ids_for_locals(manifest, entry, &locals, id_column, true, op_stats).await
}

/// Read the `_id` column values at `local_ids` (in caller order) from one
/// superfile. Routed through the disk cache as a resident (mmap) read when a
/// cache is attached; falls back to object-store range GETs on lazy readers.
///
/// Every source holds the same ids in the same row order; `allow_inline_region`
/// picks the cheaper one for the rows asked for:
///
///   - `true`: the vector blob's inline `_id` region, stored once per cell.
///     Free when resident; cold, it costs one read per cell the rows touch,
///     so it suits a few rows.
///   - `false`: the scalar `_id` column, one chunk per row group, read
///     through its page index, so it suits rows spread over a file.
///
/// Every row of a cold file comes from the packed stable-id sidecar instead,
/// whichever is asked for: one contiguous range of a few bytes per row,
/// where either source above costs a read per cell or per column chunk.
/// A file whose vector blob carries rows the Parquet body does not (boundary
/// stubs) never reads the inline region; its order would not match.
async fn read_ids_for_locals(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    local_ids: &Arc<Vec<u32>>,
    id_column: &str,
    allow_inline_region: bool,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Vec<i128>, QueryError> {
    // Storage is optional: store-only tables (no object-store backend) serve
    // the superfile bytes from the in-memory reader cache. Cell-ordered
    // MultiCell user commits resolve `_id` through here even without storage.
    let storage = manifest.options.storage.as_ref();
    let store = Arc::clone(&manifest.options.store);
    let disk_cache = manifest.options.disk_cache.as_ref();
    // The inline ids live in the vector blob; every other source of `_id` is
    // outside it, so without them its index stays unopened.
    let reader = match allow_inline_region {
        true => {
            dispatch::open_reader(&store, disk_cache, storage, entry, ReadIntent::Stream).await?
        }
        false => {
            dispatch::open_rows(&store, disk_cache, storage, entry, ReadIntent::Stream).await?
        }
    };
    // The inline IVF region is usable as an `_id` source only when its rows
    // map 1:1 to Parquet rows. Boundary-replicated user commits break that:
    // the IVF carries stub rows beyond the Parquet count, so inline order
    // diverges from Parquet row order and the shortcut would pair ids with
    // the wrong locals. Hidden cells keep the shortcut — their replicas are
    // real Parquet rows, so the counts (and orders) match.
    let inline_usable =
        allow_inline_region && reader.vec().is_none_or(|v| v.n_docs() == reader.n_docs());
    if inline_usable {
        // The inline-region read is one planned range per file — the plan
        // requests it identically whether it resolves resident or cold.
        // Hidden cell superfiles inline the stable `_id` in the IVF blob — resolve
        // straight from it (resident; no scalar `_id` column read) when available.
        // Resident decode is CPU over the whole requested row set — the
        // placement-index build asks for EVERY row of the superfile — so it
        // rides the reader pool and this task awaits a oneshot, per the
        // rayon-for-CPU / tokio-for-I/O contract. Running it inline blocks a
        // tokio worker for the length of a full-column decode, stalling every
        // other query's I/O on that worker.
        let resident = {
            let reader = Arc::clone(&reader);
            // Arc clone, not a buffer copy: the placement-index build
            // passes EVERY row of the superfile here, so copying to
            // satisfy the 'static bound would double a 10M-row locals
            // list (~40 MB) per build.
            let locals = Arc::clone(local_ids);
            run_on_pool(
                Some(&manifest.options.reader_pool),
                "inline stable-id decode",
                move || {
                    reader
                        .vec()
                        .and_then(|v| v.inline_stable_ids_for_locals(&locals))
                },
            )
            .await
            .map_err(|e| QueryError::Internal(e.to_string()))?
        };
        if let Some(ids) = resident {
            if let Some(stats) = op_stats {
                stats.add_planned_read_ranges(1);
            }
            return Ok(ids);
        }
    }
    // Cold, and asked for every row: the sidecar holds them all in one
    // range of a few bytes per row, where the inline region costs a read per
    // cell and the column a read per row-group chunk (`id_sidecar_serves`
    // says when it applies).
    if reader.id_sidecar_serves(local_ids, id_column)
        && let Some(ids) = ids_from_sidecar(manifest, entry, &reader, local_ids, op_stats).await?
    {
        return Ok(ids);
    }
    if inline_usable {
        // Cold path: fetch the inline region async when present but not resident.
        if let Some(v) = reader.vec()
            && let Some(ids) = v.inline_stable_ids_for_locals_async(local_ids).await?
        {
            if let Some(stats) = op_stats {
                stats.add_planned_read_ranges(1);
            }
            return Ok(ids);
        }
    }
    if reader.parquet_bytes().is_some() {
        // Same bridge as the inline path: a Parquet column take over the
        // requested rows is CPU, not I/O.
        let (batch, decode_ns) = {
            let reader = Arc::clone(&reader);
            let locals = Arc::clone(local_ids);
            let id_column = id_column.to_string();
            run_on_pool(
                Some(&manifest.options.reader_pool),
                "scalar id decode",
                move || {
                    op_stats::timed_section(|| {
                        reader
                            .take_by_local_doc_ids(&locals, &[id_column.as_str()])
                            .map_err(QueryError::from)
                    })
                },
            )
            .await
            .map_err(|e| QueryError::Internal(e.to_string()))?
        };
        if let Some(stats) = op_stats {
            stats.add_kernel_cpu_ns(decode_ns);
        }
        return id_values_from_batch(&batch?);
    }
    let batch = take_rows_byte_source(
        &reader,
        local_ids,
        &[id_column],
        Some(&manifest.options.reader_pool),
        Some(&manifest.options.connection_memory_budget),
    )
    .await
    .map_err(QueryError::DataFusion)?;
    id_values_from_batch(&batch)
}

/// The `_id`s of `local_ids` from `reader`'s stable-id sidecar, or `None` when
/// [`with_checked_sidecar`] has none to give. A doc past the file's end is the
/// caller's error, returned as such, and leaves the sidecar unmarked.
async fn ids_from_sidecar(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    reader: &SuperfileReader,
    local_ids: &Arc<Vec<u32>>,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Option<Vec<i128>>, QueryError> {
    let locals = Arc::clone(local_ids);
    with_checked_sidecar(manifest, entry, reader, op_stats, move |_, every| {
        locals
            .iter()
            .map(|&doc_id| {
                every
                    .get(doc_id as usize)
                    .copied()
                    .ok_or(ReadError::DocIdOutOfRange {
                        doc_id,
                        n_docs: every.len() as u64,
                    })
            })
            .collect()
    })
    .await
}

/// What `take` makes of `reader`'s stable-id sidecar and the ids it decodes to:
/// one ranged read for the whole sidecar, decoded and checked on the reader
/// pool (`IdSidecar::verified_ids`), where `take` runs too. `None` sends the
/// caller to another source, which holds the same ids in the same row order:
///
///   - no sidecar, or one this table already found damaged;
///   - the read failed: nothing is known about the sidecar's bytes, so it is
///     not marked and a later read tries it again;
///   - it does not decode or fails its checks: recorded in the table, so no
///     later read fetches or warns about it again, through this reader or
///     any that replaces it once the cache evicts this one.
async fn with_checked_sidecar<T: Send + 'static>(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    reader: &SuperfileReader,
    op_stats: &Option<Arc<OpStatsCollector>>,
    take: impl FnOnce(IdSidecar, Vec<i128>) -> Result<T, ReadError> + Send + 'static,
) -> Result<Option<T>, QueryError> {
    let damaged = &manifest.options.damaged_id_sidecars;
    if damaged.lock().is_ok_and(|set| set.contains(&entry.uri)) {
        return Ok(None);
    }
    let sidecar = match reader.fetch_id_sidecar().await {
        Ok(Some(sidecar)) => sidecar,
        Ok(None) => return Ok(None),
        Err(error) => {
            warn!(
                uri = ?entry.uri,
                %error,
                "reading _id from the column this time, the id sidecar fetch failed"
            );
            return Ok(None);
        }
    };
    let metadata = reader.parquet_metadata();
    let id_column = reader.id_column().to_string();
    let id_range = (entry.id_min, entry.id_max);
    let (decoded, decode_ns) = run_on_pool(
        Some(&manifest.options.reader_pool),
        "id sidecar decode",
        move || {
            op_stats::timed_section(|| {
                let every = sidecar.verified_ids(&metadata, &id_column, id_range)?;
                take(sidecar, every)
            })
        },
    )
    .await
    .map_err(|e| QueryError::Internal(e.to_string()))?;
    if let Some(stats) = op_stats {
        stats.add_kernel_cpu_ns(decode_ns);
    }
    match decoded {
        Ok(taken) => {
            if let Some(stats) = op_stats {
                stats.add_planned_read_ranges(1);
            }
            Ok(Some(taken))
        }
        Err(error @ ReadError::DocIdOutOfRange { .. }) => Err(QueryError::from(error)),
        Err(error) => {
            if let Ok(mut set) = damaged.lock() {
                set.insert(entry.uri);
            }
            warn!(
                uri = ?entry.uri,
                %error,
                "reading _id from the column, the id sidecar is damaged"
            );
            Ok(None)
        }
    }
}

/// Remap step 1 (deduped): resolve the user `_id` that dual-write stamped into
/// each hidden-index hit, returned in `hidden_hits` order.
///
/// Arithmetic when a hidden superfile's id span is contiguous. The hidden index
/// is cell-partitioned, so a cell aggregates scattered user ids and its id
/// range is usually gapped — `id_min + local` rarely holds — so the common case
/// is a column read. Hits are grouped by hidden superfile so each gapped
/// superfile's `_id` column is read **once** (resident via the disk cache),
/// reading only the rows the hits touch — versus the previous per-hit
/// object-store read that dominated warm latency.
async fn hidden_hits_user_ids(
    hidden_manifest: &ManifestSnapshot,
    hidden_hits: &[SuperfileHit],
    id_column: &str,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<Vec<i128>, QueryError> {
    let mut ids = vec![0i128; hidden_hits.len()];
    let mut by_superfile: HashMap<SuperfileUri, Vec<usize>> = HashMap::new();
    for (i, hit) in hidden_hits.iter().enumerate() {
        // Piggyback fast path: the search already resolved the user `_id`
        // from the inline region (prefetched in the fan-out wave) and stamped
        // it here — reuse it and skip this superfile's region/scalar read
        // entirely. Hits without it (incoming superfiles have no inline
        // region) fall through to the grouped read below.
        if let Some(id) = hit.stable_id {
            ids[i] = id;
            continue;
        }
        by_superfile.entry(hit.superfile).or_default().push(i);
    }
    for (uri, idxs) in by_superfile {
        let entry = hidden_manifest
            .lookup_superfile_entry(uri)
            .await
            .map_err(QueryError::ManifestLoad)?
            .ok_or_else(|| {
                QueryError::Internal(format!("hidden superfile {uri:?} missing from manifest"))
            })?;
        // Contiguous span → arithmetic, no read.
        if row_id_from_manifest_entry(&entry, 0).is_some() {
            for &i in &idxs {
                ids[i] = entry.id_min + i128::from(hidden_hits[i].local_doc_id);
            }
            continue;
        }
        // Gapped span → one resident read of just the rows these hits touch.
        let locals = Arc::new(
            idxs.iter()
                .map(|&i| hidden_hits[i].local_doc_id)
                .collect::<Vec<u32>>(),
        );
        let vals = read_ids_for_locals(hidden_manifest, &entry, &locals, id_column, true, op_stats)
            .await?;
        for (j, &i) in idxs.iter().enumerate() {
            ids[i] = vals[j];
        }
    }
    Ok(ids)
}

/// Column positions in the batch [`hits_id_score_batch`] synthesizes.
const ID_SCORE_ID_COLUMN: usize = 0;
const ID_SCORE_SCORE_COLUMN: usize = 1;

/// Position of `name` in the batch [`hits_id_score_batch`] synthesizes,
/// or `None` when it is a user column that needs a data page.
///
/// THE rule for which columns come free with the search wave: the ids
/// are stamped on the hits and the scores are the kernel's output, so
/// any subset or ordering of the two serves without resolving
/// placements. Both entry points classify through this one function —
/// the public API by name directly, the SQL TVF by mapping its
/// DataFusion column indices back to names — so a third free column
/// cannot be added to one path and forgotten on the other.
pub(crate) fn free_column_slot(name: &str, id_column: &str) -> Option<usize> {
    // An id column literally named `score` makes the two free names one
    // name: the match below would answer `score` with the id slot. The
    // general path resolves it the same way (`index_of` takes the first
    // field, which is the id), so this changes no result today — it
    // stops the two paths from drifting if either resolution order
    // changes, and keeps the classifier from silently answering an
    // ambiguous request.
    if id_column == SCORE_COLUMN {
        return None;
    }
    match name {
        n if n == id_column => Some(ID_SCORE_ID_COLUMN),
        n if n == SCORE_COLUMN => Some(ID_SCORE_SCORE_COLUMN),
        _ => None,
    }
}

/// Whether `_id` and `score` unambiguously name the free columns for
/// this table — i.e. no user column shadows either.
///
/// Arrow permits duplicate field names and nothing rejects a user
/// column called `score` (or one matching the id column) at create
/// time. When one exists, `output_schema_with_score` carries the name
/// twice and the general path's `index_of` resolves it to the USER
/// column, decoding real data. The fast path would answer the same
/// projection with the synthesized value instead — a different result,
/// not just a different route — so it must decline. Checked against
/// the user-declared schema, which is a handful of fields and needs no
/// allocation (building the scalar schema per query would cost the
/// fast path the very work it exists to skip).
pub(crate) fn free_columns_unambiguous(user_schema: &Schema, id_column: &str) -> bool {
    id_column != SCORE_COLUMN
        && !user_schema
            .fields()
            .iter()
            .any(|f| f.name() == SCORE_COLUMN || f.name() == id_column)
}

/// Public-API projection policy: positions into the synthesized batch,
/// or `None` when the projection needs the general path.
///
/// `None` (engine-native) is the `_id` + `score` pair. An EMPTY
/// projection takes the general path: a zero-column batch carries its
/// row count differently, and reproducing that here would be a second
/// contract to maintain for a degenerate input. (The SQL TVF keeps its
/// own policy for empty — DataFusion emits one for `COUNT(*)`-shaped
/// plans, where a zero-column batch is exactly what it wants.)
pub(crate) fn id_score_projection_indices(
    projection: Option<&[&str]>,
    id_column: &str,
) -> Option<Vec<usize>> {
    let Some(names) = projection else {
        return Some(vec![ID_SCORE_ID_COLUMN, ID_SCORE_SCORE_COLUMN]);
    };
    if names.is_empty() {
        return None;
    }
    names
        .iter()
        .map(|name| free_column_slot(name, id_column))
        .collect()
}

/// SQL table-function projection policy: positions into the synthesized
/// `_id` + `score` batch for the columns `projection` asks of
/// `output_schema` (`None` asks for all of them), or `None` when one of
/// them needs the general path.
///
/// Same rule as the public API, classified through the same function
/// ([`free_column_slot`]): each requested DataFusion column index is mapped
/// back to its name. Empty stays `Some([])` here: DataFusion emits an empty
/// projection for `COUNT(*)`-shaped plans, where a zero-column batch is the
/// wanted output (the public API sends empty down the general path instead).
///
/// Arrow permits duplicate field names, so a user column literally named
/// `score` (or matching the id column) would make the name lookup
/// ambiguous; the fast path is declined outright in that case.
pub(crate) fn sql_id_score_projection(
    output_schema: &Schema,
    projection: Option<&[usize]>,
    id_column: &str,
) -> Option<Vec<usize>> {
    let ambiguous = |name: &str| {
        output_schema
            .fields()
            .iter()
            .filter(|f| f.name() == name)
            .count()
            > 1
    };
    if ambiguous(id_column) || ambiguous(SCORE_COLUMN) {
        return None;
    }
    let all: Vec<usize>;
    let requested = match projection {
        Some(requested) => requested,
        None => {
            all = (0..output_schema.fields().len()).collect();
            &all
        }
    };
    requested
        .iter()
        .map(|&idx| {
            output_schema
                .fields()
                .get(idx)
                .and_then(|f| free_column_slot(f.name(), id_column))
        })
        .collect()
}

fn is_hidden_vector_manifest(manifest: &ManifestSnapshot) -> bool {
    matches!(
        manifest.partition_strategy(),
        Some(PartitionStrategy::VectorCell { .. })
    )
}

/// Build `_id` + `score` directly from search-wave stable-ID stamps.
///
/// Identity resolution belongs before this boundary. Reaching output
/// materialization without a stamp is an upstream query bug; this function
/// never opens a manifest part or Parquet `_id` page.
pub(crate) fn hits_id_score_batch(
    user_reader: &SupertableReader,
    hits: &[SuperfileHit],
) -> Result<RecordBatch, QueryError> {
    let mut ids = Vec::with_capacity(hits.len());
    let mut scores = Vec::with_capacity(hits.len());
    for hit in hits {
        let id = hit.stable_id.ok_or_else(|| {
            QueryError::Internal(format!(
                "hit {:?}/{} missing stable _id before output materialization",
                hit.superfile, hit.local_doc_id
            ))
        })?;
        ids.push(id);
        scores.push(hit.score);
    }
    id_score_batch(user_reader, &ids, &scores).map_err(|e| QueryError::Internal(e.to_string()))
}

/// What placement does with a hit whose `_id` no live superfile owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingRow {
    /// A search hit's id should always be a row of the query's snapshot, so
    /// a missing one is a hidden index holding a row the user table retired
    /// (a mutation it never recorded), one from a newer snapshot, or an id
    /// stored wrong that no row ever had. In every case the row is not in
    /// the snapshot the query reads, so the hit is left out, as a deleted
    /// row is, and logged once per table handle: failing the whole search
    /// for one stale hit would take every query that reaches it down.
    Drift,
    /// A graph walk reaches rows through an edge table that can lag the
    /// rows it names; one gone since the edge was written is skipped, as a
    /// deleted row is.
    #[cfg(feature = "graph-index")]
    Skip,
}

/// Locate each hit's user-table `(superfile, local_doc_id)` for scalar
/// column decode. Hidden-index hits already carry the user `_id` on
/// `stable_id`; user-table hits pass through unchanged.
pub(crate) async fn user_placement_for_scalar_resolve(
    user_reader: &SupertableReader,
    hits: &[SuperfileHit],
) -> Result<Vec<SuperfileHit>, QueryError> {
    place_for_scalar_resolve(user_reader, hits, MissingRow::Drift).await
}

/// [`user_placement_for_scalar_resolve`] with `missing` saying what a hit
/// whose id is no row becomes. A hit of [`SuperfileUri::UNPLACED`] — one
/// known by its `_id` alone (`SuperfileHit::by_id`) — is placed by the id
/// without a manifest lookup, like a hidden-index hit.
pub(crate) async fn place_for_scalar_resolve(
    user_reader: &SupertableReader,
    hits: &[SuperfileHit],
    missing: MissingRow,
) -> Result<Vec<SuperfileHit>, QueryError> {
    if hits.is_empty() {
        return Ok(Vec::new());
    }
    let user_manifest = user_reader.manifest();
    let id_column = user_reader.options().id_column.as_str();
    let hidden_manifest = user_reader.vector_index_table().map(|vit| {
        Arc::clone(
            vit.pinned_reader_with(user_reader.op_stats.clone())
                .manifest(),
        )
    });
    let deleted = user_reader.vector_index_table().and_then(|vit| {
        vit.pinned_reader_with(user_reader.op_stats.clone())
            .hidden_deleted_ids()
            .ok()
    });
    let mut out: Vec<Option<SuperfileHit>> = vec![None; hits.len()];
    let mut placement_requests: Vec<(usize, i128)> = Vec::new();
    for (i, hit) in hits.iter().enumerate() {
        if hit.superfile != SuperfileUri::UNPLACED
            && let Some(user_entry) = user_manifest
                .lookup_superfile_entry(hit.superfile)
                .await
                .map_err(QueryError::ManifestLoad)?
            && !(user_entry.vector_layout == VectorLayout::MultiCellIvf && hit.stable_id.is_some())
        {
            out[i] = Some(*hit);
            continue;
        }
        let user_row_id = if let Some(id) = hit.stable_id {
            id
        } else if let Some(ref hm) = hidden_manifest {
            hidden_hits_user_ids(
                hm,
                std::slice::from_ref(hit),
                id_column,
                &user_reader.op_stats,
            )
            .await?[0]
        } else {
            return Err(QueryError::Internal(format!(
                "hit superfile {:?} missing from manifests",
                hit.superfile
            )));
        };
        if deleted
            .as_ref()
            .is_some_and(|d| d.binary_search(&user_row_id).is_ok())
        {
            continue;
        }
        placement_requests.push((i, user_row_id));
    }
    let requested_ids: Vec<i128> = placement_requests.iter().map(|(_, id)| *id).collect();
    let placements =
        lookup_user_placements_by_id_opt(user_manifest, &requested_ids, &user_reader.op_stats)
            .await?;
    if missing == MissingRow::Drift {
        let unowned: Vec<i128> = requested_ids
            .iter()
            .zip(&placements)
            .filter(|(_, placement)| placement.is_none())
            .map(|(id, _)| *id)
            .collect();
        if let Some(first) = unowned.first()
            && user_reader.first_unowned_hits()
        {
            warn!(
                n_hits = unowned.len(),
                first_id = %first,
                "vector search: hits whose _id no user superfile of the query's snapshot owns \
                 were left out (said once per table handle). The hidden vector index holds \
                 rows the user table retired or committed after this snapshot, or an id \
                 stored wrong that no row ever had"
            );
        }
    }
    for ((index, stable_id), placement) in placement_requests.into_iter().zip(placements) {
        let Some((entry, local_doc_id)) = placement else {
            continue;
        };
        out[index] = Some(SuperfileHit {
            superfile: entry.uri,
            local_doc_id,
            score: hits[index].score,
            stable_id: Some(stable_id),
        });
    }
    Ok(out.into_iter().flatten().collect())
}

/// Score one deferred cell's fp32 centroids into `candidates` — shared by
/// the centroid-section (hidden) and full-part (user) rescore sources.
/// Returns false when the entry's summary doesn't validate against the
/// fp32 slice (caller keeps the cell deferred for the per-superfile
/// fallback wave).
fn score_cell_fp32(
    superfiles: &[Arc<SuperfileEntry>],
    column: FieldId,
    d: &DeferredCellRescore,
    fp32: &[f32],
    query: &[f32],
    metric: Metric,
    candidates: &mut Vec<FineCandidate>,
) -> bool {
    let entry = &superfiles[d.si];
    let Some(cell) = entry
        .vector_summary
        .get(&column)
        .and_then(|vs| vs.cells.iter().find(|cell| cell.cell_id == d.cell_id))
    else {
        return false;
    };
    let dim = cell.clusters.dim as usize;
    if dim == 0 || fp32.len() != cell.clusters.n_cent as usize * dim {
        return false;
    }
    for (local, centroid) in fp32.chunks_exact(dim).enumerate() {
        let count = cell.clusters.counts.get(local).copied().unwrap_or(0) as u64;
        if count == 0 {
            continue;
        }
        let score = distance(metric, query, centroid);
        candidates.push((d.si, d.flat_base + local as u32, score, d.cell_id, count));
    }
    true
}

/// Assemble the persisted `hnsw` data bundle at drain time: walk
/// every superfile's materialized Sq16 rows for `column`, pool the
/// node-ordered code plane and the stable-doc-id map, build the HNSW over
/// the codes, and return the encoded bundle bytes. `Ok(None)` when the
/// column is absent, not Sq16, or empty; `Err` only on a genuine read
/// fault (the drain treats that as "skip the graph", never fatal).
/// Rotation seed for a freshly built Sq4 resident plane. Private to the
/// plane (it need not match the column's RaBitQ rotation — any seeded
/// orthogonal rotation isotropizes the coordinates); persisted in the
/// bundle so decode reconstructs the identical rotation, and inherited by
/// incremental drains like the ruler and `(m0, ef)`.
const HNSW_PLANE_ROT_SEED: u64 = 0x5147_5240_7031_A11E;

/// Held-out query count for calibration recall measurement.
const HNSW_CALIB_QUERIES: usize = 200;
/// The `k` calibration and the incremental recall re-check measure at (the
/// engine's recall@10 acceptance anchor).
const HNSW_CALIB_RECALL_K: usize = 10;
/// Deterministic calibration seed (no wall-clock / system randomness).
const HNSW_CALIB_SEED: u64 = 0x_C0FF_EE00_CA11_B000;

/// Gather the Sq16 code plane for `column` across all superfiles, in manifest
/// order (so a full collection aligns positionally with the `doc_ids` gathered
/// in the same order). `stride_step = Some(k)` keeps only every k-th row — a
/// coarse, deterministic, evenly-spread sample that lets the probe bound its
/// memory to ~`n/k` rows instead of the whole plane; `None` collects every row.
/// The node-ordered rerank plane a resident-index build gathers, in the form the
/// column's ruler needs. Cosine keeps the raw fixed-grid Sq16 codes (used
/// verbatim); a fitted-ruler metric (`Sq16Adaptive`, whose codes are
/// per-cluster) is decoded to fp32 so the caller can refit it onto ONE global
/// ruler. Node ordering is identical either way — the gather iteration is what
/// defines what node index N means, and the metric only changes the payload.
pub(crate) enum GatheredPlane {
    /// `rows × dim × 2` fixed-grid Sq16 code bytes (cosine).
    Codes(Vec<u8>),
    /// `rows × dim` decoded fp32, row-major (a fitted-ruler metric).
    Fp32(Vec<f32>),
}

impl Default for GatheredPlane {
    /// An empty cosine plane — the placeholder `std::mem::take` leaves behind
    /// once the build has consumed the gathered plane.
    fn default() -> Self {
        GatheredPlane::Codes(Vec::new())
    }
}

impl GatheredPlane {
    /// Decoded/carried row count implied by the payload length and `dim`.
    fn rows(&self, dim: usize) -> usize {
        match self {
            GatheredPlane::Codes(b) => b.len() / (dim * 2),
            GatheredPlane::Fp32(f) => f.len() / dim,
        }
    }

    /// Build the resident scorer this plane serves: the fixed cosine grid for
    /// raw codes, or a freshly-fitted global ruler over the decoded fp32.
    fn into_scorer(self, dim: usize, len: usize, metric: Metric) -> Sq16Scorer {
        match self {
            GatheredPlane::Codes(b) => Sq16Scorer::from_codes(b, dim, len),
            GatheredPlane::Fp32(f) => Sq16Scorer::from_fp32_metric(&f, dim, len, metric),
        }
    }

    /// The raw Sq16 code bytes; valid only for the cosine (`Codes`) plane the
    /// flat arm gathers (it is metric-gated to cosine, so it never sees fp32).
    fn expect_codes(self) -> Vec<u8> {
        match self {
            GatheredPlane::Codes(b) => b,
            GatheredPlane::Fp32(_) => {
                unreachable!("flat index build gathers a cosine (Codes) plane")
            }
        }
    }
}

/// Decode one materialized single-`u16` rerank row (`Sq16Adaptive`) to fp32
/// through its per-cluster ruler — the reconstruction the metric-aware graph
/// refits onto one global ruler at drain, the same transient fp32 the IVF merge
/// transcode already produces. `out.len() == dim`.
fn decode_adaptive_row_into(enc: &EncodedCellRow, out: &mut [f32]) {
    dequantize_sq16_adaptive_into(&enc.codes, &enc.scale, &enc.offset, out);
}

pub(crate) async fn collect_hnsw_plane(
    manifest: &ManifestSnapshot,
    column: &str,
    dim: usize,
    stride_step: Option<usize>,
    metric: Metric,
) -> Result<GatheredPlane, QueryError> {
    let stride = dim * 2;
    let metric_aware = metric != Metric::Cosine;
    let store = Arc::clone(&manifest.options.store);
    let disk_cache = manifest.options.disk_cache.clone();
    let storage = manifest.options.storage.clone();
    let empty_superseded = BTreeMap::new();
    let superseded = manifest.get_superseded_cells().unwrap_or(&empty_superseded);
    let mut codes: Vec<u8> = Vec::new();
    let mut fp32: Vec<f32> = Vec::new();
    let mut scratch = vec![0.0f32; dim];
    let mut gi: usize = 0;
    for entry in manifest.get_all_superfiles() {
        let reader = dispatch::open_reader(
            &store,
            disk_cache.as_ref(),
            storage.as_ref(),
            entry,
            ReadIntent::Stream,
        )
        .await?;
        let Some(vr) = reader.vec() else { continue };
        let Some(file_column) = reader.vector_label(manifest.field_id(column), column) else {
            continue;
        };
        // `None` is a file without the column; a failed read fails the build,
        // which then publishes nothing rather than an index missing this file.
        let Some(rows) = vr
            .materialized_index_rows_excluding_async(
                file_column,
                superseded.get(&entry.superfile_id),
            )
            .await
            .map_err(|error| error.within(format_args!("superfile {}", entry.superfile_id)))?
        else {
            continue;
        };
        for row in rows {
            if row.encoded.codes.len() != stride {
                return Err(QueryError::Internal(format!(
                    "hnsw: Sq16 row length {} != dim*2 ({stride}) on column `{column}`",
                    row.encoded.codes.len()
                )));
            }
            let keep = match stride_step {
                Some(k) => gi.is_multiple_of(k),
                None => true,
            };
            if keep {
                if metric_aware {
                    decode_adaptive_row_into(&row.encoded, &mut scratch);
                    fp32.extend_from_slice(&scratch);
                } else {
                    codes.extend_from_slice(&row.encoded.codes);
                }
            }
            gi += 1;
        }
    }
    Ok(if metric_aware {
        GatheredPlane::Fp32(fp32)
    } else {
        GatheredPlane::Codes(codes)
    })
}

/// Cheap metadata-only row count for `column` across all superfiles, excluding
/// superseded cells — WITHOUT decoding any code plane. Returns the exact same
/// row total that the decode passes ([`collect_hnsw_codes`] /
/// `materialized_index_rows_excluding_async`) would produce, by mirroring their
/// column gate and superseded-cell exclusion against per-cell doc counts from
/// the blob directory. This lets [`assemble_hnsw_sections`] size the probe's
/// strided step up front, so it can emit the stable doc-ids and the strided
/// probe sample in a SINGLE decode of each superfile instead of two.
async fn count_hnsw_rows(manifest: &ManifestSnapshot, column: &str) -> Result<usize, QueryError> {
    let store = Arc::clone(&manifest.options.store);
    let disk_cache = manifest.options.disk_cache.clone();
    let storage = manifest.options.storage.clone();
    let empty_superseded = BTreeMap::new();
    let superseded = manifest.get_superseded_cells().unwrap_or(&empty_superseded);
    let mut n: usize = 0;
    for entry in manifest.get_all_superfiles() {
        let reader = dispatch::open_reader(
            &store,
            disk_cache.as_ref(),
            storage.as_ref(),
            entry,
            ReadIntent::Stream,
        )
        .await?;
        let Some(vr) = reader.vec() else { continue };
        // The file's label for the column (see `vector_label`).
        if !reader
            .vector_label(manifest.field_id(column), column)
            .is_some_and(|file_column| vr.has_index_column(file_column))
        {
            continue;
        }
        let sup = superseded.get(&entry.superfile_id);
        if sup.is_none_or(|s| s.is_empty()) || !vr.is_multi_cell() {
            // No exclusions (or v1): the whole blob's rows are counted, exactly
            // as the decode path takes every materialized row.
            n += vr.n_docs() as usize;
        } else {
            // Multi-cell with superseded cells: count only the cells the decode
            // path keeps (it drops superseded cells' rows).
            for &cell_id in vr.packed_cell_ids() {
                if sup.is_some_and(|s| s.contains(&cell_id)) {
                    continue;
                }
                n += vr.packed_cell_n_docs(cell_id).unwrap_or(0) as usize;
            }
        }
    }
    Ok(n)
}

/// Why a resident vector index is not available — the graph's or the flat
/// plane's, at build time or at serve time.
///
/// Returned rather than logged, and returned rather than collapsed into `None`.
/// A sentinel `None` makes the CALLER decide what to say, which in practice
/// means it says nothing: a table configured for one index quietly serves
/// another, and the only way to tell is that the numbers look like the mode you
/// did not ask for. Carrying the reason means the fallback is still automatic
/// but never silent, and the reason survives whether or not a subscriber is
/// installed to print it.
#[derive(Debug)]
pub(crate) enum IndexUnavailable {
    /// The manifest declares no such vector column.
    NoSuchColumn {
        queried: String,
        declared: Vec<String>,
    },
    /// The column stores a rerank codec the index cannot be fitted from.
    CodecUnsupported { column: String, codec: &'static str },
    /// The column's metric is not the one these scorers rank under.
    MetricUnsupported { column: String, metric: Metric },
    /// The resident graph was built for a different metric than the column now
    /// declares (a metric change, or a pre-metric-aware cosine graph on a column
    /// since re-declared) — serve ivf until the next drain rebuilds it.
    MetricMismatch {
        column: String,
        built: Metric,
        declared: Metric,
    },
    /// Incremental extend of a fitted-ruler (non-cosine) graph is not yet
    /// supported — the caller does a full rebuild, which refits the global ruler
    /// over the whole corpus. (Extend inheriting the prior ruler is a follow-up.)
    IncrementalMetricUnsupported { column: String, metric: Metric },
    /// No rows materialized for the column.
    NoRows { column: String },
    /// The corpus is past the index's document ceiling.
    OverDocCeiling {
        rows: usize,
        ceiling: u64,
        knob: &'static str,
    },
    /// The built index did not clear its per-index-type register floor.
    BelowRegisterFloor { recall: f64, floor: f64 },
    /// The decoded plane's row count disagrees with the doc-id count.
    PlaneRowMismatch { doc_ids: usize, decoded: usize },
    /// No index is hydrated for this generation.
    NotHydrated,
    /// An index is hydrated, but of the other kind.
    WrongKind { wanted: &'static str },
    /// The hydrated index was built for a different column.
    ColumnMismatch { queried: String, index: String },
    /// The hydrated index was built at a different dimensionality.
    DimMismatch { queried: usize, index: usize },
    /// The hydrated index holds no rows.
    IndexEmpty,
    /// An incremental extend does not apply: the delta is not a pure append.
    NotPureAppend {
        prior: usize,
        delta: usize,
        current: usize,
    },
    /// An incremental extend does not apply: there are no new rows.
    NoNewRows,
    /// The codec names a plane that is not resident, so an extend would drop it.
    PlaneNotResident { codec: &'static str },
}

impl std::fmt::Display for IndexUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexUnavailable::NoSuchColumn { queried, declared } => write!(
                f,
                "no vector column `{queried}` on this manifest (declared: {declared:?})"
            ),
            IndexUnavailable::CodecUnsupported { column, codec } => write!(
                f,
                "column `{column}` stores rerank codec {codec}, which this index \
                 cannot be fitted from"
            ),
            IndexUnavailable::MetricUnsupported { column, metric } => write!(
                f,
                "column `{column}` uses metric {metric:?}; the resident scorers rank \
                 by inner product, which orders neighbours correctly only under Cosine"
            ),
            IndexUnavailable::MetricMismatch {
                column,
                built,
                declared,
            } => write!(
                f,
                "the resident graph for `{column}` was built for metric {built:?}, but \
                 the column now declares {declared:?}"
            ),
            IndexUnavailable::IncrementalMetricUnsupported { column, metric } => write!(
                f,
                "column `{column}` uses metric {metric:?}; incremental extend of a \
                 fitted-ruler graph is not yet supported — rebuilding in full"
            ),
            IndexUnavailable::NoRows { column } => {
                write!(f, "no rows materialized for column `{column}`")
            }
            IndexUnavailable::OverDocCeiling {
                rows,
                ceiling,
                knob,
            } => write!(f, "{rows} rows exceeds {knob} = {ceiling}"),
            IndexUnavailable::BelowRegisterFloor { recall, floor } => write!(
                f,
                "measured recall {recall:.4} is below the register floor {floor:.4}"
            ),
            IndexUnavailable::PlaneRowMismatch { doc_ids, decoded } => write!(
                f,
                "decoded plane has {decoded} rows against {doc_ids} doc-ids \
                 (transient read fault?)"
            ),
            IndexUnavailable::NotHydrated => {
                write!(f, "no resident index for this generation")
            }
            IndexUnavailable::WrongKind { wanted } => write!(
                f,
                "the resident index is not a {wanted} index (built under a different \
                 search_mode)"
            ),
            IndexUnavailable::ColumnMismatch { queried, index } => write!(
                f,
                "the resident index was built for column `{index}`, not `{queried}`"
            ),
            IndexUnavailable::DimMismatch { queried, index } => write!(
                f,
                "the resident index has dim {index}, the query has dim {queried}"
            ),
            IndexUnavailable::IndexEmpty => write!(f, "the resident index holds no rows"),
            IndexUnavailable::NotPureAppend {
                prior,
                delta,
                current,
            } => write!(
                f,
                "not a pure append: {prior} prior + {delta} new != {current} current rows"
            ),
            IndexUnavailable::NoNewRows => write!(f, "no rows past the prior high water"),
            IndexUnavailable::PlaneNotResident { codec } => write!(
                f,
                "the stored codec names a {codec} plane that is not resident, so an \
                 extend would drop it"
            ),
        }
    }
}

/// Outcome of building or serving a resident vector index.
///
/// [`Self::Unavailable`] is not an error: the caller falls back to the ivf scan.
/// It is separate from `Err` precisely so the two cannot be confused — a
/// storage fault and "this table is too big for a linear scan" call for
/// different reactions, and collapsing both into `None` is how the second one
/// became invisible.
pub(crate) enum IndexOutcome<T> {
    Ready(T),
    Unavailable(IndexUnavailable),
}

impl<T> IndexOutcome<T> {
    /// Log the reason at warn and yield `None`, or yield the value.
    ///
    /// One place decides how a decline is reported, so no path can decline
    /// quietly by forgetting to.
    ///
    /// Deduped on the rendered message: a serving decline is per QUERY, and a
    /// table whose config asks for an index it will never have would otherwise
    /// warn on every one. The set is keyed by the message rather than by the
    /// variant so two columns declining for the same reason each get said once
    /// — and it stays small because a serving decline's reasons carry only
    /// column names and dimensions. (A build decline can carry a measured
    /// recall, but that path runs once per drain, not per query.)
    pub(crate) fn or_warn(self, what: &str) -> Option<T> {
        match self {
            IndexOutcome::Ready(v) => Some(v),
            IndexOutcome::Unavailable(reason) => {
                let message = format!("{what}: serving ivf — {reason}");
                if warn_once(&message) {
                    tracing::warn!("{message}");
                }
                None
            }
        }
    }
}

/// Nodes a resident index must fetch to return `k` DISTINCT rows.
///
/// When `drain_replica_target_factor > 1` a user row is replicated across
/// hidden cells and occupies several nodes carrying the SAME `stable_id`;
/// `top_k_ascending` collapses them by id, so a plain top-`k` fetch would
/// return fewer than `k` distinct rows on a delete-free table. The ivf arm
/// over-fetches by the same factor.
///
/// Shared by both resident arms because both are built from the same gathered
/// rows and so carry the same replication. The graph arm had it and the flat
/// arm did not, which is the kind of divergence that only shows up as "a
/// query asked for 10 and got 8".
///
/// Caveat: this reads the CURRENT config, but replica duplication is a
/// build-time property baked into the persisted index. Lowering
/// `drain_replica_target_factor` below the value the resident index was built
/// at under-counts its replicas and can re-open an under-`k` window until the
/// next full rebuild restamps it.
fn replica_fetch_width(k: usize) -> usize {
    let factor = config::global().vector.drain_replica_target_factor.max(1.0);
    ((k as f32) * factor).ceil() as usize
}

/// Decline unless `column`'s metric is one the resident scorers rank under.
///
/// Both resident index types score `−dot` and both map the result onto the
/// `1 − dot` cosine scale. That ordering is the column's own ordering only
/// under [`Metric::Cosine`]: under `L2Sq` it is a different ranking entirely
/// (`‖a−b‖² = ‖a‖² + ‖b‖² − 2a·b` agrees with `−dot` only when the norms are
/// equal), and under `NegDot` the order is right but the published score
/// carries a meaningless `+1`.
///
/// The register gate cannot catch this on its own: `probe_recall` grades a
/// `−dot` scan against a `−dot` exhaustive scan, so a mis-metriced index
/// measures perfect recall against a ground truth that is wrong the same way,
/// clears its floor, registers, and serves wrong neighbours at the right
/// latency. The centroid-graph router gates on `Cosine` for the same reason.
fn metric_supported(manifest: &ManifestSnapshot, column: &str) -> Option<IndexUnavailable> {
    let metric = manifest
        .options
        .vector_columns
        .iter()
        .find(|vc| vc.column == column)
        .map(|vc| vc.metric)?;
    (!matches!(metric, Metric::Cosine)).then(|| IndexUnavailable::MetricUnsupported {
        column: column.to_string(),
        metric,
    })
}

/// `true` the first time this exact message is offered, `false` after.
fn warn_once(message: &str) -> bool {
    static WARNED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    WARNED
        .get_or_init(Default::default)
        .lock()
        .expect("index decline warn-dedup set")
        .insert(message.to_string())
}

/// Read every superfile's materialized Sq16 rows for `column` ONCE and return
/// the node-ordered `(stable doc ids, carried code plane)`.
///
/// `probe_step` selects what the second return value carries, because the two
/// callers want different amounts of the plane and neither can afford a second
/// decode pass:
///
/// - `Some(step)` keeps every `step`-th row — a bounded strided sample. The
///   graph's calibrator probes on that before deciding whether the full plane
///   is worth materializing, which on a large drain is the difference between
///   fitting in RAM and OOM.
/// - `None` carries the FULL plane, for a caller that will build from it
///   directly.
///
/// The doc-ids are always complete regardless: they are 16 B/row, and both
/// callers need the whole map to answer a hit.
///
/// Shared rather than copied. The iteration order, the superseded-cell
/// exclusion, and the local→stable id resolution together define what node
/// index N *means*; two callers computing that separately would eventually
/// disagree, and the failure would be silently wrong ids rather than an error.
async fn gather_sq16_rows(
    manifest: &ManifestSnapshot,
    column: &str,
    dim: usize,
    op_stats: &Option<Arc<OpStatsCollector>>,
    n: usize,
    probe_step: Option<usize>,
    metric: Metric,
) -> Result<(Vec<i128>, GatheredPlane), QueryError> {
    let stride = dim * 2;
    // A fitted-ruler metric (Sq16Adaptive) carries per-cluster codes, so the raw
    // bytes are meaningless as one plane; decode each row to fp32 through its own
    // ruler and refit onto a single global ruler in the caller. Cosine's fixed
    // grid is one ruler already, so its codes ride verbatim.
    let metric_aware = metric != Metric::Cosine;
    let store = Arc::clone(&manifest.options.store);
    let disk_cache = manifest.options.disk_cache.clone();
    let storage = manifest.options.storage.clone();
    let empty_superseded = BTreeMap::new();
    let superseded = manifest.get_superseded_cells().unwrap_or(&empty_superseded);

    let mut doc_ids: Vec<i128> = Vec::with_capacity(n);
    let mut carried_codes: Vec<u8> = Vec::new();
    let mut carried_fp32: Vec<f32> = Vec::new();
    let mut scratch = vec![0.0f32; dim];
    let mut gi: usize = 0;
    for entry in manifest.get_all_superfiles() {
        let reader = dispatch::open_reader(
            &store,
            disk_cache.as_ref(),
            storage.as_ref(),
            entry,
            ReadIntent::Stream,
        )
        .await?;
        let Some(vr) = reader.vec() else { continue };
        let Some(file_column) = reader.vector_label(manifest.field_id(column), column) else {
            continue;
        };
        // `None` is a file without the column; a failed read fails the build,
        // which then publishes nothing rather than an index missing this file.
        let Some(rows) = vr
            .materialized_index_rows_excluding_async(
                file_column,
                superseded.get(&entry.superfile_id),
            )
            .await
            .map_err(|error| error.within(format_args!("superfile {}", entry.superfile_id)))?
        else {
            continue;
        };
        let ids =
            stable_ids_by_local_for_routing(manifest, entry, reader.as_ref(), op_stats).await?;
        for row in rows {
            if row.encoded.codes.len() != stride {
                return Err(QueryError::Internal(format!(
                    "vector index: Sq16 row length {} != dim*2 ({stride}) on column `{column}`",
                    row.encoded.codes.len()
                )));
            }
            let local = row.local_doc_id as usize;
            let stable_id = *ids.get(local).ok_or_else(|| {
                QueryError::Internal(format!(
                    "vector index: local_doc_id {local} out of range ({} ids) on `{column}`",
                    ids.len()
                ))
            })?;
            doc_ids.push(stable_id);
            let keep = match probe_step {
                Some(step) => gi.is_multiple_of(step),
                None => true,
            };
            if keep {
                if metric_aware {
                    decode_adaptive_row_into(&row.encoded, &mut scratch);
                    carried_fp32.extend_from_slice(&scratch);
                } else {
                    carried_codes.extend_from_slice(&row.encoded.codes);
                }
            }
            gi += 1;
        }
    }
    // The cheap pre-count must equal the decoded row count: a short count means
    // rows went missing, and an index built from them would not cover the table.
    if doc_ids.len() != n {
        return Err(QueryError::Internal(format!(
            "vector index on `{column}`: decoded {} rows, the table counts {n}",
            doc_ids.len()
        )));
    }
    let plane = if metric_aware {
        GatheredPlane::Fp32(carried_fp32)
    } else {
        GatheredPlane::Codes(carried_codes)
    };
    Ok((doc_ids, plane))
}

/// Build and encode the flat 4-bit index for `column` — the drain path for
/// `search_mode = flat_ivf`.
///
/// `Ok(None)` means "do not register one", and every reason is a legitimate
/// fall-through to `ivf` rather than an error: the column is absent or not
/// Sq16, the table has no rows, it exceeds `flat_max_docs`, or the fitted plane
/// does not clear the register floor.
///
/// Mirrors [`assemble_hnsw_sections`] and shares its row gather, so both
/// indexes agree on what node index N means. What it does NOT share is the
/// calibration: there is no `(m0, ef)` to sweep for a scan that visits every
/// row, so this fits the plane once and then GATES on it. The gate is the part
/// that matters — a plane too coarse for its corpus would otherwise serve
/// silently below the table's bar at exactly the right latency.
pub(crate) async fn assemble_flat_sections(
    manifest: &ManifestSnapshot,
    column: &str,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<IndexOutcome<Vec<u8>>, QueryError> {
    let Some(vc) = manifest
        .options
        .vector_columns
        .iter()
        .find(|vc| vc.column == column)
    else {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::NoSuchColumn {
            queried: column.to_string(),
            declared: manifest
                .options
                .vector_columns
                .iter()
                .map(|vc| vc.column.clone())
                .collect(),
        }));
    };
    // The plane is a re-quantization of the stored Sq16 reconstruction, so a
    // column stored under another rerank codec has nothing to fit from.
    if !vc.rerank_codec.is_sq16() {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::CodecUnsupported {
                column: column.to_string(),
                codec: vc.rerank_codec.name(),
            },
        ));
    }
    if let Some(reason) = metric_supported(manifest, column) {
        return Ok(IndexOutcome::Unavailable(reason));
    }
    let dim = vc.dim;
    let vcfg = &config::global().vector;
    let n = count_hnsw_rows(manifest, column).await?;
    if n == 0 {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::NoRows {
            column: column.to_string(),
        }));
    }
    if n > vcfg.flat_max_docs as usize {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::OverDocCeiling {
                rows: n,
                ceiling: vcfg.flat_max_docs,
                knob: "vector.flat_max_docs",
            },
        ));
    }
    // `None`: a flat build wants the WHOLE plane, not a strided sample. There
    // is no cheap-probe stage to skip a build with, because the expensive part
    // of a graph build - the calibration sweep - does not exist here; the fit
    // is one pass, and the gate below runs against the real plane rather than
    // a subsample whose recall would be optimistic.
    // The flat arm is metric-gated to cosine above, so the gather always yields
    // the raw fixed-grid Sq16 codes this build fits from.
    let (doc_ids, plane) =
        gather_sq16_rows(manifest, column, dim, op_stats, n, None, Metric::Cosine).await?;
    let sq16_codes = plane.expect_codes();
    // The bare 4-bit plane, always. The 1.0 B/dim residual rung was carved out
    // pending a matched-bytes comparison against a single 8-bit plane — the
    // Sq16-vs-Sq8Residual theorem says a uniform plane beats coarse+residual
    // at equal bytes, and shipping a default that comparison may retire is a
    // migration for nothing. The scorer and the persisted form keep the codec
    // seam (the bundle's codec tag), so a future rung is a config variant, not
    // a format change.
    let with_residual = false;
    let floor = vcfg.flat_register_floor;
    let column_owned = column.to_string();
    // Fitting the plane is a moment pass plus a rotation per row, and the gate
    // scans the whole corpus once per probe query. Both are pure CPU and belong
    // on the reader pool, not inline on a tokio worker.
    let (index, recall) = run_on_pool(
        Some(&manifest.options.reader_pool),
        "flat build + gate",
        move || {
            let index = Sq4FlatIndex::from_sq16_plane(
                &sq16_codes,
                doc_ids,
                &column_owned,
                dim,
                with_residual,
                HNSW_PLANE_ROT_SEED,
            );
            // Graded against the Sq16 plane the codes were fitted from - the
            // reference, never the plane itself.
            let reference = Sq16Scorer::from_codes(sq16_codes, dim, n);
            let recall = index.probe_recall(
                &reference,
                HNSW_CALIB_RECALL_K,
                HNSW_CALIB_QUERIES,
                HNSW_CALIB_SEED,
            );
            (index, recall)
        },
    )
    .await
    .map_err(|e| QueryError::Internal(e.to_string()))?;
    if recall < floor {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::BelowRegisterFloor { recall, floor },
        ));
    }
    tracing::debug!(
        column,
        recall,
        rows = n,
        residual = with_residual,
        resident_mib = index.resident_bytes() / (1024 * 1024),
        "flat: registered"
    );
    Ok(IndexOutcome::Ready(index.encode()))
}

pub(crate) async fn assemble_hnsw_sections(
    manifest: &ManifestSnapshot,
    column: &str,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> Result<IndexOutcome<Vec<u8>>, QueryError> {
    let Some(vc) = manifest
        .options
        .vector_columns
        .iter()
        .find(|vc| vc.column == column)
    else {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::NoSuchColumn {
            queried: column.to_string(),
            declared: manifest
                .options
                .vector_columns
                .iter()
                .map(|vc| vc.column.clone())
                .collect(),
        }));
    };
    let metric = vc.metric;
    // The graph serves the fixed cosine grid (`Sq16`) and, via one fitted global
    // ruler, the per-cluster `Sq16Adaptive` plane that L2Sq/NegDot columns store.
    // Cosine keeps the fixed grid; every other metric requires the fitted-ruler
    // single-u16 codec (a fixed-grid `Sq16` carries no per-cluster ruler to
    // decode its rows through, and its `[-1, 1]` grid is cosine-only anyway).
    // (The flat arm and centroid router stay cosine-only via `metric_supported`
    // — this arm's own scorer is metric-aware, so it does not gate on it.)
    let codec_ok = if metric == Metric::Cosine {
        vc.rerank_codec.is_sq16()
    } else {
        vc.rerank_codec.writes_single_u16_plane() && vc.rerank_codec.fits_per_cluster_ruler()
    };
    if !codec_ok {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::CodecUnsupported {
                column: column.to_string(),
                codec: vc.rerank_codec.name(),
            },
        ));
    }
    let dim = vc.dim;

    // Gather the stable doc-ids (cheap: 16 B/row) and the row count first. The
    // Sq16 code plane itself (dim*2 B/row — GBs at scale) is gathered LATER: a
    // bounded strided sample for the probe, and the full plane only if the probe
    // passes. A graph-hostile corpus therefore never materializes the whole
    // plane just to decline (which, on a large drain, is the difference between
    // fitting in RAM and OOM).
    //
    // Cheap metadata pre-count (NO code decode): the row total lets us size the
    // probe's strided step before touching any code plane, so the stable
    // doc-ids and the strided probe sample can both come out of ONE decode pass
    // below — previously two separate full decodes (a doc-ids-only decode, then
    // a strided-sample decode).
    let n = count_hnsw_rows(manifest, column).await?;
    if n == 0 {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::NoRows {
            column: column.to_string(),
        }));
    }
    let vcfg = &config::global().vector;
    // (m0, ef) candidate grid for the calibrator. An explicit `hnsw_m0`
    // override collapses the m0 search to that value; the ef grid is capped by
    // `hnsw_ef_ceil`.
    let m0_cands: Vec<usize> = if vcfg.hnsw_m0 != 0 {
        vec![vcfg.hnsw_m0]
    } else {
        config::HNSW_M0_CANDIDATES.to_vec()
    };
    let ef_cands: Vec<usize> = config::HNSW_EF_CANDIDATES
        .iter()
        .copied()
        .filter(|&e| e <= vcfg.hnsw_ef_ceil)
        .collect();
    // Cheap probe gate. On a corpus larger than `hnsw_probe_max_docs`,
    // calibrate on a bounded subsample first. Subsample recall is OPTIMISTIC
    // (the m0 requirement grows with N), so a probe that cannot register is a
    // hard "graph-hostile distribution" signal — skip the expensive full build
    // and serve ivf. This gates on distribution, not size: a large but
    // graph-friendly corpus passes the probe and keeps its graph. A registrable
    // probe falls through to the authoritative full-corpus calibration below.
    let probe_cap = vcfg.hnsw_probe_max_docs as usize;
    // Probe path when the corpus exceeds the cap: keep every `step`-th row so
    // the sample is ~probe_cap rows. `None` = small corpus, no probe.
    let probe_step: Option<usize> = (n > probe_cap).then(|| (n / probe_cap).max(1));

    let (doc_ids, mut carried_plane) =
        gather_sq16_rows(manifest, column, dim, op_stats, n, probe_step, metric).await?;

    if probe_step.is_some() {
        // Reuse the strided sample gathered in the merged pass above — no second
        // decode. For a fitted-ruler metric the sample fits its OWN ruler (the
        // probe only sizes `m0` against scale, so a sample ruler is fine here);
        // the full-corpus pass below fits the authoritative one.
        let psample = std::mem::take(&mut carried_plane);
        let pn = psample.rows(dim);
        let pscorer = psample.into_scorer(dim, pn, metric);
        // The calibrate build is pure CPU; run it on the reader pool (not the
        // global rayon pool, and not inline on the tokio worker) per the
        // concurrency contract. The candidate grids are tiny, so clone them
        // into the closure; the full-corpus pass below still owns the originals.
        let (target_recall, register_floor, ef_construction) = (
            vcfg.target_recall,
            vcfg.hnsw_register_floor,
            vcfg.hnsw_ef_construction,
        );
        let (pm0, pef) = (m0_cands.clone(), ef_cands.clone());
        let pchoice = run_on_pool(
            Some(&manifest.options.reader_pool),
            "hnsw probe calibrate",
            move || {
                // A Sq16 subsample: walk and reference are the same plane
                // here, since this probe only sizes `m0` against scale.
                hnsw::calibrate_graph(
                    &pscorer,
                    &pscorer,
                    &pm0,
                    &pef,
                    target_recall,
                    register_floor,
                    ef_construction,
                    HNSW_CALIB_QUERIES,
                    HNSW_CALIB_RECALL_K,
                    HNSW_CALIB_SEED,
                    /* want_curve */ false,
                )
                .0
            },
        )
        .await
        .map_err(|e| QueryError::Internal(e.to_string()))?;
        if !pchoice.registered {
            tracing::info!(
                column,
                dim,
                n,
                sampled = pn,
                recall = pchoice.recall,
                target = vcfg.target_recall,
                "hnsw probe: best recall below floor — graph-hostile distribution, \
                 skipping the full build"
            );
            return Ok(IndexOutcome::Unavailable(
                IndexUnavailable::BelowRegisterFloor {
                    recall: pchoice.recall,
                    floor: vcfg.hnsw_register_floor,
                },
            ));
        }
        tracing::debug!(
            column,
            dim,
            n,
            sampled = pn,
            m0 = pchoice.m0,
            ef = pchoice.ef,
            recall = pchoice.recall,
            "hnsw probe: registrable — proceeding to full-corpus build"
        );
    }
    // Full code plane — reached only for a small corpus (n ≤ probe_cap) or a
    // passing probe. This is where the whole plane is finally materialized.
    // The scorer OWNS the plane; the encoder below borrows it back via
    // `scorer.codes()` rather than keeping a second owned copy alive through
    // the build + encode (the plane is multi-GB at the scale ceiling).
    // Small corpus reuses the full plane already decoded in the merged pass
    // above (no probe was taken from `carried_codes`); the probe path re-reads
    // the plane here, having kept it out of RAM through the probe to bound peak
    // memory at scale.
    let full_plane = if probe_step.is_none() {
        std::mem::take(&mut carried_plane)
    } else {
        collect_hnsw_plane(manifest, column, dim, None, metric).await?
    };
    // Size the scorer from the DECODED plane, not the metadata pre-count `n`
    // (which only sizes the probe step). A failed row read or a subsection that
    // does not parse fails either pass outright (`materialized_index_rows_*`
    // returns `None` only for a file without the column), and the doc-id pass
    // already matched `n`, so both passes read the same rows of the same
    // immutable files under one manifest, and the counts agree. A mismatch is
    // near-unreachable: only a decode that answers differently on a second read
    // of the same bytes, which is a bug. The guard stays because a graph built
    // over such a plane would mismap nodes to ids; the build serves ivf instead.
    let decoded_rows = full_plane.rows(dim);
    if decoded_rows != doc_ids.len() {
        tracing::warn!(
            column,
            doc_ids = doc_ids.len(),
            decoded_rows,
            "hnsw: decoded plane row count != doc-id count"
        );
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::PlaneRowMismatch {
                doc_ids: doc_ids.len(),
                decoded: decoded_rows,
            },
        ));
    }
    // For a fitted-ruler metric this fits the authoritative global ruler over
    // the full corpus and re-encodes the single-u16 plane; cosine adopts the raw
    // codes verbatim.
    let scorer = full_plane.into_scorer(dim, decoded_rows, metric);
    // Calibrate (m0, ef) to the table's recall bar on the FULL corpus (build
    // once at m0_max, prune down, sweep ef by re-search — free). The m0
    // requirement is scale-dependent, so this full-corpus pass is authoritative
    // (a subsample under-provisions it: 50K looks 0.99 while the full corpus
    // serves 0.86). The pruned max-graph IS what we persist: no second build.
    // If the graph can't clear the graceful floor, return None so queries serve
    // ivf (the self-driving decision — reuses the existing None→fallback).
    // Calibrate on the reader pool, not inline on the tokio worker or the
    // global rayon pool. The scorer owns the (multi-GB) plane, so move it into
    // the closure and hand it back for the encode below rather than cloning.
    //
    // The walk codec is gated here and NOWHERE else. Calibration WALKS the
    // configured plane and GRADES against Sq16, so the recall it reports is
    // the recall that will be served — codec error included. A plane too
    // coarse for the table's target therefore declines itself to ivf through
    // the existing None→fallback, with no separate safety mechanism. Grading
    // against the walk plane itself could not do that: the ground truth would
    // carry the same error it is meant to detect.
    let (target_recall, register_floor, ef_construction) = (
        vcfg.target_recall,
        vcfg.hnsw_register_floor,
        vcfg.hnsw_ef_construction,
    );
    let mut walk = hnsw::WalkCodec::from_config(vcfg.hnsw_plane);
    // The SQ8 / 4-bit walk planes are code-space proxies fitted to the uniform
    // fixed cosine grid; they do not carry the per-dim fitted ruler, so on a
    // metric-aware plane their navigation is wrong. Walk the metric-aware Sq16
    // plane directly for non-cosine columns (the refine is Sq16 regardless, so
    // only per-candidate walk cost changes, never the order returned). A
    // ruler-aware coarse walk is a follow-up.
    if metric != Metric::Cosine && walk != hnsw::WalkCodec::Sq16 {
        tracing::debug!(
            column,
            ?walk,
            "hnsw: non-cosine column walks the ruler-aware Sq16 plane (coarse walk planes are not ruler-aware yet)"
        );
        walk = hnsw::WalkCodec::Sq16;
    }
    let n_rows = doc_ids.len();
    let (scorer, sq4, choice, ef_curve, graph) = run_on_pool(
        Some(&manifest.options.reader_pool),
        "hnsw calibrate",
        move || {
            // The 4-bit plane is a re-quantization of the very rows being
            // calibrated: a rotation and a moment pass per row, so it belongs
            // on this pool beside the calibration it feeds, never inline on a
            // tokio worker. Built only when the codec names it.
            let sq4 = walk.is_sq4().then(|| {
                hnsw::Sq4Scorer::from_sq16_plane(
                    scorer.codes(),
                    dim,
                    n_rows,
                    walk.with_residual(),
                    HNSW_PLANE_ROT_SEED,
                    None,
                )
            });
            // The k→ef curve is swept on the SERVING plane, so it is calibrated
            // against the walk that will actually run — a coarser plane needs a
            // wider beam at the same `k`, which is exactly what the curve is
            // there to record.
            let (choice, ef_curve, graph) = match &sq4 {
                Some(s) => hnsw::calibrate_graph(
                    s,
                    &scorer,
                    &m0_cands,
                    &ef_cands,
                    target_recall,
                    register_floor,
                    ef_construction,
                    HNSW_CALIB_QUERIES,
                    HNSW_CALIB_RECALL_K,
                    HNSW_CALIB_SEED,
                    /* want_curve */ true,
                ),
                // Sq16 and SQ8 both walk representations derived from these
                // codes, so Sq16 is both the walk and the reference here; the
                // SQ8 walk's own loss is recovered by the refine.
                None => hnsw::calibrate_graph(
                    &scorer,
                    &scorer,
                    &m0_cands,
                    &ef_cands,
                    target_recall,
                    register_floor,
                    ef_construction,
                    HNSW_CALIB_QUERIES,
                    HNSW_CALIB_RECALL_K,
                    HNSW_CALIB_SEED,
                    /* want_curve */ true,
                ),
            };
            (scorer, sq4, choice, ef_curve, graph)
        },
    )
    .await
    .map_err(|e| QueryError::Internal(e.to_string()))?;
    if !choice.registered {
        tracing::info!(
            column,
            dim,
            n,
            recall = choice.recall,
            target = vcfg.target_recall,
            "hnsw calibrate: best recall below floor — graph NOT registered"
        );
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::BelowRegisterFloor {
                recall: choice.recall,
                floor: vcfg.hnsw_register_floor,
            },
        ));
    }
    tracing::info!(
        column,
        dim,
        n,
        m0 = choice.m0,
        ef = choice.ef,
        recall = choice.recall,
        target = vcfg.target_recall,
        at_target = choice.at_target,
        ef_curve = ?ef_curve,
        "hnsw calibrate: graph registered"
    );
    let graph = graph.expect("registered choice carries its pruned graph");
    Ok(IndexOutcome::Ready(encode_hnsw(
        scorer.codes(),
        &doc_ids,
        &graph,
        dim,
        choice.ef,
        &ef_curve,
        column,
        walk,
        sq4.as_ref(),
        scorer.metric(),
        scorer.ruler(),
        scorer.node_norms(),
    )))
}

/// Incrementally extend a prior persisted `hnsw` graph with a
/// freshly-drained append delta — no full rebuild. Reads only rows whose
/// `stable_id > prior_high_water` (the largest id in the prior graph),
/// concatenates their code plane + stable ids onto the prior graph's, and
/// inserts only the new nodes via [`Hnsw::extend`]. Returns
/// `(data_bundle_bytes, new_high_water, inserted_node_count)`.
///
/// `Ok(None)` means "cannot incrementally extend — do a full rebuild
/// instead": no new rows, a dim/codec mismatch, or a non-append change
/// (the prior count plus the delta does not equal the current row count,
/// so rows were removed or ids are not a clean monotonic extension). This
/// guard keeps the incremental path strictly for pure appends.
///
/// Ids are minted at append, and concurrent appends (in one process or
/// across processes) can publish out of id order. A batch that lands after
/// the graph was built over a later-minted one sits below the high water,
/// so this returns `NoNewRows` or `NotPureAppend` and the caller rebuilds:
/// out-of-order publishing costs a full rebuild, never a row missing from
/// the graph.
pub(crate) async fn assemble_hnsw_incremental(
    manifest: &ManifestSnapshot,
    column: &str,
    op_stats: &Option<Arc<OpStatsCollector>>,
    prior: crate::superfile::vector::hnsw::HnswIndex,
    prior_high_water: i128,
) -> Result<IndexOutcome<(Vec<u8>, i128, usize)>, QueryError> {
    let Some(vc) = manifest
        .options
        .vector_columns
        .iter()
        .find(|vc| vc.column == column)
    else {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::NoSuchColumn {
            queried: column.to_string(),
            declared: manifest
                .options
                .vector_columns
                .iter()
                .map(|vc| vc.column.clone())
                .collect(),
        }));
    };
    let dim = prior.dim;
    let metric = vc.metric;
    let codec_ok = if metric == Metric::Cosine {
        vc.rerank_codec.is_sq16()
    } else {
        vc.rerank_codec.writes_single_u16_plane() && vc.rerank_codec.fits_per_cluster_ruler()
    };
    if !codec_ok {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::CodecUnsupported {
                column: column.to_string(),
                codec: vc.rerank_codec.name(),
            },
        ));
    }
    if vc.dim != dim {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::DimMismatch {
            queried: vc.dim,
            index: dim,
        }));
    }
    // A fitted-ruler (non-cosine) delta must re-encode onto the prior global
    // ruler, and the recall re-check below grades on the fixed grid — neither is
    // wired yet. Decline to a full rebuild, which refits the ruler over the whole
    // corpus and is correct; the cosine incremental path is unchanged.
    if metric != Metric::Cosine {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::IncrementalMetricUnsupported {
                column: column.to_string(),
                metric,
            },
        ));
    }
    let stride = dim * 2;
    let store = Arc::clone(&manifest.options.store);
    let disk_cache = manifest.options.disk_cache.clone();
    let storage = manifest.options.storage.clone();

    // Re-read ONLY the appended rows (stable_id past the prior high water).
    let empty_superseded = BTreeMap::new();
    let superseded = manifest.get_superseded_cells().unwrap_or(&empty_superseded);
    let mut new_codes: Vec<u8> = Vec::new();
    let mut new_doc_ids: Vec<i128> = Vec::new();
    for entry in manifest.get_all_superfiles() {
        let reader = dispatch::open_reader(
            &store,
            disk_cache.as_ref(),
            storage.as_ref(),
            entry,
            ReadIntent::Stream,
        )
        .await?;
        let Some(vr) = reader.vec() else { continue };
        let Some(file_column) = reader.vector_label(manifest.field_id(column), column) else {
            continue;
        };
        // `None` is a file without the column; a failed read fails the build,
        // which then publishes nothing rather than an index missing this file.
        let Some(rows) = vr
            .materialized_index_rows_excluding_async(
                file_column,
                superseded.get(&entry.superfile_id),
            )
            .await
            .map_err(|error| error.within(format_args!("superfile {}", entry.superfile_id)))?
        else {
            continue;
        };
        let ids =
            stable_ids_by_local_for_routing(manifest, entry, reader.as_ref(), op_stats).await?;
        for row in rows {
            if row.encoded.codes.len() != stride {
                return Err(QueryError::Internal(format!(
                    "hnsw: Sq16 row length {} != dim*2 ({stride}) on column `{column}`",
                    row.encoded.codes.len()
                )));
            }
            let local = row.local_doc_id as usize;
            let stable_id = *ids.get(local).ok_or_else(|| {
                QueryError::Internal(format!(
                    "hnsw: local_doc_id {local} out of range ({} ids) on `{column}`",
                    ids.len()
                ))
            })?;
            if stable_id > prior_high_water {
                new_codes.extend_from_slice(&row.encoded.codes);
                new_doc_ids.push(stable_id);
            }
        }
    }
    if new_doc_ids.is_empty() {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::NoNewRows));
    }
    // Pure-append guard: prior population + delta must equal the current row
    // count. Otherwise rows were removed (or ids are not a clean monotonic
    // extension) and an incremental insert would be wrong — full rebuild.
    let current_total: usize = manifest
        .get_all_superfiles()
        .iter()
        .map(|e| e.n_docs as usize)
        .sum();
    if prior.doc_ids.len() + new_doc_ids.len() != current_total {
        return Ok(IndexOutcome::Unavailable(IndexUnavailable::NotPureAppend {
            prior: prior.doc_ids.len(),
            delta: new_doc_ids.len(),
            current: current_total,
        }));
    }

    let inserted = new_doc_ids.len();
    // Incremental drains INHERIT the prior graph's calibrated `(m0, ef)`: the
    // new nodes must match the existing base-layer degree (a mixed-degree
    // graph would be inconsistent), and the stamped query beam carries forward.
    let inherited_m0 = prior.graph.base_degree();
    let inherited_ef = prior.ef_search;
    // The walk codec is inherited exactly like `(m0, ef)`: the resident nodes
    // were built, calibrated and registered on that plane's geometry, so the
    // delta must land on the same one. A change to `vector.hnsw_plane` takes
    // effect at the next FULL rebuild, not mid-extend.
    //
    // It comes from the bundle HEADER, never from which planes this particular
    // decode happens to hold. Those are two different questions: a decode is
    // free to filter a plane out, and an absent plane would then be
    // indistinguishable from a bundle that never stored one. Guessing from the
    // decoded state re-encodes the bundle without a section it did store, which
    // for the fitted 4-bit codecs is unrecoverable — the fit needs a moment
    // pass over the whole corpus that this path does not have.
    let inherited_walk = prior.stored_walk;
    // The plane the codec names must actually be resident, or this path cannot
    // extend it. Full rebuild instead of writing a bundle that silently drops
    // it: a rebuild is expensive but correct, and it re-fits the ruler.
    if inherited_walk.is_sq4() && prior.sq4.is_none() {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::PlaneNotResident { codec: "4-bit" },
        ));
    }
    // The k→ef curve is inherited for the same reason and on the same terms: a
    // pure append does not recalibrate, so it carries forward the beam widths
    // the prior graph measured. Captured before `prior` is consumed below.
    let inherited_curve = prior.ef_curve;
    let mut doc_ids = prior.doc_ids;
    doc_ids.extend_from_slice(&new_doc_ids);
    let total = doc_ids.len();
    // The plane CODEC is inherited from the prior bundle exactly like
    // (m0, ef): the resident nodes were built, calibrated and registered on
    // that codec's geometry, so the delta must land on the same plane — and
    // for the fitted Sq4 codecs, on the same RULER (the first-input-ruler
    // rule the adaptive rerank codecs follow on merge; a refit would move
    // every existing node's reconstruction). A config change to
    // `vector.hnsw_plane` therefore takes effect on the next FULL rebuild,
    // not mid-extend.
    // The Sq16 plane always extends by concatenation — it is the refine and
    // calibration reference, and its grid is fixed, so there is nothing to
    // inherit beyond the codes themselves.
    let mut sq16_codes = prior.scorer.codes().to_vec();
    sq16_codes.extend_from_slice(&new_codes);
    let scorer = Sq16Scorer::from_codes(sq16_codes.clone(), dim, total);
    // The 4-bit walk plane, when the prior bundle carried one, extends onto
    // the PRIOR ruler and rotation seed — never a refit. `from_sq16_plane`
    // with `Some((offset, step))` is what pins that.
    let sq4 = match &prior.sq4 {
        None => None,
        Some(prior_sq4) => {
            let (pcodes, pres, offset, step) = prior_sq4.parts();
            let delta = Sq4Scorer::from_sq16_plane(
                &new_codes,
                dim,
                new_doc_ids.len(),
                prior_sq4.has_residual(),
                prior_sq4.rot_seed(),
                Some((offset, step)),
            );
            let (dcodes, dres, _, _) = delta.parts();
            let mut codes = pcodes.to_vec();
            codes.extend_from_slice(dcodes);
            let residual = match (pres, dres) {
                (Some(a), Some(b)) => {
                    let mut r = a.to_vec();
                    r.extend_from_slice(b);
                    Some(Plane::Owned(r))
                }
                (None, None) => None,
                // A prior bundle cannot disagree with a delta it derived:
                // `from_sq16_plane` was told the prior's residual-ness.
                _ => {
                    return Ok(IndexOutcome::Unavailable(
                        IndexUnavailable::PlaneNotResident {
                            codec: "4-bit residual",
                        },
                    ));
                }
            };
            let offset = offset.to_vec();
            let step = step.to_vec();
            match Sq4Scorer::from_parts(
                Plane::Owned(codes),
                residual,
                offset,
                step,
                prior_sq4.rot_seed(),
                dim,
                total,
            ) {
                Some(sc) => Some(sc),
                // Shape mismatch means a corrupt prior plane: full rebuild.
                None => {
                    return Ok(IndexOutcome::Unavailable(
                        IndexUnavailable::PlaneRowMismatch {
                            doc_ids: total,
                            decoded: 0,
                        },
                    ));
                }
            }
        }
    };
    let vcfg = &config::global().vector;
    let (target_recall, register_floor, ef_construction, probe_cap) = (
        vcfg.target_recall,
        vcfg.hnsw_register_floor,
        vcfg.hnsw_ef_construction,
        vcfg.hnsw_probe_max_docs as usize,
    );
    // The incremental extend re-checks the grown graph against the GRAPH's own
    // floor -- the same bar the full build had to clear, so an append cannot
    // quietly lower the standard the resident graph was registered at.
    let floor = register_floor;
    let prior_graph = prior.graph;
    // The extend fans the new-node inserts across rayon, and the recall
    // recheck is pure CPU; both belong on the reader pool, not inline on the
    // tokio worker or the global rayon pool — matching the full-build path.
    let (scorer, sq4, graph, recall) = run_on_pool(
        Some(&manifest.options.reader_pool),
        "hnsw incremental extend + recheck",
        move || {
            let params = HnswParams {
                ef_construction,
                m0: inherited_m0,
                ..HnswParams::default()
            };
            // Insert ONLY the new node range into a copy of the prior graph,
            // on whichever plane the walk uses — the graph's neighbour lists
            // must describe the distances the walk will see.
            let graph = match &sq4 {
                Some(s) => prior_graph.extend(s, params),
                None => prior_graph.extend(&scorer, params),
            };
            // Re-check recall on the grown graph. The base-layer degree
            // requirement rises with N, so inherited `(m0, ef)` calibrated at a
            // smaller population can drift below the bar as an append-only table
            // grows (a graph calibrated at 200K and served at 5M is exactly this
            // regime). If it no longer clears the register floor, the caller
            // does a full rebuild, which recalibrates `m0`/`ef` or de-registers.
            //
            // Above `hnsw_probe_max_docs` the exact recheck's ground truth is
            // O(corpus) per query, so measure a bounded strided subsample
            // instead — the same probe the full build gates on — keeping the
            // recheck ~O(probe_cap) regardless of how large the table has grown.
            //
            // The subsample is always taken from the Sq16 plane: it is the
            // reference the recall is graded against, and sampling the walk
            // plane instead would reintroduce grading a codec against itself.
            let recall = if total > probe_cap {
                let step = total / probe_cap;
                let stride_bytes = dim * 2;
                let mut sample: Vec<u8> = Vec::with_capacity(probe_cap * stride_bytes);
                for (i, row) in scorer.codes().chunks_exact(stride_bytes).enumerate() {
                    if i.is_multiple_of(step) {
                        sample.extend_from_slice(row);
                    }
                }
                let pn = sample.len() / stride_bytes;
                let psc = Sq16Scorer::from_codes(sample, dim, pn);
                hnsw::calibrate_graph(
                    &psc,
                    &psc,
                    &[inherited_m0],
                    &[inherited_ef],
                    target_recall,
                    register_floor,
                    ef_construction,
                    HNSW_CALIB_QUERIES,
                    HNSW_CALIB_RECALL_K,
                    HNSW_CALIB_SEED,
                    /* want_curve */ false,
                )
                .0
                .recall
            } else {
                match &sq4 {
                    Some(s) => hnsw::measure_recall(
                        &graph,
                        s,
                        &scorer,
                        inherited_ef,
                        HNSW_CALIB_RECALL_K,
                        HNSW_CALIB_QUERIES,
                        HNSW_CALIB_SEED,
                    ),
                    None => hnsw::measure_recall(
                        &graph,
                        &scorer,
                        &scorer,
                        inherited_ef,
                        HNSW_CALIB_RECALL_K,
                        HNSW_CALIB_QUERIES,
                        HNSW_CALIB_SEED,
                    ),
                }
            };
            (scorer, sq4, graph, recall)
        },
    )
    .await
    .map_err(|e| QueryError::Internal(e.to_string()))?;
    if recall < floor {
        return Ok(IndexOutcome::Unavailable(
            IndexUnavailable::BelowRegisterFloor { recall, floor },
        ));
    }
    let new_high_water = doc_ids.iter().copied().max().unwrap_or(prior_high_water);
    Ok(IndexOutcome::Ready((
        encode_hnsw(
            scorer.codes(),
            &doc_ids,
            &graph,
            dim,
            inherited_ef,
            &inherited_curve,
            column,
            inherited_walk,
            sq4.as_ref(),
            scorer.metric(),
            scorer.ruler(),
            scorer.node_norms(),
        ),
        new_high_water,
        inserted,
    )))
}

impl SupertableReader {
    /// Serve top-k from the resident `hnsw` graph persisted at drain, at the
    /// `k`-scaled `ef` law — but ONLY when a valid persisted graph exists
    /// (post-drain, dim-matches, non-empty). Returns `Ok(None)` when there
    /// is no such graph (pre-drain, or corpus over `hnsw_max_docs` so the
    /// drain skipped the graph) so the caller falls through to the ivf scan;
    /// the graph is drain-persisted only, never built in-process at query
    /// time.
    ///
    /// Each hit's `superfile`/`local_doc_id` are left `nil`/`0`: the
    /// `_id`+score projection answers straight from `stable_id`, and any
    /// wider projection resolves the live `(superfile, local)` from that id
    /// through [`user_placement_for_scalar_resolve`] on the shared
    /// `vector_search` path — compaction-correct without baking physical
    /// rows into the graph. The graph walks on `−dot` (Sq16 grid, smaller is
    /// nearer), but the emitted `SuperfileHit.score` is shifted to `1 − dot` to
    /// match the cosine distance the ivf/scan arm emits — the two arms merge on
    /// raw score, so they MUST share one scale (an undrained user-arm hit and a
    /// drained graph hit are compared directly).
    /// Serve top-`k` from the resident flat 4-bit index. `None` when there is
    /// no such index for this column, so the caller falls through to the ivf
    /// scan.
    ///
    /// Peer of [`Self::hnsw_search`]. It has no beam, no `ef`, and no refine
    /// width: the scan visits every row and the codes' own ranking IS the
    /// answer.
    ///
    /// It does over-fetch for boundary replicas, exactly as the graph arm
    /// does, and for the same reason. This index is built from the same
    /// gathered rows, so under `drain_replica_target_factor > 1` one user row
    /// occupies several NODES carrying one `stable_id`; `top_k_ascending`
    /// then collapses them, and a scan of width `k` would return fewer than
    /// `k` distinct rows. The collapse is why the width has to grow, not a
    /// reason it can stay at `k`.
    async fn flat_search(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
    ) -> Result<IndexOutcome<Vec<SuperfileHit>>, QueryError> {
        if k == 0 {
            return Ok(IndexOutcome::Ready(Vec::new()));
        }
        let Some(sections) = self.resident_vector_index().await else {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::NotHydrated));
        };
        // This arm serves the flat index only; a generation that published a
        // graph is a different index, not a broken one.
        let Some(index) = sections.data.as_ref().and_then(ResidentIndexKind::flat) else {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::WrongKind {
                wanted: "flat",
            }));
        };
        // Built for exactly one column. A table can carry several same-dim
        // vector columns, so a dim match alone is not enough — a query on a
        // DIFFERENT column must fall back to ivf rather than be answered from
        // this column's rows.
        if index.column() != column {
            return Ok(IndexOutcome::Unavailable(
                IndexUnavailable::ColumnMismatch {
                    queried: column.to_string(),
                    index: index.column().to_string(),
                },
            ));
        }
        if index.dim() != query.len() {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::DimMismatch {
                queried: query.len(),
                index: index.dim(),
            }));
        }
        if index.is_empty() {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::IndexEmpty));
        }
        let manifest = self.manifest();
        // Also checked at build, so a plane published by this binary can never
        // reach here on a non-cosine column. Re-checked because a plane
        // published by an EARLIER binary can, and it would rank by inner
        // product under a metric that does not agree with it.
        if let Some(reason) = metric_supported(manifest, column) {
            return Ok(IndexOutcome::Unavailable(reason));
        }
        let sections_for_scan = Arc::clone(&sections);
        let query_owned = query.to_vec();
        // Over-fetch to absorb boundary replicas, matching the graph arm's
        // `k_fetch`. See this method's doc comment: the id-collapse in
        // `top_k_ascending` is what makes the widening necessary.
        let k_fetch = replica_fetch_width(k);
        // The scan is a pure CPU wave over the whole resident plane: it belongs
        // on the reader pool, not inline on a tokio worker, which would block
        // that worker's I/O for the scan's full duration.
        let hits: Vec<SuperfileHit> = run_on_pool(
            Some(&manifest.options.reader_pool),
            "flat serving scan",
            move || {
                let index = sections_for_scan
                    .data
                    .as_ref()
                    .and_then(ResidentIndexKind::flat)
                    .expect("flat index present: checked before dispatch");
                index
                    .search(&query_owned, k_fetch)
                    .into_iter()
                    .filter_map(|(node, dist)| {
                        // Shift the scan's `−dot` onto the ivf arm's `1 − dot`
                        // cosine scale so a cross-arm merge compares like with
                        // like. Monotonic in `dist`, so intra-arm order is
                        // unchanged and the public `score` stays non-negative.
                        Some(SuperfileHit {
                            superfile: SuperfileUri(Uuid::nil()),
                            local_doc_id: 0,
                            score: 1.0 + dist,
                            stable_id: Some(index.doc_id(node)?),
                        })
                    })
                    .collect()
            },
        )
        .await
        .map_err(|e| QueryError::Internal(e.to_string()))?;
        Ok(IndexOutcome::Ready(top_k_ascending(vec![hits], k)))
    }

    async fn hnsw_search(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        ef_opt: Option<usize>,
    ) -> Result<IndexOutcome<Vec<SuperfileHit>>, QueryError> {
        if k == 0 {
            return Ok(IndexOutcome::Ready(Vec::new()));
        }
        let Some(sections) = self.resident_vector_index().await else {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::NotHydrated));
        };
        // This arm serves the graph only. A generation that published a flat
        // index instead is not a failure — it is a different index, and the
        // flat arm reaches it — so fall through rather than treating the
        // absent graph as a missing one.
        let Some(data) = sections.data.as_ref().and_then(ResidentIndexKind::graph) else {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::WrongKind {
                wanted: "hnsw",
            }));
        };
        // The persisted graph is built for exactly one column. A table can
        // carry several same-dim vector columns, so a dim match alone is not
        // enough — a query on a DIFFERENT column must fall back to ivf rather
        // than be answered from this column's neighbors.
        //
        // Three separate reasons, not one `||`: they call for different
        // reactions (fix the query, fix the config, wait for a drain) and
        // collapsing them left an operator with "no resident graph for this
        // column" covering all three at once.
        if data.column != column {
            return Ok(IndexOutcome::Unavailable(
                IndexUnavailable::ColumnMismatch {
                    queried: column.to_string(),
                    index: data.column.clone(),
                },
            ));
        }
        if data.dim != query.len() {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::DimMismatch {
                queried: query.len(),
                index: data.dim,
            }));
        }
        if data.doc_ids.is_empty() {
            return Ok(IndexOutcome::Unavailable(IndexUnavailable::IndexEmpty));
        }
        // Reject a graph built for a different metric than the column now
        // declares — a metric change, or a pre-metric-aware cosine graph on a
        // column since re-declared — rather than serve the wrong geometry at the
        // right latency. The resident scorer knows which metric it serves (the
        // fixed grid serves Cosine; a fitted ruler serves its own metric).
        let served = data.scorer.served_metric();
        let declared = column_metric(&self.manifest().vector_configs(), column);
        if declared != Some(served) {
            return Ok(IndexOutcome::Unavailable(
                IndexUnavailable::MetricMismatch {
                    column: column.to_string(),
                    built: served,
                    declared: declared.unwrap_or(served),
                },
            ));
        }
        let k_fetch = replica_fetch_width(k);
        // The calibrated per-`k` beam from the stamped k→ef curve drives the
        // walk, never below the (over-)fetch width. Indexed by the ACTUAL
        // requested `k` (not the replica-inflated `k_fetch`), so a large `k`
        // gets its wider beam while a small `k` is not over-served; then
        // floored at `k_fetch` so the beam always covers the fetch width. A
        // pre-curve bundle returns its single stamped `ef` for every `k`. A
        // non-zero `hnsw_ef_search` config overrides the curve with a fixed
        // serve-time beam — a rebuild-free knob for sweeping an already-built
        // graph's recall/latency curve. A per-query `ef_opt` (from the
        // test-and-bench `VectorSearchOptions::with_ef`) takes precedence over
        // the config so a sweep can vary the beam per request without a restart.
        let ef_override = ef_opt
            .filter(|&e| e > 0)
            .unwrap_or_else(|| config::global().vector.hnsw_ef_search);
        let ef = if ef_override > 0 {
            ef_override
        } else {
            data.ef_for_k(k)
        }
        .max(k_fetch);
        // The Sq16 walk is pure CPU (up to ef × m0 scores); run it on the
        // reader pool and await a oneshot, per the rayon-for-CPU / tokio-for-I/O
        // contract — inline it would block a tokio worker for the walk's whole
        // duration, stalling every other query's I/O on that worker.
        let manifest = self.manifest();
        let sections_for_walk = Arc::clone(&sections);
        let query_owned = query.to_vec();
        // Walk on whichever plane decode made resident for `vector.hnsw_plane`
        // — the 4-bit plane, the SQ8 int8-VNNI plane, or Sq16 directly when the
        // config asks for no extra plane — then refine the beam on Sq16.
        // `hnsw_refine_k` is the re-rank width.
        let refine_k = config::global().vector.hnsw_refine_k;
        let hits: Vec<SuperfileHit> = run_on_pool(
            Some(&manifest.options.reader_pool),
            "hnsw serving walk",
            move || {
                let data = sections_for_walk
                    .data
                    .as_ref()
                    .and_then(ResidentIndexKind::graph)
                    .expect("graph present: checked before dispatch");
                // One dispatch per query, not per candidate: pick the walk
                // plane the bundle carries and hand the concrete scorer to the
                // monomorphized walk. A coarse plane re-ranks its beam on Sq16
                // (`refine_k`), so the plane changes which candidates are
                // considered, never the order returned.
                //
                // A fitted-ruler (non-cosine) graph MUST walk the metric-aware
                // Sq16 plane directly: the SQ8 / 4-bit walk planes are code-space
                // `−dot` proxies that assume the UNIFORM fixed cosine grid (one
                // scale/offset for every dim), so on a per-dim ruler their
                // navigation is meaningless and the beam that reaches the refine
                // is wrong. (`decode_hnsw` may still have derived an SQ8 plane
                // because the running `hnsw_plane` config asked for it; ignore it
                // here rather than mis-navigate.)
                let walked = if served != Metric::Cosine {
                    data.graph.search(&data.scorer, &query_owned, k_fetch, ef)
                } else if let Some(sq4) = &data.sq4 {
                    data.search_walk_refine(sq4, &query_owned, k_fetch, ef, refine_k)
                } else if !data.sq8_plane.is_empty() {
                    data.search_sq8_refine(&query_owned, k_fetch, ef, refine_k)
                } else {
                    data.graph.search(&data.scorer, &query_owned, k_fetch, ef)
                };
                walked
                    .into_iter()
                    .filter_map(|(node, dist)| {
                        // Publish the metric's own distance so the cross-arm
                        // merge (top_k_ascending) compares like with like: the
                        // cosine grid walks `−dot` and shifts onto the scan arm's
                        // `1 − dot` scale (monotonic, non-negative), while L2Sq /
                        // NegDot already score the exact distance the scan emits
                        // (squared distance, `−dot`) and pass it straight through.
                        let score = if served == Metric::Cosine {
                            1.0 + dist
                        } else {
                            dist
                        };
                        Some(SuperfileHit {
                            superfile: SuperfileUri(Uuid::nil()),
                            local_doc_id: 0,
                            score,
                            stable_id: Some(*data.doc_ids.get(node as usize)?),
                        })
                    })
                    .collect()
            },
        )
        .await
        .map_err(|e| QueryError::Internal(e.to_string()))?;
        Ok(IndexOutcome::Ready(top_k_ascending(vec![hits], k)))
    }

    /// Hydrate (or reuse) the persisted `hnsw` graph sections for
    /// this table, mirroring [`Self::centroid_section`]: one fetch of the
    /// content-addressed graph blob on first use, cached resident on the
    /// handle and keyed by URI. `None` when the manifest carries no graph
    /// ref (older generation / above the scale ceiling) or the fetch failed
    /// — `hnsw_search` then returns `None` and the caller falls through to
    /// the ivf scan.
    pub(crate) async fn resident_vector_index(&self) -> Option<Arc<ResidentVectorIndex>> {
        let manifest = self.manifest();
        let slot = Arc::clone(&manifest.options.resident_index_cache);
        let Some(reference) = manifest.resident_vector_index_blob().cloned() else {
            // No graph ref for this generation (a drain declined the graph, or
            // the corpus crossed the scale ceiling). Drop any previously
            // hydrated sections so their multi-GiB plane is not pinned for the
            // process lifetime; the caller falls through to the ivf scan.
            let mut guard = slot.lock().await;
            *guard = None;
            return None;
        };
        let storage = manifest.options.storage.as_ref()?;
        // Fast path: reuse the resident sections when they already match. Only
        // the cache mutex is taken here, and never across a fetch, so a warm
        // query is never blocked behind a first-touch download.
        {
            let guard = slot.lock().await;
            if let Some(sections) = guard.as_ref()
                && sections.uri == reference.uri
            {
                return Some(Arc::clone(sections));
            }
        }
        // Single-flight hydration. `hydrate_resident_index` blake3-hashes and
        // copies a multi-GiB bundle; without a gate every racing first-touch
        // query would run its own download (N duplicate fetches and a transient
        // N×-plane RSS spike that can OOM). The first miss takes THIS gate and
        // hydrates; concurrent misses park on the gate and, once they hold it,
        // find the cache already published and return without a second fetch.
        // The gate — not the cache mutex — is what is held across the fetch, so
        // the warm fast path above is never serialized behind the download.
        let _hydrating = manifest.options.graph_hydration_lock.lock().await;
        {
            let guard = slot.lock().await;
            if let Some(sections) = guard.as_ref()
                && sections.uri == reference.uri
            {
                return Some(Arc::clone(sections));
            }
        }
        let sections = match hydrate_resident_index(
            storage.as_ref(),
            &reference,
            WalkPlaneRequest::Configured,
        )
        .await
        {
            Ok(sections) => Arc::new(sections),
            Err(error) => {
                tracing::warn!(
                    "hnsw graph sections {} unavailable ({error}); falling back to \
                     the ivf scan",
                    reference.uri
                );
                return None;
            }
        };
        // Publish under the cache lock. The gate makes this the only in-flight
        // hydration, so it installs the uri it just fetched.
        {
            let mut guard = slot.lock().await;
            *guard = Some(Arc::clone(&sections));
        }
        Some(sections)
    }

    /// Hydrate (or reuse) the slow-CAS centroid-section spill for this
    /// table: one streamed fetch of a single content-addressed object on
    /// the first cold rescore, then local `pread`s forever — instead of
    /// one block GET per shortlisted cell per query. `None` when the
    /// manifest carries no section ref (legacy) or the fetch failed
    /// (callers fall back to per-superfile centroid reads).
    async fn centroid_section(&self) -> Option<Arc<CentroidSection>> {
        let manifest = self.manifest();
        let reference = manifest.slow_vector_state_centroids_blob()?.clone();
        let storage = manifest.options.storage.as_ref()?;
        let slot = Arc::clone(&manifest.options.centroid_section_cache);
        // The lock is deliberately held ACROSS the fetch: it makes the
        // one-time hydration single-flight, so concurrent cold queries
        // wait for one section download instead of each pulling the whole
        // object. Steady state holds it only long enough to clone the Arc.
        let mut guard = slot.lock().await;
        if let Some(section) = guard.as_ref()
            && section.uri() == reference.uri
        {
            return Some(Arc::clone(section));
        }
        let entries = manifest.get_all_superfiles();
        match fetch_centroid_section(
            storage.as_ref(),
            manifest.options.metadata_disk_cache.as_ref(),
            &reference,
            entries,
            &manifest.options.scratch_dir(),
        )
        .await
        {
            Ok(section) => {
                let section = Arc::new(section);
                *guard = Some(Arc::clone(&section));
                Some(section)
            }
            Err(error) => {
                tracing::warn!(
                    uri = %reference.uri,
                    "centroid section unavailable ({error}); deferred rescores will fail \
                     unless the parts cache covers their cells"
                );
                None
            }
        }
    }

    /// Exact admit scores for summary cells whose fp32 was dropped at
    /// hydration. Two sources, both manifest-published state, and they
    /// are exhaustive: hidden (VectorCell) manifests read the slow-CAS
    /// centroid-section spill (one object per generation — see
    /// [`Self::centroid_section`]); user manifests read the fp32
    /// hydrated once per generation from the FULL manifest parts. A cell
    /// neither can serve is corrupted routing state — the publish paths
    /// guarantee every stripped cell is covered (the section composer
    /// fails a republish rather than leave a hole) — so the query fails
    /// loudly instead of degrading onto some slower read path.
    async fn rescore_deferred_cells(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        column: &str,
        query: &[f32],
        metric: Metric,
        candidates: &mut Vec<FineCandidate>,
        deferred: Vec<DeferredCellRescore>,
    ) -> Result<(), QueryError> {
        // A column the table does not have has no cells to rescore.
        let Some(column_id) = self.manifest().field_id(column) else {
            return Ok(());
        };
        let deferred = if deferred.is_empty() {
            deferred
        } else if let Some(section) = self.centroid_section().await {
            // Sync section: the preads block the thread (off-CPU), so one
            // bracket around the whole loop attributes only the fp32
            // scoring. Each successful cell read is one planned range —
            // a real per-query pread of the hydrated section, identical
            // at any cache temperature.
            let mut cells_read = 0u64;
            let (leftovers, rescore_ns) = op_stats::timed_section(|| {
                let mut leftovers = Vec::new();
                for d in deferred {
                    let entry = &superfiles[d.si];
                    let read = section
                        .read_cell(entry.superfile_id, column_id, d.cell_id)
                        .map_err(|e| {
                            QueryError::Internal(format!("centroid section spill read: {e}"))
                        })?;
                    let Some(fp32) = read else {
                        leftovers.push(d);
                        continue;
                    };
                    cells_read += 1;
                    if !score_cell_fp32(superfiles, column_id, &d, &fp32, query, metric, candidates)
                    {
                        leftovers.push(d);
                    }
                }
                Ok::<_, QueryError>(leftovers)
            });
            if let Some(stats) = &self.op_stats {
                stats.add_planned_read_ranges(cells_read);
                stats.add_kernel_cpu_ns(rescore_ns);
            }
            leftovers?
        } else {
            deferred
        };
        // User manifests carry no centroid section; their fp32 lives in
        // the FULL manifest parts (content-addressed), hydrated once per
        // generation and served from RAM after that.
        let deferred = if deferred.is_empty() {
            deferred
        } else if let Some(cache) = self.manifest().user_centroids_for_rescore().await {
            // RAM-hydrated per-generation cache: no read to count, only
            // the fp32 scoring CPU.
            let (leftovers, rescore_ns) = op_stats::timed_section(|| {
                let mut leftovers = Vec::new();
                for d in deferred {
                    let entry = &superfiles[d.si];
                    let Some(fp32) = cache.cell(entry.superfile_id, column_id, d.cell_id) else {
                        leftovers.push(d);
                        continue;
                    };
                    if !score_cell_fp32(
                        superfiles,
                        column_id,
                        &d,
                        fp32.as_slice(),
                        query,
                        metric,
                        candidates,
                    ) {
                        leftovers.push(d);
                    }
                }
                leftovers
            });
            if let Some(stats) = &self.op_stats {
                stats.add_kernel_cpu_ns(rescore_ns);
            }
            leftovers
        } else {
            deferred
        };
        if let Some(d) = deferred.first() {
            let entry = &superfiles[d.si];
            return Err(QueryError::Internal(format!(
                "deferred admit rescore: no manifest-published fp32 covers superfile {} column \
                 {column} cell {:?} ({} cell(s) uncovered) — the centroid section / full parts \
                 must cover every stripped summary cell",
                entry.superfile_id,
                d.cell_id,
                deferred.len(),
            )));
        }
        Ok(())
    }

    /// Global cross-superfile cluster selection + waved fan-out. Shared
    /// by the user-table path and the hidden vector-index path.
    async fn fanout_vector_clusters(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        if superfiles.is_empty() {
            return Ok(Vec::new());
        }
        self.vector_fanout_over_superfiles(
            superfiles.to_vec(),
            column,
            query,
            k,
            options,
            None,
            None,
        )
        .await
    }

    /// Global-fine fanout (`vector.ivf_router = centroid_graph`, reading the
    /// caller-passed `fanout` clusters — the per-table stamped `fanout_for_k`
    /// when present, else the `vector.global_fine_fanout` constant — clamped to
    /// the table's cluster total). Phase 1: walk the centroid-HNSW over the resident fp32
    /// fine centroids (a RAM op — no superfile opens for the selection) and
    /// keep the global top-`fanout` centroids. Phase 2: scan only the clusters
    /// that hold them, per superfile, pool the warm survivors across all
    /// cells, take one global shortlist cut, and exact-rerank where the winners
    /// live. The router overrides only cluster SELECTION; the byte fetch, 1-bit
    /// shortlist, rerank, and id remap are the stamped path's own code.
    /// `metric` is `column`'s, already resolved by the caller's up-front check.
    async fn global_fine_fanout(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        column: &str,
        metric: Metric,
        query: &[f32],
        k: usize,
        options: &VectorSearchOptions,
        fanout: usize,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let manifest = self.manifest();
        // A file written before a rename labels its vector blob with the name
        // the column had then; the id is what finds the column in either file.
        let column_field_id = manifest.field_id(column);
        let section = self.centroid_section().await.ok_or_else(|| {
            QueryError::Internal("global-fine: centroid section unavailable".into())
        })?;
        let rerank_mult = graph_rerank_mult(
            options.rerank_mult(),
            config::global().vector.global_fine_rerank_mult,
            query.len(),
            k,
            fanout,
        );
        // With the per-cluster budget each scanned fine cluster keeps
        // `k·rerank_mult` candidates, and the pool's best 1-bit estimates
        // (`graph_rerank_shortlist` of them) are exact-reranked; `false`
        // restores the per-cell budget cut by a proportional global 1-bit
        // shortlist.
        let per_cluster = config::global().vector.global_fine_per_cluster_budget;

        // Phase 1: build the global candidate pool. Scores are comparable
        // across cells/superfiles (one metric + one query), so a single
        // top-`fc` cut over the pool is a valid global selection.
        // Cluster selection: the centroid-router HNSW walks a graph over the
        // resident fp32 fine centroids to pick the top-`fanout` clusters; phase
        // 2 then reads only those clusters. The graph is cached stamped with
        // the `(generation, column)` it was built for and reused only while
        // both match THIS query's pinned manifest generation and queried
        // column, so a graph node always maps back to the live `flat` cluster
        // id and the read plan stays consistent with the scan path. The
        // generation is read from the query's OWN pinned manifest — a single
        // field, no global "latest" lookup — so a drain/compaction (which
        // advances it and renumbers the clusters) forces a rebuild, and a stale
        // build that stored late loses the next comparison.
        let by_sf: HashMap<usize, Vec<u32>> = {
            let stamped = self
                .resident_centroid_router(
                    column,
                    manifest.manifest_id,
                    query.len(),
                    metric,
                    superfiles,
                    section.as_ref(),
                    // Query-side selection: the parallel build is fine (the
                    // router only ranks clusters, never places rows).
                    false,
                )
                .await?;
            let router = &stamped.graph;
            let mut q = query.to_vec();
            gfc_prepare_for_metric(router.metric, &mut q);
            let fc = fanout.clamp(1, router.live_nodes.max(1));
            // `ef` governs graph-vs-exact parity; `global_fine_graph_ef = 0`
            // auto-selects `fanout * 2`.
            let ef_cfg = config::global().vector.global_fine_graph_ef;
            let ef = if ef_cfg > 0 {
                ef_cfg
            } else {
                fc.saturating_mul(2)
            }
            .max(fc);
            let hits = router.graph.search(&router.scorer, &q, fc, ef);
            let mut m: HashMap<usize, Vec<u32>> = HashMap::new();
            for (node, _) in hits {
                for &(si, flat) in router.clusters.of(node) {
                    m.entry(si).or_default().push(flat);
                }
            }
            m
        };
        if by_sf.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 2: DEFERRED per-cell scan on the selected clusters, pooling
        // warm survivors across every cell/superfile, then ONE global exact
        // rerank — the stamped whole-cell path's discipline
        // (`search_clusters_scan_async` -> `select_global_shortlist` ->
        // `vector_rerank_selected`). The immediate `search_clusters_async`
        // path reranks per cell and merges per-cell top-k, which mis-orders
        // ~4% of the true top-k at 10M (all neighbors are read — recall@100
        // is 1.0 — but a single cross-cell exact rerank is needed to seat
        // them in the top-k).
        // Parallelize the per-cell cold scan across superfiles. Each selected
        // superfile's scan is independent, and the stamped whole-cell path
        // already fans out this way (`fanout_with`). A serial loop here
        // RTT-serializes the cold Blob reads — the graph router's dominant cold
        // cost — so run them concurrently, bounded to the reader-pool width
        // (the same cap every other fan-out here uses). `coalesce` expands each
        // touched cell's selection to its [min..max] contiguous span.
        let coalesce = config::global().vector.global_fine_coalesce;
        let superseded = manifest.get_superseded_cells();
        let scan_width = manifest.options.reader_pool.current_num_threads().max(1);
        // Share the connection memory budget and reader pool across the
        // concurrent scans, matching the stamped fan-out: cold fetches then
        // reserve from the budget (waiting their turn when it is full) and
        // score on the reader pool. A serial loop needed neither (one fetch in
        // flight), but concurrency does.
        let scan_pool = Arc::clone(&manifest.options.reader_pool);
        let scan_budget = Arc::clone(&manifest.options.connection_memory_budget);
        // Build the per-superfile scan futures in a plain loop (concrete
        // borrows) rather than a lifetime-generic `.map()` closure, then run
        // them concurrently bounded to the pool width.
        let mut scan_futs = Vec::new();
        for (si, mut flats) in by_sf {
            let entry = &superfiles[si];
            let options = &manifest.options;
            let superseded = superseded.and_then(|cells| cells.get(&entry.superfile_id));
            let pool = Arc::clone(&scan_pool);
            let budget = Arc::clone(&scan_budget);
            scan_futs.push(async move {
                // Only the superfiles holding a selected cluster are opened.
                let reader = open_reader_from_options(options, entry).await?;
                let Some(vr) = reader.vec() else {
                    return Ok(None);
                };
                let Some(file_column) = reader.vector_label(column_field_id, column) else {
                    return Ok(None);
                };
                // A selected fine cluster whose owning cell has been SUPERSEDED by
                // an in-place split points at dead on-disk blocks the whole-cell
                // scan paths filter out (see `postings_by_cell_from_summaries`);
                // the graph walk has no such filter, so apply it here. The split's
                // successor cells (live) are selected on their own nodes.
                if let Some(superseded) = superseded {
                    flats.retain(|&flat| {
                        vr.global_cell_of_flat(flat)
                            .is_none_or(|cell| !superseded.contains(&cell))
                    });
                    if flats.is_empty() {
                        return Ok(None);
                    }
                }
                // Coalesce widens each cell's selected clusters to their
                // contiguous `[min..max]` id span so the gap clusters between
                // them ride one larger read. That span is an I/O plan only:
                // the fetch covers it, but scoring and rerank stay on the
                // originally selected clusters, passed through as `score_only`.
                let (fetch, score_only) = if coalesce {
                    (vr.coalesce_flats_to_cell_spans(&flats), Some(flats))
                } else {
                    (flats, None)
                };
                let scan = vr
                    .search_clusters_scan_async(
                        file_column,
                        query,
                        k,
                        &fetch,
                        score_only.as_deref(),
                        rerank_mult,
                        rerank_mult,
                        per_cluster,
                        None,
                        None,
                        Some(pool),
                        Some(budget),
                    )
                    .await?;
                Ok::<_, QueryError>(Some((si, Arc::clone(&reader), scan)))
            });
        }
        let scans: Vec<Option<(usize, Arc<SuperfileReader>, ScanOutcome)>> =
            stream::iter(scan_futs)
                .buffer_unordered(scan_width)
                .try_collect()
                .await?;
        // Tag + stable-id attach + pool the survivors (cheap, post-I/O).
        let mut per_superfile: Vec<Vec<SuperfileHit>> = Vec::new();
        let mut pooled: Vec<(usize, ScanCandidate)> = Vec::new();
        let mut readers: HashMap<usize, Arc<SuperfileReader>> = HashMap::new();
        for (si, reader, scan) in scans.into_iter().flatten() {
            let entry = &superfiles[si];
            // The scan wave above already ran; fold each superfile's work
            // in here, on the calling thread, now that the concurrent block
            // has been collected. Note this whole path sits behind
            // `vector.ivf_router = centroid_graph` (experimental, off by
            // default) and is not exercised by the test suite.
            fold_probe_work(&self.op_stats, &scan.work());
            // Cold cells rerank in-scan; take their exact hits directly.
            if !scan.hits.is_empty() {
                let mut tagged = dispatch::tag_hits(entry, scan.hits);
                dispatch::attach_stable_ids(&reader, entry, &mut tagged, false, &self.op_stats)
                    .await?;
                per_superfile.push(tagged);
            }
            for c in scan.candidates {
                pooled.push((si, c));
            }
            readers.insert(si, reader);
        }
        // Phase C: single global exact rerank of the pooled warm survivors —
        // one cross-cell shortlist cut, reranked where the winners live.
        if !pooled.is_empty() {
            // Per-cluster budget: every scanned cluster already kept its best rows, so the
            // pool is cut to a fixed number of best 1-bit estimates (`graph_rerank_shortlist`,
            // 5,000 at 768 dims and k=10). On 768-d data the final top-10 sit within the
            // pool's best ~2,000 by estimate whatever the fanout, so the cut keeps the true
            // neighbours, and once the pool is larger than the cut the exact rerank no longer
            // grows with the fanout. Measured for k up to 100. No per-cell floor (`0` below):
            // each cluster's own best rows are already in the pool, and the flat global rank
            // of the true neighbours means a floor would only add rerank work.
            //
            // Per-cell budget: the cut is proportional to the pool (at least ~3%), because
            // that pool's true neighbours sit within its top ~2-3% and a fixed
            // k*rerank_mult (top ~0.05%) dropped them (the #821 warm-recall inversion).
            let shortlist_limit = if per_cluster {
                graph_rerank_shortlist(
                    config::global().vector.global_fine_rerank_shortlist,
                    query.len(),
                    k,
                )
                .min(pooled.len())
            } else {
                global_fine_shortlist_limit(k, rerank_mult, pooled.len())
            };
            let winners = select_global_shortlist(pooled, shortlist_limit, 0);
            let mut by_seg: HashMap<usize, Vec<ScanCandidate>> = HashMap::new();
            for (si, c) in winners {
                by_seg.entry(si).or_default().push(c);
            }
            if let Some(stats) = &self.op_stats {
                // Actual winner rows, folded once for the whole phase-C
                // rerank. The scan-time tallies carry only the cold arm's
                // immediate reranks; on this deferred design the phase-C
                // winners are the dominant rerank leg, and the stamped
                // fan-out already counts its equivalent.
                let rows: u64 = by_seg.values().map(|sel| sel.len() as u64).sum();
                stats.add_vector_rows_reranked(rows);
            }
            for (si, selected) in by_seg {
                let entry = &superfiles[si];
                let reader = readers[&si].as_ref();
                let file_column = reader.vector_column(column_field_id, column)?;
                let (hits, rerank_ns) = reader
                    .vector_rerank_selected(
                        file_column,
                        query,
                        k,
                        selected,
                        None,
                        Some(Arc::clone(&scan_budget)),
                    )
                    .await?;
                if let Some(stats) = &self.op_stats {
                    stats.add_kernel_cpu_ns(rerank_ns);
                }
                let mut tagged = dispatch::tag_hits(entry, hits);
                dispatch::attach_stable_ids(reader, entry, &mut tagged, false, &self.op_stats)
                    .await?;
                per_superfile.push(tagged);
            }
        }
        Ok(top_k_ascending(per_superfile, k))
    }

    /// Load — or single-flight build — the centroid-router graph for
    /// `(generation, column)`. The one place that resolves the router: both the
    /// lazy query path ([`Self::global_fine_fanout`]) and the eager warm
    /// ([`Self::build_and_cache_centroid_router`]) funnel through here, so the
    /// cache key and store sequence cannot drift. Steady state resolves on the
    /// cache's lock-free fast path; a miss takes the per-table build lock,
    /// re-checks (a concurrent miss may have published while it waited), and
    /// then, in order: (1) `mmap`-loads the generation's persisted
    /// centroid-graph section — the path every node and a restarted process
    /// share, no build; (2) failing that (older tables, router-off-at-drain, or
    /// a decode/drift rejection), builds in memory as the legacy fallback.
    async fn resident_centroid_router(
        &self,
        column: &str,
        generation: u64,
        dim: usize,
        metric: Metric,
        superfiles: &[Arc<SuperfileEntry>],
        section: &CentroidSection,
        serial_build: bool,
    ) -> Result<Arc<StampedCentroidRouter>, QueryError> {
        let manifest = self.manifest();
        let options = &manifest.options;
        let is_fresh = |entry: &StampedCentroidRouter| {
            entry.generation == generation && entry.column == column
        };
        if let Some(entry) = options.centroid_router_cache.load_full()
            && is_fresh(&entry)
        {
            return Ok(entry);
        }
        let _build = options.centroid_router_build_lock.lock().await;
        if let Some(entry) = options.centroid_router_cache.load_full()
            && is_fresh(&entry)
        {
            return Ok(entry);
        }
        let graph = match self
            .load_persisted_centroid_router(column, dim, metric, superfiles, section)
            .await
        {
            Some(graph) => graph,
            None => {
                let column_id = manifest.field_id(column).ok_or_else(|| {
                    QueryError::Internal(format!("unknown vector column `{column}`"))
                })?;
                build_centroid_router(
                    superfiles,
                    column,
                    column_id,
                    section,
                    dim,
                    metric,
                    serial_build,
                    manifest.get_superseded_cells(),
                )?
            }
        };
        let entry = Arc::new(StampedCentroidRouter {
            generation,
            column: column.to_string(),
            graph,
        });
        options
            .centroid_router_cache
            .store(Some(Arc::clone(&entry)));
        Ok(entry)
    }

    /// Fetch + `mmap` the persisted centroid-router section stamped on THIS
    /// query's pinned manifest generation and reconstruct the router from it
    /// (topology from the section, scorer re-derived from the resident
    /// centroids). `None` — so the caller builds in memory — when the manifest
    /// carries no such ref (older tables, router-off-at-drain, or a build that
    /// failed at settle) or the fetch/decode/drift check rejects it. Never
    /// panics; a bad section degrades to the build.
    async fn load_persisted_centroid_router(
        &self,
        column: &str,
        dim: usize,
        metric: Metric,
        superfiles: &[Arc<SuperfileEntry>],
        section: &CentroidSection,
    ) -> Option<CentroidRouterGraph> {
        let manifest = self.manifest();
        let reference = manifest.slow_vector_state_centroid_graph_blob()?.clone();
        let storage = manifest.options.storage.as_ref()?;
        let (bytes, _mmap) = fetch_resident_index_blob(storage.as_ref(), &reference)
            .await
            .map_err(|error| {
                tracing::warn!(uri = reference.uri, %error, "centroid-router section fetch failed")
            })
            .ok()?;
        let previous = manifest.options.centroid_router_cache.load_full();
        centroid_router_from_stored(
            bytes.as_ref(),
            storage.as_ref(),
            superfiles,
            manifest.field_id(column)?,
            section,
            dim,
            metric,
            previous
                .as_ref()
                .filter(|previous| previous.column == column)
                .map(|previous| &previous.graph),
        )
        .await
    }

    /// Build the centroid-router graph for `column` from THIS reader's pinned
    /// hidden manifest and publish it into `centroid_router_cache` stamped with
    /// that manifest's generation. The drain/optimize path calls this once the
    /// centroids settle at the final generation, so a steady-state
    /// `ivf_router = centroid_graph` query loads a matching-`(generation,
    /// column)` graph instead of building on the hot path. Any generation this
    /// does not reach (a never-drained handle, the feature toggled on later) is
    /// covered by the lazy build in [`Self::global_fine_fanout`]. Best-effort:
    /// the caller logs a failure rather than failing the mutation.
    pub(crate) async fn build_and_cache_centroid_router(
        &self,
        column: &str,
    ) -> Result<(), QueryError> {
        let manifest = self.manifest();
        let generation = manifest.manifest_id;
        let vector_config = manifest
            .options
            .vector_columns
            .iter()
            .find(|vc| vc.column == column)
            .ok_or_else(|| {
                QueryError::Internal(format!("eager centroid-router: unknown column `{column}`"))
            })?;
        let dim = vector_config.dim;
        let metric = vector_config.metric;
        let section = self.centroid_section().await.ok_or_else(|| {
            QueryError::Internal("eager centroid-router: centroid section unavailable".into())
        })?;
        let entries = manifest
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        if entries.is_empty() {
            return Ok(());
        }
        self.resident_centroid_router(
            column,
            generation,
            dim,
            metric,
            &entries,
            section.as_ref(),
            // Eager serving-side warm: parallel build (selection only).
            false,
        )
        .await?;
        Ok(())
    }

    /// Build the drain-side fine-centroid placement router: the centroid-router
    /// HNSW (the SAME graph queries walk) plus a node -> global-cell map. A
    /// drain assigns each new row to the cell of its nearest fine centroid by
    /// walking this graph, so placement matches routing — instead of placing by
    /// the coarse cell grid, which lands rows in cells the fine router ranks deep
    /// and forces a wide (slow) probe to reach them. Using the graph (not a
    /// linear scan of the fine centroids) keeps placement log-N, so the same
    /// path is exercised at 10M, 100M and 1B, and an approximate pick is
    /// self-consistent (a nearby query walks the same graph to the same node).
    ///
    /// The graph comes from [`fine_graph_cache`], so it depends on what this
    /// process built before (an update of the last graph, or a fresh build
    /// after a restart) and on the order its threads insert nodes in, and is
    /// not a pure function of the section. That only moves a borderline row
    /// between valid cells: a resumed drain redoes each unfinished batch whole
    /// and keeps the finished ones, so no row is placed twice or lost.
    ///
    /// Fails when the table's centroids cannot be read, or when the graph over
    /// them would hold more than `limit_bytes` (`0` for no limit).
    pub(crate) async fn build_global_fine_assign_router(
        &self,
        column: &str,
        limit_bytes: u64,
    ) -> Result<FineAssignRouter, BuildError> {
        let unavailable = |reason: &str| {
            BuildError::PlacementGraph(format!(
                "cannot place rows of column '{column}' by the centroid graph: {reason}"
            ))
        };
        let manifest = self.manifest();
        let vc = manifest
            .options
            .vector_columns
            .iter()
            .find(|vc| vc.column == column)
            .ok_or_else(|| unavailable("the table has no such vector column"))?;
        let dim = vc.dim;
        let metric = vc.metric;
        // The section holds every fine centroid tagged with its owning
        // `(superfile, cell)`, so this opens no superfile.
        let section = self
            .centroid_section()
            .await
            .ok_or_else(|| unavailable("its centroid section is missing or could not be read"))?;
        let column_id = manifest
            .field_id(column)
            .ok_or_else(|| unavailable("the table has no such column"))?;
        let node_bytes = placement_node_bytes(dim);
        let max_nodes = match limit_bytes {
            0 => usize::MAX,
            bytes => (bytes / node_bytes) as usize,
        };
        let empty_superseded = BTreeMap::new();
        let superseded = manifest.get_superseded_cells().unwrap_or(&empty_superseded);
        let mut collector = PlacementCollector::new(metric, superseded, max_nodes);
        section
            .for_each_fine_centroid(column_id, |superfile_id, cell_id, centroid| {
                collector.add(superfile_id, cell_id, centroid)
            })
            .map_err(|error| unavailable(&format!("reading its centroids failed: {error}")))?;
        let PlacementNodes {
            keys,
            lives,
            mut vecs,
            owners,
        } = collector.into_nodes().map_err(|nodes| {
            unavailable(&format!(
                "the graph over its {nodes} centroids needs {} bytes and its limit is \
                 {limit_bytes}; raise vector.compaction_max_memory_mb or run optimize on a \
                 machine with more memory",
                nodes as u64 * node_bytes
            ))
        })?;
        let superfiles = owners
            .iter()
            .map(|&(superfile_id, _)| superfile_id)
            .collect();
        let pool = maint_pool()?;
        // A first build inserts every fine centroid of the table, which takes
        // minutes on one thread at billions of rows.
        let built = run_on_pool(Some(pool), "fine placement graph", move || {
            let built = fine_graph_cache::cached_graph(
                GraphRole::Placement,
                column_id,
                dim,
                metric,
                superfiles,
                &keys,
                true,
                |order| {
                    // Each centroid is freed once copied, so the set is held once.
                    let mut rows = Vec::with_capacity(order.len() * dim);
                    for i in order {
                        match *i {
                            Some(i) => rows.extend(mem::take(&mut vecs[i])),
                            None => rows.resize(rows.len() + dim, 0.0),
                        }
                    }
                    Fp32Scorer::from_rows(rows, dim, metric)
                },
            );
            (keys, built)
        })
        .await;
        let (keys, (graph, scorer, order, source)) =
            built.map_err(|error| unavailable(&format!("building the graph failed: {error}")))?;
        debug!(column, ?source, nodes = order.len(), "fine placement graph");
        // `node_to_cell[node]` is the owning cell straight from the section. A
        // centroid only superseded cells hold is left as the `u32::MAX`
        // sentinel and skipped at assign time, so a row is never placed into a
        // superseded parent (which every query path filters out); it takes the
        // next live cell instead. A hole has no cell and is never returned by a
        // search; it takes the same sentinel.
        let node_to_cell: Vec<u32> = order
            .iter()
            .map(|i| match *i {
                Some(i) if lives[i] => keys[i].1.unwrap_or(u32::MAX),
                _ => u32::MAX,
            })
            .collect();
        if node_to_cell.iter().all(|&c| c == u32::MAX) {
            return Err(unavailable("no live cell holds a centroid"));
        }
        let signs = placement_signs(&scorer, metric, places_replicas());
        let stamped = Arc::new(StampedCentroidRouter {
            generation: manifest.manifest_id,
            column: column.to_string(),
            graph: CentroidRouterGraph {
                scorer,
                graph: Arc::new(graph),
                // Placement reads `node_to_cell` instead.
                clusters: NodeClusters::default(),
                live_nodes: keys.len(),
                metric,
                stored: None,
                centroid_ids: HashMap::new(),
            },
        });
        let mut cell_blocks: HashMap<u32, Vec<(Uuid, Option<u32>)>> = HashMap::new();
        for (superfile_id, cell_id) in owners {
            let Some(c) = cell_id else { continue };
            cell_blocks
                .entry(c)
                .or_default()
                .push((superfile_id, cell_id));
        }
        Ok(FineAssignRouter {
            router: stamped,
            node_to_cell,
            existing: Some(CellCentroidBlocks {
                section,
                column_id,
                dim,
                blocks: cell_blocks,
            }),
            signs,
        })
    }

    /// kNN fan-out over exactly `superfiles`, optionally admitting only the
    /// rows in `allow` (per superfile; a superfile absent from the map has
    /// no admitted row). The user-table kernel behind both the plain
    /// search and the filtered one; `hybrid_search`'s vector leg calls it
    /// directly so a pushed-down `WHERE` scopes both of its retrievers to
    /// the same superfiles and rows.
    ///
    /// `k_route`, on a filtered hidden-index search, is the k the width and
    /// depth laws are read at in place of the one derived from `allow`'s
    /// share of the rows. A caller that admits more rows than its filter
    /// keeps (and checks the hits itself) passes the filter's own share, so
    /// the search reads where the filtered search would. `None` everywhere
    /// else.
    pub(crate) async fn vector_fanout_over_superfiles(
        &self,
        superfiles: Vec<Arc<SuperfileEntry>>,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        allow: Option<HashMap<SuperfileUri, Arc<RoaringBitmap>>>,
        k_route: Option<usize>,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let filtered = allow.is_some();
        let (resolved_nprobe, _) = options.resolve(filtered);
        let manifest = self.manifest();
        let hidden_vector_index = is_hidden_vector_manifest(manifest);
        // Global-fine routing (`vector.ivf_router = centroid_graph`):
        // select the top-`global_fine_fanout` fine centroids GLOBALLY across
        // every cell/superfile from the resident centroid section, bypassing
        // the grid + stamped-law selection, and read only those clusters.
        // Unfiltered hidden path only; `stamped` (or a filtered/user-table
        // query) leaves the stamped-law path below untouched.
        let vcfg = &config::global().vector;
        // Validate the query BEFORE any serving branch. An undeclared column or
        // a query vector of the wrong length is a caller error and must be
        // rejected uniformly, as `InvalidQuery`: otherwise a drained table would
        // answer an unknown-column query from the graph (which carries its own
        // column check but is reached first), while an undrained table rejects
        // it later at the grid lookup, and a wrong length would surface deep in
        // the probe as if the stored index were at fault.
        let vector_configs = manifest.vector_configs();
        let Some(vector_config) = vector_configs.iter().find(|vc| vc.column == column) else {
            return Err(QueryError::InvalidQuery(format!(
                "unknown vector column `{column}`"
            )));
        };
        if query.len() != vector_config.dim {
            return Err(QueryError::InvalidQuery(format!(
                "query vector has {} dimensions; column `{column}` has {}",
                query.len(),
                vector_config.dim
            )));
        }
        // HNSW search mode (`vector.search_mode = hnsw_ivf`): walk the
        // resident graph built at drain over every row's Sq16 codes, bypassing
        // the grid, cell selection, and disk reads. Only the hidden (drained)
        // arm serves via the graph — the user/pre-drain arm always uses ivf,
        // exactly like the global-fine branch below (`hidden_vector_index`).
        // And even on the hidden arm, only when a VALID persisted graph
        // exists (dim-matches, right column, non-empty); if the drain skipped
        // it because the corpus exceeds `hnsw_max_docs`, or the query targets
        // a different column, fall through to the ivf scan (the `_ivf` in the
        // mode name) — with the reason named, not inferred.
        if !filtered
            && hidden_vector_index
            && vcfg.search_mode == config::VectorSearchMode::HnswIvf
            && let Some(hits) = self
                .hnsw_search(column, query, k, options.ef())
                .await?
                .or_warn("hnsw search")
        {
            return Ok(hits);
        }
        // Flat search mode (`vector.search_mode = flat_ivf`): scan the resident
        // 4-bit plane exhaustively. Same shape of gate as the graph arm above,
        // and for the same reasons — the hidden (drained) arm only, unfiltered
        // only, and only when a valid index for THIS column is resident. The
        // drain declines to build one above `flat_max_docs` or below the
        // register floor, and either way the query serves ivf.
        if !filtered
            && hidden_vector_index
            && vcfg.search_mode == config::VectorSearchMode::FlatIvf
            && let Some(hits) = self
                .flat_search(column, query, k)
                .await?
                .or_warn("flat search")
        {
            return Ok(hits);
        }
        // The centroid router scores per the column's configured metric
        // (Cosine unit-normalizes and ranks by −dot; NegDot ranks by raw −dot;
        // L2Sq by squared distance), so it engages for any metric.
        // Fanout precedence. The default config value
        // ([`config::DEFAULT_VECTOR_GLOBAL_FINE_FANOUT`]) and an explicit `0`
        // both resolve to a DETERMINISTIC coverage fanout from the table's
        // fine-cluster count (`graph_fanout_for_fine_clusters` ≈ c·√n_fine) —
        // no per-table calibration, which optimize no longer runs under graph
        // serving. Any OTHER explicit value overrides it (manual tuning /
        // fanout sweeps), capped at `centroid_graph_max_fanout` so one config
        // line cannot drive `fanout × rerank_mult` into a runaway exact rerank.
        let stamped_fanout = manifest
            .vector_cell_routing()
            .and_then(|routing| routing.fanout_for_k_at(k));
        let default_fanout = config::DEFAULT_VECTOR_GLOBAL_FINE_FANOUT;
        let resolved_fanout =
            if vcfg.global_fine_fanout == 0 || vcfg.global_fine_fanout == default_fanout {
                graph_fanout_for_fine_clusters(total_fine_clusters(manifest, column))
                    .min(vcfg.centroid_graph_max_fanout)
            } else {
                vcfg.global_fine_fanout.min(vcfg.centroid_graph_max_fanout)
            };
        // `auto` picks the router per hidden-vector table by scale +
        // concentration; explicit `stamped` / `centroid_graph` are honored
        // verbatim (no gating). The per-table inputs are resident (no I/O) and
        // computed only on the hidden path under `auto`.
        let effective_router = if hidden_vector_index {
            resolve_ivf_router(vcfg.ivf_router, || {
                auto_router_choice(
                    stamped_fanout,
                    total_fine_clusters(manifest, column),
                    manifest.n_docs_total(),
                    vcfg.centroid_graph_concentration_ratio,
                    vcfg.centroid_graph_scale_floor_docs,
                )
            })
        } else {
            vcfg.ivf_router
        };
        if !filtered
            && hidden_vector_index
            && vcfg.search_mode == config::VectorSearchMode::Ivf
            && effective_router == config::IvfRouter::CentroidGraph
            && resolved_fanout > 0
        {
            tracing::debug!(
                target: "infino::gfc",
                stamped_fanout = ?stamped_fanout,
                config_fanout = vcfg.global_fine_fanout,
                resolved_fanout,
                k,
                "gfc fanout resolved (centroid_graph)"
            );
            return self
                .global_fine_fanout(
                    &superfiles,
                    column,
                    vector_config.metric,
                    query,
                    k,
                    &options,
                    resolved_fanout,
                )
                .await;
        }
        // Borrow routing — do not clone the VectorCell centroid grid just to
        // read Copy `CellRoutingParams` (that clone used to drop the transposed
        // SIMD cache and force a per-query scalar transpose rebuild).
        let hidden_routing = manifest.vector_cell_routing();
        // Rerank law: the measured global survivor budget replaces the
        // `k x rerank_mult` DEFAULT on the unfiltered hidden path —
        // expressed as the equivalent multiplier so the divided cold
        // budget and the global shortlist cap both inherit it through
        // `resolve`. A caller-set `rerank_mult` wins over the law, exactly
        // as a caller-set `nprobe` wins over the width law. MUST live at
        // fn scope: an earlier form rebound `options` inside the admit
        // arm, where the shadow died at the arm's brace — the phase-C
        // budget then resolved the ORIGINAL options and the served
        // default silently reverted to the constant (measured as
        // default == rm=256 on a law-stamped table).
        let law_rerank = rerank_mult_from_law(
            hidden_vector_index,
            filtered,
            options.rerank_mult(),
            hidden_routing.as_ref(),
            k,
        );
        // Whether the rerank budget below is the LAW's (scalable with the
        // served width, #515) or an explicit caller value (exact request,
        // never scaled).
        let law_rerank_served = law_rerank.is_some();
        let options = match law_rerank {
            Some(mult) => options.with_rerank_mult(mult),
            None => options,
        };
        // The user-table path owns its coarse default (16 cells) for the
        // untagged fallback sweep. The filtered UNDRAINED-tail fan keeps
        // the default user-table search shape (fine-first p=1 + near-tie
        // slack) with the allow-set pushed down — latency parity with
        // unfiltered by design; drained rows route through the hidden
        // cell index (see `route_filtered_vector_hits_async`). Explicit
        // caller overrides keep the resolved value; hidden routing merges
        // its persisted CellRoutingParams with the filtered floor below.
        let nprobe = if !hidden_vector_index && !filtered && options.nprobe.is_none() {
            USER_COARSE_CELLS
        } else {
            resolved_nprobe
        };

        // ---- Global cross-superfile cluster selection.
        //
        // Each kept superfile's manifest summary carries its per-cluster
        // fp32 centroids. Rank every (superfile, cluster) with [`distance`]
        // on the resident centroid slices (zero-copy, no dequant), then
        // probe only the globally-closest clusters.
        // The column's own metric, never a default: the up-front check above
        // resolved it. `rot_seed` feeds the 1-bit admit prefilter (same
        // rotation as the column's row codes).
        let (metric, rot_seed) = (vector_config.metric, vector_config.rot_seed);

        let grid = manifest
            .global_vector_index()
            .filter(|g| g.column == column)
            // Route on the same grid commit packing stamped cell tags from:
            // the finer user grid when trained, else the drain grid. (Hidden
            // manifests carry no `global_vector_index` and take the
            // `VectorCell` branch below.)
            .map(|g| g.user_grid())
            .filter(|grid| grid.n_cent > 0 && grid.dim as usize == query.len())
            .or_else(|| {
                manifest
                    .vector_cell_clusters(column)
                    .filter(|clusters| clusters.n_cent > 0 && clusters.dim as usize == query.len())
            });
        // Admit: rank the coarse grid, score every fine IVF centroid in
        // eligible summaries, then fine/grid cell selection + per-fragment
        // gate. Phase timers (INFINO_TRACE_VECTOR_WARM_PHASES): admit covers
        // that work; fanout_wall is probe+rerank+remap wall.
        let admit_t0 = io_counters::phase_start();
        // The admit stage: which cells and superfiles the query will probe.
        // Made here and ended once `units` is known, so it times the whole
        // stage. The stage awaits in between, and a guard held across an
        // await would mis-parent other tasks' spans, so rather than being
        // entered it instruments those awaits; their spans nest under it.
        let phases = self.phase_spans();
        let route_span = trace::phase(phases, || {
            detail_span!(
                "vector.route",
                superfiles = superfiles.len(),
                units = tracing::field::Empty,
            )
        });
        // The grid/centroid ranking is the admit stage's kernel section —
        // pure CPU over manifest summaries on this thread.
        let ranked_cells_scored: Option<Vec<(u32, f32)>> =
            op_stats::timed_kernel(&self.op_stats, || {
                grid.map(|grid| grid.rank_cells(metric, query))
            });
        let ranked_cells: Option<Vec<u32>> = ranked_cells_scored
            .as_ref()
            .map(|cells| cells.iter().map(|(cell, _)| *cell).collect());

        // Cell cutoff shared by the hidden and user branches: probe the
        // `nprobe_min` nearest cells under GRID ranking, widening toward
        // `nprobe_max` while a cell's score stays within the slack threshold
        // of the nearest cell.
        let grid_cell_cutoff = |ranked: &[(u32, f32)], routing: &CellRoutingParams| -> usize {
            if ranked.is_empty() {
                return 0;
            }
            let mut cutoff = routing.nprobe_min.max(1).min(ranked.len());
            let max_cells = routing.nprobe_max.max(routing.nprobe_min).min(ranked.len());
            // Same window definition replica closure uses at drain time
            // (`relative_score_window`), so probing and replication agree
            // on what counts as a near-tie.
            let threshold = relative_score_window(ranked[0].1, routing.slack);
            while cutoff < max_cells && ranked[cutoff].1 <= threshold {
                cutoff += 1;
            }
            cutoff
        };
        let birth_versions: Vec<u64> = superfiles.iter().map(|e| e.birth_version).collect();
        let gated_target = (k as f64
            * f64::from(config::global().vector.drain_replica_target_factor.max(1.0)))
        .ceil() as u64;
        let allow_ref = allow.as_ref();
        // Cells retired by an in-place split are excluded from routing so
        // their dead on-disk blocks are never selected or fetched.
        let empty_superseded = BTreeMap::new();
        let superseded = manifest.get_superseded_cells().unwrap_or(&empty_superseded);
        // A pass over every superfile's per-cell summaries — the routing
        // input, and pure CPU this query asked for.
        let Some(column_id) = manifest.field_id(column) else {
            return Ok(Vec::new());
        };
        let (postings_by_cell, any_tagged) = op_stats::timed_kernel(&self.op_stats, || {
            postings_by_cell_from_summaries(&superfiles, column_id, allow_ref, superseded)
        });
        // Filtered search on the hidden index, with no caller `nprobe`:
        // the live cells of the superfiles holding matches, and their
        // matching rows.
        let allowed = match allow_ref {
            Some(allow) if hidden_vector_index && options.nprobe.is_none() => {
                op_stats::timed_kernel(&self.op_stats, || {
                    allowed_cells(&superfiles, column_id, allow, superseded)
                })
            }
            _ => None,
        };
        // Empty when every match sits in an untagged cell: route as usual.
        let matching_by_cell = allowed
            .as_deref()
            .map(matching_rows_by_cell)
            .filter(|m| !m.is_empty());
        // The k nearest matching rows sit as far out as the `k_route`
        // nearest rows, so the width and depth laws are read at `k_route`.
        let k_route = match (&matching_by_cell, k_route) {
            (Some(_), Some(k_route)) => k_route,
            (Some(matching), None) => op_stats::timed_kernel(&self.op_stats, || {
                filtered_route_k(&superfiles, column_id, superseded, matching, k)
            }),
            (None, _) => k,
        };
        // When the cells holding matching rows are no bigger a read than
        // the routed search, probe every cluster of those cells instead of
        // the cells near the query.
        let matching_cells = match (allow_ref, allowed.as_deref()) {
            (Some(allow), Some(cells)) => op_stats::timed_kernel(&self.op_stats, || {
                let routed_rows = match stamped_law_width(hidden_routing, k_route) {
                    Some(width) => law_read_rows(&postings_by_cell, width),
                    None => wave_read_rows(
                        &superfiles,
                        column_id,
                        allow,
                        superseded,
                        hidden_routing.map_or(FILTERED_HIDDEN_FINE_NPROBE, |r| {
                            filtered_fine_floor(r, k_route)
                        }),
                    ),
                };
                matching_cell_clusters(
                    cells,
                    routed_rows.saturating_mul(MATCHING_CELLS_READ_FACTOR),
                )
            }),
            _ => None,
        };

        let mut gated = Vec::new();
        let mut scored = Vec::new();
        // Width the sweep was pinned to (caller nprobe or the width law);
        // `None` on the fine-first default and legacy paths.
        let mut sweep_width: Option<usize> = None;
        // Assigned in both admit arms; used below for the posting-aware
        // budget expand (keep scoring until we cover ≥ k postings).
        let candidate_counts: HashMap<(usize, u32), u64>;
        // (#515) Served cells over stamped width, set by the law-served
        // union arm when the serve window extends past the stamp; scales
        // the pooled rerank budget below so the pool grows with the cells
        // the evidence actually serves. (1, 1) everywhere else — decisive
        // geometry, explicit caller values, filtered search.
        let mut served_cells_over_width: (usize, usize) = (1, 1);
        if matching_cells.is_some() {
            // These clusters go straight to the fan-out units below.
            candidate_counts = HashMap::new();
        } else if let (Some(ranked_scored), true) = (&ranked_cells_scored, any_tagged) {
            // Base routing shape first (per branch), then one shared caller
            // override on top.
            let mut cell_routing = if hidden_vector_index {
                let base = hidden_routing.ok_or_else(|| {
                    QueryError::Internal("hidden manifest missing cell routing".into())
                })?;
                if filtered {
                    // Allow-set queries widen to the filtered floor and
                    // probe DEEPER fine runs per cell — the matching
                    // neighbors sit past the unfiltered top runs; the
                    // manifest's persisted routing still wins if broader.
                    CellRoutingParams {
                        nprobe_min: base.nprobe_min.max(FILTERED_HIDDEN_CELL_NPROBE),
                        nprobe_max: base.nprobe_max.max(FILTERED_HIDDEN_CELL_NPROBE),
                        fine_nprobe: filtered_fine_floor(base, k_route),
                        ..base
                    }
                } else {
                    base
                }
            } else if filtered {
                // Filtered UNDRAINED-tail fan: cell routing follows the QUERY,
                // but a sparse predicate's matches sit wherever they sit — so
                // widen the [`FILTERED_USER_CELL_NPROBE`] floor by the filter's
                // inverse selectivity (same capped math as the superfile tier's
                // `selectivity_mult_from_counts`). Dense filters keep the floor.
                // Count over THIS fan's superfiles only: the allow map still
                // carries drained superfiles' entries, and mixing their
                // matches into `allowed` overstates selectivity for the tail.
                let allowed: u64 = allow
                    .as_ref()
                    .map(|m| {
                        superfiles
                            .iter()
                            .filter_map(|e| m.get(&e.uri))
                            .map(|bm| bm.len())
                            .sum()
                    })
                    .unwrap_or(0);
                let population: u64 = superfiles.iter().map(|e| e.n_docs).sum();
                let mult = selectivity_mult_from_counts(allowed, population);
                if mult == EMPTY_FILTER_SELECTIVITY_MULT {
                    // No tail row matches the filter: nothing to probe.
                    return Ok(Vec::new());
                }
                let width = FILTERED_USER_CELL_NPROBE.saturating_mul(mult);
                CellRoutingParams {
                    nprobe_min: width,
                    nprobe_max: width,
                    ..CellRoutingParams::default()
                }
            } else {
                // UNDRAINED tail: rows committed since the last drain, or a
                // table never drained at all. Once a drain has stamped this
                // table's width law, the delta rows are the SAME
                // distribution the law measured — cells are assigned
                // against the same grid — so the tail INHERITS the stamped
                // width for this `k` rather than reading at a blanket
                // default: a table stamped 1..1 reads its delta at one cell
                // (the blanket cap read it at 8 — 12 user GETs on the
                // synthetic post-delta bench for zero recall), and a
                // diffuse table serves its delta at the width its own
                // geometry measured. Only a table with NO stamp yet falls
                // back to the blanket cap, and only on cosine — see
                // [`UNDRAINED_CELL_NPROBE_MAX`] and
                // [`undrained_nprobe_max`] for both measurements.
                let stamped_width = self.vector_index_table().and_then(|vit| {
                    vit.pinned_reader_with(self.op_stats.clone())
                        .manifest()
                        .vector_cell_routing()
                        .and_then(|routing| routing.width_for_k_at(k))
                });
                CellRoutingParams {
                    nprobe_max: undrained_nprobe_max(stamped_width, metric),
                    ..CellRoutingParams::default()
                }
            };
            // Per-table probe-width law: when the drain calibrated one and
            // the caller passed nothing, the law's width for this `k` acts
            // exactly like an explicit caller `nprobe` — same pin, same
            // per-fragment gating downstream. How far the true top-k
            // spreads over cells is a property of the corpus (synthetic
            // clustered data calibrates to 1 cell at k=10; Cohere-1M/768d
            // measured ~30 of 256 cells at k=100), so the default width
            // must be per-table and per-k, never a constant. A law width
            // of 1 resolves to `None` and keeps the fine-first p=1 path
            // byte-for-byte.
            // Fine-depth law: a measured floor on runs-per-probed-cell for
            // the unfiltered hidden path. Applied to the BASE routing before
            // any pin — pin arms then lift depth to MAX on top, so the law
            // only matters where no pin engages (the width<=1 default path,
            // exactly where a flat config floor was measured scale-fragile:
            // 10M post-drain 0.982 at floor 4 vs 0.996 at 8, identical
            // latency).
            // The stamped fine-depth law applies to FILTERED queries too.
            // It is consumed as a floor (`max`), so it can only deepen a
            // read, never narrow one — and an allow-set needs at least the
            // unfiltered depth, not less: only a fraction of what a cell
            // yields is eligible, so the matching neighbours sit deeper in
            // the fine ranking than the unfiltered top-k ever has to reach.
            // Filtered was pinned to the fixed FILTERED_HIDDEN_FINE_NPROBE
            // floor while the drain's own measurement sat unused, which is
            // the shape of the loss on real corpora (measured post-drain on
            // Cohere: 0.793 at 200K falling to 0.630 at 9.4M as cells grow,
            // against 0.997 unfiltered on the same table).
            if hidden_vector_index
                && let Some(fine) = hidden_routing.and_then(|r| r.fine_for_k_at(k_route))
            {
                cell_routing.fine_nprobe = cell_routing.fine_nprobe.max(fine);
            }
            // The stamped width law serves FILTERED queries too. Sweeping
            // every cell (`FILTERED_HIDDEN_CELL_NPROBE`) was a fallback for
            // not consulting it: wide-and-shallow costs more reads than the
            // law's cell set AND misses, because an allow-set's eligible
            // neighbours sit deeper in the fine ranking rather than in
            // farther cells. With the fine-depth law above now applying,
            // filtered reads the law's cell set at whole-cell depth. It
            // stops there: the near-tie serve window below is gated on
            // `law_default`, which keeps its `!filtered` condition, so no
            // extension cells are added for filtered.
            let law_width: Option<usize> = if hidden_vector_index && options.nprobe.is_none() {
                stamped_law_width(hidden_routing, k_route)
            } else {
                None
            };
            // Depth the DEFAULT (unpinned) path would read per cell — the
            // stamped fine-depth law over the routing base. Captured before
            // the pin lifts `fine_nprobe` to MAX: #515 serve-window
            // extension cells are gated at this bounded depth, not the
            // pin's whole-cell depth.
            let prepin_fine_depth = cell_routing.fine_nprobe;
            let populated_cells = postings_by_cell.len().max(1);
            sweep_width = apply_width_pin(
                &mut cell_routing,
                options.nprobe.map(|n| n.max(1)),
                law_width,
                filtered,
                populated_cells,
            );
            tracing::debug!(
                k,
                ?law_width,
                nprobe_min = cell_routing.nprobe_min,
                nprobe_max = cell_routing.nprobe_max,
                fine_nprobe = cell_routing.fine_nprobe,
                prepin_fine_depth,
                "vector width pin resolved"
            );
            // Per-cell fine probe = max(floor, floor(pct × cell fine-cluster
            // count)), so depth scales with cell size. Filtered queries keep
            // their own fixed fine floor (pct = 0); the proportional depth
            // applies to the unfiltered default path. The floor comes from
            // routing (config-defaulted, or the hidden manifest's stamp); the
            // fraction is `vector.fine_nprobe_pct` (0.0 ⇒ off ⇒ fixed floor),
            // set via config.yaml / ./infino.yaml — no env var, no rebuild.
            let fine_nprobe_pct = if filtered {
                0.0
            } else {
                config::global().vector.fine_nprobe_pct
            };
            // #515 near-tie serve window, config-defaulted like the
            // fraction above (config.yaml / ./infino.yaml — no env var,
            // no rebuild); see the serve-window doc at the top of the
            // file for why this is a config default and not a drain
            // stamp.
            let serve_near_tie_slack = config::global().vector.serve_near_tie_slack;
            // Rows per cell the cutoff counts: matching rows when routing by
            // matches (cells without one are dropped), else all rows.
            let cell_counts = matching_by_cell.as_ref().unwrap_or(&postings_by_cell);
            let ranked_for_beam: Vec<(u32, f32)> = ranked_scored
                .iter()
                .filter(|(cell, _)| cell_counts.contains_key(cell))
                .copied()
                .collect();
            if ranked_for_beam.is_empty() {
                return Err(QueryError::Internal(
                    "vector candidates name no cell present in the grid — \
                     malformed cell tags"
                        .into(),
                ));
            }
            let cutoff = grid_cell_cutoff(&ranked_for_beam, &cell_routing);
            // Default routing only: a top-k request with no caller `nprobe`
            // must probe enough cells to actually hold `k` rows. The slack
            // window above stops at the nearest near-tie cluster, so a query
            // blended between two clusters selects one undersized cell and
            // returns fewer than `k`; widen along the grid ranking until the
            // probed cells cover `k`. No-op once the nearest cell(s) already
            // hold `k`. An explicit caller `nprobe` is a deliberate width
            // constraint and is left untouched even when it under-fills `k`.
            let cutoff = if options.nprobe.is_none() {
                cover_k_cell_cutoff(cutoff, &ranked_for_beam, cell_counts, k)
            } else {
                cutoff
            };
            // 1-bit prefilter for the exact fine scan: the grid's cutoff
            // picks are must-include so every cell the beam can select has
            // exact candidate scores (near-tie checks included). Filtered
            // queries use the same prefilter — same code, same budgets;
            // the allow-set only decides which rows may take shortlist
            // slots inside the probed runs.
            let admit_q = RabitqAdmitQuery::new(query.len(), rot_seed, query);
            let must_include: Vec<u32> = ranked_for_beam[..cutoff]
                .iter()
                .map(|(cell, _)| *cell)
                .collect();
            // Round 0: the pre-#515 write-window slice plus the grid's
            // must-include picks, exactly scored.
            let mut admit_ranking = op_stats::timed_kernel(&self.op_stats, || {
                estimate_admit_ranking(
                    &superfiles,
                    column,
                    manifest.field_id(column),
                    query.len(),
                    metric,
                    &admit_q,
                    allow_ref,
                    superseded,
                )
            })?;
            // Cells without a matching row take no admit slot.
            if let Some(matching) = &matching_by_cell {
                admit_ranking.retain(|(cell, _)| matching.contains_key(cell));
            }
            // Round-0 exact-score shortlist: anchor to the stamped
            // (target-aware) width when the law is serving; the fixed
            // fraction/floor is the legacy fallback for unstamped tables.
            let round0_window =
                law_width.unwrap_or_else(|| admit_shortlist_window(admit_ranking.len()));
            let mut admitted: HashSet<u32> = admit_ranking
                .iter()
                .take(round0_window)
                .map(|(cell, _)| *cell)
                .collect();
            admitted.extend(must_include.iter().copied());
            let (candidates, deferred) = op_stats::timed_kernel(&self.op_stats, || {
                score_fine_candidates(
                    &superfiles,
                    column,
                    manifest.field_id(column),
                    query,
                    metric,
                    Some(&admitted),
                    true,
                    allow_ref,
                    superseded,
                )
            })?;
            let mut candidates = candidates;
            if !deferred.is_empty() {
                self.rescore_deferred_cells(
                    &superfiles,
                    column,
                    query,
                    metric,
                    &mut candidates,
                    deferred,
                )
                .instrument(route_span.clone())
                .await?;
            }
            // #515 self-measured admit loop, law-served default path only
            // (explicit caller `nprobe` is an exact request; filtered
            // search keeps its own floors; width-1 stamps take fine-first
            // where estimates cliff and the loop would admit nothing).
            // Each round measures the estimate-to-exact residual from the
            // cells already exactly scored and admits the cells whose
            // estimates could plausibly land inside the serve window;
            // admission is evidence-bounded, no query-side fraction.
            let law_default = !filtered && options.nprobe.is_none() && law_width.is_some();
            // Cap the #515 extension at a target-aware multiple of the stamped
            // width, so a loose near-tie window cannot balloon the served cell
            // count far past what the width targets (`mult=1` => width-only).
            // Floor the cap at the grid cover-k picks so a large `must_include`
            // (a coarse blended query) never counts against — and starve — the
            // near-tie extension budget.
            let admit_cap = law_width
                .map(|w| {
                    w.saturating_mul(config::global().vector.admit_extension_mult)
                        .max(w)
                        .max(must_include.len())
                })
                .unwrap_or(usize::MAX);
            if law_default {
                loop {
                    if admitted.len() >= admit_cap {
                        break;
                    }
                    let fine_ranked_now = op_stats::timed_kernel(&self.op_stats, || {
                        cells_ranked_by_fine_score(&candidates)
                    });
                    let Some(&(_, best_exact)) = fine_ranked_now.first() else {
                        break;
                    };
                    let serve_threshold = relative_score_window(best_exact, serve_near_tie_slack);
                    let exact_best_by_cell: HashMap<u32, f32> =
                        fine_ranked_now.into_iter().collect();
                    let mut round = admit_extension_round(
                        &admit_ranking,
                        &admitted,
                        &exact_best_by_cell,
                        serve_threshold,
                    );
                    if round.is_empty() {
                        break;
                    }
                    // Bound this round to the target-aware cap: a single round
                    // can qualify many cells at once, so keep only the best
                    // (admit_ranking is best-first) up to the cap.
                    round.truncate(admit_cap.saturating_sub(admitted.len()));
                    if round.is_empty() {
                        break;
                    }
                    let delta: HashSet<u32> = round.into_iter().collect();
                    admitted.extend(delta.iter().copied());
                    let (delta_candidates, delta_deferred) =
                        op_stats::timed_kernel(&self.op_stats, || {
                            score_fine_candidates(
                                &superfiles,
                                column,
                                manifest.field_id(column),
                                query,
                                metric,
                                Some(&delta),
                                false,
                                allow_ref,
                                superseded,
                            )
                        })?;
                    let mut delta_candidates = delta_candidates;
                    if !delta_deferred.is_empty() {
                        self.rescore_deferred_cells(
                            &superfiles,
                            column,
                            query,
                            metric,
                            &mut delta_candidates,
                            delta_deferred,
                        )
                        .instrument(route_span.clone())
                        .await?;
                    }
                    candidates.extend(delta_candidates);
                }
            }
            #[cfg(feature = "test-helpers")]
            admit_trace::record_admit(admitted.iter().copied().collect());
            candidate_counts = candidates
                .iter()
                .map(|(si, cluster, _, _, count)| ((*si, *cluster), *count))
                .collect();
            let ranked = ranked_cells
                .as_ref()
                .expect("ranked cell ids exist with scored ranking");
            if hidden_vector_index {
                let fine_ranked = op_stats::timed_kernel(&self.op_stats, || {
                    cells_ranked_by_fine_score(&candidates)
                });
                #[cfg(feature = "test-helpers")]
                admit_trace::record_fine(fine_ranked.clone());
                // Default path: fine-first p=1, the same selection the user
                // (pre-drain) branch ships. Filtered search and explicit
                // caller nprobe keep the wider grid/fine union.
                let default_p1 = !filtered && options.nprobe.is_none() && cutoff == 1;
                let (selected_cells_ordered, extension_cells): (Vec<u32>, HashSet<u32>) =
                    if default_p1 {
                        (
                            fine_first_cell_selection(
                                &fine_ranked,
                                ranked_for_beam.first().map(|(cell, _)| *cell),
                            ),
                            HashSet::new(),
                        )
                    } else if law_default {
                        // #515 law arm: the stamped width is a SERVED floor
                        // (the law contract); the serve window follows the
                        // exact-fine ranking beyond it while the query's own
                        // scores stay near-tied — flat-scored queries widen
                        // themselves, cliff-scored queries serve exactly the
                        // law width, byte-identical to before. Extension
                        // cells read at the bounded pre-pin fine depth.
                        let grid_cells: Vec<u32> = ranked_for_beam[..cutoff]
                            .iter()
                            .map(|(cell, _)| *cell)
                            .collect();
                        match fine_ranked
                            .first()
                            .map(|(_, score)| relative_score_window(*score, serve_near_tie_slack))
                        {
                            Some(threshold) => law_floor_serve_selection(
                                &fine_ranked,
                                &grid_cells,
                                cutoff.max(UNION_FINE_PICKS_MIN),
                                threshold,
                            ),
                            None => (grid_cells, HashSet::new()),
                        }
                    } else {
                        // Explicit caller `nprobe` / filtered search: the
                        // exact-request grid/fine union, pre-#515 shape —
                        // no serve window, no extension.
                        let grid_cells: Vec<u32> = ranked_for_beam[..cutoff]
                            .iter()
                            .map(|(cell, _)| *cell)
                            .collect();
                        let fine_cells: Vec<u32> = fine_ranked
                            .iter()
                            .take(cutoff.max(UNION_FINE_PICKS_MIN))
                            .map(|(cell, _)| *cell)
                            .collect();
                        (
                            union_cell_selection(&grid_cells, &fine_cells),
                            HashSet::new(),
                        )
                    };
                if law_default {
                    served_cells_over_width = (
                        selected_cells_ordered.len().max(1),
                        sweep_width.unwrap_or(1).max(1),
                    );
                }
                let selected_cells: HashSet<u32> = selected_cells_ordered.iter().copied().collect();
                // Wave-pooled depth is the p=1 read-volume model: keep runs
                // per drain wave so reads track wave count, not probed-cell
                // count — which also means widening the cell sweep alone
                // cannot deepen the read (measured flat 0.443 recall@100
                // from nprobe=4 through 256 on Cohere-1M). An explicit
                // caller `nprobe` — or the calibrated width law standing in
                // for one — is a request to actually read N cells, so gate
                // per (cell, fragment) exactly like the pre-drain user path:
                // depth follows width, read amplification is what was asked
                // for (explicitly by the caller, or measured as necessary
                // by the drain's calibration).
                let generation_of = if sweep_width.is_some() {
                    None
                } else {
                    Some(birth_versions.as_slice())
                };
                gated = gate_fine_candidates_by_fragment(
                    candidates,
                    &selected_cells,
                    &selected_cells_ordered,
                    cell_routing.fine_nprobe,
                    fine_nprobe_pct,
                    gated_target,
                    &candidate_counts,
                    &mut scored,
                    generation_of,
                    (!extension_cells.is_empty()).then_some((&extension_cells, prepin_fine_depth)),
                );
            } else {
                // Fine-first p=1 over all scored fines. Explicit nprobe /
                // filtered search keep the grid/fine union.
                let fine_ranked = op_stats::timed_kernel(&self.op_stats, || {
                    cells_ranked_by_fine_score(&candidates)
                });
                let default_p1 = !filtered && options.nprobe.is_none() && cutoff == 1;
                let mut selected_cells: Vec<u32> = if default_p1 && !fine_ranked.is_empty() {
                    fine_first_cell_selection(&fine_ranked, ranked.first().copied())
                } else {
                    let grid_cells: Vec<u32> = ranked[..cutoff].to_vec();
                    let fine_cells: Vec<u32> = fine_ranked
                        .iter()
                        .take(cutoff)
                        .map(|(cell, _)| *cell)
                        .collect();
                    union_cell_selection(&grid_cells, &fine_cells)
                };
                let mut covered: u64 = selected_cells
                    .iter()
                    .map(|cell| postings_by_cell.get(cell).copied().unwrap_or(0))
                    .sum();
                for cell in ranked.iter().copied() {
                    if covered >= gated_target {
                        break;
                    }
                    if selected_cells.contains(&cell) {
                        continue;
                    }
                    covered += postings_by_cell.get(&cell).copied().unwrap_or(0);
                    selected_cells.push(cell);
                }
                let selected: HashSet<u32> = selected_cells.iter().copied().collect();
                gated = gate_fine_candidates_by_fragment(
                    candidates,
                    &selected,
                    &selected_cells,
                    USER_FINE_RUNS_PER_FRAGMENT,
                    0.0, // keep_pct: floor-only on the pre-drain user path
                    gated_target,
                    &candidate_counts,
                    &mut scored,
                    None,
                    None,
                );
            }
        } else {
            // No grid, or untagged summaries: score every fine centroid
            // (legacy flat path, no prefilter). Stripped summaries defer to
            // the exact rescore — untagged legacy tables have no per-cell
            // gating to absorb estimate noise.
            let (candidates, deferred) = op_stats::timed_kernel(&self.op_stats, || {
                score_fine_candidates(
                    &superfiles,
                    column,
                    manifest.field_id(column),
                    query,
                    metric,
                    None,
                    true,
                    allow_ref,
                    superseded,
                )
            })?;
            let mut candidates = candidates;
            if !deferred.is_empty() {
                self.rescore_deferred_cells(
                    &superfiles,
                    column,
                    query,
                    metric,
                    &mut candidates,
                    deferred,
                )
                .instrument(route_span.clone())
                .await?;
            }
            candidate_counts = candidates
                .iter()
                .map(|(si, cluster, _, _, count)| ((*si, *cluster), *count))
                .collect();
            scored = candidates
                .into_iter()
                .map(|(si, cluster, score, _, _)| (si, cluster, score))
                .collect();
        }

        // Every hidden-index search globally ranks fine centroids within the
        // selected cells. Filtering changes only which rows survive each
        // probe. User and undrained paths keep the closest
        // `USER_FINE_RUNS_PER_FRAGMENT` fine runs per immutable fragment
        // inside each selected coarse cell (posting-refilled toward the
        // gated target when the kept runs are too small to fill top-k).
        // Untagged legacy candidates still use the global fallback budget.
        let n_eligible = {
            let mut segs: Vec<usize> = scored
                .iter()
                .chain(gated.iter())
                .map(|&(si, _, _)| si)
                .collect();
            segs.sort_unstable();
            segs.dedup();
            segs.len()
        };
        // User/pre-drain keeps its existing nprobe × eligible-superfiles
        // budget. Hidden coverage and fine depth were already applied from the
        // persisted CellRoutingParams above.
        let scaled_budget = nprobe.saturating_mul(n_eligible.max(1)).max(nprobe);
        let default_budget = if hidden_vector_index {
            hidden_routing
                .expect("hidden manifest carries routing")
                .fine_nprobe
                .max(1)
        } else {
            scaled_budget
        };
        let budget = if hidden_vector_index {
            default_budget
        } else {
            config::global()
                .vector
                .inner_budget
                .map(|value| value.max(1))
                .unwrap_or(default_budget)
        };
        let cluster_count = |&(si, cluster, _): &(usize, u32, f32)| -> u64 {
            candidate_counts.get(&(si, cluster)).copied().unwrap_or(0)
        };
        let gated_postings: u64 = gated.iter().map(cluster_count).sum();
        if scored.len() > budget {
            // Break score ties by the centroid's `(superfile, cluster)` — a
            // unique total order — so the selected set is deterministic. With
            // an unstable partition on score alone, equidistant centroids
            // (common when vectors share a direction) land in the kept set
            // arbitrarily, so the fanned-out clusters, and thus the result
            // set, would vary run to run. Tie order among equal scores is
            // irrelevant to recall.
            scored.sort_unstable_by(|a, b| {
                a.2.partial_cmp(&b.2)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
            });
            let mut kept = budget;
            let mut postings =
                gated_postings + scored[..kept].iter().map(cluster_count).sum::<u64>();
            while kept < scored.len() && postings < k as u64 {
                postings += cluster_count(&scored[kept]);
                kept += 1;
            }
            scored.truncate(kept);
        }
        let mut per_seg: HashMap<usize, Vec<u32>> = HashMap::new();
        for (si, c, _) in scored.into_iter().chain(gated) {
            per_seg.entry(si).or_default().push(c);
        }
        for (si, c) in matching_cells.unwrap_or_default() {
            per_seg.entry(si).or_default().push(c);
        }

        // Build fan-out units: selected superfiles probe their chosen
        // clusters; superfiles with centroids but no globally-selected
        // cluster are skipped (the cross-superfile win). For filtered
        // search each unit also carries its per-superfile allow-set (a
        // superfile reaching here is guaranteed present in `allow` —
        // empties were dropped above).
        //
        // Look the allow-set up only for a superfile that is actually
        // selected (scored a kept cluster) — a superfile that survived
        // vector pruning but whose predicate matched no row is absent from
        // `allow`, and must never be probed. Resolving the bitmap eagerly
        // for every entry would `expect`-panic on exactly those
        // filtered-out superfiles; gating it behind the selection guard
        // keeps the lookup on the path where presence is invariant.
        let mut units: Vec<(
            Arc<SuperfileEntry>,
            (usize, Vec<u32>, Option<Arc<RoaringBitmap>>),
        )> = Vec::new();
        for (si, entry) in superfiles.iter().enumerate() {
            let Some(ids) = per_seg.remove(&si) else {
                continue;
            };
            let bitmap = match allow.as_ref() {
                Some(m) => match m.get(&entry.uri) {
                    Some(bm) => Some(Arc::clone(bm)),
                    None => continue,
                },
                None => None,
            };
            units.push((Arc::clone(entry), (si, ids, bitmap)));
        }
        if units.is_empty() {
            if let Some(t0) = admit_t0 {
                io_counters::phase_record("vec.admit", t0.elapsed().as_micros() as u64);
            }
            return Ok(Vec::new());
        }
        if let Some(t0) = admit_t0 {
            io_counters::phase_record("vec.admit", t0.elapsed().as_micros() as u64);
        }
        route_span.record("units", units.len());
        trace::end(route_span);

        // Fan out through the shared [`query::dispatch::fanout`] (also
        // used by FTS), but in waves capped by the configured reader
        // pool width. A cold vector kernel can hold large selected-cluster
        // `[codes][doc_ids]` prefix blocks while it builds its shortlist;
        // capping the number of concurrent superfiles keeps that transient
        // memory bounded by instance configuration instead of table size.
        // Skipped superfiles issue zero GETs.
        // Per-sweep rerank budget. The `k x rerank_mult` shortlist cap was
        // sized for the fine-first p=1 read: applied per probed cell it
        // exceeds any cell's row count, so at width every row of every
        // probed cell "survives" the 1-bit prune and the survivor-only
        // rerank fetch degenerates into fetching whole cells (measured:
        // ~6.5 MB x 54 cells per query at w=54). Divide the cap across the
        // sweep so the TOTAL survivor budget stays ~k x rerank_mult —
        // measured sufficient at that total: 0.9957 recall@100 on
        // Cohere-1M with ~25.6K survivors.
        // On the hidden width sweep the divide is superseded by GLOBAL
        // shortlist selection: warm cells scan at the undivided cap and the
        // supertable keeps the best `k x rerank_mult` estimates across the
        // whole sweep — exact, no even-split heuristic (measured 0.9937
        // undivided vs 0.9914 divided recall@100 on Cohere-1M). Cold cells
        // still rerank inside their own probe under the divided budget:
        // deferring them would hold their fetched blocks and their budget
        // reservation across the entire fan-out.
        let global_shortlist_width = if hidden_vector_index {
            sweep_width.filter(|w| *w > 1)
        } else {
            None
        };
        // The PLAN's rerank multiplier — post-law, pre-width-divide. The
        // canonical rerank-row pricing and phase C's selection cap both
        // read this value; the divided cold budget below is an execution
        // detail that must never leak into the priced count.
        let (_, plan_rerank_mult) = options.resolve(filtered);
        let mut cold_rerank_mult = 0;
        let options = match sweep_width {
            // (#537) An explicit caller nprobe keeps the FULL per-cell
            // budget — the divide below is for the law arm only. Divided,
            // per-cell retention shrinks as the caller widens, and the
            // 1-bit in-cell ranking is too weak to hold the true
            // neighbors in a thin cut: on the 10M dense grid (~2.8K-row
            // cells) measured recall tracks the divided depth down its
            // ladder — whole-cell at w<=4 serves 0.993, w=16 (~6% of
            // each cell) serves 0.85, all-cells (20 rows/cell) serves
            // 0.51 — monotone in DEPTH, inverted in width. Undivided,
            // widening adds cells at constant depth, so the sweep is
            // monotone and read cost is linear in the width the caller
            // asked for: explicit nprobe is a diagnostic surface, and
            // "probe everything" honestly costs a scan.
            Some(w) if w > 1 && options.nprobe.is_some() => {
                if global_shortlist_width.is_some() {
                    let (_, rerank_mult) = options.resolve(filtered);
                    cold_rerank_mult = rerank_mult;
                }
                options
            }
            // Law arm: the stamped budget is calibrated as a TOTAL at the
            // stamped width, so it divides across the sweep.
            Some(w) if w > 1 => {
                let (_, rerank_mult) = options.resolve(filtered);
                let divided = rerank_mult
                    .saturating_mul(WIDTH_BUDGET_OVERSAMPLE)
                    .div_ceil(w)
                    .max(1);
                if global_shortlist_width.is_some() {
                    cold_rerank_mult = divided;
                    options
                } else {
                    options.with_rerank_mult(divided)
                }
            }
            _ => options,
        };
        let column_field_id = manifest.field_id(column);
        let column_arc = Arc::new(column.to_owned());
        let query_arc = Arc::new(query.to_vec());
        let column_arc2 = Arc::clone(&column_arc);
        let query_arc2 = Arc::clone(&query_arc);
        let op_stats_scan = self.op_stats.clone();
        let reader_pool = Arc::clone(&manifest.options.reader_pool);
        // Per-connection memory budget: gates each superfile's cold cluster-block fetch.
        let budget = Some(Arc::clone(&manifest.options.connection_memory_budget));
        // Phase C's reranks reserve from the same budget.
        let rerank_budget = budget.clone();
        let storage = manifest.options.storage.as_ref().map(Arc::clone);

        // `fanout_with`, not a plain post-rank filter: the body resolves each
        // superfile's tombstone bitmap *before* its kernel and pushes it down
        // as a deny set wherever IVF locals address Parquet rows (post-rank
        // filtering underflows the top-k). MultiCell user files are the
        // exception — their locals include boundary stubs, so deletes are
        // dropped after ranking by identity instead. The hidden path skips
        // sidecars entirely: its deletes ride inline in the hidden manifest
        // and are applied after remapping to user `_id`s.
        // Warm-cell estimate survivors from every scanned unit, pooled for
        // the global selection: (unit index, rot seed, candidates).
        let scan_pool: Arc<Mutex<Vec<(usize, u64, usize, Vec<ScanCandidate>)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let scan_pool_body = Arc::clone(&scan_pool);
        // Widest replica overhead across every scanned unit — phase C's
        // selection cap reads it so pooled-set membership (which shifts
        // with cache temperature) can never shrink the cap.
        let max_replica_overhead = Arc::new(AtomicU64::new(0));
        let max_replica_overhead_body = Arc::clone(&max_replica_overhead);
        let body =
            move |reader: Arc<SuperfileReader>,
                  entry: Arc<SuperfileEntry>,
                  tombstone_cache: Option<Arc<SidecarCache>>,
                  now: Instant,
                  (si, ids, bitmap): (usize, Vec<u32>, Option<Arc<RoaringBitmap>>)| {
                let column = Arc::clone(&column_arc);
                let query = Arc::clone(&query_arc);
                let reader_pool = Arc::clone(&reader_pool);
                let budget = budget.clone();
                let storage = storage.clone();
                let scan_pool = Arc::clone(&scan_pool_body);
                let max_replica_overhead = Arc::clone(&max_replica_overhead_body);
                let op_stats = op_stats_scan.clone();
                async move {
                    // A file written before a rename labels its vector
                    // blob with the name the column had then; the id is what
                    // finds the column in either file.
                    let column = reader.vector_column(column_field_id, &column)?.to_owned();
                    // Unfiltered user path on row-addressable locals: resolve the
                    // bitmap once (warm after the orchestrator's prefetch) and
                    // push it down. Filtered search leaves it `None` — its
                    // allow-set already excludes tombstones.
                    let deny_pushdown = !hidden_vector_index
                        && bitmap.is_none()
                        && entry.vector_layout != VectorLayout::MultiCellIvf;
                    let deny = match tombstone_cache.as_ref() {
                        Some(cache) if deny_pushdown => {
                            dispatch::tombstone_deny_set(cache, entry.superfile_id, now)?
                        }
                        _ => None,
                    };
                    let pool = Some(Arc::clone(&reader_pool));
                    // Replicated hidden cells store boundary duplicates; fetch
                    // enough extra slots that the post-merge stable-id dedup
                    // still leaves k distinct rows.
                    let replica_overhead = reader
                        .vec()
                        .map(|v| (v.n_docs() as usize).saturating_sub(reader.n_docs() as usize))
                        .unwrap_or(0);
                    let k_fetch = k.saturating_add(replica_overhead);
                    let reader_for_ids = Arc::clone(&reader);
                    let hits = if global_shortlist_width.is_some() {
                        // Deferred-rerank scan: exact hits from cold cells now;
                        // warm-cell estimate survivors pooled for the global
                        // selection (phase C reranks the winners).
                        let scan = reader
                            .vector_scan_clusters_filtered(
                                &column,
                                &query,
                                k_fetch,
                                &ids,
                                options,
                                cold_rerank_mult,
                                bitmap,
                                deny,
                                pool,
                                budget,
                            )
                            .await?;
                        fold_probe_work(&op_stats, &scan.work());
                        max_replica_overhead
                            .fetch_max(replica_overhead as u64, atomic::Ordering::Relaxed);
                        if !scan.candidates.is_empty() {
                            scan_pool
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .push((si, scan.rot_seed, replica_overhead, scan.candidates));
                        }
                        scan.hits
                    } else {
                        let (hits, tally) = reader
                            .vector_search_clusters_filtered(
                                &column, &query, k_fetch, &ids, options, bitmap, deny, pool, budget,
                            )
                            .await?;
                        fold_probe_work(&op_stats, &tally);
                        hits
                    };
                    let mut tagged = dispatch::tag_hits(&entry, hits);
                    // Prefer manifest span arithmetic; only touch `_id` pages /
                    // inline IVF regions when the layout is cell-packed or gapped.
                    io_counters::phase_timed_async("vec.stable_id", async {
                        dispatch::attach_stable_ids(
                            &reader_for_ids,
                            &entry,
                            &mut tagged,
                            false,
                            &op_stats,
                        )
                        .await
                    })
                    .await?;
                    if !hidden_vector_index && !deny_pushdown {
                        // MultiCell user files (and any path that skipped the
                        // push-down): drop deleted rows by identity post-rank.
                        dispatch::apply_resolved_tombstone_filter(
                            &reader_for_ids,
                            storage.as_ref(),
                            tombstone_cache.as_ref(),
                            &entry,
                            &mut tagged,
                            now,
                            &op_stats,
                        )
                        .await?;
                    }
                    Ok::<Vec<SuperfileHit>, QueryError>(tagged)
                }
            };
        // Filtered search holds a per-superfile RoaringBitmap while the
        // kernel builds its shortlist; wave-cap the fan-out by reader-pool
        // width so transient memory stays bounded. The unfiltered path
        // carries no bitmaps and fans out as wide as the fan-out allows
        // (`superfiles_in_flight` units), so its GETs overlap on tokio.
        let fanout_t0 = io_counters::phase_start();
        let scan_span = trace::phase(phases, || tiered_span!("vector.scan", units = units.len()));
        let mut per_superfile = if allow.is_some() {
            let fanout_width = manifest.options.reader_pool.current_num_threads().max(1);
            // One tally across the waves, recorded once on the phase.
            let tiers = OpenTierCounts::for_span(&scan_span);
            let mut collected = Vec::new();
            while !units.is_empty() {
                let n = fanout_width.min(units.len());
                let wave: Vec<_> = units.drain(..n).collect();
                collected.extend(
                    dispatch::fanout_with_counted(
                        self,
                        wave,
                        !hidden_vector_index,
                        ReadIntent::Stream,
                        body.clone(),
                        tiers.clone(),
                    )
                    .instrument(scan_span.clone())
                    .await?,
                );
            }
            if let Some(tiers) = &tiers {
                tiers.record_on(&scan_span);
            }
            trace::end(scan_span);
            collected
        } else {
            dispatch::fanout_with(self, units, !hidden_vector_index, ReadIntent::Stream, body)
                .instrument(scan_span)
                .await?
        };

        // Phase C of the deferred-rerank width sweep: select the best
        // `k x rerank_mult` estimates ACROSS every warm-scanned cell and
        // superfile, then rerank only those winners where they live. The
        // estimates are comparable across units — one rotation seed per
        // column, table-wide — asserted here at the only place different
        // units' estimates ever meet.
        if global_shortlist_width.is_some() {
            // Rerank rows are deliberately NOT in the priced range
            // counter: `planned_read_ranges` is request-shaped (numbers
            // commensurate with real object-store requests, which
            // coalesce survivor rows into a handful of GETs), and the
            // platform prices it at a per-request rate. The rerank leg's
            // cost is CPU-dominated and carried by the priced CPU
            // watermark; the row counts stay visible in the
            // rows-reranked / candidates diagnostics.
            let pooled = {
                let mut guard = scan_pool.lock().unwrap_or_else(PoisonError::into_inner);
                mem::take(&mut *guard)
            };
            if !pooled.is_empty() {
                // Hard error, not debug_assert: this is the one site where
                // estimates from different superfiles are pooled and ranked
                // against each other. Backstopped by the open-time seed
                // check today, but if a future path ever admits a
                // differently-seeded unit, fail the query loudly instead of
                // silently ranking incomparable estimates.
                if pooled.windows(2).any(|w| w[0].1 != w[1].1) {
                    return Err(QueryError::Internal(
                        "pooled 1-bit estimates require one rotation seed per column".into(),
                    ));
                }
                // Mirror phase A/C's `k_fetch = k + replica_overhead` in the
                // global cut so boundary replicas (dormant today: overhead
                // is 0 with replication off) cannot take shortlist slots
                // from distinct rows before the stable-id dedup. Taken
                // over ALL scanned units — not just the pooled (warm)
                // ones — so under replication the selection cap is
                // temperature-invariant and always agrees with the
                // canonical priced budget above, which uses the same max.
                // (Pooled membership shifts with cache temperature: a
                // fully cold unit reranks in-scan and pools nothing, so
                // a pooled-only max could shrink the cap on cold runs.)
                let replica_overhead =
                    usize::try_from(max_replica_overhead.load(atomic::Ordering::Relaxed))
                        .unwrap_or(0);
                let mut flat: Vec<(usize, ScanCandidate)> = pooled
                    .into_iter()
                    .flat_map(|(si, _, _, cands)| cands.into_iter().map(move |c| (si, c)))
                    .collect();
                // Per-cell floor ONLY under an explicit caller nprobe. The
                // floor exists for the #494 inversion — far cells' 1-bit
                // noise evicting near cells' true neighbors from the fixed
                // budget as a CALLER widens the sweep — so it guards
                // exactly the widths a caller pins. Law-served defaults
                // are calibrated against realized recall at their own
                // stamped width and run floor-free: at law widths the
                // floor measured +0.0001 recall for ~3.4 ms of extra
                // rerank at k=100 (Cohere-1M), and at width 1-2 it is a
                // near-no-op by construction. Re-measured at the WIDENED
                // widths the #515 admit extension serves (Cohere defaults
                // with the loop active, diffuse stamps both k): still
                // floor-free, 0.9955 @ k=100 and 0.9940 @ k=10 — above
                // the stamped-width baseline, no inversion dip. If a
                // future gate dips, the targeted fix is arming floor = k
                // on the extension subset only, not on the law's picks.
                // Floor = k when it applies:
                // even if the entire true top-k concentrates in one probed
                // cell, that cell's floor carries it into the exact rerank
                // (replicas never collide inside one cell, so the floor
                // needs no replica overhead).
                //
                // (#537) The floor's DEPTH must not shrink as the caller
                // widens — and the depth that holds recall is the full
                // per-cell budget, not a share of it. The measured 10M
                // ladder (see the width-divide comment above the fan-out)
                // tracks per-cell retention depth almost mechanically:
                // whole-cell retention serves 0.993, ~6% of a cell serves
                // 0.85, 20 rows serves 0.51 — in-cell 1-bit ranking is
                // too weak to concentrate the true neighbors into a thin
                // cut, so no fixed pool or stamped share survives a wide
                // sweep. Under an explicit caller nprobe every scanned
                // cell therefore keeps the same k x rerank_mult depth the
                // narrow probe would give it: widening adds cells at
                // constant depth, the exact rerank adjudicates, and cost
                // is linear in the width the caller asked for — the pin
                // arm's stated semantics.
                let cell_floor = if options.nprobe.is_some() {
                    k.saturating_mul(plan_rerank_mult)
                } else {
                    0
                };
                // (#515) The LAW's rerank budget is calibrated on drain
                // rows at the stamped width; when the serve window extends
                // serving past that width, the same budget starves the
                // widened candidate set — measured at true defaults on
                // BioASQ-1M: stamped budget serves 0.9510 where the knee
                // sits at ~3-6x (rm=32 → 0.9820, rm=64 → 0.9880, flat by
                // 128). Scale the pooled budget by served-cells over
                // stamped-width, so the pool grows exactly with the cells
                // the evidence serves: BioASQ lands at the measured knee;
                // decisive geometry serves width == stamp and is
                // unchanged. Explicit caller rerank_mult stays an exact,
                // unscaled request.
                let shortlist_limit = deferred_shortlist_limit(
                    k,
                    replica_overhead,
                    plan_rerank_mult,
                    law_rerank_served,
                    options.nprobe.is_some(),
                    served_cells_over_width,
                );
                // Regression probe for the serve-the-law scope bug: recall
                // floors can't see a re-shadowed `options` (the constant
                // budget only ADDS survivors); the served limit can.
                #[cfg(feature = "test-helpers")]
                served_shortlist_probe::record(shortlist_limit, cell_floor);
                flat = select_global_shortlist(flat, shortlist_limit, cell_floor);
                let mut winners_by_seg: HashMap<usize, Vec<ScanCandidate>> = HashMap::new();
                for (si, cand) in flat {
                    winners_by_seg.entry(si).or_default().push(cand);
                }
                let rerank_units: Vec<(Arc<SuperfileEntry>, Vec<ScanCandidate>)> = superfiles
                    .iter()
                    .enumerate()
                    .filter_map(|(si, entry)| {
                        winners_by_seg
                            .remove(&si)
                            .map(|sel| (Arc::clone(entry), sel))
                    })
                    .collect();
                if let Some(stats) = &self.op_stats {
                    // Actual winner rows; their planned ranges were priced
                    // canonically above, from the budget these winners were
                    // selected under.
                    let rows: u64 = rerank_units.iter().map(|(_, sel)| sel.len() as u64).sum();
                    stats.add_vector_rows_reranked(rows);
                }
                let column = Arc::clone(&column_arc2);
                let query = Arc::clone(&query_arc2);
                let reader_pool = Arc::clone(&manifest.options.reader_pool);
                let op_stats_c = self.op_stats.clone();
                let budget_c = rerank_budget.clone();
                let body_c = move |reader: Arc<SuperfileReader>,
                                   entry: Arc<SuperfileEntry>,
                                   _tombstone_cache: Option<Arc<SidecarCache>>,
                                   _now: Instant,
                                   selected: Vec<ScanCandidate>| {
                    let column = Arc::clone(&column);
                    let query = Arc::clone(&query);
                    let reader_pool = Arc::clone(&reader_pool);
                    let op_stats = op_stats_c.clone();
                    let budget = budget_c.clone();
                    async move {
                        // A file written before a rename labels its vector
                        // blob with the name the column had then; the id is what
                        // finds the column in either file.
                        let column = reader.vector_column(column_field_id, &column)?.to_owned();
                        // Hidden-path invariants: no tombstone sidecars (the
                        // manifest's deletes apply after the stable-id
                        // remap upstream), replica slack mirrors phase A.
                        let replica_overhead = reader
                            .vec()
                            .map(|v| (v.n_docs() as usize).saturating_sub(reader.n_docs() as usize))
                            .unwrap_or(0);
                        let k_fetch = k.saturating_add(replica_overhead);
                        let reader_for_ids = Arc::clone(&reader);
                        let (hits, rerank_kernel_ns) = reader
                            .vector_rerank_selected(
                                &column,
                                &query,
                                k_fetch,
                                selected,
                                Some(reader_pool),
                                budget,
                            )
                            .await?;
                        if let Some(stats) = &op_stats {
                            stats.add_kernel_cpu_ns(rerank_kernel_ns);
                        }
                        let mut tagged = dispatch::tag_hits(&entry, hits);
                        io_counters::phase_timed_async("vec.stable_id", async {
                            dispatch::attach_stable_ids(
                                &reader_for_ids,
                                &entry,
                                &mut tagged,
                                false,
                                &op_stats,
                            )
                            .await
                        })
                        .await?;
                        Ok::<Vec<SuperfileHit>, QueryError>(tagged)
                    }
                };
                let rerank_span = trace::phase(phases, || {
                    tiered_span!("vector.rerank", units = rerank_units.len())
                });
                per_superfile.extend(
                    dispatch::fanout_with(self, rerank_units, false, ReadIntent::Stream, body_c)
                        .instrument(rerank_span)
                        .await?,
                );
            }
        }
        if let Some(t0) = fanout_t0 {
            io_counters::phase_record("vec.fanout_wall", t0.elapsed().as_micros() as u64);
        }

        Ok(top_k_ascending(per_superfile, k))
    }

    /// Filtered single-column vector kNN: the k-nearest rows **among
    /// those matching a text predicate**, by pushdown.
    ///
    /// The predicate is resolved on the **user** table (FTS postings /
    /// blooms). When the hidden vector index is drained, kNN then ranks
    /// among matching rows on the **hidden** index — same post-drain path
    /// as unfiltered search and the bench. Pre-drain keeps the user-table
    /// fan-out. Superfiles whose predicate matches nothing are skipped.
    ///
    /// An empty `filter_query` (tokenizes to nothing) or a predicate
    /// that matches no row anywhere returns an empty `Vec`.
    ///
    /// `pub(crate)` async kernel — the public surface is the sync
    /// `vector_search` with a filter; this drives the cross-superfile fan-out.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(skip_all, fields(column = column, k = k, dim = query.len(), role = self.role().as_str(), origin = OpOrigin::Query.as_str()))
    )]
    pub(crate) async fn vector_hits_filtered_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        filter: VectorFilter<'_>,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let manifest = self.manifest();
        // Tokenize the predicate once with the FILTER COLUMN's analyzer
        // (the same one used at build time, so the terms match the
        // postings AND the manifest term blooms). A non-FTS filter column
        // matches nothing; no tokens (empty / punctuation-only) ⇒
        // nothing matches.
        let Some(tokenizer) = manifest.try_fts_tokenizer_for(filter.column) else {
            return Ok(Vec::new());
        };
        let tokens: Vec<String> = tokenizer.tokenize(filter.query).collect();
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        // Manifest-only leaf survival: part-tier term bloom / range, then
        // per-superfile summaries — no superfile reads — so `token_match`
        // opens only superfiles that could match the predicate.
        let prune_leaves = [PruneLeaf::TermPresence {
            column: filter.column.to_owned(),
            terms: tokens.clone(),
            mode: filter.mode,
        }];
        let select_span = trace::phase(self.phase_spans(), || {
            detail_span!(
                "vector.select_superfiles",
                manifest_superfiles = manifest.superfiles.len(),
                survivors = tracing::field::Empty,
            )
        });
        let superfiles = select_superfiles(manifest, &prune_leaves)
            .instrument(select_span.clone())
            .await?;
        select_span.record("survivors", superfiles.len());
        trace::end(select_span);
        if superfiles.is_empty() {
            return Ok(Vec::new());
        }

        // Resolve the exact per-superfile allow-set (`token_match` postings)
        // over the survivors; superfiles whose predicate matched no row are
        // dropped so they never fan out.
        let allow = self
            .candidate_bitmaps(&superfiles, filter.column, &tokens, filter.mode)
            .await?;
        if allow.is_empty() {
            return Ok(Vec::new());
        }

        self.route_filtered_vector_hits_async(superfiles, allow, column, query, k, options)
            .await
    }

    /// Resolve the text predicate (`filter_col` contains `tokens` under
    /// `mode`) to a per-superfile allow-set of matching `local_doc_id`s,
    /// over exactly the given vector-pruned `superfiles`.
    ///
    /// One `SuperfileReader::token_match` per superfile (postings-only,
    /// the leaf [`crate::supertable::query::candidate::CandidatePlan`]
    /// also uses), fanned out concurrently. Superfiles whose predicate
    /// matches no row are omitted from the returned map, so the caller
    /// skips them entirely.
    async fn candidate_bitmaps(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        filter_col: &str,
        tokens: &[String],
        mode: BoolMode,
    ) -> Result<HashMap<SuperfileUri, Arc<RoaringBitmap>>, QueryError> {
        let filter_field = self.manifest().field_id(filter_col);
        let filter_col_arc = Arc::new(filter_col.to_owned());
        let tokens_arc: Arc<Vec<String>> = Arc::new(tokens.to_vec());
        // The term index's locations let each superfile resolve the filter
        // from its postings alone, without opening its dictionary.
        let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let locations = self
            .index_locations(filter_col, &token_refs, superfiles)
            .await?;
        let op_stats = self.op_stats.clone();
        self.fanout_candidate_bitmaps(superfiles, move |r, entry| {
            let filter_col_arc = Arc::clone(&filter_col_arc);
            let tokens_arc = Arc::clone(&tokens_arc);
            let locations = Arc::clone(&locations);
            let op_stats = op_stats.clone();
            async move {
                // A file that holds none of the column has no row of it.
                let Some(file_column) = r.fts_label(filter_field, &filter_col_arc) else {
                    return Ok(RoaringBitmap::new());
                };
                let memo = memo_from_locations(&r, &locations, entry.superfile_id).await;
                let refs: Vec<&str> = tokens_arc.iter().map(String::as_str).collect();
                let (docs, work) = r
                    .token_match_prefetched(
                        file_column,
                        &refs,
                        mode,
                        memo.as_deref(),
                        &QueryDict::default(),
                    )
                    .await
                    .map_err(QueryError::from)?;
                // The predicate-resolution leg of filtered vector search
                // is FTS work like any other; flush it per superfile.
                work.add_to(op_stats.as_deref());
                Ok(row_bitmap(&docs))
            }
        })
        .await
    }

    /// Filtered vector kNN driven by a SQL `WHERE` [`CandidatePlan`] — the
    /// pushdown path for the `vector_search` table-valued function — rather
    /// than the single text-predicate shape of
    /// [`Self::vector_hits_filtered_async`].
    ///
    /// `plan` must be a **bounded** plan (not [`CandidatePlan::Unbounded`]):
    /// the caller routes `Unbounded` to the unfiltered
    /// [`Self::vector_search_async`], where DataFusion's `FilterExec`
    /// re-applies the predicate. For a bounded plan, the predicate is
    /// resolved on the user table and kNN runs on the hidden index when
    /// drained (same routing as [`Self::vector_hits_filtered_async`]).
    ///
    /// `superfiles` are those the `WHERE` `plan` is lowered from may hold a
    /// match in ([`Self::superfiles_a_where_may_match`]), chosen once by the
    /// caller before any superfile opens, however many times it widens the
    /// search. The per-superfile allow-set (`plan.evaluate`) runs only over
    /// those.
    pub(crate) async fn vector_hits_filtered_by_plan(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        superfiles: &[Arc<SuperfileEntry>],
        plan: &CandidatePlan,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        // SQL exec's filtered arm enters here without the sync wrappers —
        // apply the cosine query calibration (#512) at this seam.
        let query = calibrated_query(self, column, query);
        let query: &[f32] = &query;
        if superfiles.is_empty() {
            return Ok(Vec::new());
        }
        let allow = self.candidate_bitmaps_from_plan(superfiles, plan).await?;
        if allow.is_empty() {
            return Ok(Vec::new());
        }
        self.route_filtered_vector_hits_async(superfiles.to_vec(), allow, column, query, k, options)
            .await
    }

    /// Filtered vector kNN within a row-bounded [`CandidateScope`]: the
    /// `vector_search` table function's arm for a scope narrowed to exactly
    /// the rows its `WHERE` keeps
    /// ([`exact_scope`](crate::supertable::query::exec::common::exact_scope)).
    /// The allow-sets go to the same filtered kernel a bounded plan's do,
    /// so the search ranks distance among those rows alone and no row
    /// outside them uses up its probes. It reaches what that kernel
    /// reaches: a bounded number of clusters for rows not yet in the vector
    /// index (raised for a rare filter) and of sub-clusters per cell for
    /// rows in it, so a matching row in a cluster it never probes is
    /// missed. A scope that bounds no row is a caller bug: it would search
    /// the whole table as if filtered.
    pub(crate) async fn vector_hits_within_scope(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        scope: &CandidateScope,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let Some(allow) = scope.allow.as_ref() else {
            return Err(QueryError::Internal(
                "a vector search within a scope needs the scope's rows bounded".into(),
            ));
        };
        if k == 0 || allow.is_empty() {
            return Ok(Vec::new());
        }
        // The SQL exec's exact-scope arm enters here, not through
        // `vector_hits_filtered_by_plan`: apply the cosine calibration (#512).
        let query = calibrated_query(self, column, query);
        let superfiles: Vec<Arc<SuperfileEntry>> = scope.admitted_superfiles().cloned().collect();
        self.route_filtered_vector_hits_async(superfiles, allow.clone(), column, &query, k, options)
            .await
    }

    /// The superfiles that may hold a row a SQL `WHERE` keeps, from statistics
    /// of the pinned manifest alone, in one pass over two sets of leaves that
    /// must all hold:
    /// - those the SQL scan itself lowers `filters` to: scalar min/max, value
    ///   sets, null counts, and the term blooms of equalities, `IN`s, `LIKE`s
    ///   and any `OR` of those, so a `path = 'x'` on a column with no
    ///   full-text index still skips every superfile whose `path` range
    ///   excludes `x`;
    /// - the term blooms of `plan`, lowered from the same `filters`, which ask
    ///   for a value's words together: an `IN` of `'a b'` needs `a` and `b`
    ///   in one superfile, where the leaves above ask for any of its words.
    pub(crate) async fn superfiles_a_where_may_match(
        &self,
        filters: &[Expr],
        plan: &CandidatePlan,
    ) -> Result<Vec<Arc<SuperfileEntry>>, QueryError> {
        let manifest = self.manifest();
        let mut leaves = prune_leaves_for_filters(manifest, &manifest.scalar_schema(), filters);
        leaves.extend(plan.survival_leaves());
        select_superfiles(manifest, &leaves).await
    }

    /// Resolve what a SQL `WHERE` pushed into a search table function
    /// admits — the superfiles that may hold a match and, under a bounded
    /// `plan`, the candidate rows in each. See [`CandidateScope`].
    ///
    /// The superfiles are those [`Self::superfiles_a_where_may_match`]
    /// keeps. The candidate rows are the plan's per-superfile evaluation,
    /// tombstones removed; an [`Unbounded`](CandidatePlan::Unbounded) plan
    /// bounds no row and leaves `allow` as `None`.
    pub(crate) async fn candidate_scope(
        &self,
        filters: &[Expr],
        plan: &CandidatePlan,
    ) -> Result<CandidateScope, QueryError> {
        let superfiles = self.superfiles_a_where_may_match(filters, plan).await?;
        if superfiles.is_empty() {
            return Ok(CandidateScope::empty());
        }
        let allow = match plan {
            CandidatePlan::Unbounded => None,
            bounded => Some(
                self.candidate_bitmaps_from_plan(&superfiles, bounded)
                    .await?,
            ),
        };
        Ok(CandidateScope { superfiles, allow })
    }

    /// The stable `_id`s of the rows the filter kept in each drained user
    /// superfile, as the set [`Self::prepare_vector_stable_allow_inner`]
    /// probes once per hidden-index row.
    ///
    /// Sized for every kept row up front, so it is allocated once. FxHash
    /// rather than the default SipHash: the probe runs once per index row and
    /// SipHash is several times slower on 16-byte keys, and `_id`s are minted
    /// by the engine, so no caller can choose keys that collide.
    async fn stable_ids_from_user_allow_async(
        &self,
        kept_by_superfile: &[(Arc<SuperfileEntry>, Arc<RoaringBitmap>)],
    ) -> Result<FxHashSet<i128>, QueryError> {
        let kept: u64 = kept_by_superfile.iter().map(|(_, bm)| bm.len()).sum();
        let mut out = FxHashSet::with_capacity_and_hasher(
            usize::try_from(kept).unwrap_or(0),
            Default::default(),
        );
        let manifest = self.manifest();
        let id_column = self.options().id_column.as_str();
        for (entry, bm) in kept_by_superfile {
            if row_id_from_manifest_entry(entry, 0).is_some() {
                out.extend(bm.iter().map(|local| entry.id_min + i128::from(local)));
                continue;
            }
            let locals = Arc::new(bm.iter().collect::<Vec<u32>>());
            let ids =
                read_ids_for_locals(manifest, entry, &locals, id_column, false, &self.op_stats)
                    .await?;
            out.extend(ids);
        }
        Ok(out)
    }

    /// Filtered kNN: resolve the predicate on the user table, then search the
    /// hidden index when drained (same path as the bench). Pre-drain (no
    /// hidden superfiles) keeps the user-table fan-out.
    ///
    /// The drained rows take one of two paths. A broad filter checks the
    /// hits of a search that admits every row
    /// ([`Self::drained_hits_by_check`]); otherwise, or when checking gives
    /// up, the kept rows are mapped into the index and the search admits only
    /// them.
    async fn route_filtered_vector_hits_async(
        &self,
        user_superfiles: Vec<Arc<SuperfileEntry>>,
        user_allow: HashMap<SuperfileUri, Arc<RoaringBitmap>>,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        if user_allow.is_empty() {
            return Ok(Vec::new());
        }
        let drained = self
            .vector_index_table()
            .map(|hidden| {
                hidden
                    .pinned_reader_with(self.op_stats.clone())
                    .manifest()
                    .get_drained_ranges()
            })
            .unwrap_or_default();
        let mut drained_allow = Vec::new();
        let mut undrained_user = Vec::new();
        for entry in user_superfiles {
            if drained.contains(entry.birth_version) {
                if let Some(bitmap) = user_allow.get(&entry.uri) {
                    drained_allow.push((entry, Arc::clone(bitmap)));
                }
            } else {
                undrained_user.push(entry);
            }
        }
        let user_hits = if undrained_user.is_empty() {
            Vec::new()
        } else {
            self.vector_fanout_over_superfiles(
                undrained_user,
                column,
                query,
                k,
                options,
                Some(user_allow.clone()),
                None,
            )
            .await?
        };
        if !drained_allow.is_empty()
            && let Some(hidden_hits) = self
                .drained_hits_by_check(&drained_allow, column, query, k, options)
                .await?
        {
            return Ok(top_k_ascending(vec![hidden_hits, user_hits], k));
        }
        let allow_set = self
            .stable_ids_from_user_allow_async(&drained_allow)
            .await?;
        let hidden_hits = if allow_set.is_empty() {
            Vec::new()
        } else {
            let prepared = self
                .prepare_vector_stable_allow_inner(Arc::new(allow_set))
                .await?;
            if !prepared.use_hidden_index {
                return Err(QueryError::Internal(
                    "drained filtered-vector ids resolved to a user allow-set instead of the \
                     hidden index"
                        .into(),
                ));
            }
            self.vector_hits_prepared_global_allow_async(column, query, k, options, &prepared)
                .await?
        };
        Ok(top_k_ascending(vec![hidden_hits, user_hits], k))
    }

    /// The filter's top k among the drained rows, found by searching every row
    /// and keeping the hits the filter keeps. When the filter keeps most rows,
    /// this beats mapping its rows into the index, which reads every kept `_id`
    /// first. `None` sends the query to the mapped path.
    ///
    /// For eg: 1M rows, the filter keeps 900K (90%), k = 10:
    ///
    /// ```text
    ///   keeps >= half the rows, and no nprobe given?
    ///     │
    ///     ├─ no ───────────────────────────────────► None
    ///     ▼ yes
    ///   want = 10 / 0.9 x 1.5 = 17
    ///     │
    ///     ▼
    ///   search every row for `want` hits, ◄─────────────────┐
    ///   less the cells left out                              │
    ///     │                                                  │
    ///     ▼                                                  │
    ///   keep the hits the filter keeps                       │
    ///     │                                                  │
    ///     ├─ a cell gave hits, none kept,                    │
    ///     │  and holds no kept row ───────── leave it out ───┤
    ///     ├─ 10 or more kept ──────────────────────► top 10  │
    ///     ├─ 3rd round, or too few kept ───────────► None    │
    ///     └─ else: want = 10 / pass rate x 1.5 ──────────────┘
    ///              (at least double)
    /// ```
    ///
    /// Why a cell with no kept row is left out: the filtered search reads
    /// only cells that hold a kept row. Where this search read a cell with
    /// none, the filtered search read the next cell instead, and can find a
    /// nearer kept row there. Leaving the cell out makes the next round read
    /// that next cell too. For eg: with 2 of every 3 groups kept, a left-out
    /// group's cell gives 2 hits, both fail; its slot goes to the next cell,
    /// which holds the 5th nearest kept row.
    ///
    /// Hits all failing does not make a cell empty: with 90% of rows kept at
    /// random, a cell that gives one hit fails it 1 time in 10. So the cell's
    /// rows are checked first ([`Self::cells_without_kept_rows`]), and only a
    /// cell with no kept row is left out, the same cells the filtered search
    /// skips. A cell read that gave no hit at all is not seen, so it keeps
    /// its slot. A cell left out on the 3rd round ends the check: only the
    /// mapped path then reads the cell that takes its slot.
    ///
    /// Too few kept: under a quarter of the 90% we expect pass (the rows near
    /// the query are mostly filtered out), or the index has no more rows.
    async fn drained_hits_by_check(
        &self,
        drained_allow: &[(Arc<SuperfileEntry>, Arc<RoaringBitmap>)],
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
    ) -> Result<Option<Vec<SuperfileHit>>, QueryError> {
        // A caller's own width is served differently on a filtered search;
        // the mapped path keeps it.
        if options.nprobe.is_some() {
            return Ok(None);
        }
        let Some(vit) = self.vector_index_table() else {
            return Ok(None);
        };
        let hidden_reader = vit.pinned_reader_with(self.op_stats.clone());
        let Some(column_id) = hidden_reader.manifest().field_id(column) else {
            return Ok(None);
        };
        let superfiles = hidden_reader
            .manifest()
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        // The indexed rows, counted as the filtered search counts them
        // (`filtered_route_k`), so both read their laws at the same k. Deleted
        // rows not yet compacted away still count, so `share` can read low:
        // that only sends more queries to the mapped path, never a wrong
        // answer.
        let empty_superseded = BTreeMap::new();
        let superseded = hidden_reader
            .manifest()
            .get_superseded_cells()
            .unwrap_or(&empty_superseded);
        let (rows_by_cell, _) =
            postings_by_cell_from_summaries(&superfiles, column_id, None, superseded);
        // Where each cell's rows sit. `None` only when a superfile holds more
        // rows than a local id can number; the mapped path keeps that.
        let Some(layout) = cell_layout(&superfiles, column_id, superseded) else {
            return Ok(None);
        };
        let rows: u64 = rows_by_cell.values().sum();
        let kept: u64 = drained_allow.iter().map(|(_, bm)| bm.len()).sum();
        // No rows means an untagged index the filtered search routes without
        // cells; the mapped path keeps it.
        if rows == 0 || kept < k as u64 || (kept as f64) < CHECK_HITS_MIN_SHARE * rows as f64 {
            #[cfg(feature = "test-helpers")]
            check_hits_probe::record(kept, check_hits_probe::Outcome::Narrow);
            return Ok(None);
        }
        let share = (kept as f64 / rows as f64).min(1.0);
        let span = detail_span!(
            "vector.check_hits",
            kept = kept,
            rows = rows,
            rounds = tracing::field::Empty,
            outcome = tracing::field::Empty,
        );
        async {
            let kept_by_uri: HashMap<SuperfileUri, &RoaringBitmap> = drained_allow
                .iter()
                .map(|(entry, bm)| (entry.uri, bm.as_ref()))
                .collect();
            let k_route = filtered_k(k, kept, rows);
            let max_want = usize::try_from(rows).unwrap_or(usize::MAX);
            let mut want = hits_for_pass_rate(k, share).min(max_want);
            // Cells with no kept row, left out of the search, and cells known
            // to hold one (a kept hit, or a kept row found by checking), never
            // checked again.
            let mut left_out: HashSet<u32> = HashSet::new();
            let mut holds_kept: HashSet<u32> = HashSet::new();
            // Kept hits of every round, by row: a later round finds the
            // earlier ones again.
            let mut kept_hits: HashMap<(SuperfileUri, u32), SuperfileHit> = HashMap::new();
            for round in 1..=CHECK_HITS_MAX_ROUNDS {
                span.record("rounds", round);
                // Every indexed row outside the left-out cells: index
                // superfiles carry no tombstones (the filter's bitmaps leave
                // out deleted rows).
                let allow = indexed_rows_outside(&layout, &left_out);
                let hits = hidden_reader
                    .vector_fanout_over_superfiles(
                        superfiles.clone(),
                        column,
                        query,
                        want,
                        options,
                        Some(allow),
                        Some(k_route),
                    )
                    .await?;
                let passed = self
                    .hits_kept_by_filter(hidden_reader.manifest(), &hits, &kept_by_uri)
                    .await?;
                let mut failed: HashSet<u32> = HashSet::new();
                for (cell, any_pass) in cell_passes(&hit_cells(&hits, &layout), &passed) {
                    if any_pass {
                        holds_kept.insert(cell);
                    } else if !holds_kept.contains(&cell) {
                        failed.insert(cell);
                    }
                }
                let returned = hits.len();
                let passed_now = passed.iter().filter(|&&pass| pass).count();
                for (hit, pass) in hits.into_iter().zip(passed) {
                    if pass {
                        kept_hits.insert((hit.superfile, hit.local_doc_id), hit);
                    }
                }
                // A cell whose hits all failed can still hold kept rows (a
                // random filter misses a few hits by chance); only a cell with
                // none is left out, as the filtered search skips it.
                let mut empty_cells = false;
                if !failed.is_empty() {
                    let without_kept = self
                        .cells_without_kept_rows(
                            hidden_reader.manifest(),
                            &layout,
                            &failed,
                            &kept_by_uri,
                        )
                        .await?;
                    #[cfg(feature = "test-helpers")]
                    check_hits_probe::record_left_out(kept, without_kept.len());
                    for cell in failed {
                        if without_kept.contains(&cell) {
                            empty_cells |= left_out.insert(cell);
                        } else {
                            holds_kept.insert(cell);
                        }
                    }
                }
                if empty_cells {
                    continue;
                }
                if kept_hits.len() >= k {
                    span.record("outcome", "checked");
                    #[cfg(feature = "test-helpers")]
                    check_hits_probe::record(kept, check_hits_probe::Outcome::Checked);
                    return Ok(Some(top_k_ascending(
                        vec![kept_hits.into_values().collect()],
                        k,
                    )));
                }
                let Some(next) = next_check_want(k, want, returned, passed_now, share, max_want)
                else {
                    break;
                };
                want = next;
            }
            span.record("outcome", "gave_up");
            #[cfg(feature = "test-helpers")]
            check_hits_probe::record(kept, check_hits_probe::Outcome::GaveUp);
            Ok(None)
        }
        .instrument(span.clone())
        .await
    }

    /// For each of `hits` (from the index whose manifest is
    /// `hidden_manifest`), whether the filter kept its row: its user
    /// superfile's bitmap in `kept_by_uri` holds it. The bitmaps leave out
    /// deleted rows, so a deleted row's vector, still in the index, never
    /// passes; so does a row of a user superfile not yet drained, which the
    /// caller searches on its own.
    async fn hits_kept_by_filter(
        &self,
        hidden_manifest: &ManifestSnapshot,
        hits: &[SuperfileHit],
        kept_by_uri: &HashMap<SuperfileUri, &RoaringBitmap>,
    ) -> Result<Vec<bool>, QueryError> {
        // Most hits carry their `_id` from the search; the rest (superfiles
        // without an inline `_id` region) are read here.
        let ids = hidden_hits_user_ids(
            hidden_manifest,
            hits,
            self.options().id_column.as_str(),
            &self.op_stats,
        )
        .await?;
        // Only a kept file's placement can pass, so the rest are never
        // searched: a gapped one would otherwise build its placement index.
        let placements =
            lookup_user_placements_in(self.manifest(), &ids, &self.op_stats, |entry| {
                kept_by_uri.contains_key(&entry.uri)
            })
            .await?;
        Ok(placements
            .into_iter()
            .map(|placement| {
                placement.is_some_and(|(entry, local)| {
                    kept_by_uri
                        .get(&entry.uri)
                        .is_some_and(|bm| bm.contains(local))
                })
            })
            .collect())
    }

    /// Of `cells`, whose hits on a check round all failed the filter, the
    /// ones holding no kept row: the cells the filtered search skips. First
    /// [`CHECK_CELL_SAMPLE_ROWS`] rows spread over each cell are checked, then
    /// every row of the cells still without a kept one, so a cell that only
    /// missed by chance costs a few `_id` reads.
    ///
    /// For eg: 2 cells failed, the filter keeps 90% of rows at random:
    ///
    /// ```text
    ///   cell 7: 16 rows spread over its 1,000 ── 14 kept ──► holds kept rows
    ///   cell 9: 16 rows spread over its 1,000 ── none kept
    ///             └► all 1,000 rows ── none kept ──► no kept row
    /// ```
    async fn cells_without_kept_rows(
        &self,
        hidden_manifest: &ManifestSnapshot,
        layout: &CellLayout,
        cells: &HashSet<u32>,
        kept_by_uri: &HashMap<SuperfileUri, &RoaringBitmap>,
    ) -> Result<HashSet<u32>, QueryError> {
        let ranges = cell_row_ranges(layout, cells);
        let mut open: HashSet<u32> = cells.clone();
        for rows_per_cell in [CHECK_CELL_SAMPLE_ROWS, usize::MAX] {
            if open.is_empty() {
                break;
            }
            let mut rows = Vec::new();
            let mut owners = Vec::new();
            for &cell in &open {
                let cell_ranges = ranges.get(&cell).map_or(&[][..], Vec::as_slice);
                let cell_rows = spread_row_hits(cell_ranges, rows_per_cell);
                owners.extend(repeat_n(cell, cell_rows.len()));
                rows.extend(cell_rows);
            }
            let passed = self
                .hits_kept_by_filter(hidden_manifest, &rows, kept_by_uri)
                .await?;
            for (cell, pass) in owners.iter().zip(passed) {
                if pass {
                    open.remove(cell);
                }
            }
        }
        // Every row of each cell still open was checked, none kept.
        Ok(open)
    }

    /// Test/bench-only bitmap-filtered vector kNN. `allow_global` uses the
    /// same global row numbering as the bench corpus and is translated to
    /// per-superfile `local_doc_id` bitmaps before entering the normal filtered
    /// fan-out. This lets the supertable bench mirror the superfile filtered
    /// recall probe without requiring an FTS predicate on the vector-only
    /// fixture.
    #[cfg(feature = "test-helpers")]
    pub async fn vector_hits_global_allow_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        allow_global: Arc<RoaringBitmap>,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let prepared = self.prepare_vector_global_allow_async(allow_global).await?;
        self.vector_hits_prepared_global_allow_async(column, query, k, options, &prepared)
            .await
    }

    /// Build the per-superfile allow-set once from corpus-global ids.
    ///
    /// User-table path maps by contiguous ingest order. Post-drain path maps
    /// against hidden-cell stable ids and returns a hidden-index allow-set.
    #[cfg(feature = "test-helpers")]
    pub async fn prepare_vector_global_allow_async(
        &self,
        allow_global: Arc<RoaringBitmap>,
    ) -> Result<PreparedGlobalAllow, QueryError> {
        if allow_global.is_empty() {
            return Ok(PreparedGlobalAllow {
                use_hidden_index: self.vector_index_table().is_some(),
                allow_by_uri: HashMap::new(),
            });
        }
        if let Some(vit) = self.vector_index_table() {
            let hidden_reader = vit.pinned_reader_with(self.op_stats.clone());
            let hidden_manifest = Arc::clone(hidden_reader.manifest());
            let drained = hidden_manifest.get_drained_ranges();
            let superfiles = hidden_manifest
                .get_all_superfiles_loaded()
                .await
                .map_err(QueryError::ManifestLoad)?;
            if !superfiles.is_empty() {
                let allow = Arc::clone(&allow_global);
                let allow_by_uri = hidden_reader
                    .rows_where_id(&superfiles, move |id| {
                        u32::try_from(id).is_ok_and(|global_id| allow.contains(global_id))
                    })
                    .await?;
                if allow_by_uri.is_empty() {
                    return Err(QueryError::Internal(
                        "global allow ids for drained filtered-vector rows did not map to any \
                         hidden superfile"
                            .into(),
                    ));
                }
                return Ok(PreparedGlobalAllow {
                    use_hidden_index: true,
                    allow_by_uri,
                });
            }
            if !drained.is_empty() {
                return Err(QueryError::Internal(
                    "hidden vector manifest has drained ranges but no hidden superfiles".into(),
                ));
            }
        }

        let manifest = self.manifest();
        let superfiles = manifest
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        let mut allow_by_uri: HashMap<SuperfileUri, RoaringBitmap> = HashMap::new();
        let mut allowed = allow_global.iter().peekable();
        let mut base = 0u64;
        for entry in &superfiles {
            let end = base.saturating_add(entry.n_docs);
            while allowed.peek().is_some_and(|&id| (id as u64) < base) {
                allowed.next();
            }
            let mut local = RoaringBitmap::new();
            while let Some(id) = allowed.peek().copied() {
                let id = id as u64;
                if id >= end {
                    break;
                }
                local.insert((id - base) as u32);
                allowed.next();
            }
            if !local.is_empty() {
                allow_by_uri.insert(entry.uri, local);
            }
            base = end;
        }
        Ok(PreparedGlobalAllow {
            use_hidden_index: false,
            allow_by_uri: allow_by_uri
                .into_iter()
                .map(|(uri, bm)| (uri, Arc::new(bm)))
                .collect(),
        })
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
        /// Test and bench entry to the filtered search's allow-set mapping,
        /// from a list of stable `_id`s instead of the set the search builds.
        async fn prepare_vector_stable_allow_async(
            &self,
            allow_stable_ids: Arc<Vec<i128>>,
        ) -> Result<PreparedGlobalAllow, QueryError> {
            let allow_set = allow_stable_ids.iter().copied().collect();
            self.prepare_vector_stable_allow_inner(Arc::new(allow_set))
                .await
        }
    }

    /// Test-only diagnostic (#515): map every drained row's stable id to
    /// its hidden cell. Packed hidden superfiles are cell-contiguous in
    /// local-doc order, so walking each superfile's local-order stable
    /// ids against its summary's per-cell counts recovers the assignment
    /// without touching posting payloads beyond the routing-id reads the
    /// filtered path already performs.
    #[cfg(any(test, feature = "test-helpers"))]
    pub async fn diag_hidden_stable_cell_map(
        &self,
        column: &str,
    ) -> Result<HashMap<i128, u32>, QueryError> {
        let Some(vit) = self.vector_index_table() else {
            return Ok(HashMap::new());
        };
        let hidden_reader = vit.pinned_reader_with(self.op_stats.clone());
        let hidden_manifest = Arc::clone(hidden_reader.manifest());
        let superfiles = hidden_manifest
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        let map = Arc::new(Mutex::new(HashMap::new()));
        let column_owned = column.to_string();
        let map_for_fanout = Arc::clone(&map);
        let manifest_for_ids = Arc::clone(&hidden_manifest);
        let routing_stats = hidden_reader.op_stats.clone();
        let _ = hidden_reader
            .fanout_candidate_bitmaps(&superfiles, move |r, entry| {
                let map = Arc::clone(&map_for_fanout);
                let manifest_for_ids = Arc::clone(&manifest_for_ids);
                let column = column_owned.clone();
                let routing_stats = routing_stats.clone();
                async move {
                    let stable_ids = stable_ids_by_local_for_routing(
                        &manifest_for_ids,
                        &entry,
                        &r,
                        &routing_stats,
                    )
                    .await?;
                    if let Some(vs) = manifest_for_ids
                        .field_id(&column)
                        .and_then(|id| entry.vector_summary.get(&id))
                    {
                        let mut idx = 0usize;
                        let mut guard = map.lock().expect("diag cell-map lock");
                        for cell in &vs.cells {
                            let n: u64 = cell.clusters.rows();
                            for _ in 0..n {
                                if idx >= stable_ids.len() {
                                    break;
                                }
                                if let Some(cid) = cell.cell_id {
                                    guard.insert(stable_ids[idx], cid);
                                }
                                idx += 1;
                            }
                        }
                    }
                    Ok(RoaringBitmap::new())
                }
            })
            .await?;
        let map = Arc::try_unwrap(map)
            .map(|m| m.into_inner().expect("diag cell-map lock"))
            .unwrap_or_default();
        Ok(map)
    }

    /// Test-only diagnostic (#515): the hidden table's stamped probe
    /// laws — `(width_for_k, fine_for_k, rerank_for_k)` — read from the
    /// hidden manifest's partition strategy, exactly as the bench's
    /// hidden-stats line reports them. `None` when there is no hidden
    /// index or no cell strategy.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn diag_hidden_probe_laws(&self) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let vit = self.vector_index_table()?;
        match vit
            .pinned_reader_with(self.op_stats.clone())
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { routing, .. } => Some((
                routing.width_for_k.to_vec(),
                routing.fine_for_k.to_vec(),
                routing.rerank_for_k.to_vec(),
            )),
            _ => None,
        }
    }

    /// The rows of each vector-carrying superfile whose stable `_id` is in
    /// `allow_set`, as per-superfile local-row bitmaps for the filtered search.
    ///
    /// After the first drain the rows live in the hidden index, stored by
    /// cell rather than by id, so no id range points at a row: every hidden
    /// row's id is checked against the set. That costs one probe per index
    /// row, whatever the filter keeps. Before the first drain the same check
    /// runs over the user table.
    ///
    /// Every id handed in after a drain must belong to a drained row, so a set
    /// that maps to no hidden row is an invariant error, not an empty result.
    async fn prepare_vector_stable_allow_inner(
        &self,
        allow_set: Arc<FxHashSet<i128>>,
    ) -> Result<PreparedGlobalAllow, QueryError> {
        if allow_set.is_empty() {
            return Ok(PreparedGlobalAllow {
                use_hidden_index: false,
                allow_by_uri: HashMap::new(),
            });
        }
        if let Some(vit) = self.vector_index_table() {
            let hidden_reader = vit.pinned_reader_with(self.op_stats.clone());
            let hidden_manifest = Arc::clone(hidden_reader.manifest());
            let drained = hidden_manifest.get_drained_ranges();
            let superfiles = hidden_manifest
                .get_all_superfiles_loaded()
                .await
                .map_err(QueryError::ManifestLoad)?;
            if !superfiles.is_empty() {
                let allow_by_uri = hidden_reader
                    .rows_where_id(&superfiles, move |id| allow_set.contains(&id))
                    .await?;
                if allow_by_uri.is_empty() {
                    return Err(QueryError::Internal(
                        "stable ids for drained filtered-vector rows did not map to any hidden \
                         superfile"
                            .into(),
                    ));
                }
                return Ok(PreparedGlobalAllow {
                    use_hidden_index: true,
                    allow_by_uri,
                });
            }
            if !drained.is_empty() {
                return Err(QueryError::Internal(
                    "hidden vector manifest has drained ranges but no hidden superfiles".into(),
                ));
            }
        }
        let superfiles = self
            .manifest()
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        Ok(PreparedGlobalAllow {
            use_hidden_index: false,
            allow_by_uri: self
                .rows_where_id(&superfiles, move |id| allow_set.contains(&id))
                .await?,
        })
    }

    /// For each of `superfiles` (all from this reader's table), the local
    /// rows whose stable `_id` passes `keep`; files with none are left out.
    ///
    /// Reading the ids is I/O and runs here; checking every row against
    /// `keep` is CPU over the whole file, so it runs on the reader pool and
    /// leaves the tokio worker free for other queries' reads.
    async fn rows_where_id<K>(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        keep: K,
    ) -> Result<HashMap<SuperfileUri, Arc<RoaringBitmap>>, QueryError>
    where
        K: Fn(i128) -> bool + Send + Sync + 'static,
    {
        let keep = Arc::new(keep);
        let manifest = Arc::clone(self.manifest());
        let op_stats = self.op_stats.clone();
        self.fanout_candidate_bitmaps(superfiles, move |reader, entry| {
            let keep = Arc::clone(&keep);
            let manifest = Arc::clone(&manifest);
            let op_stats = op_stats.clone();
            async move {
                let stable_ids =
                    stable_ids_by_local_for_routing(&manifest, &entry, &reader, &op_stats).await?;
                run_on_pool(
                    Some(&manifest.options.reader_pool),
                    "allowed-row probe",
                    move || {
                        // Locals ascend, so the bitmap is appended to, never searched.
                        let kept = (0u32..)
                            .zip(stable_ids)
                            .filter_map(|(local, id)| keep(id).then_some(local));
                        RoaringBitmap::from_sorted_iter(kept)
                            .expect("invariant: local row numbers ascend")
                    },
                )
                .await
                .map_err(|e| QueryError::Internal(e.to_string()))
            }
        })
        .await
    }

    /// Run filtered vector fan-out from a precomputed allow-set (user or
    /// hidden, as selected by [`PreparedGlobalAllow::use_hidden_index`]).
    #[cfg(feature = "test-helpers")]
    pub async fn vector_hits_prepared_global_allow_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        prepared: &PreparedGlobalAllow,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        // Bench/test entry that bypasses the sync wrappers — apply the
        // cosine query calibration (#512) so measured scores match the
        // public path. (The pub(crate) twin is only reached from flows
        // that already calibrated at their own entry.)
        let query = calibrated_query(self, column, query);
        self.vector_hits_prepared_global_allow_inner(column, &query, k, options, prepared)
            .await
    }

    #[cfg(not(feature = "test-helpers"))]
    pub(crate) async fn vector_hits_prepared_global_allow_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        prepared: &PreparedGlobalAllow,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        self.vector_hits_prepared_global_allow_inner(column, query, k, options, prepared)
            .await
    }

    async fn vector_hits_prepared_global_allow_inner(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        prepared: &PreparedGlobalAllow,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        if k == 0 || prepared.allow_by_uri.is_empty() {
            return Ok(Vec::new());
        }
        if prepared.use_hidden_index {
            let vit = self.vector_index_table().ok_or_else(|| {
                QueryError::Internal("prepared hidden allow-set but no hidden index table".into())
            })?;
            let hidden_reader = vit.pinned_reader_with(self.op_stats.clone());
            let superfiles = hidden_reader
                .manifest()
                .get_all_superfiles_loaded()
                .await
                .map_err(QueryError::ManifestLoad)?;
            if superfiles.is_empty() {
                return Ok(Vec::new());
            }
            return hidden_reader
                .vector_fanout_over_superfiles(
                    superfiles,
                    column,
                    query,
                    k,
                    options,
                    Some(prepared.allow_by_uri.clone()),
                    None,
                )
                .await;
        }
        let superfiles = self
            .manifest()
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        if superfiles.is_empty() {
            return Ok(Vec::new());
        }
        self.vector_fanout_over_superfiles(
            superfiles,
            column,
            query,
            k,
            options,
            Some(prepared.allow_by_uri.clone()),
            None,
        )
        .await
    }

    /// Resolve a [`CandidatePlan`] to a per-superfile allow-set of matching
    /// `local_doc_id`s over the given vector-pruned `superfiles` — the
    /// boolean-plan analog of [`Self::candidate_bitmaps`] (which evaluates a
    /// single term match). `token_match` leaves are combined by `AND`/`OR`;
    /// superfiles whose plan matches no row are omitted so the caller skips
    /// them. Tombstoned rows are dropped by the shared `fanout` (a deleted
    /// row must never be a kNN candidate).
    ///
    /// The caller passes a plan that is bounded as lowered, and for a plan
    /// without a `LIKE` or range leaf `evaluate` therefore returns
    /// `Some(bitmap)` for every superfile — a `None` there is a planner bug
    /// and is reported as one. A `LIKE` leaf is bound per superfile: a token
    /// that widens past the dictionary cap in *this* superfile makes
    /// `evaluate` return `None` there. So does a range leaf on a superfile
    /// with no range index for the column, or one keyed by the column's
    /// earlier type. Either way the index constrains nothing for that
    /// superfile, so every one of its rows stays a kNN candidate — the
    /// `FilterExec` above the TVF re-applies the exact predicate. Treating
    /// it as the empty set would drop matching rows.
    async fn candidate_bitmaps_from_plan(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        plan: &CandidatePlan,
    ) -> Result<HashMap<SuperfileUri, Arc<RoaringBitmap>>, QueryError> {
        let eval = Arc::new(self.plan_evaluation(plan, superfiles).await?);
        self.fanout_candidate_bitmaps(superfiles, move |r, entry| {
            let eval = Arc::clone(&eval);
            async move { eval.set(&r, entry.superfile_id, SetSpace::Rows).await }
        })
        .await
    }

    /// [`Self::rank_scope_over`] over the superfiles `filters` may match.
    #[cfg(test)]
    pub(crate) async fn rank_scope(
        &self,
        filters: &[Expr],
        plan: &CandidatePlan,
    ) -> Result<RankScope, QueryError> {
        let superfiles = self.superfiles_a_where_may_match(filters, plan).await?;
        self.rank_scope_over(superfiles, plan).await
    }

    /// [`Self::candidate_scope`] for a ranked text search over `superfiles`, the ones its `WHERE`
    /// may match ([`Self::superfiles_a_where_may_match`]), where a superfile's set may be in blob
    /// ids, which the search checks without reading the doc-id map (hundreds of megabytes on a
    /// large superfile). A set is in blob ids when all of these hold, and in rows otherwise:
    /// - Every range leaf of `plan` holds every row of the superfile by its statistics, since a
    ///   range index gives rows; such a leaf bounds nothing there.
    /// - The blob reorders its documents; a blob in row order needs no map anyway.
    /// - The superfile has no deleted row, since deletes are rows.
    pub(crate) async fn rank_scope_over(
        &self,
        superfiles: Vec<Arc<SuperfileEntry>>,
        plan: &CandidatePlan,
    ) -> Result<RankScope, QueryError> {
        if superfiles.is_empty() {
            return Ok(RankScope::empty());
        }
        let allow = match plan {
            CandidatePlan::Unbounded => None,
            bounded => Some(self.admitted_from_plan(&superfiles, bounded).await?),
        };
        #[cfg(test)]
        self.inner_arc().pause_at(PausePoint::ScopeResolved).await;
        Ok(RankScope { superfiles, allow })
    }

    /// [`Self::candidate_bitmaps_from_plan`], with sets in blob ids as [`Self::rank_scope`] says.
    async fn admitted_from_plan(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        plan: &CandidatePlan,
    ) -> Result<HashMap<SuperfileUri, Admitted>, QueryError> {
        let eval = Arc::new(self.plan_evaluation(plan, superfiles).await?);
        self.fanout_candidate_sets(superfiles, move |r, entry, deleted| {
            let eval = Arc::clone(&eval);
            async move {
                let reorders = r.fts().is_some_and(|fts| fts.has_doc_map());
                let in_blob_ids = reorders && eval.plan.ranges_hold_every_row(&r);
                let set = match (in_blob_ids, deleted) {
                    (true, None) => Admitted::BlobIds(Arc::new(
                        eval.set(&r, entry.superfile_id, SetSpace::BlobIds).await?,
                    )),
                    (_, deleted) => {
                        let rows = eval.set(&r, entry.superfile_id, SetSpace::Rows).await?;
                        Admitted::Rows(Arc::new(live_rows(rows, deleted.as_deref())))
                    }
                };
                Ok((!set.is_empty()).then_some(set))
            }
        })
        .await
    }

    /// The state every superfile's evaluation of `plan` shares.
    async fn plan_evaluation(
        &self,
        plan: &CandidatePlan,
        superfiles: &[Arc<SuperfileEntry>],
    ) -> Result<PlanEvaluation, QueryError> {
        let plan = Arc::new(plan.clone());
        // The index's locations for the plan's terms let each superfile
        // resolve them from its postings alone.
        let locations = self.plan_locations(&plan, superfiles).await?;
        Ok(PlanEvaluation {
            branches: BranchesByWord::new(&plan, &locations),
            unbounded_is_legitimate: plan.may_evaluate_unbounded(),
            op_stats: self.op_stats.clone(),
            // A `LIKE` leaf's dictionary walk is CPU work: it runs on the reader
            // pool, not on the tokio worker driving this fan-out.
            reader_pool: Arc::clone(&self.manifest().options.reader_pool),
            locations,
            plan,
            budget: Arc::clone(&self.manifest().options.connection_memory_budget),
        })
    }

    /// Fan out over `superfiles`, resolve matching `local_doc_id`s per
    /// superfile via `doc_ids`, subtract tombstones, and drop empties.
    async fn fanout_candidate_bitmaps<F, Fut>(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        doc_ids: F,
    ) -> Result<HashMap<SuperfileUri, Arc<RoaringBitmap>>, QueryError>
    where
        F: Fn(Arc<SuperfileReader>, Arc<SuperfileEntry>) -> Fut + Send + Sync + Clone + 'static,
        Fut: Future<Output = Result<RoaringBitmap, QueryError>> + Send,
    {
        self.fanout_candidate_sets(superfiles, move |r, entry, deleted| {
            let doc_ids = doc_ids.clone();
            async move {
                let live = live_rows(doc_ids(r, entry).await?, deleted.as_deref());
                Ok((!live.is_empty()).then(|| Arc::new(live)))
            }
        })
        .await
    }

    /// Fan out over `superfiles` and build each one's set with `set_of`, which is given the
    /// superfile's deleted rows (`None` if none). A `None` set means empty and is dropped.
    async fn fanout_candidate_sets<T, F, Fut>(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        set_of: F,
    ) -> Result<HashMap<SuperfileUri, T>, QueryError>
    where
        T: Send + 'static,
        F: Fn(Arc<SuperfileReader>, Arc<SuperfileEntry>, Option<Arc<RoaringBitmap>>) -> Fut
            + Send
            + Sync
            + Clone
            + 'static,
        Fut: Future<Output = Result<Option<T>, QueryError>> + Send,
    {
        let units: Vec<(Arc<SuperfileEntry>, ())> =
            superfiles.iter().map(|e| (Arc::clone(e), ())).collect();
        let body = move |r: Arc<SuperfileReader>,
                         entry: Arc<SuperfileEntry>,
                         tombstone_cache: Option<Arc<SidecarCache>>,
                         now: Instant,
                         _: ()| {
            let set_of = set_of.clone();
            async move {
                let deleted = match &tombstone_cache {
                    Some(cache) => dispatch::tombstone_deny_set(cache, entry.superfile_id, now)?,
                    None => None,
                };
                let uri = entry.uri;
                Ok((uri, set_of(r, entry, deleted).await?))
            }
        };
        let sets: Vec<(SuperfileUri, Option<T>)> =
            dispatch::fanout_with(self, units, true, ReadIntent::Stream, body).await?;
        Ok(sets
            .into_iter()
            .filter_map(|(uri, set)| Some((uri, set?)))
            .collect())
    }
    /// kNN over every user superfile: the search before the first drain,
    /// when the hidden vector index holds nothing yet.
    async fn vector_search_user_table_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let manifest = self.manifest();
        let superfiles = manifest
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        if superfiles.is_empty() {
            return Ok(Vec::new());
        }
        self.fanout_vector_clusters(&superfiles, column, query, k, options)
            .await
    }

    /// Global fine-centroid ranking over hidden coverage plus undrained user
    /// deltas, merged by stable identity.
    pub(crate) async fn vector_search_global_index_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let Some(vit) = self.vector_index_table() else {
            // A configured+materialized hidden index that failed to open is
            // present-but-broken: fail loud rather than silently brute-scanning
            // the user table (which would hide corruption and, if drained rows
            // were ever reclaimed, return incomplete results). A genuinely absent
            // index (never configured, or pre-first-drain) falls back.
            if let Some(reason) = self.hidden_index_open_error() {
                return Err(QueryError::Internal(format!(
                    "hidden vector index present but failed to open: {reason}"
                )));
            }
            return self
                .vector_search_user_table_async(column, query, k, options)
                .await;
        };

        // Refresh the hidden view before pinning it, so its drained watermark is
        // as recent as the user view it is compared against.
        vit.ensure_fresh_async().await;
        // Wave 1: search the pinned hidden slow state and load any user parts
        // known to be newer than this exact hidden residency watermark.
        let hidden_reader = vit.pinned_reader_with(self.op_stats.clone());
        let hidden_manifest = Arc::clone(hidden_reader.manifest());
        let drained = hidden_manifest.get_drained_ranges();
        let hidden_entries = hidden_manifest
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        let hidden_search = async {
            if hidden_entries.is_empty() {
                Ok(Vec::new())
            } else {
                hidden_reader
                    .fanout_vector_clusters(&hidden_entries, column, query, k, options)
                    .await
            }
        };
        let fast_state = async {
            hidden_reader
                .hidden_deleted_ids()
                .map_err(|error| QueryError::Internal(error.to_string()))
        };
        let user_parts = self.manifest().get_undrained_superfiles_loaded(&drained);
        // Three concurrent legs, one span each: which one the query waited on
        // is the question a slow vector search asks first.
        let phases = self.phase_spans();
        let hidden_search = hidden_search.instrument(trace::phase(phases, || {
            detail_span!("vector.hidden", superfiles = hidden_entries.len())
        }));
        let fast_state =
            fast_state.instrument(trace::phase(phases, || detail_span!("vector.delete_state")));
        let user_parts =
            user_parts.instrument(trace::phase(phases, || detail_span!("vector.user_parts")));
        let (hidden_hits, deleted, user_entries) = join!(hidden_search, fast_state, user_parts);
        let mut hidden_hits = hidden_hits?;
        let deleted = deleted?;
        let user_entries = user_entries.map_err(QueryError::ManifestLoad)?;

        // Wave 2 only when the resident user list identifies files newer than
        // the hidden watermark.
        let mut user_hits = if user_entries.is_empty() {
            Vec::new()
        } else {
            self.fanout_vector_clusters(&user_entries, column, query, k, options)
                .instrument(trace::phase(phases, || {
                    detail_span!("vector.user_delta", superfiles = user_entries.len())
                }))
                .await?
        };
        let refill_cap = k.saturating_add(deleted.len()).max(k);
        let mut requested = k;
        loop {
            let mut combined = top_k_ascending(vec![hidden_hits, user_hits], requested);
            if let Some(hit) = combined.iter().find(|hit| hit.stable_id.is_none()) {
                return Err(QueryError::Internal(format!(
                    "hit {:?}/{} missing stable _id before combined delete filtering",
                    hit.superfile, hit.local_doc_id
                )));
            }
            let live = combined
                .iter()
                .filter(|hit| {
                    hit.stable_id
                        .is_some_and(|id| deleted.binary_search(&id).is_err())
                })
                .count();
            // Deletes shrink the candidate pool in two places: a deleted id
            // can still occupy a combined slot (identity-filtered right
            // here), or the per-superfile tombstone filter inside the
            // fan-out already dropped it and the slot is simply missing.
            // Either way, while the live prefix is short and deletes exist,
            // grow the request toward the cap instead of returning an
            // underfull top-k while more live rows exist. When the table has
            // no deletes this stays the zero-extra-work fast path.
            let deleted_occupies_top_k = live < k && !deleted.is_empty();
            if !deleted_occupies_top_k || requested >= refill_cap {
                combined.retain(|hit| {
                    hit.stable_id
                        .is_some_and(|id| deleted.binary_search(&id).is_err())
                });
                combined.truncate(k);
                return Ok(combined);
            }

            // Each refill reruns the fan-out over every superfile, so size it
            // from how many of the last round's hits were live: a top-k
            // buried under deletes refills in a round or two. It always
            // grows, so the loop reaches the cap.
            requested = next_want(k, requested, live, refill_cap);
            #[cfg(test)]
            REFILL_REQUESTS.with_borrow_mut(|requests| requests.push(requested));
            let hidden_retry = async {
                if hidden_entries.is_empty() {
                    Ok(Vec::new())
                } else {
                    hidden_reader
                        .fanout_vector_clusters(&hidden_entries, column, query, requested, options)
                        .await
                }
            };
            let user_retry = async {
                if user_entries.is_empty() {
                    Ok(Vec::new())
                } else {
                    self.fanout_vector_clusters(&user_entries, column, query, requested, options)
                        .await
                }
            };
            let (next_hidden, next_user) = async { join!(hidden_retry, user_retry) }
                .instrument(trace::phase(phases, || {
                    detail_span!("vector.refill", requested = requested)
                }))
                .await;
            hidden_hits = next_hidden?;
            user_hits = next_user?;
        }
    }

    /// Default async vector kernel — routes through the global hidden index
    /// when present (`vector_hits`, bare `vector_search` TVF).
    pub(crate) async fn vector_search_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        // SQL exec enters here without passing the sync wrappers — apply
        // the same cosine query calibration (#512) at this seam.
        let query = calibrated_query(self, column, query);
        self.vector_search_global_index_async(column, &query, k, options)
            .await
    }
}

/// Cosine queries normalize once at each entry seam (#512): ranking is
/// query-norm-invariant (the rerank kernel divides by the per-DOC norm),
/// but a non-unit query scales every returned score by its own norm —
/// normalizing keeps scores calibrated cosine. Other metrics pass
/// through untouched; unit queries are a fp-noise no-op. The seams are
/// chosen so every caller path crosses exactly one: the sync wrappers
/// (`vector_search`/`vector_hits`), the SQL exec arms
/// (`vector_search_async`, `vector_hits_filtered_by_plan`,
/// `vector_hits_within_scope`), the hybrid
/// path (`hybrid_search_async`), and the test-helpers allow-set entry.
pub(crate) fn calibrated_query<'q>(
    reader: &SupertableReader,
    column: &str,
    query: &'q [f32],
) -> Cow<'q, [f32]> {
    let cosine = reader
        .options()
        .vector_columns
        .iter()
        .any(|c| c.column == column && c.metric == Metric::Cosine);
    calibrated_query_for(cosine, query)
}

/// The metric-independent half of [`calibrated_query`]: normalize iff the
/// column's metric is cosine. Split out so the contract — cosine
/// normalizes, every other metric passes through by reference — is
/// directly unit-testable without a reader fixture.
fn calibrated_query_for(cosine: bool, query: &[f32]) -> Cow<'_, [f32]> {
    if cosine {
        let mut q = query.to_vec();
        normalize(&mut q);
        Cow::Owned(q)
    } else {
        Cow::Borrowed(query)
    }
}

impl SupertableReader {
    pub fn vector_search(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        filter: Option<VectorFilter<'_>>,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, QueryError> {
        self.check_projection(projection)?;

        let query = calibrated_query(self, column, query);
        let query: &[f32] = &query;
        // Mark a foreground query in flight so background cache-fills yield
        // S3 bandwidth to it; released when this query returns.
        let _fg = crate::supertable::reader_cache::disk::ForegroundQueryGuard::enter();
        self.block_on(async {
            let hits = match filter {
                None => {
                    self.vector_search_global_index_async(column, query, k, options)
                        .await?
                }
                Some(f) => {
                    self.vector_hits_filtered_async(column, query, k, options, f)
                        .await?
                }
            };
            let id_column = self.options().id_column.as_str();
            // Guarded on every hit carrying a stamp: a superfile entry with
            // no row-id base stamps `stable_id: None` (`dispatch.rs`), and
            // `hits_id_score_batch` treats that as an upstream bug. Falling
            // through resolves the id by placement instead of failing the
            // query.
            if free_columns_unambiguous(&self.options().schema, id_column)
                && let Some(indices) = id_score_projection_indices(projection, id_column)
                && hits.iter().all(|hit| hit.stable_id.is_some())
            {
                let batch = hits_id_score_batch(self, &hits)?
                    .project(&indices)
                    .map_err(|e| QueryError::Internal(e.to_string()))?;
                return Ok(vec![batch]);
            }
            let resolve = async {
                let hits = user_placement_for_scalar_resolve(self, &hits).await?;
                resolve_hits_named(self, &hits, projection).await
            };
            let batch = resolve
                .instrument(detail_span!("search.resolve", hits = hits.len()))
                .await?;
            Ok(vec![batch])
        })
    }

    pub fn vector_hits(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        filter: Option<VectorFilter<'_>>,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let query = calibrated_query(self, column, query);
        let query: &[f32] = &query;
        // Mark a foreground query in flight so background cache-fills yield
        // S3 bandwidth to it; released when this query returns.
        let _fg = crate::supertable::reader_cache::disk::ForegroundQueryGuard::enter();
        match filter {
            None => self.block_on(self.vector_search_global_index_async(column, query, k, options)),
            Some(f) => self.block_on(self.vector_hits_filtered_async(column, query, k, options, f)),
        }
    }
}

/// A bounded [`CandidatePlan`], plus what its evaluation shares across superfiles.
struct PlanEvaluation {
    plan: Arc<CandidatePlan>,
    branches: BranchesByWord,
    /// Whether the plan may bound nothing in a superfile (see
    /// [`SupertableReader::candidate_bitmaps_from_plan`]).
    unbounded_is_legitimate: bool,
    op_stats: Option<Arc<OpStatsCollector>>,
    reader_pool: Arc<ThreadPool>,
    locations: PlanLocations,
    budget: Arc<ConnectionMemoryBudget>,
}

impl PlanEvaluation {
    /// The plan's set in superfile `r`, in `space`; every document when the plan bounds none
    /// there.
    async fn set(
        &self,
        r: &SuperfileReader,
        superfile: Uuid,
        space: SetSpace,
    ) -> Result<RoaringBitmap, QueryError> {
        let located = IndexedSuperfile {
            locations: &self.locations,
            superfile,
        };
        let plan = self.plan.for_superfile(&self.branches, located, u64::MAX);
        let memos = memos_for_plan(r, &plan, &self.locations, superfile).await;
        // A `LIKE` leaf's expansion and the match share one dictionary read while the
        // budget has room.
        let (bitmap, work) = plan
            .evaluate_in(
                space,
                r,
                Some(&self.reader_pool),
                &memos,
                &QueryDict::with_budget(&self.budget),
            )
            .await
            .map_err(QueryError::from)?;
        // The SQL predicate's posting walks, summed across the
        // plan tree: the pushdown leg of the vector or text search TVF.
        work.add_to(self.op_stats.as_deref());
        match bitmap {
            Some(bitmap) => Ok(bitmap),
            None if self.unbounded_is_legitimate => {
                let mut all = RoaringBitmap::new();
                all.insert_range(0..r.n_docs() as u32);
                Ok(all)
            }
            None => Err(QueryError::Internal(
                "bounded CandidatePlan evaluated to Unbounded — planner bug".into(),
            )),
        }
    }
}

/// `rows` without the `deleted` ones.
fn live_rows(mut rows: RoaringBitmap, deleted: Option<&RoaringBitmap>) -> RoaringBitmap {
    if let Some(deleted) = deleted {
        rows -= deleted;
    }
    rows
}

/// Merge per-superfile hits and return the top-k by *ascending*
/// distance (smallest = closest). Uses a max-heap of size k so
/// we never sort more than k elements — O(S·k·log k) instead of
/// O(S·k·log(S·k)) for the full-sort approach.
/// Probe cap for the UNDRAINED user tail.
///
/// A stamped width law wins outright, any metric: the tail's rows come
/// from the same distribution the drain measured (cell assignment uses
/// the same grid), so a table stamped 1..1 reads its delta at one cell
/// and a diffuse table reads its delta at its own measured width —
/// never a blanket constant that ignores the stamp the table already
/// carries (measured: the blanket cap read a stamped-1..1 synthetic
/// table's delta at 12 user GETs post-delta, for zero recall).
///
/// With no stamp yet, nothing has measured this table's geometry:
/// cosine falls back to the bounded [`UNDRAINED_CELL_NPROBE_MAX`]
/// (real cosine embeddings collapse at one cell — recall@10 0.367 at
/// 200K, 0.623 at 9.4M Cohere), and every other metric keeps the
/// one-cell default — the near-tie window (`τ = d*·(1+slack)`) is
/// metric-sensitive, and under L2 it admits second cells on decisive
/// geometry (measured +100% warm p90 on synthetic l2sq for zero
/// recall gain).
fn undrained_nprobe_max(stamped_width: Option<usize>, metric: Metric) -> usize {
    match stamped_width {
        Some(width) => width.max(1),
        None if metric == Metric::Cosine => UNDRAINED_CELL_NPROBE_MAX,
        None => CellRoutingParams::default().nprobe_max,
    }
}

/// The rerank-law multiplier for this query, or `None` to keep the
/// caller's options untouched. `Some` only when ALL of: the query runs
/// on the hidden vector-index table, it is unfiltered (filtered queries
/// keep their own budget model), the caller set no `rerank_mult` (caller
/// intent always wins, exactly as a caller `nprobe` wins over the width
/// law), and the manifest carries a calibrated rerank point at this `k`.
/// The measured global survivor budget is expressed as the equivalent
/// multiplier so the divided cold budget and the global shortlist cap
/// both inherit it through `resolve`.
fn rerank_mult_from_law(
    hidden_vector_index: bool,
    filtered: bool,
    caller_rerank_mult: Option<usize>,
    hidden_routing: Option<&CellRoutingParams>,
    k: usize,
) -> Option<usize> {
    if !hidden_vector_index || filtered || caller_rerank_mult.is_some() {
        return None;
    }
    hidden_routing
        .and_then(|r| r.rerank_for_k_at(k))
        .map(|n| n.div_ceil(k.max(1)).max(1))
}

/// One shared width override on top of the per-branch base routing:
/// explicit caller `nprobe` pins the cell sweep width on every branch —
/// an override is honored, never discarded — and with no override a
/// drain-calibrated law width pins the same way. Returns the engaged
/// `sweep_width` (drives the per-sweep rerank-budget divide and the
/// per-fragment fine gating downstream), `None` when nothing pinned.
///
/// Depth rides the width on the UNFILTERED path, for the pin exactly as
/// for the law: the law's coverage numbers assume a probed cell is read
/// in full (measured: half-depth caps recall at 0.964 where full depth
/// reaches 0.995), and a caller-widened sweep at the persisted
/// fine-first depth contributes only each cell's first runs — measured
/// ~0.83 recall@100 on Cohere-1M REGARDLESS of width, a dial that
/// widened without deepening. The per-fragment gate still clamps to
/// each fragment's real run count. FILTERED splits by arm: the LAW arm
/// serves filtered exactly like unfiltered — same pin, same whole-cell
/// depth (measured filtered recall@10 0.630 -> 0.993 on Cohere-9.4M) —
/// while an explicit caller `nprobe` on a filtered query pins the width
/// but returns `None` without lifting depth, so no sweep engages: a
/// sparse allow-set's shortlist divided across caller-widened cells
/// starves at the persisted fine floor. `populated_cells` clamps the
/// width the budget divide splits by — never more than the cells that
/// actually carry postings.
fn apply_width_pin(
    routing: &mut CellRoutingParams,
    caller_nprobe: Option<usize>,
    law_width: Option<usize>,
    filtered: bool,
    populated_cells: usize,
) -> Option<usize> {
    if let Some(nprobe) = caller_nprobe {
        routing.nprobe_min = nprobe;
        routing.nprobe_max = nprobe;
        if filtered {
            return None;
        }
        routing.fine_nprobe = usize::MAX;
        Some(nprobe.clamp(1, populated_cells))
    } else if let Some(width) = law_width {
        routing.nprobe_min = width;
        routing.nprobe_max = width;
        routing.fine_nprobe = usize::MAX;
        Some(width.min(populated_cells))
    } else {
        None
    }
}

/// The deferred-rerank plan's global shortlist budget. Phase C's selection
/// cap and the canonical priced rerank-row count both derive from this one
/// formula so the two can never drift: `(k + replica_overhead) x
/// rerank_mult`, scaled by served-cells-over-stamped-width when the LAW's
/// budget (not an explicit caller request) is serving a widened sweep.
fn deferred_shortlist_limit(
    k: usize,
    replica_overhead: usize,
    rerank_mult: usize,
    law_rerank_served: bool,
    caller_nprobe: bool,
    served_cells_over_width: (usize, usize),
) -> usize {
    let base = k
        .saturating_add(replica_overhead)
        .saturating_mul(rerank_mult);
    if law_rerank_served && !caller_nprobe {
        let (served, stamped_width) = served_cells_over_width;
        // Total over a degenerate zero stamp: the law path never
        // produces one today ((1, 1) default, `.max(1)` at assignment),
        // but a plain helper must not be able to panic.
        base.saturating_mul(served).div_ceil(stamped_width.max(1))
    } else {
        base
    }
}

/// Global-fine exact-rerank shortlist size: at least `k * rerank_mult`, at
/// least [`GLOBAL_FINE_SHORTLIST_POOL_PCT`] of the pool. One helper so the
/// warm rerank path and its test size the cut the same way. Call site has the
/// why-uncapped reasoning (#821).
fn global_fine_shortlist_limit(k: usize, rerank_mult: usize, pool_len: usize) -> usize {
    k.saturating_mul(rerank_mult)
        .max(pool_len.saturating_mul(GLOBAL_FINE_SHORTLIST_POOL_PCT) / 100)
}

/// Deterministic global shortlist selection for deferred-rerank width
/// sweeps: keep the `limit` best 1-bit estimates pooled across every
/// scanned unit, plus each scanned (unit, cell)'s `cell_floor` best.
/// Higher estimate = better; ties break on (unit, cell, pos, did), a
/// total order, so the KEPT SET is insertion-order independent across
/// concurrent scans. O(n) partition, not a sort — the winners need no
/// internal order (phase C regroups by unit and the rerank is exact).
fn select_global_shortlist(
    mut pooled: Vec<(usize, ScanCandidate)>,
    limit: usize,
    cell_floor: usize,
) -> Vec<(usize, ScanCandidate)> {
    let cmp = |a: &(usize, ScanCandidate), b: &(usize, ScanCandidate)| {
        b.1.estimate.total_cmp(&a.1.estimate).then_with(|| {
            (a.0, a.1.cell_idx, a.1.pos, a.1.did).cmp(&(b.0, b.1.cell_idx, b.1.pos, b.1.did))
        })
    };
    if pooled.len() <= limit {
        return pooled;
    }
    // Per-cell floor: every scanned (unit, cell) keeps its `cell_floor`
    // best candidates REGARDLESS of the global competition. The floored
    // core is monotone by construction — a candidate admitted by its own
    // cell's floor cannot be evicted by far cells' 1-bit false positives —
    // which FLOORS the worst case rather than proving end-to-end
    // monotonicity: a candidate ranked below its cell's floor but inside
    // the global pool (a band that grows with `rerank_mult`) keeps the
    // pooled selection's width-blind behavior. Without the floor that
    // band is the WHOLE selection, and recall inverts as nprobe grows
    // (measured at 10M on the post-split grid: 0.994 at nprobe=2 falling
    // to 0.388 at all cells). The floor is `k` at the call site: even if
    // the entire true top-k lives in one cell, that cell's floor carries
    // it. Cost is bounded and linear: at most `cells x cell_floor` extra
    // survivors for the exact rerank.
    //
    // The floor selects in place on the pool's per-cell grouping, BEFORE
    // the global cut permutes it: each unit's scan emits its cells as
    // contiguous blocks (cells complete independently and append whole;
    // completion order varies, contiguity does not), so one boundary
    // walk partitions each group to its `cell_floor` best — no keys, no
    // hashing, no extra streaming passes. An earlier form grouped the
    // post-cut tail with HashMap<(unit, cell), Vec<idx>>; SipHash over
    // the few-hundred-thousand-candidate tail cost ~7 ms of a 19.8 ms
    // Cohere-1M k=100 query, several times the floored rows' whole
    // rerank. If grouping is ever violated (one cell split across R
    // runs), each run keeps its own floor-best — a SUPERSET of the
    // guarantee, never fewer survivors: recall-safe, cost bounded by
    // R x cell_floor.
    let mut floor_keep: Vec<(usize, ScanCandidate)> = Vec::new();
    if cell_floor > 0 {
        let mut start = 0;
        while start < pooled.len() {
            let (si, cell) = (pooled[start].0, pooled[start].1.cell_idx);
            let mut end = start + 1;
            while end < pooled.len() && pooled[end].0 == si && pooled[end].1.cell_idx == cell {
                end += 1;
            }
            let group = &mut pooled[start..end];
            if group.len() > cell_floor {
                group.select_nth_unstable_by(cell_floor, cmp);
                floor_keep.extend_from_slice(&group[..cell_floor]);
            } else {
                floor_keep.extend_from_slice(group);
            }
            start = end;
        }
    }
    // Global cut: O(n) partition puts the pooled top-`limit` in the
    // prefix (unordered — phase C regroups by unit and the rerank is
    // exact, so the winners need no internal order).
    pooled.select_nth_unstable_by(limit, cmp);
    pooled.truncate(limit);
    if floor_keep.is_empty() {
        return pooled;
    }
    // Kept set = global prefix ∪ per-cell floor picks. The two overlap
    // heavily (a cell's best are usually global winners), so dedup by
    // the total-order identity key — both sets are shortlist-scale
    // (~limit + cells x cell_floor keys), not pool-scale, so this is the
    // one place hashing stays cheap.
    let kept: HashSet<(usize, usize, u32, u32)> = pooled
        .iter()
        .map(|(si, c)| (*si, c.cell_idx, c.pos, c.did))
        .collect();
    for (si, cand) in floor_keep {
        if !kept.contains(&(si, cand.cell_idx, cand.pos, cand.did)) {
            pooled.push((si, cand));
        }
    }
    pooled
}

fn top_k_ascending(per_superfile: Vec<Vec<SuperfileHit>>, k: usize) -> Vec<SuperfileHit> {
    // Total order over hits: distance ascending, then the unique
    // `(superfile, local_doc_id)` key, then `stable_id`. The tie-break makes
    // the kept set deterministic when scores are equal (common when many rows
    // share a direction) — otherwise the k-boundary among ties would be
    // resolved by heap feed order (HashMap iteration + fan-out completion),
    // which varies run to run. Tie order never affects recall: equal-distance
    // rows are interchangeable. The `stable_id` leg is load-bearing for graph
    // (hnsw) hits: they carry no `(superfile, local_doc_id)` (both nil/0), so
    // without it every equal-distance graph hit compares Equal and the
    // k-boundary among them would again be nondeterministic.
    fn hit_order(a: &SuperfileHit, b: &SuperfileHit) -> Ordering {
        a.score
            .partial_cmp(&b.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.superfile.cmp(&b.superfile))
            .then_with(|| a.local_doc_id.cmp(&b.local_doc_id))
            .then_with(|| a.stable_id.cmp(&b.stable_id))
    }

    #[derive(PartialEq)]
    struct MaxByScore(SuperfileHit);
    impl Eq for MaxByScore {}
    impl PartialOrd for MaxByScore {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for MaxByScore {
        fn cmp(&self, other: &Self) -> Ordering {
            hit_order(&self.0, &other.0)
        }
    }

    // Boundary replicas are stored in different hidden cell superfiles but carry
    // the same user `_id` in `stable_id`. Collapse them before the top-k heap so
    // one logical row cannot occupy multiple result slots. On a score tie the
    // smaller `(superfile, local_doc_id)` wins, so the survivor is deterministic.
    // User-table hits without `stable_id` pass through unchanged.
    let mut best_by_id: HashMap<i128, SuperfileHit> = HashMap::new();
    let mut passthrough = Vec::new();
    for hit in per_superfile.into_iter().flatten() {
        if let Some(id) = hit.stable_id {
            best_by_id
                .entry(id)
                .and_modify(|existing| {
                    if hit_order(&hit, existing) == Ordering::Less {
                        *existing = hit;
                    }
                })
                .or_insert(hit);
        } else {
            passthrough.push(hit);
        }
    }

    // Max-heap keyed by `hit_order`: the peek is the current worst (largest
    // distance, largest tie-break key). Keep the k smallest under that total
    // order, evicting the worst when a strictly-better candidate arrives — so
    // the kept set is independent of insertion order.
    let mut heap = BinaryHeap::with_capacity(k + 1);
    for hit in best_by_id.into_values().chain(passthrough) {
        if heap.len() < k {
            heap.push(MaxByScore(hit));
        } else if let Some(worst) = heap.peek()
            && hit_order(&hit, &worst.0) == Ordering::Less
        {
            heap.pop();
            heap.push(MaxByScore(hit));
        }
    }
    let mut result: Vec<SuperfileHit> = heap.into_iter().map(|m| m.0).collect();
    result.sort_unstable_by(hit_order);
    result
}

impl Supertable {
    /// Single-column vector kNN search over the current snapshot,
    /// returning Arrow rows nearest-first (distance score, smaller is
    /// nearer).
    ///
    /// `score` is a distance (`0.0` = perfect match) — the opposite
    /// direction from [`Supertable::bm25_search`]'s similarity. Fuse the
    /// two with [`Supertable::hybrid_search`], not by raw score.
    ///
    /// Pins a fresh reader (applying the read-consistency policy), runs
    /// the IVF fan-out, and resolves the top-`k` nearest hits to Arrow
    /// rows.
    ///
    /// `projection` selects output columns by name (any of `_id`, the
    /// visible scalar columns, or the trailing `score`); `None` returns
    /// the engine-native result — `_id` + `score` only. Only the
    /// projected scalar columns are decoded — kNN is usually a
    /// retrieval step, so materializing row data is an explicit opt-in
    /// by column name for the hits you keep.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_array::{FixedSizeListArray, Float32Array, RecordBatch};
    /// # use infino::arrow_array::types::Float32Type;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec, Metric};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new(
    /// #     "emb",
    /// #     DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 16),
    /// #     false,
    /// # )]));
    /// # let vecs = db.create_table("vecs", schema.clone(), IndexSpec::new().vector("emb", 16, Metric::Cosine))?;
    /// # let mut data = vec![0.0f32; 16]; data[0] = 1.0;
    /// # let col = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vec![Some(data.iter().copied().map(Some).collect::<Vec<_>>())], 16);
    /// # vecs.append(&RecordBatch::try_new(schema, vec![Arc::new(col)])?, None)?;
    /// # let mut query = vec![0.0f32; 16]; query[0] = 1.0;
    /// // Bare call → `_id` + `score`, no scalar decode:
    /// let hits = vecs.vector_search("emb", &query, 10, None, None)?;
    /// assert_eq!(hits[0].num_columns(), 2);
    /// // Explicit projection names the same columns (scalar columns,
    /// // when present, materialize row data):
    /// let rows = vecs.vector_search(
    ///     "emb",
    ///     &query,
    ///     10,
    ///     None,
    ///     Some(&["_id", "score"]),
    /// )?;
    /// assert!(rows.iter().map(|b| b.num_rows()).sum::<usize>() >= 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(
        feature = "detailed-tracing",
        // The empty fields are the read's outcome, filled once it has run;
        // see `CloseOut`.
        tracing::instrument(skip_all, fields(
            column = column,
            k = k,
            dim = query.len(),
            role = self.role().as_str(),
            origin = OpOrigin::Query.as_str(),
            rows_out = tracing::field::Empty,
            kernel_cpu_ns = tracing::field::Empty,
            planned_read_ranges = tracing::field::Empty,
            vector_cells_scanned = tracing::field::Empty,
            vector_candidates_scanned = tracing::field::Empty,
            vector_rows_reranked = tracing::field::Empty,
            rows_materialized = tracing::field::Empty,
            store_heads = tracing::field::Empty,
            store_gets = tracing::field::Empty,
            store_get_bytes = tracing::field::Empty,
            store_bg_gets = tracing::field::Empty,
            store_bg_get_bytes = tracing::field::Empty,
        ))
    )]
    pub fn vector_search(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        filter: Option<VectorFilter<'_>>,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, crate::InfinoError> {
        let close_out = self.close_out();
        let batches = self
            .reader()?
            .vector_search(column, query, k, options, filter, projection)
            .map_err(crate::InfinoError::from)
            .map_err(|e| e.with_context("vector_search", None))?;
        close_out.finish_batches(&batches);
        Ok(batches)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        borrow::Cow,
        collections::{BTreeMap, BTreeSet, HashMap, HashSet},
        f32::consts::FRAC_PI_2,
        fs, mem,
        ops::Range,
        path::Path,
        sync::{
            Arc, Mutex as StdMutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };

    use arrow::array::Array;
    use async_trait::async_trait;
    use bytes::Bytes;
    use datafusion::prelude::{col, lit};
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use roaring::RoaringBitmap;

    use super::{
        IndexOutcome, graph_rerank_mult, graph_rerank_rows_per_cluster, graph_rerank_shortlist,
        publish_centroid_router_section, router_key,
    };
    use crate::{
        superfile::{
            fts::reader::Bm25SearchOptions,
            vector::hnsw::{Fp32Scorer, Hnsw, HnswParams},
        },
        supertable::{
            manifest::ScalarStats,
            query::{
                fine_graph_cache::{FineNodeKey, GraphRole},
                fine_graph_store::{GraphBase, GraphHead, GraphStep, KeyedGraph},
            },
            schema::FieldId,
            slow_vector_state::{CentroidSection, fetch_resident_index_blob, storage_path},
        },
        test_helpers::fid,
    };

    /// Cosine columns normalize the query; every other metric passes the
    /// caller's slice through untouched, by reference (no copy, no scale).
    #[test]
    fn calibrated_query_normalizes_cosine_only() {
        let q = [3.0f32, 4.0];
        let cos = calibrated_query_for(true, &q);
        assert!((cos[0] - 0.6).abs() < 1e-6);
        assert!((cos[1] - 0.8).abs() < 1e-6);
        let non_cos = calibrated_query_for(false, &q);
        assert!(matches!(non_cos, Cow::Borrowed(_)));
        assert_eq!(&*non_cos, &q[..]);
    }
    use arrow_array::{
        Decimal128Array, FixedSizeListArray, Float32Array, LargeStringArray, RecordBatch,
    };
    use arrow_schema::{DataType, Field, Schema};

    use super::{
        CellLayout, CentroidRouterGraph, GappedPlacementIndex, IndexUnavailable, NodeClusters,
        RABITQ_ADMIT_CELL_SHORTLIST_MIN, REFILL_REQUESTS, ReadIntent, SCORE_COLUMN, ScanCandidate,
        VectorFilter, VectorSearchOptions, admit_extension_round, admit_shortlist_window,
        allowed_cells, apply_width_pin, assemble_flat_sections, assemble_hnsw_sections,
        build_centroid_router, calibrated_query_for, cell_layout, cell_passes, cell_row_ranges,
        cells_ranked_by_fine_score, centroid_content_id, centroid_router_from_stored,
        centroid_router_walk, decode_centroid_router_section, dispatch,
        encode_centroid_router_section, filtered_k, filtered_route_k, free_column_slot,
        free_columns_unambiguous, gate_fine_candidates_by_fragment, gfc_prepare_for_metric,
        gfc_unit_normalize, hidden_hits_user_ids, hits_for_pass_rate, id_score_projection_indices,
        id_values_from_batch, indexed_rows_outside, is_hidden_vector_manifest,
        law_floor_serve_selection, law_read_rows, lookup_user_placements_by_id,
        lookup_user_placements_in, matching_cell_clusters, matching_rows_by_cell, next_check_want,
        open_reader_from_options, postings_by_cell_from_summaries, read_ids_for_locals,
        rerank_mult_from_law, score_fine_candidates, select_global_shortlist, spread_row_hits,
        take_rows_byte_source, union_cell_selection, wave_read_rows,
    };
    use crate::{
        BoolMode, InfinoError,
        config::{CompactionSettings, OptimizeOptions},
        superfile::{
            BytesLazyByteSource, LazyByteSource, LazyByteSourceError, SuperfileReader,
            builder::{BuilderOptions, FtsConfig, SuperfileBuilder, VectorConfig},
            error::{ReadError, VectorError},
            format::{footer::read_kv_metadata, kv},
            ids::{with_damaged_id_block, with_shifted_id_block},
            vector::{
                distance::Metric,
                flat::Sq4FlatIndex,
                hnsw::{PayloadKind, encode_resident_envelope},
                layout::VectorLayout,
                rerank_codec::RerankCodec,
            },
        },
        supertable::{
            Supertable, SupertableOptions,
            error::QueryError,
            manifest::{
                CellVectorSummary, ClusterCentroids, ManifestSnapshot, VectorSummary,
                list::{CellRoutingParams, PartitionStrategy},
            },
            options::Consistency,
            query::vector::global_fine_shortlist_limit,
            reader_cache::{ReaderCacheError, SuperfileReaderCache},
            slow_vector_state::{ResidentIndexKind, write_resident_index_blob},
            writer::{recalibrate_probe_laws, split_overflow_cell},
        },
        test_helpers::{
            distinct_unit_vectors, lazy_disk_cache_without_promotion, lazy_foreground_disk_cache,
        },
    };

    /// Drive an async future to completion on a throwaway current-thread
    /// runtime. Used only for the single-superfile `SuperfileReader`
    /// oracle, whose search surface is async-only; the supertable
    /// reader's own search methods are sync and need no runtime here.
    fn block_on<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(fut)
    }

    /// Multi-threaded runtime driver, for futures that reach `spawn_blocking` /
    /// `block_in_place` (the storage reader-open + graph-section fetch paths).
    fn block_on_mt<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(fut)
    }

    /// The eager centroid-router build's gating predicate + column pick. The
    /// process-global router config can't be flipped per-test, so this drives
    /// the pure selector `refresh_centroid_router_cache` delegates to directly:
    /// it must gate off unless the router is fully enabled, and otherwise pick
    /// the FIRST vector column regardless of metric (the router scores
    /// per-metric now, so a NegDot/L2Sq column is eligible — no cosine filter).
    #[test]
    fn select_eager_router_column_gates_and_picks_first_column() {
        use super::select_eager_router_column;
        use crate::config::{IvfRouter, VectorSearchMode};

        let vc = |name: &str, metric: Metric| VectorConfig {
            column: name.to_string(),
            dim: 8,
            rot_seed: 1,
            metric,
            rerank_codec: RerankCodec::Sq8Residual,
            provided_centroids: None,
        };
        // A NegDot column first: it is eligible now (no cosine-only filter).
        let cols = vec![
            vc("nd", Metric::NegDot),
            vc("a", Metric::Cosine),
            vc("l2", Metric::L2Sq),
        ];

        // Fully enabled: the first column, whatever its metric.
        assert_eq!(
            select_eager_router_column(VectorSearchMode::Ivf, IvfRouter::CentroidGraph, &cols)
                .as_deref(),
            Some("nd"),
        );
        // An L2Sq-only table is also eligible.
        assert_eq!(
            select_eager_router_column(
                VectorSearchMode::Ivf,
                IvfRouter::CentroidGraph,
                &[vc("only", Metric::L2Sq)],
            )
            .as_deref(),
            Some("only"),
        );
        // `auto` engages the settle-side build too: the calibration it runs is
        // what stamps the fanout `auto_router_choice` reads. Gate it off and an
        // `auto`-only table never calibrates → never routes centroid_graph.
        assert_eq!(
            select_eager_router_column(VectorSearchMode::Ivf, IvfRouter::Auto, &cols).as_deref(),
            Some("nd"),
        );
        // Gated off: default `stamped` router.
        assert_eq!(
            select_eager_router_column(VectorSearchMode::Ivf, IvfRouter::Stamped, &cols),
            None,
        );
        // Gated off: the HNSW search mode serves via its own graph.
        assert_eq!(
            select_eager_router_column(VectorSearchMode::HnswIvf, IvfRouter::CentroidGraph, &cols,),
            None,
        );
        // No vector columns: nothing to pre-warm.
        assert_eq!(
            select_eager_router_column(VectorSearchMode::Ivf, IvfRouter::CentroidGraph, &[]),
            None,
        );
    }

    /// The centroid-graph rerank depth quadruples each time the vector width
    /// halves, grows with the square root of `k` above 10, shrinks to hold the
    /// query's total under the cap, and never drops under `k` or the fixed
    /// minimum.
    #[test]
    fn graph_rerank_depth_follows_width_k_and_fanout() {
        /// Fewest rows every cluster keeps.
        const MIN_ROWS: usize = 30;
        /// Depth at 768 dims and `k = 10` before the margin applies.
        const DEPTH_768: usize = 15;
        /// Most rows one query keeps across all scanned clusters.
        const MAX_TOTAL: usize = 500_000;
        /// A fanout small enough that the total cap never applies.
        const FEW: usize = 100;
        /// A fanout large enough that the total cap applies at 96 dims.
        const MANY: usize = 1000;

        // Width: 15 rows at 768 dims, x4 per halving.
        assert_eq!(graph_rerank_rows_per_cluster(96, 10, FEW), DEPTH_768 * 64);
        assert_eq!(graph_rerank_rows_per_cluster(192, 10, FEW), DEPTH_768 * 16);
        assert_eq!(graph_rerank_rows_per_cluster(384, 10, FEW), DEPTH_768 * 4);
        // From 768 dims up the minimum sets the depth.
        assert_eq!(graph_rerank_rows_per_cluster(768, 10, FEW), MIN_ROWS);
        assert_eq!(graph_rerank_rows_per_cluster(4096, 10, FEW), MIN_ROWS);
        // A smaller `k` keeps the `k = 10` depth and the same minimum.
        assert_eq!(graph_rerank_rows_per_cluster(96, 1, FEW), DEPTH_768 * 64);
        assert_eq!(graph_rerank_rows_per_cluster(768, 1, FEW), MIN_ROWS);
        // `k = 1000` is 100x the reference `k`, so the depth is 10x; the
        // total cap then holds it to the cap's share per cluster.
        assert_eq!(
            graph_rerank_rows_per_cluster(192, 1000, FEW),
            DEPTH_768 * 16 * 10
        );
        assert_eq!(
            graph_rerank_rows_per_cluster(96, 1000, FEW),
            MAX_TOTAL / FEW
        );
        // A `k` above the minimum keeps `k` rows.
        assert_eq!(graph_rerank_rows_per_cluster(768, 100, FEW), 100);
        // Many scanned clusters share the total cap.
        assert_eq!(
            graph_rerank_rows_per_cluster(96, 10, MANY),
            MAX_TOTAL / MANY
        );
        assert_eq!(graph_rerank_rows_per_cluster(768, 10, MANY), MIN_ROWS);
        // `k` and the minimum win over the cap.
        assert_eq!(graph_rerank_rows_per_cluster(96, 1000, MAX_TOTAL), 1000);
        assert_eq!(graph_rerank_rows_per_cluster(96, 10, MAX_TOTAL), MIN_ROWS);
        // A zero width or fanout is treated as one, not a division by zero.
        assert!(graph_rerank_rows_per_cluster(0, 10, 0) > 0);
    }

    /// The per-query shortlist follows the width and `k` like the
    /// per-cluster depth, never drops under `k`, and a configured size wins.
    #[test]
    fn graph_rerank_shortlist_follows_width_k_and_config() {
        /// Shortlist at 768 dims and `k = 10`.
        const SHORTLIST_768: usize = 5_000;
        /// A configured shortlist size.
        const CONFIGURED: usize = 1_234;

        // Width: x4 per halving below the reference; wider keeps the reference size.
        assert_eq!(graph_rerank_shortlist(0, 1536, 10), SHORTLIST_768);
        assert_eq!(graph_rerank_shortlist(0, 3072, 10), SHORTLIST_768);
        assert_eq!(graph_rerank_shortlist(0, 768, 10), SHORTLIST_768);
        assert_eq!(graph_rerank_shortlist(0, 384, 10), SHORTLIST_768 * 4);
        assert_eq!(graph_rerank_shortlist(0, 96, 10), SHORTLIST_768 * 64);
        // A smaller `k` keeps the `k = 10` size; 100x `k` is 10x the size.
        assert_eq!(graph_rerank_shortlist(0, 768, 1), SHORTLIST_768);
        assert_eq!(graph_rerank_shortlist(0, 768, 1000), SHORTLIST_768 * 10);
        // A configured size is used as is, but never under `k`.
        assert_eq!(graph_rerank_shortlist(CONFIGURED, 96, 10), CONFIGURED);
        assert_eq!(graph_rerank_shortlist(5, 768, 10), 10);
        // A zero width is treated as one, not a division by zero.
        assert!(graph_rerank_shortlist(0, 0, 10) >= 10);
    }

    /// A caller's `rerank_mult` beats the configured one, a non-zero
    /// configured one beats the width rule, and zero means the width rule.
    #[test]
    fn graph_rerank_mult_prefers_caller_then_config_then_rule() {
        /// Multiple the caller asks for.
        const CALLER_MULT: usize = 7;
        /// Multiple set in config.
        const CONFIGURED_MULT: usize = 3;
        /// Vector width the rule is asked about.
        const DIM: usize = 96;
        /// Neighbours asked for.
        const K: usize = 10;
        /// Fine clusters scanned.
        const FANOUT: usize = 100;

        let rule_mult = graph_rerank_rows_per_cluster(DIM, K, FANOUT).div_ceil(K);
        assert_ne!(rule_mult, CALLER_MULT);
        assert_ne!(rule_mult, CONFIGURED_MULT);

        let mult = |caller, configured| graph_rerank_mult(caller, configured, DIM, K, FANOUT);
        assert_eq!(mult(Some(CALLER_MULT), CONFIGURED_MULT), CALLER_MULT);
        assert_eq!(mult(Some(CALLER_MULT), 0), CALLER_MULT);
        assert_eq!(mult(None, CONFIGURED_MULT), CONFIGURED_MULT);
        assert_eq!(mult(None, 0), rule_mult);
        // `k = 0` does not divide by zero.
        assert!(graph_rerank_mult(None, 0, DIM, 0, FANOUT) > 0);
    }

    /// `ivf_router = auto` picks `centroid_graph` only for a concentrated
    /// calibrated fanout at large scale, and explicit modes bypass the gate.
    #[test]
    fn auto_router_choice_gates_on_scale_and_concentration() {
        use super::{auto_router_choice, resolve_ivf_router};
        use crate::config::IvfRouter;

        const RATIO: f64 = 0.5;
        const FLOOR: u64 = 10_000_000;

        // Concentrated (100 < 0.5 × 4000 = 2000) + large → centroid_graph.
        assert_eq!(
            auto_router_choice(Some(100), 4000, 12_000_000, RATIO, FLOOR),
            IvfRouter::CentroidGraph,
        );
        // Concentrated + small (below the floor) → stamped.
        assert_eq!(
            auto_router_choice(Some(100), 4000, 1_000_000, RATIO, FLOOR),
            IvfRouter::Stamped,
        );
        // Not concentrated (3000 ≥ 2000) + large → stamped.
        assert_eq!(
            auto_router_choice(Some(3000), 4000, 12_000_000, RATIO, FLOOR),
            IvfRouter::Stamped,
        );
        // Exactly at the floor counts as large.
        assert_eq!(
            auto_router_choice(Some(100), 4000, FLOOR, RATIO, FLOOR),
            IvfRouter::CentroidGraph,
        );
        // Unstamped table: no concentration signal → stamped even at scale.
        assert_eq!(
            auto_router_choice(None, 4000, 12_000_000, RATIO, FLOOR),
            IvfRouter::Stamped,
        );
        // No fine clusters (degenerate) → stamped.
        assert_eq!(
            auto_router_choice(Some(100), 0, 12_000_000, RATIO, FLOOR),
            IvfRouter::Stamped,
        );
        // Sentinel fanout: a table where the measured-recall calibrator could
        // not clear the target stamps `fanout_for_k = 0`, which resolves to
        // `fanout_for_k_at` == `None` == `stamped_fanout` of `None` here — no
        // concentration signal, so `auto` picks stamped even at scale. This is
        // the "GFC can't hit target → serve stamped" contract.
        assert_eq!(
            auto_router_choice(None, 4000, 12_000_000, RATIO, FLOOR),
            IvfRouter::Stamped,
            "a sentinel fanout (fanout_for_k_at → None) must route to stamped",
        );
        // A concentrated positive fanout at the same scale DOES pick the graph —
        // proving the sentinel above is what flips the decision, not the scale.
        assert_eq!(
            auto_router_choice(Some(200), 4000, 12_000_000, RATIO, FLOOR),
            IvfRouter::CentroidGraph,
        );

        // Explicit modes ignore the gate entirely — the closure never runs.
        assert_eq!(
            resolve_ivf_router(IvfRouter::Stamped, || panic!(
                "gate must not run for stamped"
            )),
            IvfRouter::Stamped,
        );
        assert_eq!(
            resolve_ivf_router(IvfRouter::CentroidGraph, || {
                panic!("gate must not run for centroid_graph")
            }),
            IvfRouter::CentroidGraph,
        );
        // Auto delegates to the gate's decision.
        assert_eq!(
            resolve_ivf_router(IvfRouter::Auto, || IvfRouter::CentroidGraph),
            IvfRouter::CentroidGraph,
        );
        assert_eq!(
            resolve_ivf_router(IvfRouter::Auto, || IvfRouter::Stamped),
            IvfRouter::Stamped,
        );
    }

    /// End-to-end gate for `ivf_router = auto`, spanning the settle-side
    /// calibration trigger and the query-side resolution the previous test
    /// exercised only in isolation with a hand-passed `Some(fanout)`. The gap it
    /// closes: under `auto` the settle-side column gate used to return `None`, so
    /// the fanout was never calibrated, so `fanout_for_k_at` was always `None`,
    /// so `auto_router_choice` always saw an unstamped table and returned
    /// `Stamped` — the graph could never engage. This checks the whole chain:
    /// the settle gate FIRES under `auto` (calibration runs), the stamp it
    /// produces resolves through `fanout_for_k_at`, and a concentrated fanout at
    /// scale routes `centroid_graph`.
    #[test]
    fn auto_calibrates_then_routes_centroid_graph_end_to_end() {
        use super::{auto_router_choice, select_eager_router_column};
        use crate::{
            config::{IvfRouter, VectorSearchMode},
            supertable::manifest::list::{CellRoutingParams, WIDTH_LAW_KS},
        };

        let cols = vec![VectorConfig {
            column: "emb".to_string(),
            dim: 8,
            rot_seed: 1,
            metric: Metric::Cosine,
            rerank_codec: RerankCodec::Sq8Residual,
            provided_centroids: None,
        }];

        // Step 1 — the settle-side column gate MUST fire under `auto`, or the
        // fanout is never measured. This is the crux of the fix: pre-fix it
        // returned `None` here and the rest of the chain never ran.
        assert_eq!(
            select_eager_router_column(VectorSearchMode::Ivf, IvfRouter::Auto, &cols).as_deref(),
            Some("emb"),
            "auto must engage the settle-side calibration that stamps the fanout",
        );

        const RATIO: f64 = 0.5;
        const FLOOR: u64 = 10_000_000;
        const TOTAL_FINE: usize = 4000;
        const N_DOCS: u64 = 12_000_000;

        // Step 2 — the settle-side calibration stamps a real per-`k` fanout.
        // A concentrated stamp (well under `RATIO × TOTAL_FINE = 2000`) at every
        // anchor, sentinel `0` at the excluded k=1000 knot.
        let stamped = CellRoutingParams {
            fanout_for_k: [2, 8, 120, 0],
            ..CellRoutingParams::default()
        };

        // Step 3 — the query path resolves that stamp per its `k`, and every
        // calibrated anchor routes to the graph at scale.
        for &k in &WIDTH_LAW_KS[..3] {
            let stamped_fanout = stamped.fanout_for_k_at(k);
            assert!(
                stamped_fanout.is_some(),
                "calibrated fanout must resolve at k={k}",
            );
            assert_eq!(
                auto_router_choice(stamped_fanout, TOTAL_FINE, N_DOCS, RATIO, FLOOR),
                IvfRouter::CentroidGraph,
                "a concentrated stamped fanout at scale must route centroid_graph at k={k}",
            );
        }

        // The pre-fix state made concrete: an `auto` table that never calibrated
        // carries an all-zero fanout law, so `fanout_for_k_at` is `None` and
        // `auto_router_choice` falls back to `Stamped` no matter the scale. This
        // is exactly the dead-end the settle-side gate change escapes.
        let uncalibrated = CellRoutingParams::default();
        assert_eq!(uncalibrated.fanout_for_k_at(100), None);
        assert_eq!(
            auto_router_choice(
                uncalibrated.fanout_for_k_at(100),
                TOTAL_FINE,
                N_DOCS,
                RATIO,
                FLOOR
            ),
            IvfRouter::Stamped,
            "an uncalibrated auto table is stuck on stamped — the bug the fix removes",
        );
    }

    /// Fine ranking takes each cell's best (minimum) candidate score,
    /// sorts ascending with lower-id tie-break, and ignores untagged
    /// (legacy, `None`-cell) candidates.
    /// A user column that shadows a free name must disable the fast
    /// path entirely. Nothing rejects a column called `score` (or one
    /// matching the id column) at create time, and when one exists the
    /// general path's `index_of` resolves the name to the USER column
    /// and decodes real data — so answering the same projection with
    /// the synthesized value would be a different RESULT, not just a
    /// different route.
    #[test]
    fn a_user_column_shadowing_a_free_name_declines_the_fast_path() {
        let id = "doc_id";
        let clean = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]);
        assert!(free_columns_unambiguous(&clean, id));

        let shadows_score = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(SCORE_COLUMN, DataType::Float32, false),
        ]);
        assert!(
            !free_columns_unambiguous(&shadows_score, id),
            "a visible `score` column must decline the fast path"
        );

        let shadows_id = Schema::new(vec![Field::new(id, DataType::Int64, false)]);
        assert!(
            !free_columns_unambiguous(&shadows_id, id),
            "a user column matching the id column must decline the fast path"
        );

        // An id column named `score` collapses the two free names into
        // one. The general path answers `score` with the id (index_of
        // takes the first field, which is the id), so declining here
        // changes no result — it keeps the classifier from answering an
        // ambiguous request and stops the paths drifting.
        assert_eq!(free_column_slot(SCORE_COLUMN, SCORE_COLUMN), None);
        assert!(!free_columns_unambiguous(&clean, SCORE_COLUMN));
    }

    /// The SQL TVF classifies by DataFusion column INDEX and the public
    /// API by NAME, so they cannot share a signature — but they must
    /// share the RULE. Both resolve through [`free_column_slot`]; this
    /// pins that the index path (index -> field name -> slot) lands on
    /// exactly what the name path returns, for every projection shape.
    /// A third free column added to `free_column_slot` is then picked
    /// up by both without touching either call site.
    #[test]
    fn tvf_index_classification_matches_the_name_path() {
        let id = "doc_id";
        // The TVF's output schema: scalar columns, `score` appended.
        let names = [id, "title", "body", SCORE_COLUMN];
        // Index path: what exec::vector_exec derives per requested index.
        let by_index = |requested: &[usize]| -> Option<Vec<usize>> {
            requested
                .iter()
                .map(|&i| names.get(i).and_then(|n| free_column_slot(n, id)))
                .collect()
        };
        for requested in [
            vec![0, 3],    // _id + score
            vec![3, 0],    // reversed
            vec![0],       // _id alone
            vec![3],       // score alone
            vec![0, 1, 3], // includes a user column
            vec![1],       // user column alone
        ] {
            let as_names: Vec<&str> = requested.iter().map(|&i| names[i]).collect();
            assert_eq!(
                by_index(&requested),
                id_score_projection_indices(Some(&as_names), id),
                "index and name classification disagree for {requested:?}"
            );
        }
    }

    /// ANY subset/order of `_id` + `score` takes the fast path, and the
    /// returned indices reproduce the requested order — `_id` alone is
    /// the regression: it used to miss the exact-pair match and pay a
    /// placement resolve for ids already stamped on the hits. A name
    /// needing a user data page (or an empty projection) declines.
    #[test]
    fn id_score_projection_admits_any_subset_of_id_and_score() {
        let id = "doc_id";
        assert_eq!(id_score_projection_indices(None, id), Some(vec![0, 1]));
        assert_eq!(
            id_score_projection_indices(Some(&[id, SCORE_COLUMN]), id),
            Some(vec![0, 1])
        );
        assert_eq!(
            id_score_projection_indices(Some(&[SCORE_COLUMN, id]), id),
            Some(vec![1, 0])
        );
        assert_eq!(id_score_projection_indices(Some(&[id]), id), Some(vec![0]));
        assert_eq!(
            id_score_projection_indices(Some(&[SCORE_COLUMN]), id),
            Some(vec![1])
        );
        assert_eq!(
            id_score_projection_indices(Some(&[id, SCORE_COLUMN, id]), id),
            Some(vec![0, 1, 0])
        );
        assert_eq!(
            id_score_projection_indices(Some(&["other", SCORE_COLUMN]), id),
            None
        );
        assert_eq!(id_score_projection_indices(Some(&[]), id), None);
    }

    /// The admit window scales with the ranked cell population (the
    /// write-side 20% slice — round 0 of admission) and never narrows
    /// below the validated floor: small tables degenerate to
    /// exact-everything, the 256-cell shape widens just past its
    /// measured 48, and larger grids grow proportionally.
    #[test]
    fn admit_shortlist_window_scales_with_cell_population() {
        assert_eq!(admit_shortlist_window(0), RABITQ_ADMIT_CELL_SHORTLIST_MIN);
        assert_eq!(admit_shortlist_window(64), RABITQ_ADMIT_CELL_SHORTLIST_MIN);
        assert_eq!(admit_shortlist_window(240), RABITQ_ADMIT_CELL_SHORTLIST_MIN);
        assert_eq!(admit_shortlist_window(256), 52);
        assert_eq!(admit_shortlist_window(512), 103);
        assert_eq!(admit_shortlist_window(1024), 205);
        // Ceil, not floor: a fractional slice rounds up.
        assert_eq!(admit_shortlist_window(241), 49);
    }

    /// The wider undrained probe stays scoped to the undrained branch.
    ///
    /// Widening `CellRoutingParams::default()` instead would reach every
    /// path that falls back to it — including a DRAINED table whose
    /// stamped width law is one cell, where the law filters to `None`
    /// (`LAW_WIDTH_WITHIN_DEFAULT`), no pin happens, and the default is
    /// what serves. That regression is invisible to recall (planted
    /// clusters already serve ~1.0) and shows up only as cold-GET fan,
    /// which is why it is asserted here rather than left to a bench.
    #[test]
    fn undrained_cap_is_scoped_and_wider_than_the_shared_default() {
        let shared = CellRoutingParams::default();
        assert_eq!(
            (shared.nprobe_min, shared.nprobe_max),
            (1, 1),
            "the shared routing fallback must stay a one-cell probe"
        );
        assert!(
            super::UNDRAINED_CELL_NPROBE_MAX > shared.nprobe_max,
            "the undrained cap must exceed the shared default, or the \
             undrained branch widens nothing"
        );
    }

    /// The undrained tail honors the stamp the table already carries.
    ///
    /// A stamped width law wins over the blanket cap on every metric — a
    /// synthetic table stamped 1..1 reads its delta at ONE cell, not at
    /// [`UNDRAINED_CELL_NPROBE_MAX`] (measured: the blanket read that
    /// delta at 12 user GETs on the post-delta bench for zero recall).
    /// The blanket applies only with no stamp at all, and only on cosine,
    /// where the one-cell collapse was measured; unstamped non-cosine
    /// keeps the shared one-cell default (the L2 near-tie window widens
    /// on decisive geometry for nothing).
    #[test]
    fn undrained_cap_inherits_the_stamped_width() {
        use super::undrained_nprobe_max;
        let one_cell = CellRoutingParams::default().nprobe_max;
        // Stamped: the law wins on every metric, at any width.
        assert_eq!(undrained_nprobe_max(Some(1), Metric::Cosine), 1);
        assert_eq!(undrained_nprobe_max(Some(1), Metric::L2Sq), 1);
        assert_eq!(undrained_nprobe_max(Some(21), Metric::Cosine), 21);
        assert_eq!(undrained_nprobe_max(Some(21), Metric::L2Sq), 21);
        // Unstamped: cosine gets the bounded blanket, others one cell.
        assert_eq!(
            undrained_nprobe_max(None, Metric::Cosine),
            super::UNDRAINED_CELL_NPROBE_MAX
        );
        assert_eq!(undrained_nprobe_max(None, Metric::L2Sq), one_cell);
        assert_eq!(undrained_nprobe_max(None, Metric::NegDot), one_cell);
    }

    /// The self-measured admit extension (#515) follows the query's own
    /// evidence: with a flat estimate spectrum and an observed
    /// estimate-to-exact residual, the near-tie run past the write
    /// window qualifies; a cliff-scored spectrum admits nothing. The
    /// residual floor is measured from already-scored cells, so with no
    /// exact scores in hand the round admits nothing (no guess).
    #[test]
    fn admit_extension_round_follows_evidence() {
        // Cells 1..=6 ranked by estimate; 1-3 admitted and exactly
        // scored. Exact = estimate + 0.05 everywhere (residual floor
        // 0.05). Winner exact 0.15 → serve threshold 0.30 (window 100%
        // for arithmetic clarity).
        let ranking = vec![
            (1u32, 0.10f32),
            (2, 0.12),
            (3, 0.14),
            (4, 0.20),
            (5, 0.24),
            (6, 0.80),
        ];
        let admitted: HashSet<u32> = [1, 2, 3].into_iter().collect();
        let exacts: HashMap<u32, f32> = [(1u32, 0.15f32), (2, 0.17), (3, 0.19)].into();
        // Flat spectrum: cells 4 and 5 could land inside the window
        // (estimate + 0.05 ≤ 0.30); the far cell 6 cannot.
        assert_eq!(
            admit_extension_round(&ranking, &admitted, &exacts, 0.30),
            vec![4, 5]
        );
        // Cliff: a tight threshold admits nothing.
        assert!(admit_extension_round(&ranking, &admitted, &exacts, 0.16).is_empty());
        // No exact scores observed → no residual measurement → nothing.
        assert!(admit_extension_round(&ranking, &admitted, &HashMap::new(), 0.30).is_empty());
    }

    /// The law arm (#515) serves the stamped width as a FLOOR — cliff
    /// scores never shrink it (the law contract) — and follows the
    /// near-tie run beyond it: extension cells (past the floor, not
    /// grid picks) read at bounded pre-pin depth, floor cells at
    /// whole-cell depth as certified.
    #[test]
    fn law_floor_serve_selection_extends_past_the_served_floor() {
        // Cliff after the floor: exactly the floor is served (grid
        // first in probe order), no extension.
        let cliff = vec![(7u32, 0.10f32), (8, 0.90), (9, 0.95)];
        let (cells, ext) = law_floor_serve_selection(&cliff, &[7, 8], 2, 0.20);
        assert_eq!(cells, vec![7, 8]);
        assert!(ext.is_empty());
        // Flat run: the near-tie run past the floor is served and lands
        // in the extension set; floor cells do not.
        let flat = vec![(7u32, 0.10f32), (8, 0.11), (9, 0.12)];
        let (cells, ext) = law_floor_serve_selection(&flat, &[7, 8], 2, 0.20);
        assert_eq!(cells, vec![7, 8, 9]);
        assert_eq!(ext, [9u32].into_iter().collect());
        // A grid pick past the floor's fine ranks is served via the
        // union but never depth-bounded (it is a law pick, not
        // evidence): extension excludes grid cells.
        let (cells, ext) = law_floor_serve_selection(&flat, &[9], 2, 0.20);
        assert_eq!(cells, vec![9, 7, 8]);
        assert!(ext.is_empty());
    }

    /// Union keeps grid picks first (probe priority), appends fine picks
    /// not already selected, and collapses to one cell when both rankings
    /// agree. Filtered search uses this after the exact cell scan.
    #[test]
    fn union_cell_selection_dedups_with_grid_priority() {
        assert_eq!(union_cell_selection(&[4], &[9]), vec![4, 9]);
        assert_eq!(union_cell_selection(&[4], &[4]), vec![4]);
        assert_eq!(union_cell_selection(&[4, 9], &[9, 1]), vec![4, 9, 1]);
        assert_eq!(union_cell_selection(&[], &[2]), vec![2]);
    }

    #[test]
    fn cells_ranked_by_fine_score_takes_min_per_cell_in_order() {
        let candidates: Vec<(usize, u32, f32, Option<u32>, u64)> = vec![
            (0, 0, 0.9, Some(7), 10),
            (0, 1, 0.2, Some(7), 10), // cell 7 best = 0.2
            (1, 2, 0.5, Some(3), 10), // cell 3 best = 0.5
            (1, 3, 0.5, Some(2), 10), // cell 2 ties cell 3 → lower id first
            (0, 4, 0.1, None, 10),    // untagged: ignored
        ];
        let ranked = cells_ranked_by_fine_score(&candidates);
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0], (7, 0.2));
        assert_eq!(ranked[1].0, 2, "score tie broken by lower cell id");
        assert_eq!(ranked[2].0, 3);
    }

    /// The inline stable-id fast path: hits carrying `stable_id` are resolved
    /// directly from the stamp, in hit order, without any manifest lookup or
    /// storage read (the superfile URIs below are random and absent from the
    /// manifest, so a fallback read would error).
    #[test]
    fn hidden_hits_user_ids_uses_inline_stable_id_fast_path() {
        let dim = 16;
        let table = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let reader = table.reader().expect("reader");
        let manifest = reader.manifest();

        let mk = |sid: i128| SuperfileHit {
            superfile: SuperfileUri(uuid::Uuid::new_v4()),
            local_doc_id: 0,
            score: 0.0,
            stable_id: Some(sid),
        };
        let hits = [mk(42)];
        let ids =
            block_on(hidden_hits_user_ids(manifest, &hits, "_id", &None)).expect("resolve one id");
        assert_eq!(ids, vec![42], "single inline stable id returned verbatim");

        // Order is preserved across multiple stamped hits.
        let hits = [mk(42), mk(7)];
        let ids =
            block_on(hidden_hits_user_ids(manifest, &hits, "_id", &None)).expect("resolve two ids");
        assert_eq!(ids, vec![42, 7], "inline stable ids returned in hit order");
    }

    #[test]
    fn hidden_classification_uses_manifest_strategy_when_options_are_unstamped() {
        let dim = 16;
        let table = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        assert!(table.options().partition_strategy.is_none());
        let mut centroid = vec![0.0; dim];
        centroid[0] = 1.0;
        let manifest = table
            .reader()
            .expect("reader")
            .manifest()
            .with_partition_strategy(PartitionStrategy::VectorCell {
                column: "emb".into(),
                clusters: ClusterCentroids::from_fp32(1, dim as u32, &centroid, vec![1]),
                routing: Default::default(),
            });
        assert!(is_hidden_vector_manifest(&manifest));
    }

    /// User path (`generation_of = None`): a small fragment sharing a cell with
    /// a much larger one must still be probed: its fine runs score worse and
    /// would lose every slot under a single global cap, so the per-`(cell,
    /// fragment)` keep floors it in.
    #[test]
    fn per_fragment_keep_probes_small_fragment_in_shared_cell() {
        // Cell 0, fragment 0 (large base): three near clusters.
        // Cell 0, fragment 1 (small delta): one farther cluster.
        let candidates = vec![
            (0usize, 10u32, 0.10f32, Some(0u32), 5u64),
            (0, 11, 0.11, Some(0), 5),
            (0, 12, 0.12, Some(0), 5),
            (1, 20, 0.30, Some(0), 5),
        ];
        let selected: HashSet<u32> = [0].into_iter().collect();
        let selected_ordered = [0u32];
        let candidate_counts: HashMap<(usize, u32), u64> = candidates
            .iter()
            .map(|(si, cluster, _, _, count)| ((*si, *cluster), *count))
            .collect();
        let mut scored = Vec::new();
        let gated = gate_fine_candidates_by_fragment(
            candidates,
            &selected,
            &selected_ordered,
            2,   // keep_floor
            0.0, // keep_pct: floor-only for this test
            1,   // gated_target: tiny so the global refill can't mask the floor
            &candidate_counts,
            &mut scored,
            None,
            None,
        );
        // The small fragment (si=1) is probed despite its worse score.
        assert!(
            gated.iter().any(|(si, _, _)| *si == 1),
            "small fragment starved from the probe set: {gated:?}"
        );
        // The large fragment keeps exactly keep_per_fragment=2 of its 3 runs.
        assert_eq!(gated.iter().filter(|(si, _, _)| *si == 0).count(), 2);
    }

    /// #515 serve-window extension cells never inherit the pin's whole-cell
    /// depth: under a MAX `keep_floor` (the law-pinned arm), a cell named in
    /// `extension_depth` keeps only its bounded floor while pinned cells are
    /// still read in full. This is the regression guard for the defect where
    /// evidence extension silently multiplied whole-cell reads.
    #[test]
    fn extension_cells_keep_bounded_depth_under_pin() {
        // Cell 0 (law-pinned): three runs. Cell 1 (serve-window extension):
        // three runs, slightly worse scores.
        let candidates = vec![
            (0usize, 10u32, 0.10f32, Some(0u32), 5u64),
            (0, 11, 0.11, Some(0), 5),
            (0, 12, 0.12, Some(0), 5),
            (0, 20, 0.20, Some(1), 5),
            (0, 21, 0.21, Some(1), 5),
            (0, 22, 0.22, Some(1), 5),
        ];
        let selected: HashSet<u32> = [0, 1].into_iter().collect();
        let selected_ordered = [0u32, 1];
        let extension: HashSet<u32> = [1].into_iter().collect();
        let candidate_counts: HashMap<(usize, u32), u64> = candidates
            .iter()
            .map(|(si, cluster, _, _, count)| ((*si, *cluster), *count))
            .collect();
        let mut scored = Vec::new();
        let gated = gate_fine_candidates_by_fragment(
            candidates,
            &selected,
            &selected_ordered,
            usize::MAX, // keep_floor: the pin's whole-cell depth
            0.0,        // keep_pct: floor-only for this test
            1,          // gated_target: tiny so the refill can't mask the bound
            &candidate_counts,
            &mut scored,
            None,
            Some((&extension, 1)), // extension cell bounded to one run
        );
        // The pinned cell is read in full (all three runs).
        let pinned: HashSet<u32> = gated
            .iter()
            .filter(|(_, c, _)| *c < 20)
            .map(|(_, c, _)| *c)
            .collect();
        assert_eq!(pinned, [10u32, 11, 12].into_iter().collect());
        // The extension cell keeps exactly its bounded floor: its best run.
        let extended: Vec<u32> = gated
            .iter()
            .filter(|(_, c, _)| *c >= 20)
            .map(|(_, c, _)| *c)
            .collect();
        assert_eq!(
            extended,
            vec![20],
            "extension cell read past its bounded depth: {gated:?}"
        );
    }

    /// Hidden path (`generation_of = Some`): the fine-run keep is bounded per
    /// drain wave, pooled across every cell that wave wrote — so probing more
    /// cells does not multiply read volume. A single base wave packed across
    /// two probed cells keeps only `keep_per_fragment` runs total, not
    /// `keep_per_fragment` per cell.
    #[test]
    fn per_generation_keep_bounds_across_probed_cells() {
        // One drain wave (birth_version 100), superfile 0, packed across cells
        // 0 and 1 — three clusters in each.
        let candidates = vec![
            (0usize, 10u32, 0.10f32, Some(0u32), 5u64),
            (0, 11, 0.11, Some(0), 5),
            (0, 12, 0.12, Some(0), 5),
            (0, 20, 0.13, Some(1), 5),
            (0, 21, 0.14, Some(1), 5),
            (0, 22, 0.15, Some(1), 5),
        ];
        let selected: HashSet<u32> = [0, 1].into_iter().collect();
        let selected_ordered = [0u32, 1];
        let birth_versions = [100u64];
        let candidate_counts: HashMap<(usize, u32), u64> = candidates
            .iter()
            .map(|(si, cluster, _, _, count)| ((*si, *cluster), *count))
            .collect();
        let mut scored = Vec::new();
        let gated = gate_fine_candidates_by_fragment(
            candidates,
            &selected,
            &selected_ordered,
            2,   // keep_floor
            0.0, // keep_pct: floor-only for this test
            1,   // gated_target: tiny so the global refill can't mask the floor
            &candidate_counts,
            &mut scored,
            Some(&birth_versions),
            None,
        );
        // Bounded per wave across both cells: 2 total, not 2 per cell (=4).
        assert_eq!(
            gated.len(),
            2,
            "per-wave keep multiplied by cells: {gated:?}"
        );
        // The two globally-best runs win the slots, regardless of cell.
        let kept: HashSet<u32> = gated.iter().map(|(_, c, _)| *c).collect();
        assert_eq!(kept, [10u32, 11].into_iter().collect());
    }

    #[test]
    fn per_generation_keep_scales_with_fraction() {
        // One drain wave, six fine runs. A 50% fraction keeps three
        // (floor(0.5 × 6) = 3) — above the floor of one — so probe depth tracks the
        // wave's run count instead of a fixed absolute. This is what holds
        // recall as cells (and their fine-cluster counts) grow.
        let candidates = vec![
            (0usize, 10u32, 0.10f32, Some(0u32), 5u64),
            (0, 11, 0.11, Some(0), 5),
            (0, 12, 0.12, Some(0), 5),
            (0, 20, 0.13, Some(1), 5),
            (0, 21, 0.14, Some(1), 5),
            (0, 22, 0.15, Some(1), 5),
        ];
        let selected: HashSet<u32> = [0, 1].into_iter().collect();
        let selected_ordered = [0u32, 1];
        let birth_versions = [100u64];
        let candidate_counts: HashMap<(usize, u32), u64> = candidates
            .iter()
            .map(|(si, cluster, _, _, count)| ((*si, *cluster), *count))
            .collect();
        let mut scored = Vec::new();
        let gated = gate_fine_candidates_by_fragment(
            candidates,
            &selected,
            &selected_ordered,
            1,   // keep_floor: below the fraction, so the fraction wins
            0.5, // keep_pct: 50% of the wave's six runs -> three
            1,   // gated_target: tiny so the refill can't mask the fraction
            &candidate_counts,
            &mut scored,
            Some(&birth_versions),
            None,
        );
        assert_eq!(gated.len(), 3, "fraction keep miscounted: {gated:?}");
        // The three globally-best runs win the slots.
        let kept: HashSet<u32> = gated.iter().map(|(_, c, _)| *c).collect();
        assert_eq!(kept, [10u32, 11, 12].into_iter().collect());
    }

    /// Hidden path: a freshly drained delta wave sharing a cell with a large
    /// base wave still keeps its share — the per-wave floor protects it, the
    /// same invariant the user path relies on but keyed by `birth_version`.
    #[test]
    fn per_generation_keep_probes_small_delta_wave() {
        // Base wave (birth_version 100), superfile 0, cell 0: three near runs.
        // Delta wave (birth_version 200), superfile 1, cell 0: one farther run.
        let candidates = vec![
            (0usize, 10u32, 0.10f32, Some(0u32), 5u64),
            (0, 11, 0.11, Some(0), 5),
            (0, 12, 0.12, Some(0), 5),
            (1, 20, 0.30, Some(0), 5),
        ];
        let selected: HashSet<u32> = [0].into_iter().collect();
        let selected_ordered = [0u32];
        let birth_versions = [100u64, 200];
        let candidate_counts: HashMap<(usize, u32), u64> = candidates
            .iter()
            .map(|(si, cluster, _, _, count)| ((*si, *cluster), *count))
            .collect();
        let mut scored = Vec::new();
        let gated = gate_fine_candidates_by_fragment(
            candidates,
            &selected,
            &selected_ordered,
            2,   // keep_floor
            0.0, // keep_pct: floor-only for this test
            1,   // gated_target
            &candidate_counts,
            &mut scored,
            Some(&birth_versions),
            None,
        );
        // The delta wave (si=1) is probed despite its worse score.
        assert!(
            gated.iter().any(|(si, _, _)| *si == 1),
            "small delta wave starved from the probe set: {gated:?}"
        );
        // The base wave keeps exactly keep_per_fragment=2 of its 3 runs.
        assert_eq!(gated.iter().filter(|(si, _, _)| *si == 0).count(), 2);
    }

    #[test]
    fn over_budget_vector_error_surfaces_as_infino_over_budget() {
        // A cold vector search that crosses the budget returns
        // `VectorError::OverBudget` (see the vector reader tests). Confirm it
        // routes all the way to the public `InfinoError::OverBudget` and isn't
        // flattened to a generic query error.
        let read_err = ReadError::Vector(Box::new(VectorError::OverBudget("gate".into())));
        let q = QueryError::from(read_err);

        assert!(matches!(q, QueryError::OverBudget(_)), "got {q:?}");
        // The scan returns the vector reader's own error, unwrapped: the same
        // refusal must survive that path too, not read as an engine fault.
        assert!(matches!(
            QueryError::from(VectorError::OverBudget("gate".into())),
            QueryError::OverBudget(_)
        ));
        assert!(matches!(
            InfinoError::from(QueryError::OverBudget("x".into())),
            InfinoError::OverBudget(_)
        ));

        // A non-budget read error stays a generic query error.
        assert!(matches!(
            QueryError::from(ReadError::MissingKv("k")),
            QueryError::Parquet(_)
        ));
    }

    fn fixed_list_f32(dim: usize) -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        )
    }

    /// Schema with id + title (FTS) + emb (vector). The supertable
    /// writer strips `emb` at commit time; vectors live in the
    /// embedded vector blob.
    fn schema_with_vector(dim: usize) -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("emb", fixed_list_f32(dim), false),
        ]))
    }

    fn options_one_superfile_per_commit(dim: usize) -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(
            schema_with_vector(dim),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Fp32,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool)
    }

    /// Construct a planted vector batch. Each doc gets a vector
    /// with one "active" component at dim `(global_id % dim)` set
    /// to 1.0 — keeps directions clearly separable so cosine
    /// distance from a query targeting a specific dim has only
    /// one cluster of close neighbors.
    fn build_vector_batch(start: u64, n: usize, dim: usize, schema: Arc<Schema>) -> RecordBatch {
        build_tilted_vector_batch(start, n, dim, 0.0, schema)
    }

    /// [`build_vector_batch`] with `tilt` in the component after each row's
    /// active one, so batches of different tilts share no vector.
    fn build_tilted_vector_batch(
        start: u64,
        n: usize,
        dim: usize,
        tilt: f32,
        schema: Arc<Schema>,
    ) -> RecordBatch {
        let titles = LargeStringArray::from((0..n).map(|i| format!("doc {i}")).collect::<Vec<_>>());
        let mut flat = Vec::<f32>::with_capacity(n * dim);
        for i in 0..n {
            let global = (start as usize) + i;
            for d in 0..dim {
                flat.push(if d == global % dim {
                    1.0
                } else if d == (global + 1) % dim {
                    tilt
                } else {
                    0.0
                });
            }
        }
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let values = Float32Array::from(flat);
        let fsl = FixedSizeListArray::try_new(
            item_field,
            dim as i32,
            Arc::new(values) as Arc<dyn Array>,
            None,
        )
        .expect("FSL");
        RecordBatch::try_new(schema, vec![Arc::new(titles), Arc::new(fsl)]).expect("batch")
    }

    /// Build a single-superfile oracle with the same `(id, title,
    /// emb)` rows. Note the separate `(scalar_batch, &[vector])`
    /// argument shape that `SuperfileBuilder::add_batch` takes —
    /// the supertable's writer wraps this for callers via
    /// `vector_split`, but for the oracle we plumb it manually.
    fn build_oracle_superfile(n_total: usize, dim: usize) -> Arc<SuperfileReader> {
        // Oracle path goes through SuperfileBuilder directly,
        // so we mimic the supertable's effective schema by hand:
        // `_id` is `Decimal128(38, 0)`, ids are 0..n.
        let scalar_schema = Arc::new(Schema::new(vec![
            Field::new(
                "_id",
                DataType::Decimal128(
                    crate::supertable::schema::DECIMAL128_PRECISION,
                    crate::supertable::schema::DECIMAL128_SCALE,
                ),
                false,
            ),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(
            scalar_schema.clone(),
            "_id",
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Fp32,
                provided_centroids: None,
            }],
        );
        let mut b = SuperfileBuilder::new(opts).expect("builder");

        let ids = arrow_array::Decimal128Array::from((0..n_total as i128).collect::<Vec<_>>())
            .with_precision_and_scale(
                crate::supertable::schema::DECIMAL128_PRECISION,
                crate::supertable::schema::DECIMAL128_SCALE,
            )
            .expect("decimal128");
        let titles =
            LargeStringArray::from((0..n_total).map(|i| format!("doc {i}")).collect::<Vec<_>>());
        let scalar_batch =
            RecordBatch::try_new(scalar_schema, vec![Arc::new(ids), Arc::new(titles)])
                .expect("scalar batch");

        let mut flat = Vec::<f32>::with_capacity(n_total * dim);
        for i in 0..n_total {
            for d in 0..dim {
                flat.push(if d == i % dim { 1.0 } else { 0.0 });
            }
        }
        b.add_batch(&scalar_batch, &[flat.as_slice()])
            .expect("add_batch");
        let bytes = bytes::Bytes::from(b.finish().expect("finish"));
        Arc::new(SuperfileReader::open(bytes).expect("open"))
    }

    #[test]
    fn vector_search_empty_supertable_returns_empty() {
        let st = Supertable::create(options_one_superfile_per_commit(16)).expect("create");
        let r = st.reader().expect("reader");
        let q = vec![0.1f32; 16];
        let hits = r
            .vector_hits("emb", &q, 5, VectorSearchOptions::new(), None)
            .expect("query");
        assert!(hits.is_empty());
    }

    // ---- Gapped id->local placement cache: direct-call coverage (#556) ----
    //
    // `lookup_user_placements_by_id` resolves each vector hit's stable `_id`
    // to its owning (superfile, local-row). Contiguous superfiles resolve by
    // span arithmetic; a GAPPED superfile (drained/cell-packed, or any span
    // != n_docs) has no stable_id->local index, so the reverse map is built
    // by reading its `_id` column once and memoized per (immutable) superfile
    // uri. These tests pin the placement result across both kinds and the
    // cache contract: built once then reused, contiguous entries never cached,
    // and eviction to the live read set (no unbounded growth).

    /// One plain (non-cell) superfile whose `_id` column holds exactly `ids`,
    /// serialized. Mirrors `build_oracle_superfile` but with an explicit
    /// (possibly gapped) id set.
    fn superfile_bytes_with_ids(ids: &[i128], dim: usize) -> bytes::Bytes {
        let scalar_schema = Arc::new(Schema::new(vec![
            Field::new(
                "_id",
                DataType::Decimal128(
                    crate::supertable::schema::DECIMAL128_PRECISION,
                    crate::supertable::schema::DECIMAL128_SCALE,
                ),
                false,
            ),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(
            scalar_schema.clone(),
            "_id",
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Fp32,
                provided_centroids: None,
            }],
        );
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        let id_arr = Decimal128Array::from(ids.to_vec())
            .with_precision_and_scale(
                crate::supertable::schema::DECIMAL128_PRECISION,
                crate::supertable::schema::DECIMAL128_SCALE,
            )
            .expect("decimal128");
        let titles = LargeStringArray::from(
            (0..ids.len())
                .map(|i| format!("doc {i}"))
                .collect::<Vec<_>>(),
        );
        let scalar_batch =
            RecordBatch::try_new(scalar_schema, vec![Arc::new(id_arr), Arc::new(titles)])
                .expect("scalar batch");
        let mut flat = Vec::<f32>::with_capacity(ids.len() * dim);
        for i in 0..ids.len() {
            for d in 0..dim {
                flat.push(if d == i % dim { 1.0 } else { 0.0 });
            }
        }
        b.add_batch(&scalar_batch, &[flat.as_slice()])
            .expect("add_batch");
        bytes::Bytes::from(b.finish().expect("finish"))
    }

    /// A gapped `SuperfileEntry` (span != n_docs, so
    /// `row_id_from_manifest_entry` returns `None`) carrying `ids`, with its
    /// bytes registered in `store` under a `seed`-derived uri.
    fn insert_gapped_entry(
        ids: &[i128],
        dim: usize,
        store: &Arc<dyn crate::supertable::reader_cache::SuperfileReaderCache>,
        seed: u128,
    ) -> Arc<SuperfileEntry> {
        let id = Uuid::from_u128(seed);
        let uri = SuperfileUri(id);
        store
            .insert(uri, superfile_bytes_with_ids(ids, dim))
            .expect("insert superfile bytes");
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri,
            n_docs: ids.len() as u64,
            id_min: *ids.iter().min().expect("nonempty ids"),
            id_max: *ids.iter().max().expect("nonempty ids"),
            scalar_stats: ScalarStats::default(),
            fts_summary: std::collections::HashMap::new(),
            vector_summary: std::collections::HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// A contiguous `SuperfileEntry` (span == n_docs) spanning
    /// `id_min..id_min+n_docs`. Resolved by arithmetic, never read, never
    /// cached, so it needs no bytes in the store.
    fn contiguous_entry(id_min: i128, n_docs: u64, seed: u128) -> Arc<SuperfileEntry> {
        let id = Uuid::from_u128(seed);
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs,
            id_min,
            id_max: id_min + n_docs as i128 - 1,
            scalar_stats: ScalarStats::default(),
            fts_summary: std::collections::HashMap::new(),
            vector_summary: std::collections::HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// Rows in the cold placement-build test's one user superfile: enough
    /// that its cells' inline `_id` regions sit more than a cache block apart.
    const COLD_PLACEMENT_ROWS: usize = 16_384;
    /// Vector width in the cold placement-build test; wide vectors spread the
    /// cells' inline `_id` regions across the blob.
    const COLD_PLACEMENT_DIM: usize = 128;
    /// GETs the cold placement build may take: the id sidecar's one range.
    const COLD_PLACEMENT_MAX_GETS: u64 = 1;

    #[test]
    fn a_cold_placement_build_reads_ids_in_one_range_not_every_cell() {
        let dim = COLD_PLACEMENT_DIM;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        // A meter of its own: `LocalFsStorageProvider::new` records into the
        // process-wide default meter, so with the lib tests in one process
        // the window below also counted other tests' GETs and the bound
        // failed on reads this lookup never made.
        let local = Arc::new(
            LocalFsStorageProvider::new_with_meter(dir.path(), UsageMeter::new()).expect("storage"),
        );
        let storage: Arc<dyn StorageProvider> = local.clone();
        {
            let st = Supertable::create(
                options_one_superfile_per_commit(dim).with_storage(Arc::clone(&storage)),
            )
            .expect("create");
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(0, COLD_PLACEMENT_ROWS, dim, schema))
                .expect("append");
            w.commit().expect("commit");
        }

        let cache_dir = TempDir::new().expect("cache dir");
        let cache = lazy_foreground_disk_cache(Arc::clone(&storage), cache_dir.path());
        let st = Supertable::open(
            options_one_superfile_per_commit(dim)
                .with_storage(Arc::clone(&storage))
                .with_disk_cache(cache),
        )
        .expect("open cold");
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = Arc::clone(&manifest.superfiles[0]);
        assert_eq!(entry.vector_layout, VectorLayout::MultiCellIvf);
        let before = local.usage_meter().snapshot();
        block_on(lookup_user_placements_by_id(
            manifest,
            &[entry.id_min, entry.id_max],
            &None,
        ))
        .expect("placements");
        let io = local.usage_meter().snapshot().since(&before);
        // One range for every id. Reading the cells' inline regions instead
        // took 109 GETs and 56 MB here.
        assert!(
            io.get_count <= COLD_PLACEMENT_MAX_GETS,
            "a cold placement build must read ids in one range, not every cell: {io:?}"
        );

        assert_places_every_row(manifest);
    }

    /// A search that returns a stored column reads that column from the user
    /// file without opening the file's own vector index, and a caller that
    /// wants the index still gets it from the same cached reader.
    #[test]
    fn returning_a_stored_column_leaves_the_user_files_vector_index_unopened() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        {
            let st = Supertable::create(sidecar_test_options().with_storage(Arc::clone(&storage)))
                .expect("create");
            let mut w = st.writer().expect("writer");
            w.append(&wide_title_batch(
                SIDECAR_PLACEMENT_ROWS,
                SIDECAR_PLACEMENT_DIM,
                schema_with_vector(SIDECAR_PLACEMENT_DIM),
            ))
            .expect("append");
            w.commit().expect("commit");
            st.drain_vectors_to_cells_sync().expect("drain");
        }
        let (st, _cache_dir) = open_cold(&storage);
        let mut query = vec![0.0f32; SIDECAR_PLACEMENT_DIM];
        query[0] = 1.0;
        let batches = st
            .vector_search(
                "emb",
                &query,
                5,
                VectorSearchOptions::new(),
                None,
                Some(&["title", "score"]),
            )
            .expect("search returning a stored column");
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);

        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = Arc::clone(&manifest.superfiles[0]);
        assert_eq!(entry.vector_layout, VectorLayout::MultiCellIvf);
        let rows = block_on(dispatch::open_rows(
            &manifest.options.store,
            manifest.options.disk_cache.as_ref(),
            manifest.options.storage.as_ref(),
            &entry,
            ReadIntent::Stream,
        ))
        .expect("the cached reader");
        assert!(
            !rows.vectors_opened(),
            "the search opened the user file's vector index to read a title"
        );
        let full = open_entry(manifest, &entry);
        assert!(Arc::ptr_eq(&rows, &full), "one reader per file");
        assert_eq!(full.vec().expect("vector index").n_docs(), entry.n_docs);
    }

    /// Row groups in the cold sidecar tests' file, so the `_id` column is
    /// that many chunks with the other columns' between them.
    const SIDECAR_PLACEMENT_ROW_GROUPS: usize = 4;
    /// Rows per row group in the cold sidecar tests: few, so the file builds
    /// in well under a second.
    const SIDECAR_PLACEMENT_ROW_GROUP_ROWS: usize = 2048;
    /// Rows in the cold sidecar tests' file.
    const SIDECAR_PLACEMENT_ROWS: usize =
        SIDECAR_PLACEMENT_ROW_GROUPS * SIDECAR_PLACEMENT_ROW_GROUP_ROWS;
    /// Seed for the cold sidecar tests' random titles, so a run is
    /// repeatable.
    const SIDECAR_PLACEMENT_SEED: u64 = 7;
    /// Vector width in the cold sidecar tests; the smallest the options
    /// accept, since only the id read is measured.
    const SIDECAR_PLACEMENT_DIM: usize = 16;
    /// Random 64-bit words per title in the cold sidecar tests: enough
    /// incompressible text that each row group's title chunk outgrows the
    /// smallest GET, so the `_id` chunks are fetched apart, as they are on any
    /// table that stores text.
    const SIDECAR_PLACEMENT_TITLE_WORDS: usize = 20;
    /// GETs a cold every-row id read may take once the file carries an id
    /// sidecar: the one contiguous sidecar range.
    const SIDECAR_PLACEMENT_MAX_GETS: u64 = 1;

    /// `n` rows whose titles are random hex, `SIDECAR_PLACEMENT_TITLE_WORDS`
    /// words each, deterministic per row; vectors as `build_vector_batch`.
    fn wide_title_batch(n: usize, dim: usize, schema: Arc<Schema>) -> RecordBatch {
        // Seeded random words: they neither compress nor change between runs.
        let mut rng = StdRng::seed_from_u64(SIDECAR_PLACEMENT_SEED);
        let titles: Vec<String> = (0..n)
            .map(|_| {
                (0..SIDECAR_PLACEMENT_TITLE_WORDS)
                    .map(|_| format!("{:016x}", rng.random::<u64>()))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let vectors = build_vector_batch(0, n, dim, Arc::clone(&schema));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeStringArray::from(titles)),
                Arc::clone(vectors.column(1)),
            ],
        )
        .expect("batch")
    }

    /// Options for the cold sidecar tests: one superfile per commit, with
    /// row groups of `SIDECAR_PLACEMENT_ROW_GROUP_ROWS` rows.
    fn sidecar_test_options() -> SupertableOptions {
        let mut opts = options_one_superfile_per_commit(SIDECAR_PLACEMENT_DIM);
        opts.row_group_size = Some(SIDECAR_PLACEMENT_ROW_GROUP_ROWS);
        opts
    }

    /// Commit the cold sidecar tests' one file to `storage`.
    fn write_sidecar_test_file(storage: &Arc<dyn StorageProvider>) {
        let st = Supertable::create(sidecar_test_options().with_storage(Arc::clone(storage)))
            .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&wide_title_batch(
            SIDECAR_PLACEMENT_ROWS,
            SIDECAR_PLACEMENT_DIM,
            schema_with_vector(SIDECAR_PLACEMENT_DIM),
        ))
        .expect("append");
        w.commit().expect("commit");
    }

    /// The table in `storage` over a fresh disk cache that never promotes a
    /// held reader, so every read starts cold and stays lazy. The directory
    /// guard keeps the cache alive.
    fn open_cold(storage: &Arc<dyn StorageProvider>) -> (Supertable, TempDir) {
        let cache_dir = TempDir::new().expect("cache dir");
        let cache = lazy_disk_cache_without_promotion(Arc::clone(storage), cache_dir.path());
        let st = Supertable::open(
            sidecar_test_options()
                .with_storage(Arc::clone(storage))
                .with_disk_cache(cache),
        )
        .expect("open cold");
        (st, cache_dir)
    }

    /// Open `entry`'s reader the way the id read does, so a test can count
    /// only the GETs of the read itself.
    fn open_entry(manifest: &ManifestSnapshot, entry: &SuperfileEntry) -> Arc<SuperfileReader> {
        block_on(dispatch::open_reader(
            &manifest.options.store,
            manifest.options.disk_cache.as_ref(),
            manifest.options.storage.as_ref(),
            entry,
            ReadIntent::Stream,
        ))
        .expect("open the superfile")
    }

    /// Every row's `_id` of the superfile at `path`, read from its Parquet
    /// `_id` column straight from the file's bytes: an oracle that shares no
    /// reader or cache with the read it checks.
    fn column_ids_of(path: &Path) -> Vec<i128> {
        let bytes = Bytes::from(fs::read(path).expect("read the superfile"));
        let reader = SuperfileReader::open(bytes).expect("open the superfile");
        let every: Vec<u32> = (0..reader.n_docs() as u32).collect();
        let id_column = reader.id_column().to_string();
        let batch = reader
            .take_by_local_doc_ids_from_parquet(&every, &[id_column.as_str()])
            .expect("read the `_id` column");
        id_values_from_batch(&batch).expect("decimal `_id`")
    }

    /// Every row's `_id` of `entry`, read the way a placement build reads it.
    fn every_row_id(manifest: &ManifestSnapshot, entry: &SuperfileEntry) -> Vec<i128> {
        let every = Arc::new((0..entry.n_docs as u32).collect::<Vec<u32>>());
        block_on(read_ids_for_locals(
            manifest,
            entry,
            &every,
            &manifest.options.id_column,
            false,
            &None,
        ))
        .expect("every row's id")
    }

    /// The one superfile under `root`'s data directory, found without opening
    /// the table, so nothing reads it before a test edits it.
    fn only_data_file(root: &Path) -> std::path::PathBuf {
        let mut files: Vec<_> = fs::read_dir(root.join("data"))
            .expect("data directory")
            .map(|e| e.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1, "one superfile");
        files.remove(0)
    }

    /// Where the superfile at `path` keeps its id sidecar, from its footer.
    fn sidecar_range_of(path: &Path) -> (u64, u64) {
        let bytes = fs::read(path).expect("read the superfile");
        let kvs = read_kv_metadata(&bytes).expect("superfile footer");
        let at = |key: &str| -> u64 { kvs[key].parse().expect("a byte offset") };
        let offset = at(kv::IDS_OFFSET);
        (offset, offset + at(kv::IDS_LENGTH))
    }

    /// A cold placement build over a file with several row groups reads the
    /// stable-id sidecar, one range of a few bytes per row, rather than the
    /// `_id` column's chunk in every row group.
    #[test]
    fn a_cold_placement_build_reads_the_id_sidecar_in_one_range() {
        let dir = TempDir::new().expect("tempdir");
        let local = Arc::new(
            LocalFsStorageProvider::new_with_meter(dir.path(), UsageMeter::new()).expect("storage"),
        );
        let storage: Arc<dyn StorageProvider> = local.clone();
        write_sidecar_test_file(&storage);

        let (st, _cache_dir) = open_cold(&storage);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = Arc::clone(&manifest.superfiles[0]);
        assert_eq!(entry.vector_layout, VectorLayout::MultiCellIvf);
        open_entry(manifest, &entry);
        let before = local.usage_meter().snapshot();
        block_on(lookup_user_placements_by_id(
            manifest,
            &[entry.id_min, entry.id_max],
            &None,
        ))
        .expect("placements");
        let io = local.usage_meter().snapshot().since(&before);
        // The `_id` column instead costs a GET per row-group chunk, and more
        // where its pages are fetched apart.
        assert!(
            io.get_count <= SIDECAR_PLACEMENT_MAX_GETS,
            "a cold placement build must read the id sidecar in one range: {io:?}"
        );
        assert_places_every_row(manifest);

        // Routing asks for every row with the inline region allowed; cold, the
        // sidecar still serves it in one range rather than a read per cell.
        let (st, _cache_dir) = open_cold(&storage);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = Arc::clone(&manifest.superfiles[0]);
        open_entry(manifest, &entry);
        let every_row = Arc::new((0..entry.n_docs as u32).collect::<Vec<u32>>());
        let before = local.usage_meter().snapshot();
        let ids = block_on(read_ids_for_locals(
            manifest,
            &entry,
            &every_row,
            &manifest.options.id_column,
            true,
            &None,
        ))
        .expect("every row's id");
        let io = local.usage_meter().snapshot().since(&before);
        // The inline region instead costs a GET per cell.
        assert!(
            io.get_count <= SIDECAR_PLACEMENT_MAX_GETS,
            "an every-row read must take the sidecar before the inline region: {io:?}"
        );
        assert_eq!(
            ids,
            parquet_column_ids(manifest, &entry),
            "the sidecar's ids, row for row, are the `_id` column's"
        );
    }

    /// A source over a superfile's bytes that counts the reads of exactly its
    /// id sidecar (the open's own footer read may overlap the sidecar and is
    /// not one) and can fail them, standing in for object storage so a test
    /// decides what the sidecar read returns.
    struct SidecarSource {
        inner: BytesLazyByteSource,
        sidecar: (u64, u64),
        fail: AtomicBool,
        reads: AtomicUsize,
        /// Whether the source says its bytes need no download.
        local: AtomicBool,
    }

    #[async_trait]
    impl LazyByteSource for SidecarSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            if (start, start + len) == self.sidecar {
                self.reads.fetch_add(1, Ordering::Relaxed);
                if self.fail.load(Ordering::Relaxed) {
                    return Err(LazyByteSourceError::OutOfBounds {
                        start,
                        len,
                        size: 0,
                    });
                }
            }
            self.inner.range(start, len).await
        }

        fn is_local(&self, _start: u64, _len: u64) -> bool {
            self.local.load(Ordering::Relaxed)
        }
    }

    /// A reader cache that holds one prebuilt reader, so a table's own id
    /// read goes through a reader whose byte source the test controls.
    struct OneReader {
        uri: SuperfileUri,
        reader: StdMutex<Arc<SuperfileReader>>,
    }

    impl OneReader {
        fn new(uri: SuperfileUri, reader: Arc<SuperfileReader>) -> Self {
            Self {
                uri,
                reader: StdMutex::new(reader),
            }
        }

        /// Swap in `reader`, as the cache does when it evicts a file and
        /// opens it again.
        fn replace(&self, reader: Arc<SuperfileReader>) {
            *self.reader.lock().expect("lock") = reader;
        }
    }

    impl SuperfileReaderCache for OneReader {
        fn reader(&self, uri: &SuperfileUri) -> Result<Arc<SuperfileReader>, ReaderCacheError> {
            match *uri == self.uri {
                true => Ok(Arc::clone(&self.reader.lock().expect("lock"))),
                false => Err(ReaderCacheError::NotFound { uri: *uri }),
            }
        }

        fn insert(&self, _uri: SuperfileUri, _bytes: Bytes) -> Result<(), ReaderCacheError> {
            Ok(())
        }

        fn resident_bytes(&self) -> usize {
            0
        }
    }

    /// A lazy reader over `source`.
    fn lazy_reader_over(source: &Arc<SidecarSource>) -> Arc<SuperfileReader> {
        let source: Arc<dyn LazyByteSource> = source.clone();
        Arc::new(block_on(SuperfileReader::open_lazy(source)).expect("open lazy"))
    }

    /// What the cold sidecar tests read through: the table, its one-reader
    /// cache, the source behind that reader, the `_id` column of the file as
    /// written (read straight from its bytes), and the table's directory.
    struct SidecarTable {
        st: Supertable,
        cache: Arc<OneReader>,
        source: Arc<SidecarSource>,
        want: Vec<i128>,
        _dir: TempDir,
    }

    /// The cold sidecar tests' file read through a lazy reader over its bytes
    /// (as written, or damaged by `damage`), whose sidecar reads fail when
    /// `fail` is set.
    fn table_over_sidecar_source(
        damage: Option<fn(&[u8], usize) -> Vec<u8>>,
        fail: bool,
    ) -> SidecarTable {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        write_sidecar_test_file(&storage);
        let path = only_data_file(dir.path());
        let want = column_ids_of(&path);
        let written = fs::read(&path).expect("read the superfile");
        let bytes = match damage {
            Some(damage) => damage(&written, 0),
            None => written,
        };
        let source = Arc::new(SidecarSource {
            inner: BytesLazyByteSource::new(Bytes::from(bytes)),
            sidecar: sidecar_range_of(&path),
            fail: AtomicBool::new(fail),
            reads: AtomicUsize::new(0),
            local: AtomicBool::new(false),
        });
        let probe = Supertable::open(sidecar_test_options().with_storage(Arc::clone(&storage)))
            .expect("open");
        let uri = probe.reader().expect("reader").manifest().superfiles[0].uri;
        let cache = Arc::new(OneReader::new(uri, lazy_reader_over(&source)));
        let store: Arc<dyn SuperfileReaderCache> = cache.clone();
        let st = Supertable::open(
            sidecar_test_options()
                .with_storage(storage)
                .with_store(store),
        )
        .expect("open over the test's reader");
        SidecarTable {
            st,
            cache,
            source,
            want,
            _dir: dir,
        }
    }

    /// The placement index `manifest`'s table keeps for its one file, by kind.
    fn kept_placement(manifest: &ManifestSnapshot) -> &'static str {
        let cache = block_on(manifest.options.gapped_id_placement_cache.lock());
        let cell = cache
            .entries
            .get(&manifest.superfiles[0].uri)
            .expect("the lookup kept an index");
        match cell.get().expect("built").as_ref() {
            GappedPlacementIndex::Packed(kept) if kept.get().is_none() => "in file",
            GappedPlacementIndex::Packed(_) => "packed",
            GappedPlacementIndex::Sorted(_) => "sorted",
        }
    }

    /// With the file on the disk cache, rows are found in its own id sidecar
    /// and no copy of the ids is kept.
    #[test]
    fn a_cached_file_keeps_no_ids_in_memory() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        write_sidecar_test_file(&storage);
        let (st, _cache_dir) = open_cold(&storage);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        assert_places_every_row(manifest);
        assert_eq!(kept_placement(manifest), "in file");
    }

    /// Without a disk cache the packed sidecar is kept, so later lookups read
    /// nothing from storage. A sidecar that is damaged or cannot be read
    /// leaves the sorted copy of the `_id` column. Every id lands on its row
    /// each way.
    #[test]
    fn an_uncached_file_keeps_its_packed_ids_or_a_sorted_copy() {
        type Damage = fn(&[u8], usize) -> Vec<u8>;
        let cases: [(Option<Damage>, bool, &str); 4] = [
            (None, false, "packed"),
            (Some(with_damaged_id_block), false, "sorted"),
            (Some(with_shifted_id_block), false, "sorted"),
            (None, true, "sorted"),
        ];
        for (damage, fail, kept) in cases {
            let SidecarTable {
                st,
                source,
                want,
                _dir: _keep_dir,
                ..
            } = table_over_sidecar_source(damage, fail);
            let reader = st.reader().expect("reader");
            let manifest = reader.manifest();
            let mut reads = Vec::new();
            for _ in 0..2 {
                let placed = block_on(lookup_user_placements_by_id(manifest, &want, &None))
                    .expect("placements");
                let locals: Vec<u32> = placed.iter().map(|(_, local)| *local).collect();
                assert_eq!(locals, (0..want.len() as u32).collect::<Vec<_>>(), "{kept}");
                reads.push(source.reads.load(Ordering::Relaxed));
            }
            assert_eq!(kept_placement(manifest), kept);
            assert_eq!(
                reads[0], reads[1],
                "{kept}: the second lookup read ids again"
            );
        }
    }

    /// While the file's bytes are local, its sidecar is searched where it is.
    /// Once they are not, as after the cache evicts the file, the next lookup
    /// downloads the sidecar once and later ones read what it kept.
    #[test]
    fn a_file_that_leaves_the_cache_keeps_its_packed_ids() {
        let table = table_over_sidecar_source(None, false);
        table.source.local.store(true, Ordering::Relaxed);
        let reader = table.st.reader().expect("reader");
        let manifest = reader.manifest();
        let lookup = || {
            let placed = block_on(lookup_user_placements_by_id(manifest, &table.want, &None))
                .expect("placements");
            let locals: Vec<u32> = placed.iter().map(|(_, local)| *local).collect();
            assert_eq!(locals, (0..table.want.len() as u32).collect::<Vec<_>>());
            table.source.reads.load(Ordering::Relaxed)
        };
        lookup();
        assert_eq!(kept_placement(manifest), "in file");
        let while_local = lookup();
        assert_eq!(kept_placement(manifest), "in file");

        table.source.local.store(false, Ordering::Relaxed);
        assert_eq!(lookup(), while_local + 1, "downloaded once");
        assert_eq!(kept_placement(manifest), "packed");
        assert_eq!(lookup(), while_local + 1, "then read from what was kept");
    }

    /// Once a file's rows are found through its sidecar, a lookup whose sidecar
    /// read fails finds them through the `_id` column, and the next lookup reads
    /// the sidecar again.
    #[test]
    fn a_lookup_whose_sidecar_read_fails_uses_the_column() {
        let table = table_over_sidecar_source(None, false);
        table.source.local.store(true, Ordering::Relaxed);
        let reader = table.st.reader().expect("reader");
        let manifest = reader.manifest();
        let lookup = || {
            let before = table.source.reads.load(Ordering::Relaxed);
            let placed = block_on(lookup_user_placements_by_id(manifest, &table.want, &None))
                .expect("placements");
            let locals: Vec<u32> = placed.iter().map(|(_, local)| *local).collect();
            assert_eq!(locals, (0..table.want.len() as u32).collect::<Vec<_>>());
            assert_eq!(kept_placement(manifest), "in file");
            table.source.reads.load(Ordering::Relaxed) - before
        };
        lookup();

        table.source.fail.store(true, Ordering::Relaxed);
        assert!(lookup() >= 1, "the sidecar was tried");

        table.source.fail.store(false, Ordering::Relaxed);
        assert_eq!(lookup(), 1, "the sidecar answers again");
    }

    /// A sidecar read that fails falls back to the `_id` column for that read
    /// only: the answer is the column's, the sidecar is not taken for
    /// damaged, and the next read tries the sidecar again.
    #[test]
    fn a_failed_sidecar_fetch_reads_the_column_and_keeps_the_sidecar() {
        let SidecarTable {
            st,
            source,
            want,
            _dir: _keep_dir,
            ..
        } = table_over_sidecar_source(None, true);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = Arc::clone(&manifest.superfiles[0]);
        assert_eq!(every_row_id(manifest, &entry), want, "the column answers");
        assert_eq!(
            source.reads.load(Ordering::Relaxed),
            1,
            "the sidecar was tried"
        );
        assert!(
            !manifest
                .options
                .damaged_id_sidecars
                .lock()
                .expect("lock")
                .contains(&entry.uri),
            "a failed read says nothing about the sidecar's bytes"
        );
        assert_eq!(every_row_id(manifest, &entry), want);
        assert_eq!(
            source.reads.load(Ordering::Relaxed),
            2,
            "the next read tries the sidecar again"
        );
    }

    /// A sidecar that does not decode, or decodes to ids the footer disagrees
    /// with, is read once: the answer is the column's, the table remembers
    /// the file, and a later read does not fetch the sidecar again, even
    /// through a new reader after the cache evicted the first.
    #[test]
    fn a_damaged_sidecar_is_read_once_then_the_column_answers() {
        type Damage = fn(&[u8], usize) -> Vec<u8>;
        let damages: [(&str, Damage); 2] = [
            ("a block that does not decode", with_damaged_id_block),
            ("a block of wrong ids", with_shifted_id_block),
        ];
        for (what, damage) in damages {
            let SidecarTable {
                st,
                cache,
                source,
                want,
                _dir: _keep_dir,
            } = table_over_sidecar_source(Some(damage), false);
            let reader = st.reader().expect("reader");
            let manifest = reader.manifest();
            let entry = Arc::clone(&manifest.superfiles[0]);
            assert_eq!(
                every_row_id(manifest, &entry),
                want,
                "{what}: the column answers"
            );
            assert_eq!(source.reads.load(Ordering::Relaxed), 1, "{what}");
            assert!(
                manifest
                    .options
                    .damaged_id_sidecars
                    .lock()
                    .expect("lock")
                    .contains(&entry.uri),
                "{what}: the table remembers the damaged sidecar"
            );
            cache.replace(lazy_reader_over(&source));
            assert_eq!(every_row_id(manifest, &entry), want, "{what}");
            assert_eq!(
                source.reads.load(Ordering::Relaxed),
                1,
                "{what}: a damaged sidecar is not fetched again"
            );
        }
    }

    /// Rows per commit in the merged-file placement test.
    const MERGED_PLACEMENT_ROWS: usize = 500;
    /// Commits the merged-file placement test compacts into one file.
    const MERGED_PLACEMENT_COMMITS: u64 = 4;
    /// Fragment count that triggers a merge: as soon as there are two.
    const MERGE_AT_FRAGMENTS: u64 = 2;

    #[test]
    fn a_merged_cell_packed_file_places_every_row() {
        // Compaction rewrites the commits into one cell-packed file, the shape
        // a long-lived table's files have.
        let dim = 16;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(options_one_superfile_per_commit(dim).with_storage(storage))
            .expect("create");
        for c in 0..MERGED_PLACEMENT_COMMITS {
            let mut w = st.writer().expect("writer");
            let start = c * MERGED_PLACEMENT_ROWS as u64;
            w.append(&build_vector_batch(
                start,
                MERGED_PLACEMENT_ROWS,
                dim,
                schema.clone(),
            ))
            .expect("append");
            w.commit().expect("commit");
        }
        st.optimize(&OptimizeOptions::compact(CompactionSettings {
            min_superfiles_for_merge: MERGE_AT_FRAGMENTS,
            ..CompactionSettings::default()
        }))
        .expect("optimize");

        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        assert_eq!(
            manifest.superfiles.len(),
            1,
            "the commits merged into one file"
        );
        let entry = &manifest.superfiles[0];
        assert_eq!(entry.vector_layout, VectorLayout::MultiCellIvf);
        assert_eq!(
            entry.n_docs,
            MERGED_PLACEMENT_COMMITS * MERGED_PLACEMENT_ROWS as u64
        );
        assert_places_every_row(manifest);
    }

    /// A sidecar written by compaction is read cold like a commit's: from the
    /// sidecar, once, with the same ids, row for row, as the merged file's
    /// `_id` column.
    #[test]
    fn a_merged_files_sidecar_is_read_cold() {
        let dim = SIDECAR_PLACEMENT_DIM;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let uri = {
            let st = Supertable::create(sidecar_test_options().with_storage(Arc::clone(&storage)))
                .expect("create");
            for _ in 0..MERGED_PLACEMENT_COMMITS {
                let mut w = st.writer().expect("writer");
                w.append(&wide_title_batch(
                    SIDECAR_PLACEMENT_ROW_GROUP_ROWS,
                    dim,
                    schema.clone(),
                ))
                .expect("append");
                w.commit().expect("commit");
            }
            st.optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_FRAGMENTS,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
            let reader = st.reader().expect("reader");
            assert_eq!(reader.manifest().superfiles.len(), 1, "the commits merged");
            reader.manifest().superfiles[0].uri
        };
        let path = dir.path().join(uri.storage_path());
        let source = Arc::new(SidecarSource {
            inner: BytesLazyByteSource::new(Bytes::from(fs::read(&path).expect("read"))),
            sidecar: sidecar_range_of(&path),
            fail: AtomicBool::new(false),
            reads: AtomicUsize::new(0),
            local: AtomicBool::new(false),
        });
        let st = Supertable::open(
            sidecar_test_options()
                .with_storage(storage)
                .with_store(Arc::new(OneReader::new(uri, lazy_reader_over(&source)))),
        )
        .expect("open over the test's reader");
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = Arc::clone(&manifest.superfiles[0]);
        assert_eq!(every_row_id(manifest, &entry), column_ids_of(&path));
        assert_eq!(
            source.reads.load(Ordering::Relaxed),
            1,
            "the cold read took the merged file's sidecar"
        );
    }

    /// Every row's `_id` of `entry`, read from the Parquet `_id` column
    /// itself: the oracle the placement map is checked against, independent
    /// of the stable-id sidecar the map is built from.
    fn parquet_column_ids(manifest: &ManifestSnapshot, entry: &SuperfileEntry) -> Vec<i128> {
        let reader = block_on(dispatch::open_reader(
            &manifest.options.store,
            manifest.options.disk_cache.as_ref(),
            manifest.options.storage.as_ref(),
            entry,
            ReadIntent::Stream,
        ))
        .expect("open the superfile");
        let locals: Vec<u32> = (0..entry.n_docs as u32).collect();
        let batch = block_on(take_rows_byte_source(
            &reader,
            &locals,
            &[manifest.options.id_column.as_str()],
            None,
            None,
        ))
        .expect("read the `_id` column");
        id_values_from_batch(&batch).expect("decimal `_id`")
    }

    /// Place every id in the table and check each lands on its own row. The
    /// rows' ids come from the Parquet `_id` column, not the sidecar the map
    /// is built from, so the two must agree on row order.
    fn assert_places_every_row(manifest: &ManifestSnapshot) {
        for entry in manifest.superfiles.iter() {
            let ids = parquet_column_ids(manifest, entry);
            let placed =
                block_on(lookup_user_placements_by_id(manifest, &ids, &None)).expect("placements");
            for (local, (owner, placed_local)) in placed.iter().enumerate() {
                assert_eq!(
                    owner.uri, entry.uri,
                    "id {} placed in the wrong file",
                    ids[local]
                );
                assert_eq!(
                    *placed_local as usize, local,
                    "id {} placed on the wrong row",
                    ids[local]
                );
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gapped_id_placement_cache_places_reuses_and_prunes_monotonically() {
        let dim = 16;
        let opts = options_one_superfile_per_commit(dim);
        let store = Arc::clone(&opts.store);
        let opts = Arc::new(opts);

        // Gapped: ids {0,5,10} -> span 11 != n_docs 3.
        let gapped = insert_gapped_entry(&[0, 5, 10], dim, &store, 0xA1);
        // Contiguous: ids {100,101,102} -> span 3 == n_docs 3 (arithmetic).
        let contig = contiguous_entry(100, 3, 0xC0);

        let m = ManifestSnapshot::new(
            1,
            Arc::clone(&opts),
            vec![Arc::clone(&gapped), Arc::clone(&contig)],
            None,
            None,
        );

        // Placement is correct for both kinds (same result the old full-scan
        // produced): gapped ids resolve to their Parquet row, contiguous by
        // arithmetic.
        let got = super::lookup_user_placements_by_id(&m, &[0, 5, 10, 100], &None)
            .await
            .expect("placements");
        assert_eq!((got[0].0.uri, got[0].1), (gapped.uri, 0));
        assert_eq!((got[1].0.uri, got[1].1), (gapped.uri, 1));
        assert_eq!((got[2].0.uri, got[2].1), (gapped.uri, 2));
        assert_eq!((got[3].0.uri, got[3].1), (contig.uri, 0));

        // Only the gapped superfile is cached; contiguous never is.
        let first_index = {
            let cache = opts.gapped_id_placement_cache.lock().await;
            assert_eq!(
                cache.entries.len(),
                1,
                "only the gapped superfile is cached"
            );
            assert!(cache.entries.contains_key(&gapped.uri));
            assert!(
                !cache.entries.contains_key(&contig.uri),
                "contiguous entries resolve by arithmetic and are never cached"
            );
            Arc::clone(
                cache
                    .entries
                    .get(&gapped.uri)
                    .expect("cell")
                    .get()
                    .expect("index built"),
            )
        };

        // A second query reuses the same index (built once, not per query).
        super::lookup_user_placements_by_id(&m, &[5], &None)
            .await
            .expect("2nd query");
        {
            let cache = opts.gapped_id_placement_cache.lock().await;
            let second_index = Arc::clone(
                cache
                    .entries
                    .get(&gapped.uri)
                    .expect("cell")
                    .get()
                    .expect("index built"),
            );
            assert!(
                Arc::ptr_eq(&first_index, &second_index),
                "cached index reused, not rebuilt"
            );
        }

        // A NEWER generation whose live set drops the old gapped superfile
        // evicts its map (bounded to the live read set, no lifetime growth).
        let gapped2 = insert_gapped_entry(&[200, 205, 210], dim, &store, 0xB2);
        let m_next =
            ManifestSnapshot::new(2, Arc::clone(&opts), vec![Arc::clone(&gapped2)], None, None);
        super::lookup_user_placements_by_id(&m_next, &[200, 210], &None)
            .await
            .expect("next-gen query");
        {
            let cache = opts.gapped_id_placement_cache.lock().await;
            assert!(
                !cache.entries.contains_key(&gapped.uri),
                "superseded gapped superfile is evicted by the newer generation"
            );
            assert!(
                cache.entries.contains_key(&gapped2.uri),
                "the live gapped superfile is cached"
            );
            assert_eq!(cache.entries.len(), 1);
            assert_eq!(cache.pruned_through, 2);
        }

        // An OLDER generation (version 1 < the watermark 2) must NOT evict the
        // newer generation's map, even though gapped2 isn't in its live set --
        // otherwise concurrent MVCC snapshots ping-pong rebuilds. It only
        // rebuilds its own gapped map.
        super::lookup_user_placements_by_id(&m, &[0], &None)
            .await
            .expect("older-gen query");
        {
            let cache = opts.gapped_id_placement_cache.lock().await;
            assert!(
                cache.entries.contains_key(&gapped2.uri),
                "older generation did not evict the newer generation's map"
            );
            assert!(
                cache.entries.contains_key(&gapped.uri),
                "older generation rebuilt its own map"
            );
            assert_eq!(cache.entries.len(), 2);
            assert_eq!(
                cache.pruned_through, 2,
                "prune watermark stays at the newest generation seen"
            );
        }
    }

    /// `lookup_user_placements_in` places ids only in the superfiles it
    /// searches, and never reads nor caches the others' `_id` columns.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn placement_lookup_skips_unsearched_gapped_superfiles() {
        let dim = 16;
        let opts = options_one_superfile_per_commit(dim);
        let store = Arc::clone(&opts.store);
        let opts = Arc::new(opts);
        // Overlapping gapped spans, so every id falls in both files' spans.
        let searched = insert_gapped_entry(&[0, 4, 8], dim, &store, 0xA1);
        let skipped = insert_gapped_entry(&[2, 6, 10], dim, &store, 0xB2);
        let m = ManifestSnapshot::new(
            1,
            Arc::clone(&opts),
            vec![Arc::clone(&searched), Arc::clone(&skipped)],
            None,
            None,
        );

        let got = lookup_user_placements_in(&m, &[4, 6], &None, |entry| entry.uri == searched.uri)
            .await
            .expect("placements");
        let (owner, local) = got[0].as_ref().expect("id 4 is in the searched file");
        assert_eq!((owner.uri, *local), (searched.uri, 1));
        assert!(got[1].is_none(), "id 6 lives only in the skipped file");

        let cache = opts.gapped_id_placement_cache.lock().await;
        assert!(cache.entries.contains_key(&searched.uri));
        assert!(
            !cache.entries.contains_key(&skipped.uri),
            "the skipped file's placement index is never built"
        );
    }

    #[test]
    fn vector_search_k_zero_short_circuits() {
        let st = Supertable::create(options_one_superfile_per_commit(16)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        w.append(&build_vector_batch(0, 8, 16, schema)).expect("a");
        w.commit().expect("c");
        let r = st.reader().expect("reader");
        let q = vec![0.1f32; 16];
        let hits = r
            .vector_hits("emb", &q, 0, VectorSearchOptions::new(), None)
            .expect("query");
        assert!(hits.is_empty());
    }

    #[test]
    fn vector_search_returns_ascending_distance_order() {
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        w.append(&build_vector_batch(0, 8, dim, schema)).expect("a");
        w.commit().expect("c");
        let r = st.reader().expect("reader");
        // Query vector resembling row 0's pattern.
        let mut q = vec![0.0f32; dim];
        for (d, x) in q.iter_mut().enumerate() {
            *x = (d as f32) / 100.0 + 0.001;
        }
        let hits = r
            .vector_hits("emb", &q, 5, VectorSearchOptions::new(), None)
            .expect("query");
        assert!(!hits.is_empty());
        for w in hits.windows(2) {
            assert!(
                w[0].score <= w[1].score,
                "expected ascending: {:?} then {:?}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn vector_search_top_k_caps_at_k() {
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        // Three commits → three superfiles × 8 docs = 24 docs.
        for chunk in 0..3u64 {
            w.append(&build_vector_batch(chunk * 8, 8, dim, schema.clone()))
                .expect("a");
            w.commit().expect("c");
        }
        let r = st.reader().expect("reader");
        let q = vec![0.1f32; dim];
        let hits = r
            .vector_hits("emb", &q, 7, VectorSearchOptions::new(), None)
            .expect("query");
        assert_eq!(hits.len(), 7);
    }

    #[test]
    fn vector_search_global_selection_recovers_neighbors_under_low_budget() {
        // 10 superfiles × 16 one-hot docs. Query e_0's true neighbors are
        // the 10 docs with id % dim == 0 (one per superfile) at cosine
        // distance 0; every other doc is orthogonal (distance 1). With
        // nprobe = 1 the global budget is only 10 clusters across all 10
        // superfiles — so this exercises real cross-superfile cluster
        // pruning (most of the 10 × n_cent clusters are skipped), and
        // recall@10 must still recover the concentrated neighbors.
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        let n_seg = 10u64;
        for chunk in 0..n_seg {
            w.append(&build_vector_batch(chunk * 16, 16, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
        }
        assert_eq!(st.reader().expect("reader").n_superfiles(), n_seg as usize);

        let mut q = vec![0f32; dim];
        q[0] = 1.0;
        let opts = VectorSearchOptions::new().with_nprobe(1);
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 10, opts, None)
            .expect("query");

        let exact_neighbors = hits.iter().filter(|h| h.score < 1e-3).count();
        assert!(
            exact_neighbors >= 9,
            "recall@10 ≥ 0.90 under aggressive global cluster pruning; \
             recovered {exact_neighbors}/10 exact neighbors"
        );
    }

    #[test]
    fn vector_search_carries_superfile_uris_for_multi_superfile_results() {
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        for chunk in 0..3u64 {
            w.append(&build_vector_batch(chunk * 8, 8, dim, schema.clone()))
                .expect("a");
            w.commit().expect("c");
        }
        let r = st.reader().expect("reader");
        let q = vec![0.1f32; dim];
        let hits = r
            .vector_hits("emb", &q, 24, VectorSearchOptions::new(), None)
            .expect("query");
        let superfile_uris: HashSet<_> = hits.iter().map(|h| h.superfile).collect();
        // All three superfiles should contribute (high k pulls from
        // each).
        assert_eq!(superfile_uris.len(), 3);
    }

    #[test]
    fn vector_search_oracle_top_k_set_matches_single_superfile() {
        // Vector distances are superfile-independent — cosine /
        // L2-sq are functions of the query + per-doc vector only.
        // So the per-superfile-top-k → global-top-k pattern recovers
        // the same set as a single-superfile search, modulo each
        // IVF's nprobe-driven recall (we use a high-recall config).
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        // 24 docs across 3 superfiles.
        for chunk in 0..3u64 {
            w.append(&build_vector_batch(chunk * 8, 8, dim, schema.clone()))
                .expect("a");
            w.commit().expect("c");
        }
        let oracle = build_oracle_superfile(24, dim);

        // High-recall config: full nprobe + plenty of rerank.
        let opts = VectorSearchOptions::new().with_nprobe(4);

        // Query targets dim 0 — closest neighbors are docs whose
        // global id is 0 mod dim (i.e. 0 and 16 in 24 docs at
        // dim=16). Other docs have orthogonal vectors and contribute
        // cosine distance = 1.0.
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;

        // The oracle is a single-superfile `SuperfileReader` whose search
        // is async-only; drive it on a throwaway runtime. The supertable
        // reader below uses its sync public API.
        let oracle_hits =
            block_on(oracle.vector_hits_async("emb", &q, 2, opts)).expect("oracle query");
        let oracle_globals: HashSet<u32> = oracle_hits.iter().map(|(d, _)| *d).collect();
        assert_eq!(oracle_globals, [0u32, 16].iter().copied().collect());

        let st_reader = st.reader().expect("reader");
        let st_hits = st_reader
            .vector_hits("emb", &q, 2, opts, None)
            .expect("supertable query");
        let manifest = st_reader.manifest();
        let st_globals: HashSet<u32> = st_hits
            .iter()
            .map(|h| {
                let seg_idx = manifest
                    .superfiles
                    .iter()
                    .position(|e| e.uri == h.superfile)
                    .expect("superfile in manifest");
                (seg_idx as u32) * 8 + h.local_doc_id
            })
            .collect();
        assert_eq!(st_hits.len(), oracle_hits.len());
        assert_eq!(st_globals, oracle_globals);
    }

    #[test]
    fn vector_search_unknown_column_errors() {
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        w.append(&build_vector_batch(0, 8, dim, schema)).expect("a");
        w.commit().expect("c");
        let r = st.reader().expect("reader");
        let q = vec![0.1f32; dim];
        let err = r
            .vector_hits("nope", &q, 5, VectorSearchOptions::new(), None)
            .expect_err("expected error");
        // Undeclared columns are rejected up front with a naming error —
        // not the old shape (silent metric default + blind per-superfile
        // probe, surfacing later as a kernel decode error).
        assert!(
            matches!(&err, QueryError::InvalidQuery(m) if m.contains("unknown vector column")),
            "got {err:?}"
        );
    }

    /// A query vector of the wrong length is the caller's mistake, named as
    /// such before any probe runs, not a mismatch found deep in the index.
    #[test]
    fn vector_search_wrong_dimension_errors() {
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        w.append(&build_vector_batch(0, 8, dim, schema)).expect("a");
        w.commit().expect("c");
        let r = st.reader().expect("reader");
        for len in [dim - 1, dim + 1] {
            let q = vec![0.1f32; len];
            let err = r
                .vector_hits("emb", &q, 5, VectorSearchOptions::new(), None)
                .expect_err("expected error");
            assert!(
                matches!(&err, QueryError::InvalidQuery(m) if m.contains("dimensions")),
                "len {len}: got {err:?}"
            );
        }
    }

    // ---- Tombstone filter helper: direct-call coverage --------------
    //
    // Exercises `apply_tombstone_filter` against a synthesized
    // bitmap + hit list without going through the full IVF +
    // lazy-source vector search path. The hook logic is identical
    // to the FTS path (both drop hits whose `local_doc_id` is in
    // the per-superfile bitmap); this direct test pins the
    // contract for the vector side.

    use datafusion::logical_expr::Expr;
    use tempfile::TempDir;
    use uuid::Uuid;

    use crate::{
        runtime_metrics::{UsageMeter, op_stats::with_op_stats},
        storage::{LocalFsStorageProvider, StorageProvider},
        supertable::{
            manifest::{SuperfileEntry, SuperfileUri},
            options::DEFAULT_SUPERFILES_IN_FLIGHT,
            query::SuperfileHit,
            tombstones::{SidecarCache, TombstoneSeqView, cache::DEFAULT_SEAL_TTL},
            wal::{WalStore, tombstones_codec::TombstonesSidecar},
        },
    };

    fn synthetic_entry(superfile_id: Uuid) -> SuperfileEntry {
        SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id,
            uri: SuperfileUri(superfile_id),
            n_docs: 100,
            id_min: 0,
            id_max: 99,
            scalar_stats: ScalarStats::default(),
            fts_summary: std::collections::HashMap::new(),
            vector_summary: std::collections::HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn apply_tombstone_filter_drops_set_bits() {
        // Build a SidecarCache backed by a real (LocalFs) storage so
        // the hook exercises the same cache machinery that the
        // production query path uses.
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let ws = WalStore::new(Arc::clone(&storage));
        let sf_id = Uuid::from_u128(0xFEEDFACE);
        let cache = Arc::new(SidecarCache::new(
            ws.clone(),
            DEFAULT_SEAL_TTL,
            Arc::new(TombstoneSeqView {
                manifest_id: 1,
                seqs: [(sf_id, 1u64)].into_iter().collect(),
            }),
            DEFAULT_SUPERFILES_IN_FLIGHT,
        ));
        // Pre-populate a sidecar with doc-ids 1, 3, 5 set.
        let mut bitmap = roaring::RoaringBitmap::new();
        bitmap.insert(1);
        bitmap.insert(3);
        bitmap.insert(5);
        ws.put_tombstones(sf_id, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put sidecar");

        let entry = synthetic_entry(sf_id);
        let mut hits: Vec<SuperfileHit> = (0..8u32)
            .map(|d| SuperfileHit {
                superfile: entry.uri,
                local_doc_id: d,
                score: d as f32,
                stable_id: None,
            })
            .collect();

        crate::supertable::query::dispatch::apply_tombstone_filter(
            Some(&cache),
            &entry,
            &mut hits,
            std::time::Instant::now(),
        )
        .expect("filter");

        let remaining: Vec<u32> = hits.iter().map(|h| h.local_doc_id).collect();
        assert_eq!(remaining, vec![0u32, 2, 4, 6, 7]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn apply_tombstone_filter_is_no_op_without_cache() {
        let entry = synthetic_entry(Uuid::from_u128(0xABCD));
        let mut hits: Vec<SuperfileHit> = (0..4u32)
            .map(|d| SuperfileHit {
                superfile: entry.uri,
                local_doc_id: d,
                score: 0.0,
                stable_id: None,
            })
            .collect();
        let original = hits.clone();
        crate::supertable::query::dispatch::apply_tombstone_filter(
            None,
            &entry,
            &mut hits,
            std::time::Instant::now(),
        )
        .expect("no-cache");
        assert_eq!(hits, original);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn apply_tombstone_filter_short_circuits_on_empty_bitmap() {
        // Superfile absent from the seq map → the cache answers
        // "no tombstones" authoritatively (zero GETs) and
        // `bitmap.is_empty()` short-circuits the filter loop.
        // Hit list is unchanged.
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let ws = WalStore::new(Arc::clone(&storage));
        let cache = Arc::new(SidecarCache::new(
            ws,
            DEFAULT_SEAL_TTL,
            Arc::new(TombstoneSeqView::default()),
            DEFAULT_SUPERFILES_IN_FLIGHT,
        ));

        let entry = synthetic_entry(Uuid::from_u128(0x1111));
        let mut hits: Vec<SuperfileHit> = (0..4u32)
            .map(|d| SuperfileHit {
                superfile: entry.uri,
                local_doc_id: d,
                score: 0.0,
                stable_id: None,
            })
            .collect();
        let original = hits.clone();
        crate::supertable::query::dispatch::apply_tombstone_filter(
            Some(&cache),
            &entry,
            &mut hits,
            std::time::Instant::now(),
        )
        .expect("filter");
        assert_eq!(hits, original);
    }

    /// A cell listed in a superfile's vector summary is routable and
    /// contributes a posting entry — unless the manifest marks it
    /// superseded (its on-disk blocks replaced by an in-place split), in
    /// which case it is dropped from the posting map so it is never
    /// selected, scored, or fetched. Supersession is keyed per superfile,
    /// so an entry for a different superfile leaves this one untouched.
    #[test]
    fn postings_by_cell_from_summaries_skips_superseded_cells() {
        use crate::supertable::manifest::{CellVectorSummary, ClusterCentroids, VectorSummary};

        const DIM: u32 = 4;
        let column = "emb";

        // One single-cluster cell carrying `count` indexed rows, so a
        // present cell contributes a nonzero posting sum.
        let cell = |cell_id: u32, count: u32| CellVectorSummary {
            cell_id: Some(cell_id),
            clusters: ClusterCentroids::from_fp32(
                1,
                DIM,
                &vec![cell_id as f32; DIM as usize],
                vec![count],
            ),
        };

        let sf_id = Uuid::from_u128(0xC0FFEE);
        let mut entry = synthetic_entry(sf_id);
        entry.vector_summary.insert(
            fid(column),
            VectorSummary {
                centroid: vec![0.0; DIM as usize],
                cells: vec![cell(1, 10), cell(2, 20), cell(3, 30)],
            },
        );
        let entries = vec![Arc::new(entry)];

        // No supersessions: every tagged cell is routable.
        let empty = BTreeMap::new();
        let (postings, any_tagged) =
            postings_by_cell_from_summaries(&entries, fid(column), None, &empty);
        assert!(any_tagged);
        assert_eq!(postings.get(&1), Some(&10));
        assert_eq!(postings.get(&2), Some(&20));
        assert_eq!(postings.get(&3), Some(&30));

        // Cell 2 superseded for this superfile: dropped, the rest remain.
        let mut superseded = BTreeMap::new();
        superseded.insert(sf_id, BTreeSet::from([2u32]));
        let (postings, any_tagged) =
            postings_by_cell_from_summaries(&entries, fid(column), None, &superseded);
        assert!(any_tagged, "surviving cells still tag");
        assert!(!postings.contains_key(&2), "superseded cell is skipped");
        assert_eq!(postings.get(&1), Some(&10));
        assert_eq!(postings.get(&3), Some(&30));

        // A supersession keyed to a different superfile does not affect
        // this one.
        let mut other = BTreeMap::new();
        other.insert(Uuid::from_u128(0xDEAD), BTreeSet::from([1u32]));
        let (postings, _) = postings_by_cell_from_summaries(&entries, fid(column), None, &other);
        assert_eq!(postings.get(&1), Some(&10));
        assert_eq!(postings.get(&2), Some(&20));
        assert_eq!(postings.get(&3), Some(&30));
    }

    /// The layout lists each superfile's cells in summary order with the
    /// local ids each holds; a superseded cell names no cell, and a
    /// superfile with no summary for the column is absent.
    #[test]
    fn cell_layout_lays_out_each_superfiles_cells() {
        let first = three_cell_entry(Uuid::from_u128(1));
        let no_summary = Arc::new(synthetic_entry(Uuid::from_u128(3)));
        let entries = [Arc::clone(&first), no_summary];
        let superseded = BTreeMap::from([(Uuid::from_u128(1), BTreeSet::from([2u32]))]);

        assert_eq!(
            cell_layout(&entries, fid("emb"), &superseded),
            Some(vec![(
                first.uri,
                vec![(Some(1), 0..5), (None, 5..9), (Some(3), 9..11)]
            )])
        );
    }

    /// A check round admits every row of the layout less the left-out
    /// cells' id ranges; a superfile with no row left is absent.
    #[test]
    fn indexed_rows_outside_leaves_out_the_cells_asked() {
        let first = SuperfileUri(Uuid::from_u128(1));
        let layout: CellLayout =
            vec![(first, vec![(Some(1), 0..5), (Some(2), 5..9), (None, 9..11)])];
        let ids = |left_out: &[u32]| {
            indexed_rows_outside(&layout, &left_out.iter().copied().collect())
                .get(&first)
                .map(|bm| bm.iter().collect::<Vec<u32>>())
        };

        assert_eq!(ids(&[]), Some((0..11).collect()));
        assert_eq!(ids(&[2]), Some(vec![0, 1, 2, 3, 4, 9, 10]));
        // An untagged cell is never left out.
        assert_eq!(ids(&[1, 2]), Some(vec![9, 10]));
        let all_tagged: CellLayout = vec![(first, vec![(Some(1), 0..5)])];
        assert!(indexed_rows_outside(&all_tagged, &HashSet::from([1])).is_empty());
    }

    /// A cell's rows are its id range in every superfile that holds it, in
    /// layout order; a cell not asked for, or with no row, is absent.
    #[test]
    fn cell_row_ranges_finds_each_cells_rows() {
        let first = SuperfileUri(Uuid::from_u128(1));
        let second = SuperfileUri(Uuid::from_u128(2));
        let layout: CellLayout = vec![
            (first, vec![(Some(1), 0..5), (Some(2), 5..9)]),
            (second, vec![(Some(2), 0..3), (Some(3), 3..3)]),
        ];
        assert_eq!(
            cell_row_ranges(&layout, &HashSet::from([2, 3])),
            HashMap::from([(2, vec![(first, 5..9), (second, 0..3)])])
        );
    }

    /// Rows are spread evenly across a cell's superfiles, not taken from the
    /// front; a cell with no more rows than asked gives every row.
    #[test]
    fn spread_row_hits_spreads_across_the_cell() {
        let first = SuperfileUri(Uuid::from_u128(1));
        let second = SuperfileUri(Uuid::from_u128(2));
        let ranges = [(first, 0..6), (second, 0..6)];
        let rows = |n| -> Vec<(SuperfileUri, u32)> {
            spread_row_hits(&ranges, n)
                .iter()
                .map(|hit| (hit.superfile, hit.local_doc_id))
                .collect()
        };
        assert_eq!(
            rows(4),
            vec![(first, 0), (first, 3), (second, 0), (second, 3)]
        );
        assert_eq!(rows(12).len(), 12);
        assert_eq!(rows(usize::MAX).len(), 12);
        assert!(spread_row_hits(&[], 4).is_empty());
    }

    /// Superfile with three cells for the matching-cell tests:
    ///
    /// | cell | rows (local ids) | flat clusters |
    /// |------|------------------|---------------|
    /// | 1    | 0..5             | 0, 1          |
    /// | 2    | 5..9             | 2             |
    /// | 3    | 9..11            | 3, 4          |
    fn three_cell_entry(superfile_id: Uuid) -> Arc<SuperfileEntry> {
        const DIM: u32 = 4;
        let cell = |cell_id: u32, counts: Vec<u32>| {
            let n_cent = counts.len() as u32;
            CellVectorSummary {
                cell_id: Some(cell_id),
                clusters: ClusterCentroids::from_fp32(
                    n_cent,
                    DIM,
                    &vec![cell_id as f32; (n_cent * DIM) as usize],
                    counts,
                ),
            }
        };
        let mut entry = synthetic_entry(superfile_id);
        entry.vector_summary.insert(
            fid("emb"),
            VectorSummary {
                centroid: vec![0.0; DIM as usize],
                cells: vec![cell(1, vec![2, 3]), cell(2, vec![4]), cell(3, vec![1, 1])],
            },
        );
        Arc::new(entry)
    }

    /// Allowed local ids map to the cell whose id range holds them, every
    /// fine cluster of that cell is returned, and a superseded cell is
    /// skipped even when it holds an allowed row.
    #[test]
    fn matching_cell_clusters_maps_ids_to_cells_and_skips_superseded() {
        let sf_id = Uuid::from_u128(0xC0FFEE);
        let entries = vec![three_cell_entry(sf_id)];
        let allow_of = |ids: &[u32]| {
            HashMap::from([(entries[0].uri, Arc::new(ids.iter().copied().collect()))])
        };
        let none = BTreeMap::new();
        let clusters = |ids: &[u32], superseded: &BTreeMap<Uuid, BTreeSet<u32>>| {
            let cells = allowed_cells(&entries, fid("emb"), &allow_of(ids), superseded)
                .expect("summaries present");
            matching_cell_clusters(&cells, u64::MAX)
        };

        // Id 4 is the last row of cell 1; id 5 is the first row of cell 2.
        assert_eq!(clusters(&[4], &none), Some(vec![(0, 0), (0, 1)]));
        assert_eq!(clusters(&[5], &none), Some(vec![(0, 2)]));
        assert_eq!(
            clusters(&[4, 10], &none),
            Some(vec![(0, 0), (0, 1), (0, 3), (0, 4)])
        );

        let superseded = BTreeMap::from([(sf_id, BTreeSet::from([3u32]))]);
        assert_eq!(clusters(&[4, 10], &superseded), Some(vec![(0, 0), (0, 1)]));
    }

    /// The matching-cell read is refused once the cells holding allowed
    /// rows exceed `max_rows`, so the caller falls back to routing.
    #[test]
    fn matching_cell_clusters_falls_back_past_the_read_limit() {
        let entries = vec![three_cell_entry(Uuid::from_u128(0xC0FFEE))];
        // Ids 4 and 6 touch cells 1 and 2: 5 + 4 = 9 rows read.
        let allow = HashMap::from([(entries[0].uri, Arc::new([4u32, 6].into_iter().collect()))]);
        let none = BTreeMap::new();
        let cells = allowed_cells(&entries, fid("emb"), &allow, &none).expect("summaries present");
        assert_eq!(
            matching_cell_clusters(&cells, 9),
            Some(vec![(0, 0), (0, 1), (0, 2)])
        );
        assert_eq!(matching_cell_clusters(&cells, 8), None);
    }

    /// Matching rows are counted per cell id and summed over superfiles;
    /// a superseded cell is left out but its ids still take their range,
    /// and a superfile without allowed rows is not read.
    #[test]
    fn matching_rows_by_cell_counts_allowed_rows_per_cell() {
        let (a, b) = (Uuid::from_u128(1), Uuid::from_u128(2));
        let entries = vec![three_cell_entry(a), three_cell_entry(b)];
        let none = BTreeMap::new();
        let counts = |allow: &HashMap<SuperfileUri, Arc<RoaringBitmap>>,
                      superseded: &BTreeMap<Uuid, BTreeSet<u32>>| {
            let cells =
                allowed_cells(&entries, fid("emb"), allow, superseded).expect("summaries present");
            matching_rows_by_cell(&cells)
        };

        // Ids 3, 4 sit in cell 1 and id 6 in cell 2; cell 3 has none.
        let one = HashMap::from([(entries[0].uri, Arc::new([3u32, 4, 6].into_iter().collect()))]);
        assert_eq!(counts(&one, &none), HashMap::from([(1, 2), (2, 1)]));

        // Cell 1 superseded: id 6 still maps to cell 2.
        let superseded = BTreeMap::from([(a, BTreeSet::from([1u32]))]);
        assert_eq!(counts(&one, &superseded), HashMap::from([(2, 1)]));

        // The same cell in two superfiles sums.
        let both = HashMap::from([
            (entries[0].uri, Arc::new([6u32].into_iter().collect())),
            (entries[1].uri, Arc::new([5u32, 10].into_iter().collect())),
        ]);
        assert_eq!(counts(&both, &none), HashMap::from([(2, 2), (3, 1)]));
    }

    /// Selectivity counts the rows of superfiles without matches too: a
    /// base wave with no match and a delta wave with every row matching
    /// share cells, so the query faces both.
    #[test]
    fn filtered_route_k_counts_superfiles_without_matches() {
        let entries = vec![
            three_cell_entry(Uuid::from_u128(1)),
            three_cell_entry(Uuid::from_u128(2)),
        ];
        let none = BTreeMap::new();
        // All 11 rows of the second superfile match; the first has 11 more.
        let matching = HashMap::from([(1u32, 5u64), (2, 4), (3, 2)]);
        assert_eq!(
            filtered_route_k(&entries, fid("emb"), &none, &matching, 10),
            20
        );
        // A superseded cell's rows don't count.
        let superseded = BTreeMap::from([(Uuid::from_u128(1), BTreeSet::from([1u32]))]);
        assert_eq!(
            filtered_route_k(&entries, fid("emb"), &superseded, &matching, 11),
            17
        );
    }

    /// Each tagged cell that gave a hit, with whether any of its hits passed;
    /// a single pass marks the cell, and an untagged hit names no cell.
    #[test]
    fn cell_passes_marks_a_cell_with_any_kept_hit() {
        let cells = [Some(7), Some(7), Some(8), Some(8), None];
        let passed = [false, true, false, false, true];
        assert_eq!(
            cell_passes(&cells, &passed),
            HashMap::from([(7, true), (8, false)])
        );
    }

    /// A short round gives up when another round cannot help or the pass
    /// rate is far below the share kept; otherwise the next round asks for
    /// enough hits at the pass rate seen, at least double.
    #[test]
    fn next_check_want_gives_up_or_grows() {
        const K: usize = 10;
        const MAX: usize = 1_000;
        // Index exhausted: fewer hits than asked.
        assert_eq!(next_check_want(K, 30, 20, 8, 0.5, MAX), None);
        // Already asked for every row.
        assert_eq!(next_check_want(K, MAX, MAX, 8, 0.5, MAX), None);
        // No pass, or a pass rate below share / 4: the rows near the query
        // are filtered out.
        assert_eq!(next_check_want(K, 30, 30, 0, 0.5, MAX), None);
        assert_eq!(next_check_want(K, 100, 100, 10, 0.5, MAX), None);
        // 8 of 30 at share 0.5: ask for 10 / (7 / 30) x 1.5 = 65 hits.
        assert_eq!(next_check_want(K, 30, 30, 8, 0.5, MAX), Some(65));
        // At least double, never past every row.
        assert_eq!(next_check_want(K, 30, 30, 9, 0.5, MAX), Some(60));
        assert_eq!(next_check_want(K, 600, 600, 160, 0.5, MAX), Some(MAX));
    }

    /// The hits to ask for cover `k ÷ pass rate` with slack, never fewer
    /// than k, and saturate instead of overflowing.
    #[test]
    fn hits_for_pass_rate_scales_and_saturates() {
        assert_eq!(hits_for_pass_rate(10, 0.5), 30);
        assert_eq!(hits_for_pass_rate(10, 2.0), 10);
        assert_eq!(hits_for_pass_rate(usize::MAX, 1e-9), usize::MAX);
    }

    /// The routing k is `k / selectivity`, never below `k`.
    #[test]
    fn filtered_k_scales_by_inverse_selectivity() {
        assert_eq!(filtered_k(10, 128, 2048), 160);
        assert_eq!(filtered_k(10, 3, 10), 34, "rounded up");
        assert_eq!(filtered_k(10, 100, 100), 10, "every row matches");
        assert_eq!(filtered_k(10, 0, 100), 10, "no match");
        assert_eq!(filtered_k(usize::MAX, 1, u64::MAX), usize::MAX);
    }

    /// The law read estimate is the law width times the average cell size,
    /// capped at every cell.
    #[test]
    fn law_read_rows_follows_the_law_width() {
        let postings = HashMap::from([(1u32, 10u64), (2, 20), (3, 30)]);
        assert_eq!(law_read_rows(&postings, 2), 40);
        assert_eq!(law_read_rows(&postings, 5), 60);
        assert_eq!(law_read_rows(&HashMap::new(), 2), 0);
    }

    /// With no law the routed read is `fine_floor` average-size runs per
    /// drain wave, not every row: each `three_cell_entry` holds 11 rows in
    /// 5 runs. Superfiles without matches and superseded cells don't count.
    #[test]
    fn wave_read_rows_keeps_the_fine_floor_per_wave() {
        let in_wave = |id: u128, birth_version: u64| {
            let mut entry = Arc::unwrap_or_clone(three_cell_entry(Uuid::from_u128(id)));
            entry.birth_version = birth_version;
            Arc::new(entry)
        };
        let rows = |entries: &[Arc<SuperfileEntry>],
                    superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
                    fine_floor: usize| {
            let allow = entries
                .iter()
                .map(|e| (e.uri, Arc::new([0u32].into_iter().collect())))
                .collect();
            wave_read_rows(entries, fid("emb"), &allow, superseded, fine_floor)
        };
        let none = BTreeMap::new();

        // One wave: 2 of 5 runs of 11 rows, rounded up.
        let one = [in_wave(1, 0)];
        assert_eq!(rows(&one, &none, 2), 5);
        // A floor past the run count reads the whole wave.
        assert_eq!(rows(&one, &none, 16), 11);
        // Two superfiles in one wave pool their runs: 2 of 10 runs of 22.
        assert_eq!(rows(&[in_wave(1, 0), in_wave(2, 0)], &none, 2), 5);
        // Two waves each keep the floor.
        assert_eq!(rows(&[in_wave(1, 0), in_wave(2, 1)], &none, 2), 10);
        // Superseded cell 3 (2 runs, 2 rows) leaves 3 runs of 9 rows.
        let superseded = BTreeMap::from([(Uuid::from_u128(1), BTreeSet::from([3u32]))]);
        assert_eq!(rows(&one, &superseded, 2), 6);
        // A superfile with no matches is not read.
        let allow = HashMap::new();
        assert_eq!(wave_read_rows(&one, fid("emb"), &allow, &none, 2), 0);
    }

    /// The `auto` concentration denominator ([`total_fine_clusters`]) must count
    /// only the fine clusters the centroid router actually indexes — the same
    /// quantity the fanout was calibrated against. The router's node walk skips
    /// cells with no indexed docs, so a summarized-but-empty cell contributes no
    /// router node; counting its nominal `n_cent` inflates the denominator and
    /// biases the concentration test toward `centroid_graph`.
    #[test]
    fn total_fine_clusters_excludes_empty_cells() {
        use crate::supertable::manifest::{CellVectorSummary, ClusterCentroids, VectorSummary};

        const DIM: u32 = 16;
        let column = "emb";
        // A cell with `n_cent` fine clusters whose per-cluster indexed counts are
        // `counts` (all-zero counts = an empty cell that indexes no rows).
        let cell = |cell_id: u32, n_cent: u32, counts: Vec<u32>| CellVectorSummary {
            cell_id: Some(cell_id),
            clusters: ClusterCentroids::from_fp32(
                n_cent,
                DIM,
                &vec![cell_id as f32; (n_cent as usize) * DIM as usize],
                counts,
            ),
        };

        let sf_id = Uuid::from_u128(0xB0BA);
        let opts = Arc::new(options_one_superfile_per_commit(DIM as usize));
        let mut entry = synthetic_entry(sf_id);
        entry.vector_summary.insert(
            ManifestSnapshot::empty(Arc::clone(&opts))
                .field_id(column)
                .expect("the table declares the column"),
            VectorSummary {
                centroid: vec![0.0; DIM as usize],
                cells: vec![
                    // Populated: 3 fine clusters, two of them carrying rows.
                    cell(1, 3, vec![5, 0, 2]),
                    // Empty: 4 nominal fine clusters, zero indexed rows. Pre-fix
                    // this added 4 to the denominator though it has no node.
                    cell(2, 4, vec![0, 0, 0, 0]),
                ],
            },
        );

        let manifest = ManifestSnapshot::new(1, opts, vec![Arc::new(entry)], None, None);

        assert_eq!(
            super::total_fine_clusters(&manifest, column),
            3,
            "only the populated cell's fine clusters count toward the denominator",
        );
    }

    /// `score_fine_candidates` must skip a superseded cell exactly as the
    /// posting map does: a cell whose blocks were replaced by an in-place split
    /// is never fine-scored or deferred (hence never fetched), so the dead
    /// parent blocks cost nothing on queries that hit the split cell. Without
    /// the guard the parent's blocks are re-scored and re-fetched every query
    /// until a merge reclaims them (correct only via downstream stable-id dedup,
    /// but wasteful).
    #[test]
    fn score_fine_candidates_skips_superseded_cells() {
        use crate::supertable::manifest::{CellVectorSummary, ClusterCentroids, VectorSummary};

        const DIM: u32 = 4;
        let column = "emb";
        let cell = |cell_id: u32, count: u32| CellVectorSummary {
            cell_id: Some(cell_id),
            clusters: ClusterCentroids::from_fp32(
                1,
                DIM,
                &vec![cell_id as f32; DIM as usize],
                vec![count],
            ),
        };
        let sf_id = Uuid::from_u128(0xC0FFEE);
        let mut entry = synthetic_entry(sf_id);
        entry.vector_summary.insert(
            fid(column),
            VectorSummary {
                centroid: vec![0.0; DIM as usize],
                cells: vec![cell(1, 10), cell(2, 20), cell(3, 30)],
            },
        );
        let entries = vec![Arc::new(entry)];
        let query = vec![0.0f32; DIM as usize];

        // Every cell `score_fine_candidates` touches — scored (candidate
        // `cell_id`) or deferred (`DeferredCellRescore.cell_id`).
        let touched = |superseded: &BTreeMap<Uuid, BTreeSet<u32>>| -> HashSet<u32> {
            let (cands, deferred) = score_fine_candidates(
                &entries,
                column,
                Some(fid(column)),
                &query,
                Metric::L2Sq,
                None,
                true,
                None,
                superseded,
            )
            .expect("score");
            cands
                .iter()
                .filter_map(|(_, _, _, cid, _)| *cid)
                .chain(deferred.iter().filter_map(|d| d.cell_id))
                .collect()
        };

        // No supersession: all three cells are touched.
        let empty = BTreeMap::new();
        assert_eq!(touched(&empty), HashSet::from([1, 2, 3]));

        // Cell 2 superseded for this superfile: never scored or deferred, so its
        // blocks are never fetched.
        let mut superseded = BTreeMap::new();
        superseded.insert(sf_id, BTreeSet::from([2u32]));
        assert_eq!(
            touched(&superseded),
            HashSet::from([1, 3]),
            "superseded cell is not fine-scored or fetched"
        );
    }

    /// Drain-side fine placement: a row lands in the cell of its NEAREST FINE
    /// centroid (found by walking the centroid-router HNSW), which can differ
    /// from its nearest COARSE cell — the whole point of the placement fix. Two
    /// fine centroids: node 0 at 0.9 owned by cell 0, node 1 at 0.45 owned by
    /// cell 1. A row at 0.45 is nearest fine centroid node 1 (exact) so fine
    /// placement -> cell 1, whereas the coarse cell grid (cell 0 at 0.4, cell 1
    /// at 0.6) would place it in cell 0. That divergence is the bite.
    /// Clusters that share a centroid (rows appended to a cluster keep its
    /// centroid) are one node: a fanout of two reaches two distinct centroids
    /// and every cluster that holds them.
    #[test]
    fn route_counts_copies_of_a_centroid_once() {
        let dim = 8usize;
        let graph = super::build_centroid_router_from_cluster_vectors(
            vec![
                (0, 0, vec![0.1f32; dim]),
                (1, 0, vec![0.1f32; dim]),
                (2, 0, vec![0.1f32; dim]),
                (0, 1, vec![0.5f32; dim]),
                (0, 2, vec![0.9f32; dim]),
            ],
            dim,
            Metric::L2Sq,
        )
        .expect("router builds");
        let query = vec![0.0f32; dim];
        assert_eq!(graph.live_nodes, 3, "one node per distinct centroid");
        let picked: Vec<Vec<(usize, u32)>> = graph
            .graph
            .search(&graph.scorer, &query, 2, 16)
            .into_iter()
            .map(|(node, _)| graph.clusters.of(node).to_vec())
            .collect();
        assert_eq!(picked, [vec![(0, 0), (1, 0), (2, 0)], vec![(0, 1)]]);
    }

    /// Clusters of a hole and of a node past the last are none.
    #[test]
    fn node_clusters_keep_each_nodes_entries_apart() {
        let mut clusters = NodeClusters::default();
        clusters.push(&[(0, 4), (2, 1)]);
        clusters.push(&[]);
        clusters.push(&[(1, 7)]);
        assert_eq!(clusters.of(0), [(0, 4), (2, 1)]);
        assert!(clusters.of(1).is_empty());
        assert_eq!(clusters.of(2), [(1, 7)]);
        assert!(clusters.of(3).is_empty());
    }

    #[test]
    fn fine_assign_router_places_row_in_nearest_fine_centroids_cell() {
        let dim = 8usize;
        let row = vec![0.45f32; dim];

        // The cell grid: cell 0 at 0.4, cell 1 at 0.6.
        let mut cell_centroids = vec![0.4f32; dim * 2];
        for v in cell_centroids[dim..].iter_mut() {
            *v = 0.6;
        }
        let grid = crate::supertable::manifest::ClusterCentroids::from_fp32(
            2,
            dim as u32,
            &cell_centroids,
            vec![1, 1],
        );

        // Fine placement via the centroid-router HNSW.
        let graph = super::build_centroid_router_from_cluster_vectors(
            vec![(0, 0, vec![0.9f32; dim]), (0, 1, vec![0.45f32; dim])],
            dim,
            Metric::L2Sq,
        )
        .expect("router builds");
        let fine = super::FineAssignRouter {
            router: Arc::new(super::StampedCentroidRouter {
                generation: 0,
                column: "emb".into(),
                graph,
            }),
            node_to_cell: vec![0, 1],
            existing: None,
            signs: None,
        };
        let placed = fine
            .assign_row_to_cells(&grid, Metric::L2Sq, &row)
            .expect("row places against a non-empty router");
        assert_eq!(
            placed.primary, 1,
            "fine placement follows the nearest fine centroid (node 1) into cell 1"
        );

        // The coarse cell grid would have placed the same row in cell 0.
        let admit = crate::supertable::manifest::RabitqAdmitContext::new(dim, 7);
        let coarse = crate::supertable::opann::boundary_assignment_fp32(
            &grid,
            Metric::L2Sq,
            &row,
            &admit,
            crate::supertable::opann::assignment_shortlist_window(2),
        );
        assert_eq!(
            coarse.primary, 0,
            "coarse cell grid places the same row in cell 0 — the divergence fine placement fixes"
        );
    }

    /// The placement nodes of `centroids`, with no limit on them.
    fn placement_nodes(
        centroids: Vec<(Uuid, Option<u32>, Vec<f32>)>,
        superseded: &BTreeMap<Uuid, BTreeSet<u32>>,
    ) -> super::PlacementNodes {
        let mut collector = super::PlacementCollector::new(Metric::L2Sq, superseded, usize::MAX);
        for (superfile_id, cell_id, centroid) in centroids {
            collector.add(superfile_id, cell_id, centroid);
        }
        collector
            .into_nodes()
            .unwrap_or_else(|n| panic!("{n} nodes are over no limit"))
    }

    /// Centroids carried into a new superfile keep their placement keys, a
    /// repeated one adds no node, and one only a superseded cell holds is dead.
    #[test]
    fn placement_nodes_follow_the_centroid_not_the_superfile() {
        let (old, new) = (Uuid::from_u128(1), Uuid::from_u128(2));
        let (a, b, c) = (vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]);
        let none = BTreeMap::new();
        let before = placement_nodes(
            vec![(old, Some(3), a.clone()), (old, Some(3), b.clone())],
            &none,
        );
        let after = placement_nodes(
            vec![(new, Some(3), b.clone()), (new, Some(3), a.clone())],
            &none,
        );
        assert_eq!(before.keys, after.keys);
        assert_eq!(before.vecs, after.vecs);

        let superseded = BTreeMap::from([(old, BTreeSet::from([3]))]);
        let both = placement_nodes(
            vec![
                (old, Some(3), a.clone()),
                (old, Some(3), c.clone()),
                (new, Some(3), a.clone()),
                (new, Some(4), a.clone()),
            ],
            &superseded,
        );
        assert_eq!(both.keys.len(), 3, "one node per centroid and cell");
        for ((key, v), live) in both.keys.iter().zip(&both.vecs).zip(&both.lives) {
            assert_eq!(*live, *v == a, "node {key:?}");
        }
        assert_eq!(
            both.owners,
            BTreeSet::from([(new, Some(3)), (new, Some(4))])
        );
    }

    /// Copies of a centroid count once toward the limit, and past the limit the
    /// error carries the number of distinct centroids.
    #[test]
    fn placement_limit_counts_distinct_centroids() {
        const COPIES: u128 = 100;
        let none = BTreeMap::new();
        let gather = |max_nodes: usize| {
            let mut collector = super::PlacementCollector::new(Metric::L2Sq, &none, max_nodes);
            for superfile in 0..COPIES {
                for centroid in [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
                    collector.add(Uuid::from_u128(superfile), Some(3), centroid.to_vec());
                }
            }
            collector.into_nodes()
        };
        let nodes = gather(3).unwrap_or_else(|n| panic!("{n} nodes are over a limit of 3"));
        assert_eq!(nodes.vecs.len(), 3);
        assert!(nodes.vecs.iter().all(|v| v.len() == 2));
        assert_eq!(nodes.owners.len(), COPIES as usize);
        assert_eq!(gather(2).err(), Some(3));
    }

    /// A row whose walk meets only centroids without a live cell takes the
    /// nearest live one, however far, through sign codes and without them.
    #[test]
    fn a_row_among_dead_centroids_takes_the_nearest_live_cell() {
        const DEAD: usize = 400;
        let dim = super::SIGN_PLACEMENT_MIN_DIM;
        let axis = |d: usize| -> Vec<f32> {
            let mut v = vec![0.0; dim];
            v[d] = 1.0;
            v
        };
        let row = axis(0);
        let mut centroids: Vec<Vec<f32>> = (0..DEAD)
            .map(|c| {
                let mut v = axis(0);
                v[1 + c] = 0.05;
                v
            })
            .collect();
        centroids.push(axis(dim - 1));
        let vectors: Vec<(usize, u32, Vec<f32>)> = (0u32..)
            .zip(centroids)
            .map(|(flat, v)| (0, flat, v))
            .collect();
        let grid = crate::supertable::manifest::ClusterCentroids::from_fp32(
            2,
            dim as u32,
            &[axis(0), axis(dim - 1)].concat(),
            vec![1, 1],
        );
        for with_signs in [false, true] {
            let graph = super::build_centroid_router_from_cluster_vectors(
                vectors.clone(),
                dim,
                Metric::Cosine,
            )
            .expect("router builds");
            let signs = with_signs
                .then(|| super::placement_signs(&graph.scorer, Metric::Cosine, false))
                .flatten();
            assert_eq!(signs.is_some(), with_signs);
            let mut node_to_cell = vec![u32::MAX; DEAD];
            node_to_cell.push(1);
            let fine = super::FineAssignRouter {
                router: Arc::new(super::StampedCentroidRouter {
                    generation: 0,
                    column: "emb".into(),
                    graph,
                }),
                node_to_cell,
                existing: None,
                signs,
            };
            let placed = fine
                .assign_row_to_cells(&grid, Metric::Cosine, &row)
                .expect("the live cell takes the row");
            assert_eq!(placed.primary, 1, "with sign codes: {with_signs}");
        }
    }

    /// Placement through sign codes picks the cell of the nearest centroid the
    /// exact scan finds, skips a node with no live cell, and names no replica.
    #[test]
    fn sign_code_placement_matches_the_exact_nearest_centroid() {
        const CENTROIDS: usize = 64;
        const DEAD_NODE: usize = 0;
        let dim = super::SIGN_PLACEMENT_MIN_DIM;
        // Centroids along a quarter turn between two directions, so each has
        // near ones on both sides for the walk to follow.
        let on_arc = |c: usize| -> Vec<f32> {
            let (sin, cos) = (FRAC_PI_2 * c as f32 / CENTROIDS as f32).sin_cos();
            (0..dim)
                .map(|d| {
                    let (u, w) = ((d as f32 * 0.7).sin(), (d as f32 * 1.9).cos());
                    cos * u + sin * w
                })
                .collect()
        };
        let centroids = (0..CENTROIDS).map(|c| (0, c as u32, on_arc(c))).collect();
        let graph =
            super::build_centroid_router_from_cluster_vectors(centroids, dim, Metric::Cosine)
                .expect("router builds");
        let signs = super::placement_signs(&graph.scorer, Metric::Cosine, false);
        assert!(signs.is_some());
        assert!(super::placement_signs(&graph.scorer, Metric::Cosine, true).is_none());
        assert!(super::placement_signs(&graph.scorer, Metric::L2Sq, false).is_none());
        let cells: Vec<f32> = [on_arc(0), on_arc(CENTROIDS - 1)].concat();
        let grid = crate::supertable::manifest::ClusterCentroids::from_fp32(
            2,
            dim as u32,
            &cells,
            vec![1, 1],
        );
        let mut node_to_cell: Vec<u32> = (0..CENTROIDS as u32).map(|c| c % 2).collect();
        node_to_cell[DEAD_NODE] = u32::MAX;
        let fine = super::FineAssignRouter {
            router: Arc::new(super::StampedCentroidRouter {
                generation: 0,
                column: "emb".into(),
                graph,
            }),
            node_to_cell,
            existing: None,
            signs,
        };
        for c in 1..CENTROIDS {
            let placed = fine
                .assign_row_to_cells(&grid, Metric::Cosine, &on_arc(c))
                .expect("row places");
            assert_eq!(placed.primary, c as u32 % 2, "centroid {c}");
            assert!(placed.replicas.iter().all(Option::is_none));
        }
        assert!(
            fine.assign_row_to_cells(&grid, Metric::Cosine, &on_arc(DEAD_NODE))
                .is_some(),
            "a row whose nearest centroid has no live cell takes the next one"
        );
    }

    /// Bounds check: a node resolving to a cell id past the live grid's
    /// `n_cent` (a split landed on a manifest newer than the router's) is
    /// dropped, never emitted as a primary or replica. Here node 0 (the row's
    /// nearest fine centroid) maps to out-of-range cell 9 on a 2-cell grid, so
    /// placement must skip it and fall to node 1's in-range cell 1.
    #[test]
    fn fine_assign_router_drops_out_of_range_cells() {
        let dim = 8usize;
        let row = vec![0.45f32; dim];
        let mut cell_centroids = vec![0.4f32; dim * 2];
        for v in cell_centroids[dim..].iter_mut() {
            *v = 0.6;
        }
        let grid = crate::supertable::manifest::ClusterCentroids::from_fp32(
            2,
            dim as u32,
            &cell_centroids,
            vec![1, 1],
        );
        let graph = super::build_centroid_router_from_cluster_vectors(
            vec![(0, 0, vec![0.45f32; dim]), (0, 1, vec![0.6f32; dim])],
            dim,
            Metric::L2Sq,
        )
        .expect("router builds");
        // node 0 (nearest to the row) resolves to cell 9 — out of range for the
        // 2-cell grid; node 1 resolves to the in-range cell 1.
        let fine = super::FineAssignRouter {
            router: Arc::new(super::StampedCentroidRouter {
                generation: 0,
                column: "emb".into(),
                graph,
            }),
            node_to_cell: vec![9, 1],
            existing: None,
            signs: None,
        };
        let placed = fine
            .assign_row_to_cells(&grid, Metric::L2Sq, &row)
            .expect("row still places against the in-range node");
        assert_eq!(
            placed.primary, 1,
            "the out-of-range cell 9 is dropped; placement falls to the in-range cell 1"
        );
        assert!(
            placed
                .replicas
                .iter()
                .flatten()
                .all(|&(cell, _)| (cell as usize) < grid.n_cent as usize),
            "no replica may reference an out-of-range cell"
        );
    }

    /// No node of the graph has a cell in range → `None`, never a bad cell.
    #[test]
    fn fine_assign_router_none_when_all_cells_out_of_range() {
        let dim = 8usize;
        let row = vec![0.45f32; dim];
        let cell_centroids = vec![0.4f32; dim * 2];
        let grid = crate::supertable::manifest::ClusterCentroids::from_fp32(
            2,
            dim as u32,
            &cell_centroids,
            vec![1, 1],
        );
        let graph = super::build_centroid_router_from_cluster_vectors(
            vec![(0, 0, vec![0.45f32; dim]), (0, 1, vec![0.6f32; dim])],
            dim,
            Metric::L2Sq,
        )
        .expect("router builds");
        let fine = super::FineAssignRouter {
            router: Arc::new(super::StampedCentroidRouter {
                generation: 0,
                column: "emb".into(),
                graph,
            }),
            // Both nodes map past the grid, and one is the unresolved sentinel.
            node_to_cell: vec![9, u32::MAX],
            existing: None,
            signs: None,
        };
        assert!(
            fine.assign_row_to_cells(&grid, Metric::L2Sq, &row)
                .is_none(),
            "no in-range cell means no placement"
        );
    }

    /// Superseded-aware placement: `build_global_fine_assign_router` marks a node
    /// whose owning cell is superseded with the `u32::MAX` sentinel. A row whose
    /// NEAREST fine centroid sits on such a node must skip it and fall to the
    /// next node's LIVE cell — never placed into the superseded parent. Here node
    /// 0 (nearest to the row) is the superseded sentinel; node 1 is live cell 1.
    #[test]
    fn fine_assign_router_skips_superseded_sentinel_to_live_cell() {
        let dim = 8usize;
        let row = vec![0.45f32; dim];
        let mut cell_centroids = vec![0.4f32; dim * 2];
        for v in cell_centroids[dim..].iter_mut() {
            *v = 0.6;
        }
        let grid = crate::supertable::manifest::ClusterCentroids::from_fp32(
            2,
            dim as u32,
            &cell_centroids,
            vec![1, 1],
        );
        let graph = super::build_centroid_router_from_cluster_vectors(
            vec![(0, 0, vec![0.45f32; dim]), (0, 1, vec![0.6f32; dim])],
            dim,
            Metric::L2Sq,
        )
        .expect("router builds");
        // node 0 is nearest to the row but its cell was superseded (sentinel);
        // node 1 owns the live cell 1.
        let fine = super::FineAssignRouter {
            router: Arc::new(super::StampedCentroidRouter {
                generation: 0,
                column: "emb".into(),
                graph,
            }),
            node_to_cell: vec![u32::MAX, 1],
            existing: None,
            signs: None,
        };
        let placed = fine
            .assign_row_to_cells(&grid, Metric::L2Sq, &row)
            .expect("row places against the live node");
        assert_eq!(
            placed.primary, 1,
            "the superseded parent (sentinel node 0) is skipped; the row lands in the live cell 1"
        );
    }

    /// Metric-aware selection: the centroid graph, built with each metric's
    /// scorer + centroid transform, selects the same clusters a brute-force
    /// nearest-centroid scan does under that metric. Uses magnitude-varying
    /// synthetic centroids so Cosine (unit-normalized), NegDot (raw −dot), and
    /// L2Sq (squared distance) each rank differently — the graph must track its
    /// configured metric, not always cosine.
    #[test]
    fn centroid_router_selects_metric_nearest_centroids() {
        use crate::superfile::vector::{
            distance::distance,
            hnsw::{Fp32Scorer, Hnsw, HnswParams},
        };

        let dim = 8usize;
        // Well-separated centroids with varied magnitudes and directions, so the
        // three metrics genuinely disagree on the nearest set.
        let raw: Vec<Vec<f32>> = (0..24usize)
            .map(|i| {
                let mut v = vec![0.0f32; dim];
                v[i % dim] = 1.0 + (i as f32) * 0.17;
                v[(i + 3) % dim] = 0.3 + 0.2 * ((i % 5) as f32);
                v[(i + 6) % dim] = 0.05 * (i as f32);
                v
            })
            .collect();
        let query: Vec<f32> = {
            let mut q = vec![0.1f32; dim];
            q[2] = 1.4;
            q[5] = 0.7;
            q
        };
        let fanout = 4usize;

        for metric in [Metric::Cosine, Metric::NegDot, Metric::L2Sq] {
            // Prepare centroids + query into the metric's space (as build does).
            let mut prepared = raw.clone();
            for c in &mut prepared {
                gfc_prepare_for_metric(metric, c);
            }
            let mut q = query.clone();
            gfc_prepare_for_metric(metric, &mut q);

            let scorer = Fp32Scorer::from_vectors(&prepared, dim, metric);
            let graph = Hnsw::build(&scorer, HnswParams::default());
            // ef well past the node count → the small graph search is exhaustive.
            let mut selected: Vec<u32> = graph
                .search(&scorer, &q, fanout, 64)
                .into_iter()
                .map(|(node, _)| node)
                .collect();
            selected.sort_unstable();

            // Brute-force nearest under the metric (smaller distance = nearer).
            let mut ranked: Vec<(u32, f32)> = prepared
                .iter()
                .enumerate()
                .map(|(i, c)| (i as u32, distance(metric, &q, c)))
                .collect();
            ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut brute: Vec<u32> = ranked.iter().take(fanout).map(|(i, _)| *i).collect();
            brute.sort_unstable();

            assert_eq!(
                selected, brute,
                "{metric:?}: graph selection must match brute-force nearest-centroid"
            );
        }
    }

    /// Persisted-section round trip: build the router, serialize it, PUT it
    /// through `write_resident_index_blob`, fetch + `mmap` it back, decode (which
    /// reconstructs the scorer from the resident centroids), and assert the
    /// reloaded graph routes IDENTICALLY to the freshly built one across a set
    /// of queries, for EACH metric. This is the single-node == multi-node ==
    /// post-restart contract: every reader loads the same section rather than
    /// rebuilding.
    #[test]
    fn centroid_router_section_roundtrip_routes_identically() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(Arc::clone(&storage))).expect("create");
        for c in 0..4u64 {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(c * 32, 32, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");

        block_on_mt(async {
            let outer = st.reader().expect("reader");
            let hidden = outer.vector_index_table().expect("hidden index").clone();
            let hr = hidden.reader().expect("hidden reader");
            let section = hr.centroid_section().await.expect("centroid section");
            let entries = hr
                .manifest()
                .get_all_superfiles_loaded()
                .await
                .expect("entries");

            let route = |router: &CentroidRouterGraph, q: &[f32]| -> Vec<(usize, u32)> {
                let fanout = 3usize;
                let ef = fanout.saturating_mul(2).max(fanout);
                let mut sel: Vec<(usize, u32)> = router
                    .graph
                    .search(&router.scorer, q, fanout, ef)
                    .into_iter()
                    .flat_map(|(node, _)| router.clusters.of(node).iter().copied())
                    .collect();
                sel.sort_unstable();
                sel
            };
            // Round-trip each metric over the same fixture centroids: the
            // scorer is reconstructed on load from the column metric, so a
            // NegDot/L2Sq section must route identically to its freshly-built
            // graph, not just a Cosine one.
            for metric in [Metric::Cosine, Metric::NegDot, Metric::L2Sq] {
                let emb = hr.manifest().field_id("emb").expect("emb id");
                let built = build_centroid_router(
                    &entries,
                    "emb",
                    emb,
                    section.as_ref(),
                    dim,
                    metric,
                    false,
                    None,
                )
                .expect("build_centroid_router");
                assert!(built.live_nodes > 0, "fixture must produce a router");

                // Real storage round trip: serialize -> PUT -> fetch+mmap -> decode.
                let bytes = encode_centroid_router_section(&built, dim);
                let reference = crate::supertable::slow_vector_state::write_resident_index_blob(
                    storage.as_ref(),
                    bytes,
                )
                .await
                .expect("publish section");
                let (fetched, _mmap) =
                    crate::supertable::slow_vector_state::fetch_resident_index_blob(
                        storage.as_ref(),
                        &reference,
                    )
                    .await
                    .expect("fetch section");
                let loaded = decode_centroid_router_section(
                    fetched.as_ref(),
                    &entries,
                    emb,
                    section.as_ref(),
                    dim,
                    metric,
                )
                .expect("decode section");

                assert_eq!(
                    built.clusters, loaded.clusters,
                    "{metric:?}: each node must reload with the same clusters"
                );
                for seed in 0..8usize {
                    let mut q = vec![0.0f32; dim];
                    q[seed % dim] = 1.0;
                    gfc_prepare_for_metric(metric, &mut q);
                    assert_eq!(
                        route(&built, &q),
                        route(&loaded, &q),
                        "{metric:?}: query {seed} must route identically after the round trip"
                    );
                }
            }
        });
    }

    /// The section numbers each superfile's fine clusters as the superfile
    /// itself does, with the same centroids.
    #[test]
    fn section_cluster_ids_match_the_superfiles() {
        let (_dir, st, _q, _k) = drained_three_direction_fixture();
        block_on_mt(async {
            let outer = st.reader().expect("reader");
            let hidden = outer.vector_index_table().expect("hidden index").clone();
            let hr = hidden.reader().expect("hidden reader");
            let section = hr.centroid_section().await.expect("centroid section");
            let manifest = hr.manifest();
            let entries = manifest.get_all_superfiles_loaded().await.expect("entries");
            let column_id = manifest.field_id("emb").expect("emb id");
            let mut most_cells = 0;
            for entry in entries.iter() {
                let reader = open_reader_from_options(&manifest.options, entry)
                    .await
                    .expect("reader");
                let vectors = reader.vec().expect("vector index");
                most_cells = most_cells.max(vectors.packed_cell_ids().len());
                assert_eq!(
                    section
                        .fine_cluster_vectors(entry.superfile_id, column_id, None)
                        .expect("section read"),
                    vectors
                        .resident_fine_cluster_vectors("emb")
                        .expect("resident centroids"),
                );
            }
            assert!(most_cells > 1, "a superfile must hold several cells");
        });
    }

    /// A split supersedes the coarse parent cell but leaves its superfile in
    /// place until a later merge. The centroid-router graph is built over fine
    /// centroids, so it MUST exclude a superseded cell's fine centroids — the
    /// scan path already skips those cells, so a graph node pointing at one is a
    /// dead pick that spends fanout and returns nothing. Regression: phase-1 (the
    /// router build) once lacked the superseded filter phase-2 (scan) has, so a
    /// freshly-split, un-merged table carried its dead parent centroids in the
    /// graph (on a 1B index the resident centroid set measured ~2x the live
    /// fine-cluster count until a merge reclaimed the parents).
    #[test]
    fn centroid_router_skips_superseded_cells() {
        use crate::supertable::manifest::list::PartitionStrategy;

        let (_dir, st, _q, _k) = drained_three_direction_fixture();
        block_on_mt(async {
            let outer = st.reader().expect("reader");
            let hidden = outer.vector_index_table().expect("hidden index").clone();
            let hr = hidden.reader().expect("hidden reader");
            let section = hr.centroid_section().await.expect("centroid section");
            let manifest = hr.manifest();
            let entries = manifest.get_all_superfiles_loaded().await.expect("entries");
            let column_id = manifest.field_id("emb").expect("emb id");
            let dim = FIXTURE_DIM;

            let n_cent = match manifest.get_partition_strategy() {
                PartitionStrategy::VectorCell { clusters, .. } => clusters.n_cent,
                other => panic!("hidden index must be VectorCell, got {other:?}"),
            };
            let per_sf = |cells: BTreeSet<u32>| -> BTreeMap<Uuid, BTreeSet<u32>> {
                entries
                    .iter()
                    .map(|e| (e.superfile_id, cells.clone()))
                    .collect()
            };
            let node_count = |ss: Option<&BTreeMap<Uuid, BTreeSet<u32>>>| {
                build_centroid_router(
                    &entries,
                    "emb",
                    column_id,
                    section.as_ref(),
                    dim,
                    Metric::Cosine,
                    false,
                    ss,
                )
                .expect("router build")
                .live_nodes
            };

            let full = node_count(None);
            assert!(
                full >= 2,
                "fixture must carry multiple fine centroids, got {full}"
            );
            // A populated cell is one whose supersession drops router nodes.
            let cell_a = (0..n_cent)
                .find(|&c| node_count(Some(&per_sf(BTreeSet::from([c])))) < full)
                .expect("at least one populated cell");
            let without_a = node_count(Some(&per_sf(BTreeSet::from([cell_a]))));
            let mut others: BTreeSet<u32> = (0..n_cent).collect();
            others.remove(&cell_a);
            let only_a = node_count(Some(&per_sf(others)));

            assert!(
                without_a < full,
                "superseding a populated cell must drop its fine centroids from the \
                 router graph"
            );
            assert_eq!(
                without_a + only_a,
                full,
                "the superseded filter partitions the fine centroids exactly — a \
                 split's dead parent cells must not leak into the router graph"
            );
        });
    }

    /// Commits before the first drain.
    const STORED_GRAPH_FIRST_COMMITS: u64 = 20;
    /// Commits before the second drain.
    const STORED_GRAPH_NEXT_COMMITS: u64 = 2;
    const STORED_GRAPH_ROWS_PER_COMMIT: usize = 32;
    const STORED_GRAPH_DIM: usize = 16;
    const STORED_GRAPH_FANOUT: usize = 3;
    /// The tilt of rows committed after the first drain: their centroids are
    /// new to the graph, while the first drain's files repeat theirs.
    const STORED_GRAPH_NEXT_TILT: f32 = 0.5;

    /// The centroids of one drain of the stored-graph test table.
    struct StoredGraphFixture {
        entries: Vec<Arc<SuperfileEntry>>,
        section: Arc<CentroidSection>,
        emb: FieldId,
        centroids: HashMap<FineNodeKey, Vec<f32>>,
        /// The clusters that hold each centroid.
        clusters: HashMap<Uuid, Vec<(usize, u32)>>,
        manifest: Arc<ManifestSnapshot>,
    }

    impl StoredGraphFixture {
        async fn of(st: &Supertable) -> Self {
            let outer = st.reader().expect("reader");
            let hidden = outer.vector_index_table().expect("hidden index").clone();
            let hr = hidden.reader().expect("hidden reader");
            let section = hr.centroid_section().await.expect("centroid section");
            let entries = hr
                .manifest()
                .get_all_superfiles_loaded()
                .await
                .expect("entries");
            let emb = hr.manifest().field_id("emb").expect("emb id");
            let walk = centroid_router_walk(&entries, emb, section.as_ref(), Metric::Cosine, None)
                .expect("walk");
            let centroids = walk
                .ids
                .iter()
                .zip(walk.vecs)
                .map(|(&id, vec)| (router_key(id), vec))
                .collect();
            let clusters = walk.ids.into_iter().zip(walk.clusters).collect();
            Self {
                entries,
                section,
                emb,
                centroids,
                clusters,
                manifest: Arc::clone(hr.manifest()),
            }
        }

        /// Store this drain's router as the settle does and return what was
        /// stored.
        async fn publish(&self, storage: &dyn StorageProvider, as_steps: bool) -> Bytes {
            let reference = publish_centroid_router_section(
                storage,
                &self.manifest,
                &self.entries,
                self.section.as_ref(),
                "emb",
                STORED_GRAPH_DIM,
                as_steps,
            )
            .await
            .expect("publish");
            fetch_resident_index_blob(storage, &reference)
                .await
                .expect("fetch")
                .0
        }

        fn scorer(&self, nodes: &[Option<FineNodeKey>]) -> Fp32Scorer {
            let vectors: Vec<Vec<f32>> = nodes
                .iter()
                .map(|key| match key {
                    Some(key) => self.centroids[key].clone(),
                    None => vec![0.0; STORED_GRAPH_DIM],
                })
                .collect();
            Fp32Scorer::from_vectors(&vectors, STORED_GRAPH_DIM, Metric::Cosine)
        }

        async fn load(
            &self,
            storage: &dyn StorageProvider,
            bytes: &[u8],
            previous: Option<&CentroidRouterGraph>,
        ) -> Option<CentroidRouterGraph> {
            centroid_router_from_stored(
                bytes,
                storage,
                &self.entries,
                self.emb,
                self.section.as_ref(),
                STORED_GRAPH_DIM,
                Metric::Cosine,
                previous,
            )
            .await
        }

        /// What each test query selects from `router`, by centroid id. Each
        /// node must name every cluster that holds its centroid.
        fn picks(&self, router: &CentroidRouterGraph) -> Vec<Vec<Uuid>> {
            stored_graph_picks(&router.graph, &router.scorer, |node| {
                let id = centroid_content_id(router.scorer.row(node));
                assert_eq!(router.clusters.of(node), self.clusters[&id]);
                id
            })
        }
    }

    fn stored_graph_picks(
        graph: &Hnsw,
        scorer: &Fp32Scorer,
        name: impl Fn(u32) -> Uuid,
    ) -> Vec<Vec<Uuid>> {
        (0..STORED_GRAPH_DIM)
            .map(|at| {
                let mut q = vec![0.0f32; STORED_GRAPH_DIM];
                q[at] = 1.0;
                let mut picks: Vec<Uuid> = graph
                    .search(scorer, &q, STORED_GRAPH_FANOUT, STORED_GRAPH_FANOUT * 2)
                    .into_iter()
                    .map(|(node, _)| name(node))
                    .collect();
                picks.sort_unstable();
                picks
            })
            .collect()
    }

    /// Commit `commits` batches to the stored-graph test table, then drain.
    fn stored_graph_commits(st: &Supertable, from: u64, commits: u64) {
        let schema = schema_with_vector(STORED_GRAPH_DIM);
        let tilt = if from < STORED_GRAPH_FIRST_COMMITS {
            0.0
        } else {
            STORED_GRAPH_NEXT_TILT
        };
        for c in from..from + commits {
            let mut w = st.writer().expect("writer");
            w.append(&build_tilted_vector_batch(
                c * STORED_GRAPH_ROWS_PER_COMMIT as u64,
                STORED_GRAPH_ROWS_PER_COMMIT,
                STORED_GRAPH_DIM,
                tilt,
                schema.clone(),
            ))
            .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");
    }

    /// With the switch on, each drain's router is stored as a base or a step
    /// and a reader loads it as the writer's router.
    #[test]
    fn a_router_graph_written_as_steps_loads_as_built() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(
            options_one_superfile_per_commit(STORED_GRAPH_DIM).with_storage(Arc::clone(&storage)),
        )
        .expect("create");

        block_on_mt(async {
            let built = |fixture: &StoredGraphFixture| {
                let router = build_centroid_router(
                    &fixture.entries,
                    "emb",
                    fixture.emb,
                    fixture.section.as_ref(),
                    STORED_GRAPH_DIM,
                    Metric::Cosine,
                    true,
                    None,
                )
                .expect("build");
                fixture.picks(&router)
            };

            stored_graph_commits(&st, 0, STORED_GRAPH_FIRST_COMMITS);
            let first = StoredGraphFixture::of(&st).await;
            let first_bytes = first.publish(storage.as_ref(), true).await;
            let first_head = GraphHead::from_bytes(&first_bytes).expect("a head");
            assert!(first_head.steps.is_empty());
            let first_router = first
                .load(storage.as_ref(), &first_bytes, None)
                .await
                .expect("the base loads");
            assert_eq!(first.picks(&first_router), built(&first));

            stored_graph_commits(&st, STORED_GRAPH_FIRST_COMMITS, STORED_GRAPH_NEXT_COMMITS);
            let second = StoredGraphFixture::of(&st).await;
            let second_bytes = second.publish(storage.as_ref(), true).await;
            let second_head = GraphHead::from_bytes(&second_bytes).expect("a head");
            // A step on the first base, unless another test pushed this
            // table's graph out of the build cache: then a new base.
            assert!(second_head.steps.len() <= 1);
            let second_router = second
                .load(storage.as_ref(), &second_bytes, Some(&first_router))
                .await
                .expect("the second loads");
            assert_eq!(second.picks(&second_router), built(&second));

            // With the switch off the router is stored whole.
            let whole = second.publish(storage.as_ref(), false).await;
            assert!(GraphHead::from_bytes(&whole).is_none());
            assert!(second.load(storage.as_ref(), &whole, None).await.is_some());
        });
    }

    /// A graph stored as a base plus a step loads as the writer's graph.
    #[test]
    fn a_stored_router_graph_loads_from_its_base_and_steps() {
        let dim = STORED_GRAPH_DIM;
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(
            options_one_superfile_per_commit(dim).with_storage(Arc::clone(&storage)),
        )
        .expect("create");
        let commit = |from: u64, commits: u64| stored_graph_commits(&st, from, commits);

        block_on_mt(async {
            let publish = |bytes: Vec<u8>| async {
                let len = bytes.len() as u64;
                let reference = write_resident_index_blob(storage.as_ref(), bytes)
                    .await
                    .expect("publish");
                (reference.content_hash, len)
            };

            commit(0, STORED_GRAPH_FIRST_COMMITS);
            let first = StoredGraphFixture::of(&st).await;
            let mut first_keys: Vec<FineNodeKey> = first.centroids.keys().copied().collect();
            first_keys.sort_unstable();
            let first_nodes: Vec<Option<FineNodeKey>> =
                first_keys.iter().copied().map(Some).collect();
            let first_scorer = first.scorer(&first_nodes);
            let first_graph = Hnsw::build_serial(&first_scorer, HnswParams::default());
            let base = GraphBase::new(first_nodes.clone(), first_graph.clone()).expect("base");
            let (base_hash, base_len) = publish(base.to_bytes()).await;
            let first_head = GraphHead::of_base(
                GraphRole::Router,
                first.emb,
                dim as u32,
                base_hash,
                base_len,
                &base,
            );
            let first_router = first
                .load(storage.as_ref(), &first_head.to_bytes(), None)
                .await
                .expect("the base loads");
            assert_eq!(
                first.picks(&first_router),
                stored_graph_picks(&first_graph, &first_scorer, |node| {
                    first_keys[node as usize].0
                }),
            );

            commit(STORED_GRAPH_FIRST_COMMITS, STORED_GRAPH_NEXT_COMMITS);
            let second = StoredGraphFixture::of(&st).await;
            let gone: Vec<u32> = first_keys
                .iter()
                .enumerate()
                .filter(|(_, key)| !second.centroids.contains_key(key))
                .map(|(node, _)| node as u32)
                .collect();
            let mut added: Vec<FineNodeKey> = second
                .centroids
                .keys()
                .filter(|key| !first.centroids.contains_key(key))
                .copied()
                .collect();
            added.sort_unstable();
            assert!(!added.is_empty(), "the second drain adds centroids");
            let second_nodes: Vec<Option<FineNodeKey>> = first_keys
                .iter()
                .map(|key| second.centroids.contains_key(key).then_some(*key))
                .chain(added.iter().copied().map(Some))
                .collect();
            let second_scorer = second.scorer(&second_nodes);
            let second_graph = first_graph
                .clone()
                .unlink_nodes(&gone, &second_scorer)
                .extend_serial(&second_scorer, HnswParams::default());
            let step = GraphStep::between(
                &KeyedGraph::new(first_nodes, first_graph),
                &KeyedGraph::new(second_nodes.clone(), second_graph.clone()),
            )
            .expect("step");
            let (step_hash, step_len) = publish(step.to_bytes()).await;
            let head = first_head.with_step(step_hash, step_len, &step).to_bytes();
            let expected = stored_graph_picks(&second_graph, &second_scorer, |node| {
                second_nodes[node as usize].expect("a live node").0
            });
            let from_base = second
                .load(storage.as_ref(), &head, None)
                .await
                .expect("the base and step load");
            assert_eq!(second.picks(&from_base), expected);

            // With the base gone, only a reader that has the first graph loads.
            storage
                .delete(&storage_path(&base_hash))
                .await
                .expect("delete the base");
            let from_last = second
                .load(storage.as_ref(), &head, Some(&first_router))
                .await
                .expect("the step loads");
            assert_eq!(second.picks(&from_last), expected);
            for node in 0..second_nodes.len() as u32 {
                assert_eq!(from_last.scorer.row(node), from_base.scorer.row(node));
            }
            assert!(second.load(storage.as_ref(), &head, None).await.is_none());

            // The old single-section form.
            let built = build_centroid_router(
                &second.entries,
                "emb",
                second.emb,
                second.section.as_ref(),
                dim,
                Metric::Cosine,
                true,
                None,
            )
            .expect("build");
            let whole = encode_centroid_router_section(&built, dim);
            assert!(second.load(storage.as_ref(), &whole, None).await.is_some());
        });
    }

    /// Cross-path ordering robustness: nodes are keyed by their centroid's
    /// bytes, so a section built against one superfile ordering must
    /// load + route correctly against a DIFFERENT ordering of the same
    /// superfiles (the guard against settle-order and query-order silently
    /// differing and disengaging the feature). Build in one order, decode in the
    /// reversed order, and assert the section is ACCEPTED and routes identically
    /// (compared by `(superfile_id, flat)`, which is order-invariant).
    #[test]
    fn centroid_router_section_loads_under_reordered_superfiles() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(Arc::clone(&storage))).expect("create");
        // Several commits so the drained hidden table holds more than one
        // superfile — reordering is only meaningful with multiple entries.
        for c in 0..6u64 {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(c * 32, 32, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
            st.drain_vectors_to_cells_sync().expect("drain");
        }

        block_on_mt(async {
            let outer = st.reader().expect("reader");
            let hidden = outer.vector_index_table().expect("hidden index").clone();
            let hr = hidden.reader().expect("hidden reader");
            let section = hr.centroid_section().await.expect("centroid section");
            let entries = hr
                .manifest()
                .get_all_superfiles_loaded()
                .await
                .expect("entries");

            let emb = hr.manifest().field_id("emb").expect("emb id");
            let built = build_centroid_router(
                &entries,
                "emb",
                emb,
                section.as_ref(),
                dim,
                Metric::Cosine,
                false,
                None,
            )
            .expect("build_centroid_router");
            let bytes = encode_centroid_router_section(&built, dim);

            // Decode against the REVERSED superfile array,
            // simulating a query path that enumerates superfiles differently.
            let mut entries_rev = entries.clone();
            entries_rev.reverse();
            let loaded = decode_centroid_router_section(
                &bytes,
                &entries_rev,
                emb,
                section.as_ref(),
                dim,
                Metric::Cosine,
            )
            .expect("section must be accepted under a reordered superfile array");

            // Compare routing by (superfile_id, flat), which is invariant to the
            // array order the two routers used for their `si` indices.
            let route_by_id = |router: &CentroidRouterGraph,
                               sfs: &[Arc<SuperfileEntry>],
                               q: &[f32]|
             -> Vec<(uuid::Uuid, u32)> {
                let fanout = 3usize;
                let ef = fanout.saturating_mul(2).max(fanout);
                let mut sel: Vec<(uuid::Uuid, u32)> = router
                    .graph
                    .search(&router.scorer, q, fanout, ef)
                    .into_iter()
                    .flat_map(|(node, _)| router.clusters.of(node))
                    .map(|&(si, flat)| (sfs[si].superfile_id, flat))
                    .collect();
                sel.sort_unstable();
                sel
            };
            for seed in 0..8usize {
                let mut q = vec![0.0f32; dim];
                q[seed % dim] = 1.0;
                gfc_unit_normalize(&mut q);
                assert_eq!(
                    route_by_id(&built, &entries, &q),
                    route_by_id(&loaded, &entries_rev, &q),
                    "query {seed} must select the same superfile clusters under reordering"
                );
            }
        });
    }

    /// Legacy fallback: a generation that carries no centroid-graph section (a
    /// table drained with the router off — the default) reconstructs the router
    /// in memory. `load_persisted_centroid_router` returns `None` and
    /// `resident_centroid_router` still produces a usable graph.
    #[test]
    fn centroid_router_absent_section_builds_in_memory() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        for c in 0..4u64 {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(c * 32, 32, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");

        block_on_mt(async {
            let outer = st.reader().expect("reader");
            let hidden = outer.vector_index_table().expect("hidden index").clone();
            let hr = hidden.reader().expect("hidden reader");
            let section = hr.centroid_section().await.expect("centroid section");
            let entries = hr
                .manifest()
                .get_all_superfiles_loaded()
                .await
                .expect("entries");

            // Router off at drain (default), so no section was stamped.
            assert!(
                hr.manifest()
                    .slow_vector_state_centroid_graph_blob()
                    .is_none(),
                "the default drain must not stamp a centroid-graph ref"
            );
            assert!(
                hr.load_persisted_centroid_router(
                    "emb",
                    dim,
                    Metric::Cosine,
                    &entries,
                    section.as_ref()
                )
                .await
                .is_none(),
                "absent ref must load as None"
            );
            // The resident path still yields a usable graph (built in memory).
            let generation = hr.manifest().manifest_id;
            let entry = hr
                .resident_centroid_router(
                    "emb",
                    generation,
                    dim,
                    Metric::Cosine,
                    &entries,
                    section.as_ref(),
                    false,
                )
                .await
                .expect("resident router");
            assert_eq!(entry.generation, generation);
            assert!(
                entry.graph.live_nodes > 0,
                "the in-memory fallback must build a non-empty router"
            );
        });
    }

    /// A query opens only the superfiles that hold a selected fine cluster,
    /// whether it loads the router or finds it cached.
    #[test]
    fn global_fine_fanout_opens_only_selected_superfiles() {
        const DIM: usize = 16;
        const DRAINS: u64 = 4;
        const ROWS_PER_DRAIN: usize = 32;
        const K: usize = 2;
        const ONE_CLUSTER: usize = 1;
        /// Added to the tilt of each drain's rows, so no two superfiles share a centroid.
        const TILT_STEP: f32 = 0.5;
        let schema = schema_with_vector(DIM);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(options_one_superfile_per_commit(DIM).with_storage(storage))
            .expect("create");
        for drain in 0..DRAINS {
            let mut w = st.writer().expect("writer");
            w.append(&build_tilted_vector_batch(
                drain * ROWS_PER_DRAIN as u64,
                ROWS_PER_DRAIN,
                DIM,
                drain as f32 * TILT_STEP,
                schema.clone(),
            ))
            .expect("append");
            w.commit().expect("commit");
            st.drain_vectors_to_cells_sync().expect("drain");
        }

        block_on_mt(async {
            let outer = st.reader().expect("reader");
            let hidden = outer.vector_index_table().expect("hidden index").clone();
            let hr = hidden.reader().expect("hidden reader");
            let entries = hr
                .manifest()
                .get_all_superfiles_loaded()
                .await
                .expect("entries");
            assert!(entries.len() > 1, "each drain writes its own superfile");
            let mut query = vec![0.0f32; DIM];
            query[0] = 1.0;
            let options = VectorSearchOptions::default();
            let search = || {
                hr.global_fine_fanout(
                    &entries,
                    "emb",
                    Metric::Cosine,
                    &query,
                    K,
                    &options,
                    ONE_CLUSTER,
                )
            };
            // The table's store keeps every reader a query opens.
            let store = &hr.manifest().options.store;
            for entry in entries.iter() {
                store.remove(&entry.uri);
            }
            hr.manifest().options.centroid_router_cache.store(None);
            let opened = || -> Vec<SuperfileUri> {
                entries
                    .iter()
                    .map(|entry| entry.uri)
                    .filter(|uri| store.lazy(uri).is_some() || store.reader(uri).is_ok())
                    .collect()
            };
            assert!(opened().is_empty(), "no reader is open before the query");

            let loading = search().await.expect("search that loads the router");
            assert!(!loading.is_empty(), "the selected cluster holds rows");
            assert_eq!(opened(), vec![loading[0].superfile]);

            let cached = search().await.expect("search with the router cached");
            assert_eq!(cached[0].superfile, loading[0].superfile);
            assert_eq!(opened(), vec![loading[0].superfile]);
        });
    }

    /// Before the first drain the hidden index holds nothing, so hybrid's
    /// vector leg, which is `vector_search`'s, falls back to the user
    /// superfiles; once drained it searches the hidden index (see the
    /// `hybrid_hidden_index` integration tests).
    #[test]
    fn hybrid_vector_leg_falls_back_to_user_superfiles_before_the_first_drain() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let opts = opts.with_storage(storage);
        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 32, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");

        let reader = st.reader().expect("reader");
        let user_uris: HashSet<_> = reader.manifest().superfiles.iter().map(|e| e.uri).collect();
        assert!(
            reader.vector_index_table().is_some(),
            "hidden index must exist"
        );

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits = reader
            .hybrid_search(
                "title",
                "doc",
                crate::superfile::fts::reader::BoolMode::Or,
                "emb",
                &q,
                VectorSearchOptions::new(),
                5,
            )
            .expect("hybrid");
        assert!(!hits.is_empty());
        for hit in &hits {
            assert!(
                user_uris.contains(&hit.superfile),
                "an undrained table's hybrid hits must be user superfile hits, got {:?}",
                hit.superfile
            );
        }
    }

    #[test]
    fn vector_search_row_return_resolves_through_hidden_index() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let opts = opts.with_storage(storage);
        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 16, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let batches = st
            .reader()
            .expect("reader")
            .vector_search(
                "emb",
                &q,
                5,
                VectorSearchOptions::new(),
                None,
                Some(&["_id", "score"]),
            )
            .expect("vector_search rows");
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert!(
            rows >= 1,
            "row-returning vector_search must resolve user rows"
        );
    }

    /// Post-drain compaction workload: a larger corpus is drained then
    /// optimized (compaction merges/splits cells), searched, partly deleted,
    /// and optimized again — exercising the compaction path and confirming
    /// search survives it.
    #[test]
    fn compaction_after_drain_preserves_search() {
        use datafusion::prelude::{col, lit};

        use crate::config::OptimizeOptions;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        for c in 0..4u64 {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(c * 32, 32, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let search = |st: &Supertable| {
            st.reader()
                .expect("reader")
                .vector_hits(
                    "emb",
                    &q,
                    20,
                    VectorSearchOptions::new().with_nprobe(4),
                    None,
                )
                .expect("search")
                .len()
        };
        assert!(
            search(&st) >= 8,
            "e_0's exact matches present pre-compaction"
        );

        st.optimize(&OptimizeOptions::default()).expect("optimize");
        assert!(
            search(&st) >= 8,
            "compaction must preserve the exact-match docs"
        );

        // Delete then compact again; search must still work.
        let stats = st.delete(col("title").eq(lit("doc 0"))).expect("delete");
        assert!(stats.n_tombstoned() >= 1, "delete tombstones matching docs");
        st.optimize(&OptimizeOptions::default())
            .expect("optimize after delete");
        assert!(
            !st.reader()
                .expect("reader")
                .vector_hits(
                    "emb",
                    &q,
                    20,
                    VectorSearchOptions::new().with_nprobe(4),
                    None
                )
                .expect("search after delete+compact")
                .is_empty(),
            "search still returns hits after delete + compaction"
        );
    }

    /// Warm-vs-cold parity for the width sweep — the review's "cold
    /// fixture". The warm arm defers survivors to the global shortlist;
    /// a cell with non-resident prefixes reranks in-probe under the
    /// divided cold budget and never enters global selection. At an
    /// untruncated budget both arms exact-rerank every candidate, so
    /// the same query on the same committed table must return identical
    /// hits regardless of cache state. (The replica variant stays
    /// blocked on the drain_replica_target_factor crash filed
    /// separately.)
    #[test]
    fn vector_cold_arm_matches_warm_top_k() {
        use crate::test_helpers::lazy_foreground_disk_cache;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;

        // Warm: default in-memory reader cache — every prefix resident,
        // the sweep defers to the global shortlist.
        let warm_hits = {
            let st = Supertable::create(
                options_one_superfile_per_commit(dim).with_storage(Arc::clone(&storage)),
            )
            .expect("create");
            for c in 0..4u64 {
                let mut w = st.writer().expect("writer");
                w.append(&build_vector_batch(c * 32, 32, dim, schema.clone()))
                    .expect("append");
                w.commit().expect("commit");
            }
            st.drain_vectors_to_cells_sync().expect("drain");
            st.reader()
                .expect("reader")
                .vector_hits(
                    "emb",
                    &q,
                    20,
                    VectorSearchOptions::new().with_nprobe(4),
                    None,
                )
                .expect("warm search")
        };

        // Cold: a fresh handle reading through a lazy disk-cache source —
        // nothing resident, every probed cell takes the cold arm.
        let cache_dir = tempfile::TempDir::new().expect("cache dir");
        let cache = lazy_foreground_disk_cache(Arc::clone(&storage), cache_dir.path());
        let st_cold = Supertable::open(
            options_one_superfile_per_commit(dim)
                .with_storage(Arc::clone(&storage))
                .with_disk_cache(Arc::clone(&cache)),
        )
        .expect("open cold");
        let cold_hits = st_cold
            .reader()
            .expect("reader")
            .vector_hits(
                "emb",
                &q,
                20,
                VectorSearchOptions::new().with_nprobe(4),
                None,
            )
            .expect("cold search");
        assert!(
            cache.stats().n_cold_fetches >= 1,
            "the cold handle must actually read through the lazy cache \
             (otherwise this fixture proves nothing)"
        );

        assert_eq!(
            warm_hits, cold_hits,
            "cache state must not change the top-k (warm deferred-global vs \
             cold divided in-probe, both exact at an untruncated budget)"
        );
    }

    /// A larger post-drain corpus (many docs across several commits, drained
    /// into multiple cells) searched with a wider `k` and `nprobe`, so the
    /// query reranks candidates spanning multiple clusters — the multi-cluster
    /// rerank / candidate-block path a single-cell search never reaches.
    #[test]
    fn vector_search_multi_cell_rerank_over_larger_corpus() {
        use crate::superfile::fts::reader::BoolMode;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        // Four commits × 32 docs → 128 docs over 16 one-hot directions, several
        // per cell, so a drained query reranks across multiple cells.
        for c in 0..4u64 {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(c * 32, 32, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        // Wide k + nprobe: rerank spans several probed cells.
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits(
                "emb",
                &q,
                20,
                VectorSearchOptions::new().with_nprobe(4),
                None,
            )
            .expect("wide search");
        let unfiltered_exact = near_count(&hits);
        assert!(
            unfiltered_exact >= 8,
            "e_0 has 8 exact matches across commits; wide search must find \
             them, got {unfiltered_exact}"
        );

        // Filtered variant over the same corpus. The title predicate
        // matches every row, so the allow-set machinery runs with full
        // coverage and must recover the SAME exact matches as the
        // unfiltered sweep — pinning that a filtered query with an explicit
        // `nprobe` keeps its full per-cell shortlist (the width-era
        // rerank-budget divide and per-fragment gating are unfiltered-only
        // semantics; a filtered sweep that picked them up would starve a
        // sparse allow-set).
        let filtered = st
            .reader()
            .expect("reader")
            .vector_hits(
                "emb",
                &q,
                20,
                VectorSearchOptions::new().with_nprobe(4),
                Some(VectorFilter {
                    column: "title",
                    query: "doc",
                    mode: BoolMode::Or,
                }),
            )
            .expect("filtered wide search");
        assert_eq!(
            near_count(&filtered),
            unfiltered_exact,
            "filtered+nprobe must find the same exact matches as the \
             unfiltered sweep"
        );
    }

    /// Score bound separating planted neighbors from orthogonal docs in the
    /// drained one-hot fixture: query-aligned directions score well below
    /// it, every other direction scores exactly 1.0 (cos = 0).
    const ORTHOGONAL_SCORE: f32 = 0.9;
    /// Fixture dimensionality — one one-hot direction per dim.
    const FIXTURE_DIM: usize = 16;
    /// Commits in the drained fixture (each its own user superfile).
    const FIXTURE_COMMITS: u64 = 4;
    /// Rows per fixture commit; `FIXTURE_COMMITS x this / FIXTURE_DIM`
    /// docs land on each one-hot direction.
    const FIXTURE_ROWS_PER_COMMIT: usize = 32;
    /// Docs planted per one-hot direction (128 docs mod 16 dims).
    const DOCS_PER_DIRECTION: usize =
        FIXTURE_COMMITS as usize * FIXTURE_ROWS_PER_COMMIT / FIXTURE_DIM;

    /// Drained planted fixture shared by the probe-width tests: 128 one-hot
    /// docs over 16 directions in 4 commits, drained into per-direction
    /// cells, plus a query leaning on three directions — its exact top-24
    /// spans three cells. Returns `(tempdir, table, query, k)`; the tempdir
    /// must outlive the table.
    fn drained_three_direction_fixture() -> (tempfile::TempDir, Supertable, Vec<f32>, usize) {
        let dim = FIXTURE_DIM;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        for c in 0..FIXTURE_COMMITS {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(
                c * FIXTURE_ROWS_PER_COMMIT as u64,
                FIXTURE_ROWS_PER_COMMIT,
                dim,
                schema.clone(),
            ))
            .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        q[1] = 0.9;
        q[2] = 0.8;
        (dir, st, q, 3 * DOCS_PER_DIRECTION)
    }

    /// Planted neighbors among `hits` (orthogonal docs score exactly 1.0).
    fn near_count(hits: &[SuperfileHit]) -> usize {
        hits.iter().filter(|h| h.score < ORTHOGONAL_SCORE).count()
    }

    /// Explicit caller `nprobe` widens the post-drain UNFILTERED cell sweep.
    ///
    /// Regression test for the discarded-override bug: unfiltered hidden
    /// routing used to keep the persisted p=1 params and ignore
    /// `with_nprobe`, so a query whose true top-k spans several cells could
    /// never recover the neighbors outside the single probed cell (measured
    /// on Cohere-1M/768d at k=100: recall capped at 0.61 with the probed
    /// cell scanned in full). The corpus below plants the top-k across
    /// THREE cells — two would pass even without the fix, because the
    /// no-override union selection already admits `UNION_FINE_PICKS_MIN = 2`
    /// fine-ranked cells.
    #[test]
    fn caller_nprobe_widens_unfiltered_post_drain_sweep() {
        let (_dir, st, q, k) = drained_three_direction_fixture();

        // Narrow override: the drain calibrated a wide width law for this
        // corpus, but `with_nprobe(1)` pulls the sweep back below it — the
        // override wins in both directions, it is never merely a floor.
        // (nprobe=1 still reads the grid∪fine union's UNION_FINE_PICKS_MIN
        // fine picks, so "narrow" means fewer cells than the law, not one.)
        let narrow_hits = st
            .reader()
            .expect("reader")
            .vector_hits(
                "emb",
                &q,
                k,
                VectorSearchOptions::new().with_nprobe(1),
                None,
            )
            .expect("narrow search");
        let narrow = near_count(&narrow_hits);
        assert!(
            narrow >= DOCS_PER_DIRECTION && narrow < k,
            "with_nprobe(1) must narrow the sweep below the law-widened \
             default (got {narrow} of {k})"
        );

        // Wide override: recovers the full exact top-k across three cells.
        let wide_hits = st
            .reader()
            .expect("reader")
            .vector_hits(
                "emb",
                &q,
                k,
                VectorSearchOptions::new().with_nprobe(DOCS_PER_DIRECTION),
                None,
            )
            .expect("wide search");
        assert_eq!(
            near_count(&wide_hits),
            k,
            "with_nprobe must widen the unfiltered post-drain sweep to all \
             {k} exact neighbors across three cells — caller nprobe is an \
             override, never discarded"
        );
    }

    /// [`apply_width_pin`] semantics, all four arms. Depth MUST ride the
    /// width on unfiltered pins — a widened sweep at the persisted
    /// fine-first depth reads only each cell's first runs and caps recall
    /// regardless of width (measured ~0.83 on Cohere-1M at any nprobe).
    #[test]
    fn width_pin_lifts_fine_depth_on_unfiltered_overrides() {
        let base = CellRoutingParams {
            nprobe_min: 1,
            nprobe_max: 1,
            fine_nprobe: 6,
            ..CellRoutingParams::default()
        };

        // Unfiltered caller nprobe: width pinned, depth lifted, sweep
        // engaged (clamped to populated cells).
        let mut r = base;
        let sweep = apply_width_pin(&mut r, Some(64), None, false, 40);
        assert_eq!((r.nprobe_min, r.nprobe_max), (64, 64));
        assert_eq!(r.fine_nprobe, usize::MAX, "depth rides the pin");
        assert_eq!(sweep, Some(40), "sweep width clamps to populated cells");

        // Filtered caller nprobe: width pinned, but the filtered fine
        // floor is preserved and the width machinery stays disengaged.
        let mut r = base;
        let sweep = apply_width_pin(&mut r, Some(64), None, true, 40);
        assert_eq!((r.nprobe_min, r.nprobe_max), (64, 64));
        assert_eq!(r.fine_nprobe, 6, "filtered floors untouched by the pin");
        assert_eq!(sweep, None, "filtered sweeps keep pre-width budget");

        // Law width (no caller override): same pin + depth as an explicit
        // unfiltered nprobe.
        let mut r = base;
        let sweep = apply_width_pin(&mut r, None, Some(45), false, 256);
        assert_eq!((r.nprobe_min, r.nprobe_max), (45, 45));
        assert_eq!(r.fine_nprobe, usize::MAX, "depth rides the law");
        assert_eq!(sweep, Some(45));

        // Nothing pinned: routing untouched.
        let mut r = base;
        let sweep = apply_width_pin(&mut r, None, None, false, 256);
        assert_eq!(r, base);
        assert_eq!(sweep, None);
    }

    /// The deferred-rerank width sweep under the tightest possible rerank
    /// budget: `rerank_mult = 1` leaves the global selection exactly `k`
    /// slots across ALL probed cells — the even-split divide would hand
    /// each cell a starved slice, but the global pool ranks every cell's
    /// estimates together, so the planted neighbors (whose one-hot
    /// estimates dominate the orthogonal rest) all survive selection and
    /// rerank to the exact top-k.
    #[test]
    fn global_shortlist_survives_minimal_rerank_budget() {
        let (_dir, st, q, k) = drained_three_direction_fixture();
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits(
                "emb",
                &q,
                k,
                VectorSearchOptions::new()
                    .with_nprobe(DOCS_PER_DIRECTION)
                    .with_rerank_mult(1),
                None,
            )
            .expect("wide search, minimal budget");
        assert_eq!(
            near_count(&hits),
            k,
            "global shortlist selection at k x 1 must keep every planted \
             neighbor across three cells"
        );
    }

    /// [`select_global_shortlist`] is deterministic and order-independent:
    /// the same candidates in any arrival order produce the same cut, ties
    /// on estimate break on (unit, cell, pos, did), and the limit is a
    /// hard truncation.
    #[test]
    fn select_global_shortlist_is_deterministic() {
        let cand = |est: f32, cell: usize, pos: u32, did: u32| ScanCandidate {
            did,
            estimate: est,
            pos,
            cluster_id: 0,
            cell_idx: cell,
        };
        let a = vec![
            (0usize, cand(0.9, 0, 1, 1)),
            (1usize, cand(0.9, 0, 1, 1)),
            (0usize, cand(0.5, 1, 2, 2)),
            (1usize, cand(0.7, 0, 3, 3)),
        ];
        let mut b = a.clone();
        b.reverse();
        let pick = |v: Vec<(usize, ScanCandidate)>| {
            select_global_shortlist(v, 3, 0)
                .into_iter()
                .map(|(si, c)| (si, c.cell_idx, c.pos, c.did))
                .collect::<Vec<_>>()
        };
        let mut from_a = pick(a);
        let mut from_b = pick(b);
        from_a.sort_unstable();
        from_b.sort_unstable();
        assert_eq!(
            from_a, from_b,
            "the kept SET must be arrival-order independent (its internal \
             order is unspecified — the partition does not sort)"
        );
        assert_eq!(from_a.len(), 3, "limit is a hard truncation");
        // Tie on estimate 0.9 breaks by unit, so both 0.9 copies stay and
        // the 0.7 candidate takes the last slot; 0.5 falls off the cut.
        assert_eq!(from_a, vec![(0, 0, 1, 1), (1, 0, 1, 1), (1, 0, 3, 3)]);
    }

    /// The rerank-law application gates: the measured budget converts to a
    /// multiplier ONLY on the unfiltered hidden path with no caller
    /// override — a caller `rerank_mult` always wins, filtered queries
    /// keep their own budget model, non-hidden tables never consult the
    /// law, and an uncalibrated `k` (cleared high-k point, or `k` past the
    /// knot table) falls back to the configured default rather than a
    /// clamped-down budget. Guards the silent failure modes: dropping the
    /// caller-override gate would override caller intent, dropping the
    /// `!filtered` gate would mis-budget filtered queries — both with zero
    /// other test failures.
    #[test]
    fn rerank_law_yields_to_caller_filter_and_uncalibrated_k() {
        let routing = CellRoutingParams {
            rerank_for_k: [40, 320, 2400, 0],
            ..CellRoutingParams::default()
        };
        let r = Some(&routing);
        // Engages: unfiltered hidden path, no caller override, calibrated k.
        // k=10 budget 320 -> equivalent multiplier ceil(320/10) = 32.
        assert_eq!(rerank_mult_from_law(true, false, None, r, 10), Some(32));
        // Caller override wins.
        assert_eq!(rerank_mult_from_law(true, false, Some(8), r, 10), None);
        // Filtered queries keep their own budget model.
        assert_eq!(rerank_mult_from_law(true, true, None, r, 10), None);
        // Non-hidden tables never consult the law.
        assert_eq!(rerank_mult_from_law(false, false, None, r, 10), None);
        // Uncalibrated k (the k=1000 point cleared): default fallback, not
        // a clamp down to the k=100 budget.
        assert_eq!(rerank_mult_from_law(true, false, None, r, 1000), None);
        // No routing at all (user table, undrained): default fallback.
        assert_eq!(rerank_mult_from_law(true, false, None, None, 10), None);
    }

    /// The per-cell floor rescues each scanned cell's best candidates from
    /// global eviction: a cell whose candidates all rank below the global
    /// cut still lands its `cell_floor` best in the kept set, counting any
    /// of its candidates already kept globally against the floor.
    #[test]
    fn select_global_shortlist_cell_floor_rescues_swamped_cells() {
        let cand = |est: f32, cell: usize, pos: u32, did: u32| ScanCandidate {
            did,
            estimate: est,
            pos,
            cluster_id: 0,
            cell_idx: cell,
        };
        // Cell 0 floods the pool with high estimates; cell 1 holds the
        // (lower-estimate) true neighbors the fixed cut would evict.
        let mut pooled: Vec<(usize, ScanCandidate)> =
            (0..10).map(|i| (0usize, cand(0.9, 0, i, i))).collect();
        pooled.push((0, cand(0.30, 1, 100, 100)));
        pooled.push((0, cand(0.20, 1, 101, 101)));
        pooled.push((0, cand(0.10, 1, 102, 102)));

        let kept = select_global_shortlist(pooled.clone(), 4, 0);
        assert!(
            kept.iter().all(|(_, c)| c.cell_idx == 0),
            "without a floor the flooded cell evicts cell 1 entirely"
        );

        let kept = select_global_shortlist(pooled, 4, 2);
        let cell1: Vec<u32> = kept
            .iter()
            .filter(|(_, c)| c.cell_idx == 1)
            .map(|(_, c)| c.did)
            .collect();
        assert_eq!(
            cell1,
            vec![100, 101],
            "the floor keeps cell 1's two best despite global eviction"
        );
        assert_eq!(
            kept.iter().filter(|(_, c)| c.cell_idx == 0).count(),
            4,
            "the global prefix is untouched by the rescue"
        );
    }

    /// The pool-proportional shortlist rescues a true neighbour whose 1-bit
    /// estimate lands mid-pool: past the fixed `k*rerank_mult` cut (top
    /// ~0.5% here) but inside the proportional top-`GLOBAL_FINE_SHORTLIST_POOL_PCT`
    /// (3%) cut. The neighbour IS kept under the proportional limit and is
    /// DROPPED under the old fixed limit — the #821 warm-recall inversion —
    /// so this asserts both that the fix recalls it and that the fix matters.
    ///
    /// Asserted on a synthetic pool with explicit estimate values (the cut
    /// is on the estimate, so placement is controlled directly); the
    /// end-to-end proof is the N=50 az1 recall aggregate on the PR.
    #[test]
    fn global_fine_shortlist_limit_takes_larger_of_fixed_and_proportional() {
        // Small pool: the fixed k*rerank_mult floor dominates (3% of 100 = 3 < 10).
        assert_eq!(
            global_fine_shortlist_limit(10, 1, 100),
            10,
            "small pool keeps the k*rerank_mult floor"
        );
        // Large pool: the proportional 3%-of-pool cut dominates (3% of 2000 = 60 > 10).
        assert_eq!(
            global_fine_shortlist_limit(10, 1, 2000),
            60,
            "large pool takes 3% of the pool"
        );
        // The rerank_mult knob lifts the fixed floor.
        assert_eq!(
            global_fine_shortlist_limit(10, 8, 2000),
            80,
            "k*rerank_mult (80) beats 3% of 2000 (60)"
        );
    }

    #[test]
    fn select_global_shortlist_proportional_cut_rescues_mid_pool_neighbour() {
        let cand = |est: f32, cell: usize, pos: u32, did: u32| ScanCandidate {
            did,
            estimate: est,
            pos,
            cluster_id: 0,
            cell_idx: cell,
        };
        const POOL: usize = 2_000;
        const K: usize = 10;
        const RERANK_MULT: usize = 1;
        // The planted true neighbour ranks 41st by 1-bit estimate: well past
        // the fixed top-10 (k*rerank_mult) cut, comfortably inside the
        // proportional top-60 (3% of 2000) cut.
        const PLANTED_DID: u32 = 40;

        // Strictly decreasing estimates: did=i is the (i+1)-th best in the
        // pool, so a candidate's did IS its rank. cell_floor is 0 here, so
        // cell_idx is irrelevant to the cut.
        let pooled: Vec<(usize, ScanCandidate)> = (0..POOL)
            .map(|i| (0usize, cand((POOL - i) as f32, 0, i as u32, i as u32)))
            .collect();

        let fixed_limit = K.saturating_mul(RERANK_MULT);
        // Use the production helper, not a recomputed copy, so a regression
        // in the phase-C cut fails here.
        let proportional_limit = global_fine_shortlist_limit(K, RERANK_MULT, POOL);
        assert_eq!(fixed_limit, 10, "old fixed cut is the top k*rerank_mult");
        assert_eq!(proportional_limit, 60, "proportional cut is 3% of the pool");

        let has_planted =
            |winners: &[(usize, ScanCandidate)]| winners.iter().any(|(_, c)| c.did == PLANTED_DID);

        let kept_proportional = select_global_shortlist(pooled.clone(), proportional_limit, 0);
        assert!(
            has_planted(&kept_proportional),
            "the proportional cut must keep the mid-pool true neighbour"
        );

        let kept_fixed = select_global_shortlist(pooled, fixed_limit, 0);
        assert!(
            !has_planted(&kept_fixed),
            "the old fixed cut drops the mid-pool true neighbour — the bite \
             that proves the proportional cut matters"
        );
    }

    /// Monotonicity by construction: widening the sweep (adding a new
    /// cell's candidates to the pool) never evicts another cell's floored
    /// survivors — the exact property whose absence inverts recall as
    /// nprobe grows.
    #[test]
    fn select_global_shortlist_widening_never_evicts_floored() {
        let cand = |est: f32, cell: usize, pos: u32, did: u32| ScanCandidate {
            did,
            estimate: est,
            pos,
            cluster_id: 0,
            cell_idx: cell,
        };
        const FLOOR: usize = 2;
        const LIMIT: usize = 4;
        // Narrow sweep: cells 0 and 1.
        let narrow: Vec<(usize, ScanCandidate)> = vec![
            (0, cand(0.9, 0, 0, 0)),
            (0, cand(0.8, 0, 1, 1)),
            (0, cand(0.4, 1, 2, 2)),
            (0, cand(0.3, 1, 3, 3)),
        ];
        // Wide sweep: cell 2 floods with better estimates than cell 1's.
        let mut wide = narrow.clone();
        for i in 0..8u32 {
            wide.push((0, cand(0.7, 2, 10 + i, 10 + i)));
        }
        let keep_ids = |v: Vec<(usize, ScanCandidate)>| {
            let mut ids: Vec<u32> = select_global_shortlist(v, LIMIT, FLOOR)
                .into_iter()
                .map(|(_, c)| c.did)
                .collect();
            ids.sort_unstable();
            ids
        };
        let narrow_kept = keep_ids(narrow);
        let wide_kept = keep_ids(wide);
        for id in &narrow_kept {
            assert!(
                wide_kept.contains(id),
                "widening dropped candidate {id}: floored survivors must \
                 be immune to added cells (kept narrow {narrow_kept:?} vs \
                 wide {wide_kept:?})"
            );
        }
    }

    /// Brute-force oracle for the grouped-walk floor: on a seeded
    /// pseudo-random pool spanning several units and cells, grouped
    /// per (unit, cell) as the scan wave emits it, the kept set must
    /// equal the definition computed naively — the global top-`limit`
    /// by the total order, unioned with every (unit, cell)'s
    /// `cell_floor` best. On an UNGROUPED pool (the documented
    /// degradation) the kept set must be a superset of that definition:
    /// split groups keep more, never fewer.
    #[test]
    fn select_global_shortlist_matches_naive_floor_definition() {
        // Deterministic LCG (numerical-recipes constants) — no RNG dep,
        // stable across runs.
        let mut state: u64 = 0x5eed_1234_abcd_9876;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        const POOL: usize = 4_000;
        const UNITS: usize = 3;
        const CELLS: usize = 17;
        const LIMIT: usize = 300;
        const FLOOR: usize = 9;
        let mut pooled: Vec<(usize, ScanCandidate)> = Vec::with_capacity(POOL);
        for i in 0..POOL {
            let r = next();
            // Coarse estimate buckets force plenty of exact ties so the
            // deterministic tie-break is exercised, not just f32 order.
            let est = ((r >> 32) % 64) as f32 / 64.0;
            pooled.push((
                (r % UNITS as u64) as usize,
                ScanCandidate {
                    did: i as u32,
                    estimate: est,
                    pos: i as u32,
                    cluster_id: 0,
                    cell_idx: ((r >> 8) % CELLS as u64) as usize,
                },
            ));
        }
        let cmp = |a: &(usize, ScanCandidate), b: &(usize, ScanCandidate)| {
            b.1.estimate.total_cmp(&a.1.estimate).then_with(|| {
                (a.0, a.1.cell_idx, a.1.pos, a.1.did).cmp(&(b.0, b.1.cell_idx, b.1.pos, b.1.did))
            })
        };
        // Naive reference: full sort, take the global prefix, then each
        // cell's floor-best from the full sorted order.
        let mut sorted = pooled.clone();
        sorted.sort_by(cmp);
        let mut expect: HashSet<u32> = sorted[..LIMIT].iter().map(|(_, c)| c.did).collect();
        let mut per_cell: HashMap<(usize, usize), usize> = HashMap::new();
        for (si, cand) in &sorted {
            let taken = per_cell.entry((*si, cand.cell_idx)).or_default();
            if *taken < FLOOR {
                expect.insert(cand.did);
                *taken += 1;
            }
        }
        // Grouped input (the production shape): exact equality.
        let mut grouped = pooled.clone();
        grouped.sort_by_key(|(si, c)| (*si, c.cell_idx));
        let kept: HashSet<u32> = select_global_shortlist(grouped, LIMIT, FLOOR)
            .into_iter()
            .map(|(_, c)| c.did)
            .collect();
        assert_eq!(kept, expect, "kept set must match the naive definition");
        // Ungrouped input (the documented degradation): a superset —
        // every guaranteed survivor still kept, extras allowed.
        let kept_ungrouped: HashSet<u32> = select_global_shortlist(pooled, LIMIT, FLOOR)
            .into_iter()
            .map(|(_, c)| c.did)
            .collect();
        assert!(
            kept_ungrouped.is_superset(&expect),
            "ungrouped pools must never lose a guaranteed survivor"
        );
    }

    /// A clean drain calibrates the probe-width law from the table's own
    /// rows and stamps it into the manifest routing; a DEFAULT search (no
    /// nprobe, no config) then widens to the calibrated width. On this
    /// planted corpus the exact top-24 spans three cells, which the old
    /// fixed p=1 default could never recover (it returned one direction's
    /// 8 docs); the law measures the spread and buys the coverage without
    /// the caller knowing any knob exists.
    #[test]
    fn drain_calibrated_width_law_widens_default_search() {
        let (_dir, st, q, k) = drained_three_direction_fixture();
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, k, VectorSearchOptions::new(), None)
            .expect("default search");
        let near = near_count(&hits);
        assert_eq!(
            near, k,
            "drain-calibrated width law must widen the default sweep to all \
             {k} exact neighbors across three cells, got {near}"
        );
    }

    /// The public unranked `count` surface over a multi-superfile table —
    /// the count fan sums per-superfile match counts without scoring or
    /// row materialization. Fixture titles repeat "doc {0..31}" per
    /// commit, so token "5" counts one row per superfile and "doc"
    /// counts every row.
    #[test]
    fn count_sums_matches_across_superfiles() {
        let (_dir, st, _q, _k) = drained_three_direction_fixture();
        let reader = st.reader().expect("reader");
        assert_eq!(
            reader
                .count("title", "5", BoolMode::And)
                .expect("sparse count"),
            FIXTURE_COMMITS,
            "one match per superfile"
        );
        assert_eq!(
            reader
                .count("title", "doc", BoolMode::And)
                .expect("dense count"),
            (FIXTURE_COMMITS as usize * FIXTURE_ROWS_PER_COMMIT) as u64,
            "every row matches"
        );
    }

    /// BM25 with GLOBAL statistics over a fragmented table: the
    /// corpus-wide document count and per-term document frequencies are
    /// gathered across every superfile before scoring, so a term's idf —
    /// and a doc's score — does not depend on which superfile the doc
    /// landed in. The opt-in per-superfile mode never runs that gather;
    /// this is the global mode's only end-to-end exercise.
    #[test]
    fn bm25_global_stats_scores_across_superfiles() {
        let (_dir, st, _q, _k) = drained_three_direction_fixture();
        let reader = st.reader().expect("reader");
        let batches = reader
            .bm25_search(
                "title",
                "5",
                8,
                Bm25SearchOptions::new().with_mode(BoolMode::And),
                None,
            )
            .expect("global-stats bm25");
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, FIXTURE_COMMITS as usize,
            "token \"5\" lives in one row per superfile; global-idf \
             scoring must find all of them"
        );
    }

    /// Issue #512 regression: a cosine corpus ingested RAW (non-unit)
    /// must rank identically to the same corpus ingested unit-normalized,
    /// and a scaled query must return the same hits with the same
    /// calibrated scores. Before the ingest-normalize seam, the portable
    /// fixed Sq8 grid silently clamped out-of-range components at encode
    /// (measured −9.6 pts recall@10 on raw Cohere) and this asserted
    /// parity did not hold.
    #[test]
    fn raw_cosine_corpus_ranks_like_the_normalized_twin() {
        /// Scale applied to the raw twin — pushes many components far
        /// outside the fixed grid so pre-fix clamping is severe.
        const RAW_SCALE: f32 = 3.7;
        let dim = FIXTURE_DIM;
        let build = |scale: f32| {
            let schema = schema_with_vector(dim);
            let opts = options_one_superfile_per_commit(dim);
            let dir = tempfile::TempDir::new().expect("tempdir");
            let storage: Arc<dyn StorageProvider> =
                Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
            let st = Supertable::create(opts.with_storage(storage)).expect("create");
            let mut w = st.writer().expect("writer");
            // The one-hot fixture batch, scaled: every component of every
            // doc multiplies by `scale`, so the raw twin is far off the
            // unit sphere while directions are identical.
            let base = build_vector_batch(0, FIXTURE_ROWS_PER_COMMIT, dim, schema.clone());
            let emb = base
                .column(1)
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .expect("fsl")
                .clone();
            let scaled: Vec<f32> = emb
                .values()
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("f32")
                .values()
                .iter()
                .map(|v| v * scale)
                .collect();
            let fsl = FixedSizeListArray::try_new(
                Arc::new(arrow_schema::Field::new(
                    "item",
                    arrow_schema::DataType::Float32,
                    true,
                )),
                dim as i32,
                Arc::new(Float32Array::from(scaled)) as Arc<dyn Array>,
                None,
            )
            .expect("fsl scaled");
            let batch =
                RecordBatch::try_new(schema.clone(), vec![base.column(0).clone(), Arc::new(fsl)])
                    .expect("batch");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            drop(w);
            st.drain_vectors_to_cells_sync().expect("drain");
            (dir, st)
        };
        let (_d_unit, unit) = build(1.0);
        let (_d_raw, raw) = build(RAW_SCALE);

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        q[1] = 0.7;
        let scaled_q: Vec<f32> = q.iter().map(|v| v * RAW_SCALE).collect();
        let unit_hits = unit
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 8, VectorSearchOptions::new(), None)
            .expect("unit search");
        let raw_hits = raw
            .reader()
            .expect("reader")
            .vector_hits("emb", &scaled_q, 8, VectorSearchOptions::new(), None)
            .expect("raw search");
        // Stable ids are per-table snowflakes; compare table-relative
        // positions (ids are minted sequentially over the same ingest
        // Identify hits by the RANK of their stable id among the ids this
        // query returned, never by arithmetic on the ids themselves. Both
        // tables ingest the same batch in the same order, so id order
        // tracks row order — snowflake ids stay monotonic in mint order
        // even when the millisecond ticks mid-batch. Their DIFFERENCES do
        // not: a tick bumps the timestamp field and resets the sequence, so
        // `id - min(ids)` jumps by 2^64-scale amounts and makes two
        // identical rankings compare unequal. That is a real CI failure
        // this test produced under parallel load (the sibling filtered-path
        // test below documents the same timing hazard), and it was never a
        // ranking difference: the same eight rows came back in the same
        // order on both sides.
        let rank_signature = |hits: &[SuperfileHit]| -> Vec<usize> {
            let ids: Vec<i128> = hits.iter().map(|h| h.stable_id.expect("id")).collect();
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            ids.iter()
                .map(|id| {
                    sorted
                        .binary_search(id)
                        .expect("returned id is in its own sorted set")
                })
                .collect()
        };
        assert_eq!(
            rank_signature(&unit_hits),
            rank_signature(&raw_hits),
            "raw corpus + scaled query must rank exactly like the unit twin"
        );
        for (u, r) in unit_hits.iter().zip(raw_hits.iter()) {
            assert!(
                (u.score - r.score).abs() < 1e-3,
                "calibrated scores must match: {} vs {}",
                u.score,
                r.score
            );
        }
    }

    /// The PUBLIC predicate-filtered path end-to-end: a `VectorFilter`
    /// resolves its allow-set through the engine's own per-superfile
    /// `token_match` fan and the filtered kNN returns ONLY matching rows.
    /// First unit coverage of the public filter entry — the bench battery
    /// exercises it, but benches don't gate. Fixture titles repeat "doc
    /// {0..31}" per commit, so the token "5" matches exactly one row in
    /// each of the four commits, and a matching-all token ("doc") must
    /// reproduce a full top-k.
    ///
    /// Hit identity is checked against an `exact_match("doc 5")` oracle,
    /// never via arithmetic on the generated `_id`s: the fixture has no
    /// explicit id column, and a minted snowflake id's low sequence bits
    /// track row position only while each 32-row batch mints with the
    /// generator's per-millisecond sequence on a multiple of 32 and no
    /// millisecond tick lands mid-batch. The open-time handle-id mint
    /// sharing a millisecond with the first commit's batch is enough to
    /// shift every sequence by one, and parallel test load makes exactly
    /// that timing likely.
    #[test]
    fn vector_filter_restricts_hits_to_predicate_matches() {
        let (_dir, st, q, _k) = drained_three_direction_fixture();
        let reader = st.reader().expect("reader");
        let matched = reader
            .vector_hits(
                "emb",
                &q,
                10,
                VectorSearchOptions::new(),
                Some(VectorFilter {
                    column: "title",
                    query: "5",
                    mode: BoolMode::And,
                }),
            )
            .expect("sparse filtered search");
        assert_eq!(
            matched.len(),
            FIXTURE_COMMITS as usize,
            "the predicate matches one row per commit — nothing more"
        );
        // Identity oracle: resolve the predicate rows' stable ids through
        // the stored-text-verified exact-match surface — a different path
        // from the token_match fan the filter itself resolves through.
        let predicate_rows: HashSet<i128> = st
            .exact_match("title", "doc 5", Some(&["_id"]))
            .expect("exact-match oracle")
            .iter()
            .filter_map(|b| {
                b.column_by_name("_id")
                    .and_then(|c| c.as_any().downcast_ref::<Decimal128Array>())
            })
            .flat_map(|c| c.values().iter().copied())
            .collect();
        assert_eq!(
            predicate_rows.len(),
            FIXTURE_COMMITS as usize,
            "oracle sanity: exactly one \"doc 5\" row per commit"
        );
        assert!(
            matched
                .iter()
                .all(|h| h.stable_id.is_some_and(|id| predicate_rows.contains(&id))),
            "every hit is a predicate row, not a nearest neighbor: {matched:?}"
        );

        let all = reader
            .vector_hits(
                "emb",
                &q,
                10,
                VectorSearchOptions::new(),
                Some(VectorFilter {
                    column: "title",
                    query: "doc",
                    mode: BoolMode::And,
                }),
            )
            .expect("match-all filtered search");
        assert_eq!(
            all.len(),
            10,
            "a predicate matching every row fills the full top-k"
        );
    }

    /// The recall target guarded end-to-end THROUGH the stamped laws:
    /// after a compaction-style reshape (splitting the cell holding the
    /// query's strongest direction) and `recalibrate_probe_laws`, a
    /// DEFAULT search — no caller knobs, every probe decision resolved
    /// from the restamped width/fine/rerank laws — must still recover
    /// the full planted top-k against the exact oracle. This is the
    /// assertion the law-shape checks cannot provide: a recalibration
    /// that under-stamps any law (a shallowing merge rule, a biased
    /// query sample, a clamped-down rerank budget) passes every
    /// nonzero/monotone check and fails only here, as lost recall.
    #[test]
    fn recalibrated_laws_serve_full_recall_at_default_search() {
        let (_dir, st, q, k) = drained_three_direction_fixture();
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        // Split the cell carrying the query's strongest direction: its
        // planted neighbors now span TWO cells, so a stale pre-split law
        // (or an under-restamped one) leaves part of the top-k unprobed.
        let strategy = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy();
        let PartitionStrategy::VectorCell { clusters, .. } = strategy else {
            panic!("hidden index must be VectorCell");
        };
        let mut direction = vec![0.0f32; FIXTURE_DIM];
        direction[0] = 1.0;
        let target_cell = clusters.nearest_cell(Metric::Cosine, &direction);
        hidden
            .block_on_query(split_overflow_cell(
                hidden.inner().clone(),
                target_cell,
                0.0,
            ))
            .expect("split")
            .expect("populated cell must split");
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("recalibrate");
        assert!(stamped, "the reshaped grid must restamp the laws");

        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, k, VectorSearchOptions::new(), None)
            .expect("default search after recalibration");
        let near = near_count(&hits);
        assert_eq!(
            near, k,
            "recalibrated laws must serve the full {k} planted neighbors \
             at default settings, got {near}"
        );
    }

    /// A cell split retires the parent cell's blocks in place; its rows
    /// survive under the split's successor cells. The graph assemblers must
    /// skip the superseded parent, exactly as the ivf routing path does — or
    /// the same `stable_id` enters the graph twice (parent copy + child copy).
    /// At serve time `top_k_ascending` collapses the duplicates by id, so a
    /// plain top-`k` walk then returns fewer than `k` distinct rows, silently.
    /// Build a Sq16 table, split a populated cell so a superseded parent
    /// exists, then reassemble the graph exactly as the drain does and assert
    /// the split conserves the live population — one node per id, no
    /// duplicate stable ids.
    #[test]
    fn hnsw_assembly_skips_superseded_split_parent_cells() {
        use std::collections::BTreeSet;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_col_sq16(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        const COMMITS: u64 = 4;
        const ROWS_PER_COMMIT: usize = 64;
        const TOTAL: usize = COMMITS as usize * ROWS_PER_COMMIT;
        for c in 0..COMMITS {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(
                c * ROWS_PER_COMMIT as u64,
                ROWS_PER_COMMIT,
                dim,
                schema.clone(),
            ))
            .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();

        // Reassemble the graph the way the drain does (over the CURRENT hidden
        // manifest) and return its per-node stable ids.
        let assemble_ids = |hidden: &Arc<Supertable>| -> Vec<i128> {
            let reader = hidden.reader().expect("hidden reader");
            let manifest = reader.manifest();
            let bundle = match block_on(super::assemble_hnsw_sections(manifest, "emb", &None))
                .expect("assemble ok")
            {
                IndexOutcome::Ready(bytes) => bytes,
                IndexOutcome::Unavailable(reason) => {
                    panic!("sq16 rows must assemble into a graph, got: {reason}")
                }
            };
            let decoded = crate::superfile::vector::hnsw::decode_hnsw(
                &bytes::Bytes::from(bundle),
                Some(crate::superfile::vector::hnsw::WalkCodec::Sq8),
            )
            .expect("decode data bundle");
            assert_eq!(
                decoded.graph.len(),
                decoded.doc_ids.len(),
                "the graph has one node per stable id"
            );
            decoded.doc_ids
        };

        // Control: the freshly drained graph covers each live id exactly once.
        // The replica factor defaults to 1.0, so there are no intentional
        // duplicate nodes — any duplicate below is the superseded-parent bug.
        let before = assemble_ids(&hidden);
        let distinct_before: BTreeSet<i128> = before.iter().copied().collect();
        assert_eq!(
            before.len(),
            TOTAL,
            "graph covers every live id before split"
        );
        assert_eq!(
            distinct_before.len(),
            TOTAL,
            "no duplicate ids before split (replica factor 1.0)"
        );

        // Split the busiest populated cell so a superseded parent exists.
        let strategy = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy();
        let PartitionStrategy::VectorCell { clusters, .. } = strategy else {
            panic!("hidden index must be VectorCell after drain");
        };
        let busiest = (0..clusters.n_cent)
            .filter(|&c| clusters.counts[c as usize] > 0)
            .max_by_key(|&c| clusters.counts[c as usize])
            .expect("a populated cell to split");
        hidden
            .block_on_query(split_overflow_cell(hidden.inner().clone(), busiest, 0.0))
            .expect("split call")
            .expect("a populated cell must split");
        assert!(
            hidden
                .reader()
                .expect("hidden reader")
                .manifest()
                .get_superseded_cells()
                .is_some_and(|m| m.values().any(|cells| cells.contains(&busiest))),
            "the split must mark the parent cell superseded"
        );

        // After the split the parent cell is superseded and its rows live under
        // the successor cells. A superseded-aware reassembly still covers each
        // live id exactly once; the buggy path would re-ingest the parent's
        // rows and inflate the node count past TOTAL with duplicate ids.
        let after = assemble_ids(&hidden);
        let distinct_after: BTreeSet<i128> = after.iter().copied().collect();
        assert_eq!(
            after.len(),
            TOTAL,
            "the split conserves the live population: still {TOTAL} nodes, not \
             parent+child duplicates ({} nodes)",
            after.len()
        );
        assert_eq!(
            distinct_after.len(),
            TOTAL,
            "no stable id may appear twice after the split"
        );
        assert_eq!(
            distinct_after, distinct_before,
            "the split repacks the same live ids, adds/removes none"
        );
    }

    /// An incremental drain calibrates only the newly spilled tail; its
    /// measurement must never NARROW the stamped law (element-wise max
    /// merge), or a small tightly-clustered append would under-probe all
    /// older data. The delta here spans few directions, so its own law is
    /// far narrower than the fixture's — the default search must still
    /// recover the full three-cell top-k afterward.
    #[test]
    fn incremental_drain_never_narrows_the_width_law() {
        let (_dir, st, q, k) = drained_three_direction_fixture();
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(
            (FIXTURE_COMMITS * FIXTURE_ROWS_PER_COMMIT as u64) + 1,
            DOCS_PER_DIRECTION,
            FIXTURE_DIM,
            schema_with_vector(FIXTURE_DIM),
        ))
        .expect("append delta");
        w.commit().expect("commit delta");
        st.drain_vectors_to_cells_sync().expect("incremental drain");

        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, k, VectorSearchOptions::new(), None)
            .expect("default search after incremental drain");
        let near = near_count(&hits);
        assert_eq!(
            near,
            k,
            "the delta-only calibration must not narrow the stamped law: \
             default search lost {} of {k} planted neighbors",
            k - near
        );
    }

    /// The `Supertable::vector_search` handle wrapper (tests normally call
    /// `reader().vector_search`) delegates to the reader and returns rows.
    #[test]
    fn supertable_vector_search_wrapper_returns_rows() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 16, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let batches = st
            .vector_search(
                "emb",
                &q,
                5,
                VectorSearchOptions::new(),
                None,
                Some(&["_id"]),
            )
            .expect("handle-level vector_search");
        assert!(
            batches.iter().map(|b| b.num_rows()).sum::<usize>() >= 1,
            "handle wrapper must return rows"
        );
    }

    /// Bitmap-filtered vector search over corpus-global ids
    /// (`vector_hits_global_allow_async` → `prepare_vector_global_allow_async`,
    /// user-table path): only the allowed global rows (contiguous ingest order)
    /// are eligible, so every hit is within the allow-set.
    #[test]
    fn vector_hits_global_allow_restricts_to_allowed_ids() {
        use roaring::RoaringBitmap;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 16, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w);

        // Pre-drain: allow only global rows 0,1,2 (ingest order → docs at dims
        // 0,1,2), mapped by the user-table path.
        let allow: Arc<RoaringBitmap> = Arc::new([0u32, 1, 2].into_iter().collect());
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits = block_on(st.reader().expect("reader").vector_hits_global_allow_async(
            "emb",
            &q,
            16,
            VectorSearchOptions::new().with_nprobe(32),
            allow,
        ))
        .expect("global-allow search");
        assert!(!hits.is_empty(), "the e_0 doc is allowed and must be found");
        assert!(
            hits.len() <= 3,
            "only the 3 allowed global rows may appear, got {}",
            hits.len()
        );
    }

    /// `prepare_vector_stable_allow_async` on a *valid* drained id resolves it
    /// to a hidden-cell allow-set (the success path; the existing test only
    /// covers the unknown-id error). Post-drain it must key the allow-set by
    /// hidden-index URIs and be non-empty.
    #[test]
    fn prepare_vector_stable_allow_maps_valid_drained_id() {
        use arrow_array::Decimal128Array;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 16, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        // Pull one real stable id from a row-returning search.
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let batches = st
            .reader()
            .expect("reader")
            .vector_search(
                "emb",
                &q,
                1,
                VectorSearchOptions::new(),
                None,
                Some(&["_id"]),
            )
            .expect("row search");
        let id = batches
            .iter()
            .find_map(|b| {
                b.column_by_name("_id")
                    .and_then(|c| c.as_any().downcast_ref::<Decimal128Array>())
                    .filter(|c| !c.is_empty())
                    .map(|c| c.value(0))
            })
            .expect("a resolved _id");

        let prepared = block_on(
            st.reader()
                .expect("reader")
                .prepare_vector_stable_allow_async(Arc::new(vec![id])),
        )
        .expect("valid drained id must map");
        assert!(
            prepared.use_hidden_index,
            "post-drain allow-set is keyed by the hidden index"
        );
        assert!(
            !prepared.allow_by_uri.is_empty(),
            "a valid id resolves to a non-empty hidden-cell allow-set"
        );
    }

    /// Row-returning vector search AFTER a drain resolves hidden-cell hits back
    /// to user `_id`s via the inline stable-id region — a path the pre-drain
    /// row-return test never reaches. The exact-match doc's id must come back.
    #[test]
    fn vector_search_rows_post_drain_resolve_hidden_ids() {
        use arrow_array::Decimal128Array;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 16, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        // e_0 is the exact vector of doc 0 (id 0); it must resolve back.
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let batches = st
            .reader()
            .expect("reader")
            .vector_search(
                "emb",
                &q,
                5,
                VectorSearchOptions::new(),
                None,
                Some(&["_id", "score"]),
            )
            .expect("post-drain row search");
        let mut ids = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("_id")
                .expect("_id column")
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .expect("_id is decimal128");
            for i in 0..col.len() {
                ids.push(col.value(i));
            }
        }
        assert_eq!(ids.len(), 5, "k=5 over 16 docs returns 5 rows");
        // Ids are assigned in append order (base + row index), so doc 0 — the
        // exact match for e_0 — carries the smallest id. It must rank first,
        // which proves the hidden-cell hit resolved back to the right user row.
        assert_eq!(
            ids[0],
            *ids.iter().min().expect("ids is non-empty"),
            "the exact-match doc must rank first, got {ids:?}"
        );
    }

    /// A row-returning vector search whose projection names a column the table
    /// does not have is a caller error, and it must surface *before* the search
    /// runs. `vector_search` validates the projection against the resident
    /// output schema at its top (fail fast), so the query rejects the unknown
    /// column immediately instead of running the full search and id/placement
    /// resolution — at billion scale, gigabytes of I/O — only to reject the
    /// name at output materialization. The message matches the late
    /// `resolve_hits_named` check exactly (one shared validator).
    #[test]
    fn vector_search_unknown_projection_column_errors() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 16, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w);

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let err = st
            .reader()
            .expect("reader")
            .vector_search(
                "emb",
                &q,
                5,
                VectorSearchOptions::new(),
                None,
                Some(&["_id", "does_not_exist", "score"]),
            )
            .expect_err("a projection naming a nonexistent column must error");
        assert!(
            matches!(err, QueryError::InvalidQuery(_)),
            "an unknown projected column is a bad request, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("unknown column") && msg.contains("in projection"),
            "message must name the unknown column and the projection, got {msg:?}"
        );
    }

    /// Single vector column (`emb`), Sq16 rerank codec — so the drain builds
    /// and persists the resident per-row graph the hnsw serving path walks.
    fn options_one_col_sq16(dim: usize) -> SupertableOptions {
        options_one_col_sq16_metric(dim, Metric::Cosine)
    }

    /// A one-column table under a non-cosine metric, whose rerank codec is the
    /// per-cluster-fitted `Sq16Adaptive` the engine picks for L2Sq/NegDot (the
    /// fixed-grid `Sq16` is cosine-only and config validation rejects it here).
    fn options_one_col_adaptive_metric(dim: usize, metric: Metric) -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(
            schema_with_vector(dim),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric,
                rerank_codec: RerankCodec::Sq16Adaptive,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool)
    }

    fn options_one_col_sq16_metric(dim: usize, metric: Metric) -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(
            schema_with_vector(dim),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric,
                rerank_codec: RerankCodec::Sq16,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool)
    }

    /// The resident-graph (hnsw) arm emits `score` on the SAME cosine-distance
    /// scale as the ivf arm — `1 - dot`, non-negative, ~0 for a perfect match —
    /// not the graph's internal `-dot`. The two arms merge on raw score, so a
    /// mismatched scale ranks drained non-matches above an exact match and
    /// surfaces a negative distance in the public `score` column. Sq16 codec +
    /// a well-separated corpus so the drained graph registers and serves.
    #[test]
    fn hnsw_graph_arm_emits_cosine_scale_scores() {
        let dim = 32usize;
        let n = 256usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_col_sq16(dim);

        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, n, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        // Exact match for the docs at direction 5 (id % dim == 5).
        let mut q = vec![0.0f32; dim];
        q[5] = 1.0;
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 10, VectorSearchOptions::new(), None)
            .expect("post-drain graph search");
        assert!(!hits.is_empty(), "graph must return hits");
        for h in &hits {
            assert!(
                h.score >= 0.0,
                "cosine distance is non-negative; a negative score means the graph \
                 arm leaked its internal -dot: {}",
                h.score
            );
        }
        assert!(
            hits[0].score < 0.05,
            "an exact match is distance ~0 on the cosine scale, got {}",
            hits[0].score
        );
    }

    /// A drained L2Sq table (rerank codec `Sq16Adaptive`) with a GRAPH published
    /// and stamped — the l2sq peer of [`drained_graph_fixture`], used to pin that
    /// `hnsw_ivf` now serves the resident graph for non-cosine metrics instead of
    /// declining every one to the ivf scan.
    fn drained_l2sq_graph_fixture() -> (Supertable, TempDir, Arc<Supertable>) {
        let schema = schema_with_vector(GRAPH_FIXTURE_DIM);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let opts =
            options_one_col_adaptive_metric(GRAPH_FIXTURE_DIM, Metric::L2Sq).with_storage(storage);
        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(
            0,
            GRAPH_FIXTURE_ROWS,
            GRAPH_FIXTURE_DIM,
            schema,
        ))
        .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = hidden_index_of(&st);
        let reader = hidden.reader().expect("hidden reader");
        let manifest = reader.manifest();
        // The build fix: an L2Sq column no longer declines the graph at the codec
        // gate (`Sq16Adaptive` is not `is_sq16`) or the cosine-only metric gate —
        // before it, this `expect_ready` panicked with `CodecUnsupported`.
        let graph = expect_ready(
            block_on(assemble_hnsw_sections(manifest, "emb", &None)).expect("assemble ok"),
            "a drained L2Sq corpus",
        );
        // The metric-aware plane is stamped in the v06 bundle.
        use crate::superfile::vector::hnsw::{HNSW_DATA_MAGIC_LEN, HNSW_DATA_MAGIC_V6};
        assert_eq!(
            &graph[..HNSW_DATA_MAGIC_LEN],
            HNSW_DATA_MAGIC_V6,
            "a fitted-ruler (non-cosine) graph stamps the v06 metric-aware magic"
        );
        let storage = manifest.options.storage.clone().expect("storage");
        let blob = encode_resident_envelope(0, 0, &[], Some((PayloadKind::Graph, &graph)));
        let reference =
            block_on(write_resident_index_blob(storage.as_ref(), blob)).expect("publish");
        let stamped = manifest.with_slow_vector_state_graphs(Some(reference));
        drop(reader);
        hidden.inner().manifest.store(Arc::new(stamped));
        (st, dir, hidden)
    }

    /// The metric-aware graph fix (infino-ai/infino#757): under `hnsw_ivf` an
    /// L2Sq column now BUILDS and SERVES the resident graph, where before the
    /// build declined it (the `Sq16Adaptive` codec fails `is_sq16`, and the
    /// serve/build metric gate was cosine-only) and every query fell back to the
    /// ivf scan. The regression is twofold: the graph must answer, and it must
    /// answer on the L2Sq distance scale (squared distance, ~0 for an exact
    /// match) rather than the cosine `1 − dot` the old publish shifted onto.
    #[test]
    fn hnsw_ivf_serves_the_graph_for_l2sq() {
        let (_st, _dir, hidden) = drained_l2sq_graph_fixture();
        let served = hidden.reader().expect("hidden reader after publish");

        // The resident graph is metric-aware: it serves the column's own L2Sq,
        // not the fixed-grid cosine every pre-fix graph carried.
        let resident = block_on(served.resident_vector_index()).expect("the ref must hydrate");
        let data = resident
            .data
            .as_ref()
            .and_then(ResidentIndexKind::graph)
            .expect("the fixture publishes a decodable graph");
        assert_eq!(
            data.scorer.served_metric(),
            Metric::L2Sq,
            "the resident graph must serve the column's L2Sq metric"
        );
        // A fitted-ruler graph must carry NO coarse walk plane: the SQ8 / 4-bit
        // walks are code-space `−dot` proxies for the uniform cosine grid and
        // mis-navigate a per-dim ruler, so decode derives none and the serve
        // path walks the metric-aware Sq16 plane directly. Before this, decode
        // derived an SQ8 plane (config default `hnsw_plane = sq8`) and the walk
        // returned near-random neighbours (recall collapsed to ~0 at scale).
        assert!(
            data.sq8_plane.is_empty() && data.sq4.is_none(),
            "a metric-aware graph must serve the Sq16 walk, not a coarse proxy plane"
        );

        // An exact one-hot match (direction 5) is L2Sq distance ~0. Before the
        // fix, hnsw_search declined L2Sq outright and this was `Unavailable`.
        let mut q = vec![0.0f32; GRAPH_FIXTURE_DIM];
        q[5] = 1.0;
        let hits = expect_ready(
            block_on(served.hnsw_search("emb", &q, 5, None)).expect("hnsw search"),
            "the published L2Sq graph",
        );
        assert!(!hits.is_empty(), "the graph must answer its own generation");
        assert!(
            hits.windows(2).all(|w| w[0].score <= w[1].score),
            "hits must be ascending by distance"
        );
        assert!(
            hits[0].score < 0.05,
            "an exact match is L2Sq distance ~0, got {}",
            hits[0].score
        );

        // L2Sq scale, not the cosine `1 − dot`: scaling the query to magnitude 2
        // leaves the nearest one-hot row PARALLEL (cosine distance 0) but at L2Sq
        // distance ‖2·e5 − e5‖² = 1. A score near 1 proves the graph publishes the
        // metric's own distance; the pre-fix cosine shift would report ~0.
        let q2: Vec<f32> = q.iter().map(|x| x * 2.0).collect();
        let hits2 = expect_ready(
            block_on(served.hnsw_search("emb", &q2, 5, None)).expect("hnsw search x2"),
            "the published L2Sq graph",
        );
        assert!(
            (hits2[0].score - 1.0).abs() < 0.1,
            "a magnitude-2 query is L2Sq distance ~1 from a parallel unit row \
             (cosine would report ~0), got {}",
            hits2[0].score
        );
    }

    /// An undeclared vector column is a caller error and must be rejected on a
    /// DRAINED table too. Before the column validation was hoisted above the
    /// graph branch, a drained table answered an unknown-column query from the
    /// resident graph (which matched on dimension alone) instead of erroring —
    /// the same silent mis-answer a wrong same-dim column would get. The
    /// bundle now also stamps its column so the serving walk can reject a
    /// mismatch (see `hnsw_bundle_roundtrip`).
    #[test]
    fn hnsw_unknown_column_errors_on_drained_table() {
        let dim = 32usize;
        let n = 128usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_col_sq16(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, n, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let err = st
            .reader()
            .expect("reader")
            .vector_hits("does_not_exist", &q, 5, VectorSearchOptions::new(), None)
            .expect_err("an unknown column must error on a drained table, not serve the graph");
        assert!(
            format!("{err}").contains("unknown vector column"),
            "expected an unknown-column error, got {err}"
        );
    }

    // ---- Flat 4-bit index: build, publish, serve --------------------
    //
    // `search_mode` is read from the process-wide config, which a unit test
    // cannot set, so these drive the flat path the same way the graph tests
    // drive theirs: the drain's build step and the reader's serve arm are
    // called directly on a drained table.

    /// Rows in the flat-index fixtures. Enough that the register gate's
    /// held-out queries rank against a real corpus, small enough that an
    /// exhaustive scan per probe query stays cheap in a unit test.
    const FLAT_FIXTURE_ROWS: usize = 512;
    /// Dimension for the flat-index fixtures.
    const FLAT_FIXTURE_DIM: usize = 32;
    /// Seed for the fixture corpus, fixed so a failure reproduces.
    const FLAT_FIXTURE_SEED: u64 = 0x51A7_1DEA;
    /// The row whose own vector is replayed as the query. Any row works; a
    /// fixed one keeps every run comparing the two arms on the same thing.
    const FLAT_FIXTURE_PROBE_ROW: usize = 17;
    /// Coordinates a bare 4-bit code packs per byte — the plane's rate is
    /// `dim / 2` bytes per row.
    const FLAT_COORDS_PER_BYTE: usize = 2;
    /// Bytes per `f32` ruler entry. The ruler is `O(dim)` (one offset and one
    /// step per rotated coordinate), so it is subtracted out before the
    /// per-row rate is compared against the codec's.
    const FLAT_RULER_ENTRY_BYTES: usize = 4;
    /// Bytes per `f32` correction norm — one per row, part of the codec's
    /// per-row rate since the V2 plane (the scan reads it per candidate).
    const FLAT_NORM_ENTRY_BYTES: usize = 4;
    /// Bytes per dimension an Sq16 plane costs. Named to state what retaining
    /// one alongside the nibble plane would do to the per-row rate.
    const SQ16_BYTES_PER_DIM: usize = 2;

    /// A corpus of [`distinct_unit_vectors`], returned alongside the vectors
    /// themselves so a caller can replay one row as a query.
    ///
    /// Deliberately not [`build_vector_batch`]'s one-hot rows: the flat
    /// index's register gate grades its scan against an exhaustive Sq16 one,
    /// and one-hot rows put a block of exact ties at the head of every
    /// ground-truth list, so the tie count rather than the codec would decide
    /// whether an index is registered at all.
    fn build_distinct_vector_batch(
        n: usize,
        dim: usize,
        seed: u64,
        schema: Arc<Schema>,
    ) -> (RecordBatch, Vec<f32>) {
        let vectors = distinct_unit_vectors(n, dim, seed);
        let titles = LargeStringArray::from((0..n).map(|i| format!("doc {i}")).collect::<Vec<_>>());
        let values = Float32Array::from(vectors.clone());
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(values) as Arc<dyn Array>,
            None,
        )
        .expect("FSL");
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(titles), Arc::new(fsl)]).expect("batch");
        (batch, vectors)
    }

    /// A drained Sq16 table over [`build_distinct_vector_batch`], the temp dir
    /// backing it, and the probe row's own vector as a query.
    fn drained_flat_fixture() -> (Supertable, TempDir, Vec<f32>) {
        let schema = schema_with_vector(FLAT_FIXTURE_DIM);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(options_one_col_sq16(FLAT_FIXTURE_DIM).with_storage(storage))
            .expect("create");
        let (batch, vectors) = build_distinct_vector_batch(
            FLAT_FIXTURE_ROWS,
            FLAT_FIXTURE_DIM,
            FLAT_FIXTURE_SEED,
            schema,
        );
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");
        let lo = FLAT_FIXTURE_PROBE_ROW * FLAT_FIXTURE_DIM;
        (st, dir, vectors[lo..lo + FLAT_FIXTURE_DIM].to_vec())
    }

    /// The hidden (drained) index table behind a user table.
    fn hidden_index_of(st: &Supertable) -> Arc<Supertable> {
        st.reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone()
    }

    /// The stable `_id` the INDEPENDENT ivf arm ranks first for `query`.
    ///
    /// The oracle for the flat arm's answer. Ids are generator-assigned, so
    /// asserting on a computed id would be asserting on ingest timing; asking
    /// the other arm the same question is both id-agnostic and a stronger
    /// claim — two paths that share no scoring code agree on the row.
    fn ivf_top_id(st: &Supertable, query: &[f32]) -> i128 {
        let batches = st
            .vector_search(
                "emb",
                query,
                1,
                VectorSearchOptions::new(),
                None,
                Some(&["_id"]),
            )
            .expect("ivf vector_search");
        let batch = batches.first().expect("the ivf arm must return a batch");
        batch
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("_id is Decimal128")
            .value(0)
    }

    /// Unwrap a build outcome, reporting the decline reason on failure —
    /// which is the whole point of carrying one.
    fn expect_ready<T>(outcome: IndexOutcome<T>, what: &str) -> T {
        match outcome {
            IndexOutcome::Ready(value) => value,
            IndexOutcome::Unavailable(reason) => panic!("{what} must be available: {reason}"),
        }
    }

    /// The flat index assembles off the drained cells, clears its register
    /// floor, and the plane it publishes is the nibble plane and nothing else.
    ///
    /// The residency assertion is the load-bearing one: this index exists to
    /// hold 1 byte/dim where every other rerank codec holds 2, and retaining
    /// the Sq16 codes it was fitted from would leave the ranking assertions
    /// green while doubling the footprint the index was chosen for.
    #[test]
    fn flat_index_assembles_off_the_drained_cells() {
        let (st, _dir, query) = drained_flat_fixture();
        let hidden = hidden_index_of(&st);
        let reader = hidden.reader().expect("hidden reader");
        let bundle = expect_ready(
            block_on(assemble_flat_sections(reader.manifest(), "emb", &None)).expect("assemble ok"),
            "a drained Sq16 corpus",
        );
        let index = Sq4FlatIndex::decode(&Bytes::from(bundle)).expect("decode the published plane");

        assert_eq!(index.len(), FLAT_FIXTURE_ROWS, "one node per drained row");
        assert!(!index.is_empty());
        assert_eq!(index.dim(), FLAT_FIXTURE_DIM);
        assert_eq!(
            index.column(),
            "emb",
            "the plane names the column it serves"
        );
        assert!(
            !index.has_residual(),
            "the drain builds the bare 4-bit plane — the residual rung is \
             carved out pending the matched-bytes comparison against sq8"
        );
        let ruler = FLAT_FIXTURE_DIM * 2 * FLAT_RULER_ENTRY_BYTES;
        let per_row = (index.resident_bytes() - ruler) / FLAT_FIXTURE_ROWS;
        assert_eq!(
            per_row,
            FLAT_FIXTURE_DIM / FLAT_COORDS_PER_BYTE + FLAT_NORM_ENTRY_BYTES,
            "residency must be the nibble plane plus its per-row correction \
             norm and nothing else — retaining the Sq16 plane these codes \
             were fitted from would show as {} bytes/row",
            FLAT_FIXTURE_DIM / FLAT_COORDS_PER_BYTE
                + FLAT_NORM_ENTRY_BYTES
                + FLAT_FIXTURE_DIM * SQ16_BYTES_PER_DIM
        );

        // The scan answers the query the ivf arm answers, through a node map
        // built by a different pass over the same cells.
        let top = index.search(&query, 1);
        let node = top.first().expect("an exhaustive scan returns a nearest").0;
        assert_eq!(
            index.doc_id(node),
            Some(ivf_top_id(&st, &query)),
            "the flat scan and the ivf arm must agree on the nearest row"
        );
    }

    /// Every build decline names its reason rather than vanishing as a bare
    /// `None`. A table configured for one index quietly serving another is
    /// invisible from the outside — the only symptom is numbers that look
    /// like the mode you did not ask for.
    #[test]
    fn flat_build_declines_name_their_reason() {
        let (st, _dir, _query) = drained_flat_fixture();
        let hidden = hidden_index_of(&st);
        let reader = hidden.reader().expect("hidden reader");

        match block_on(assemble_flat_sections(reader.manifest(), "nope", &None)).expect("ok") {
            IndexOutcome::Unavailable(IndexUnavailable::NoSuchColumn { queried, declared }) => {
                assert_eq!(queried, "nope");
                assert!(
                    declared.iter().any(|c| c == "emb"),
                    "the reason must name what IS declared, got {declared:?}"
                );
            }
            other => panic!("expected NoSuchColumn, got {}", describe(other)),
        }

        // A column stored under another rerank codec has no Sq16 plane to be
        // re-quantized from, so there is nothing to fit. Declined before any
        // row is read, hence no drain here.
        let fp32_dir = TempDir::new().expect("tempdir");
        let fp32_storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(fp32_dir.path()).expect("storage"));
        let fp32 = Supertable::create(
            options_one_superfile_per_commit(FLAT_FIXTURE_DIM).with_storage(fp32_storage),
        )
        .expect("create fp32 table");
        let fp32_reader = fp32.reader().expect("reader");
        match block_on(assemble_flat_sections(fp32_reader.manifest(), "emb", &None)).expect("ok") {
            IndexOutcome::Unavailable(IndexUnavailable::CodecUnsupported { column, codec }) => {
                assert_eq!(column, "emb");
                assert_eq!(codec, RerankCodec::Fp32.name());
            }
            other => panic!("expected CodecUnsupported, got {}", describe(other)),
        }

        // A non-cosine column stored under the fixed-grid `Sq16` codec. The
        // FLAT arm is cosine-only: it ranks by `-dot` mapped onto `1 - dot`,
        // which is the column's own ordering only under Cosine, so it declines
        // as MetricUnsupported. The HNSW arm is metric-aware, but a fitted-ruler
        // graph needs the fitted-ruler codec — the fixed `[-1, 1]` grid carries
        // no per-cluster ruler to decode these rows through — so it declines the
        // fixed-grid codec as CodecUnsupported (a real L2Sq table stores the
        // `Sq16Adaptive` codec and builds the graph; see
        // `hnsw_ivf_serves_the_graph_for_l2sq`).
        for metric in [Metric::L2Sq, Metric::NegDot] {
            let metric_dir = TempDir::new().expect("tempdir");
            let metric_storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(metric_dir.path()).expect("storage"));
            let table = Supertable::create(
                options_one_col_sq16_metric(FLAT_FIXTURE_DIM, metric).with_storage(metric_storage),
            )
            .expect("create non-cosine table");
            let reader = table.reader().expect("reader");
            match block_on(assemble_flat_sections(reader.manifest(), "emb", &None)).expect("ok") {
                IndexOutcome::Unavailable(IndexUnavailable::MetricUnsupported {
                    column,
                    metric: named,
                }) => {
                    assert_eq!(column, "emb");
                    assert_eq!(named, metric);
                }
                other => panic!(
                    "the flat arm must decline {metric:?} as MetricUnsupported, got {}",
                    describe(other)
                ),
            }
            match block_on(assemble_hnsw_sections(reader.manifest(), "emb", &None)).expect("ok") {
                IndexOutcome::Unavailable(IndexUnavailable::CodecUnsupported { column, codec }) => {
                    assert_eq!(column, "emb");
                    assert_eq!(codec, RerankCodec::Sq16.name());
                }
                other => panic!(
                    "the hnsw arm must decline the fixed-grid codec under {metric:?} as \
                     CodecUnsupported, got {}",
                    describe(other)
                ),
            }
        }

        // An Sq16 table with nothing drained into it yet.
        let empty_dir = TempDir::new().expect("tempdir");
        let empty_storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(empty_dir.path()).expect("storage"));
        let empty =
            Supertable::create(options_one_col_sq16(FLAT_FIXTURE_DIM).with_storage(empty_storage))
                .expect("create empty table");
        let empty_reader = empty.reader().expect("reader");
        match block_on(assemble_flat_sections(
            empty_reader.manifest(),
            "emb",
            &None,
        ))
        .expect("ok")
        {
            IndexOutcome::Unavailable(IndexUnavailable::NoRows { column }) => {
                assert_eq!(column, "emb");
            }
            other => panic!("expected NoRows, got {}", describe(other)),
        }
    }

    /// The fetch width both resident arms use. Identity at the shipped
    /// `drain_replica_target_factor: 1.0`; the widened case is what a
    /// replicating table needs so `top_k_ascending`'s id-collapse cannot
    /// return fewer than `k` distinct rows.
    ///
    /// The factor is process-global config, so the widened behaviour is not
    /// reachable from a test — same seam as `search_mode`. What is pinned here
    /// is that the width is a shared function of `k` rather than two arms each
    /// deciding for themselves, which is how the flat arm came to use a bare
    /// `k` while the graph arm widened.
    #[test]
    fn replica_fetch_width_is_identity_at_the_shipped_factor() {
        for k in [1usize, 10, 100] {
            assert_eq!(super::replica_fetch_width(k), k);
        }
    }

    /// Render a build outcome for a failure message.
    fn describe<T>(outcome: IndexOutcome<T>) -> String {
        match outcome {
            IndexOutcome::Ready(_) => "Ready".to_string(),
            IndexOutcome::Unavailable(reason) => reason.to_string(),
        }
    }

    /// Publish a flat index for the hidden table's current generation and
    /// stamp it, exactly as the drain's membership commit does — the blob
    /// through the resident envelope, the ref onto the manifest.
    fn publish_flat_index(hidden: &Arc<Supertable>) {
        let reader = hidden.reader().expect("hidden reader");
        let manifest = reader.manifest();
        let bundle = expect_ready(
            block_on(assemble_flat_sections(manifest, "emb", &None)).expect("assemble ok"),
            "a drained Sq16 corpus",
        );
        let storage = manifest
            .options
            .storage
            .clone()
            .expect("the fixture attaches storage");
        let high_water = manifest
            .get_all_superfiles()
            .iter()
            .map(|e| e.id_max)
            .max()
            .unwrap_or(0);
        let blob = encode_resident_envelope(0, high_water, &[], Some((PayloadKind::Flat, &bundle)));
        let reference =
            block_on(write_resident_index_blob(storage.as_ref(), blob)).expect("publish the blob");
        let stamped = manifest.with_slow_vector_state_graphs(Some(reference));
        drop(reader);
        hidden.inner().manifest.store(Arc::new(stamped));
    }

    /// The serve arm answers from the hydrated plane, on the ivf arm's score
    /// scale, and every refusal to serve names itself.
    ///
    /// The score scale matters because the two arms merge on raw score: the
    /// scan ranks on `-dot` internally, and leaking that would rank a drained
    /// non-match above an exact match and surface a negative public distance.
    #[test]
    fn flat_search_serves_the_resident_plane_and_names_its_declines() {
        let (st, _dir, query) = drained_flat_fixture();
        let hidden = hidden_index_of(&st);

        // Nothing published yet: both arms say so rather than erroring.
        let bare = hidden.reader().expect("hidden reader");
        assert!(
            matches!(
                block_on(bare.flat_search("emb", &query, 5)).expect("flat search"),
                IndexOutcome::Unavailable(IndexUnavailable::NotHydrated)
            ),
            "an unpublished generation must decline as NotHydrated"
        );
        assert!(
            matches!(
                block_on(bare.hnsw_search("emb", &query, 5, None)).expect("hnsw search"),
                IndexOutcome::Unavailable(IndexUnavailable::NotHydrated)
            ),
            "the graph arm must decline an unpublished generation the same way"
        );
        drop(bare);

        publish_flat_index(&hidden);
        let served = hidden.reader().expect("hidden reader after publish");
        let hits = expect_ready(
            block_on(served.flat_search("emb", &query, 5)).expect("flat search"),
            "the published flat index",
        );
        assert_eq!(hits.len(), 5, "an exhaustive scan fills k");
        assert_eq!(
            hits[0].stable_id,
            Some(ivf_top_id(&st, &query)),
            "the served flat hit must be the row the ivf arm ranks first"
        );
        assert!(
            hits[0].score >= 0.0,
            "cosine distance is non-negative; a negative score means the scan's \
             internal -dot leaked into the public scale: {}",
            hits[0].score
        );
        assert!(
            hits[0].score < 0.05,
            "a row queried with its own vector is distance ~0, got {}",
            hits[0].score
        );
        assert!(
            hits.windows(2).all(|w| w[0].score <= w[1].score),
            "hits must be ascending by distance"
        );

        assert!(
            matches!(
                block_on(served.flat_search("emb", &query, 0)).expect("k=0"),
                IndexOutcome::Ready(ref hits) if hits.is_empty()
            ),
            "k=0 is an empty answer, not a decline"
        );
        // A same-dim sibling column must not be answered from this column's
        // rows: a dim match alone is not identity.
        match block_on(served.flat_search("sibling", &query, 5)).expect("column mismatch") {
            IndexOutcome::Unavailable(IndexUnavailable::ColumnMismatch { queried, index }) => {
                assert_eq!(queried, "sibling");
                assert_eq!(index, "emb");
            }
            other => panic!("expected ColumnMismatch, got {}", describe(other)),
        }
        match block_on(served.flat_search("emb", &query[..FLAT_FIXTURE_DIM - 1], 5))
            .expect("dim mismatch")
        {
            IndexOutcome::Unavailable(IndexUnavailable::DimMismatch { queried, index }) => {
                assert_eq!(queried, FLAT_FIXTURE_DIM - 1);
                assert_eq!(index, FLAT_FIXTURE_DIM);
            }
            other => panic!("expected DimMismatch, got {}", describe(other)),
        }
        // The mirror of `flat_search_declines_a_generation_that_published_a
        // _graph`: neither arm may answer from the other's index.
        match block_on(served.hnsw_search("emb", &query, 5, None)).expect("hnsw search") {
            IndexOutcome::Unavailable(IndexUnavailable::WrongKind { wanted }) => {
                assert_eq!(wanted, "hnsw");
            }
            other => panic!("expected WrongKind, got {}", describe(other)),
        }
    }

    /// Dimension for the graph fixtures — the shape the other graph-assembly
    /// tests in this module already register at.
    const GRAPH_FIXTURE_DIM: usize = 16;
    /// Rows for the graph fixtures.
    const GRAPH_FIXTURE_ROWS: usize = 256;

    /// A drained Sq16 table with a GRAPH published and stamped, plus a query
    /// on one of its planted directions.
    ///
    /// One-hot rows here, unlike the flat fixtures: this corpus only has to
    /// assemble into a registered graph, which it does at this shape (the
    /// other graph tests in this module rely on the same), and the assertions
    /// are about which arm answers rather than about recall.
    fn drained_graph_fixture() -> (Supertable, TempDir, Arc<Supertable>, Vec<f32>) {
        let schema = schema_with_vector(GRAPH_FIXTURE_DIM);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(options_one_col_sq16(GRAPH_FIXTURE_DIM).with_storage(storage))
            .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(
            0,
            GRAPH_FIXTURE_ROWS,
            GRAPH_FIXTURE_DIM,
            schema,
        ))
        .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = hidden_index_of(&st);
        let reader = hidden.reader().expect("hidden reader");
        let manifest = reader.manifest();
        let graph = expect_ready(
            block_on(assemble_hnsw_sections(manifest, "emb", &None)).expect("assemble ok"),
            "a drained Sq16 corpus",
        );
        let storage = manifest.options.storage.clone().expect("storage");
        let blob = encode_resident_envelope(0, 0, &[], Some((PayloadKind::Graph, &graph)));
        let reference =
            block_on(write_resident_index_blob(storage.as_ref(), blob)).expect("publish");
        let stamped = manifest.with_slow_vector_state_graphs(Some(reference));
        drop(reader);
        hidden.inner().manifest.store(Arc::new(stamped));

        let mut query = vec![0.0f32; GRAPH_FIXTURE_DIM];
        query[0] = 1.0;
        (st, dir, hidden, query)
    }

    /// A generation that published a GRAPH is a different index, not a broken
    /// one: the flat arm declines and the query serves ivf. Without the
    /// envelope's kind tag this is where a reader would try to slice a graph
    /// bundle as a nibble plane.
    #[test]
    fn flat_search_declines_a_generation_that_published_a_graph() {
        let (_st, _dir, hidden, query) = drained_graph_fixture();
        let served = hidden.reader().expect("hidden reader after publish");
        let resident = block_on(served.resident_vector_index()).expect("the ref must hydrate");
        assert!(
            resident
                .data
                .as_ref()
                .and_then(ResidentIndexKind::graph)
                .is_some(),
            "the fixture must publish a decodable graph for the flat arm to decline"
        );
        assert!(
            resident
                .data
                .as_ref()
                .and_then(ResidentIndexKind::flat)
                .is_none(),
            "one generation carries one index, not both"
        );
        match block_on(served.flat_search("emb", &query, 5)).expect("flat search") {
            IndexOutcome::Unavailable(IndexUnavailable::WrongKind { wanted }) => {
                assert_eq!(wanted, "flat");
            }
            other => panic!("expected WrongKind, got {}", describe(other)),
        }
    }

    /// The graph arm serves its own generation, and every refusal names
    /// itself — the same contract the flat arm holds to.
    ///
    /// The three that used to share one `return` are the point: a wrong
    /// column, a wrong dimensionality and an empty index call for different
    /// reactions (fix the query, fix the config, wait for a drain), and one
    /// message covering all three left an operator guessing which it was.
    #[test]
    fn hnsw_search_serves_the_graph_and_names_its_declines() {
        let (_st, _dir, hidden, query) = drained_graph_fixture();
        let served = hidden.reader().expect("hidden reader after publish");

        let hits = expect_ready(
            block_on(served.hnsw_search("emb", &query, 5, None)).expect("hnsw search"),
            "the published graph",
        );
        assert!(!hits.is_empty(), "the graph must answer its own generation");
        assert!(
            hits[0].score >= 0.0,
            "cosine distance is non-negative; a negative score means the walk's \
             internal -dot leaked into the public scale: {}",
            hits[0].score
        );
        assert!(
            hits.windows(2).all(|w| w[0].score <= w[1].score),
            "hits must be ascending by distance"
        );

        assert!(
            matches!(
                block_on(served.hnsw_search("emb", &query, 0, None)).expect("k=0"),
                IndexOutcome::Ready(ref hits) if hits.is_empty()
            ),
            "k=0 is an empty answer, not a decline"
        );
        match block_on(served.hnsw_search("sibling", &query, 5, None)).expect("column mismatch") {
            IndexOutcome::Unavailable(IndexUnavailable::ColumnMismatch { queried, index }) => {
                assert_eq!(queried, "sibling");
                assert_eq!(index, "emb");
            }
            other => panic!("expected ColumnMismatch, got {}", describe(other)),
        }
        match block_on(served.hnsw_search("emb", &query[..GRAPH_FIXTURE_DIM - 1], 5, None))
            .expect("dim mismatch")
        {
            IndexOutcome::Unavailable(IndexUnavailable::DimMismatch { queried, index }) => {
                assert_eq!(queried, GRAPH_FIXTURE_DIM - 1);
                assert_eq!(index, GRAPH_FIXTURE_DIM);
            }
            other => panic!("expected DimMismatch, got {}", describe(other)),
        }
    }

    /// Every decline reason renders, and `or_warn` is the one place a decline
    /// turns into a fallback.
    ///
    /// A reason that formatted as a bare discriminant would leave an operator
    /// with "serving ivf" and no way to tell a too-large corpus from a
    /// misconfigured column, so each message names the value that decided it.
    #[test]
    fn every_index_decline_reason_renders_its_cause() {
        let reasons = [
            (
                IndexUnavailable::NoSuchColumn {
                    queried: "emb".into(),
                    declared: vec!["other".into()],
                },
                vec!["emb", "other"],
            ),
            (
                IndexUnavailable::CodecUnsupported {
                    column: "emb".into(),
                    codec: "fp32",
                },
                vec!["emb", "fp32"],
            ),
            (
                IndexUnavailable::NoRows {
                    column: "emb".into(),
                },
                vec!["emb"],
            ),
            (
                IndexUnavailable::OverDocCeiling {
                    rows: 2_000_000,
                    ceiling: 1_000_000,
                    knob: "vector.flat_max_docs",
                },
                vec!["2000000", "1000000", "vector.flat_max_docs"],
            ),
            (
                IndexUnavailable::BelowRegisterFloor {
                    recall: 0.9371,
                    floor: 0.98,
                },
                vec!["0.9371", "0.9800"],
            ),
            (
                IndexUnavailable::PlaneRowMismatch {
                    doc_ids: 9,
                    decoded: 8,
                },
                vec!["9", "8"],
            ),
            (IndexUnavailable::NotHydrated, vec!["resident"]),
            (IndexUnavailable::WrongKind { wanted: "flat" }, vec!["flat"]),
            (
                IndexUnavailable::ColumnMismatch {
                    queried: "emb".into(),
                    index: "other".into(),
                },
                vec!["emb", "other"],
            ),
            (
                IndexUnavailable::DimMismatch {
                    queried: 16,
                    index: 32,
                },
                vec!["16", "32"],
            ),
            (IndexUnavailable::IndexEmpty, vec!["no rows"]),
            (
                IndexUnavailable::NotPureAppend {
                    prior: 10,
                    delta: 3,
                    current: 14,
                },
                vec!["10", "3", "14"],
            ),
            (IndexUnavailable::NoNewRows, vec!["high water"]),
            (
                IndexUnavailable::PlaneNotResident { codec: "sq4" },
                vec!["sq4"],
            ),
        ];
        for (reason, wanted) in reasons {
            let rendered = reason.to_string();
            for needle in wanted {
                assert!(
                    rendered.contains(needle),
                    "a decline must name what decided it — `{needle}` missing from `{rendered}`"
                );
            }
            // The two shapes the engine actually declines in: a build (bytes)
            // and a serve (hits).
            assert!(
                IndexOutcome::<Vec<u8>>::Unavailable(reason)
                    .or_warn("test")
                    .is_none(),
                "a decline yields no value"
            );
        }
        let hits: Vec<SuperfileHit> = Vec::new();
        assert!(
            IndexOutcome::Ready(hits).or_warn("test").is_some(),
            "a ready outcome yields its value"
        );
        assert!(
            IndexOutcome::<Vec<SuperfileHit>>::Unavailable(IndexUnavailable::NotHydrated)
                .or_warn("test")
                .is_none()
        );
    }

    /// Pre-drain filtered, row-returning vector search across several user
    /// superfiles: exercises the token candidate-bitmap fan-out over the
    /// survivors and the stable-id resolution for row projection — the
    /// user-table filtered path (post-drain search fans out on the hidden
    /// index instead).
    #[test]
    fn filtered_vector_search_row_return_fans_out_over_user_superfiles() {
        use crate::superfile::fts::reader::BoolMode;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let opts = options_one_superfile_per_commit(dim);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        // Three commits → three user superfiles the filter must fan out across.
        for start in [0u64, 16, 32] {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(start, 16, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
        }

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let batches = st
            .reader()
            .expect("reader")
            .vector_search(
                "emb",
                &q,
                10,
                VectorSearchOptions::new(),
                Some(VectorFilter {
                    column: "title",
                    query: "doc",
                    mode: BoolMode::Or,
                }),
                Some(&["_id", "score"]),
            )
            .expect("filtered row search");
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert!(
            rows >= 1,
            "filtered fan-out must resolve rows across user superfiles"
        );
    }

    /// Filtered vector search driven by a lowered [`CandidatePlan`] — the
    /// boolean-plan fan-out (`candidate_bitmaps_from_plan`). The plan resolves
    /// the title predicate to per-superfile candidate bitmaps, then vector
    /// ranking runs over the survivors. The superfiles searched are those the
    /// `WHERE` may match in: an `IN` under an `AND` keeps only the superfile
    /// holding one of its values.
    #[test]
    fn vector_hits_filtered_by_plan_returns_matching_docs() {
        use std::collections::HashSet;

        use datafusion::prelude::{col, lit};

        use crate::{
            superfile::vector::rerank_codec::RerankCodec,
            supertable::query::candidate::{CandidatePlan, RangeColumns},
        };

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let opts = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        // Two superfiles: titles `doc 0` to `doc 15`, then `doc 0` to `doc 2` again.
        for (start, n) in [(0, 16), (16, 3)] {
            let mut w = st.writer().expect("writer");
            w.append(&build_vector_batch(start, n, dim, schema.clone()))
                .expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");

        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let fts_cols: HashSet<&str> = HashSet::from(["title"]);
        // A title one row holds whole: the superfile's statistics keep it, and its words admit it.
        let filters = [col("title").eq(lit("doc 7"))];
        let plan = CandidatePlan::from_filters(
            &filters,
            &fts_cols,
            &RangeColumns::new(),
            &|col| manifest.try_fts_tokenizer_for(col),
            &|col| manifest.field_id(col),
        );

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        // The superfiles the `WHERE` may match in, chosen in one pass over the scan's leaves and
        // the plan's term blooms together, then the search over them.
        let search = |filters: &[Expr], plan: &CandidatePlan| {
            with_op_stats(|| {
                block_on(async {
                    let superfiles = reader.superfiles_a_where_may_match(filters, plan).await?;
                    reader
                        .vector_hits_filtered_by_plan(
                            "emb",
                            &q,
                            10,
                            VectorSearchOptions::new(),
                            &superfiles,
                            plan,
                        )
                        .await
                })
            })
        };
        let (hits, stats) = search(&filters, &plan);
        assert!(
            !hits.expect("plan-filtered vector search").is_empty(),
            "the title-token plan must admit docs for vector ranking"
        );
        assert_eq!(
            (stats.superfiles_considered, stats.presence_pruning_survived),
            (2, 1),
            "one pass, keeping the one superfile holding `doc 7`"
        );

        // An `IN` under an `AND`: the plan alone, with an `OR` inside, ruled out no superfile.
        let filters = [col("title")
            .in_list(vec![lit("doc 3"), lit("doc 5")], false)
            .and(col("title").like(lit("doc%")))];
        let plan = CandidatePlan::from_filters(
            &filters,
            &fts_cols,
            &RangeColumns::new(),
            &|col| manifest.try_fts_tokenizer_for(col),
            &|col| manifest.field_id(col),
        );
        let (hits, stats) = search(&filters, &plan);
        assert!(!hits.expect("IN-filtered vector search").is_empty());
        assert_eq!(
            (stats.superfiles_considered, stats.presence_pruning_survived),
            (2, 1),
            "only the first superfile holds `doc 3` or `doc 5`"
        );
    }

    /// Post-drain filtered search must fan out on the hidden index (same as
    /// the bench), not the user table. Predicate still resolves on user FTS.
    #[test]
    fn filtered_vector_search_post_drain_uses_hidden_index() {
        use crate::superfile::vector::rerank_codec::RerankCodec;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let opts = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let opts = opts.with_storage(storage);
        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 32, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain");

        let reader = st.reader().expect("reader");
        let user_uris: HashSet<_> = reader.manifest().superfiles.iter().map(|e| e.uri).collect();
        let hidden = reader
            .vector_index_table()
            .expect("hidden index must exist");
        let hidden_uris: HashSet<_> = hidden
            .reader()
            .expect("reader")
            .manifest()
            .superfiles
            .iter()
            .map(|e| e.uri)
            .collect();
        assert!(
            !hidden_uris.is_empty(),
            "drain must publish at least one hidden superfile"
        );

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits = reader
            .vector_hits(
                "emb",
                &q,
                5,
                VectorSearchOptions::new(),
                Some(VectorFilter {
                    column: "title",
                    query: "doc",
                    mode: crate::superfile::fts::reader::BoolMode::Or,
                }),
            )
            .expect("filtered vector_hits");
        assert!(!hits.is_empty(), "filtered search must return hits");
        for hit in &hits {
            assert!(
                hidden_uris.contains(&hit.superfile),
                "post-drain filtered hits must come from hidden superfiles, got {:?} \
                 (user={user_uris:?}, hidden={hidden_uris:?})",
                hit.superfile
            );
            assert!(
                !user_uris.contains(&hit.superfile),
                "post-drain filtered hits must not come from user superfiles"
            );
        }

        let mapping_error =
            block_on(reader.prepare_vector_stable_allow_async(Arc::new(vec![i128::MAX])))
                .err()
                .expect("unknown drained id must fail hidden mapping");
        assert!(
            mapping_error
                .to_string()
                .contains("did not map to any hidden superfile"),
            "unexpected mapping error: {mapping_error}"
        );
    }

    /// A post-drain vector search resolves hidden hits back to user `_id`s and
    /// subtracts tombstones: after deleting a doc that the query would return,
    /// it must drop out of the result set. Exercises the hidden-hit id
    /// resolution and tombstone-subtraction paths on the plain (unfiltered)
    /// query.
    #[test]
    fn vector_search_post_drain_excludes_deleted() {
        use datafusion::prelude::{col, lit};

        use crate::superfile::vector::rerank_codec::RerankCodec;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let opts = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 32, dim, schema.clone()))
            .expect("append");
        w.commit().expect("commit");
        drop(w); // release the writer so the later delete can acquire one
        st.drain_vectors_to_cells_sync().expect("drain");

        // Query the one-hot e_0; doc 0 is an exact match, so it is returned.
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits_before = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 32, VectorSearchOptions::new(), None)
            .expect("pre-delete search");
        assert!(!hits_before.is_empty(), "docs retrievable pre-delete");

        // Delete that exact match; the query must subtract its tombstone.
        let stats = st.delete(col("title").eq(lit("doc 0"))).expect("delete");
        assert_eq!(stats.n_tombstoned(), 1, "exactly one row tombstoned");

        let hits_after = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 32, VectorSearchOptions::new(), None)
            .expect("post-delete search");
        assert_eq!(
            hits_after.len(),
            hits_before.len() - 1,
            "the deleted doc must drop out of the results"
        );
    }

    /// Rows in the delete-refill fixture: one superfile, drained to the hidden
    /// index, every row one-hot so the query's nearest rows are known.
    const REFILL_ROWS: usize = 64;

    /// The `k` the delete-refill test asks for.
    const REFILL_K: usize = 10;

    /// Rows the delete-refill test deletes first: enough that most of the
    /// first round's hits are deleted and the search has to refill, while
    /// more than [`REFILL_K`] rows stay live.
    const REFILL_FIRST_DELETES: usize = 40;

    /// Live rows left after the second delete, fewer than [`REFILL_K`], so
    /// the refill runs to its cap of `k` plus the deleted count.
    const REFILL_LAST_LIVE: usize = 4;

    /// When deleted rows crowd a vector search's top `k`, the search refills
    /// with more hits until `k` live rows stand or it has asked for `k` plus
    /// every deleted row. Sized from the live rate, a refill reaches that cap
    /// in one round here, and must still end: with enough live rows it returns
    /// `k` of them, and with too few it returns every live row.
    #[test]
    fn a_refill_past_deletes_returns_k_live_rows_or_every_live_row() {
        let dim = 16;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(options_one_superfile_per_commit(dim).with_storage(storage))
            .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, REFILL_ROWS, dim, schema))
            .expect("append");
        w.commit().expect("commit");
        drop(w); // release the writer so the deletes can take one
        st.drain_vectors_to_cells_sync().expect("drain");

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let search = |k: usize| {
            st.reader()
                .expect("reader")
                .vector_hits("emb", &q, k, VectorSearchOptions::new(), None)
                .expect("search")
        };
        let ids = |hits: &[SuperfileHit]| -> HashSet<i128> {
            hits.iter()
                .map(|hit| hit.stable_id.expect("stable _id"))
                .collect()
        };
        assert_eq!(search(REFILL_ROWS).len(), REFILL_ROWS, "every row found");
        let delete_rows = |rows: Range<usize>| {
            let titles = rows.map(|i| lit(format!("doc {i}"))).collect();
            st.delete(col("title").in_list(titles, false))
                .expect("delete")
        };

        let stats = delete_rows(0..REFILL_FIRST_DELETES);
        assert_eq!(stats.n_tombstoned(), REFILL_FIRST_DELETES);
        let every_live = search(REFILL_ROWS);
        let live = ids(&every_live);
        assert_eq!(live.len(), REFILL_ROWS - REFILL_FIRST_DELETES);
        REFILL_REQUESTS.with_borrow_mut(mem::take);
        let top_k = search(REFILL_K);
        // Sized from the live rate, one refill asks for the cap of `k` plus every
        // deleted row; doubling from `k` takes two (20, then 40).
        assert_eq!(
            REFILL_REQUESTS.with_borrow_mut(mem::take),
            [REFILL_K + REFILL_FIRST_DELETES],
            "the refill was not sized from the live rate"
        );
        assert_eq!(top_k.len(), REFILL_K, "k live rows exist, so k come back");
        assert!(
            ids(&top_k).is_subset(&live),
            "a deleted row came back from the refill"
        );
        // One live row is the query's exact match; the others tie far away.
        let nearest_live = every_live[0].stable_id.expect("stable _id");
        assert!(
            ids(&top_k).contains(&nearest_live),
            "the refill missed the nearest live row"
        );

        let stats = delete_rows(REFILL_FIRST_DELETES..REFILL_ROWS - REFILL_LAST_LIVE);
        assert_eq!(
            stats.n_tombstoned(),
            REFILL_ROWS - REFILL_LAST_LIVE - REFILL_FIRST_DELETES
        );
        REFILL_REQUESTS.with_borrow_mut(mem::take);
        let top_k = search(REFILL_K);
        assert_eq!(
            REFILL_REQUESTS.with_borrow_mut(mem::take),
            [REFILL_K + REFILL_ROWS - REFILL_LAST_LIVE],
            "the refill was not sized from the live rate"
        );
        assert_eq!(
            top_k.len(),
            REFILL_LAST_LIVE,
            "fewer than k live rows, so every one comes back"
        );
        assert_eq!(ids(&top_k), ids(&search(REFILL_ROWS)));
    }

    /// Commit writes user superfiles in the cell-packed (MultiCellIvf) layout,
    /// and boundary replicas are vector-only stubs: every ingested row is a
    /// Parquet primary exactly once, so the total Parquet row count across the
    /// user superfiles equals the number of ingested rows — no duplicate SQL
    /// rows even when boundary replication adds neighbor-cell postings.
    #[test]
    fn commit_user_superfiles_cell_packed_no_duplicate_parquet_rows() {
        use crate::superfile::vector::layout::VectorLayout;

        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        let n = 200usize;
        w.append(&build_vector_batch(0, n, dim, schema))
            .expect("append");
        w.commit().expect("commit");

        let r = st.reader().expect("reader");
        let manifest = r.manifest();
        assert!(
            !manifest.superfiles.is_empty(),
            "commit must publish user superfiles"
        );
        let mut total_primary_rows = 0u64;
        for entry in manifest.superfiles.iter() {
            assert_eq!(
                entry.vector_layout,
                VectorLayout::MultiCellIvf,
                "commit must write cell-packed MultiCellIvf user superfiles, got {:?}",
                entry.vector_layout
            );
            total_primary_rows += entry.n_docs;
        }
        assert_eq!(
            total_primary_rows, n as u64,
            "each ingested row is a Parquet primary exactly once; boundary stubs \
             must not add Parquet rows (got {total_primary_rows}, expected {n})"
        );
    }

    /// A search over cell-packed user superfiles returns distinct rows and
    /// resolves their scalar columns, even though a row's vector can be found
    /// via both its primary cell and a boundary stub in a neighbor cell: the
    /// stub carries the primary's real `_id`, so dedup collapses the pair and
    /// scalar resolve maps back to the one row that owns the Parquet data.
    #[test]
    fn vector_search_dedups_and_resolves_with_stub_boundaries() {
        use arrow_array::Decimal128Array;

        use crate::superfile::vector::rerank_codec::RerankCodec;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let opts = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(opts.with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        let n = 200usize;
        w.append(&build_vector_batch(0, n, dim, schema))
            .expect("append");
        w.commit().expect("commit");

        let r = st.reader().expect("reader");
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let k = 20usize;
        let batches = r
            .vector_search(
                "emb",
                &q,
                k,
                VectorSearchOptions::new().with_nprobe(4),
                None,
                Some(&["_id", "title"]),
            )
            .expect("vector_search");

        let mut seen: HashSet<i128> = HashSet::new();
        let mut total = 0usize;
        for b in &batches {
            let ids = b
                .column(0)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .expect("_id column is Decimal128");
            let titles = b
                .column(1)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("title column is LargeString");
            assert_eq!(titles.len(), ids.len());
            for i in 0..ids.len() {
                total += 1;
                assert!(!titles.value(i).is_empty());
                assert!(
                    seen.insert(ids.value(i)),
                    "duplicate _id {} in results — a boundary stub was not deduped \
                     against its primary",
                    ids.value(i)
                );
            }
        }
        assert_eq!(total, k, "search must return k distinct rows, got {total}");
    }

    /// The inline stable-id region on cell-packed USER superfiles must answer
    /// parquet-local lookups with exactly the `_id` column's values — the
    /// contract `stable_ids_for_tagged_hits` (FTS/SQL post-top-k id stamping)
    /// relies on. Boundary stubs add neighbor-cell postings; if a shard's
    /// per-cell doc counts or region layout counted those stubs, the
    /// `file_local_to_cell` prefix sums would silently pair hits with the
    /// wrong rows' ids.
    #[test]
    fn user_multicell_inline_ids_match_parquet_id_column() {
        use arrow_array::Decimal128Array;

        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(
            options_one_superfile_per_commit(dim).with_storage(Arc::clone(&storage)),
        )
        .expect("create");
        let mut w = st.writer().expect("writer");
        let n = 200usize;
        w.append(&build_vector_batch(0, n, dim, schema))
            .expect("append");
        w.commit().expect("commit");

        let r = st.reader().expect("reader");
        let manifest = r.manifest();
        let mut checked_files = 0usize;
        for entry in manifest.superfiles.iter() {
            let reader = manifest.options.committed_superfile_reader(entry);
            let vec_reader = reader.vec().expect("vector reader");
            let locals: Vec<u32> = (0..entry.n_docs as u32).collect();
            // Ground truth: the parquet `_id` column at those rows.
            let batch = reader
                .take_by_local_doc_ids(&locals, &[reader.id_column()])
                .expect("take _id column");
            let truth = batch
                .column(0)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .expect("_id is Decimal128");
            let Some(inline) = vec_reader.inline_stable_ids_for_locals(&locals) else {
                panic!(
                    "inline stable-id lookup unavailable on user superfile {:?} \
                     (layout {:?}): stable_ids_for_tagged_hits would silently fall \
                     back to the _id page read",
                    entry.uri, entry.vector_layout
                );
            };
            for (i, &local) in locals.iter().enumerate() {
                assert_eq!(
                    inline[i],
                    truth.value(i),
                    "inline stable-id for parquet-local {local} in {:?} diverges \
                     from the _id column",
                    entry.uri
                );
            }
            checked_files += 1;
        }
        assert!(checked_files > 0, "commit published no user superfiles");
    }

    #[test]
    fn global_union_includes_undrained_user_delta() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(
            options_one_superfile_per_commit(dim).with_storage(Arc::clone(&storage)),
        )
        .expect("create");

        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_vector_batch(0, 8, dim, Arc::clone(&schema)))
            .expect("append base");
        writer.commit().expect("commit base");
        drop(writer);
        st.drain_vectors_to_cells_sync().expect("drain base");

        let mut writer = st.writer().expect("writer delta");
        writer
            .append(&build_vector_batch(15, 1, dim, schema))
            .expect("append delta");
        writer.commit().expect("commit delta");
        drop(writer);

        let reader = st.reader().expect("reader");
        let hidden = reader.vector_index_table().expect("hidden index");
        let drained = hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_drained_ranges();
        let undrained: Vec<_> = reader
            .manifest()
            .superfiles
            .iter()
            .filter(|entry| !drained.contains(entry.birth_version))
            .collect();
        assert_eq!(undrained.len(), 1);

        let mut query = vec![0.0f32; dim];
        query[15] = 1.0;
        let hits = reader
            .vector_hits("emb", &query, 1, VectorSearchOptions::new(), None)
            .expect("global union search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].superfile, undrained[0].uri);
    }

    /// A handle opened before a drain serves rows that drain moved into the
    /// hidden index from the hidden index, not by scanning them as user
    /// deltas against its old drained watermark.
    #[test]
    fn a_long_lived_handle_sees_a_later_drain() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(
            options_one_superfile_per_commit(dim).with_storage(Arc::clone(&storage)),
        )
        .expect("create");
        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_vector_batch(0, 8, dim, Arc::clone(&schema)))
            .expect("append base");
        writer.commit().expect("commit base");
        drop(writer);
        st.drain_vectors_to_cells_sync().expect("drain base");

        let query_handle = Supertable::open(
            options_one_superfile_per_commit(dim)
                .with_storage(Arc::clone(&storage))
                .with_read_consistency(Consistency::Strong),
        )
        .expect("open query handle");
        query_handle
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index after the base drain");

        let mut writer = st.writer().expect("writer delta");
        writer
            .append(&build_vector_batch(15, 1, dim, schema))
            .expect("append delta");
        writer.commit().expect("commit delta");
        drop(writer);
        st.drain_vectors_to_cells_sync().expect("drain delta");

        query_handle.ensure_fresh().expect("refresh user view");
        let mut query = vec![0.0f32; dim];
        query[15] = 1.0;
        let reader = query_handle.reader().expect("reader");
        let user_uris: Vec<_> = reader
            .manifest()
            .superfiles
            .iter()
            .map(|entry| entry.uri)
            .collect();
        let hits = reader
            .vector_hits("emb", &query, 1, VectorSearchOptions::new(), None)
            .expect("search");
        assert_eq!(hits.len(), 1);
        assert!(
            !user_uris.contains(&hits[0].superfile),
            "the drained row was served from the user table: {:?}",
            hits[0].superfile
        );
    }

    /// Regression for the pre-drain hnsw collapse (recall 0.240): with
    /// `search_mode` defaulting to hnsw, a PRE-DRAIN table has no hidden index
    /// and no persisted graph, so the query must serve via ivf and return the
    /// exact match — not take the graph path and collapse onto `_id = 0`.
    /// Guards both the `hidden_vector_index` gate and the removed lazy build.
    #[test]
    fn pre_drain_hnsw_default_serves_correct_rows_via_ivf() {
        let dim = 16usize;
        let schema = schema_with_vector(dim);
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let st = Supertable::create(options_one_superfile_per_commit(dim).with_storage(storage))
            .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, dim, dim, schema))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        // No drain: pre-drain query for the one-hot row at dim 3.
        let mut q = vec![0.0f32; dim];
        q[3] = 1.0;
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 1, VectorSearchOptions::new(), None)
            .expect("pre-drain search");
        assert_eq!(
            hits.len(),
            1,
            "pre-drain query must serve via ivf (no graph pre-drain)"
        );
        assert!(
            hits[0].score < 1e-3,
            "top hit must be the exact one-hot match (distance ~0), not a collapse: {}",
            hits[0].score
        );
    }
}
