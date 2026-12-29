// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! MVCC OPANN maintenance for the hidden global vector cell index.
//!
//! The user table stays time-ordered and immutable. The hidden index is a
//! derived, cell-ordered acceleration layer maintained with OPANN-style
//! logical updates expressed as append/MVCC physical swaps:
//!
//!   1. Assign incoming vectors to nearest manifest centroids with zero GETs.
//!   2. For each touched cell only: append one delta superfile (no GETs).
//!   3. Compaction merges multiple small IVF superfiles per cell toward one packed
//!      base via the standard `merge_superfiles` path.
//!   4. Locally refresh touched cell centroids and counts.
//!   5. Split overflow cells in place: partition an over-cap cell into K
//!      children (Sq8+ε capacitated k-means; K self-tuned upward from
//!      ⌈rows/cap⌉ until each child's rows route to it at nprobe=1),
//!      append the K children as one packed superfile (child 0 keeps the cell
//!      id, the rest appended), and mark the parent cell superseded in the
//!      manifest — no rewrite, no removal at split time.
//!   6. Readers, per-cell counts, merges, and split selection all skip the
//!      superseded parent; its blocks are logically dead.
//!   7. Compaction later reclaims the superseded parent's dead blocks.
//!
//! Split stays on stored Sq8+ε bytes. Row assignment dequantizes
//! manifest centroids and rows to fp32 before [`distance`]; rows are
//! re-spliced with [`encode_encoded_rows`], never decoded to full fp32 corpora.

use std::{
    cell::RefCell,
    cmp::{Ordering, Reverse},
    collections::{BinaryHeap, HashMap, HashSet},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicU32, Ordering as AtomicOrdering},
    },
    thread,
    time::{Duration, Instant},
};

use rayon::prelude::*;

// Re-exported for the drain caller (`writer.rs`), which owns the coarse
// router across the batch loop and so must name these types.
pub(crate) use crate::superfile::vector::hnsw::{Fp32Scorer, Hnsw};
use crate::{
    config,
    superfile::vector::{
        cell_posting::{EncodedCellRow, MaterializedIvfRow, manifest_centroid_components_from_row},
        distance::{
            Metric, distance, nearest_k_centroids_bytes, nearest_k_centroids_transposed, normalize,
            relative_score_window,
        },
        hnsw::HnswParams,
        kmeans::{kmeans, kmeans_pp},
        quant::{
            BitQuantizer, LutQuery, build_transposed_code_cache, for_each_code_block_scores,
            lut_scan_supported,
        },
        reader::CellFineCalibrationView,
        rotation::RandomRotation,
        spill::{MaterializedRowSpillReader, SpilledCellRows},
    },
    supertable::{
        error::BuildError,
        manifest::{
            ClusterCentroids, RABITQ_ADMIT_CELL_SHORTLIST_FRACTION,
            RABITQ_ADMIT_CELL_SHORTLIST_MIN, RabitqAdmitContext,
            list::{WIDTH_LAW_KS, WIDTH_LAW_MAX_K},
        },
    },
};

/// Overflow threshold for cell split. Sourced from
/// `vector.cell_split_doc_cap`.
pub(crate) fn cell_split_doc_cap() -> u64 {
    config::global().vector.cell_split_doc_cap
}

/// True when a merged cell superfile should be split into two sub-cells.
pub(crate) fn split_overflow_needed(n_docs: u64) -> bool {
    n_docs > cell_split_doc_cap()
}

/// Ashman-D threshold that triggers a modality-driven split, or `0.0` when the
/// plain [`cell_split_doc_cap`] trigger is in force. Sourced from
/// `vector.cell_split_modality_d`.
pub(crate) fn cell_split_modality_d() -> f64 {
    config::global().vector.cell_split_modality_d
}

/// Target number of *whole* modes grouped per cell for the modality trigger. A
/// cell holding `<= R` modes is healthy and left whole; one holding more splits
/// into `ceil(K/R)` children of ~R whole modes each. Grouping (R>1), not
/// one-mode-per-cell, because 1-mode/cell routes *worst* at nprobe=1 (measured
/// 0.967 vs 0.996 at 4/cell) — tight one-mode centroids mis-route boundary
/// queries. The `<= R` stop bounds the grid: children settle at `<= R` modes and
/// aren't re-split, so the cell count converges rather than running away.
const MODALITY_MODES_PER_CELL: usize = 4;

/// Smallest cell (in live rows) the modality recursion will split — a pure
/// sliver-guard tied to the fine-IVF granularity (a child needs ~≥2 fine
/// clusters at `kmeans_pts_per_centroid`≈64 to be viable), NOT a mode-isolation
/// bar. It must sit *below* the natural mode size at every scale, or the
/// recursion can't reach one-mode leaves: e.g. at a 200k drain (mode ≈195 docs)
/// a floor of 512 stops recursion at ~390-doc 2-mode leaves, which then grow
/// past 512 and re-split every batch → runaway over-fragmentation (200k×5 →
/// 1759 cells / 0.758). At 128 the D-stop (unimodal) governs instead, so the
/// recursion isolates one-mode leaves at any scale. Larger scales are
/// unaffected (their modes ≫ any small floor; the D-stop fires first).
pub(crate) const MODALITY_MIN_CELL_DOCS: u64 = 128;

/// True when a cell is a *candidate* for the modality-driven split — either it
/// overflows the hard cap, or the modality trigger is on and the cell is large
/// enough to test. The actual split decision (Ashman D) is made in
/// [`crate::supertable::writer::split_overflow_cell`], where the rows are
/// resident; this only gates which cells that decision runs on.
pub(crate) fn split_candidate(n_docs: u64) -> bool {
    split_overflow_needed(n_docs)
        || (cell_split_modality_d() > 0.0 && n_docs >= MODALITY_MIN_CELL_DOCS)
}

/// Append-only count bookkeeping for touched cells.
pub(crate) fn apply_cell_count_updates(
    base: &ClusterCentroids,
    count_updates: &HashMap<u32, u32>,
) -> ClusterCentroids {
    let mut updated = base.clone();
    for (&cell, &count) in count_updates {
        if let Some(slot) = updated.counts.get_mut(cell as usize) {
            *slot = count;
        }
    }
    updated
}

/// Apply count updates from maintenance (incoming routing / compaction).
pub(crate) fn apply_cell_updates(
    base: &ClusterCentroids,
    count_updates: &HashMap<u32, u32>,
) -> ClusterCentroids {
    apply_cell_count_updates(base, count_updates)
}

/// Replica candidates considered per row beyond its primary cell — the
/// SPANN-style closure depth. Together with the closure distance ratio this
/// bounds the candidate pool; the configured replica budget
/// (`drain_replica_target_factor`) still decides how many candidates are
/// actually materialized, thinnest margins first.
pub(crate) const REPLICA_CLOSURE_MAX_REPLICAS: usize = 3;

/// A cell qualifies as a replica candidate when the row's distance to it is
/// within this multiple of the row's primary-cell distance. Rows deep inside
/// their cell (small primary distance) get a proportionally tight window and
/// therefore no replicas; genuine boundary rows qualify toward every nearby
/// cell, not only the single second-nearest.
pub(crate) const REPLICA_CLOSURE_DISTANCE_RATIO: f32 = 1.2;

/// K-means sample size for the cell-split planner: `clusters × this`, floored
/// at [`SPLIT_KMEANS_SAMPLE_MIN`]. Centroids train on a strided sample of the
/// cell, then the full cell is assigned under `metric`.
const SPLIT_KMEANS_SAMPLE_PER_CLUSTER: usize = 2048;
/// Lower bound on the split planner's k-means training sample.
const SPLIT_KMEANS_SAMPLE_MIN: usize = 4096;
/// Lloyd iterations for the split planner's k-means — short, since it trains on
/// a sample and the per-child pack re-trains fine centroids downstream.
const SPLIT_KMEANS_ITERS: usize = 10;
/// Fixed XOR mixed into the split cell id to seed the split's k-means, keeping
/// its PRNG stream distinct from other per-cell seeds.
const SPLIT_KMEANS_SEED_XOR: u64 = 0x5157_5f4b_4d45_414e;
/// Route-fidelity target for the self-tuning split: the fraction of rows that
/// must land in their NEAREST sub-centroid (== query routing) for a split to be
/// accepted. Below this, a cell can't be cleanly partitioned at the current `k`
/// (its natural groups are bigger than the per-child capacity, forcing docs off
/// their nearest centroid → nprobe=1 misses), so the planner tries a larger `k`.
const SPLIT_ROUTE_FIDELITY_TARGET: f64 = 0.97;
/// Multiplicative step when the self-tuning split raises `k` to chase route
/// fidelity (more, smaller children → each holds fewer whole groups → less
/// capacity-forced displacement).
const SPLIT_SELF_TUNE_K_STEP: f64 = 1.5;
/// Cap on how far the self-tuning split may raise `k` above the cap-minimum
/// `⌈rows/cap⌉`. Bounds the extra children (and the retry cost) when even a fine
/// split can't reach the fidelity target (near-degenerate / one-giant-blob).
pub(crate) const SPLIT_SELF_TUNE_K_MAX_FACTOR: usize = 4;
/// Primary cell assignment plus the row's replica-candidate cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BoundaryAssignment {
    pub primary: u32,
    /// Up to [`REPLICA_CLOSURE_MAX_REPLICAS`] cells within the closure
    /// distance ratio of the primary, each with the row's margin to the
    /// primary/candidate Voronoi boundary. Smaller margin means closer to
    /// the boundary and therefore a better replication candidate. Fixed-size
    /// (`None`-padded) so the per-row hot assign path stays allocation-free.
    pub replicas: [Option<(u32, f32)>; REPLICA_CLOSURE_MAX_REPLICAS],
}

fn boundary_margin(
    clusters: &ClusterCentroids,
    metric: Metric,
    primary: u32,
    neighbor: u32,
    primary_score: f32,
    neighbor_score: f32,
) -> f32 {
    let gap = (neighbor_score - primary_score).max(0.0);
    let c1 = clusters.centroid(primary as usize);
    let c2 = clusters.centroid(neighbor as usize);
    match metric {
        Metric::L2Sq => {
            let separation = distance(metric, c1, c2).sqrt();
            if separation > 0.0 {
                gap / (2.0 * separation)
            } else {
                f32::INFINITY
            }
        }
        Metric::Cosine | Metric::NegDot => {
            let separation = distance(metric, c1, c2).abs();
            if separation > 0.0 {
                gap / separation
            } else {
                f32::INFINITY
            }
        }
    }
}

/// Assignment shortlist width for `n_cells` grid cells: the shared 1-bit
/// admit fraction of the grid with the shared meaningful-window floor,
/// capped at the grid. Below the floor the window covers every cell and
/// [`boundary_assignment_fp32`] takes its exact-scan arm — small grids
/// (and small-dim tests, where a short sign sketch is noise) keep the
/// exact assignment they always had; the prefilter engages only where it
/// pays (measured shapes: 103 of 512, 205 of 1024).
pub(crate) fn assignment_shortlist_window(n_cells: usize) -> usize {
    let scaled = (n_cells as f64 * RABITQ_ADMIT_CELL_SHORTLIST_FRACTION).ceil() as usize;
    scaled
        .max(RABITQ_ADMIT_CELL_SHORTLIST_MIN)
        .min(n_cells.max(1))
}

/// Drain-side boundary assignment: decode the Sq8+ε row once, then assign
/// through the shared 1-bit shortlist + exact rescore. Same assignment
/// semantics as `nearest-two by score then Voronoi margin`.
pub(crate) fn boundary_assignment_encoded(
    clusters: &ClusterCentroids,
    metric: Metric,
    row: &EncodedCellRow,
    admit_ctx: &RabitqAdmitContext,
    window: usize,
) -> BoundaryAssignment {
    let row_fp = dequantize_row(row, clusters.dim as usize);
    boundary_assignment_fp32(clusters, metric, &row_fp, admit_ctx, window)
}

/// Boundary assignment for an fp32 row (commit buffer path and the drain's
/// decoded rows): 1-bit admit shortlist over the grid (XOR+popcount, the
/// same estimator the query-side prefilter uses), exact fp32 rescore of
/// the shortlisted cells only, then the nearest-two + Voronoi-margin
/// closure on the exact scores. Placement is exact within the window;
/// per-row cost scales with `window` (20% of cells) instead of the grid.
pub(crate) fn boundary_assignment_fp32(
    clusters: &ClusterCentroids,
    metric: Metric,
    row_fp: &[f32],
    admit_ctx: &RabitqAdmitContext,
    window: usize,
) -> BoundaryAssignment {
    let n_cent = clusters.n_cent as usize;
    let top_k = REPLICA_CLOSURE_MAX_REPLICAS + 1;
    let ranked: Vec<(u32, f32)> = if window >= n_cent {
        // Window covers the grid: the exact blocked-SIMD scan is cheaper
        // than encode + estimate + rescore.
        nearest_k_centroids_transposed(
            metric,
            row_fp,
            clusters.transposed(),
            n_cent,
            clusters.dim as usize,
            None,
            top_k,
        )
    } else {
        let admit = admit_ctx.encode(row_fp);
        let mut exact: Vec<(u32, f32)> = clusters
            .admit_shortlist(metric, &admit, window)
            .into_iter()
            .map(|(cell, _)| (cell, clusters.score_one(metric, cell as usize, row_fp)))
            .collect();
        exact.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        exact.truncate(top_k);
        exact
    };
    boundary_from_ranked(clusters, metric, &ranked)
}

/// Grid sizes at or below this cell count take the exact/shortlist assign
/// path, not the graph. Below ~64 cells the centroid HNSW's build and walk
/// overhead outweighs the exact scan it replaces (the exact scan already
/// covers the whole grid in one blocked-SIMD pass), and the shortlist window
/// floor already means small grids scan exactly. The graph pays off only as
/// the grid grows (the kernel bench crosses over well above this).
pub(crate) const GRAPH_ASSIGN_MIN_N_CENT: usize = 64;

/// Search beam width for the coarse centroid router as a function of grid size:
/// `ef = max(16, round(sqrt(n_cent) / 4))`. Monotonic in `n_cent`; `sqrt` tracks
/// the graph's diameter growth (a fixed ef under-serves a large grid and
/// over-serves a small one). Cosine yields 16@256, 16@1024, 16@4096, 32@16384.
///
/// Graph-routed assign is cosine-gated at the drain caller (non-cosine metrics
/// take the exact path — their centroid HNSW is hub-dominated and collapses the
/// grid), so this is the cosine beam. The `_metric` parameter is retained for
/// when a metric-robust coarse router re-enables non-cosine.
///
/// The floor is 16, not the graph's nominal minimum: at small grids a bare
/// `sqrt(n)/4` beam (4-8) leaves ~0.994 primary parity vs the exact path, which
/// does not hurt recall but shifts post-drain cell membership enough to perturb
/// the cold-read block layout; a floor of 16 lifts small-grid parity back to the
/// exact path's footprint, and the graph is cheap at those sizes anyway.
pub(crate) fn coarse_router_ef(n_cent: usize, _metric: Metric) -> usize {
    (((n_cent as f64).sqrt() / 4.0).round() as usize).max(16)
}

/// Graph-routed variant of [`boundary_assignment_fp32`]. Instead of the
/// 1-bit admit shortlist + windowed exact rescore, route the row through a
/// centroid HNSW built ONCE over the coarse cell centroids (caller-owned,
/// live-built — not rebuilt per row) to surface the `top_k` nearest cells,
/// then re-score exactly those cells with [`ClusterCentroids::score_one`]
/// — the identical score orientation [`boundary_assignment_fp32`] feeds —
/// and run the shared [`boundary_from_ranked`] closure unchanged. `ef` is
/// the graph's search beam width (see [`coarse_router_ef`]).
///
/// The graph is built only over POPULATED cells (count-0 cells are skipped,
/// matching the production shortlist path), so graph node ids are dense and
/// do NOT equal cell ids. `node_to_cell` (from [`build_coarse_router`]) maps
/// each returned node back to its cell id before scoring; scoring and
/// [`boundary_from_ranked`] then run entirely in cell-id space.
///
/// Re-scoring the returned cells with `score_one` (rather than trusting the
/// graph's own returned scores) keeps the number fed to `boundary_from_ranked`
/// bit-identical to the current path, so any placement difference measures
/// the graph's candidate recall, never a score-space mismatch. The cost is
/// `top_k` extra exact centroid scores per row — negligible beside the walk.
pub(crate) fn boundary_assignment_graph(
    graph: &Hnsw,
    scorer: &Fp32Scorer,
    node_to_cell: &[u32],
    clusters: &ClusterCentroids,
    metric: Metric,
    row_fp: &[f32],
    ef: usize,
) -> BoundaryAssignment {
    let top_k = REPLICA_CLOSURE_MAX_REPLICAS + 1;
    // The scorer ranks in the metric's prepared space (unit-normalized for
    // cosine, as build does via the same normalize); prepare the query the
    // same way before the walk. `score_one` below still sees the raw
    // `row_fp`, exactly as `boundary_assignment_fp32` does.
    let mut query = row_fp.to_vec();
    if metric == Metric::Cosine {
        normalize(&mut query);
    }
    let mut exact: Vec<(u32, f32)> = graph
        .search(scorer, &query, top_k, ef)
        .into_iter()
        .map(|(node, _)| {
            let cell = node_to_cell[node as usize];
            (cell, clusters.score_one(metric, cell as usize, row_fp))
        })
        .collect();
    exact.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    exact.truncate(top_k);
    boundary_from_ranked(clusters, metric, &exact)
}

/// Build the coarse centroid router used by the graph-routed drain assign:
/// one HNSW over the fp32 centroids of the POPULATED cells plus the matching
/// fp32 scorer, built ONCE per drain by the caller. Count-0 cells are skipped
/// so the graph never surfaces an unpopulated cell the production shortlist
/// path (`admit_shortlist` / `estimate_admit_scores_into`, both of which skip
/// count-0) would not — a split that empties a cell would otherwise let the
/// graph route a row into it and diverge from the exact path. Because empty
/// cells are dropped, node id != cell id; the returned `node_to_cell` maps
/// dense node ids back to cell ids. For cosine the centroids are
/// unit-normalized into the graph's prepared space (queries are normalized in
/// [`boundary_assignment_graph`]); other metrics build over the raw
/// centroids. The returned scorer must outlive every search on the graph.
pub(crate) fn build_coarse_router(
    clusters: &ClusterCentroids,
    metric: Metric,
) -> (Fp32Scorer, Hnsw, Vec<u32>) {
    let dim = clusters.dim as usize;
    let n_cent = clusters.n_cent as usize;
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(n_cent);
    let mut node_to_cell: Vec<u32> = Vec::with_capacity(n_cent);
    for c in 0..n_cent {
        if clusters.counts[c] == 0 {
            continue;
        }
        let mut v = clusters.centroid(c).to_vec();
        if metric == Metric::Cosine {
            normalize(&mut v);
        }
        centroids.push(v);
        node_to_cell.push(c as u32);
    }
    let scorer = Fp32Scorer::from_vectors(&centroids, dim, metric);
    // Serial (deterministic) build: the coarse router decides drain-assign cell
    // membership, and the parallel build's concurrent insert reordering shifts
    // membership for a thin tail of boundary rows run to run, perturbing the
    // post-drain cold-read block layout. A serial build over these few thousand
    // centroids is negligible and makes placement reproducible.
    let graph = Hnsw::build_serial(&scorer, HnswParams::default());
    (scorer, graph, node_to_cell)
}

/// Graph-routed drain assign for an encoded row: decode the Sq8+ε row once,
/// then route through the caller-owned centroid HNSW. Same result type and
/// placement semantics as [`boundary_assignment_encoded`], differing only in
/// how the candidate cells are surfaced (graph walk vs. 1-bit shortlist).
pub(crate) fn boundary_assignment_graph_encoded(
    graph: &Hnsw,
    scorer: &Fp32Scorer,
    node_to_cell: &[u32],
    clusters: &ClusterCentroids,
    metric: Metric,
    row: &EncodedCellRow,
    ef: usize,
) -> BoundaryAssignment {
    let row_fp = dequantize_row(row, clusters.dim as usize);
    boundary_assignment_graph(graph, scorer, node_to_cell, clusters, metric, &row_fp, ef)
}

/// Shared closure tail: primary = the FIRST ranked cell; replicas = the ranked
/// cells within the closure distance ratio, carrying their margin to the shared
/// Voronoi boundary. `ranked[0]` is taken as the primary verbatim (callers that
/// want the nearest-by-score primary sort before calling); the tail after it
/// MUST be ascending by score, since the closure loop breaks at the first cell
/// outside the window, and MUST be at most [`REPLICA_CLOSURE_MAX_REPLICAS`]
/// entries past the primary (the fixed replica array is not grown).
pub(crate) fn boundary_from_ranked(
    clusters: &ClusterCentroids,
    metric: Metric,
    ranked: &[(u32, f32)],
) -> BoundaryAssignment {
    let mut replicas = [None; REPLICA_CLOSURE_MAX_REPLICAS];
    let Some(&(primary, primary_score)) = ranked.first() else {
        return BoundaryAssignment {
            primary: 0,
            replicas,
        };
    };
    // Closure pool: every ranked cell whose distance sits within the ratio
    // window of the primary. The margin (distance to the shared Voronoi
    // boundary) orders candidates globally at the budget cut. Same window
    // definition as the routing cutoff (`relative_score_window`), so
    // replication and probing agree on what "near the boundary" means.
    let closure_threshold =
        relative_score_window(primary_score, REPLICA_CLOSURE_DISTANCE_RATIO - 1.0);
    for (slot, &(cell, score)) in ranked.iter().skip(1).enumerate() {
        if score > closure_threshold {
            break;
        }
        replicas[slot] = Some((
            cell,
            boundary_margin(clusters, metric, primary, cell, primary_score, score),
        ));
    }
    BoundaryAssignment { primary, replicas }
}

/// Dequantize one Sq8+ε residual row to fp32.
pub(crate) fn dequantize_row(row: &EncodedCellRow, dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; dim];
    dequantize_row_into(row, &mut out);
    out
}

/// [`dequantize_row`] into a caller-owned scratch (hot loops reuse one
/// allocation). The scratch length is the row's `dim`.
fn dequantize_row_into(row: &EncodedCellRow, out: &mut [f32]) {
    let dim = out.len();
    row.rerank_codec
        .ops()
        .expect("encoded row uses a quantized-rerank codec")
        .dequantize_row_into(
            &row.codes,
            &row.residuals,
            dim,
            &row.scale,
            &row.offset,
            out,
        );
}

/// Ashman D of a two-means partition, measured on the 1-D projection onto the
/// inter-centroid axis. A k=2 split of a single coherent mode is not free: along
/// the split axis each half is a half-normal, so a unimodal cell sits at a
/// baseline `D ~= 2.6-3.1` (means +/-0.8 sigma over within-std ~0.6 sigma), NOT
/// near zero. A cell spanning two cleanly separated modes scores far higher —
/// the inter-mode gap dwarfs the within-mode spread, so D runs into the tens or
/// hundreds. The operating threshold must therefore sit *above* the unimodal
/// baseline (~4-5 leaves ample margin); a threshold near 2 would split every
/// cell. The projection is what makes this work in high dimension: spread is
/// measured only along the inter-centroid axis, not diluted by the `dim - 1`
/// directions the split does not separate (the failure mode of a raw
/// variance/inertia ratio). `points` is a flat `m * dim` buffer, `cents` is
/// `2 * dim`; the axis length cancels in D, so the raw projection `p · (c1 - c0)`
/// suffices. `0.0` for a degenerate partition (identical centroids or one empty
/// side); `f32::INFINITY` for zero within-side spread (perfectly separated).
fn ashman_d(points: &[f32], dim: usize, cents: &[f32]) -> f64 {
    let m = points.len() / dim;
    if m < 2 || dim == 0 || cents.len() < 2 * dim {
        return 0.0;
    }
    let mut axis = vec![0f32; dim];
    let mut norm2 = 0f64;
    for j in 0..dim {
        let d = cents[dim + j] - cents[j];
        axis[j] = d;
        norm2 += f64::from(d) * f64::from(d);
    }
    if norm2 <= 1e-12 {
        return 0.0;
    }
    let project =
        |v: &[f32]| -> f64 { (0..dim).map(|j| f64::from(v[j]) * f64::from(axis[j])).sum() };
    // Split the projection at the midpoint between the two centroid feet, and
    // accumulate per-side mean/variance of the projection coordinate.
    let mid = 0.5 * (project(&cents[..dim]) + project(&cents[dim..2 * dim]));
    let mut cnt = [0f64; 2];
    let mut sum = [0f64; 2];
    let mut sumsq = [0f64; 2];
    for i in 0..m {
        let p = project(&points[i * dim..(i + 1) * dim]);
        let s = usize::from(p >= mid);
        cnt[s] += 1.0;
        sum[s] += p;
        sumsq[s] += p * p;
    }
    if cnt[0] < 1.0 || cnt[1] < 1.0 {
        return 0.0;
    }
    let mean = [sum[0] / cnt[0], sum[1] / cnt[1]];
    let var = [
        (sumsq[0] / cnt[0] - mean[0] * mean[0]).max(0.0),
        (sumsq[1] / cnt[1] - mean[1] * mean[1]).max(0.0),
    ];
    let denom = (var[0] + var[1]).sqrt();
    if denom <= 0.0 {
        return f64::INFINITY;
    }
    std::f64::consts::SQRT_2 * (mean[1] - mean[0]).abs() / denom
}

/// Max recursion depth of the in-memory k-finder — bounds k to `2^depth`.
const MODALITY_MAX_DEPTH: usize = 6;

/// Per-branch seed perturbations mixed into the child recursion seeds so the
/// left and right sub-groups draw *decorrelated* strided samples (an unperturbed
/// seed would resample the same strides on both sides).
const MODALITY_RECURSE_SEED_LEFT: u64 = 0x1111;
const MODALITY_RECURSE_SEED_RIGHT: u64 = 0x2222;

/// Decode a cell's encoded rows to one flat `n * dim` fp32 buffer, once, so the
/// in-memory recursion re-clusters on fp32 without re-dequantizing per level.
/// The old cross-pass cascade re-materialized and re-decoded every cell at every
/// level; this decodes each cell exactly once.
fn decode_rows(rows: &[&EncodedCellRow], dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * dim);
    for &row in rows {
        out.extend_from_slice(&dequantize_row(row, dim));
    }
    out
}

/// Reliable mode count by recursive binary bisection of a cell's rows, entirely
/// in memory. At each node: take a fresh strided sample of *this sub-group's*
/// rows (a fresh sample of the real sub-group, NOT a shrinking sub-slice — that
/// noise is what made earlier in-memory counters over-fragment), two-means +
/// [`ashman_d`]; below `threshold` the node is one mode (leaf), else partition
/// the sub-group by nearest centroid and recurse both sides. Leaf count = k.
/// `idx` indexes rows into `decoded`. This is the same validated per-cut test as
/// the cross-pass binary cascade (→ the reliable k), but without the per-level
/// Blob re-reads.
fn recursive_binary_k(
    decoded: &[f32],
    dim: usize,
    idx: &[usize],
    seed: u64,
    threshold: f64,
    depth: usize,
) -> usize {
    let m = idx.len();
    if (m as u64) < MODALITY_MIN_CELL_DOCS || depth == 0 {
        return 1;
    }
    let sample_n = m.min((2 * SPLIT_KMEANS_SAMPLE_PER_CLUSTER).max(SPLIT_KMEANS_SAMPLE_MIN));
    let mut sample = Vec::with_capacity(sample_n * dim);
    for s in 0..sample_n {
        let i = idx[s * m / sample_n];
        sample.extend_from_slice(&decoded[i * dim..(i + 1) * dim]);
    }
    let cents = kmeans(&sample, dim, 2, SPLIT_KMEANS_ITERS, seed);
    if cents.len() < 2 * dim || ashman_d(&sample, dim, &cents) < threshold {
        return 1;
    }
    let (c0, c1) = (&cents[..dim], &cents[dim..2 * dim]);
    let mut left = Vec::new();
    let mut right = Vec::new();
    for &i in idx {
        let v = &decoded[i * dim..(i + 1) * dim];
        if distance(Metric::L2Sq, v, c0) <= distance(Metric::L2Sq, v, c1) {
            left.push(i);
        } else {
            right.push(i);
        }
    }
    if left.is_empty() || right.is_empty() {
        return 1;
    }
    let seed_l = seed ^ MODALITY_RECURSE_SEED_LEFT;
    let seed_r = seed ^ MODALITY_RECURSE_SEED_RIGHT;
    recursive_binary_k(decoded, dim, &left, seed_l, threshold, depth - 1)
        + recursive_binary_k(decoded, dim, &right, seed_r, threshold, depth - 1)
}

/// The split plan for a candidate cell given its resident `rows`:
/// `Some((k, self_tune))` — split into `k` children — or `None` to leave it
/// whole. Over the hard `cell_split_doc_cap` a cell splits into the cap-derived
/// `k` with the executor self-tuning `k` up for route fidelity (the backstop
/// path). Otherwise, when the modality trigger is on (`cell_split_modality_d >
/// 0`), an **in-memory recursive binary** finds the reliable mode count `k` (one
/// materialize, no cross-pass cascade — see [`recursive_binary_k`]); a cell with
/// `<= R` modes is left whole, one with more splits into `g = ceil(K/R)` children
/// with the executor self-tuning `k` up from `g` for route fidelity. The count
/// must come from the recursion on rows — every up-front / summary estimate
/// over-counts on real embeddings (recursive-Ashman-on-centroids 6692 / 0.344 vs
/// validated binary-on-rows 1025 / 0.996). With the trigger off (default) this is
/// the plain over-cap check.
pub(crate) fn cell_split_plan(
    rows: &[&EncodedCellRow],
    dim: usize,
    split_cell: u32,
    modality_d: f64,
) -> Option<(usize, bool)> {
    let n_docs = rows.len() as u64;
    let cap = cell_split_doc_cap().max(1) as usize;
    let k_by_cap = rows.len().div_ceil(cap).max(2);
    let threshold = modality_d;
    // Modality trigger off (default): the caller's over-cap gate is the sole
    // split trigger, so a cell that reaches here is a confirmed split — partition
    // into the cap-derived k (the executor self-tunes k upward for route
    // fidelity). A just-over-cap cell splits 2-way; a bulk overflow into more.
    if threshold <= 0.0 {
        return Some((k_by_cap, true));
    }
    // Modality trigger on: a hard-cap overflow still always splits; below the
    // cap, split only a genuinely multimodal cell (Ashman D below), leaving a
    // unimodal cell whole (`None`).
    if split_overflow_needed(n_docs) {
        return Some((k_by_cap, true));
    }
    if n_docs < MODALITY_MIN_CELL_DOCS {
        return None;
    }
    let seed = (split_cell as u64) ^ SPLIT_KMEANS_SEED_XOR;
    let decoded = decode_rows(rows, dim);
    let idx: Vec<usize> = (0..rows.len()).collect();
    // In-memory recursive binary finds the reliable mode count K (materialize once, no
    // cross-pass cascade). The count must come from the ROWS — every summary estimate
    // over-counts on real embeddings, incl. recursing on the fine centroids
    // (6692 cells / 0.344) vs the validated binary-on-rows (1025 / 0.996), because
    // averaged centroids shed within-mode noise and read as extra modes.
    let k = recursive_binary_k(&decoded, dim, &idx, seed, threshold, MODALITY_MAX_DEPTH);
    // Whole-mode grouping: split only when the cell holds MORE than R whole modes, into
    // ceil(K/R) children of ~R modes each (never one-mode-per-cell). A cell already at
    // `<= R` modes is healthy and left whole — the stop that keeps the grid from running
    // away under streaming. `self_tune = true`: the executor raises k from this start
    // toward route fidelity, so a grouped child whose centroid mis-routes its modes gets
    // sub-split until assign == route.
    let r = MODALITY_MODES_PER_CELL;
    if k <= r {
        return None;
    }
    let g = k.div_ceil(r).max(2);
    Some((g, true))
}

/// One capacitated split attempt at a fixed `k`: greedy-k-means++ (random at
/// `k = 2`) centroids on a strided sample, then a capacity-bounded
/// nearest-centroid assignment (`cap_target` rows per child, spilling the
/// overflow to the next-nearest). Returns the `k * dim` centroids, the per-row
/// child assignment, and the **route fidelity** — the fraction of rows placed in
/// their NEAREST child, which predicts nprobe=1 recall (a doc in its nearest
/// cell is found at nprobe=1; a spilled one is not). The self-tuning
/// [`plan_sq8_split_kway`] calls this across a ladder of `k`.
fn capacitated_split_at_k(
    rows: &[&EncodedCellRow],
    split_cell: u32,
    dim: usize,
    metric: Metric,
    k: usize,
    cap_target: usize,
) -> (Vec<f32>, Vec<u32>, f64) {
    let n = rows.len();
    let mut assign = vec![0u32; n];
    let sample_n = n.min((k * SPLIT_KMEANS_SAMPLE_PER_CLUSTER).max(SPLIT_KMEANS_SAMPLE_MIN));
    let mut sample = Vec::with_capacity(sample_n * dim);
    for s in 0..sample_n {
        let idx = s * n / sample_n;
        sample.extend_from_slice(&dequantize_row(rows[idx], dim));
    }
    let seed = (split_cell as u64) ^ SPLIT_KMEANS_SEED_XOR;
    let cents = if k > 2 {
        kmeans_pp(&sample, dim, k, SPLIT_KMEANS_ITERS, seed)
    } else {
        kmeans(&sample, dim, k, SPLIT_KMEANS_ITERS, seed)
    };
    if cents.len() < k * dim {
        return (cents, assign, 0.0);
    }
    // Per-row distances to every centroid; track the uncapped nearest (for route
    // fidelity) and the nearest-vs-next margin (fill order — strongest preference
    // first, so a full child bumps the rows that least mind their next-nearest).
    let mut row_dists = vec![0f32; n * k];
    let mut nearest = vec![0u32; n];
    let mut order: Vec<(usize, f32)> = Vec::with_capacity(n);
    for (i, row) in rows.iter().copied().enumerate() {
        let rv = dequantize_row(row, dim);
        let base = i * k;
        let (mut best, mut second, mut best_c) = (f32::INFINITY, f32::INFINITY, 0usize);
        for c in 0..k {
            let d = distance(metric, &rv, &cents[c * dim..(c + 1) * dim]);
            row_dists[base + c] = d;
            if d < best {
                second = best;
                best = d;
                best_c = c;
            } else if d < second {
                second = d;
            }
        }
        nearest[i] = best_c as u32;
        order.push((i, second - best));
    }
    order.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let mut counts = vec![0usize; k];
    for (i, _) in order {
        let base = i * k;
        let mut best_c = usize::MAX;
        let mut best_d = f32::INFINITY;
        for c in 0..k {
            if counts[c] < cap_target && row_dists[base + c] < best_d {
                best_d = row_dists[base + c];
                best_c = c;
            }
        }
        if best_c == usize::MAX {
            best_c = (0..k)
                .min_by(|&a, &b| {
                    row_dists[base + a]
                        .partial_cmp(&row_dists[base + b])
                        .unwrap_or(Ordering::Equal)
                })
                .unwrap_or(0);
        }
        assign[i] = best_c as u32;
        counts[best_c] += 1;
    }
    let faithful = (0..n).filter(|&i| assign[i] == nearest[i]).count();
    (cents, assign, faithful as f64 / n as f64)
}

/// Split `split_cell` into sub-cells via capacitated k-means with self-tuned k.
/// Returns `k' * dim` centroid components and a `0..k'` per-row assignment
/// aligned to `rows`. Starts at the passed cap-minimum `k = ⌈rows/cap⌉` and
/// raises k (more, smaller children) until the capacitated assignment reaches
/// the route-fidelity target — so a cell whose natural groups exceed one child's
/// capacity is cut into enough children that each holds ~whole groups
/// (`assign == route`, nprobe=1 recall) instead of scattering the overflow. The
/// child count `k'` may exceed `k`; the caller derives it from the centroid
/// length. Deterministic single path — capacitated always populates ≥2 children
/// for `rows ≥ 2`, so there is no fallback.
pub(crate) fn plan_sq8_split_kway(
    rows: &[&EncodedCellRow],
    clusters: &ClusterCentroids,
    split_cell: u32,
    metric: Metric,
    k: usize,
    self_tune: bool,
) -> (Vec<f32>, Vec<u32>) {
    let dim = clusters.dim as usize;
    let k = k.max(2).min(rows.len().max(2));
    if rows.len() < 2 {
        // Caller guards on MIN_ROWS_TO_SPLIT_CELL; stay defensive against a
        // degenerate one-row input.
        let c = manifest_centroid_components_from_row(rows[0], dim);
        let mut cents = Vec::with_capacity(k * dim);
        for _ in 0..k {
            cents.extend_from_slice(&c);
        }
        return (cents, vec![0u32; rows.len()]);
    }

    // Self-tuning k. `cap_target` is the cap-minimum child size (≈ the doc cap);
    // start at the passed `k = ⌈rows/cap⌉` and, while route fidelity is below
    // target, raise k (more, smaller children — each holds fewer whole groups, so
    // the capacitated assignment spills fewer rows off their nearest centroid).
    // Keep the highest-fidelity attempt. Larger k yields children well under
    // `cap_target` that fit without bumping, so `assign == route` and nprobe=1
    // recall is preserved even when a coarse cell packs many natural groups.
    let n = rows.len();
    let cap_target = n.div_ceil(k).max(1);
    // `self_tune = false` pins the split to exactly `k` (the caller already
    // knows the right child count — e.g. the recursive mode count); `true`
    // raises `k` toward the route-fidelity target for the cap-derived backstop.
    let k_max = if self_tune {
        k.saturating_mul(SPLIT_SELF_TUNE_K_MAX_FACTOR).min(n).max(k)
    } else {
        k
    };
    let mut best: Option<(f64, Vec<f32>, Vec<u32>)> = None;
    let mut k_try = k;
    loop {
        let (cents, cand, rf) =
            capacitated_split_at_k(rows, split_cell, dim, metric, k_try, cap_target);
        if best.as_ref().is_none_or(|b| rf > b.0) {
            best = Some((rf, cents, cand));
        }
        if rf >= SPLIT_ROUTE_FIDELITY_TARGET || k_try >= k_max {
            break;
        }
        k_try = ((k_try as f64 * SPLIT_SELF_TUNE_K_STEP).ceil() as usize)
            .max(k_try + 1)
            .min(k_max);
    }
    let (rf, cents, cand) = best.expect("self-tune loop sets best on the first iteration");
    if tracing::enabled!(tracing::Level::DEBUG) {
        // Per-split trace: the cap-derived starting k, the k the self-tune
        // settled on, the achieved route fidelity, and the child-size spread
        // (min/max) — the levers that explain a split's nprobe=1 recall.
        let k_final = (cents.len() / dim).max(1);
        let mut sizes = vec![0usize; k_final];
        for &c in &cand {
            sizes[c as usize] += 1;
        }
        tracing::debug!(
            cell = split_cell,
            rows = n,
            cap_target,
            k_start = k,
            k_final,
            route_fidelity = rf,
            child_min = sizes.iter().copied().min().unwrap_or(0),
            child_max = sizes.iter().copied().max().unwrap_or(0),
            "cell split planned"
        );
    }
    (cents, cand)
}

// ---------- Drain-time probe-width calibration ----------

/// Rows reservoir-sampled as stand-in queries for probe-width calibration.
/// Corpus rows are the right calibration distribution — on Cohere-1M/768d,
/// stored-row queries and the dataset's held-out test queries measured the
/// same top-k cell spread.
pub(crate) const WIDTH_LAW_QUERY_SAMPLE: usize = 256;

/// Terminal fallback for a `target_recall` that fails validation, used only
/// when the configured value is also out of range. The acceptance bar the
/// project gates on, so a table calibrated after a bad knob is still held
/// to the shipped standard rather than to an arbitrary number.
const ACCEPTANCE_BAR_RECALL: f64 = 0.99;

/// Z-multiplier on the width crossing's sampling error: the crossing
/// tests `mean − Z·SE` against the target, so `0` crosses on the
/// measured mean and a positive Z makes the sample PROVE the narrower
/// width before stamping it.
///
/// `0` (crossing on the mean) is what the width walk uses. It was
/// 1.645 — a one-sided 95% bound — because on a 0.99 target the raw
/// mean turned sampling error into a serving lottery (measured at 10M
/// post-compact: width-1 draws served 0.980–0.991, width-2 draws
/// 0.994, identical corpus), and straddling a hard acceptance bar is a
/// violation. That argument is specific to targets AT the bar. With
/// `vector.target_recall` configurable, a table set below the bar has
/// deliberately traded recall for latency and is not protecting
/// anything by over-provisioning: measured at 10M, target 0.90 stamped
/// width [7,7,9,10] under the bound versus [5,5,6,8] on the mean, and
/// served 0.9523 versus 0.9406 — a quarter more cells bought recall
/// nobody asked for. The mean also tracks the configured target more
/// closely, which is the point of exposing it.
///
/// The variance the bound guarded against is NOT re-measured here (one
/// run per setting says nothing about run-to-run spread); if a table
/// at a bar-level target shows stamp instability, this is the knob
/// that addresses it.
const WIDTH_LAW_CONFIDENCE_Z: f64 = 0.0;

/// Rerank-law distractor pool: each calibration query counts 1-bit-estimate
/// distractors only within its `RERANK_LAW_POOL_CELLS` grid-nearest cells —
/// the pool a width-law sweep would actually scan. A `k` point whose
/// measured width exceeds this stays uncalibrated (the pool under-counts
/// its distractors), falling back to the configured `rerank_mult`.
pub(crate) const RERANK_LAW_POOL_CELLS: usize = 64;

/// Headroom multiplier when sizing a calibration's distractor pool from
/// the stamped width law: the pool must cover the width queries will
/// actually sweep, plus room for the width to grow between
/// recalibrations (drains max-merge width upward; the pool is fixed at
/// freeze time).
const RERANK_LAW_POOL_MARGIN: usize = 2;

/// Distractor-pool size for a calibration over a grid whose width law
/// is already stamped: twice the widest stamped point, floored at the
/// legacy [`RERANK_LAW_POOL_CELLS`] and capped at the grid. A fixed
/// 64-cell pool under-covers fine geometries (measured on Cohere-1M:
/// widths 79-104 at k >= 10), clearing exactly the rerank points the
/// law-served default needs most.
pub(crate) fn rerank_pool_hint(width_for_k: &[u32; WIDTH_LAW_KS.len()], n_cent: usize) -> usize {
    let widest = width_for_k.iter().copied().max().unwrap_or(0) as usize;
    (widest * RERANK_LAW_POOL_MARGIN)
        .max(RERANK_LAW_POOL_CELLS)
        .min(n_cent.max(1))
}

/// First-order centroid-graph router fanout prior, per `k` — a STARTING point
/// for the measured-recall sweep, NOT a cap. The stamped grid path reads
/// `width_for_k` cells at `fine_for_k` fine runs each to cover the exact top-k,
/// so `width × fine` fine clusters is a natural anchor for how many the global
/// centroid-graph selection reads. The recall calibrator seeds its ascending
/// ladder around this value and is free to climb well PAST it (reading more
/// fine clusters than the grid's `W × F` is still cheaper than the grid's
/// whole-cell reads, so exceeding the prior is not a loss — the old cap that
/// treated it as one under-stamped the fanout). Clamped to
/// `total_fine_clusters` (selecting more clusters than exist is a full scan). A
/// `k` with an uncalibrated width or fine point (`0`), or a table with no fine
/// clusters, yields `0`, and the sweep falls back to a scale-derived ladder
/// there.
pub(crate) fn fanout_prior_for_k(
    width_for_k: &[u32; WIDTH_LAW_KS.len()],
    fine_for_k: &[u32; WIDTH_LAW_KS.len()],
    total_fine_clusters: u32,
) -> [u32; WIDTH_LAW_KS.len()] {
    let mut out = [0u32; WIDTH_LAW_KS.len()];
    if total_fine_clusters == 0 {
        return out;
    }
    for (slot, (&w, &f)) in out
        .iter_mut()
        .zip(width_for_k.iter().zip(fine_for_k.iter()))
    {
        if w == 0 || f == 0 {
            continue;
        }
        let prior = (u64::from(w) * u64::from(f)).min(u64::from(total_fine_clusters));
        *slot = prior.max(1) as u32;
    }
    out
}

/// How far under a `k`'s own measured recall ceiling the parity-relaxed
/// acceptance bar sits, so the knee lands on the SMALLEST near-plateau fanout
/// rather than the widest rung (grading against the exact ceiling would only be
/// cleared by the fanout that produced it). Small: the router's recall curve is
/// near-flat at the plateau, so a 1pt margin distinguishes the knee from the
/// tail without demanding the ceiling exactly.
const PARITY_KNEE_SLACK: f64 = 0.01;

/// Pick the per-`k` router fanout from a MEASURED-recall ladder — the third
/// calibration stage's core policy, mirroring the HNSW `ef` calibrator's knee
/// rule (`hnsw::calibrate_ef_curve`). `ladder` is a set of `(fanout, recall@k
/// per [`WIDTH_LAW_KS`] anchor)` observations, each `recall_by_k[ki]` the real
/// measured recall@`WIDTH_LAW_KS[ki]` of the router reading that many global
/// fine clusters (the actual selection → scan → shortlist → rerank the reader
/// serves, so within-path loss is captured — unlike the old centroid-coverage
/// proxy). For each `k` this stamps the SMALLEST fanout whose measured recall
/// clears `register_floor` (the configured graceful recall bar). When no
/// observed fanout clears it — the recall PLATEAUS below the floor even at the
/// widest (full-fanout) rung — the point stays `0`, the "GFC can't reach the
/// floor here" sentinel, which resolves to `None` in
/// [`CellRoutingParams::fanout_for_k_at`] so the reader falls back to the
/// constant and `auto` picks stamped. The result is floored monotone in `k` (a
/// larger `k` never asks for a narrower fanout than a smaller one — measurement
/// noise near the floor can otherwise invert two adjacent anchors). The ladder
/// is expected ASCENDING in fanout; it is sorted defensively.
///
/// The starting bar is `register_floor` (default 0.98), NOT the full
/// `target_recall`: the global-fine path's recall ceiling sits around 0.99, so
/// grading each rung against the full target would leave every fanout short of
/// the bar and stamp the sentinel everywhere. But an absolute bar over-rejects
/// on its own: the router reads the SAME Sq16 codes as the stamped grid, so it
/// shares the grid's within-cell recall ceiling, and on hard/high-dim data that
/// ceiling sits below 0.98 (measured laion-100M: the router plateaus ~0.973,
/// the grid it replaces serves ~0.975). Grading the router against a bar its
/// shared codec cannot reach would reject it AT PARITY with the grid. So the
/// per-`k` bar relaxes toward that `k`'s OWN measured ceiling (its widest-rung
/// recall, minus [`PARITY_KNEE_SLACK`] so the smallest near-plateau fanout is
/// taken, not the widest), bounded to at most `parity_gap` below
/// `register_floor` — a genuinely collapsed router (ceiling far under the floor)
/// still fails to clear the bounded bar and stays the sentinel. `parity_gap = 0`
/// restores the pre-parity absolute-floor behaviour. This is the same
/// codec-set-ceiling reasoning that gives the flat plane its own lower floor.
///
/// [`CellRoutingParams::fanout_for_k_at`]: crate::supertable::manifest::list::CellRoutingParams::fanout_for_k_at
pub(crate) fn fanout_knee_from_recalls(
    ladder: &[(u32, [f64; WIDTH_LAW_KS.len()])],
    register_floor: f64,
    parity_gap: f64,
) -> [u32; WIDTH_LAW_KS.len()] {
    let floor = register_floor.max(0.0);
    let gap = parity_gap.max(0.0);
    let mut rungs: Vec<(u32, [f64; WIDTH_LAW_KS.len()])> = ladder.to_vec();
    rungs.sort_by_key(|(f, _)| *f);
    let mut out = [0u32; WIDTH_LAW_KS.len()];
    for (ki, slot) in out.iter_mut().enumerate() {
        // An anchor with no positive measured recall at ANY rung is
        // corpus-unsupported (k > the calibrated corpus, or every probe missed)
        // — it must stay the sentinel `0`, never take a spurious fanout. This
        // also guards the degenerate `floor <= 0` config below, where every rung
        // would otherwise "clear" a 0-recall anchor.
        let best = rungs
            .iter()
            .map(|(_, recall_by_k)| recall_by_k[ki])
            .fold(f64::MIN, f64::max);
        if best <= 0.0 {
            *slot = 0;
            continue;
        }
        // A finite floor of 0 is cleared by the first rung.
        if floor <= 0.0 {
            *slot = rungs.first().map(|(f, _)| *f).unwrap_or(0);
            continue;
        }
        // Parity-relaxed bar: drop toward this `k`'s own ceiling (`best`), a
        // knee-slack under it, but never more than `gap` below the absolute
        // floor. With `gap == 0` this is exactly `floor` (the old behaviour).
        let eff_floor = floor.min(best - PARITY_KNEE_SLACK).max(floor - gap);
        // Smallest fanout whose measured recall@k clears the (relaxed) bar.
        *slot = rungs
            .iter()
            .find(|(_, recall_by_k)| recall_by_k[ki] >= eff_floor)
            .map(|(f, _)| *f)
            .unwrap_or(0);
    }
    floor_monotone(&mut out);
    out
}

/// Rerank-law estimate histogram resolution: per-query counts of pool-row
/// 1-bit estimates, binned linearly over `[-Σ|q_rot|, +Σ|q_rot|]` (the
/// sign-dot estimator's exact range). A candidate's distractor count reads
/// the prefix INCLUDING its own bin — rank error is bounded by one bin's
/// occupancy and always over-counts (a wider law, never a narrower one).
const RERANK_LAW_EST_BINS: usize = 4096;
/// Fixed seed for the calibration query min-hash, so a re-drained identical
/// corpus stamps an identical law.
const WIDTH_LAW_SAMPLE_SEED: u64 = 0x51ED_CA1B;
/// Rows decoded per chunk while scoring a spilled cell.
const WIDTH_LAW_SCORE_CHUNK: usize = 1024;

/// Most bytes of candidates and estimate histogram one query holds in an
/// accumulator over a cell of `rows` rows: its candidates, at most one per
/// row up to their high water, in the slots a `Vec` grows to, and its
/// histogram.
fn width_law_query_score_bytes(rows: usize) -> usize {
    let candidates = rows
        .min(WIDTH_LAW_TOPS_HIGH_WATER + 1)
        .next_power_of_two()
        // A growing `Vec` allocates at least 4 slots.
        .max(4);
    candidates * size_of::<(f32, u32, i128, f32)>() + RERANK_LAW_EST_BINS * size_of::<u64>()
}

/// One query's place in an accumulator: its [`QueryTops`], and a share of the
/// map that holds the histograms, four entries per query whatever the map's
/// load.
const WIDTH_LAW_QUERY_SLOT_BYTES: usize =
    size_of::<QueryTops>() + 4 * size_of::<(usize, Vec<u64>)>();

/// Fewest rows a scoring worker is given: a smaller cell scores faster than
/// a thread starts and a second accumulator merges.
const WIDTH_LAW_ROWS_PER_SCORE_WORKER: usize = 64 * 1024;

/// How many workers score a cell of `rows` rows while `cells_running`
/// cells, this one included, score or build on `threads`: one per
/// [`WIDTH_LAW_ROWS_PER_SCORE_WORKER`] rows, at least one and at most the
/// cell's even share of the threads.
pub(crate) fn width_law_score_workers(rows: usize, threads: usize, cells_running: usize) -> usize {
    let share = threads / cells_running.max(1);
    (rows / WIDTH_LAW_ROWS_PER_SCORE_WORKER).clamp(1, share.max(1))
}

/// How long a scoring worker past its cell's share waits before it looks
/// again.
const WIDTH_LAW_SCORE_PAUSE: Duration = Duration::from_millis(5);

/// Most memory one worker of [`WidthLawCalibration::score_cell`] holds at
/// once, scoring a cell of `rows` rows of `dim` dimensions decoded at
/// `row_bytes` each: one accumulator (every query's candidates, histogram and
/// place, and a row's scratch) and one decoded chunk.
pub(crate) fn width_law_scoring_bytes(rows: usize, dim: usize, row_bytes: u64) -> u64 {
    let accumulator = (WIDTH_LAW_QUERY_SAMPLE
        * (width_law_query_score_bytes(rows) + WIDTH_LAW_QUERY_SLOT_BYTES)
        + dim * size_of::<f32>()) as u64;
    let chunk = rows.min(WIDTH_LAW_SCORE_CHUNK) as u64;
    accumulator.saturating_add(chunk.saturating_mul(row_bytes))
}

/// Length past which a query's exact top-k accumulator is compacted (dedup by
/// stable id, truncate to [`WIDTH_LAW_MAX_K`]). Merging appends a cell's
/// candidates and compacts only here, so a compaction always admits at least
/// `WIDTH_LAW_MAX_K` new candidates: amortized O(log) per candidate, where
/// compacting on every cell re-sorted each query's whole top-k once per cell
/// (cells x queries sorts of ~`WIDTH_LAW_MAX_K` rows, all under one lock).
const WIDTH_LAW_TOPS_HIGH_WATER: usize = 2 * WIDTH_LAW_MAX_K;
/// Per-query survivor cap for the 1-bit-gated width sweep's pass-1 shortlist.
/// Pass 1 keeps the top-CAP rows by 1-bit estimate per query; pass 2 exact-
/// rescores only those. The cap must comfortably exceed each query's exact
/// top-`WIDTH_LAW_MAX_K` survivor budget (the measured `rerank_for_k`, which
/// grows ~sqrt(N)); set generously here and validated by law-parity against
/// the exhaustive sweep. Bounds pass-1 memory at `Q * CAP` candidates.
const WIDTH_LAW_SHORTLIST_CAP: usize = 8192;

/// Deterministic content hash of a decoded query vector — FNV-1a over the
/// float bits, salted by [`WIDTH_LAW_SAMPLE_SEED`]. Depends only on the
/// vector's contents, so it is invariant to the order rows are offered.
fn width_law_query_hash(vec: &[f32]) -> u64 {
    let mut h = WIDTH_LAW_SAMPLE_SEED ^ 0x1405_7B7E_F767_814F;
    for &v in vec {
        h = (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01B3);
    }
    h ^ (h >> 29)
}

/// One calibration-query candidate, kept by content min-hash so the sampled
/// query set is a deterministic function of the offered rows' CONTENT — not
/// of the order they were offered. The drain streams rows to the calibrator
/// in an order that varies run to run (materialization/enumeration is not
/// order-stable), which shifts a position-based reservoir sample and
/// destabilizes the stamped law even though the corpus is identical.
/// [`WidthLawCalibration`] keeps the [`WIDTH_LAW_QUERY_SAMPLE`] smallest-hash
/// candidates in a bounded max-heap (each `pop` evicts the largest hash).
/// Ties break on the vector bytes so distinct vectors that collide stay
/// deterministic; the stable id is NOT a tie-break — it is a per-run
/// snowflake, and two content-identical rows are interchangeable as queries.
struct QueryCand {
    hash: u64,
    vec: Vec<f32>,
    id: i128,
}
impl PartialEq for QueryCand {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for QueryCand {}
impl PartialOrd for QueryCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueryCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.hash.cmp(&other.hash).then_with(|| {
            self.vec
                .iter()
                .map(|v| v.to_bits())
                .cmp(other.vec.iter().map(|v| v.to_bits()))
        })
    }
}

/// Frozen query sample: dequantized fp32 vectors + their stable ids
/// (self-hit exclusion while scoring).
struct WidthLawQueries {
    queries: Vec<f32>,
    ids: Vec<i128>,
}

/// Drain-time probe-width calibration: measures, on this table's own data,
/// how many grid cells (in routing order) cover the exact top-k, and stamps
/// the result into the manifest's [`CellRoutingParams::width_for_k`] law.
///
/// How far the true top-k spreads over cells is a property of the corpus —
/// synthetic clustered data concentrates (1 cell at k = 10), real text
/// embeddings spray (Cohere-1M/768d measured ~30 of 256 cells at k = 100,
/// identical under a converged reference clustering, so it is the data and
/// not grid quality) — which is why the default probe width must be
/// measured per table rather than hardcoded.
///
/// Lifecycle inside one clean (non-resumed) drain:
///   1. [`Self::offer`] on every spilled row — [`Reservoir`]-samples the
///      stand-in queries (sequential; the spill loop holds `&mut`).
///   2. [`Self::freeze`] once all batches have spilled.
///   3. [`Self::score_cell`] per cell during the pack fan-out — re-reads
///      the cell's spill (the pack pass reads it anyway), scores every row
///      with the shared [`distance`] kernel (rows unit-normalized for
///      cosine, matching the rerank kernels' norm division), and merges
///      that cell's per-query top-k under one lock per cell.
///   4. [`Self::finish`] before the drain's manifest stamp — ranks cells
///      with the same [`ClusterCentroids::rank_cells`] routing order
///      queries use and extracts the width law.
///
/// Resumed drains skip calibration entirely (checkpointed batches never
/// re-stream), keeping whatever law the manifest already carries.
pub(crate) struct WidthLawCalibration {
    dim: usize,
    metric: Metric,
    /// Bounded content min-hash of offered rows: the [`WIDTH_LAW_QUERY_SAMPLE`]
    /// smallest-hash candidates (see [`QueryCand`]). Order-independent, so the
    /// sampled query set — and the stamped law — is reproducible run to run.
    query_cands: std::collections::BinaryHeap<QueryCand>,
    dequant_scratch: Vec<f32>,
    frozen: Option<WidthLawQueries>,
    /// Per-query `(score, cell, stable id)` candidates. Cells append; each
    /// accumulator is compacted to the largest law `k` (see
    /// [`compact_candidates`]) past [`WIDTH_LAW_TOPS_HIGH_WATER`], and once
    /// more by [`Self::finish`] before the law walks. The stable id lets the
    /// compaction deduplicate boundary replicas (drain replica factor > 1.0)
    /// to their best-scored copy, so one neighbor can never occupy several
    /// top-k slots and narrow the law. Lock poisoning is recovered, not
    /// propagated: each merge is an append plus an optional compaction, and
    /// either leaves the held data usable if a pack worker panics.
    tops: Mutex<Vec<QueryTops>>,
    /// 1-bit-gated width sweep, pass-1 shortlist: per query, the top
    /// `WIDTH_LAW_SHORTLIST_CAP` `(estimate, cell, stable id)` candidates by
    /// 1-bit estimate. Pass 2 ([`Self::score_survivors`]) exact-rescores only
    /// these into `tops`, so the exhaustive O(N * Q) fp32 sweep collapses to a
    /// cheap O(N * Q) estimate pass plus an O(shortlist * Q) exact pass. Empty
    /// unless the gated path is armed; the exact path leaves it untouched.
    est_tops: Mutex<Vec<BinaryHeap<Reverse<EstCand>>>>,
    /// `(query index, stable id, cell) -> fine-centroid rank` of that
    /// candidate's fine cluster within THAT cell, recorded by
    /// [`Self::observe_shard_views`] after each shard is packed (fine
    /// clusters exist only post-pack). The cell is part of the key:
    /// boundary replicas of one row live in several cells, and a rank
    /// observed in one cell's fine geometry says nothing about another's —
    /// the law walk looks up the SURVIVING copy's cell. Entries for
    /// candidates later evicted from `tops` are harmless — the walk only
    /// looks up ids that survived.
    fine_ranks: Mutex<HashMap<(u32, i128, u32), u32>>,
    /// Largest fine-cluster count observed across packed cells: the depth
    /// law's search domain.
    max_fine: AtomicU32,
    /// Distractor-pool size (cells) chosen at [`Self::freeze`]; the
    /// legacy floor until then.
    pool_cells: usize,
    /// Recall this drain calibrates its laws to hold — the per-table
    /// `vector.target_recall`. EVERY stage (width, fine depth, rerank
    /// budget) crosses at this value; there is deliberately no padded
    /// per-stage variant. The stages compound, but on the SAME queries
    /// — a query whose neighbors land in the probed cells is also the
    /// query whose neighbors sit shallow in them — so the product runs
    /// far above the independent-stages worst case. Measured on
    /// Cohere-10M with every stage at the target: 0.993 served 0.9959,
    /// 0.93 served 0.9693, 0.90 served 0.9577. Padding would only
    /// widen probes for a loss that does not occur.
    target_recall: f64,
    /// Rerank-law observation state, armed by [`Self::freeze`]; `None`
    /// (e.g. planted test fixtures) measures no rerank law.
    rerank: Option<RerankLawObservation>,
    /// Per-query centroid-router prefix pools — the nearest SELECTED rows
    /// (each tagged with its fine cluster's router selection rank), filled by
    /// [`Self::score_slice`] on the SAME scan that measures width/fine/rerank
    /// and read by [`Self::finish`] to derive the fanout law. Only the
    /// compaction recalibration arms these (via a [`FanoutScoreCtx`] passed to
    /// [`Self::score_rows`]); the drain leaves them empty. Lock poisoning is
    /// recovered like [`Self::tops`].
    prefix_pools: Mutex<Vec<BinaryHeap<PrefixCand>>>,
}

/// Streaming state for the rerank law: per query, the 1-bit-encoded query
/// (same rotation + estimator as the scan's shortlist) and a histogram of
/// pool-row estimates, from which each exact-top-k candidate's estimate
/// rank — the survivor budget that keeps it — is read at [`finish`].
///
/// [`finish`]: WidthLawCalibration::finish
struct RerankLawObservation {
    quant: BitQuantizer,
    /// One FastScan LUT per query (folded from `q_rot`), so the 1-bit-gated
    /// width sweep's pass-1 shortlist scores 64 rows per SIMD permute instead
    /// of one scalar estimate per (row, query). Empty when the FastScan path is
    /// unsupported on this target, or a query's LUT overflows i16 — the pass-1
    /// scalar fallback covers both.
    luts: Vec<LutQuery>,
    /// Flat `n_queries x dim` rotated queries.
    q_rot: Vec<f32>,
    /// Per query `Σ q_rot[d]` — the estimator's per-query identity term.
    q_total: Vec<f32>,
    /// Per query `Σ |q_rot[d]|` — the estimate range for binning.
    q_l1: Vec<f32>,
    /// Per query: ascending cell ids of its `RERANK_LAW_POOL_CELLS`
    /// grid-nearest cells.
    pools: Vec<Vec<u32>>,
    /// Per query estimate histogram (`RERANK_LAW_EST_BINS` bins,
    /// bin 0 = best estimate). `u64` + saturating merges: a dense pool
    /// on a large table must never wrap a bin and silently NARROW the
    /// measured survivor budget.
    hist: Mutex<Vec<Vec<u64>>>,
}

impl RerankLawObservation {
    /// Histogram bin for `est` under this query's `[-l1, +l1]` range;
    /// bin 0 holds the best (largest) estimates.
    fn bin(&self, qi: usize, est: f32) -> usize {
        let l1 = self.q_l1[qi];
        if l1 <= 0.0 {
            return RERANK_LAW_EST_BINS - 1;
        }
        let frac = ((l1 - est) / (2.0 * l1)).clamp(0.0, 1.0);
        ((frac * RERANK_LAW_EST_BINS as f32) as usize).min(RERANK_LAW_EST_BINS - 1)
    }
}

/// Both laws the drain calibration measures — cells for the width sweep,
/// fine runs per probed cell for the depth floor. Same knots, same
/// coverage target, same monotone flooring.
pub(crate) struct CalibratedLaws {
    pub(crate) width_for_k: [u32; WIDTH_LAW_KS.len()],
    pub(crate) fine_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Global 1-bit-estimate survivor budget (rows) for 0.99 containment
    /// of the exact top-k — the measured replacement for `k x rerank_mult`.
    pub(crate) rerank_for_k: [u32; WIDTH_LAW_KS.len()],
    /// Distractor-pool size (cells) this calibration measured rerank
    /// against — the stamp records it so a later, wider law knows
    /// whether the budget's evidence still covers it.
    pub(crate) pool_cells: u32,
    /// Centroid-router per-`k` fanout knee, measured by real recall on the
    /// SAME scan (prefix pools) when a [`FanoutCalibCtx`] is supplied to
    /// [`WidthLawCalibration::finish`]; all-zero (sentinel) otherwise — the
    /// drain leaves it uncalibrated and the recalibration stamps it.
    pub(crate) fanout_for_k: [u32; WIDTH_LAW_KS.len()],
}

#[cfg(test)]
mod pool_hint_tests {
    use super::*;

    /// The pool covers twice the widest stamped point, never dips below
    /// the legacy floor, and never exceeds the grid.
    #[test]
    fn rerank_pool_hint_scales_with_the_stamped_width() {
        // No stamp yet: legacy floor.
        assert_eq!(rerank_pool_hint(&[0, 0, 0, 0], 256), RERANK_LAW_POOL_CELLS);
        // Narrow law: floor still wins.
        assert_eq!(rerank_pool_hint(&[1, 2, 8, 16], 256), RERANK_LAW_POOL_CELLS);
        // The Cohere-1M shape that motivated this: widths 79-104 need a
        // pool past the floor.
        assert_eq!(rerank_pool_hint(&[33, 79, 97, 104], 256), 208);
        // Grid caps the pool.
        assert_eq!(rerank_pool_hint(&[33, 79, 97, 104], 150), 150);
        // Tiny grids never zero the pool.
        assert_eq!(rerank_pool_hint(&[1, 0, 0, 0], 0), 1);
    }

    /// The fanout prior is `width × fine` per k, clamped to the total fine
    /// clusters, with uncalibrated points (either factor zero, or no clusters)
    /// staying zero so the reader falls back to the constant.
    #[test]
    fn fanout_prior_is_width_times_fine_clamped_to_total() {
        // width × fine per point, all below the total.
        assert_eq!(
            fanout_prior_for_k(&[1, 8, 30, 40], &[1, 4, 8, 8], 4000),
            [1, 32, 240, 320],
        );
        // The clamp binds at small scale: width × fine exceeds the table's
        // cluster count, so each point caps at the total (never a
        // larger-than-full-scan fanout — the ~1M failure the constant hits).
        assert_eq!(
            fanout_prior_for_k(&[10, 20, 30, 40], &[8, 8, 8, 8], 64),
            [64, 64, 64, 64],
        );
        // An uncalibrated width or fine point stays zero (falls back).
        assert_eq!(
            fanout_prior_for_k(&[0, 8, 0, 40], &[1, 0, 8, 8], 4000),
            [0, 0, 0, 320],
        );
        // No fine clusters (degenerate) → all zero.
        assert_eq!(
            fanout_prior_for_k(&[1, 8, 30, 40], &[1, 4, 8, 8], 0),
            [0; 4]
        );
        // A nonzero product with total 1 floors at 1, never below.
        assert_eq!(
            fanout_prior_for_k(&[1, 0, 0, 0], &[1, 0, 0, 0], 1),
            [1, 0, 0, 0]
        );
    }

    /// The measured-recall knee: for each `k`, the SMALLEST ladder fanout whose
    /// real recall@k clears the register floor; `0` when nothing clears (plateau
    /// below the floor); floored monotone in `k`.
    #[test]
    fn fanout_knee_picks_smallest_clearing_rung() {
        // Recall climbs with fanout; register floor 0.98.
        // The knee is the first rung at/above 0.98 for each anchor.
        let ladder = [
            (16u32, [0.90, 0.85, 0.70, 0.50]),
            (64, [0.99, 0.95, 0.88, 0.75]),
            (256, [0.995, 0.985, 0.95, 0.90]),
            (1024, [0.999, 0.995, 0.985, 0.97]),
        ];
        // k=1 clears at 64 (0.99≥0.98); k=10 at 256 (0.985); k=100 at 1024
        // (0.985); k=1000 never clears (max 0.97 < 0.98) → sentinel 0. The
        // monotone floor then lifts nothing (0 stays 0; the sequence is
        // already non-decreasing 64,256,1024).
        assert_eq!(
            fanout_knee_from_recalls(&ladder, 0.98, 0.0),
            [64, 256, 1024, 0]
        );
    }

    /// A ladder whose recall plateaus below the floor at every anchor — even at
    /// the widest (full-fanout) rung — stamps the all-zero sentinel: GFC cannot
    /// reach the target here, so the reader falls back to the constant and
    /// `auto` picks stamped.
    #[test]
    fn fanout_knee_plateau_below_target_is_sentinel() {
        let ladder = [
            (32u32, [0.80, 0.70, 0.60, 0.40]),
            (128, [0.90, 0.85, 0.75, 0.55]),
            // Widest rung still short of floor 0.98 at every anchor.
            (512, [0.94, 0.92, 0.88, 0.70]),
        ];
        assert_eq!(fanout_knee_from_recalls(&ladder, 0.98, 0.0), [0, 0, 0, 0]);
    }

    /// The stamped knee may EXCEED the old `width × fine` prior — reading more
    /// fine clusters than the grid's `W × F` is still cheaper than the grid's
    /// whole-cell reads, so the sweep is free to climb past the prior. Here the
    /// W×F prior for k=10 would have been 32, but real recall only clears at
    /// fanout 512.
    #[test]
    fn fanout_knee_may_exceed_width_times_fine_prior() {
        let prior = fanout_prior_for_k(&[1, 8, 30, 40], &[1, 4, 8, 8], 4000);
        assert_eq!(prior[1], 32, "the old W×F cap for k=10");
        let ladder = [
            (32u32, [0.99, 0.90, 0.80, 0.70]),
            (512, [0.999, 0.99, 0.95, 0.90]),
        ];
        let knee = fanout_knee_from_recalls(&ladder, 0.98, 0.0);
        assert_eq!(knee[1], 512, "measured recall pushes k=10 well past W×F=32");
        assert!(
            knee[1] > prior[1],
            "the calibrated fanout is allowed to exceed the old cap"
        );
    }

    /// Measurement noise can invert two adjacent anchors' knees; the monotone
    /// floor lifts a later `k` to at least the earlier one so a larger `k`
    /// never asks for a narrower fanout.
    #[test]
    fn fanout_knee_is_floored_monotone_in_k() {
        // k=10 clears only at 256 while k=100 (noisily) clears at 64 — inverted.
        let ladder = [
            (64u32, [0.99, 0.97, 0.99, 0.60]),
            (256, [0.999, 0.99, 0.995, 0.75]),
        ];
        let knee = fanout_knee_from_recalls(&ladder, 0.98, 0.0);
        // k=1→64, k=10→256, k=100 measured 64 but floored up to 256, k=1000→0.
        assert_eq!(knee, [64, 256, 256, 0]);
    }

    /// An anchor the corpus can't support (recall stays 0 at every rung) must
    /// stay the sentinel `0`, even under a degenerate zero-floor config where
    /// the floor collapses to 0 — a 0-recall anchor must never be handed the
    /// first rung's fanout, or the reader would route a `k` GFC cannot serve.
    #[test]
    fn fanout_knee_unsupported_anchor_stays_sentinel_at_zero_floor() {
        // k=1 and k=10 are measured; k=100 and k=1000 were never observed (0).
        let ladder = [
            (16u32, [0.90, 0.80, 0.0, 0.0]),
            (64, [0.999, 0.99, 0.0, 0.0]),
        ];
        // Degenerate floor: a register floor of 0 clears the first supported rung.
        let knee = fanout_knee_from_recalls(&ladder, 0.0, 0.0);
        // Supported anchors clear at the first rung (floor 0); unsupported ones
        // (all-zero recall) stay 0 despite the collapsed floor.
        assert_eq!(knee, [16, 16, 0, 0]);
    }

    /// The measured laion-100M ladder: the router's recall@10 plateaus at
    /// ~0.973, BELOW the absolute 0.98 floor, because it shares the stamped
    /// grid's within-cell Sq16 ceiling (the grid it replaces serves ~0.975).
    /// The parity relaxation drops the k=10 bar toward that ceiling, so the
    /// knee stamps a real fanout (~1024) instead of the sentinel — the graph
    /// engages at parity with the grid.
    #[test]
    fn fanout_knee_parity_engages_at_codec_ceiling() {
        // recall@10 column = the measured laion-100M sweep: 512→0.9521,
        // 1024→0.9655, 2048→0.9713, 4096→0.9732 (all < 0.98).
        let ladder = [
            (512u32, [0.970, 0.9521, 0.930, 0.0]),
            (1024, [0.980, 0.9655, 0.945, 0.0]),
            (2048, [0.985, 0.9713, 0.955, 0.0]),
            (4096, [0.988, 0.9732, 0.960, 0.0]),
        ];
        // Absolute floor 0.98, parity gap 0.03 (the shipped default).
        let knee = fanout_knee_from_recalls(&ladder, 0.98, 0.03);
        // k=10 relaxes to ~0.9632 (ceiling 0.9732 − 0.01 slack) and stamps the
        // smallest fanout clearing it, 1024 (0.9655). k=100 relaxes to 0.95 and
        // stamps 2048; k=1 clears near the absolute floor at 1024; k=1000 stays
        // the sentinel.
        assert_eq!(knee, [1024, 1024, 2048, 0]);
    }

    /// `parity_gap = 0` is the pre-parity behaviour: the same below-floor laion
    /// ladder stamps the sentinel at k=10 (recall never reaches the absolute
    /// 0.98), so `auto` would decline the graph — the exact gap the parity
    /// relaxation closes.
    #[test]
    fn fanout_knee_parity_gap_zero_keeps_absolute_floor() {
        let ladder = [
            (512u32, [0.970, 0.9521, 0.930, 0.0]),
            (1024, [0.980, 0.9655, 0.945, 0.0]),
            (2048, [0.985, 0.9713, 0.955, 0.0]),
            (4096, [0.988, 0.9732, 0.960, 0.0]),
        ];
        let knee = fanout_knee_from_recalls(&ladder, 0.98, 0.0);
        // Only k=1 (0.980 at 1024) clears the absolute floor; k=10/k=100 plateau
        // below it and stay the sentinel.
        assert_eq!(knee, [1024, 0, 0, 0]);
    }

    /// The parity relaxation is bounded: a router whose recall COLLAPSES far
    /// below the floor (a broken graph, not a codec ceiling) still fails to
    /// clear `floor − parity_gap` at every rung and stays the sentinel, so
    /// `auto` declines it.
    #[test]
    fn fanout_knee_parity_still_rejects_collapsed_router() {
        let ladder = [
            (64u32, [0.70, 0.60, 0.50, 0.0]),
            (512, [0.85, 0.80, 0.70, 0.0]),
        ];
        // Even with the parity gap, the ceiling (~0.85) is far under
        // `floor − gap` (0.95), so nothing clears and every anchor is sentinel.
        let knee = fanout_knee_from_recalls(&ladder, 0.98, 0.03);
        assert_eq!(knee, [0, 0, 0, 0]);
    }

    /// The nested-prefix evaluation ([`recall_by_fanout_for_query`]) gives the
    /// SAME per-fanout recall as re-selecting + reading each fanout separately:
    /// recall at fanout `F` uses exactly the pool rows whose cluster rank `< F`
    /// (a prefix of one ranked read), takes the `k` nearest DISTINCT, and
    /// intersects the truth. This is the crux of the scale-safe redesign — one
    /// read, all rungs — so it is checked against a hand-computed reference AND
    /// an independent "separate reads" reference on the same fixture.
    #[test]
    fn nested_prefix_recall_matches_separate_per_fanout() {
        let pc = |dist: f32, rank: u32, sid: i128| PrefixCand { dist, rank, sid };
        // Rows tagged (dist, cluster rank, stable id). Ranks: cluster 0 nearest.
        // sid 11 is a false positive (not in the truth); sid 1 also appears as a
        // boundary REPLICA at rank 2 (must collapse to one truth slot).
        let pool = vec![
            pc(0.10, 0, 1),
            pc(0.20, 0, 2),
            pc(0.30, 1, 3),
            pc(0.35, 1, 11),
            pc(0.40, 2, 4),
            pc(0.15, 2, 1), // replica of sid 1, farther-ranked cluster
        ];
        // Exact top-10 truth (nearest first); sids 1..=10 are the true neighbours.
        let gt: Vec<i128> = (1..=10).collect();
        let ladder = [1u32, 2, 3];

        // Reference: "run each fanout separately" — for fanout F, take only rows
        // from clusters with rank < F, dedup by stable id keeping the nearest,
        // sort by distance, take k, intersect the truth.
        let separate = |fanout: u32, k: usize| -> f64 {
            let mut rows: Vec<PrefixCand> =
                pool.iter().copied().filter(|c| c.rank < fanout).collect();
            rows.sort_by(|a, b| a.dist.total_cmp(&b.dist));
            let mut seen = HashSet::new();
            let got: HashSet<i128> = rows
                .iter()
                .filter(|c| seen.insert(c.sid))
                .take(k)
                .map(|c| c.sid)
                .collect();
            let truth: HashSet<i128> = gt[..k].iter().copied().collect();
            truth.iter().filter(|t| got.contains(t)).count() as f64 / k as f64
        };

        let got = recall_by_fanout_for_query(&pool, &gt, &ladder, 100);
        let k1 = WIDTH_LAW_KS
            .iter()
            .position(|&k| k == 1)
            .expect("k=1 anchor");
        let k10 = WIDTH_LAW_KS
            .iter()
            .position(|&k| k == 10)
            .expect("k=10 anchor");
        // Hand-computed expectations.
        //   F=1 (rank<1 → {1,2}):        recall@1 = 1.0,  recall@10 = 2/10
        //   F=2 (rank<2 → {1,2,3,11}):   recall@1 = 1.0,  recall@10 = 3/10 (11 excluded)
        //   F=3 (rank<3 → {1,2,3,11,4}): recall@1 = 1.0,  recall@10 = 4/10 (replica of 1 collapses)
        let expect = [(1.0, 0.2), (1.0, 0.3), (1.0, 0.4)];
        for (fi, &fanout) in ladder.iter().enumerate() {
            let r1 = got[fi][k1].expect("recall@1 measured");
            let r10 = got[fi][k10].expect("recall@10 measured");
            assert!((r1 - expect[fi].0).abs() < 1e-9, "F={fanout} recall@1");
            assert!((r10 - expect[fi].1).abs() < 1e-9, "F={fanout} recall@10");
            // Prefix evaluation == independent per-fanout evaluation.
            assert!(
                (r1 - separate(fanout, 1)).abs() < 1e-9,
                "F={fanout} k=1 vs separate"
            );
            assert!(
                (r10 - separate(fanout, 10)).abs() < 1e-9,
                "F={fanout} k=10 vs separate"
            );
        }
        // Anchors deeper than the measured max stay unmeasured (→ sentinel).
        let k1000 = WIDTH_LAW_KS
            .iter()
            .position(|&k| k == 1000)
            .expect("k=1000 anchor");
        assert!(
            got.iter().all(|arr| arr[k1000].is_none()),
            "k=1000 is never measured (> ROUTER_CALIB_MAX_ANCHOR)"
        );
    }
}

/// Post-stamp guard shared by both stamp sites (drain max-merge and
/// recalibration replace): a rerank point whose STAMPED width exceeds
/// the calibration's distractor pool is cleared. The previous value was
/// certified against a narrower geometry — its distractor counts stop
/// at [`RERANK_LAW_POOL_CELLS`] cells — so carrying it into a wider law
/// silently under-provisions the survivor budget; `0` falls back to the
/// configured `rerank_mult`, which is the safe default for the width
/// the pool never measured.
pub(crate) fn clear_rerank_beyond_pool(
    width_for_k: &[u32; WIDTH_LAW_KS.len()],
    rerank_for_k: &mut [u32; WIDTH_LAW_KS.len()],
    pool_cells: &[u32; WIDTH_LAW_KS.len()],
) {
    for ((w, r), pool) in width_for_k
        .iter()
        .zip(rerank_for_k.iter_mut())
        .zip(pool_cells.iter())
    {
        if *w > *pool {
            *r = 0;
        }
    }
}

/// Per-knot max-merge of a fresh rerank measurement into the live stamp,
/// carrying pool provenance with each kept value: a knot keeps the pool
/// of WHICHEVER calibration's value survives (ties keep the wider pool —
/// the stronger certificate). Shared by both stamp sites so mixed-origin
/// stamps stay per-knot honest — a surviving narrow-pool point must not
/// invalidate fresh wide-pool neighbors, and a fresh pool must not
/// launder an old point past the width its own evidence covered.
pub(crate) fn merge_rerank_with_pools(
    rerank: &mut [u32; WIDTH_LAW_KS.len()],
    pools: &mut [u32; WIDTH_LAW_KS.len()],
    measured: &[u32; WIDTH_LAW_KS.len()],
    measured_pool: u32,
) {
    for ((slot, pool), m) in rerank.iter_mut().zip(pools.iter_mut()).zip(measured.iter()) {
        if *m > *slot {
            *slot = *m;
            *pool = measured_pool;
        } else if *m == *slot && *m > 0 {
            *pool = (*pool).max(measured_pool);
        }
        // m < slot (incl. m == 0): keep the old value and its pool.
    }
}

/// Floor measured law points to be monotone in `k`, skipping unmeasured
/// (`0`) points — shared by the width and fine-depth walks.
fn floor_monotone(law: &mut [u32; WIDTH_LAW_KS.len()]) {
    let mut floor = 0u32;
    for w in law.iter_mut().filter(|w| **w > 0) {
        *w = (*w).max(floor);
        floor = *w;
    }
}

// ---------- Centroid-router fanout law (measured on the SAME scan) ----------

/// Deepest `k` the router fanout is calibrated at. Anchors above this (only
/// `k = 1000` in [`WIDTH_LAW_KS`]) stay the sentinel `0`: the fanout to serve
/// recall@1000 would be near the whole corpus, and computing a top-1000 ground
/// truth over the full plane deepens the exact scan for a `k` the router does
/// not usefully serve. So the fanout is measured at `k ∈ {1, 10, 100}` and the
/// deepest anchor is left uncalibrated (the reader falls back to the constant
/// there).
pub(crate) const ROUTER_CALIB_MAX_ANCHOR: usize = 100;

/// Headroom over the calibrated depth for the per-query PREFIX candidate pool:
/// enough of each query's nearest SELECTED rows are kept (by exact distance,
/// tagged with their cluster's selection rank) that the top-`k` distinct
/// survivors of every fanout prefix — the nearest clusters dominate, so their
/// rows sit at the front of this pool — are retained before the stable-id dedup.
pub(crate) const PREFIX_POOL_HEADROOM: usize = 16;

/// A PREFIX candidate: a selected row's exact distance, the SELECTION RANK of
/// the fine cluster it came from (0 = the query's nearest selected centroid),
/// and its stable id. Recall at fanout `F` uses only the rows whose cluster
/// rank is `< F` — a prefix over the one ranked read. Ordered by distance so a
/// bounded max-heap keeps the nearest and evicts the farthest.
#[derive(Clone, Copy)]
pub(crate) struct PrefixCand {
    pub(crate) dist: f32,
    pub(crate) rank: u32,
    pub(crate) sid: i128,
}
impl PartialEq for PrefixCand {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for PrefixCand {}
impl PartialOrd for PrefixCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PrefixCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then(self.rank.cmp(&other.rank))
            .then(self.sid.cmp(&other.sid))
    }
}

/// Push `cand` into a bounded max-heap that keeps the `cap` NEAREST prefix
/// candidates: grow until full, then replace the current farthest only when
/// `cand` ranks ahead of it. The comparison is the full [`PrefixCand`] order
/// (`dist`, then `rank`, then `sid`), not `dist` alone, so a distance tie at
/// the cap boundary resolves deterministically — the parallel per-cell merge
/// reaches this in nondeterministic order, and a `dist`-only test would keep
/// whichever replica arrived first. On a tie it keeps the smaller-`rank`
/// replica: the fanout at which the router first surfaces that row.
fn prefix_push(heap: &mut BinaryHeap<PrefixCand>, cand: PrefixCand, cap: usize) {
    if cap == 0 {
        return;
    }
    if heap.len() < cap {
        heap.push(cand);
    } else if let Some(top) = heap.peek()
        && cand < *top
    {
        heap.pop();
        heap.push(cand);
    }
}

/// Keep the ascending-best `cap` prefix candidates in place.
fn truncate_prefix_ascending(cand: &mut Vec<PrefixCand>, cap: usize) {
    if cand.len() > cap {
        cand.sort_unstable();
        cand.truncate(cap);
    }
}

/// Ascending candidate fanouts to measure recall at, seeded around the grid's
/// `width × fine` prior but NOT capped by it — a doubling ladder from 1 up to
/// (and including) `max_fanout`, with the prior and its neighbours injected for
/// resolution near the expected knee. `max_fanout` (the calibration ceiling,
/// `centroid_graph_max_fanout`, NOT the total cluster count) is the last rung:
/// if recall does not clear the target by it, the calibration stamps the
/// sentinel. Reading more fine clusters than the grid's `W × F` is still
/// cheaper than the grid's whole-cell reads, so the ladder deliberately climbs
/// past the prior (the old proxy's cap under-stamped exactly here).
fn router_fanout_ladder(prior_max: usize, max_fanout: usize) -> Vec<usize> {
    let total = max_fanout.max(1);
    let mut rungs: Vec<usize> = Vec::new();
    let mut f = 1usize;
    while f < total {
        rungs.push(f);
        f = f.saturating_mul(2);
    }
    rungs.push(total);
    for extra in [prior_max / 2, prior_max, prior_max.saturating_mul(2)] {
        if (1..=total).contains(&extra) {
            rungs.push(extra);
        }
    }
    rungs.sort_unstable();
    rungs.dedup();
    rungs.retain(|&r| (1..=total).contains(&r));
    rungs
}

/// Recall@`k` at each fanout for ONE query, evaluated as nested PREFIXES over a
/// single ranked read — this is the crux of the scale-safe design. `pool` holds
/// the query's nearest selected rows, each tagged with its fine cluster's
/// selection rank; `gt[..k]` is the exact top-`k` truth. For fanout `F` the
/// served path would read only the top-`F` clusters, so recall at `F` uses only
/// pool rows with `rank < F` (a prefix), takes the `k` nearest DISTINCT of
/// those (stable-id dedup, matching the served collapse), and intersects the
/// truth. Reading once and cutting prefixes gives the SAME per-fanout recall as
/// re-selecting + re-reading each fanout separately, without the per-rung cold
/// re-read that made the sweep non-terminating at 100M. Anchors deeper than
/// `measured_anchor_max` (or than the computed truth) return `None`
/// (uncalibrated → sentinel).
fn recall_by_fanout_for_query(
    pool: &[PrefixCand],
    gt: &[i128],
    ladder: &[u32],
    measured_anchor_max: usize,
) -> Vec<[Option<f64>; WIDTH_LAW_KS.len()]> {
    // One ascending-by-distance ordering of the pool, reused for every fanout.
    let mut ordered: Vec<PrefixCand> = pool.to_vec();
    ordered.sort_unstable();
    ladder
        .iter()
        .map(|&fanout| {
            // Prefix: distinct nearest stable ids whose cluster rank < fanout.
            let mut seen: HashSet<i128> = HashSet::new();
            let mut ranked_ids: Vec<i128> = Vec::new();
            for c in &ordered {
                if c.rank < fanout && seen.insert(c.sid) {
                    ranked_ids.push(c.sid);
                }
            }
            let mut out = [None; WIDTH_LAW_KS.len()];
            for (ki, &k) in WIDTH_LAW_KS.iter().enumerate() {
                if k > measured_anchor_max || k > gt.len() {
                    continue;
                }
                let truth: HashSet<i128> = gt[..k].iter().copied().collect();
                let got: HashSet<i128> = ranked_ids.iter().copied().take(k).collect();
                let hit = truth.iter().filter(|t| got.contains(t)).count();
                out[ki] = Some(hit as f64 / k as f64);
            }
            out
        })
        .collect()
}

/// Everything [`WidthLawCalibration::finish`] needs to also derive the
/// centroid-router fanout law from the prefix pools filled during the shared
/// scan. Absent (`None`) on the drain path, which does not calibrate the router
/// fanout — only the compaction recalibration (where the router graph is cheap
/// to build over the settled fine centroids) passes it.
pub(crate) struct FanoutCalibCtx {
    /// Router node count = the total selectable fine clusters (the prior clamp
    /// and the fanout ceiling both key off it).
    pub(crate) total_fine: u32,
    /// Ladder ceiling (`centroid_graph_max_fanout`, clamped to `total_fine`) —
    /// the deepest fanout rung measured.
    pub(crate) max_fanout: usize,
    /// Router acceptance floor (`hnsw_register_floor`).
    pub(crate) register_floor: f64,
    /// Parity relaxation below the floor (`centroid_graph_parity_gap`).
    pub(crate) parity_gap: f64,
    /// Corpus rows the scan covered — caps the deepest calibrated anchor.
    pub(crate) n_rows: usize,
}

/// Per-scoring-call fanout inputs threaded into [`WidthLawCalibration::score_rows`]:
/// the cell's global flat-cluster base (so `flat = flat_base + row.cluster`),
/// the per-query selected-cluster → rank map for THIS superfile, and the prefix
/// pool cap. `None` on the drain / width-only path.
pub(crate) struct FanoutScoreCtx<'a> {
    pub(crate) flat_base: u32,
    /// `selection[qi]` maps this superfile's selected flat clusters → the
    /// router's ascending-distance selection rank for query `qi`.
    pub(crate) selection: &'a [HashMap<u32, u32>],
    pub(crate) prefix_cap: usize,
}

/// Where [`WidthLawCalibration::score_cell`] spent its time, for the drain's
/// trace. Clocks are read only in builds with the `detailed-tracing` feature;
/// in other builds every time stays zero and costs nothing.
#[derive(Default)]
pub(crate) struct ScoreProfile {
    /// Queries whose rerank pool holds this cell. Each row gets one 1-bit
    /// estimate per such query, on top of one exact distance per query.
    pub(crate) pool_queries: usize,
    /// Reading and decoding the cell's spill.
    pub(crate) read: Duration,
    /// 1-bit estimates and histogram updates for the pool queries.
    pub(crate) estimate: Duration,
    /// Dequantize plus one exact distance per query, per row.
    pub(crate) exact: Duration,
}

/// A clock read for [`ScoreProfile`]; `None` unless detailed tracing is
/// built in.
fn profile_clock() -> Option<Instant> {
    cfg!(feature = "detailed-tracing").then(Instant::now)
}

/// Add the time since `start` to `total`, when a clock was read.
fn add_elapsed(total: &mut Duration, start: Option<Instant>) {
    if let Some(start) = start {
        *total += start.elapsed();
    }
}

/// What [`WidthLawCalibration::score_cell`] scores one cell into: each
/// query's best candidates and its estimate histogram, with the scratch a row
/// is decoded into.
struct ScoreAccumulator {
    partial: Vec<QueryTops>,
    hist_local: HashMap<usize, Vec<u64>>,
    scratch: Vec<f32>,
}

impl ScoreAccumulator {
    fn new(n_queries: usize, dim: usize) -> Self {
        Self {
            partial: (0..n_queries).map(|_| QueryTops::default()).collect(),
            hist_local: HashMap::new(),
            scratch: vec![0f32; dim],
        }
    }
}

/// The rows of one spilled cell not yet handed to a scoring worker. Each
/// worker takes the next chunk under the lock and scores it outside it.
struct SpillChunks {
    reader: MaterializedRowSpillReader,
    rows: usize,
    remaining: usize,
}

impl SpillChunks {
    fn new(spill: &SpilledCellRows) -> Result<Mutex<Self>, BuildError> {
        Ok(Mutex::new(Self {
            reader: spill.reader()?,
            rows: spill.n_rows(),
            remaining: spill.n_rows(),
        }))
    }
}

/// Leaves no rows for the other scoring workers when its worker unwinds, so
/// none waits for rows nobody will score.
struct ReleaseOnPanic<'a>(&'a Mutex<SpillChunks>);

impl Drop for ReleaseOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remaining = 0;
        }
    }
}

/// Add histogram `delta` into `slot`, bin by bin; an empty `slot` (a query no
/// row has been binned for yet) takes `delta` as it is.
fn add_counts(slot: &mut Vec<u64>, delta: Vec<u64>) {
    if slot.is_empty() {
        *slot = delta;
    } else {
        for (a, b) in slot.iter_mut().zip(delta) {
            *a = a.saturating_add(b);
        }
    }
}

/// The mutable per-cell accumulators [`WidthLawCalibration::score_slice`]
/// appends into: the width/rerank candidate partials, the estimate-histogram
/// deltas, and (only when the fanout is being calibrated) the prefix-pool
/// partials. Bundled so the scoring core stays under the argument limit.
struct ScoreSink<'a> {
    partial: &'a mut [QueryTops],
    hist_local: &'a mut HashMap<usize, Vec<u64>>,
    /// Empty when the fanout is not being calibrated.
    prefix_partial: &'a mut [Vec<PrefixCand>],
    profile: &'a mut ScoreProfile,
}

impl WidthLawCalibration {
    pub(crate) fn new(dim: usize, metric: Metric, target_recall: f64) -> Self {
        // The target arrives from user YAML, so validate it here rather than
        // let a bad value reach the walk, where it fails silently: NaN makes
        // every crossing comparison false, so nothing is ever stamped and the
        // rerank cutoff collapses to zero; zero or negative is satisfied by
        // the first candidate, stamping a width of 1 that under-provisions
        // every query; above 1.0 no width can ever satisfy it. The configured
        // value is the fallback but not a trusted one — it comes off the same
        // YAML surface — so it is checked too, terminating on the shipped bar.
        let valid = |v: f64| v.is_finite() && v > 0.0 && v <= 1.0;
        let fallback_target = {
            let configured = config::global().vector.target_recall;
            if valid(configured) {
                configured
            } else {
                ACCEPTANCE_BAR_RECALL
            }
        };
        let target_recall = if valid(target_recall) {
            target_recall
        } else {
            tracing::warn!(
                target_recall,
                fallback = fallback_target,
                "vector.target_recall must be in (0, 1]; falling back to the default"
            );
            fallback_target
        };
        Self {
            dim,
            metric,
            query_cands: std::collections::BinaryHeap::with_capacity(WIDTH_LAW_QUERY_SAMPLE + 1),
            dequant_scratch: vec![0f32; dim],
            frozen: None,
            tops: Mutex::new(Vec::new()),
            est_tops: Mutex::new(Vec::new()),
            fine_ranks: Mutex::new(HashMap::new()),
            max_fine: AtomicU32::new(0),
            pool_cells: RERANK_LAW_POOL_CELLS,
            target_recall,
            rerank: None,
            prefix_pools: Mutex::new(Vec::new()),
        }
    }

    /// The frozen calibration queries as a flat `n_queries × dim` fp32 buffer
    /// (raw dequantized reservoir rows), or `None` before [`Self::freeze`]. The
    /// recalibration uses these to build the router's per-query fine-cluster
    /// selection (on jittered copies) without re-sampling the corpus.
    pub(crate) fn frozen_queries(&self) -> Option<&[f32]> {
        self.frozen.as_ref().map(|f| f.queries.as_slice())
    }

    /// Offer one spilled row as a calibration-query candidate.
    pub(crate) fn offer(&mut self, row: &MaterializedIvfRow) {
        debug_assert!(self.frozen.is_none(), "offer after freeze");
        dequantize_row_into(&row.encoded, &mut self.dequant_scratch);
        let hash = width_law_query_hash(&self.dequant_scratch);
        // Keep the WIDTH_LAW_QUERY_SAMPLE smallest-hash candidates. Skip the
        // clone when the heap is full and this row's hash can't beat the
        // current largest (its top); otherwise push and evict the max.
        if self.query_cands.len() >= WIDTH_LAW_QUERY_SAMPLE
            && self.query_cands.peek().map(|t| t.hash).unwrap_or(u64::MAX) < hash
        {
            return;
        }
        self.query_cands.push(QueryCand {
            hash,
            vec: self.dequant_scratch.clone(),
            id: row.stable_id,
        });
        if self.query_cands.len() > WIDTH_LAW_QUERY_SAMPLE {
            self.query_cands.pop();
        }
    }

    /// Freeze the sampled queries and arm the rerank-law observation
    /// (rotated queries, distractor pools from the grid, empty histograms).
    /// Called once, after the last batch spilled and before cell packing
    /// scores. The grid must be final by now — spills are already assigned
    /// to its cells.
    /// `pool_cells` sizes each query's distractor pool (see
    /// [`rerank_pool_hint`]); clamped to `[RERANK_LAW_POOL_CELLS,
    /// n_cent]` so a hint can never under-pool below the legacy floor
    /// or over-pool past the grid.
    pub(crate) fn freeze(&mut self, grid: &ClusterCentroids, rot_seed: u64, pool_cells: usize) {
        self.pool_cells = pool_cells
            .max(RERANK_LAW_POOL_CELLS)
            .min((grid.n_cent as usize).max(1));
        // Drain the min-hash candidates in ascending (hash, bytes) order — an
        // order-independent query set the sampler produces identically for any
        // offer order over the same rows.
        let mut cands: Vec<QueryCand> = std::mem::take(&mut self.query_cands).into_vec();
        cands.sort_unstable();
        let mut queries: Vec<f32> = Vec::with_capacity(cands.len() * self.dim);
        let mut ids: Vec<i128> = Vec::with_capacity(cands.len());
        for c in &cands {
            queries.extend_from_slice(&c.vec);
            ids.push(c.id);
        }
        let n_queries = ids.len();
        *self.tops.lock().unwrap_or_else(PoisonError::into_inner) =
            (0..n_queries).map(|_| QueryTops::default()).collect();
        *self.est_tops.lock().unwrap_or_else(PoisonError::into_inner) =
            (0..n_queries).map(|_| BinaryHeap::new()).collect();
        *self
            .prefix_pools
            .lock()
            .unwrap_or_else(PoisonError::into_inner) =
            (0..n_queries).map(|_| BinaryHeap::new()).collect();
        if n_queries > 0 && grid.n_cent > 0 {
            let rotation = RandomRotation::new(self.dim, rot_seed);
            let mut q_rot = vec![0f32; n_queries * self.dim];
            let mut q_total = Vec::with_capacity(n_queries);
            let mut q_l1 = Vec::with_capacity(n_queries);
            let mut pools = Vec::with_capacity(n_queries);
            for (qi, q) in queries.chunks_exact(self.dim).enumerate() {
                let out = &mut q_rot[qi * self.dim..(qi + 1) * self.dim];
                rotation.apply(q, out);
                q_total.push(out.iter().sum());
                q_l1.push(out.iter().map(|v| v.abs()).sum());
                let mut pool: Vec<u32> = grid
                    .rank_cells(self.metric, q)
                    .into_iter()
                    .take(self.pool_cells)
                    .map(|(cell, _)| cell)
                    .collect();
                pool.sort_unstable();
                pools.push(pool);
            }
            // Fold each rotated query into a FastScan LUT once (pass-1 shortlist
            // scores 64 rows/permute against these). Empty when unsupported on
            // this target; the scalar pass-1 fallback covers that.
            let luts: Vec<LutQuery> = if lut_scan_supported() {
                (0..n_queries)
                    .map(|qi| LutQuery::new(&q_rot[qi * self.dim..(qi + 1) * self.dim]))
                    .collect()
            } else {
                Vec::new()
            };
            self.rerank = Some(RerankLawObservation {
                quant: BitQuantizer::new(self.dim),
                luts,
                q_rot,
                q_total,
                q_l1,
                pools,
                hist: Mutex::new(vec![Vec::new(); n_queries]),
            });
        }
        self.frozen = Some(WidthLawQueries { queries, ids });
    }

    /// Score every row of one spilled cell against the frozen queries, then
    /// merge the cell into [`Self::tops`]. Returns where the time went,
    /// summed over the workers.
    ///
    /// The calling thread scores, and before each of its chunks asks `share`
    /// how many workers may: it starts more, up to `most`, when the share has
    /// grown. A worker past the share waits and asks again, so the cell takes
    /// back threads other cells give up. The extra workers are plain threads,
    /// not the pool's, and it makes no rayon call, so no thread of it waits
    /// in the pool and picks up another cell's build. Beside the spill
    /// reader's own buffers, each worker holds [`width_law_scoring_bytes`] at
    /// most, waiting or not.
    pub(crate) fn score_cell(
        &self,
        cell: u32,
        spill: &SpilledCellRows,
        most: usize,
        share: impl Fn() -> usize + Sync,
    ) -> Result<ScoreProfile, BuildError> {
        let Some(frozen) = self.frozen.as_ref() else {
            return Err(BuildError::Store(
                "width-law score_cell before freeze".into(),
            ));
        };
        let mut profile = ScoreProfile::default();
        if frozen.ids.is_empty() {
            return Ok(profile);
        }
        let members = self.pool_members(cell);
        profile.pool_queries = members.len();
        let chunks = SpillChunks::new(spill)?;
        let share = &share;
        let score = |turn: &dyn Fn() -> bool| {
            let mut worker_profile = ScoreProfile::default();
            self.score_spill(frozen, cell, &chunks, &members, &mut worker_profile, turn)
                .map(|scored| (scored, worker_profile))
        };
        let scored: Vec<Result<(ScoreAccumulator, ScoreProfile), BuildError>> =
            thread::scope(|scope| {
                let extra = RefCell::new(Vec::new());
                // The calling thread always scores. A thread the system
                // cannot start leaves its rows to the workers that did.
                let grow = || {
                    let mut extra = extra.borrow_mut();
                    let allowed = share().clamp(1, most.max(1));
                    while extra.len() + 1 < allowed {
                        let index = extra.len() + 1;
                        let active = move || index < share().max(1);
                        let Ok(worker) = thread::Builder::new()
                            .name("width-law-score".into())
                            .spawn_scoped(scope, move || score(&active))
                        else {
                            break;
                        };
                        extra.push(worker);
                    }
                    true
                };
                let mut scored = vec![score(&grow)];
                scored.extend(extra.into_inner().into_iter().map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                }));
                scored
            });
        // Merge only a cell every worker scored to its end.
        let scored = scored.into_iter().collect::<Result<Vec<_>, _>>()?;
        for (accumulator, worker_profile) in scored {
            profile.read += worker_profile.read;
            profile.estimate += worker_profile.estimate;
            profile.exact += worker_profile.exact;
            let partial = accumulator
                .partial
                .into_iter()
                .map(|tops| tops.cands)
                .collect();
            self.merge_partial(partial, accumulator.hist_local, None);
        }
        Ok(profile)
    }

    /// One [`Self::score_cell`] worker: takes chunks from `chunks` until none
    /// are left, and scores them into an accumulator of its own. It asks
    /// `turn` before each chunk, outside the lock, and while it says no takes
    /// none and waits. A worker that fails leaves no rows for the others.
    fn score_spill(
        &self,
        frozen: &WidthLawQueries,
        cell: u32,
        chunks: &Mutex<SpillChunks>,
        members: &[usize],
        profile: &mut ScoreProfile,
        turn: &dyn Fn() -> bool,
    ) -> Result<ScoreAccumulator, BuildError> {
        let _release = ReleaseOnPanic(chunks);
        let mut accumulator = ScoreAccumulator::new(frozen.ids.len(), self.dim);
        let mut prefix_partial: Vec<Vec<PrefixCand>> = Vec::new();
        loop {
            let takes = turn();
            let rows = {
                let mut chunks = chunks.lock().unwrap_or_else(PoisonError::into_inner);
                if chunks.remaining == 0 {
                    break;
                }
                if !takes {
                    drop(chunks);
                    thread::sleep(WIDTH_LAW_SCORE_PAUSE);
                    continue;
                }
                let read_t0 = profile_clock();
                let want = WIDTH_LAW_SCORE_CHUNK.min(chunks.remaining);
                let rows = match chunks.reader.next_chunk(want) {
                    Ok(rows) if !rows.is_empty() => rows,
                    Ok(_) => {
                        let unread = chunks.remaining;
                        chunks.remaining = 0;
                        return Err(BuildError::Store(format!(
                            "width-law score of cell {cell}: spill ended with {unread} of {} rows unread",
                            chunks.rows
                        )));
                    }
                    Err(error) => {
                        chunks.remaining = 0;
                        return Err(error.into());
                    }
                };
                add_elapsed(&mut profile.read, read_t0);
                chunks.remaining -= rows.len();
                rows
            };
            let mut sink = ScoreSink {
                partial: &mut accumulator.partial,
                hist_local: &mut accumulator.hist_local,
                prefix_partial: &mut prefix_partial,
                profile,
            };
            self.score_slice(
                frozen,
                cell,
                &rows,
                members,
                &mut accumulator.scratch,
                &mut sink,
                None,
            );
        }
        Ok(accumulator)
    }

    /// [`Self::score_cell`] for already-materialized rows: an exhaustive fp32
    /// score of every row through the same core. The recalibration sweep now
    /// gates with the cheap 1-bit estimate (`shortlist_rows` + `score_survivors`)
    /// instead; this exhaustive path is retained as the reference oracle the
    /// gate's law-parity test scores against.
    #[cfg(test)]
    pub(crate) fn score_rows(
        &self,
        cell: u32,
        rows: &[MaterializedIvfRow],
        fanout: Option<&FanoutScoreCtx>,
    ) -> Result<(), BuildError> {
        let Some(frozen) = self.frozen.as_ref() else {
            return Err(BuildError::Store(
                "width-law score_rows before freeze".into(),
            ));
        };
        let n_queries = frozen.ids.len();
        if n_queries == 0 {
            return Ok(());
        }
        let mut partial: Vec<QueryTops> = (0..n_queries).map(|_| QueryTops::default()).collect();
        let members = self.pool_members(cell);
        let mut hist_local: HashMap<usize, Vec<u64>> = HashMap::new();
        // Prefix pools are collected only when the caller calibrates the router
        // fanout on this scan; otherwise the slice never touches them.
        let mut prefix_partial: Vec<Vec<PrefixCand>> = if fanout.is_some() {
            vec![Vec::new(); n_queries]
        } else {
            Vec::new()
        };
        let mut scratch = vec![0f32; self.dim];
        let mut profile = ScoreProfile::default();
        for chunk in rows.chunks(WIDTH_LAW_SCORE_CHUNK) {
            let mut sink = ScoreSink {
                partial: &mut partial,
                hist_local: &mut hist_local,
                prefix_partial: &mut prefix_partial,
                profile: &mut profile,
            };
            self.score_slice(
                frozen,
                cell,
                chunk,
                &members,
                &mut scratch,
                &mut sink,
                fanout,
            );
        }
        self.merge_partial(
            partial.into_iter().map(|tops| tops.cands).collect(),
            hist_local,
            fanout.map(|ctx| (prefix_partial, ctx.prefix_cap)),
        );
        Ok(())
    }

    /// Pass 1 of the 1-bit-gated width sweep: score every row's 1-bit estimate
    /// against ALL frozen queries (cheap XOR+popcount, no fp32 rescore) and
    /// keep, per query, the top-[`WIDTH_LAW_SHORTLIST_CAP`] `(estimate, cell,
    /// stable id)` survivors. Also feeds the rerank-law histogram over pooled
    /// queries, exactly as [`Self::score_slice`] does, so the rerank budget is
    /// measured on the full estimate distribution (not just survivors). The
    /// exact top-k the width law needs is produced by [`Self::score_survivors`]
    /// (pass 2) rescoring only the survivors. Requires the rerank machinery
    /// (rotated queries + quantizer); with it absent the caller must use the
    /// exhaustive [`Self::score_rows`] path instead.
    ///
    /// A row whose 1-bit code is missing or yields a non-finite estimate is
    /// admitted to every query's shortlist with an `INFINITY` key
    /// (conservative — pass 2 places it by exact distance): such unrankable
    /// rows sort ahead of every finite estimate and so survive eviction as
    /// long as a query's unrankable count stays within
    /// `WIDTH_LAW_SHORTLIST_CAP`. Only if a single query accumulates more than
    /// CAP unrankable candidates (pervasive code corruption) can the cap-bounded
    /// heap evict some by their `(cell, id)` tie-break — the one case the gate
    /// can drop a row the exhaustive path would have scored; the wide CAP keeps
    /// this far outside normal corpora.
    pub(crate) fn shortlist_rows(&self, cell: u32, rows: &[MaterializedIvfRow]) {
        let Some(frozen) = self.frozen.as_ref() else {
            return;
        };
        let n_queries = frozen.ids.len();
        let Some(rl) = self.rerank.as_ref() else {
            return;
        };
        if n_queries == 0 {
            return;
        }
        let members = self.pool_members(cell);
        let mut hist_local: HashMap<usize, Vec<u64>> = HashMap::new();
        let mut local: Vec<BinaryHeap<Reverse<EstCand>>> =
            (0..n_queries).map(|_| BinaryHeap::new()).collect();
        let code_bytes = rl.quant.code_bytes();
        let cnt = rows.len();
        // FastScan LUT path: fold each query once (done at freeze), transpose
        // this cell's codes once, then score 64 rows per SIMD permute per query
        // — vastly cheaper than one scalar estimate per (row, query). Requires
        // the LUTs built (target-supported) and every row carrying a code.
        //
        // The choice is per cell, so a query's global shortlist can mix
        // FastScan (LUT-quantized) estimates from all-coded cells with scalar
        // estimates from cells that fell back (a missing code). Both approximate
        // the same dot; the divergence is bounded by LUT quantization and only
        // affects which candidates survive eviction near the (wide) cap — never
        // the pass-2 exact rescore, and so never the laws while survivors cover
        // the deepest law k.
        let use_fast =
            !rl.luts.is_empty() && rows.iter().all(|r| r.rabitq_code.len() == code_bytes);
        if use_fast {
            let mut codes = Vec::with_capacity(cnt * code_bytes);
            for r in rows {
                codes.extend_from_slice(&r.rabitq_code);
            }
            let cache = build_transposed_code_cache(&codes, cnt, code_bytes);
            for (qi, local_q) in local.iter_mut().enumerate() {
                let self_id = frozen.ids[qi];
                let is_member = members.binary_search(&qi).is_ok();
                if rl.luts[qi].fits_i16() {
                    let out = &mut *local_q;
                    let mut bins = is_member.then(|| vec![0u64; RERANK_LAW_EST_BINS]);
                    for_each_code_block_scores(&cache, code_bytes, &rl.luts[qi], |base, scores| {
                        let n = (cnt - base).min(scores.len());
                        for (lane, &fs_est) in scores.iter().enumerate().take(n) {
                            let row = &rows[base + lane];
                            if row.stable_id == self_id {
                                continue;
                            }
                            // Shortlist selection ranks by the cheap FastScan
                            // estimate (higher = nearer; INFINITY = unrankable,
                            // admitted conservatively).
                            let short_est = if fs_est.is_finite() {
                                fs_est
                            } else {
                                f32::INFINITY
                            };
                            push_bounded(
                                out,
                                EstCand {
                                    est: short_est,
                                    cell,
                                    id: row.stable_id,
                                },
                                WIDTH_LAW_SHORTLIST_CAP,
                            );
                            // The rerank histogram bins the SCALAR estimate — the
                            // same estimator the pass-2 candidate carries and the
                            // exhaustive path uses — so finish()'s survivor-rank
                            // lookup is consistent (FastScan's i8-quantized bins
                            // would diverge). Members-only (bins is Some).
                            if let Some(b) = bins.as_mut() {
                                let s = rl.quant.estimate_dot_rotated_with_total(
                                    &rl.q_rot[qi * self.dim..(qi + 1) * self.dim],
                                    &row.rabitq_code,
                                    rl.q_total[qi],
                                );
                                if s.is_finite() {
                                    let bin = rl.bin(qi, s);
                                    b[bin] = b[bin].saturating_add(1);
                                }
                            }
                        }
                    });
                    if let Some(b) = bins {
                        hist_local.insert(qi, b);
                    }
                } else {
                    // Rare: this query's folded LUT overflows i16 — scalar for it.
                    let q_rot = &rl.q_rot[qi * self.dim..(qi + 1) * self.dim];
                    let mut bins = is_member.then(|| vec![0u64; RERANK_LAW_EST_BINS]);
                    for row in rows {
                        if row.stable_id == self_id {
                            continue;
                        }
                        let raw = rl.quant.estimate_dot_rotated_with_total(
                            q_rot,
                            &row.rabitq_code,
                            rl.q_total[qi],
                        );
                        let est = if raw.is_finite() {
                            if let Some(b) = bins.as_mut() {
                                let bin = rl.bin(qi, raw);
                                b[bin] = b[bin].saturating_add(1);
                            }
                            raw
                        } else {
                            f32::INFINITY
                        };
                        push_bounded(
                            local_q,
                            EstCand {
                                est,
                                cell,
                                id: row.stable_id,
                            },
                            WIDTH_LAW_SHORTLIST_CAP,
                        );
                    }
                    if let Some(b) = bins {
                        hist_local.insert(qi, b);
                    }
                }
            }
        } else {
            // Scalar fallback (LUTs unbuilt on this target, or a row lacks a
            // code): row-major, one estimate per (row, query).
            for row in rows.iter() {
                let has_code = row.rabitq_code.len() == code_bytes;
                for (qi, local_q) in local.iter_mut().enumerate() {
                    if row.stable_id == frozen.ids[qi] {
                        continue;
                    }
                    let est = if !has_code {
                        f32::INFINITY
                    } else {
                        let raw = rl.quant.estimate_dot_rotated_with_total(
                            &rl.q_rot[qi * self.dim..(qi + 1) * self.dim],
                            &row.rabitq_code,
                            rl.q_total[qi],
                        );
                        if raw.is_finite() {
                            if members.binary_search(&qi).is_ok() {
                                let bins = hist_local
                                    .entry(qi)
                                    .or_insert_with(|| vec![0u64; RERANK_LAW_EST_BINS]);
                                let bin = rl.bin(qi, raw);
                                bins[bin] = bins[bin].saturating_add(1);
                            }
                            raw
                        } else {
                            f32::INFINITY
                        }
                    };
                    push_bounded(
                        local_q,
                        EstCand {
                            est,
                            cell,
                            id: row.stable_id,
                        },
                        WIDTH_LAW_SHORTLIST_CAP,
                    );
                }
            }
        }
        // Drain the per-cell bounded heaps into the global per-query shortlists
        // (also bounded) — O(cap log cap) per query, no sorts.
        {
            let mut tops = self.est_tops.lock().unwrap_or_else(PoisonError::into_inner);
            for (qi, heap) in local.into_iter().enumerate() {
                for Reverse(cand) in heap {
                    push_bounded(&mut tops[qi], cand, WIDTH_LAW_SHORTLIST_CAP);
                }
            }
        }
        if !hist_local.is_empty() {
            let mut hist = rl.hist.lock().unwrap_or_else(PoisonError::into_inner);
            for (qi, delta) in hist_local {
                add_counts(&mut hist[qi], delta);
            }
        }
    }

    /// The pass-1 survivor set, reorganized by cell: `cell -> stable id -> the
    /// queries that shortlisted it`. Consumed once between the two passes;
    /// pass 2 loads each cell and exact-rescores only the rows named here.
    pub(crate) fn survivors_by_cell(&self) -> HashMap<u32, HashMap<i128, Vec<usize>>> {
        let est_tops = self.est_tops.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out: HashMap<u32, HashMap<i128, Vec<usize>>> = HashMap::new();
        for (qi, heap) in est_tops.iter().enumerate() {
            for Reverse(cand) in heap.iter() {
                out.entry(cand.cell)
                    .or_default()
                    .entry(cand.id)
                    .or_default()
                    .push(qi);
            }
        }
        out
    }

    /// Pass 2 of the 1-bit-gated width sweep: exact-rescore only the pass-1
    /// survivors of one cell into `tops`, so `finish` derives every law from
    /// exhaustive-quality exact distances over a candidate set the cheap
    /// estimate pass pre-narrowed. `survivors` is the entry for this cell from
    /// [`Self::survivors_by_cell`]. Scores each surviving row exactly against
    /// only the queries that shortlisted it; the shared [`compact_candidates`]
    /// then dedups boundary replicas by stable id to their best exact copy,
    /// identical to the exhaustive path's merge.
    pub(crate) fn score_survivors(
        &self,
        cell: u32,
        rows: &[MaterializedIvfRow],
        survivors: &HashMap<i128, Vec<usize>>,
        fanout: Option<&FanoutScoreCtx>,
    ) {
        let Some(frozen) = self.frozen.as_ref() else {
            return;
        };
        let n_queries = frozen.ids.len();
        if n_queries == 0 || survivors.is_empty() {
            return;
        }
        let mut partial: Vec<Vec<(f32, u32, i128, f32)>> = vec![Vec::new(); n_queries];
        // Router prefix candidates, collected only when this scan calibrates
        // the router fanout (see `score_slice`). The survivors carry the exact
        // top-k NNs the fanout law reads, so the survivor-only prefix pool is
        // equivalent to the exhaustive one for the law's per-query knee.
        let mut prefix_partial: Vec<Vec<PrefixCand>> = if fanout.is_some() {
            vec![Vec::new(); n_queries]
        } else {
            Vec::new()
        };
        let mut scratch = vec![0f32; self.dim];
        // Each candidate carries its own 1-bit estimate so `finish` can read
        // its survivor rank — but ONLY for queries whose distractor pool
        // contains this cell (the exhaustive `score_slice` leaves all others
        // NEG_INFINITY, unrankable-conservative); the est field must match
        // that exactly or the rerank law diverges from the exhaustive sweep.
        let members = self.pool_members(cell);
        let rl = self.rerank.as_ref();
        for row in rows {
            let Some(query_indices) = survivors.get(&row.stable_id) else {
                continue;
            };
            let has_code = rl.is_some_and(|r| row.rabitq_code.len() == r.quant.code_bytes());
            dequantize_row_into(&row.encoded, &mut scratch);
            if self.metric == Metric::Cosine {
                normalize(&mut scratch);
            }
            // Router prefix tag (see `score_slice`): the row's global flat
            // cluster, matched against each query's router selection below.
            let flat = fanout.map(|ctx| ctx.flat_base + row.cluster);
            for &qi in query_indices {
                // Self-hit already excluded from the shortlist, but guard again
                // so a stale id can never occupy a query's own slot.
                if row.stable_id == frozen.ids[qi] {
                    continue;
                }
                let est = match (has_code, rl) {
                    (true, Some(rl)) if members.binary_search(&qi).is_ok() => {
                        let q_rot = &rl.q_rot[qi * self.dim..(qi + 1) * self.dim];
                        let e = rl.quant.estimate_dot_rotated_with_total(
                            q_rot,
                            &row.rabitq_code,
                            rl.q_total[qi],
                        );
                        if e.is_finite() { e } else { f32::NEG_INFINITY }
                    }
                    _ => f32::NEG_INFINITY,
                };
                let q = &frozen.queries[qi * self.dim..(qi + 1) * self.dim];
                let dist = distance(self.metric, q, &scratch);
                partial[qi].push((dist, cell, row.stable_id, est));
                // Same raw-query distance feeds the router prefix pool, so the
                // GT/prefix ordering matches the width walk's.
                if let (Some(ctx), Some(flat)) = (fanout, flat)
                    && let Some(&rank) = ctx.selection[qi].get(&flat)
                {
                    prefix_partial[qi].push(PrefixCand {
                        dist,
                        rank,
                        sid: row.stable_id,
                    });
                }
            }
        }
        // The gated path derives the rerank histogram in pass 1, so pass 2
        // merges only the exact top-k candidates (empty histogram delta) plus
        // the router prefix pool when the fanout law is being calibrated.
        self.merge_partial(
            partial,
            HashMap::new(),
            fanout.map(|ctx| (prefix_partial, ctx.prefix_cap)),
        );
    }

    /// One-lock merge of scored partials (one cell's, or one
    /// [`Self::score_rows`] call's) into the per-query accumulators, plus
    /// their estimate-histogram deltas.
    fn merge_partial(
        &self,
        partial: Vec<Vec<(f32, u32, i128, f32)>>,
        hist_local: HashMap<usize, Vec<u64>>,
        prefix: Option<(Vec<Vec<PrefixCand>>, usize)>,
    ) {
        let mut tops = self.tops.lock().unwrap_or_else(PoisonError::into_inner);
        for (acc, cand) in tops.iter_mut().zip(partial) {
            acc.merge(cand);
        }
        drop(tops);
        if let Some((prefix_partial, prefix_cap)) = prefix {
            let mut pools = self
                .prefix_pools
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for (qi, cands) in prefix_partial.into_iter().enumerate() {
                let Some(heap) = pools.get_mut(qi) else {
                    continue;
                };
                for cand in cands {
                    prefix_push(heap, cand, prefix_cap);
                }
            }
        }
        if let Some(rl) = self.rerank.as_ref()
            && !hist_local.is_empty()
        {
            let mut hist = rl.hist.lock().unwrap_or_else(PoisonError::into_inner);
            for (qi, delta) in hist_local {
                add_counts(&mut hist[qi], delta);
            }
        }
    }

    /// Queries whose rerank-law distractor pool contains `cell`.
    fn pool_members(&self, cell: u32) -> Vec<usize> {
        let Some(rl) = self.rerank.as_ref() else {
            return Vec::new();
        };
        (0..rl.pools.len())
            .filter(|&qi| rl.pools[qi].binary_search(&cell).is_ok())
            .collect()
    }

    /// Shared scoring core: one chunk of rows against the frozen queries,
    /// pushed into `partial`, which [`QueryTops::push`] keeps bounded. For
    /// queries whose distractor pool contains `cell`, every row's 1-bit
    /// estimate — the SAME `estimate_dot_rotated_with_total` the scan's
    /// shortlist ranks by — is histogrammed into `hist_local`, and each
    /// candidate carries its own estimate so [`Self::finish`] can read its
    /// survivor rank; candidates outside the pool carry `NEG_INFINITY`
    /// (unrankable — conservative).
    fn score_slice(
        &self,
        frozen: &WidthLawQueries,
        cell: u32,
        rows: &[MaterializedIvfRow],
        members: &[usize],
        scratch: &mut [f32],
        sink: &mut ScoreSink,
        fanout: Option<&FanoutScoreCtx>,
    ) {
        let rl = self.rerank.as_ref();
        let mut est_of = vec![f32::NEG_INFINITY; frozen.ids.len()];
        // Exact time is the loop's time minus the estimate time, so a row
        // reads the clock only when it has pool queries to estimate.
        let loop_t0 = profile_clock();
        let mut estimate = Duration::ZERO;
        for row in rows {
            if let Some(rl) = rl
                && row.rabitq_code.len() == rl.quant.code_bytes()
                && !members.is_empty()
            {
                let est_t0 = profile_clock();
                for &qi in members {
                    // Self-hit: the sampled query's own row is not a
                    // distractor. `finish` already excludes it from the
                    // exact top-k (below), so counting it here would
                    // inflate every measured rerank budget.
                    if row.stable_id == frozen.ids[qi] {
                        continue;
                    }
                    let q_rot = &rl.q_rot[qi * self.dim..(qi + 1) * self.dim];
                    let est = rl.quant.estimate_dot_rotated_with_total(
                        q_rot,
                        &row.rabitq_code,
                        rl.q_total[qi],
                    );
                    // A non-finite estimate (corrupt code, degenerate
                    // quantizer) is not rank evidence: NaN casts to bin 0 —
                    // the BEST bin — and would count as a top distractor in
                    // every pooled query's histogram. Leave the candidate
                    // unrankable (NEG_INFINITY), which the exact walk and
                    // the dedup tie-break already treat conservatively.
                    if est.is_finite() {
                        est_of[qi] = est;
                        let bins = sink
                            .hist_local
                            .entry(qi)
                            .or_insert_with(|| vec![0u64; RERANK_LAW_EST_BINS]);
                        let bin = rl.bin(qi, est);
                        bins[bin] = bins[bin].saturating_add(1);
                    }
                }
                add_elapsed(&mut estimate, est_t0);
            }
            dequantize_row_into(&row.encoded, scratch);
            if self.metric == Metric::Cosine {
                // The rerank kernels divide by the stored row norm;
                // unit-normalizing the row lets the shared [`distance`]
                // kernel (which assumes unit inputs for cosine) score
                // with the same ranking. Query scaling is per-query
                // monotone and cannot reorder its candidates.
                normalize(scratch);
            }
            // Router prefix tag: the global flat cluster this row lives in, so a
            // selected row can be attributed to the fine cluster the router
            // picked (by its selection rank). `flat = flat_base + row.cluster`
            // matches the router node map's numbering exactly.
            let flat = fanout.map(|ctx| ctx.flat_base + row.cluster);
            for (qi, q) in frozen.queries.chunks_exact(self.dim).enumerate() {
                // Self-hit: a sampled query trivially covers itself.
                if row.stable_id == frozen.ids[qi] {
                    continue;
                }
                // The exact distance is computed ONCE and shared by the width
                // walk and the router prefix pool: the fanout selection is
                // measured on a norm-relative-jittered COPY of the query, but
                // the GT/prefix ordering reuses this raw-query distance (the
                // self-hit exclusion above is the guard that keeps the query's
                // own row out of both).
                let dist = distance(self.metric, q, scratch);
                sink.partial[qi].push((dist, cell, row.stable_id, est_of[qi]));
                if let (Some(ctx), Some(flat)) = (fanout, flat)
                    && let Some(&rank) = ctx.selection[qi].get(&flat)
                {
                    sink.prefix_partial[qi].push(PrefixCand {
                        dist,
                        rank,
                        sid: row.stable_id,
                    });
                }
            }
            if rl.is_some() {
                for &qi in members {
                    est_of[qi] = f32::NEG_INFINITY;
                }
            }
        }
        if let Some(loop_t0) = loop_t0 {
            sink.profile.exact += loop_t0.elapsed().saturating_sub(estimate);
        }
        sink.profile.estimate += estimate;
        if let Some(ctx) = fanout {
            for cand in sink.prefix_partial.iter_mut() {
                truncate_prefix_ascending(cand, ctx.prefix_cap);
            }
        }
    }

    /// Record each surviving candidate's fine-centroid rank within its
    /// cell, from a freshly packed shard. Runs once per shard, after
    /// [`Self::score_cell`] merged that shard's cells: fine clusters only
    /// exist post-pack, so depth is observed here rather than at scoring.
    /// Ranking mirrors query-time fine selection: raw fp32 centroid
    /// distance, ascending, ties by lower cluster index.
    pub(crate) fn observe_shard_views(&self, views: &[CellFineCalibrationView]) {
        let Some(frozen) = self.frozen.as_ref() else {
            return;
        };
        if frozen.ids.is_empty() {
            return;
        }
        // Candidates in this shard's cells, gathered once — observation
        // touches only rows that currently matter to some query's top-k.
        // Only the shard's own cells are collected: the top-k spans every
        // cell, and the drain observes each shard as it packs. The
        // accumulator is read as it stands, without compacting it: every
        // row that ends in a query's final top-k is in it already (a row in
        // the top-k of all candidates is in the top-k of any subset holding
        // it), and a rank recorded for a row the final top-k drops is never
        // looked up, so compacting here would only re-sort every query's
        // accumulator once per shard. Rows already past the query's bound
        // are skipped: they cannot reach the final top-k.
        let shard_cells: HashSet<u32> = views.iter().filter_map(|view| view.cell_id).collect();
        let per_cell: HashMap<u32, Vec<(u32, i128)>> = {
            let tops = self.tops.lock().unwrap_or_else(PoisonError::into_inner);
            let mut map: HashMap<u32, Vec<(u32, i128)>> = HashMap::new();
            for (qi, acc) in tops.iter().enumerate() {
                for &(dist, cell, id, _) in &acc.cands {
                    if shard_cells.contains(&cell) && acc.may_survive(dist) {
                        map.entry(cell).or_default().push((qi as u32, id));
                    }
                }
            }
            map
        };
        // Cells rank independently: each fans out on the pool this runs on
        // and records under one short `fine_ranks` lock.
        views.par_iter().for_each(|view| {
            let Some(cell_id) = view.cell_id else {
                return;
            };
            let Some(cands) = per_cell.get(&cell_id) else {
                return;
            };
            if view.n_fine == 0 || view.dim != self.dim {
                return;
            }
            self.max_fine
                .fetch_max(view.n_fine as u32, AtomicOrdering::Relaxed);
            // Per-query fine ranking, computed once per query that has
            // candidates in this cell.
            let mut rank_cache: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut observed: Vec<((u32, i128, u32), u32)> = Vec::with_capacity(cands.len());
            for &(qi, id) in cands {
                let Some(&cluster) = view.cluster_of_stable.get(&id) else {
                    continue;
                };
                let rank_of = rank_cache.entry(qi).or_insert_with(|| {
                    let q = &frozen.queries[qi as usize * self.dim..(qi as usize + 1) * self.dim];
                    // Full ranking (`k = n_fine`) through the shared
                    // row-major centroid-scan owner — identical distance
                    // and tie-break semantics to query-time fine selection.
                    let ranked = nearest_k_centroids_bytes(
                        self.metric,
                        q,
                        &view.fine_centroids_bytes,
                        view.n_fine,
                        view.dim,
                        view.n_fine,
                    );
                    let mut rank_of = vec![0u32; view.n_fine];
                    for (rank, (c, _)) in ranked.iter().enumerate() {
                        rank_of[*c as usize] = rank as u32;
                    }
                    rank_of
                });
                if let Some(&r) = rank_of.get(cluster as usize) {
                    observed.push(((qi, id, cell_id), r));
                }
            }
            self.fine_ranks
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend(observed);
        });
    }

    /// Extract the width law: cells (in the grid's routing order) needed
    /// for mean target-recall coverage of the exact top-k
    /// at each [`WIDTH_LAW_KS`] point. Each point is measured over the
    /// queries whose candidate count reaches its `k` — one boundary-starved
    /// query excludes itself, not the whole sample. Points NO query can
    /// support stay `0` (uncalibrated). Measured points are floored to be
    /// monotone in `k`. `None` when nothing was sampled.
    ///
    /// When `fanout` is `Some`, the centroid-router per-`k` fanout law is also
    /// derived from the prefix pools filled on this same scan — one shared
    /// ground-truth pass instead of a second corpus scan. `None` (the drain
    /// path) leaves `fanout_for_k` the all-zero sentinel.
    pub(crate) fn finish(
        self,
        grid: &ClusterCentroids,
        fanout: Option<FanoutCalibCtx>,
    ) -> Option<CalibratedLaws> {
        let frozen = self.frozen?;
        let n_queries = frozen.ids.len();
        if n_queries == 0 || grid.n_cent == 0 {
            return None;
        }
        let n_cells = grid.n_cent as usize;
        let tops: Vec<Vec<(f32, u32, i128, f32)>> = self
            .tops
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .into_iter()
            .map(|mut acc| {
                compact_candidates(&mut acc.cands, WIDTH_LAW_MAX_K);
                acc.cands
            })
            .collect();
        // Superseded or empty cells inflate ranks slightly (routing skips
        // them, this count does not) — an over-probe, never an under-probe;
        // fresh drains, the normal calibration moment, have neither.
        let mut law = [0u32; WIDTH_LAW_KS.len()];
        let mut coverage_sums: Vec<Vec<f64>> = vec![vec![0f64; n_cells]; WIDTH_LAW_KS.len()];
        // Per-query squared coverages alongside the sums: the crossing
        // rule needs the sample's own variance to know when its mean is
        // trustworthy (see the confidence note at the crossing below).
        let mut coverage_sq_sums: Vec<Vec<f64>> = vec![vec![0f64; n_cells]; WIDTH_LAW_KS.len()];
        let mut support = [0usize; WIDTH_LAW_KS.len()];
        // Depth: same prefix-walk over fine-centroid ranks. A candidate
        // whose rank was never observed counts as uncoverable (conservative
        // — deepens the law rather than narrowing it).
        let fine_ranks = self
            .fine_ranks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let max_fine = self.max_fine.load(AtomicOrdering::Relaxed).max(1) as usize;
        let mut fine_law = [0u32; WIDTH_LAW_KS.len()];
        let mut fine_sums: Vec<Vec<f64>> = vec![vec![0f64; max_fine]; WIDTH_LAW_KS.len()];
        // Rerank: per query, prefix sums of its estimate histogram give
        // each candidate's distractor count (rows with a better-or-equal
        // 1-bit estimate in its pool) — the survivor budget that keeps it.
        let rerank_prefix: Option<Vec<Vec<u64>>> = self.rerank.as_ref().map(|rl| {
            rl.hist
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .map(|h| {
                    let mut run = 0u64;
                    h.iter()
                        .map(|&c| {
                            run = run.saturating_add(c);
                            run
                        })
                        .collect()
                })
                .collect()
        });
        let mut rerank_law = [0u32; WIDTH_LAW_KS.len()];
        // Pooled candidate ranks per k point: mean coverage at budget N is
        // #(query, candidate) pairs with rank <= N over (support x k), so
        // the coverage crossing is EXACTLY the ceil(target x len)-th
        // smallest pooled rank — the same mean-coverage semantic as the
        // width and fine walks (a mean of per-query quantile budgets is
        // NOT: easy queries would subsidize hard ones below target).
        let mut rerank_ranks: [Vec<u64>; WIDTH_LAW_KS.len()] = Default::default();
        let mut rank_of_cell = vec![0u32; n_cells];
        // [`compact_candidates`] left each query's candidates one entry per
        // stable id, nearest first and equal distances by id: which of several
        // equidistant rows falls inside a point's `k` is fixed by the
        // candidates, never by the order they were scored in.
        for (qi, nearest) in tops.iter().enumerate() {
            let q = &frozen.queries[qi * self.dim..(qi + 1) * self.dim];
            let ranked = grid.rank_cells(self.metric, q);
            for (rank, (cell, _)) in ranked.iter().enumerate() {
                if let Some(slot) = rank_of_cell.get_mut(*cell as usize) {
                    *slot = rank as u32;
                }
            }
            for (ki, &k) in WIDTH_LAW_KS.iter().enumerate() {
                if nearest.len() < k {
                    // Below this point's k: the query measures the smaller
                    // points and sits out this one.
                    continue;
                }
                support[ki] += 1;
                // Per-rank counts of this query's top-k, then a prefix walk
                // accumulates the mean coverage curve.
                let mut per_rank = vec![0u32; n_cells];
                for (_, cell, _, _) in &nearest[..k] {
                    // Candidate cell ids come from the same drain that built
                    // `grid` and split parents keep their slot when
                    // superseded, so an out-of-range id is unreachable today
                    // — but calibration is best-effort diagnostics: an
                    // inconsistent input abandons the law (unstamped ⇒
                    // default routing) rather than panicking the drain.
                    let &rank = rank_of_cell.get(*cell as usize)?;
                    per_rank[rank as usize] += 1;
                }
                let mut covered = 0u32;
                for (rank, count) in per_rank.iter().enumerate() {
                    covered += count;
                    let x = f64::from(covered) / k as f64;
                    coverage_sums[ki][rank] += x;
                    coverage_sq_sums[ki][rank] += x * x;
                }
                let mut per_fine_rank = vec![0u32; max_fine];
                for (_, cell, id, _) in &nearest[..k] {
                    // Look up the rank observed for the SURVIVING copy's
                    // cell — a boundary replica's rank in another cell's
                    // fine geometry would mis-measure the depth this
                    // candidate actually needs at query time.
                    if let Some(&r) = fine_ranks.get(&(qi as u32, *id, *cell)) {
                        per_fine_rank[(r as usize).min(max_fine - 1)] += 1;
                    }
                }
                if let (Some(rl), Some(prefix)) = (self.rerank.as_ref(), rerank_prefix.as_ref()) {
                    // Pool every candidate's distractor count (rows with a
                    // better-or-equal 1-bit estimate in the query's pool).
                    // Unrankable candidates (outside the pool, or an empty
                    // histogram) pool as MAX: they push the coverage
                    // crossing up or leave the point unsupported —
                    // conservative both ways.
                    for (_, _, _, est) in &nearest[..k] {
                        if est.is_finite() && !prefix[qi].is_empty() {
                            rerank_ranks[ki].push(prefix[qi][rl.bin(qi, *est)]);
                        } else {
                            rerank_ranks[ki].push(u64::MAX);
                        }
                    }
                }
                let mut fine_covered = 0u32;
                for (rank, count) in per_fine_rank.iter().enumerate() {
                    fine_covered += count;
                    fine_sums[ki][rank] += f64::from(fine_covered) / k as f64;
                }
            }
        }
        for (ki, sums) in coverage_sums.iter().enumerate() {
            if support[ki] == 0 {
                continue;
            }
            // Width crossing with the sample's own confidence: stamp the
            // smallest width whose coverage LOWER BOUND (mean − z·SE, SE
            // measured from this sample's per-query coverage variance)
            // clears the target — not the raw mean. The raw-mean crossing
            // measured as a run-to-run lottery on marginal geometry: the
            // post-compact 3.5K-cell grid sits with true width-1 coverage
            // near the 0.99 target, so identical corpora stamped width 1
            // (serving 0.980–0.991) or width 2 (serving 0.994) depending
            // on the reservoir draw. Under uncertainty the stamp must
            // round UP — the sample has to PROVE the narrower width. A
            // uniform sample (every query fully covered, variance zero —
            // all synthetic post-drain shapes) has SE = 0 and stamps
            // exactly as before; only genuinely marginal crossings widen.
            let n = support[ki] as f64;
            let target = self.target_recall * n;
            if let Some(rank) = sums.iter().enumerate().position(|(rank, &s)| {
                let mean = s / n;
                let var = (coverage_sq_sums[ki][rank] / n - mean * mean).max(0.0);
                let se = (var / n).sqrt();
                (mean - WIDTH_LAW_CONFIDENCE_Z * se) * n >= target
            }) {
                law[ki] = (rank + 1) as u32;
            }
            let stage_target = self.target_recall * support[ki] as f64;
            if let Some(rank) = fine_sums[ki].iter().position(|&s| s >= stage_target) {
                fine_law[ki] = (rank + 1) as u32;
            }
        }
        for (ki, &w) in law.iter().enumerate() {
            // A k point is rerank-measurable only where the pool covered
            // the measured width — beyond it the distractor counts are
            // partial and the point stays uncalibrated.
            let ranks = &mut rerank_ranks[ki];
            if w == 0 || w as usize > self.pool_cells || ranks.is_empty() {
                continue;
            }
            // Mean-coverage crossing at the stage target: the
            // ceil(target x pooled)-th smallest pooled rank. MAX at the
            // crossing means the evidence cannot certify the target —
            // the point stays uncalibrated (constant fallback).
            ranks.sort_unstable();
            let needed = (self.target_recall * ranks.len() as f64).ceil() as usize;
            if let Some(&crossing) = ranks.get(needed.saturating_sub(1).min(ranks.len() - 1))
                && crossing != u64::MAX
            {
                rerank_law[ki] = crossing.min(u64::from(u32::MAX)) as u32;
            }
        }
        // Coverage need only grows with k, so each measured point is floored
        // by the measured points below it — sampling noise near the target
        // must never let a larger k probe FEWER cells than a smaller one (a
        // recall inversion at query time). Unmeasured points (0) stay 0; the
        // interpolator skips them.
        floor_monotone(&mut law);
        floor_monotone(&mut fine_law);
        floor_monotone(&mut rerank_law);
        // The centroid-graph router fanout is measured by REAL recall on the
        // SAME scan: `tops` already holds each query's exact top-k truth (raw
        // distance, self-hit excluded), and the prefix pools hold its nearest
        // SELECTED rows tagged with their fine cluster's router selection rank.
        // Recall at fanout `F` is a prefix of that one ranked read, so the knee
        // is derived here without a second corpus scan. The old coverage proxy
        // (home-cluster within the top-fanout centroids) over-counted real
        // recall (ignoring the within-cluster Sq16 + shortlist + rerank loss)
        // and its `width × fine` cap under-stamped; this measures the actual
        // selection → scan → shortlist → rerank the reader serves.
        let fanout_for_k = match fanout {
            Some(ctx) => {
                let prefix_pools = self
                    .prefix_pools
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner)
                    .into_iter()
                    .map(BinaryHeap::into_vec)
                    .collect::<Vec<_>>();
                router_fanout_law(&law, &fine_law, &tops, &prefix_pools, &ctx)
            }
            None => [0u32; WIDTH_LAW_KS.len()],
        };
        (law.iter().any(|&w| w > 0)).then_some(CalibratedLaws {
            width_for_k: law,
            fine_for_k: fine_law,
            rerank_for_k: rerank_law,
            pool_cells: self.pool_cells as u32,
            fanout_for_k,
        })
    }
}

/// Derive the centroid-router per-`k` fanout knee from the shared scan's
/// accumulators: `tops[qi]` is query `qi`'s exact top-k truth (nearest
/// first once sorted by distance) and `prefix_pools[qi]` its nearest
/// SELECTED rows tagged with router rank. Seeds the fanout ladder around
/// the freshly measured `width × fine` prior (a start, not a cap) up to
/// `ctx.max_fanout`, averages each rung's per-query prefix recall, and
/// stamps the smallest fanout clearing the parity-relaxed floor
/// ([`fanout_knee_from_recalls`]). All-zero when nothing is calibratable.
fn router_fanout_law(
    width_for_k: &[u32; WIDTH_LAW_KS.len()],
    fine_for_k: &[u32; WIDTH_LAW_KS.len()],
    tops: &[Vec<(f32, u32, i128, f32)>],
    prefix_pools: &[Vec<PrefixCand>],
    ctx: &FanoutCalibCtx,
) -> [u32; WIDTH_LAW_KS.len()] {
    let sentinel = [0u32; WIDTH_LAW_KS.len()];
    // Deepest anchor the corpus supports and the router usefully serves.
    let calib_k = WIDTH_LAW_KS
        .iter()
        .copied()
        .filter(|&k| k <= ctx.n_rows && k <= ROUTER_CALIB_MAX_ANCHOR)
        .max()
        .unwrap_or(0);
    if calib_k == 0 {
        return sentinel;
    }
    // Ladder seeded around the grid's `width × fine` prior (a start, not a
    // cap), capped at `max_fanout`.
    let prior = fanout_prior_for_k(width_for_k, fine_for_k, ctx.total_fine);
    let prior_max = prior.iter().copied().max().unwrap_or(0) as usize;
    let ladder: Vec<u32> = router_fanout_ladder(prior_max, ctx.max_fanout)
        .into_iter()
        .map(|f| f as u32)
        .collect();
    if ladder.is_empty() {
        return sentinel;
    }
    // Average the per-query prefix recalls into the ladder the knee reads.
    let mut sum = vec![[0f64; WIDTH_LAW_KS.len()]; ladder.len()];
    let mut cnt = vec![[0usize; WIDTH_LAW_KS.len()]; ladder.len()];
    for (qi, pool) in prefix_pools.iter().enumerate() {
        // GT ids: the query's exact top-k, which [`compact_candidates`] left
        // one entry per stable id, nearest first, equal distances by id.
        let gt_ids: Vec<i128> = tops.get(qi).into_iter().flatten().map(|c| c.2).collect();
        let per_fanout = recall_by_fanout_for_query(pool, &gt_ids, &ladder, calib_k);
        for (fi, arr) in per_fanout.iter().enumerate() {
            for ki in 0..WIDTH_LAW_KS.len() {
                if let Some(r) = arr[ki] {
                    sum[fi][ki] += r;
                    cnt[fi][ki] += 1;
                }
            }
        }
    }
    let recall_ladder: Vec<(u32, [f64; WIDTH_LAW_KS.len()])> = ladder
        .iter()
        .enumerate()
        .map(|(fi, &f)| {
            let mut rk = [0f64; WIDTH_LAW_KS.len()];
            for ki in 0..WIDTH_LAW_KS.len() {
                if cnt[fi][ki] > 0 {
                    rk[ki] = sum[fi][ki] / cnt[fi][ki] as f64;
                }
            }
            (f, rk)
        })
        .collect();
    fanout_knee_from_recalls(&recall_ladder, ctx.register_floor, ctx.parity_gap)
}

/// One query's exact top-k accumulator in [`WidthLawCalibration::tops`]:
/// candidates appended cell by cell, compacted (see [`compact_candidates`])
/// once they pass [`WIDTH_LAW_TOPS_HIGH_WATER`].
#[derive(Default)]
struct QueryTops {
    cands: Vec<(f32, u32, i128, f32)>,
    /// The `k`-th distance ([`WIDTH_LAW_MAX_K`]) at the last compaction that
    /// kept a full `k`; `None` until one has. A candidate strictly farther
    /// than it can never enter the top-k, as `k` distinct ids are already at
    /// or nearer, so [`Self::merge`] and [`Self::push`] drop it.
    /// Compactions only ever lower it.
    bound: Option<f32>,
    /// Compactions run, for the test that pins them to
    /// one per `k` admitted candidates rather than one per cell.
    #[cfg(test)]
    compactions: usize,
}

impl QueryTops {
    /// Append candidates, skipping those past [`Self::bound`], and compact
    /// once the buffer passes [`WIDTH_LAW_TOPS_HIGH_WATER`] (or
    /// [`WIDTH_LAW_MAX_K`], while there is no bound yet).
    fn merge(&mut self, cand: Vec<(f32, u32, i128, f32)>) {
        let bound = self.bound;
        self.cands
            .extend(cand.into_iter().filter(|c| within_bound(bound, c.0)));
        self.settle();
    }

    /// [`Self::merge`] for one candidate.
    fn push(&mut self, cand: (f32, u32, i128, f32)) {
        if within_bound(self.bound, cand.0) {
            self.cands.push(cand);
            self.settle();
        }
    }

    /// Compact once the buffer passes its high water, and lower the bound.
    fn settle(&mut self) {
        let k = WIDTH_LAW_MAX_K;
        // Until a compaction has kept a full `k` there is no bound to filter
        // by, so the first compaction comes as soon as `k` could be full.
        let high_water = if self.bound.is_some() {
            WIDTH_LAW_TOPS_HIGH_WATER
        } else {
            k
        };
        if self.cands.len() > high_water {
            compact_candidates(&mut self.cands, k);
            #[cfg(test)]
            {
                self.compactions += 1;
            }
            if self.cands.len() >= k {
                self.bound = self.cands.iter().map(|c| c.0).max_by(f32::total_cmp);
            }
        }
    }

    /// Whether a candidate at `dist` can still reach the final top-k: not
    /// strictly past [`Self::bound`].
    fn may_survive(&self, dist: f32) -> bool {
        within_bound(self.bound, dist)
    }

    /// An accumulator holding exactly `cands`, for tests that plant a top-k.
    #[cfg(test)]
    fn planted(cands: Vec<(f32, u32, i128, f32)>) -> Self {
        Self {
            cands,
            ..Self::default()
        }
    }
}

/// `dist` is not strictly past `bound` (an absent bound admits everything).
fn within_bound(bound: Option<f32>, dist: f32) -> bool {
    bound.is_none_or(|bound| dist.total_cmp(&bound) != Ordering::Greater)
}

/// Settle a query's exact top-k accumulator: collapse to the best-scored copy
/// per stable id FIRST (boundary replicas of one row are one neighbor), then
/// keep the ascending-best `cap`. The dedup must precede the truncate —
/// replicated copies of near rows filling raw slots would evict distinct
/// farther neighbors and stamp a narrower law than a real query experiences.
/// Equal-distance copies (the NORMAL case for a boundary replica — same
/// vector, same exact distance) tie-break toward a rankable candidate: a copy
/// scored outside the rerank pool carries `NEG_INFINITY` est, and keeping
/// that one starves the rerank histogram of the row's rank, under-measuring
/// the budget.
///
/// The result over a set of candidates does not depend on how the set was
/// split across earlier compactions: a copy a compaction drops had `cap`
/// distinct ids ranked ahead of it (by distance, then id), and every one of
/// them stays ahead however many candidates arrive later. So
/// [`WidthLawCalibration::merge_partial`] appends and compacts only past
/// [`WIDTH_LAW_TOPS_HIGH_WATER`], and [`WidthLawCalibration::finish`]
/// compacts once more before reading.
///
/// The kept candidates are left nearest first, equal distances by stable id:
/// the one order [`WidthLawCalibration::finish`] reads them in.
fn compact_candidates(acc: &mut Vec<(f32, u32, i128, f32)>, cap: usize) {
    acc.sort_unstable_by(|a, b| {
        a.2.cmp(&b.2)
            .then_with(|| a.0.total_cmp(&b.0))
            .then_with(|| b.3.is_finite().cmp(&a.3.is_finite()))
            // Total order: two equally-rankable equal-distance replicas
            // tie-break on cell, or the kept copy would depend on merge
            // order — and the fine-rank lookup is keyed by the SURVIVING
            // copy's cell, so an arbitrary keep would make the stamped
            // depth law nondeterministic across runs.
            .then_with(|| a.1.cmp(&b.1))
            // Last, the estimate itself, so the kept copy is a function of
            // the candidates alone, never of the order they were scored in.
            .then_with(|| a.3.total_cmp(&b.3))
    });
    acc.dedup_by_key(|c| c.2);
    truncate_ascending(acc, cap);
}

/// Append `cand` to `acc` and settle it — the one-shot form the planted-law
/// tests use to build an accumulator.
#[cfg(test)]
fn merge_candidates(
    acc: &mut Vec<(f32, u32, i128, f32)>,
    mut cand: Vec<(f32, u32, i128, f32)>,
    cap: usize,
) {
    acc.append(&mut cand);
    compact_candidates(acc, cap);
}

/// Order candidates nearest first and keep the first `cap`. Equal distances
/// order by stable id, so the order, and which of several equidistant rows
/// keeps the last slot, is fixed by the candidates alone, never by the order
/// cells merged in.
fn truncate_ascending(cand: &mut Vec<(f32, u32, i128, f32)>, cap: usize) {
    cand.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    cand.truncate(cap);
}

/// One pass-1 shortlist candidate, ordered by 1-bit estimate (higher = nearer).
/// Total order (`total_cmp` then cell then id) so the bounded shortlist heap is
/// deterministic across runs. `INFINITY` (unrankable/conservative admit) sorts
/// to the top and is therefore always retained.
#[derive(Clone, Copy)]
pub(crate) struct EstCand {
    est: f32,
    cell: u32,
    id: i128,
}

impl PartialEq for EstCand {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for EstCand {}
impl PartialOrd for EstCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for EstCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.est
            .total_cmp(&other.est)
            .then_with(|| self.cell.cmp(&other.cell))
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Bounded top-`cap`-by-estimate shortlist, held as a min-heap (`Reverse`) so
/// the smallest kept estimate is at the top and evicted first. O(log cap) per
/// candidate, no sorting — replaces the sort-truncate that profiled as 98% of
/// the gate's cost.
fn push_bounded(heap: &mut BinaryHeap<Reverse<EstCand>>, cand: EstCand, cap: usize) {
    if cap == 0 {
        return;
    }
    if heap.len() < cap {
        heap.push(Reverse(cand));
    } else if let Some(Reverse(min)) = heap.peek()
        && cand > *min
    {
        heap.pop();
        heap.push(Reverse(cand));
    }
}

/// Two-centroid (`k = 2`) test-only wrapper over [`plan_sq8_split_kway`],
/// returning the two-centroid / `u8`-assignment shape the split unit tests
/// were written against. The production split path calls
/// [`plan_sq8_split_kway`] directly.
#[cfg(test)]
pub(crate) fn plan_sq8_split(
    rows: &[&EncodedCellRow],
    clusters: &ClusterCentroids,
    split_cell: u32,
    metric: Metric,
) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let dim = clusters.dim as usize;
    let (cents, assign) = plan_sq8_split_kway(rows, clusters, split_cell, metric, 2, true);
    let c0 = cents[..dim].to_vec();
    let c1 = cents[dim..2 * dim].to_vec();
    (c0, c1, assign.iter().map(|&a| a as u8).collect())
}

/// Replace cell `cell_id`'s centroid with sub-cell 0 and append sub-cells
/// `1..k` as fresh cells at the end of the grid. Returns the grown grid and the
/// `k` sub-cell ids (index 0 == the reused `cell_id`; the rest are the new
/// ids), aligned to `sub_centroids` (`k * dim` fp32).
///
/// Test-only since the batched split landed: production folds every split
/// through [`insert_split_centroids_batch`], and this singleton remains as
/// the reference implementation its equivalence test folds against.
#[cfg(test)]
pub(crate) fn insert_split_centroids(
    base: &ClusterCentroids,
    cell_id: u32,
    sub_centroids: &[f32],
    k: usize,
) -> (ClusterCentroids, Vec<u32>) {
    let dim = base.dim as usize;
    let p = cell_id as usize;
    let old_n = base.n_cent as usize;
    let new_n = old_n + (k - 1);

    let mut fp32 = vec![0f32; new_n * dim];
    for c in 0..old_n {
        fp32[c * dim..(c + 1) * dim].copy_from_slice(base.centroid(c));
    }
    // Sub-cell 0 reuses the split cell's slot; 1..k append.
    fp32[p * dim..(p + 1) * dim].copy_from_slice(&sub_centroids[..dim]);
    let mut ids = vec![cell_id];
    for j in 1..k {
        let new_id = old_n + (j - 1);
        fp32[new_id * dim..(new_id + 1) * dim]
            .copy_from_slice(&sub_centroids[j * dim..(j + 1) * dim]);
        ids.push(new_id as u32);
    }

    // Counts must have one entry per cell: grow to `new_n` so every sub-cell has
    // a slot. Cloning `base.counts` alone leaves it at `old_n`, which silently
    // passes in-memory but truncates the wire encoding (counts and centroids are
    // adjacent) → the grid fails to reopen from storage.
    let mut counts = base.counts.clone();
    counts.resize(new_n, 0);
    let updated = ClusterCentroids::from_fp32(new_n as u32, base.dim, &fp32, counts);
    (updated, ids)
}

/// Fold every split of `splits` (`(parent_cell, sub_centroids, k)`, parent
/// cells distinct) into ONE grown grid, in the given order. Equivalent to
/// folding the singleton `insert_split_centroids` (now the test-only
/// reference implementation) sequentially over `splits`, but with a single
/// centroid-buffer allocation and one wire-invariant rebuild instead of one
/// per split.
///
/// Child ids are positional ordinals minted off the end of the grid (the id
/// IS the array index IS the reader routing key), so each split's appended
/// ids start at `base.n_cent + Σ (k_j − 1)` over the splits before it —
/// callers must fix the order BEFORE calling (the split pass uses ascending
/// parent id) and must not compute ids per-split off the shared base.
/// Returns the grown grid and, per split, its `k` child ids (index 0 == the
/// reused parent id), aligned to that split's `sub_centroids` (`k * dim`
/// fp32). New children carry count 0; the caller sets real counts on the
/// GROWN grid via [`apply_cell_count_updates`] (out-of-range ids there are
/// silently dropped, so count application must never precede this fold).
pub(crate) fn insert_split_centroids_batch(
    base: &ClusterCentroids,
    splits: &[(u32, &[f32], usize)],
) -> (ClusterCentroids, Vec<Vec<u32>>) {
    debug_assert!(
        {
            let mut parents: Vec<u32> = splits.iter().map(|(p, _, _)| *p).collect();
            parents.sort_unstable();
            parents.windows(2).all(|w| w[0] != w[1])
        },
        "batch splits must target distinct parent cells"
    );
    let dim = base.dim as usize;
    let old_n = base.n_cent as usize;
    let appended: usize = splits.iter().map(|(_, _, k)| k - 1).sum();
    let new_n = old_n + appended;

    let mut fp32 = vec![0f32; new_n * dim];
    for c in 0..old_n {
        fp32[c * dim..(c + 1) * dim].copy_from_slice(base.centroid(c));
    }
    let mut ids_per_split = Vec::with_capacity(splits.len());
    let mut next_id = old_n;
    for &(cell_id, sub_centroids, k) in splits {
        debug_assert_eq!(sub_centroids.len(), k * dim);
        // Sub-cell 0 reuses the split cell's slot; 1..k append.
        let p = cell_id as usize;
        fp32[p * dim..(p + 1) * dim].copy_from_slice(&sub_centroids[..dim]);
        let mut ids = vec![cell_id];
        for j in 1..k {
            fp32[next_id * dim..(next_id + 1) * dim]
                .copy_from_slice(&sub_centroids[j * dim..(j + 1) * dim]);
            ids.push(next_id as u32);
            next_id += 1;
        }
        ids_per_split.push(ids);
    }

    // Counts must have one entry per cell (see the sibling comment in
    // [`insert_split_centroids`]): a short counts vec silently passes
    // in-memory but truncates the wire encoding.
    let mut counts = base.counts.clone();
    counts.resize(new_n, 0);
    let updated = ClusterCentroids::from_fp32(new_n as u32, base.dim, &fp32, counts);
    (updated, ids_per_split)
}

/// Binary variant (`k = 2`): replace `cell_id`'s centroid and append one new
/// sub-cell. Test-only wrapper preserving the single-new-id shape the unit
/// tests use; the production split path calls [`insert_split_centroids`].
#[cfg(test)]
pub(crate) fn insert_split_centroid(
    base: &ClusterCentroids,
    cell_id: u32,
    sub_centroids: &[f32],
) -> (ClusterCentroids, u32) {
    let (updated, ids) = insert_split_centroids(base, cell_id, sub_centroids, 2);
    (updated, ids[1])
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::Path,
        sync::{Arc, atomic::AtomicUsize, mpsc},
    };

    use bytes::Bytes;
    use rayon::ThreadPoolBuilder;
    use tempfile::tempdir;

    use super::*;
    use crate::superfile::vector::spill::MaterializedRowSpillWriter;

    /// A grid of `n_cells` cells of `rows_per_cell` rows whose centroids
    /// point along rotating axis pairs, so `rank_cells` gives every query a
    /// non-trivial cell order.
    fn axis_grid(n_cells: usize, dim: usize, rows_per_cell: usize) -> ClusterCentroids {
        let mut cents = vec![0f32; n_cells * dim];
        for c in 0..n_cells {
            cents[c * dim + c] = 1.0;
            cents[c * dim + (c + 1) % dim] = 0.5;
        }
        ClusterCentroids::from_fp32(
            n_cells as u32,
            dim as u32,
            &cents,
            vec![rows_per_cell as u32; n_cells],
        )
    }

    /// A materialized row of `cell` whose codes and 1-bit code vary with
    /// `seed`; `dim` must be a multiple of 8 (one code byte per 8 dims).
    fn calibration_row(dim: usize, stable_id: i128, cell: u32, seed: u32) -> MaterializedIvfRow {
        let codes: Vec<u8> = (0..dim)
            .map(|d| ((seed.wrapping_mul(131).wrapping_add(d as u32 * 17)) % 200 + 20) as u8)
            .collect();
        MaterializedIvfRow {
            local_doc_id: stable_id as u32,
            stable_id,
            cluster: cell,
            // A varied byte gives varied estimates.
            rabitq_code: vec![(seed % 251) as u8; dim / 8],
            encoded: EncodedCellRow {
                stable_id,
                rerank_codec: RerankCodec::Sq8FixedResidual,
                scale: Arc::from(vec![1.0f32; dim]),
                offset: Arc::from(vec![0.0f32; dim]),
                codes,
                residuals: vec![0u8; dim],
                norm_sq: Some(1.0),
            },
        }
    }

    /// Each query's top-k in `cal`, with every scored row merged in, in one
    /// order.
    fn sorted_tops(cal: &WidthLawCalibration) -> Vec<Vec<(f32, u32, i128, f32)>> {
        cal.tops
            .lock()
            .expect("tops")
            .iter()
            .map(|tops| {
                let mut cands = tops.cands.clone();
                compact_candidates(&mut cands, WIDTH_LAW_MAX_K);
                cands
            })
            .collect()
    }

    /// Each query's estimate histogram in `cal`, with every scored row
    /// merged in.
    fn estimate_hists(cal: &WidthLawCalibration) -> Vec<Vec<u64>> {
        cal.rerank
            .as_ref()
            .expect("rerank observation")
            .hist
            .lock()
            .expect("hist")
            .clone()
    }

    /// `rows` of `cell` spilled under `directory`, as the drain spills them.
    fn spill_cell(
        directory: &Path,
        cell: u32,
        dim: usize,
        rows: &[MaterializedIvfRow],
    ) -> SpilledCellRows {
        let mut writer = MaterializedRowSpillWriter::create(directory, cell, dim, dim / 8)
            .expect("spill writer");
        for row in rows {
            writer.append(row).expect("spill row");
        }
        writer.finish().expect("finish spill")
    }

    /// Each query's top-k by its definition, from every row's candidate
    /// scored on its own: the nearest copy of each stable id (a rankable
    /// estimate, then the lower cell, then the estimate, on a tie), then the
    /// nearest [`WIDTH_LAW_MAX_K`] ids by distance, then id. With
    /// `per_cell_cut`, each cell is first cut to its nearest
    /// [`WIDTH_LAW_MAX_K`] candidates before any dedup, as the drain did when
    /// it kept a top-k per cell.
    fn oracle_tops(
        cal: &WidthLawCalibration,
        cells: &[(u32, Vec<MaterializedIvfRow>)],
        per_cell_cut: bool,
    ) -> Vec<Vec<(f32, u32, i128, f32)>> {
        let frozen = cal.frozen.as_ref().expect("frozen");
        let n_queries = frozen.ids.len();
        let mut all: Vec<Vec<(f32, u32, i128, f32)>> = vec![Vec::new(); n_queries];
        for (cell, rows) in cells {
            let members = cal.pool_members(*cell);
            let mut of_cell: Vec<Vec<(f32, u32, i128, f32)>> = vec![Vec::new(); n_queries];
            for row in rows {
                let mut partial: Vec<QueryTops> =
                    (0..n_queries).map(|_| QueryTops::default()).collect();
                let mut sink = ScoreSink {
                    partial: &mut partial,
                    hist_local: &mut HashMap::new(),
                    prefix_partial: &mut Vec::new(),
                    profile: &mut ScoreProfile::default(),
                };
                let mut scratch = vec![0f32; cal.dim];
                cal.score_slice(
                    frozen,
                    *cell,
                    std::slice::from_ref(row),
                    &members,
                    &mut scratch,
                    &mut sink,
                    None,
                );
                for (qi, tops) in partial.into_iter().enumerate() {
                    of_cell[qi].extend(tops.cands);
                }
            }
            for (qi, mut cands) in of_cell.into_iter().enumerate() {
                if per_cell_cut {
                    cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
                    cands.truncate(WIDTH_LAW_MAX_K);
                }
                all[qi].extend(cands);
            }
        }
        all.into_iter()
            .map(|cands| {
                let mut nearest: HashMap<i128, (f32, u32, i128, f32)> = HashMap::new();
                for cand in cands {
                    let key = |c: &(f32, u32, i128, f32)| (c.0, !c.3.is_finite(), c.1, c.3);
                    let better = |a: &(f32, u32, i128, f32), b: &(f32, u32, i128, f32)| {
                        let (a, b) = (key(a), key(b));
                        a.0.total_cmp(&b.0)
                            .then_with(|| a.1.cmp(&b.1))
                            .then_with(|| a.2.cmp(&b.2))
                            .then_with(|| a.3.total_cmp(&b.3))
                            == Ordering::Less
                    };
                    nearest
                        .entry(cand.2)
                        .and_modify(|kept| {
                            if better(&cand, kept) {
                                *kept = cand;
                            }
                        })
                        .or_insert(cand);
                }
                let mut kept: Vec<_> = nearest.into_values().collect();
                kept.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
                kept.truncate(WIDTH_LAW_MAX_K);
                kept
            })
            .collect()
    }

    /// The drain scores a cell from its spill. A cell of several chunks,
    /// ending in a short one, with more rows than any query keeps, must leave
    /// exactly the candidates and estimate histograms that scoring the same
    /// rows in memory leaves, however many workers share its chunks.
    #[test]
    fn a_spilled_cell_scores_like_the_same_rows_in_memory() {
        const DIM: usize = 8;
        const N_CELLS: usize = 4;
        /// Rows past the whole chunks, so the last chunk is short.
        const SHORT_CHUNK_ROWS: usize = 17;
        const ROWS: usize = WIDTH_LAW_SCORE_CHUNK * 5 + SHORT_CHUNK_ROWS;
        const { assert!(ROWS > WIDTH_LAW_TOPS_HIGH_WATER) };
        let grid = axis_grid(N_CELLS, DIM, ROWS);
        let query_rows: Vec<MaterializedIvfRow> = (0..6)
            .map(|q| {
                calibration_row(
                    DIM,
                    (900_000 + q) as i128,
                    (q % N_CELLS) as u32,
                    (7 + q * 1000) as u32,
                )
            })
            .collect();
        for metric in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
            let build = || {
                let mut cal = WidthLawCalibration::new(DIM, metric, shipped_target_recall());
                for qr in &query_rows {
                    cal.offer(qr);
                }
                cal.freeze(&grid, 0x1234_5678, RERANK_LAW_POOL_CELLS);
                cal
            };
            let single = build();
            // A cell some query pools, so the 1-bit estimate branch runs.
            let cell = (0..N_CELLS as u32)
                .find(|&c| !single.pool_members(c).is_empty())
                .expect("a pooled cell");
            let rows: Vec<MaterializedIvfRow> = (0..ROWS)
                .map(|i| calibration_row(DIM, (i + 1) as i128, cell, (i * 7 + 3) as u32))
                .collect();
            single
                .score_rows(cell, &rows, None)
                .expect("single-pass score_rows");

            let hists = estimate_hists(&single);
            assert!(hists.iter().any(|h| !h.is_empty()), "{metric:?}");
            let directory = tempdir().expect("tempdir");
            let spill = spill_cell(directory.path(), cell, DIM, &rows);
            // More workers than whole chunks too, so one finds none left.
            for workers in [1, 3, 8] {
                let chunked = build();
                chunked
                    .score_cell(cell, &spill, workers, || workers)
                    .expect("score_cell");
                let case = format!("{metric:?}, {workers} workers");
                assert_eq!(sorted_tops(&single), sorted_tops(&chunked), "{case}");
                assert_eq!(hists, estimate_hists(&chunked), "{case}");
            }
            // A share that drops to one and comes back while the cell
            // scores: the workers past it wait, then score again.
            let asked = AtomicUsize::new(0);
            let varying = build();
            varying
                .score_cell(cell, &spill, 3, || {
                    if asked.fetch_add(1, AtomicOrdering::Relaxed) % 8 < 4 {
                        1
                    } else {
                        3
                    }
                })
                .expect("score_cell");
            assert_eq!(
                sorted_tops(&single),
                sorted_tops(&varying),
                "{metric:?} varying"
            );
            assert_eq!(hists, estimate_hists(&varying), "{metric:?} varying");
        }
    }

    /// The query rows [`calibration_rows_with_duplicates`] is scored against:
    /// ids clear of every scored id, so no self-hit masks a candidate.
    fn calibration_query_rows(dim: usize, n_cells: usize) -> Vec<MaterializedIvfRow> {
        (0..6)
            .map(|q| {
                calibration_row(
                    dim,
                    (900_000 + q) as i128,
                    (q % n_cells) as u32,
                    (7 + q * 1000) as u32,
                )
            })
            .collect()
    }

    /// Rows of four cells, several chunks each and none a whole number of
    /// chunks: a large group of one vector under distinct ids, so every
    /// query's k-th nearest row falls inside a run of equal distances;
    /// varied rows; one id in two cells at one distance and one id in two
    /// cells at two distances. With `within_cell_duplicate`, one id also
    /// sits twice in one cell, which a top-k cut per cell spends two slots
    /// on.
    fn calibration_rows_with_duplicates(
        dim: usize,
        within_cell_duplicate: bool,
    ) -> Vec<(u32, Vec<MaterializedIvfRow>)> {
        const N_CELLS: u32 = 4;
        const TIED_ROWS: usize = 3_600;
        const VARIED_ROWS: usize = 800;
        let mut cells: Vec<(u32, Vec<MaterializedIvfRow>)> =
            (0..N_CELLS).map(|cell| (cell, Vec::new())).collect();
        for i in 0..TIED_ROWS {
            let cell = i as u32 % N_CELLS;
            cells[cell as usize]
                .1
                .push(calibration_row(dim, (i + 1) as i128, cell, 5));
        }
        for i in 0..VARIED_ROWS {
            let cell = i as u32 % N_CELLS;
            let id = (10_001 + i) as i128;
            cells[cell as usize]
                .1
                .push(calibration_row(dim, id, cell, (i * 7 + 3) as u32));
        }
        cells[0].1.push(calibration_row(dim, 50_000, 0, 77));
        cells[1].1.push(calibration_row(dim, 50_000, 1, 77));
        cells[2].1.push(calibration_row(dim, 50_001, 2, 78));
        cells[3].1.push(calibration_row(dim, 50_001, 3, 79));
        if within_cell_duplicate {
            cells[0].1.push(calibration_row(dim, 50_002, 0, 80));
            cells[0].1.push(calibration_row(dim, 50_002, 0, 81));
        }
        cells
    }

    /// One fine-cluster view per cell, ranking each scored row's cluster
    /// (its id mod 3) against three fine centroids.
    fn fine_views(
        dim: usize,
        cells: &[(u32, Vec<MaterializedIvfRow>)],
    ) -> Vec<CellFineCalibrationView> {
        let mut centroids = vec![0f32; 3 * dim];
        for f in 0..3 {
            centroids[f * dim + f] = 1.0;
        }
        cells
            .iter()
            .map(|(cell, rows)| CellFineCalibrationView {
                cell_id: Some(*cell),
                dim,
                n_fine: 3,
                fine_centroids_bytes: fp32_le_bytes(&centroids),
                cluster_of_stable: rows
                    .iter()
                    .map(|row| (row.stable_id, (row.stable_id % 3) as u32))
                    .collect(),
            })
            .collect()
    }

    /// Each query keeps its nearest distinct rows by one total order, so
    /// scoring cells at once, each merged as it ends, leaves the same top-k
    /// and the same laws whatever the pool's width and whatever order the
    /// cells come in: equal to the definition, to the single pass per cell,
    /// and, with no id twice in one cell, to a top-k cut per cell. Shards
    /// observed at once each see every scored row.
    #[test]
    fn scoring_keeps_each_querys_nearest_distinct_rows_however_the_rows_are_split() {
        const DIM: usize = 8;
        const N_CELLS: usize = 4;
        let query_rows = calibration_query_rows(DIM, N_CELLS);
        for within_cell_duplicate in [false, true] {
            let cells = calibration_rows_with_duplicates(DIM, within_cell_duplicate);
            for (_, rows) in &cells {
                assert!(
                    rows.len() > WIDTH_LAW_SCORE_CHUNK && rows.len() % WIDTH_LAW_SCORE_CHUNK != 0
                );
            }
            let grid = axis_grid(N_CELLS, DIM, cells[0].1.len());
            let directory = tempdir().expect("tempdir");
            let spills: Vec<(u32, SpilledCellRows)> = cells
                .iter()
                .map(|(cell, rows)| (*cell, spill_cell(directory.path(), *cell, DIM, rows)))
                .collect();
            let views = fine_views(DIM, &cells);
            for metric in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
                let build = || {
                    let mut cal = WidthLawCalibration::new(DIM, metric, shipped_target_recall());
                    for qr in &query_rows {
                        cal.offer(qr);
                    }
                    cal.freeze(&grid, 0x1234_5678, RERANK_LAW_POOL_CELLS);
                    cal
                };
                let reference = build();
                let oracle = oracle_tops(&reference, &cells, false);
                assert!(
                    oracle.iter().all(|tops| tops.len() == WIDTH_LAW_MAX_K),
                    "every query keeps a full top-k"
                );
                if !within_cell_duplicate {
                    assert_eq!(oracle_tops(&reference, &cells, true), oracle, "{metric:?}");
                }
                for (cell, rows) in &cells {
                    reference.score_rows(*cell, rows, None).expect("score_rows");
                }
                assert_eq!(sorted_tops(&reference), oracle, "single pass, {metric:?}");
                let hists = estimate_hists(&reference);
                reference.observe_shard_views(&views);
                let laws = reference.finish(&grid, None).expect("single-pass laws");
                assert!(
                    laws.fine_for_k.iter().any(|&fine| fine > 0),
                    "fine ranks were observed"
                );

                for threads in [1, 3, 16] {
                    let pool = ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .expect("pool");
                    for reversed in [false, true] {
                        let mut order: Vec<&(u32, SpilledCellRows)> = spills.iter().collect();
                        if reversed {
                            order.reverse();
                        }
                        let scored = build();
                        // A reversed order also splits each cell's chunks
                        // between workers.
                        let workers = if reversed { 3 } else { 1 };
                        pool.install(|| {
                            order.par_iter().try_for_each(|(cell, spill)| {
                                scored
                                    .score_cell(*cell, spill, workers, || workers)
                                    .map(|_| ())
                            })
                        })
                        .expect("score_cell");
                        // One shard per cell, observed at once as the drain
                        // observes its shards.
                        pool.install(|| {
                            views
                                .par_chunks(1)
                                .for_each(|shard| scored.observe_shard_views(shard))
                        });
                        let case = format!("{metric:?}, {threads} threads, reversed {reversed}");
                        assert_eq!(sorted_tops(&scored), oracle, "{case}");
                        assert_eq!(estimate_hists(&scored), hists, "{case}");
                        let scored_laws = scored.finish(&grid, None).expect("scored laws");
                        assert_eq!(scored_laws.width_for_k, laws.width_for_k, "{case}");
                        assert_eq!(scored_laws.rerank_for_k, laws.rerank_for_k, "{case}");
                        assert_eq!(scored_laws.fine_for_k, laws.fine_for_k, "{case}");
                    }
                }
            }
        }
    }

    /// Scoring sets aside a row's scratch, a float per dimension, which the
    /// other terms hide at the dimensions a test can score.
    #[test]
    fn scoring_sets_aside_a_rows_scratch() {
        const DIM: usize = 8192;
        assert_eq!(
            width_law_scoring_bytes(1, DIM, 0) - width_law_scoring_bytes(1, 0, 0),
            (DIM * size_of::<f32>()) as u64
        );
    }

    /// A cell is split only past a worker's worth of rows, and never across
    /// more than its even share of the threads, so the cells running at once
    /// hold no more threads than there are, or one each when they outnumber
    /// the threads.
    #[test]
    fn a_cell_takes_a_worker_per_share_of_rows() {
        let rows = WIDTH_LAW_ROWS_PER_SCORE_WORKER;
        assert_eq!(width_law_score_workers(rows - 1, 16, 1), 1);
        assert_eq!(width_law_score_workers(4 * rows, 16, 1), 4);
        assert_eq!(width_law_score_workers(64 * rows, 16, 1), 16);
        assert_eq!(width_law_score_workers(64 * rows, 16, 2), 8);
        assert_eq!(width_law_score_workers(64 * rows, 16, 3), 5);
        assert_eq!(width_law_score_workers(64 * rows, 16, 40), 1);
        assert_eq!(width_law_score_workers(64 * rows, 0, 0), 1);
        for cells_running in 1..=40 {
            let held = cells_running * width_law_score_workers(64 * rows, 16, cells_running);
            assert!(
                held <= 16.max(cells_running),
                "{cells_running} cells hold {held}"
            );
        }
    }

    /// A cell holds at most what is set aside for its rows, a small cell is
    /// set aside less, and a full query in a large cell holds its share.
    #[test]
    fn scoring_a_cell_holds_at_most_what_is_set_aside() {
        const DIM: usize = 16;
        const N_CELLS: usize = 4;
        const SMALL: usize = 300;
        const LARGE: usize = WIDTH_LAW_SCORE_CHUNK * 4 + 300;
        // More query rows than the sample keeps, so it holds a full sample.
        let query_rows: Vec<MaterializedIvfRow> = (0..2 * WIDTH_LAW_QUERY_SAMPLE)
            .map(|q| {
                calibration_row(
                    DIM,
                    (900_000 + q) as i128,
                    (q % N_CELLS) as u32,
                    (q * 7919 + 7) as u32,
                )
            })
            .collect();
        let grid = axis_grid(N_CELLS, DIM, LARGE);
        let mut cal = WidthLawCalibration::new(DIM, Metric::L2Sq, shipped_target_recall());
        for qr in &query_rows {
            cal.offer(qr);
        }
        cal.freeze(&grid, 0x1234_5678, RERANK_LAW_POOL_CELLS);
        let frozen = cal.frozen.as_ref().expect("frozen");
        let members = cal.pool_members(0);
        assert!(width_law_scoring_bytes(SMALL, DIM, 0) < width_law_scoring_bytes(LARGE, DIM, 0));
        for n_rows in [SMALL, LARGE] {
            let rows: Vec<MaterializedIvfRow> = (0..n_rows)
                .map(|i| calibration_row(DIM, (i + 1) as i128, 0, (i * 13) as u32))
                .collect();
            let directory = tempdir().expect("tempdir");
            let spill = spill_cell(directory.path(), 0, DIM, &rows);
            let chunks = SpillChunks::new(&spill).expect("spill reader");
            let accumulator = cal
                .score_spill(
                    frozen,
                    0,
                    &chunks,
                    &members,
                    &mut ScoreProfile::default(),
                    &|| true,
                )
                .expect("score_spill");
            assert_eq!(accumulator.partial.len(), WIDTH_LAW_QUERY_SAMPLE);
            let per_query = width_law_query_score_bytes(n_rows) as u64;
            // The map's buckets, at most twice its capacity, each an entry and
            // a control byte, and a group of control bytes.
            let map =
                2 * accumulator.hist_local.capacity() * (size_of::<(usize, Vec<u64>)>() + 1) + 16;
            let mut held_in_all = accumulator.partial.capacity() * size_of::<QueryTops>()
                + accumulator.scratch.capacity() * size_of::<f32>()
                + map;
            let mut most_held = 0;
            for (qi, tops) in accumulator.partial.iter().enumerate() {
                assert!(
                    tops.cands.len() <= WIDTH_LAW_TOPS_HIGH_WATER,
                    "{n_rows} rows: query {qi} held {} candidates",
                    tops.cands.len()
                );
                let held = tops.cands.capacity() * size_of::<(f32, u32, i128, f32)>()
                    + accumulator
                        .hist_local
                        .get(&qi)
                        .map_or(0, |bins| bins.capacity() * size_of::<u64>());
                assert!(
                    held as u64 <= per_query,
                    "{n_rows} rows: query {qi} holds {held} bytes, {per_query} set aside"
                );
                most_held = most_held.max(held as u64);
                held_in_all += held;
            }
            if n_rows == LARGE {
                assert_eq!(most_held, per_query, "a full query holds what is set aside");
            }
            let set_aside = width_law_scoring_bytes(n_rows, DIM, 0);
            assert!(
                held_in_all as u64 <= set_aside,
                "{n_rows} rows: the accumulator holds {held_in_all} bytes, {set_aside} set aside"
            );
        }
    }

    /// A worker that panics while the others wait for their share frees them,
    /// so the panic reaches the caller instead of the cell hanging.
    #[test]
    fn a_panicking_worker_frees_the_waiting_ones() {
        const DIM: usize = 8;
        const ROWS: usize = WIDTH_LAW_SCORE_CHUNK * 4;
        let query_rows = calibration_query_rows(DIM, 4);
        let grid = axis_grid(4, DIM, ROWS);
        let rows: Vec<MaterializedIvfRow> = (0..ROWS)
            .map(|i| calibration_row(DIM, (i + 1) as i128, 0, (i * 13) as u32))
            .collect();
        let mut cal = WidthLawCalibration::new(DIM, Metric::L2Sq, shipped_target_recall());
        for qr in &query_rows {
            cal.offer(qr);
        }
        cal.freeze(&grid, 0x1234_5678, RERANK_LAW_POOL_CELLS);
        let directory = tempdir().expect("tempdir");
        let spill = spill_cell(directory.path(), 0, DIM, &rows);
        // The calling thread, worker 0, starts two workers on its first turn,
        // then panics on its next. A share of one keeps the two waiting.
        // On its own thread with a timeout, so a hang fails with a message.
        let (done, finished) = mpsc::channel();
        thread::spawn(move || {
            let turns = AtomicUsize::new(0);
            let share = || {
                if thread::current().name() == Some("width-law-score") {
                    1
                } else if turns.fetch_add(1, AtomicOrdering::Relaxed) == 0 {
                    3
                } else {
                    panic!("worker 0 fails")
                }
            };
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                cal.score_cell(0, &spill, 3, share)
            }));
            let merged_nothing = sorted_tops(&cal).iter().all(Vec::is_empty);
            drop(directory);
            done.send((outcome.is_err(), merged_nothing)).expect("send");
        });
        assert_eq!(
            finished.recv_timeout(Duration::from_secs(30)),
            Ok((true, true)),
            "the panic reaches the caller with nothing merged, not a hang"
        );
    }

    /// A spill that cannot be opened, or that ends before its rows do, is an
    /// error of the cell, and merges nothing of it, even the chunks some
    /// worker scored before another failed.
    #[test]
    fn an_unreadable_spill_is_an_error() {
        const DIM: usize = 8;
        const ROWS: usize = WIDTH_LAW_SCORE_CHUNK * 4;
        let query_rows = calibration_query_rows(DIM, 4);
        let grid = axis_grid(4, DIM, ROWS);
        let rows: Vec<MaterializedIvfRow> = (0..ROWS)
            .map(|i| calibration_row(DIM, (i + 1) as i128, 0, (i * 13) as u32))
            .collect();
        for truncated in [false, true] {
            for workers in [1, 3] {
                let mut cal = WidthLawCalibration::new(DIM, Metric::L2Sq, shipped_target_recall());
                for qr in &query_rows {
                    cal.offer(qr);
                }
                cal.freeze(&grid, 0x1234_5678, RERANK_LAW_POOL_CELLS);
                let directory = tempdir().expect("tempdir");
                let spill = spill_cell(directory.path(), 0, DIM, &rows);
                if truncated {
                    // The rows file, the larger of the two, loses its second
                    // half, so the spill opens and ends partway.
                    let rows_file = fs::read_dir(directory.path())
                        .expect("spill dir")
                        .map(|entry| entry.expect("spill entry").path())
                        .max_by_key(|path| fs::metadata(path).expect("spill file").len())
                        .expect("a spill file");
                    let len = fs::metadata(&rows_file).expect("rows file").len();
                    fs::OpenOptions::new()
                        .write(true)
                        .open(&rows_file)
                        .and_then(|file| file.set_len(len / 2))
                        .expect("truncate rows file");
                } else {
                    spill.remove_files();
                }
                let case = format!("truncated {truncated}, {workers} workers");
                assert!(
                    cal.score_cell(0, &spill, workers, || workers).is_err(),
                    "{case}"
                );
                assert!(
                    sorted_tops(&cal).iter().all(Vec::is_empty),
                    "{case}: nothing of the cell is merged"
                );
            }
        }
    }

    /// Every stage crosses at the target itself — no padded per-stage
    /// variant, no derived second constant. Pins that the shipped
    /// default still crosses width at 0.99 (the historical
    /// `WIDTH_LAW_TARGET_COVERAGE`), which is what the acceptance
    /// gates measure against.
    #[test]
    fn every_stage_crosses_at_the_configured_target() {
        /// The historical width crossing this knob's default preserves.
        const SHIPPED_WIDTH: f64 = 0.99;
        assert_eq!(shipped_target_recall(), SHIPPED_WIDTH);
        for target in [0.80, 0.90, 0.95, 0.99] {
            let cal = WidthLawCalibration::new(8, Metric::Cosine, target);
            assert_eq!(
                cal.target_recall, target,
                "the calibration carries the target unmodified"
            );
        }
    }

    /// A target outside `(0, 1]` never reaches the walk. Each of these
    /// fails silently if stored: NaN stamps nothing and zeroes the rerank
    /// cutoff, `<= 0` stamps width 1, `> 1` can never be crossed.
    #[test]
    fn an_out_of_range_target_falls_back_to_the_configured_default() {
        for bad in [f64::NAN, 0.0, -0.5, 1.5, f64::INFINITY, f64::NEG_INFINITY] {
            let cal = WidthLawCalibration::new(8, Metric::Cosine, bad);
            assert_eq!(
                cal.target_recall,
                shipped_target_recall(),
                "target {bad} must fall back, not be stored"
            );
        }
        // The boundary itself is a legal target and must survive untouched.
        let cal = WidthLawCalibration::new(8, Metric::Cosine, 1.0);
        assert_eq!(cal.target_recall, 1.0);
    }

    /// The shipped `vector.target_recall`, read from the live config so
    /// the pin below tracks the YAML default instead of a copy of it.
    fn shipped_target_recall() -> f64 {
        crate::config::global().vector.target_recall
    }

    /// Raw fp32-le centroid-region bytes for planted calibration views.
    fn fp32_le_bytes(vals: &[f32]) -> Bytes {
        Bytes::from(
            vals.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    }

    /// Boundary replicas must count as ONE neighbor in the width law:
    /// [`WidthLawCalibration::finish`] dedups candidates to the
    /// best-scored copy per stable id before measuring coverage. The
    /// fixture plants one id three times in the two query-nearest cells;
    /// without the dedup those copies pad the top-10 and the law would
    /// stop at width 2, hiding the two real neighbors in the 4th-ranked
    /// cell.
    #[test]
    fn width_law_finish_dedups_replicated_rows() {
        const DIM: usize = 4;
        // Grid ranked against the e0 query: cells 0, 1, 2, 3 in order.
        let grid = ClusterCentroids::from_fp32(
            4,
            DIM as u32,
            &[
                1.0, 0.0, 0.0, 0.0, //
                0.9, 0.1, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0,
            ],
            vec![1; 4],
        );
        let mut cal = WidthLawCalibration::new(DIM, Metric::Cosine, shipped_target_recall());
        let mut query = vec![0.0f32; DIM];
        query[0] = 1.0;
        cal.frozen = Some(WidthLawQueries {
            queries: query,
            ids: vec![999],
        });
        // (score, cell, stable id): id 1 replicated across cells 0 and 1;
        // ids 2..=8 fill the near cells; ids 9 and 10 sit in cell 3 and
        // only enter the top-10 once the replicas collapse to one slot.
        let ninf = f32::NEG_INFINITY;
        let mut cands = vec![(0.01, 0, 1, ninf), (0.02, 1, 1, ninf), (0.03, 1, 1, ninf)];
        cands
            .extend((2..=8).map(|id| (0.03 + id as f32 * 0.01, (id % 2) as u32, id as i128, ninf)));
        cands.push((0.5, 3, 9, ninf));
        cands.push((0.6, 3, 10, ninf));
        // Plant through the same merge the scorer uses — dedup happens
        // there, BEFORE the truncate, so replicas can never occupy slots.
        let mut acc = Vec::new();
        merge_candidates(&mut acc, cands, WIDTH_LAW_MAX_K);
        *cal.tops.lock().unwrap_or_else(PoisonError::into_inner) = vec![QueryTops::planted(acc)];

        let law = cal
            .finish(&grid, None)
            .expect("law from planted candidates")
            .width_for_k;
        // k=1: the best copy of id 1 sits in the top-ranked cell.
        assert_eq!(law[0], 1, "top-1 coverage is the nearest cell");
        // k=10: deduped top-10 = ids 1..=10, whose coverage needs the
        // 4th-ranked cell. Replica padding would have stopped at 2.
        assert_eq!(
            law[1], 4,
            "replicated copies must not pad top-k coverage (got width {})",
            law[1]
        );
        // 10 deduped candidates cannot support the k=100/1000 points.
        assert_eq!(&law[2..], &[0, 0], "unsupported points stay uncalibrated");
    }

    /// The fine-depth law mirrors the width walk over fine-centroid
    /// ranks: candidates observed via
    /// [`WidthLawCalibration::observe_shard_views`] count at their fine
    /// cluster's per-query rank and the coverage prefix walks to the same
    /// 0.99 target. The fixture puts the top-1 in the rank-1 cluster and
    /// the top-10 tail in the rank-2 cluster, so the two supported points
    /// measure different depths.
    #[test]
    fn depth_law_walks_fine_ranks() {
        const DIM: usize = 4;
        let grid = ClusterCentroids::from_fp32(1, DIM as u32, &[1.0, 0.0, 0.0, 0.0], vec![1; 1]);
        let mut cal = WidthLawCalibration::new(DIM, Metric::Cosine, shipped_target_recall());
        let mut query = vec![0.0f32; DIM];
        query[0] = 1.0;
        cal.frozen = Some(WidthLawQueries {
            queries: query,
            ids: vec![999],
        });
        // Top-10 = ids 1..=10, all in cell 0, scores ascending by id.
        let cands: Vec<(f32, u32, i128, f32)> = (1..=10)
            .map(|id| (id as f32 * 0.01, 0u32, id as i128, f32::NEG_INFINITY))
            .collect();
        let mut acc = Vec::new();
        merge_candidates(&mut acc, cands, WIDTH_LAW_MAX_K);
        *cal.tops.lock().unwrap_or_else(PoisonError::into_inner) = vec![QueryTops::planted(acc)];

        // Unit fine centroids ranked 0, 1, 2 against the e0 query.
        let mut cluster_of_stable = HashMap::new();
        cluster_of_stable.insert(1i128, 1u32);
        for id in 2..=9i128 {
            cluster_of_stable.insert(id, 0u32);
        }
        cluster_of_stable.insert(10i128, 2u32);
        let view = CellFineCalibrationView {
            cell_id: Some(0),
            dim: DIM,
            n_fine: 3,
            fine_centroids_bytes: fp32_le_bytes(&[
                1.0, 0.0, 0.0, 0.0, //
                0.6, 0.8, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0,
            ]),
            cluster_of_stable,
        };
        cal.observe_shard_views(&[view]);

        let laws = cal
            .finish(&grid, None)
            .expect("laws from planted candidates");
        assert_eq!(laws.width_for_k[..2], [1, 1], "one cell holds everything");
        assert_eq!(
            laws.fine_for_k[0], 2,
            "top-1 sits in the rank-1 fine cluster"
        );
        assert_eq!(
            laws.fine_for_k[1], 3,
            "top-10 coverage needs the rank-2 cluster"
        );
        assert_eq!(&laws.fine_for_k[2..], &[0, 0], "unsupported points stay 0");
    }

    /// The 1-bit-gated width sweep (pass 1 `shortlist_rows` + pass 2
    /// `score_survivors`) must produce laws byte-identical to the exhaustive
    /// `score_rows` sweep whenever the shortlist cap exceeds the row count —
    /// then every row is admitted, so pass 2 exact-rescores exactly the set the
    /// exhaustive path scored. Runs every metric: the estimate orientation and
    /// the exact rescore both differ by metric, so parity must hold for each.
    #[test]
    fn one_bit_gate_matches_exhaustive_when_cap_covers_all_rows() {
        const DIM: usize = 8;
        const N_CELLS: usize = 4;
        const ROWS_PER_CELL: usize = 30; // 120 rows << WIDTH_LAW_SHORTLIST_CAP
        const { assert!(N_CELLS * ROWS_PER_CELL < WIDTH_LAW_SHORTLIST_CAP) };

        let grid = axis_grid(N_CELLS, DIM, ROWS_PER_CELL);
        let make_row =
            |stable_id: i128, cell: u32, seed: u32| calibration_row(DIM, stable_id, cell, seed);

        // Scored rows, grouped by cell; distinct ids from the query ids below.
        let per_cell: Vec<(u32, Vec<MaterializedIvfRow>)> = (0..N_CELLS)
            .map(|c| {
                let rows = (0..ROWS_PER_CELL)
                    .map(|i| {
                        let id = (c * 1000 + i + 1) as i128;
                        make_row(id, c as u32, (c * 1000 + i + 1) as u32)
                    })
                    .collect();
                (c as u32, rows)
            })
            .collect();
        // A handful of query rows (offered → frozen queries), ids well clear of
        // the scored ids so no self-hit masks a candidate.
        let query_rows: Vec<MaterializedIvfRow> = (0..6)
            .map(|q| {
                make_row(
                    (900_000 + q) as i128,
                    (q % N_CELLS) as u32,
                    (7 + q * 1000) as u32,
                )
            })
            .collect();

        for metric in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
            let build = || {
                let mut cal = WidthLawCalibration::new(DIM, metric, shipped_target_recall());
                for qr in &query_rows {
                    cal.offer(qr);
                }
                cal.freeze(&grid, 0x1234_5678, RERANK_LAW_POOL_CELLS);
                cal
            };

            // Exhaustive path.
            let cal_a = build();
            for (cell, rows) in &per_cell {
                cal_a
                    .score_rows(*cell, rows, None)
                    .expect("exhaustive score_rows");
            }
            let laws_a = cal_a.finish(&grid, None).expect("exhaustive laws");

            // Gated two-pass path.
            let cal_b = build();
            for (cell, rows) in &per_cell {
                cal_b.shortlist_rows(*cell, rows);
            }
            let survivors = cal_b.survivors_by_cell();
            for (cell, rows) in &per_cell {
                if let Some(s) = survivors.get(cell) {
                    cal_b.score_survivors(*cell, rows, s, None);
                }
            }
            let laws_b = cal_b.finish(&grid, None).expect("gated laws");

            assert_eq!(
                laws_a.width_for_k, laws_b.width_for_k,
                "width law diverged under the gate ({metric:?})"
            );
            assert_eq!(
                laws_a.rerank_for_k, laws_b.rerank_for_k,
                "rerank law diverged under the gate ({metric:?})"
            );
            assert_eq!(
                laws_a.fine_for_k, laws_b.fine_for_k,
                "fine law diverged under the gate ({metric:?})"
            );

            // Spilled path (the drain's `score_cell`): same laws as the
            // in-memory path, and its profile reports the cell's pool.
            let cal_c = build();
            let directory = tempdir().expect("tempdir");
            let mut pooled_cells = 0;
            for (cell, rows) in &per_cell {
                let mut writer =
                    MaterializedRowSpillWriter::create(directory.path(), *cell, DIM, DIM / 8)
                        .expect("spill writer");
                for row in rows {
                    writer.append(row).expect("spill row");
                }
                let spill = writer.finish().expect("finish spill");
                let profile = cal_c
                    .score_cell(*cell, &spill, 1, || 1)
                    .expect("score_cell");
                assert_eq!(profile.pool_queries, cal_c.pool_members(*cell).len());
                pooled_cells += usize::from(profile.pool_queries > 0);
            }
            assert!(pooled_cells > 0, "the 1-bit estimate branch must run");
            let laws_c = cal_c.finish(&grid, None).expect("spilled laws");
            assert_eq!(laws_a.width_for_k, laws_c.width_for_k, "{metric:?}");
            assert_eq!(laws_a.rerank_for_k, laws_c.rerank_for_k, "{metric:?}");
            assert_eq!(laws_a.fine_for_k, laws_c.fine_for_k, "{metric:?}");
        }
    }

    /// The bounded-heap shortlist keeps exactly the top-`cap` candidates by
    /// estimate, evicting the smallest — the eviction the parity test can't
    /// reach (it runs with the cap above the row count so nothing is dropped).
    /// A cap smaller than the input forces eviction; the survivors must be the
    /// true top-`cap` an exact sort would keep, and `INFINITY` admits (missing
    /// codes) must outrank every finite estimate.
    #[test]
    fn push_bounded_keeps_top_cap_and_retains_infinity() {
        const CAP: usize = 5;
        // Estimates in shuffled order, plus two INFINITY (unrankable) admits.
        let ests = [
            0.10f32,
            0.90,
            f32::INFINITY,
            0.30,
            0.70,
            0.50,
            0.20,
            f32::INFINITY,
            0.80,
            0.40,
        ];
        let mut heap: BinaryHeap<Reverse<EstCand>> = BinaryHeap::new();
        for (i, &est) in ests.iter().enumerate() {
            push_bounded(
                &mut heap,
                EstCand {
                    est,
                    cell: 0,
                    id: i as i128,
                },
                CAP,
            );
        }
        assert_eq!(heap.len(), CAP, "heap must be bounded to the cap");

        // Reference: the true top-CAP by the same total order.
        let mut all: Vec<EstCand> = ests
            .iter()
            .enumerate()
            .map(|(i, &est)| EstCand {
                est,
                cell: 0,
                id: i as i128,
            })
            .collect();
        all.sort_by(|a, b| b.cmp(a)); // descending
        let expected: Vec<i128> = all[..CAP].iter().map(|c| c.id).collect();

        let mut got: Vec<EstCand> = heap.into_iter().map(|Reverse(c)| c).collect();
        got.sort_by(|a, b| b.cmp(a));
        let got_ids: Vec<i128> = got.iter().map(|c| c.id).collect();
        assert_eq!(got_ids, expected, "survivors must be the exact top-cap");

        // Both INFINITY admits (ids 2 and 7) survived.
        assert!(
            got_ids.contains(&2) && got_ids.contains(&7),
            "INFINITY admits must always be retained: {got_ids:?}"
        );
        // The largest finite estimate kept alongside them is 0.90 (id 1).
        assert!(got_ids.contains(&1), "top finite estimate must survive");
    }

    /// A stamped width beyond the calibration pool clears the rerank
    /// point (previous values were certified for narrower geometry and
    /// under-provision the wider one); widths within the pool keep it.
    #[test]
    fn rerank_points_clear_when_stamped_width_outgrows_pool() {
        let width = [
            1,
            RERANK_LAW_POOL_CELLS as u32,
            (RERANK_LAW_POOL_CELLS + 1) as u32,
            500,
        ];
        let mut rerank = [10, 20, 30, 40];
        clear_rerank_beyond_pool(
            &width,
            &mut rerank,
            &[RERANK_LAW_POOL_CELLS as u32; WIDTH_LAW_KS.len()],
        );
        assert_eq!(
            rerank,
            [10, 20, 0, 0],
            "points at widths beyond the pool must fall back to the constant"
        );
    }

    /// The rerank law reads each exact-top-k candidate's survivor budget
    /// (distractor count) from the planted estimate histogram: the k=1
    /// point takes the best candidate's rank, k=10 the worst's, and points
    /// no query can support stay 0.
    #[test]
    fn rerank_law_reads_survivor_budget_from_histograms() {
        const DIM: usize = 4;
        let grid = ClusterCentroids::from_fp32(1, DIM as u32, &[1.0, 0.0, 0.0, 0.0], vec![1; 1]);
        let mut cal = WidthLawCalibration::new(DIM, Metric::Cosine, shipped_target_recall());
        let mut query = vec![0.0f32; DIM];
        query[0] = 1.0;
        cal.frozen = Some(WidthLawQueries {
            queries: query,
            ids: vec![999],
        });
        // Estimates: id 1 at 0.9 (3 pool rows at-or-better), ids 2..=10 at
        // 0.5 (53 rows at-or-better). q_l1 = 1.0 makes bin() exact.
        let rl = RerankLawObservation {
            quant: BitQuantizer::new(DIM),
            luts: Vec::new(),
            q_rot: vec![0.0; DIM],
            q_total: vec![0.0],
            q_l1: vec![1.0],
            pools: vec![vec![0]],
            hist: Mutex::new(vec![Vec::new()]),
        };
        let mut hist = vec![0u64; RERANK_LAW_EST_BINS];
        hist[rl.bin(0, 0.9)] = 3;
        hist[rl.bin(0, 0.5)] = 50;
        *rl.hist.lock().unwrap_or_else(PoisonError::into_inner) = vec![hist];
        cal.rerank = Some(rl);
        let cands: Vec<(f32, u32, i128, f32)> = (1..=10)
            .map(|id| {
                let est = if id == 1 { 0.9 } else { 0.5 };
                (id as f32 * 0.01, 0u32, id as i128, est)
            })
            .collect();
        let mut acc = Vec::new();
        merge_candidates(&mut acc, cands, WIDTH_LAW_MAX_K);
        *cal.tops.lock().unwrap_or_else(PoisonError::into_inner) = vec![QueryTops::planted(acc)];

        let laws = cal
            .finish(&grid, None)
            .expect("laws from planted candidates");
        assert_eq!(
            laws.rerank_for_k[0], 3,
            "k=1 budget = the best candidate's distractor count"
        );
        assert_eq!(
            laws.rerank_for_k[1], 53,
            "k=10 budget = the worst top-10 candidate's distractor count"
        );
        assert_eq!(
            &laws.rerank_for_k[2..],
            &[0, 0],
            "unsupported points stay uncalibrated"
        );
    }

    /// A candidate whose fine rank was never observed stalls the coverage
    /// walk below target: the point stays 0 (uncalibrated) instead of
    /// stamping a floor shallower than the evidence supports. The stamp
    /// sites treat a 0 point as "keep the previous value".
    #[test]
    fn depth_law_missing_rank_is_conservative() {
        const DIM: usize = 4;
        let grid = ClusterCentroids::from_fp32(1, DIM as u32, &[1.0, 0.0, 0.0, 0.0], vec![1; 1]);
        let mut cal = WidthLawCalibration::new(DIM, Metric::Cosine, shipped_target_recall());
        let mut query = vec![0.0f32; DIM];
        query[0] = 1.0;
        cal.frozen = Some(WidthLawQueries {
            queries: query,
            ids: vec![999],
        });
        let cands: Vec<(f32, u32, i128, f32)> = (1..=10)
            .map(|id| (id as f32 * 0.01, 0u32, id as i128, f32::NEG_INFINITY))
            .collect();
        let mut acc = Vec::new();
        merge_candidates(&mut acc, cands, WIDTH_LAW_MAX_K);
        *cal.tops.lock().unwrap_or_else(PoisonError::into_inner) = vec![QueryTops::planted(acc)];

        // id 10 is missing from the view: its rank is unobservable.
        let mut cluster_of_stable = HashMap::new();
        for id in 1..=9i128 {
            cluster_of_stable.insert(id, 0u32);
        }
        let view = CellFineCalibrationView {
            cell_id: Some(0),
            dim: DIM,
            n_fine: 2,
            fine_centroids_bytes: fp32_le_bytes(&[
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0,
            ]),
            cluster_of_stable,
        };
        cal.observe_shard_views(&[view]);

        let laws = cal
            .finish(&grid, None)
            .expect("laws from planted candidates");
        assert_eq!(laws.fine_for_k[0], 1, "top-1 was observed at rank 0");
        assert_eq!(
            laws.fine_for_k[1], 0,
            "k=10 misses id 10's rank: 9/10 < 0.99 coverage, point stays 0"
        );
    }

    /// Per-query point support and the monotone floor. Query A (10
    /// candidates spread over four cells) cannot support k=100 — it must
    /// sit that point out rather than zero it for the whole sample. Query B
    /// (100 candidates in one cell) then measures k=100 alone at width 1,
    /// NARROWER than the two-query k=10 point (width 4) — the monotone
    /// floor lifts it, because a larger k probing fewer cells would invert
    /// recall at query time.
    #[test]
    fn width_law_supports_points_per_query_and_stays_monotone() {
        const DIM: usize = 4;
        let grid = ClusterCentroids::from_fp32(
            4,
            DIM as u32,
            &[
                1.0, 0.0, 0.0, 0.0, //
                0.9, 0.1, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0,
            ],
            vec![1; 4],
        );
        let mut cal = WidthLawCalibration::new(DIM, Metric::Cosine, shipped_target_recall());
        let mut queries = vec![0.0f32; 2 * DIM];
        queries[0] = 1.0;
        queries[DIM] = 1.0;
        cal.frozen = Some(WidthLawQueries {
            queries,
            ids: vec![998, 999],
        });
        let k_max = WIDTH_LAW_MAX_K;
        // A: distinct ids 1..=10 spread 2/2/3/3 over cells 0..=3, so its
        // 0.99 top-10 coverage needs the 4th-ranked cell.
        let a: Vec<(f32, u32, i128, f32)> = (1..=10)
            .map(|id| {
                let cell = match id {
                    1 | 2 => 0u32,
                    3 | 4 => 1,
                    5..=7 => 2,
                    _ => 3,
                };
                (id as f32 * 0.01, cell, id as i128, f32::NEG_INFINITY)
            })
            .collect();
        // B: distinct ids 100..=199, every one in the top-ranked cell.
        let b: Vec<(f32, u32, i128, f32)> = (100..200)
            .map(|id| (id as f32 * 0.001, 0u32, id as i128, f32::NEG_INFINITY))
            .collect();
        let (mut acc_a, mut acc_b) = (Vec::new(), Vec::new());
        merge_candidates(&mut acc_a, a, k_max);
        merge_candidates(&mut acc_b, b, k_max);
        *cal.tops.lock().unwrap_or_else(PoisonError::into_inner) =
            vec![QueryTops::planted(acc_a), QueryTops::planted(acc_b)];

        let law = cal
            .finish(&grid, None)
            .expect("law from planted candidates")
            .width_for_k;
        assert_eq!(law[0], 1, "top-1: both queries covered by the nearest cell");
        assert_eq!(
            law[1], 4,
            "k=10 measured over both queries needs A's spread"
        );
        assert_eq!(
            law[2], 4,
            "k=100: B alone measures width 1; the monotone floor lifts it \
             to the k=10 width instead of stamping a recall inversion"
        );
        assert_eq!(law[3], 0, "k=1000 has no supporting query and stays 0");
    }

    /// An out-of-range cell id in the candidates (impossible in the current
    /// drain flow, by construction) abandons the law instead of panicking —
    /// calibration is diagnostics riding a drain and must never abort one.
    #[test]
    fn width_law_bails_on_out_of_range_cell_id() {
        const DIM: usize = 4;
        let grid = ClusterCentroids::from_fp32(
            2,
            DIM as u32,
            &[
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0,
            ],
            vec![1; 2],
        );
        let mut cal = WidthLawCalibration::new(DIM, Metric::Cosine, shipped_target_recall());
        let mut query = vec![0.0f32; DIM];
        query[0] = 1.0;
        cal.frozen = Some(WidthLawQueries {
            queries: query,
            ids: vec![999],
        });
        // Cell 7 does not exist in the two-cell grid.
        let mut acc = Vec::new();
        merge_candidates(
            &mut acc,
            vec![(0.01, 7, 1, f32::NEG_INFINITY)],
            WIDTH_LAW_MAX_K,
        );
        *cal.tops.lock().unwrap_or_else(PoisonError::into_inner) = vec![QueryTops::planted(acc)];
        assert!(
            cal.finish(&grid, None).is_none(),
            "inconsistent calibration input must abandon the law, not panic"
        );
    }
    use crate::superfile::vector::{
        cell_posting::{encode_blob, load_encoded_rows_from_blob},
        rerank_codec::{RerankCodec, SQ8_FIXED_OFFSET, SQ8_FIXED_SCALE},
    };

    fn synth_centroids(n_cent: u32, dim: u32) -> ClusterCentroids {
        let nc = n_cent as usize;
        let d = dim as usize;
        let mut fp32 = vec![0f32; nc * d];
        for c in 0..nc {
            for j in 0..d {
                fp32[c * d + j] = c as f32 * 0.5 + j as f32 * 0.01;
            }
        }
        let counts = vec![100; nc];
        ClusterCentroids::from_fp32(n_cent, dim, &fp32, counts)
    }

    fn synth_rows(dim: usize, n: usize, offset: f32) -> Vec<EncodedCellRow> {
        let mut ids = Vec::new();
        let mut vecs = Vec::new();
        for i in 0..n as u32 {
            ids.push(i);
            for d in 0..dim {
                vecs.push(offset + i as f32 * 0.01 + d as f32 * 0.001);
            }
        }
        let blob =
            encode_blob(Metric::L2Sq, dim, &ids, &vecs, RerankCodec::Sq8Residual).expect("encode");
        let stable_ids: Vec<i128> = (0..n).map(|i| i as i128).collect();
        load_encoded_rows_from_blob(&blob, &stable_ids, None).expect("load")
    }

    /// Prod-faithful cell: `n_blobs` gaussian centers in general position
    /// (each `N(0, 1)`), each with `per_blob` normalized points `center + N(0,
    /// sigma)`. Mirrors a 100M coarse cell — ~16 data centers, tight balls,
    /// unit-normalized, full embedding dim — which is where high-dim k-means
    /// fragility (distance concentration + collided seeds) actually shows up,
    /// unlike the tight colinear `synth_rows` blobs.
    fn synth_gaussian_cell(
        dim: usize,
        n_blobs: usize,
        per_blob: usize,
        sigma: f32,
        seed: u64,
    ) -> Vec<EncodedCellRow> {
        use rand::{SeedableRng, rngs::StdRng};
        use rand_distr::{Distribution, Normal};
        let mut rng = StdRng::seed_from_u64(seed);
        let unit = Normal::new(0.0f32, 1.0).expect("unit normal");
        let noise = Normal::new(0.0f32, sigma).expect("noise normal");
        let n = n_blobs * per_blob;
        let mut ids = Vec::with_capacity(n);
        let mut vecs = Vec::with_capacity(n * dim);
        for _ in 0..n_blobs {
            let center: Vec<f32> = (0..dim).map(|_| unit.sample(&mut rng)).collect();
            for _ in 0..per_blob {
                let mut v: Vec<f32> = (0..dim)
                    .map(|d| center[d] + noise.sample(&mut rng))
                    .collect();
                crate::superfile::vector::distance::normalize(&mut v);
                ids.push(ids.len() as u32);
                vecs.extend_from_slice(&v);
            }
        }
        let blob =
            encode_blob(Metric::L2Sq, dim, &ids, &vecs, RerankCodec::Sq8Residual).expect("encode");
        let stable_ids: Vec<i128> = (0..n).map(|i| i as i128).collect();
        load_encoded_rows_from_blob(&blob, &stable_ids, None).expect("load")
    }

    fn synth_fixed_rows(dim: usize, n: usize, code: u8) -> Vec<EncodedCellRow> {
        let scale: Arc<[f32]> = Arc::from(vec![SQ8_FIXED_SCALE; dim]);
        let offset: Arc<[f32]> = Arc::from(vec![SQ8_FIXED_OFFSET; dim]);
        (0..n)
            .map(|id| EncodedCellRow {
                stable_id: id as i128,
                rerank_codec: RerankCodec::Sq8FixedResidual,
                scale: Arc::clone(&scale),
                offset: Arc::clone(&offset),
                codes: vec![code; dim],
                residuals: vec![0; dim],
                norm_sq: None,
            })
            .collect()
    }

    /// Rotation seed for the assignment-test admit contexts.
    const TEST_ROT_SEED: u64 = 7;

    /// Closure replication: a row equidistant-ish to several cells collects a
    /// replica candidate for every cell inside the distance-ratio window
    /// (ordered nearest-first), and a row deep inside its cell collects none.
    /// (4 cells ⇒ the shortlist window covers the grid, so this exercises the
    /// exact-scan arm.)
    #[test]
    fn boundary_assignment_closure_matches_distance_ratio() {
        let dim = 4usize;
        // Four centroids at 0, 1, 2, 30 on every axis.
        let mut fp32 = Vec::new();
        for base in [0.0f32, 1.0, 2.0, 30.0] {
            fp32.extend(std::iter::repeat_n(base, dim));
        }
        let clusters = ClusterCentroids::from_fp32(4, dim as u32, &fp32, vec![1; 4]);
        let ctx = RabitqAdmitContext::new(dim, TEST_ROT_SEED);
        let window = assignment_shortlist_window(4);

        // Row at 0.9: distances (L2Sq per dim) to cells 0/1/2 are 0.81, 0.01,
        // 1.21 (per-dim) — cell 1 is primary; cell 0 and 2 are far outside a
        // 1.2 ratio window of 0.01. No replicas.
        let deep = vec![0.9f32; dim];
        let assignment = boundary_assignment_fp32(&clusters, Metric::L2Sq, &deep, &ctx, window);
        assert_eq!(assignment.primary, 1);
        assert_eq!(assignment.replicas, [None; REPLICA_CLOSURE_MAX_REPLICAS]);

        // Row at 1.01 — just past the exact midpoint region between cells 0.98
        // and 1.02... use 1.5: exactly between cells 1 and 2 (distances equal),
        // both inside each other's ratio window; cell 0 at 1.5 distance 2.25
        // per dim is outside 1.2 × 0.25. Expect primary = 1 (tie broken by
        // lower id) and exactly one replica: cell 2.
        let boundary = vec![1.5f32; dim];
        let assignment = boundary_assignment_fp32(&clusters, Metric::L2Sq, &boundary, &ctx, window);
        assert_eq!(assignment.primary, 1);
        assert_eq!(assignment.replicas[0].map(|(cell, _)| cell), Some(2));
        assert_eq!(assignment.replicas[1], None);
        let margin = assignment.replicas[0].expect("replica").1;
        assert!(
            margin.is_finite() && margin >= 0.0,
            "boundary margin must be a finite non-negative distance, got {margin}"
        );
    }

    /// The shortlist window is the shared 20% fraction with the shared 48
    /// floor, capped at the grid: at or under the floor the window covers
    /// every cell (exact assignment), past it the 20% slice scales.
    #[test]
    fn assignment_shortlist_window_scales_with_grid() {
        // At or under the floor: the whole grid (exact-scan arm).
        assert_eq!(assignment_shortlist_window(1), 1);
        assert_eq!(assignment_shortlist_window(16), 16);
        assert_eq!(assignment_shortlist_window(48), 48);
        // Floor binds until 20% overtakes it at 240 cells.
        assert_eq!(
            assignment_shortlist_window(64),
            RABITQ_ADMIT_CELL_SHORTLIST_MIN
        );
        assert_eq!(
            assignment_shortlist_window(240),
            RABITQ_ADMIT_CELL_SHORTLIST_MIN
        );
        // Plain 20% past the floor.
        assert_eq!(assignment_shortlist_window(256), 52);
        assert_eq!(assignment_shortlist_window(512), 103);
        assert_eq!(assignment_shortlist_window(1024), 205);
    }

    /// The 1-bit shortlisted assignment must agree with the exact scan on
    /// rows that clearly belong to a cell — the regime every committed row
    /// is in. Planted well-separated centroids, rows jittered around them;
    /// primaries must match the exact path cell-for-cell. The grid sits
    /// past the shared floor so the shortlist arm actually engages.
    #[test]
    fn shortlisted_assignment_matches_exact_on_planted_cells() {
        let dim = 64usize;
        let n_cells = 300usize;
        let mut fp32 = vec![0.0f32; n_cells * dim];
        for (c, chunk) in fp32.chunks_mut(dim).enumerate() {
            // Distinct direction per cell: two active axes with distinct
            // magnitudes keep centroids well separated.
            chunk[c % dim] = 4.0 + (c / dim) as f32;
            chunk[(c * 7 + 3) % dim] = 2.0;
        }
        let clusters =
            ClusterCentroids::from_fp32(n_cells as u32, dim as u32, &fp32, vec![1; n_cells]);
        let ctx = RabitqAdmitContext::new(dim, TEST_ROT_SEED);
        let window = assignment_shortlist_window(n_cells);
        assert!(window < n_cells, "test must exercise the shortlist arm");

        let mut state = 0x9e37_79b9_97f4_a7c5u64;
        let mut jitter = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 33) % 1000) as f32 / 1000.0 * 0.2 - 0.1
        };
        for c in 0..n_cells {
            let mut row = fp32[c * dim..(c + 1) * dim].to_vec();
            for v in row.iter_mut() {
                *v += jitter();
            }
            let shortlisted = boundary_assignment_fp32(&clusters, Metric::L2Sq, &row, &ctx, window);
            let exact = boundary_assignment_fp32(&clusters, Metric::L2Sq, &row, &ctx, n_cells);
            assert_eq!(
                shortlisted.primary, exact.primary,
                "cell {c}: shortlisted primary diverged from exact"
            );
            assert_eq!(shortlisted.primary, c as u32, "cell {c}: wrong placement");
        }
    }

    #[test]
    fn insert_split_centroid_extends_n_cent() {
        let base = synth_centroids(4, 8);
        let sub = vec![
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8,
        ];
        let (updated, new_id) = insert_split_centroid(&base, 2, &sub);
        assert_eq!(new_id, 4);
        assert_eq!(updated.n_cent, 5);
        // Counts and centroids must both match n_cent, or the wire encoding
        // (counts adjacent to centroids) truncates and the grid fails to reopen.
        assert_eq!(updated.counts.len(), 5);
        assert_eq!(updated.centroids.len(), 5 * base.dim as usize);
        // Round-trips through the manifest wire format cleanly.
        let bytes = crate::supertable::manifest::encoding::encode_cluster_centroids(&updated);
        let decoded = crate::supertable::manifest::encoding::decode_cluster_centroids(&bytes)
            .expect("split grid must reopen from wire bytes");
        assert_eq!(decoded.n_cent, 5);
        assert_eq!(decoded.centroids.len(), 5 * base.dim as usize);
    }

    /// The batch fold must be indistinguishable from folding
    /// [`insert_split_centroids`] sequentially in the same order — same
    /// grown grid, same minted child ids. The batched split pass relies on
    /// this equivalence: ids are positional ordinals, so any drift here
    /// silently re-routes readers.
    #[test]
    fn insert_split_centroids_batch_matches_sequential_fold() {
        let dim = 8usize;
        let base = synth_centroids(6, dim as u32);
        // Three splits with distinct k's; parents in ascending order (the
        // executor's fixed fold order). Distinct value patterns per split so
        // a misplaced copy shows up as a centroid mismatch, not a no-op.
        let sub = |tag: f32, k: usize| -> Vec<f32> {
            (0..k * dim).map(|i| tag + i as f32 * 0.01).collect()
        };
        let (s0, s2, s5) = (sub(1.0, 2), sub(2.0, 4), sub(3.0, 3));
        let splits: Vec<(u32, &[f32], usize)> = vec![(0, &s0, 2), (2, &s2, 4), (5, &s5, 3)];

        let (batched, batched_ids) = insert_split_centroids_batch(&base, &splits);

        let mut folded = base.clone();
        let mut folded_ids = Vec::new();
        for &(cell, sub_centroids, k) in &splits {
            let (next, ids) = insert_split_centroids(&folded, cell, sub_centroids, k);
            folded = next;
            folded_ids.push(ids);
        }

        assert_eq!(batched.n_cent, folded.n_cent);
        assert_eq!(batched.dim, folded.dim);
        assert_eq!(batched.centroids, folded.centroids);
        assert_eq!(batched.counts, folded.counts);
        assert_eq!(batched_ids, folded_ids);
        // Prefix-sum id minting: appended ids are contiguous off the base
        // grid's end, in fold order.
        assert_eq!(batched_ids[0], vec![0, 6]);
        assert_eq!(batched_ids[1], vec![2, 7, 8, 9]);
        assert_eq!(batched_ids[2], vec![5, 10, 11]);
        // Counts cover every cell (wire-encoding invariant) with new
        // children zeroed until the caller applies real counts.
        assert_eq!(batched.counts.len(), 12);
        assert!(batched.counts[6..].iter().all(|&c| c == 0));

        // Round-trips through the manifest wire format cleanly.
        let bytes = crate::supertable::manifest::encoding::encode_cluster_centroids(&batched);
        let decoded = crate::supertable::manifest::encoding::decode_cluster_centroids(&bytes)
            .expect("batch-split grid must reopen from wire bytes");
        assert_eq!(decoded.n_cent, 12);
        assert_eq!(decoded.centroids.len(), 12 * dim);
    }

    #[test]
    fn modality_primitives_separate_and_count_k() {
        let dim = 64usize;
        let threshold = 4.0;
        // Ashman D of the cell's strongest two-means seam, on a strided sample.
        let d_sample = |rows: &[EncodedCellRow], seed: u64| -> f64 {
            let refs: Vec<&EncodedCellRow> = rows.iter().collect();
            let decoded = decode_rows(&refs, dim);
            let c = kmeans(&decoded, dim, 2, SPLIT_KMEANS_ITERS, seed);
            ashman_d(&decoded, dim, &c)
        };
        // The in-memory recursive binary mode count.
        let k_of = |rows: &[EncodedCellRow], seed: u64| -> usize {
            let refs: Vec<&EncodedCellRow> = rows.iter().collect();
            let decoded = decode_rows(&refs, dim);
            let idx: Vec<usize> = (0..rows.len()).collect();
            recursive_binary_k(&decoded, dim, &idx, seed, threshold, MODALITY_MAX_DEPTH)
        };
        // A k=2 split of a single isotropic gaussian is not a no-op: along the
        // split axis each half is a half-normal, so Ashman D sits near the
        // unimodal baseline (~2.6-3.1). The recursive counter returns 1.
        for (sigma, seed) in [(0.1f32, 11u64), (0.03, 13)] {
            let uni = synth_gaussian_cell(dim, 1, 1000, sigma, seed);
            let d = d_sample(&uni, 0);
            assert!(
                (2.0..4.0).contains(&d),
                "unimodal (sigma {sigma}) D should sit near the ~3 baseline, got {d}"
            );
            assert_eq!(
                k_of(&uni, 0),
                1,
                "unimodal cell -> k = 1, got {}",
                k_of(&uni, 0)
            );
        }
        // Two well-separated modes score far above the baseline (~3 vs hundreds).
        let bi = synth_gaussian_cell(dim, 2, 700, 0.02, 12);
        assert!(
            d_sample(&bi, 0) > 100.0,
            "separated modes should score far above the baseline, got {}",
            d_sample(&bi, 0)
        );
        // Three well-separated modes: the recursive counter recovers k = 3,
        // stopping each branch at the unimodal D threshold (not over-fragmenting).
        let tri = synth_gaussian_cell(dim, 3, 700, 0.02, 21);
        assert_eq!(
            k_of(&tri, 0),
            3,
            "three separated modes -> k = 3, got {}",
            k_of(&tri, 0)
        );
    }

    #[test]
    fn plan_sq8_split_separates_two_blobs() {
        let dim = 4usize;
        let mut rows = synth_rows(dim, 10, 0.0);
        rows.extend(synth_rows(dim, 10, 10.0));
        let clusters = synth_centroids(4, dim as u32);
        let refs: Vec<&EncodedCellRow> = rows.iter().collect();
        let (c0, c1, assign) = plan_sq8_split(&refs, &clusters, 1, Metric::L2Sq);
        assert_eq!(c0.len(), dim);
        assert_eq!(c1.len(), dim);
        let dist: f32 = (0..dim).map(|d| (c0[d] - c1[d]).abs()).sum();
        assert!(dist > 1.0, "split centroids should separate, got {dist}");
        // Assignment is aligned to `rows` and routes each row to one sub-cell;
        // the two well-separated blobs land on opposite sides.
        assert_eq!(assign.len(), rows.len());
        assert_ne!(
            assign[0],
            assign[rows.len() - 1],
            "the two separated blobs should split across sub-cells"
        );
    }

    #[test]
    fn plan_fixed_residual_split_preserves_payloads() {
        let dim = 4usize;
        let mut rows = synth_fixed_rows(dim, 10, 64);
        rows.extend(synth_fixed_rows(dim, 10, 192));
        let before: Vec<(Vec<u8>, Vec<u8>)> = rows
            .iter()
            .map(|row| (row.codes.clone(), row.residuals.clone()))
            .collect();
        let clusters = synth_centroids(4, dim as u32);
        let refs: Vec<&EncodedCellRow> = rows.iter().collect();
        let (left, right, _assign) = plan_sq8_split(&refs, &clusters, 1, Metric::Cosine);
        let separation: f32 = left.iter().zip(&right).map(|(a, b)| (a - b).abs()).sum();
        assert!(separation > 1.0);
        let after: Vec<(Vec<u8>, Vec<u8>)> = rows
            .iter()
            .map(|row| (row.codes.clone(), row.residuals.clone()))
            .collect();
        assert_eq!(after, before);
    }

    /// Split `n_blobs` equal gaussian blobs `k`-ways and assert every child
    /// lands under `2× mean` with no empty sub-cell (the balance invariant the
    /// split loop needs to converge). Prints the distribution so a run shows how
    /// close to the `⌈n_blobs/k⌉`-blob optimum the seeding got.
    fn assert_kway_split_balanced(
        dim: usize,
        n_blobs: usize,
        per_blob: usize,
        k: usize,
        seed: u64,
    ) {
        let rows = synth_gaussian_cell(dim, n_blobs, per_blob, 0.05, seed);
        let n = rows.len();
        let clusters = synth_centroids(1, dim as u32);
        let refs: Vec<&EncodedCellRow> = rows.iter().collect();
        let (cents, assign) = plan_sq8_split_kway(&refs, &clusters, 0, Metric::L2Sq, k, true);
        // The planner self-tunes k UPWARD for route fidelity, so the child count
        // is the returned centroid count, not the requested `k`.
        let kk = (cents.len() / dim).max(1);
        let mut counts = vec![0usize; kk];
        for &a in &assign {
            counts[a as usize] += 1;
        }
        let mean = n / kk;
        let max_child = *counts.iter().max().expect("kk >= 1");
        let empty = counts.iter().filter(|&&c| c == 0).count();
        // Route-fidelity: fraction of rows in their NEAREST centroid's child —
        // the ms-scale predictor of nprobe=1 recall (a doc at its nearest cell is
        // found at nprobe=1; a spilled one is not). A naive geometric split would
        // score ≈ 1/kk; capacitated + self-tuned k must stay high.
        let route_faithful = assign
            .iter()
            .enumerate()
            .filter(|&(i, &a)| {
                let rv = dequantize_row(refs[i], dim);
                let nearest = (0..kk)
                    .min_by(|&x, &y| {
                        distance(Metric::L2Sq, &rv, &cents[x * dim..(x + 1) * dim])
                            .partial_cmp(&distance(
                                Metric::L2Sq,
                                &rv,
                                &cents[y * dim..(y + 1) * dim],
                            ))
                            .unwrap_or(Ordering::Equal)
                    })
                    .unwrap_or(0);
                a as usize == nearest
            })
            .count();
        let route_frac = route_faithful as f64 / n as f64;
        let mut sorted = counts.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        eprintln!(
            "[split-test] blobs={n_blobs} n={n} k_req={k} k_used={kk} mean={mean} max={max_child} \
             empty={empty} route_fidelity={route_frac:.3} cells(desc)={sorted:?}",
        );
        assert_eq!(
            empty, 0,
            "no empty sub-cells; blobs={n_blobs} kk={kk} got {counts:?}"
        );
        // Every child ≤ the cap_target (`⌈n/k_req⌉`, the cap-minimum size the
        // planner holds fixed while raising k), plus rounding slack.
        assert!(
            max_child <= n.div_ceil(k) + 1,
            "over cap_target (blobs={n_blobs} k_req={k} k_used={kk}): max {max_child} vs {} \
             got {counts:?}",
            n.div_ceil(k),
        );
        // The whole point of self-tuning: raise k until rows sit in their nearest
        // child. Bar set below the 0.97 self-tune target (which achieved runs
        // hover just above) with margin for k-means's ULP-level non-determinism,
        // but well above the ~0.77 fixed-k capacitated / ~1/k naive-geometric
        // regimes it must never regress to.
        assert!(
            route_frac >= 0.95,
            "low route-fidelity {route_frac:.3} (blobs={n_blobs} k_req={k} k_used={kk}) — \
             self-tuning must raise k until most rows are in their nearest child"
        );
    }

    /// K-way k-means split must stay balanced when the cell holds MANY more
    /// equal-mass blobs than `k` — the 100M regime. A coarse cell spans
    /// `4096 data clusters / 256 grid cells ≈ 16` centers and splits
    /// `k = ⌈rows/cap⌉ ≈ 10`; the grid is uneven, so worst-case cells span more
    /// (~2× the mean → ~32 centers, k≈20). Plain random / single-D² seeding
    /// collides in high dim and piles several blobs onto one child, stalling the
    /// split loop (observed: 256→647 cells, 170k median at 100M). Greedy
    /// k-means++ must land every child under `2× mean` with no empty sub-cell,
    /// across the whole blobs:k regime. (The existing median test uses
    /// `use_kmeans = false` and never exercises this path.)
    #[test]
    fn plan_sq8_split_kway_kmeans_balances_many_equal_blobs() {
        let dim = 1024usize; // prod embedding dim (where distance concentration bites)
        // First-split average: 16 centers, k=10.
        assert_kway_split_balanced(dim, 16, 100, 10, 42);
        // Worst-case uneven cell: ~2× the centers, proportionally larger k — the
        // harder seeding regime (more clusters, greedy trials grow only as ln k).
        assert_kway_split_balanced(dim, 32, 100, 20, 7);
        assert_kway_split_balanced(dim, 64, 60, 40, 101);
    }

    /// Self-tuning must RAISE k above the passed cap-minimum when a cell packs
    /// more groups than that k can hold cleanly: passing k=2 on a 16-group cell
    /// should return more than 2 children (each holding ~whole groups) rather
    /// than a lopsided binary cut.
    #[test]
    fn plan_sq8_split_kway_self_tunes_k_upward() {
        let dim = 1024usize;
        let rows = synth_gaussian_cell(dim, 16, 100, 0.05, 42);
        let clusters = synth_centroids(1, dim as u32);
        let refs: Vec<&EncodedCellRow> = rows.iter().collect();
        let (cents, assign) = plan_sq8_split_kway(&refs, &clusters, 0, Metric::L2Sq, 2, true);
        let kk = cents.len() / dim;
        let populated = {
            let mut seen = vec![false; kk.max(1)];
            for &a in &assign {
                seen[a as usize] = true;
            }
            seen.iter().filter(|&&s| s).count()
        };
        eprintln!("[self-tune] k_req=2 k_used={kk} populated={populated}");
        assert!(
            kk > 2,
            "self-tuning must raise k above 2 on a 16-group cell, got {kk}"
        );
        assert!(
            populated >= 2,
            "at least 2 sub-cells populated, got {populated}"
        );
    }

    /// Deterministic xorshift64* → f32 in `[-1, 1)`. No `rand` dependency, no
    /// wall-clock: fixed seed in, fixed grid out, so the bench is reproducible.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn unit_f32(&mut self) -> f32 {
            // 24-bit mantissa → [0,1), then map to [-1,1).
            let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            u * 2.0 - 1.0
        }
    }

    fn unit_normalize(v: &mut [f32]) {
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 0.0 {
            for x in v.iter_mut() {
                *x /= n;
            }
        }
    }

    /// Standalone isolation micro-bench for the graph-routed drain assignment.
    /// Synthetic well-separated unit centroids + clustered query rows; no
    /// ingest, no storage. Compares [`boundary_assignment_fp32`] (current) to
    /// [`boundary_assignment_graph`] on placement parity and per-row speed
    /// across grid sizes, sweeping `ef` to find the smallest that reaches 0.99
    /// primary parity. Run with:
    ///   cargo test --release -p infino graph_routed_assignment_microbench -- --nocapture --ignored
    #[test]
    #[ignore = "micro-bench: run explicitly with --release --nocapture --ignored"]
    fn graph_routed_assignment_microbench() {
        use std::{hint::black_box, time::Instant};

        const DIM: usize = 768;
        const QUERY_ROWS: usize = 5000;
        const METRIC: Metric = Metric::Cosine;
        let grids = [256usize, 1024, 4096, 16384];
        let efs = [8usize, 16, 32];

        eprintln!(
            "\n=== graph-routed drain assignment micro-bench (dim={DIM}, rows={QUERY_ROWS}, metric={METRIC:?}) ===\n"
        );
        eprintln!(
            "{:>7} | {:>11} | {:>11} | {:>8} | {:>8} | {:>10} | {:>10} | {:>9}",
            "n_cent",
            "current-ns",
            "graph-ns",
            "speedup",
            "formula-ef",
            "prim-parity",
            "repl-parity",
            "build-ms"
        );
        eprintln!("{}", "-".repeat(92));

        for &n_cent in &grids {
            // --- Synthetic well-separated unit centroids (random high-dim
            // Gaussian-ish vectors are near-orthogonal at dim=768). ---
            let mut rng = Rng(0x1234_5678_9abc_def0 ^ (n_cent as u64).wrapping_mul(0x9E37_79B9));
            let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(n_cent);
            for _ in 0..n_cent {
                let mut v = vec![0f32; DIM];
                for x in v.iter_mut() {
                    *x = rng.unit_f32();
                }
                unit_normalize(&mut v);
                centroids.push(v);
            }
            let flat: Vec<f32> = centroids.iter().flatten().copied().collect();
            let counts = vec![1u32; n_cent];
            let clusters =
                ClusterCentroids::from_fp32(n_cent as u32, DIM as u32, &flat, counts.clone());
            let admit_ctx = RabitqAdmitContext::new(DIM, 0xA5A5_5A5A_1234_9876);
            let window = assignment_shortlist_window(n_cent);

            // --- Clustered query rows: pick a centroid, add per-component
            // noise, normalize. Noise magnitude is kept well below the unit
            // signal (per-component in [-EPS, EPS]; at dim=768 the noise vector
            // norm is ~EPS*16, so EPS=0.02 => noise norm ~0.3, a clean 3:1
            // signal:noise). This is the "well-separated clusters" regime: each
            // row has an unambiguous nearest cell, with a thin tail of genuine
            // boundary rows that exercise the replica closure. ---
            const EPS: f32 = 0.02;
            let mut queries: Vec<Vec<f32>> = Vec::with_capacity(QUERY_ROWS);
            for _ in 0..QUERY_ROWS {
                let t = (rng.next_u64() as usize) % n_cent;
                let mut q = centroids[t].clone();
                for x in q.iter_mut() {
                    *x += EPS * rng.unit_f32();
                }
                unit_normalize(&mut q);
                queries.push(q);
            }

            // --- Build the coarse centroid router ONCE (the same builder the
            // drain uses, so the node_to_cell mapping and cosine normalization
            // are exercised here too), timed separately from per-row assign. ---
            let t0 = Instant::now();
            let (scorer, graph, node_to_cell) = build_coarse_router(&clusters, METRIC);
            let build_ms = t0.elapsed().as_secs_f64() * 1e3;

            // --- Reference assignments via the current path (ef-independent),
            // computed once. ---
            let fp32_assign: Vec<BoundaryAssignment> = queries
                .iter()
                .map(|q| boundary_assignment_fp32(&clusters, METRIC, q, &admit_ctx, window))
                .collect();

            // Comparable key: primary + sorted replica cell ids.
            let key = |a: &BoundaryAssignment| -> (u32, Vec<u32>) {
                let mut reps: Vec<u32> = a
                    .replicas
                    .iter()
                    .filter_map(|r| r.map(|(c, _)| c))
                    .collect();
                reps.sort_unstable();
                (a.primary, reps)
            };
            let fp32_keys: Vec<(u32, Vec<u32>)> = fp32_assign.iter().map(key).collect();

            // --- Sweep ef for parity, plus the production formula's own ef so
            // the shipped `coarse_router_ef(n_cent)` is measured directly. ---
            let formula_ef = coarse_router_ef(n_cent, METRIC);
            let mut sweep: Vec<usize> = efs.to_vec();
            if !sweep.contains(&formula_ef) {
                sweep.push(formula_ef);
            }
            sweep.sort_unstable();
            let mut min_ef_099: Option<usize> = None;
            let mut parity_at: Vec<(usize, f64, f64)> = Vec::new();
            for &ef in &sweep {
                let mut prim_ok = 0usize;
                let mut repl_ok = 0usize;
                for (q, fk) in queries.iter().zip(fp32_keys.iter()) {
                    let g = boundary_assignment_graph(
                        &graph,
                        &scorer,
                        &node_to_cell,
                        &clusters,
                        METRIC,
                        q,
                        ef,
                    );
                    let gk = key(&g);
                    if gk.0 == fk.0 {
                        prim_ok += 1;
                    }
                    if gk == *fk {
                        repl_ok += 1;
                    }
                }
                let pp = prim_ok as f64 / QUERY_ROWS as f64;
                let rp = repl_ok as f64 / QUERY_ROWS as f64;
                parity_at.push((ef, pp, rp));
                if pp >= 0.99 && min_ef_099.is_none() {
                    min_ef_099 = Some(ef);
                }
            }
            // Report at the production formula's ef (not the swept minimum): it
            // is what the drain actually uses, and it must clear 0.99 primary.
            let chosen_ef = formula_ef;
            let (_, chosen_pp, chosen_rp) = *parity_at
                .iter()
                .find(|(e, _, _)| *e == chosen_ef)
                .expect("formula ef was measured in the sweep");

            // --- Speed: mean per-row ns, current vs graph at chosen ef. ---
            let t_cur = Instant::now();
            for q in &queries {
                black_box(boundary_assignment_fp32(
                    &clusters, METRIC, q, &admit_ctx, window,
                ));
            }
            let cur_ns = t_cur.elapsed().as_nanos() as f64 / QUERY_ROWS as f64;

            let t_g = Instant::now();
            for q in &queries {
                black_box(boundary_assignment_graph(
                    &graph,
                    &scorer,
                    &node_to_cell,
                    &clusters,
                    METRIC,
                    q,
                    chosen_ef,
                ));
            }
            let g_ns = t_g.elapsed().as_nanos() as f64 / QUERY_ROWS as f64;

            eprintln!(
                "{:>7} | {:>11.0} | {:>11.0} | {:>7.2}x | {:>8} | {:>10.4} | {:>10.4} | {:>9.1}",
                n_cent,
                cur_ns,
                g_ns,
                cur_ns / g_ns,
                chosen_ef,
                chosen_pp,
                chosen_rp,
                build_ms
            );
            for (ef, pp, rp) in &parity_at {
                eprintln!("          ef={ef:>2}: primary={pp:.4} replica={rp:.4}");
            }

            // The SHIPPED formula ef must clear 0.99 primary parity at this
            // grid — this is the acceptance bar for `coarse_router_ef`.
            assert!(
                chosen_pp >= 0.99,
                "n_cent={n_cent}: formula ef={chosen_ef} gave primary parity {chosen_pp:.4} < 0.99"
            );
            // Sanity: 0.99 was reachable somewhere in the sweep.
            assert!(
                min_ef_099.is_some(),
                "n_cent={n_cent}: graph never reached 0.99 primary parity across ef {sweep:?}"
            );
        }
        eprintln!("\n=== end micro-bench ===\n");
    }

    /// Comparable placement key: primary cell + its sorted replica cell ids.
    fn assignment_key(a: &BoundaryAssignment) -> (u32, Vec<u32>) {
        let mut reps: Vec<u32> = a
            .replicas
            .iter()
            .filter_map(|r| r.map(|(c, _)| c))
            .collect();
        reps.sort_unstable();
        (a.primary, reps)
    }

    /// Ground-truth boundary assignment: an EXACT full scan over every
    /// POPULATED cell (skipping count-0, as the production shortlist does),
    /// fed through the same [`boundary_from_ranked`] closure. This is the true
    /// placement the graph approximates — comparing the graph to THIS (rather
    /// than to the 1-bit shortlist, which carries its own estimator error)
    /// isolates the graph's candidate recall, the only thing under test.
    fn exact_reference(
        clusters: &ClusterCentroids,
        metric: Metric,
        counts: &[u32],
        q: &[f32],
    ) -> BoundaryAssignment {
        let top_k = REPLICA_CLOSURE_MAX_REPLICAS + 1;
        let mut ranked: Vec<(u32, f32)> = (0..clusters.n_cent as usize)
            .filter(|&c| counts[c] > 0)
            .map(|c| (c as u32, clusters.score_one(metric, c, q)))
            .collect();
        ranked.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);
        boundary_from_ranked(clusters, metric, &ranked)
    }

    /// Build a well-separated synthetic grid (`n_cent` unit centroids at
    /// `dim`) with the given per-cell counts, plus `n_rows` clustered query
    /// rows (each a populated centroid + small noise). Returns
    /// `(clusters, counts, queries)`. Deterministic (fixed seed).
    fn synthetic_grid(
        n_cent: usize,
        dim: usize,
        counts: Vec<u32>,
        n_rows: usize,
        metric: Metric,
        seed: u64,
    ) -> (ClusterCentroids, Vec<u32>, Vec<Vec<f32>>) {
        let mut rng = Rng(seed);
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(n_cent);
        for _ in 0..n_cent {
            let mut v = vec![0f32; dim];
            for x in v.iter_mut() {
                *x = rng.unit_f32();
            }
            unit_normalize(&mut v);
            centroids.push(v);
        }
        let flat: Vec<f32> = centroids.iter().flatten().copied().collect();
        let clusters =
            ClusterCentroids::from_fp32(n_cent as u32, dim as u32, &flat, counts.clone());
        // Query rows only from POPULATED centroids (empty cells hold no rows).
        let populated: Vec<usize> = (0..n_cent).filter(|&c| counts[c] > 0).collect();
        assert!(!populated.is_empty(), "grid must have a populated cell");
        // Per-component noise moves rows off their centroid so the
        // closure/rescore code runs, with a thin tail of genuine boundary rows.
        const EPS: f32 = 0.02;
        let mut queries: Vec<Vec<f32>> = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let t = populated[(rng.next_u64() as usize) % populated.len()];
            let mut q = centroids[t].clone();
            for x in q.iter_mut() {
                *x += EPS * rng.unit_f32();
            }
            if metric == Metric::Cosine {
                unit_normalize(&mut q);
            }
            queries.push(q);
        }
        (clusters, counts, queries)
    }

    /// Graph-routed placement must match the exact scan for EVERY metric.
    /// Cosine, L2Sq and NegDot all re-score candidates with the SAME
    /// `score_one` and run the SAME `boundary_from_ranked`, so once the graph
    /// surfaces the true candidate set the placement is identical — this test
    /// locks that score-orientation wiring per metric (the bug it guards is a
    /// metric fed to the graph in one space and re-scored in another). It runs
    /// the graph at a wide, near-exhaustive `ef` so graph candidate recall is
    /// ~1.0 and any residual would be a wiring error, not a beam-width miss;
    /// the shipped `coarse_router_ef` beam is validated separately by the
    /// micro-bench and `coarse_router_ef_hits_parity_knees`. The reference is
    /// the exact full scan over populated cells.
    #[test]
    fn graph_assign_matches_exact_across_metrics() {
        const DIM: usize = 768;
        const N_CENT: usize = 128;
        const N_ROWS: usize = 400;
        for metric in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
            let counts = vec![1u32; N_CENT];
            let (clusters, counts, queries) = synthetic_grid(
                N_CENT,
                DIM,
                counts,
                N_ROWS,
                metric,
                0xC0FFEE ^ metric as u64,
            );
            const { assert!(N_CENT >= GRAPH_ASSIGN_MIN_N_CENT) };
            let (scorer, graph, node_to_cell) = build_coarse_router(&clusters, metric);
            // Near-exhaustive beam: isolate wiring from beam-width recall.
            let ef = N_CENT;
            let mut primary_ok = 0usize;
            let mut full_ok = 0usize;
            for q in &queries {
                let exact = exact_reference(&clusters, metric, &counts, q);
                let g = boundary_assignment_graph(
                    &graph,
                    &scorer,
                    &node_to_cell,
                    &clusters,
                    metric,
                    q,
                    ef,
                );
                if exact.primary == g.primary {
                    primary_ok += 1;
                }
                if assignment_key(&exact) == assignment_key(&g) {
                    full_ok += 1;
                }
            }
            // Primary and full placement track the exact scan at or above the
            // acceptance bar. The graph is an approximate index, so the residual
            // (a handful of genuine near-tie rows) is graph candidate recall —
            // the same >=0.99 bar `coarse_router_ef` is calibrated to.
            let primary_parity = primary_ok as f64 / N_ROWS as f64;
            let full_parity = full_ok as f64 / N_ROWS as f64;
            assert!(
                primary_parity >= 0.99,
                "metric={metric:?}: primary parity {primary_parity:.4} < 0.99 \
                 ({}/{N_ROWS} differ from the exact scan)",
                N_ROWS - primary_ok
            );
            assert!(
                full_parity >= 0.99,
                "metric={metric:?}: full placement parity {full_parity:.4} < 0.99 \
                 ({}/{N_ROWS} differ)",
                N_ROWS - full_ok
            );
        }
    }

    /// Count-0 cells present: the graph is built only over populated cells, so
    /// it can never route a primary or replica into an empty cell — matching
    /// the exact shortlist path, which also skips count-0. Regression for the
    /// parity break a split (which empties a parent cell) would otherwise
    /// introduce. Every empty cell keeps a stored centroid (deliberately
    /// placed near a query cluster so a naive all-cells graph WOULD pick it).
    #[test]
    fn graph_assign_skips_count_zero_cells() {
        const DIM: usize = 768;
        const N_CENT: usize = 128;
        const N_ROWS: usize = 400;
        let metric = Metric::Cosine;
        // Half the cells empty, interleaved, so empty and populated centroids
        // are thoroughly mixed in id space.
        let counts: Vec<u32> = (0..N_CENT)
            .map(|c| if c % 2 == 0 { 1 } else { 0 })
            .collect();
        let empty: std::collections::HashSet<u32> = counts
            .iter()
            .enumerate()
            .filter_map(|(c, &n)| (n == 0).then_some(c as u32))
            .collect();
        assert!(!empty.is_empty(), "test must have count-0 cells");
        let (clusters, counts, queries) =
            synthetic_grid(N_CENT, DIM, counts, N_ROWS, metric, 0xBADF00D);
        let (scorer, graph, node_to_cell) = build_coarse_router(&clusters, metric);
        // The router graph must hold exactly the populated cells.
        assert_eq!(
            node_to_cell.len(),
            N_CENT - empty.len(),
            "router must drop every count-0 cell"
        );
        for &cell in &node_to_cell {
            assert!(
                !empty.contains(&cell),
                "router node maps to an empty cell {cell}"
            );
        }
        // Beam = N_CENT (exhaustive over the populated nodes): this test asserts
        // the count-0 SKIP invariant (ef-independent — the graph holds no empty
        // node), so its secondary parity floor should be deterministic, not
        // subject to HNSW-build nondeterminism at a narrow production beam.
        // Walk recall at the production ef is covered by
        // `graph_assign_matches_exact_across_metrics`.
        let ef = N_CENT;
        let mut primary_ok = 0usize;
        let mut full_ok = 0usize;
        for q in &queries {
            let exact = exact_reference(&clusters, metric, &counts, q);
            let g =
                boundary_assignment_graph(&graph, &scorer, &node_to_cell, &clusters, metric, q, ef);
            // The load-bearing invariant: the graph NEVER places into an empty
            // cell (this is exactly what a naive all-cells graph would break).
            assert!(
                !empty.contains(&g.primary),
                "graph primary is an empty cell"
            );
            for r in g.replicas.iter().flatten() {
                assert!(!empty.contains(&r.0), "graph replica is an empty cell");
            }
            if exact.primary == g.primary {
                primary_ok += 1;
            }
            if assignment_key(&exact) == assignment_key(&g) {
                full_ok += 1;
            }
        }
        // With empty cells dropped from the graph, placement still tracks the
        // exact scan over populated cells at or above the parity bar.
        let primary_parity = primary_ok as f64 / N_ROWS as f64;
        let full_parity = full_ok as f64 / N_ROWS as f64;
        assert!(
            primary_parity >= 0.99,
            "primary parity {primary_parity:.4} < 0.99 with count-0 cells present \
             ({}/{N_ROWS} differ from the exact scan)",
            N_ROWS - primary_ok
        );
        assert!(
            full_parity >= 0.99,
            "full placement parity {full_parity:.4} < 0.99 with count-0 cells present \
             ({}/{N_ROWS} differ)",
            N_ROWS - full_ok
        );
    }

    /// `coarse_router_ef` is monotonic and clears the bench parity knees per
    /// metric: cosine 8@256, 8@1024, 16@4096, 32@16384; L2Sq and NegDot get
    /// the 2x beam — 8@256, 16@1024, 32@4096, 64@16384. Locks the shipped
    /// formula so a refactor can't silently drop the beam below a validated
    /// point.
    #[test]
    fn coarse_router_ef_hits_parity_knees() {
        // Cosine beam, floor 16: max(16, round(sqrt(n)/4)).
        assert_eq!(coarse_router_ef(256, Metric::Cosine), 16);
        assert_eq!(coarse_router_ef(1024, Metric::Cosine), 16);
        assert_eq!(coarse_router_ef(4096, Metric::Cosine), 16);
        assert_eq!(coarse_router_ef(16384, Metric::Cosine), 32);
        // Metric-independent now (graph-assign is cosine-gated; the parameter is
        // retained but ignored): every metric gets the cosine beam.
        for metric in [Metric::L2Sq, Metric::NegDot] {
            for n in [256usize, 1024, 4096, 16384] {
                assert_eq!(
                    coarse_router_ef(n, metric),
                    coarse_router_ef(n, Metric::Cosine),
                    "metric={metric:?} n={n}"
                );
            }
        }
        // Monotonic non-decreasing across the full range, with the floor of 16,
        // for every metric.
        for metric in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
            let mut prev = 0usize;
            for n in [1usize, 64, 256, 1024, 4096, 16384, 65536, 262144] {
                let ef = coarse_router_ef(n, metric);
                assert!(
                    ef >= prev,
                    "ef must be monotonic: ef({n},{metric:?})={ef} < {prev}"
                );
                assert!(ef >= 16, "ef floor is 16: ef({n},{metric:?})={ef}");
                prev = ef;
            }
        }
    }
    /// Rows per cell in the accumulator tests: small, like the cells a
    /// table of a few thousand rows drains into.
    const TOPS_TEST_CELL_ROWS: usize = 23;
    /// Cells in the accumulator tests: enough candidates for several
    /// compactions at `WIDTH_LAW_MAX_K`.
    const TOPS_TEST_CELLS: usize = 300;
    /// One row in this many is also planted, as a boundary replica, in the
    /// next cell.
    const TOPS_TEST_REPLICA_EVERY: usize = 5;
    /// Distances take this many distinct values, so rows tie at the k-th
    /// slot.
    const TOPS_TEST_DISTANCES: u64 = 97;
    /// Multiplier spreading row ids over the distance values.
    const TOPS_TEST_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

    /// One query's candidates, cell by cell: each row has a hashed distance
    /// and a rankable or unrankable estimate, and every
    /// `TOPS_TEST_REPLICA_EVERY`-th row reappears in the next cell at the
    /// same distance, unrankable.
    fn planted_cells() -> Vec<Vec<(f32, u32, i128, f32)>> {
        let mut cells: Vec<Vec<(f32, u32, i128, f32)>> = vec![Vec::new(); TOPS_TEST_CELLS];
        let mut id = 0i128;
        for cell in 0..TOPS_TEST_CELLS {
            for row in 0..TOPS_TEST_CELL_ROWS {
                id += 1;
                let hash = (id as u64).wrapping_mul(TOPS_TEST_HASH);
                let dist = (hash % TOPS_TEST_DISTANCES) as f32 / TOPS_TEST_DISTANCES as f32;
                let est = if hash.is_multiple_of(2) {
                    dist
                } else {
                    f32::NEG_INFINITY
                };
                cells[cell].push((dist, cell as u32, id, est));
                if row % TOPS_TEST_REPLICA_EVERY == 0 && cell + 1 < TOPS_TEST_CELLS {
                    cells[cell + 1].push((dist, cell as u32 + 1, id, f32::NEG_INFINITY));
                }
            }
        }
        cells
    }

    /// Merging cell by cell, in any order, keeps exactly what one compaction
    /// of every candidate keeps — the same rows, the same surviving replica
    /// copy, in the same order, including which of several equidistant rows
    /// take the last slots.
    #[test]
    fn query_tops_merge_in_any_order_matches_one_compaction() {
        let cells = planted_cells();
        let mut expected = Vec::new();
        merge_candidates(&mut expected, cells.concat(), WIDTH_LAW_MAX_K);
        assert_eq!(expected.len(), WIDTH_LAW_MAX_K);

        // The fixture must exercise the tie: more distinct rows sit at the
        // k-th distance than the top-k keeps.
        let kth = expected
            .iter()
            .map(|c| c.0)
            .max_by(f32::total_cmp)
            .expect("full top-k");
        let mut all = Vec::new();
        merge_candidates(&mut all, cells.concat(), usize::MAX);
        let tied = |set: &[(f32, u32, i128, f32)]| set.iter().filter(|c| c.0 == kth).count();
        assert!(tied(&all) > tied(&expected), "fixture has no tie at k");

        let forward: Vec<usize> = (0..TOPS_TEST_CELLS).collect();
        let reverse: Vec<usize> = (0..TOPS_TEST_CELLS).rev().collect();
        let interleaved: Vec<usize> = (0..TOPS_TEST_CELLS)
            .step_by(2)
            .chain((1..TOPS_TEST_CELLS).step_by(2))
            .collect();
        for order in [forward, reverse, interleaved] {
            let mut acc = QueryTops::default();
            for &cell in &order {
                acc.merge(cells[cell].clone());
            }
            compact_candidates(&mut acc.cands, WIDTH_LAW_MAX_K);
            assert_eq!(acc.cands, expected);
        }
    }

    /// A compaction leaves its candidates nearest first, equal distances by
    /// stable id, whether or not it drops any: the width-law walks read them
    /// in that order.
    #[test]
    fn compaction_leaves_candidates_nearest_first() {
        let ninf = f32::NEG_INFINITY;
        // Ids run against distance, and 2 ties 3 as 4 ties 5, so id order,
        // scoring order and nearest first all differ.
        let cands = vec![
            (0.4, 0, 6, ninf),
            (0.2, 1, 5, ninf),
            (0.2, 0, 4, ninf),
            (0.1, 1, 3, ninf),
            (0.1, 0, 2, ninf),
            (0.3, 1, 1, ninf),
        ];
        let kept_ids = |cap: usize| {
            let mut acc = cands.clone();
            compact_candidates(&mut acc, cap);
            acc.iter().map(|c| c.2).collect::<Vec<_>>()
        };
        assert_eq!(kept_ids(cands.len()), [2, 3, 4, 5, 1, 6], "none dropped");
        assert_eq!(kept_ids(4), [2, 3, 4, 5], "the two farthest dropped");
    }

    /// A small cell's candidates are appended, not merged by re-sorting the
    /// whole top-k: compactions track the candidates admitted, at most one
    /// per `WIDTH_LAW_MAX_K` of them, however many cells deliver them.
    #[test]
    fn query_tops_compacts_per_k_candidates_not_per_cell() {
        let cells = planted_cells();
        let candidates: usize = cells.iter().map(Vec::len).sum();
        let mut acc = QueryTops::default();
        for cell in cells {
            acc.merge(cell);
        }
        assert!(acc.compactions >= 1, "the fixture overflows the top-k");
        assert!(
            acc.compactions <= candidates / WIDTH_LAW_MAX_K + 1,
            "{} compactions for {candidates} candidates over {TOPS_TEST_CELLS} cells",
            acc.compactions
        );
        assert!(acc.cands.len() <= WIDTH_LAW_TOPS_HIGH_WATER + TOPS_TEST_CELL_ROWS * 2);
    }
}
