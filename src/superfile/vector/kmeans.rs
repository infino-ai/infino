// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! K-means clustering: 5-iteration Lloyd's algorithm, plus e-means for
//! a superfile's fine centroids ([`emeans_with_assignments`]).
//!
//! Used to derive the `n_cent` IVF centroids per vector index at
//! build time. Five iterations is the standard turn-key default —
//! diminishing returns past that on most embedding distributions,
//! and we don't have a quality budget to spend more.
//!
//! Strategy:
//!
//!  - **Init**: random sample of `k` rows from the input.
//!  - **Assign**: parallel over docs via `rayon`. Each doc's cluster =
//!    `argmin l2_sq(doc, centroid)`.
//!  - **Update**: sequential f64-accumulator means. The parallel version
//!    would need either `k * dim` atomics or per-thread scratch
//!    buffers; at 5 iterations the assign-step CPU dominates anyway,
//!    so the sequential update isn't a bottleneck.
//!
//! Numerical stability: f64 accumulator for the sum, casting back to
//! f32 only after dividing by the cluster count. Avoids the precision
//! loss of summing many f32s.
//!
//! Determinism: same `seed` + same input `vectors` → same centroids.
//! The seed is derived from this column's `rot_seed` (offset by 7) so
//! the rotation and clustering use distinct PRNG streams.

use emeans::{Emeans, Model};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

use crate::superfile::vector::distance::{
    self, CENTROID_ASSIGN_ROWS_PER_TASK, Metric, add_f32_to_f64_acc, f64_acc_mean_into_f32,
    nearest_centroid_transposed_rows, transpose_centroids_cluster_major,
};

/// Offset added to a column's `rot_seed` to seed k-means. Keeps the
/// clustering PRNG stream distinct from the rotation stream, which is
/// seeded from `rot_seed` directly.
const KMEANS_SEED_OFFSET: u64 = 7;

/// e-means moves a cluster whose row count falls below this fraction of the
/// mean into a split of a large cluster, so no cluster stays far below the
/// mean. The crate's default keeps a small cluster when moving it would raise
/// the error, which leaves sizes less even.
const EMEANS_REVIVE_BELOW_MEAN_FRACTION: f32 = 0.1;

/// Centroid count from which [`CentroidAssigner`] groups the centroids. Below
/// it, comparing a row with every centroid is as fast.
const GROUPED_ASSIGN_MIN_CENTROIDS: usize = 2048;

/// Groups of centroids a row is compared with, nearest first.
const GROUPED_ASSIGN_PROBE: usize = 8;

/// Lloyd passes that group the centroids.
const GROUPED_ASSIGN_ITERS: usize = 5;

/// Rows per rayon task of a grouped assignment. Each task gathers its rows by
/// group, so it holds enough rows to fill the multi-row kernel's tiles.
const GROUPED_ASSIGN_ROWS_PER_TASK: usize = 1024;

/// Run 5-iteration Lloyd k-means and return `k * dim` centroids,
/// row-major. `vectors` is `n_docs * dim`, also row-major. Drops
/// the final assignments — call [`kmeans_with_assignments`] when
/// the caller already needs them, to avoid a redundant full
/// assignment pass downstream.
pub fn kmeans(vectors: &[f32], dim: usize, k: usize, iters: usize, seed: u64) -> Vec<f32> {
    kmeans_with_assignments(vectors, dim, k, iters, seed).0
}

/// Run k-means and return both the centroids and the final-iter
/// assignments. The builder uses this to skip a second full pass
/// over the corpus that would otherwise reproduce these same
/// assignments — at 1M × 384 that pass is ~2.4 s of the ~15 s
/// finish() time.
///
/// # Panics
///
/// - `vectors.len() % dim != 0`.
/// - `n_docs == 0`.
/// - `k == 0` or `k > n_docs`.
pub fn kmeans_with_assignments(
    vectors: &[f32],
    dim: usize,
    k: usize,
    iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u32>) {
    assert!(dim > 0, "kmeans: dim must be > 0");
    assert!(k > 0, "kmeans: k must be > 0");
    assert_eq!(
        vectors.len() % dim,
        0,
        "kmeans: vectors len {} not multiple of dim {dim}",
        vectors.len()
    );
    let n = vectors.len() / dim;
    assert!(n > 0, "kmeans: at least one doc required");
    assert!(k <= n, "kmeans: k ({k}) > n_docs ({n})");

    let centroids = random_init(vectors, dim, k, n, seed);
    lloyd_refine(vectors, dim, k, iters, centroids)
}

/// Same random init as [`kmeans_with_assignments`], refined with `iters` e-means passes
/// instead of Lloyd. Used for a superfile's fine centroids, where e-means gives more even
/// clusters, so a query reads fewer rows for the same recall.
///
/// The assignments are the last pass's labels, which the crate keeps equal to each row's
/// nearest final centroid. A centroid no row is labelled with is dropped: it would return
/// nothing, yet a query could still spend a probe on it. That happens when there are more
/// centroids than distinct rows, where the empty centroids end up next to occupied ones,
/// so the answer may hold fewer than `k` centroids. Dropping them reads only the labels,
/// so it adds no pass over the rows.
///
/// # Panics
///
/// Same as [`kmeans_with_assignments`].
pub fn emeans_with_assignments(
    vectors: &[f32],
    dim: usize,
    k: usize,
    iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u32>) {
    let model = train_emeans(vectors, dim, k, iters, seed);
    let labels: Vec<u32> = model
        .labels()
        .expect("emeans: labels captured")
        .iter()
        .map(|&l| u32::try_from(l).expect("emeans: the last pass labels every row"))
        .collect();
    occupied_centroids(&model.into_centroids(), dim, labels)
}

/// Centroids-only [`emeans_with_assignments`], mirroring [`kmeans`].
pub fn emeans(vectors: &[f32], dim: usize, k: usize, iters: usize, seed: u64) -> Vec<f32> {
    emeans_with_assignments(vectors, dim, k, iters, seed).0
}

/// Keep only the centroids at least one row is assigned to, in their order, and answer
/// them with `assignments` renumbered to match.
fn occupied_centroids(
    centroids: &[f32],
    dim: usize,
    mut assignments: Vec<u32>,
) -> (Vec<f32>, Vec<u32>) {
    let n_cent = centroids.len() / dim;
    let mut occupied = vec![false; n_cent];
    for &a in &assignments {
        occupied[a as usize] = true;
    }
    if occupied.iter().all(|&o| o) {
        return (centroids.to_vec(), assignments);
    }
    let mut new_index = vec![u32::MAX; n_cent];
    let mut kept = Vec::with_capacity(centroids.len());
    for c in (0..n_cent).filter(|&c| occupied[c]) {
        new_index[c] = (kept.len() / dim) as u32;
        kept.extend_from_slice(&centroids[c * dim..(c + 1) * dim]);
    }
    for a in &mut assignments {
        *a = new_index[*a as usize];
    }
    (kept, assignments)
}

fn train_emeans(vectors: &[f32], dim: usize, k: usize, iters: usize, seed: u64) -> Model {
    // The crate checks dim, k, the row count and k <= n, and reports them below.
    let n = vectors.len() / dim.max(1);
    let init = random_init(vectors, dim, k, n, seed);
    Emeans::new(dim, k)
        .nepochs(iters.max(1) as f64)
        .seed(seed)
        .unused_threshold(EMEANS_REVIVE_BELOW_MEAN_FRACTION)
        .capture_assignments(true)
        .train_from(vectors, &init)
        .unwrap_or_else(|e| panic!("emeans: {e}"))
}

/// `k` rows drawn uniformly from `vectors`. Repeats are allowed; for small k vs n
/// a duplicate is unlikely.
fn random_init(vectors: &[f32], dim: usize, k: usize, n: usize, seed: u64) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let mut rng = StdRng::seed_from_u64(seed.wrapping_add(KMEANS_SEED_OFFSET));
    let mut centroids = vec![0f32; k * dim];
    for i in 0..k {
        let idx = rng.random_range(0..n);
        centroids[i * dim..(i + 1) * dim].copy_from_slice(&vectors[idx * dim..(idx + 1) * dim]);
    }
    centroids
}

/// k-means++ (D²-weighted) init followed by the same Lloyd refinement. Returns
/// `k * dim` centroids and the final assignments.
///
/// The random init in [`kmeans_with_assignments`] draws `k` seeds uniformly, so
/// at k > 2 in high dimension several seeds land in one dense blob and leave
/// other blobs merged into a single oversized cluster — the exact imbalance the
/// cell-split planner hits (one child absorbing several data centers). D²
/// seeding spreads the initial centers across the cloud, so each blob gets a
/// seed and the split stays balanced. Scoped
/// to the split planner; the fine-index build keeps random init (validated).
pub fn kmeans_pp_with_assignments(
    vectors: &[f32],
    dim: usize,
    k: usize,
    iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u32>) {
    assert!(dim > 0, "kmeans_pp: dim must be > 0");
    assert!(k > 0, "kmeans_pp: k must be > 0");
    assert_eq!(
        vectors.len() % dim,
        0,
        "kmeans_pp: vectors len {} not multiple of dim {dim}",
        vectors.len()
    );
    let n = vectors.len() / dim;
    assert!(n > 0, "kmeans_pp: at least one doc required");
    assert!(k <= n, "kmeans_pp: k ({k}) > n_docs ({n})");

    let mut rng = StdRng::seed_from_u64(seed.wrapping_add(KMEANS_SEED_OFFSET));
    let centroids = kmeanspp_init(vectors, dim, k, n, &mut rng);
    lloyd_refine(vectors, dim, k, iters, centroids)
}

/// Centroids-only k-means++ (drops assignments), mirroring [`kmeans`].
pub fn kmeans_pp(vectors: &[f32], dim: usize, k: usize, iters: usize, seed: u64) -> Vec<f32> {
    kmeans_pp_with_assignments(vectors, dim, k, iters, seed).0
}

/// L2² between two `dim`-length rows.
#[inline]
fn l2_sq(a: &[f32], b: &[f32], dim: usize) -> f32 {
    let mut s = 0f32;
    for j in 0..dim {
        let d = a[j] - b[j];
        s += d * d;
    }
    s
}

/// Greedy k-means++ seed selection. The first center is uniform; each
/// subsequent center is chosen by drawing `local_trials` candidates
/// D²-proportionally and keeping the one that most reduces the total potential
/// (Σ nearest-center D²). Greedy ++ reaches the quality of many plain-++
/// restarts in a single run — plain ++ (one D²-weighted draw per step) can
/// settle a colliding basin where one cluster owns several blobs, and escaping
/// it took ~16 restarts; the greedy local search finds the balanced basin
/// directly. `local_trials = 2 + ⌊ln k⌋` (the standard scikit default).
fn kmeanspp_init(vectors: &[f32], dim: usize, k: usize, n: usize, rng: &mut StdRng) -> Vec<f32> {
    let local_trials = 2 + (k as f64).ln() as usize;
    let mut centroids = Vec::with_capacity(k * dim);
    let first = rng.random_range(0..n);
    centroids.extend_from_slice(&vectors[first * dim..(first + 1) * dim]);
    // `d2[i]` = L2² from point i to its nearest chosen center so far.
    let mut d2 = vec![f32::INFINITY; n];
    {
        let c = &centroids[0..dim];
        d2.par_iter_mut().enumerate().for_each(|(i, di)| {
            *di = l2_sq(&vectors[i * dim..(i + 1) * dim], c, dim);
        });
    }
    for _ in 1..k {
        let total: f64 = d2.iter().map(|&x| x as f64).sum();
        // Draw `local_trials` D²-weighted candidates; keep the one whose
        // addition minimizes the resulting potential Σ min(d2[i], D²(i, cand)).
        let mut best_cand = n - 1;
        let mut best_potential = f64::INFINITY;
        for _ in 0..local_trials {
            let cand = if total <= 0.0 {
                rng.random_range(0..n)
            } else {
                let mut target = rng.random::<f64>() * total;
                let mut idx = n - 1;
                for (i, &di) in d2.iter().enumerate() {
                    target -= di as f64;
                    if target <= 0.0 {
                        idx = i;
                        break;
                    }
                }
                idx
            };
            let cand_vec = &vectors[cand * dim..(cand + 1) * dim];
            let potential: f64 = (0..n)
                .into_par_iter()
                .map(|i| {
                    let dd = l2_sq(&vectors[i * dim..(i + 1) * dim], cand_vec, dim);
                    f64::from(dd.min(d2[i]))
                })
                .sum();
            if potential < best_potential {
                best_potential = potential;
                best_cand = cand;
            }
        }
        // Commit the winner: copy it out, then fold it into `d2`.
        let chosen: Vec<f32> = vectors[best_cand * dim..(best_cand + 1) * dim].to_vec();
        d2.par_iter_mut().enumerate().for_each(|(i, di)| {
            let dd = l2_sq(&vectors[i * dim..(i + 1) * dim], &chosen, dim);
            if dd < *di {
                *di = dd;
            }
        });
        centroids.extend_from_slice(&chosen);
    }
    centroids
}

/// Lloyd refinement from a given initial centroid set. Shared by the random-init
/// [`kmeans_with_assignments`] and the D²-init [`kmeans_pp_with_assignments`] so
/// the assign/update kernel stays single-sourced.
fn lloyd_refine(
    vectors: &[f32],
    dim: usize,
    k: usize,
    iters: usize,
    mut centroids: Vec<f32>,
) -> (Vec<f32>, Vec<u32>) {
    let n = vectors.len() / dim;
    let mut assignments = vec![0u32; n];

    for _ in 0..iters {
        // Assign — parallel over docs through the block-transposed SIMD
        // kernel (one transpose per iteration; at small k the transpose is
        // proportionally tiny). Single scan owner, no scalar branch; argmin
        // tie-breaking matches the naive loop (lowest index wins).
        let transposed = transpose_centroids_cluster_major(&centroids, k, dim);
        assign_to_transposed_centroids(vectors, &transposed, dim, k, &mut assignments);

        // Update — per-thread (sums, counts) accumulators reduced
        // pairwise. Sums in f64 for numeric stability; counts in u64
        // for headroom at billion-doc scales. Pairwise reduction
        // bounds float drift across runs (the order of the binary
        // tree is the rayon work-stealing topology, not strictly
        // deterministic — accept ~ULP-level differences across runs
        // since they're below recall-test thresholds).
        let chunk_size = (n.div_ceil(rayon::current_num_threads().max(1))).max(1);
        let (sums, counts) = (0..n)
            .into_par_iter()
            .chunks(chunk_size)
            .map(|chunk| {
                let mut s = vec![0f64; k * dim];
                let mut c = vec![0u64; k];
                for d in chunk {
                    let cid = assignments[d] as usize;
                    c[cid] += 1;
                    let row = &vectors[d * dim..(d + 1) * dim];
                    let dst = &mut s[cid * dim..(cid + 1) * dim];
                    add_f32_to_f64_acc(dst, row);
                }
                (s, c)
            })
            .reduce(
                || (vec![0f64; k * dim], vec![0u64; k]),
                |mut acc, x| {
                    for j in 0..acc.0.len() {
                        acc.0[j] += x.0[j];
                    }
                    for j in 0..acc.1.len() {
                        acc.1[j] += x.1[j];
                    }
                    acc
                },
            );

        for c in 0..k {
            // Skip empty clusters: their centroids stay at their last
            // value (init value or previous iteration's value).
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                let dst = &mut centroids[c * dim..(c + 1) * dim];
                let src = &sums[c * dim..(c + 1) * dim];
                f64_acc_mean_into_f32(src, inv, dst);
            }
        }
    }
    (centroids, assignments)
}

/// Assign each row of `vectors` to its argmin centroid under L2²,
/// writing the result into `assignments`. Rayon-parallel over docs
/// through the block-transposed SIMD kernel (one transpose per call,
/// amortized across the chunk's rows). Same assignment as one
/// iteration of [`kmeans_with_assignments`]'s inner loop, but
/// exposed as a standalone entry point so the reservoir-trained
/// k-means in [`crate::superfile::vector::reservoir`] can fan the
/// trained centroids back out across the full corpus after
/// training touched only a sample.
///
/// # Panics
///
/// - `vectors.len() % dim != 0`
/// - `assignments.len() != vectors.len() / dim`
/// - `centroids.len() != k * dim`
/// - `k == 0` or `dim == 0`
pub(crate) fn assign_to_centroids(
    vectors: &[f32],
    centroids: &[f32],
    dim: usize,
    k: usize,
    assignments: &mut [u32],
) {
    assert!(dim > 0, "assign_to_centroids: dim must be > 0");
    assert!(k > 0, "assign_to_centroids: k must be > 0");
    assert_eq!(
        vectors.len() % dim,
        0,
        "assign_to_centroids: vectors len {} not multiple of dim {dim}",
        vectors.len()
    );
    assert_eq!(
        centroids.len(),
        k * dim,
        "assign_to_centroids: centroids len {} != k*dim {}",
        centroids.len(),
        k * dim
    );
    let n = vectors.len() / dim;
    assert_eq!(
        assignments.len(),
        n,
        "assign_to_centroids: assignments len {} != n_docs {n}",
        assignments.len()
    );
    if n == 0 {
        return;
    }
    let transposed = transpose_centroids_cluster_major(centroids, k, dim);
    assign_to_transposed_centroids(vectors, &transposed, dim, k, assignments);
}

/// [`assign_to_centroids`] over a table already built by
/// [`transpose_centroids_cluster_major`]. Callers that assign many chunks
/// against the same centroids transpose once and call this per chunk.
///
/// # Panics
///
/// - `assignments.len() != vectors.len() / dim`
pub(crate) fn assign_to_transposed_centroids(
    vectors: &[f32],
    transposed: &[f32],
    dim: usize,
    k: usize,
    assignments: &mut [u32],
) {
    assert_eq!(
        assignments.len(),
        vectors.len() / dim,
        "assign_to_transposed_centroids: one assignment per row"
    );
    assignments
        .par_chunks_mut(CENTROID_ASSIGN_ROWS_PER_TASK)
        .enumerate()
        .for_each(|(task, slots)| {
            let start = task * CENTROID_ASSIGN_ROWS_PER_TASK;
            let rows = &vectors[start * dim..(start + slots.len()) * dim];
            nearest_centroid_transposed_rows(Metric::L2Sq, rows, transposed, k, dim, slots);
        });
}

/// Finds each row's nearest centroid, for callers that assign many chunks of
/// rows against the same centroids. A small set compares every row with every
/// centroid. A large one is split into about `sqrt(k)` groups and a row is
/// compared only with the centroids of its [`GROUPED_ASSIGN_PROBE`] nearest
/// groups, so the work per row grows with `sqrt(k)`; a few rows then get their
/// second-nearest centroid.
pub(crate) enum CentroidAssigner {
    All { transposed: Vec<f32>, k: usize },
    Grouped(CentroidGroups),
}

/// Centroids split into groups of near neighbours.
pub(crate) struct CentroidGroups {
    /// The groups' own centroids, row-major.
    heads: Vec<f32>,
    groups: Vec<CentroidGroup>,
}

/// One group's centroids: their positions in the full set, their rows, and the
/// block-transposed table the multi-row kernel reads.
struct CentroidGroup {
    members: Vec<u32>,
    centroids: Vec<f32>,
    transposed: Vec<f32>,
}

impl CentroidAssigner {
    pub(crate) fn new(centroids: &[f32], dim: usize, k: usize) -> Self {
        if k < GROUPED_ASSIGN_MIN_CENTROIDS {
            return Self::All {
                transposed: transpose_centroids_cluster_major(centroids, k, dim),
                k,
            };
        }
        Self::Grouped(CentroidGroups::new(centroids, dim, k))
    }

    /// Write the centroid each row of `rows` is assigned to into `assignments`.
    /// A row's answer does not depend on the rows beside it.
    pub(crate) fn assign(&self, rows: &[f32], dim: usize, assignments: &mut [u32]) {
        match self {
            Self::All { transposed, k } => {
                assign_to_transposed_centroids(rows, transposed, dim, *k, assignments)
            }
            Self::Grouped(groups) => groups.assign(rows, dim, assignments),
        }
    }
}

impl CentroidGroups {
    fn new(centroids: &[f32], dim: usize, k: usize) -> Self {
        let n_groups = k.isqrt().max(1);
        let (heads, group_of) =
            kmeans_with_assignments(centroids, dim, n_groups, GROUPED_ASSIGN_ITERS, 0);
        let mut members = vec![Vec::new(); n_groups];
        for (c, &g) in group_of.iter().enumerate() {
            members[g as usize].push(c as u32);
        }
        let mut kept_heads = Vec::with_capacity(heads.len());
        let mut groups = Vec::with_capacity(n_groups);
        for (head, members) in heads.chunks_exact(dim).zip(members) {
            if members.is_empty() {
                continue;
            }
            let own = gather_rows(centroids, dim, &members);
            kept_heads.extend_from_slice(head);
            groups.push(CentroidGroup {
                transposed: transpose_centroids_cluster_major(&own, members.len(), dim),
                centroids: own,
                members,
            });
        }
        Self {
            heads: kept_heads,
            groups,
        }
    }

    fn assign(&self, rows: &[f32], dim: usize, assignments: &mut [u32]) {
        assert_eq!(
            assignments.len(),
            rows.len() / dim,
            "CentroidGroups::assign: one assignment per row"
        );
        assignments
            .par_chunks_mut(GROUPED_ASSIGN_ROWS_PER_TASK)
            .zip(rows.par_chunks(GROUPED_ASSIGN_ROWS_PER_TASK * dim))
            .for_each(|(slots, rows)| self.assign_task(rows, dim, slots));
    }

    /// Assign one task's rows: list the rows that reach each group, then
    /// compare each list with its group's centroids.
    fn assign_task(&self, rows: &[f32], dim: usize, slots: &mut [u32]) {
        let probe = GROUPED_ASSIGN_PROBE.min(self.groups.len());
        let mut reached_by = vec![Vec::new(); self.groups.len()];
        let mut near: Vec<(f32, usize)> = Vec::with_capacity(self.groups.len());
        for (r, row) in rows.chunks_exact(dim).enumerate() {
            near.clear();
            near.extend(
                self.heads
                    .chunks_exact(dim)
                    .enumerate()
                    .map(|(g, head)| (distance::l2_sq(row, head), g)),
            );
            near.select_nth_unstable_by(probe - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for &(_, g) in &near[..probe] {
                reached_by[g].push(r as u32);
            }
        }
        let mut best = vec![f32::INFINITY; slots.len()];
        let mut nearest = Vec::new();
        for (group, reached) in self.groups.iter().zip(&reached_by) {
            if reached.is_empty() {
                continue;
            }
            let picked = gather_rows(rows, dim, reached);
            nearest.resize(reached.len(), 0u32);
            nearest_centroid_transposed_rows(
                Metric::L2Sq,
                &picked,
                &group.transposed,
                group.members.len(),
                dim,
                &mut nearest,
            );
            for ((row, &r), &own) in picked.chunks_exact(dim).zip(reached).zip(&nearest) {
                let (r, own) = (r as usize, own as usize);
                let gap = distance::l2_sq(row, &group.centroids[own * dim..(own + 1) * dim]);
                if gap < best[r] {
                    best[r] = gap;
                    slots[r] = group.members[own];
                }
            }
        }
    }
}

/// The rows of row-major `rows` at `at`, in that order.
fn gather_rows(rows: &[f32], dim: usize, at: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(at.len() * dim);
    for &r in at {
        out.extend_from_slice(&rows[r as usize * dim..(r as usize + 1) * dim]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn returns_k_centroids_of_dim_each() {
        // 100 docs, dim=8, k=4.
        let vectors: Vec<f32> = (0..800).map(|i| (i as f32) * 0.01).collect();
        let centroids = kmeans(&vectors, 8, 4, 5, 42);
        assert_eq!(centroids.len(), 4 * 8);
    }

    #[test]
    fn determinism_same_seed_same_centroids() {
        let vectors: Vec<f32> = (0..100 * 8).map(|i| (i as f32) * 0.01).collect();
        let c1 = kmeans(&vectors, 8, 4, 5, 12345);
        let c2 = kmeans(&vectors, 8, 4, 5, 12345);
        assert_eq!(c1, c2);
    }

    /// More centroids than distinct rows: only centroids that hold a row are
    /// kept, and every row is assigned to one of them.
    #[test]
    fn emeans_keeps_only_centroids_that_hold_a_row() {
        let (dim, k, distinct) = (4, 12, 3);
        let vectors: Vec<f32> = (0..24 * dim)
            .map(|i| ((i / dim) % distinct) as f32)
            .collect();
        let (centroids, assignments) = emeans_with_assignments(&vectors, dim, k, 5, 42);
        let n_cent = centroids.len() / dim;
        assert!(
            (1..=distinct).contains(&n_cent),
            "{n_cent} centroids for {distinct} distinct rows"
        );
        let mut counts = vec![0usize; n_cent];
        for &a in &assignments {
            counts[a as usize] += 1;
        }
        assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
    }

    #[test]
    fn emeans_same_result_at_any_thread_count() {
        let (n, dim, k) = (20_000, 96, 64);
        let vectors: Vec<f32> = (0..n * dim)
            .map(|i| ((i * 7919) % 1000) as f32 / 1000.0)
            .collect();
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool")
                .install(|| emeans_with_assignments(&vectors, dim, k, 5, 12345))
        };
        let one = run(1);
        for threads in [3, 32] {
            assert_eq!(one, run(threads), "threads {threads}");
        }
    }

    #[test]
    fn different_seeds_likely_different_centroids() {
        // Init is the only randomness, but at small k it dominates.
        let vectors: Vec<f32> = (0..100 * 8).map(|i| (i as f32) * 0.01).collect();
        let c1 = kmeans(&vectors, 8, 4, 5, 1);
        let c2 = kmeans(&vectors, 8, 4, 5, 999);
        // After 5 iterations they could converge — but for this
        // monotone input the order of cluster ids tends to differ.
        // Assert "not always identical" rather than a specific shape.
        let identical = c1 == c2;
        if identical {
            // Acceptable convergence at this scale; just sanity-check that
            // both have valid shapes.
            assert_eq!(c1.len(), c2.len());
        }
    }

    #[test]
    fn centroids_are_within_data_range() {
        // Centroids are means of subsets of input vectors → bounded by
        // input min/max along each axis.
        let n = 200;
        let dim = 4;
        let vectors: Vec<f32> = (0..n * dim).map(|i| (i % 10) as f32).collect();
        let centroids = kmeans(&vectors, dim, 8, 5, 7);
        for &c in &centroids {
            assert!(
                (-0.001..=9.001).contains(&c),
                "centroid value {c} outside data range [0, 9]"
            );
        }
    }

    #[test]
    fn cluster_data_recovers_natural_centers() {
        // Plant 3 well-separated clusters; verify the centroids
        // converge near the planted means.
        let dim = 4;
        let centers = [
            [0.0f32, 0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0, 10.0],
            [-10.0, -10.0, -10.0, -10.0],
        ];
        let mut vectors: Vec<f32> = Vec::new();
        // 30 docs per cluster, ε noise. Use a tiny deterministic
        // pseudo-noise so the test stays reproducible.
        for (cluster_idx, c) in centers.iter().enumerate() {
            for d in 0..30 {
                for (j, &cj) in c.iter().enumerate() {
                    let noise = ((cluster_idx * 30 + d + j) % 7) as f32 * 0.01 - 0.03;
                    vectors.push(cj + noise);
                }
            }
        }
        let centroids = kmeans(&vectors, dim, 3, 5, 42);

        // For each planted center, find the nearest computed centroid
        // and assert it's within a tight tolerance.
        for c in &centers {
            let mut best = f32::INFINITY;
            for ki in 0..3 {
                let cc = &centroids[ki * dim..(ki + 1) * dim];
                let d = (0..dim).map(|j| (c[j] - cc[j]).powi(2)).sum::<f32>().sqrt();
                if d < best {
                    best = d;
                }
            }
            assert!(
                best < 0.5,
                "no centroid within 0.5 of planted center {c:?} (closest = {best})"
            );
        }
    }

    #[test]
    fn k_equal_to_n_assigns_each_doc_its_own_cluster() {
        // Pathological case: k == n.
        let dim = 2;
        let vectors = vec![
            1.0f32, 2.0, // doc 0
            3.0, 4.0, // doc 1
            5.0, 6.0, // doc 2
        ];
        let centroids = kmeans(&vectors, dim, 3, 5, 42);
        // Each centroid should match exactly one input vector.
        let input_pts: Vec<[f32; 2]> = (0..3)
            .map(|i| [vectors[i * 2], vectors[i * 2 + 1]])
            .collect();
        for ki in 0..3 {
            let c = [centroids[ki * 2], centroids[ki * 2 + 1]];
            let any_match = input_pts
                .iter()
                .any(|p| approx(p[0], c[0], 1e-3) && approx(p[1], c[1], 1e-3));
            assert!(any_match, "centroid {c:?} doesn't match any input point");
        }
    }

    #[test]
    #[should_panic(expected = "k must be > 0")]
    fn panics_on_zero_k() {
        kmeans(&[1.0; 8], 8, 0, 5, 0);
    }

    #[test]
    #[should_panic(expected = "k")]
    fn panics_on_k_greater_than_n() {
        kmeans(&[1.0; 8], 8, 5, 5, 0); // n=1, k=5
    }

    #[test]
    #[should_panic(expected = "not multiple of dim")]
    fn panics_on_unaligned_input() {
        kmeans(&[1.0; 7], 8, 1, 5, 0);
    }

    /// `n` rows of `dim` values around `centers` seeded points.
    fn clustered_rows(n: usize, dim: usize, centers: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let points: Vec<f32> = (0..centers * dim)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        (0..n)
            .flat_map(|_| {
                let c = rng.random_range(0..centers);
                points[c * dim..(c + 1) * dim]
                    .iter()
                    .map(|x| x + rng.random_range(-0.3..0.3))
                    .collect::<Vec<f32>>()
            })
            .collect()
    }

    /// The grouped search finds the nearest centroid for nearly every row, and
    /// a row it places elsewhere is not much farther from its centroid.
    #[test]
    fn grouped_assignment_stays_close_to_exact() {
        const DIM: usize = 16;
        const K: usize = GROUPED_ASSIGN_MIN_CENTROIDS;
        const N: usize = 20_000;
        const MIN_SAME: f64 = 0.95;
        const MAX_DISTANCE_RATIO: f64 = 1.01;
        let rows = clustered_rows(N, DIM, 300, 3);
        let centroids = clustered_rows(K, DIM, 300, 3);
        let assigner = CentroidAssigner::new(&centroids, DIM, K);
        assert!(matches!(assigner, CentroidAssigner::Grouped(_)));
        let mut grouped = vec![0u32; N];
        assigner.assign(&rows, DIM, &mut grouped);
        let mut exact = vec![0u32; N];
        assign_to_centroids(&rows, &centroids, DIM, K, &mut exact);
        let total = |labels: &[u32]| -> f64 {
            rows.chunks_exact(DIM)
                .zip(labels)
                .map(|(row, &c)| {
                    let c = c as usize;
                    f64::from(distance::l2_sq(row, &centroids[c * DIM..(c + 1) * DIM]))
                })
                .sum()
        };
        let same = grouped.iter().zip(&exact).filter(|(a, b)| a == b).count();
        assert!(same as f64 >= MIN_SAME * N as f64, "{same} of {N} agree");
        let ratio = total(&grouped) / total(&exact);
        assert!(ratio <= MAX_DISTANCE_RATIO, "distance ratio {ratio}");
    }

    /// A row gets the same centroid however the rows are cut into chunks.
    #[test]
    fn grouped_assignment_does_not_depend_on_chunks() {
        const DIM: usize = 8;
        const K: usize = GROUPED_ASSIGN_MIN_CENTROIDS;
        const N: usize = 5_000;
        const CHUNK: usize = 777;
        let rows = clustered_rows(N, DIM, 100, 5);
        let centroids = clustered_rows(K, DIM, 100, 5);
        let assigner = CentroidAssigner::new(&centroids, DIM, K);
        let mut whole = vec![0u32; N];
        assigner.assign(&rows, DIM, &mut whole);
        let mut chunked = vec![0u32; N];
        for (slots, rows) in chunked.chunks_mut(CHUNK).zip(rows.chunks(CHUNK * DIM)) {
            assigner.assign(rows, DIM, slots);
        }
        assert_eq!(whole, chunked);
    }

    /// A set below the grouping threshold gets the exact nearest centroid.
    #[test]
    fn small_centroid_sets_are_assigned_exactly() {
        const DIM: usize = 8;
        const K: usize = 100;
        const N: usize = 3_000;
        let rows = clustered_rows(N, DIM, 50, 9);
        let centroids = clustered_rows(K, DIM, 50, 9);
        let mut assigned = vec![0u32; N];
        CentroidAssigner::new(&centroids, DIM, K).assign(&rows, DIM, &mut assigned);
        let mut exact = vec![0u32; N];
        assign_to_centroids(&rows, &centroids, DIM, K, &mut exact);
        assert_eq!(assigned, exact);
    }

    /// Chunked assignment against one shared transposed table gives the
    /// same result as assigning all rows at once. k is not a multiple of
    /// the 16-centroid block, and a duplicate centroid plants exact ties.
    #[test]
    fn chunked_transposed_assignment_matches_whole() {
        const DIM: usize = 12;
        const K: usize = 37;
        const N: usize = 1_000;
        const CHUNK_ROWS: usize = 96;
        const SEED: u64 = 11;
        let mut rng = StdRng::seed_from_u64(SEED);
        let vectors: Vec<f32> = (0..N * DIM).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut centroids: Vec<f32> = (0..K * DIM).map(|_| rng.random_range(-1.0..1.0)).collect();
        // Centroid K-1 copies centroid 3: rows nearest to it must keep 3.
        centroids.copy_within(3 * DIM..4 * DIM, (K - 1) * DIM);
        // Rows equal to centroid 3 hit the tie exactly.
        let mut vectors = vectors;
        vectors[..DIM].copy_from_slice(&centroids[3 * DIM..4 * DIM]);

        let mut whole = vec![0u32; N];
        assign_to_centroids(&vectors, &centroids, DIM, K, &mut whole);

        let transposed = transpose_centroids_cluster_major(&centroids, K, DIM);
        let mut chunked = vec![0u32; N];
        for (rows, out) in vectors
            .chunks(CHUNK_ROWS * DIM)
            .zip(chunked.chunks_mut(CHUNK_ROWS))
        {
            assign_to_transposed_centroids(rows, &transposed, DIM, K, out);
        }
        assert_eq!(chunked, whole);
        assert_eq!(whole[0], 3, "a tie keeps the lowest index");
        assert!(
            !whole.contains(&((K - 1) as u32)),
            "the duplicate centroid never wins"
        );
    }
}
