// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Process-wide cache of the fine-centroid graphs (the drain's placement graph
//! and the graph queries route with), so a new generation updates the previous
//! generation's graph instead of rebuilding it over every fine centroid.
//!
//! A drain adds fine clusters (its own k-means output) and a merge or split
//! removes some, but most clusters survive from one drain to the next.
//! A key is made from the centroid's bytes, so it names a centroid for good.
//! The cached graph is updated by turning the nodes whose keys are gone into
//! holes ([`Hnsw::unlink_nodes`]) and appending the new keys in
//! key order ([`Hnsw::extend`]), so the work grows with what changed
//! rather than with the table, and a centroid keeps its node id from one
//! generation to the next until the graph is rebuilt.
//!
//! The cache lives in the process rather than on a table handle because a
//! long-running process may open a new connection for each drain. An entry is
//! matched to a table by sharing a superfile with it: superfile ids are
//! unique, while two tables can hold equal centroids. A process restart costs
//! one full build.

use std::{
    collections::HashSet,
    sync::{LazyLock, Mutex, MutexGuard, PoisonError},
};

use uuid::Uuid;

use crate::{
    superfile::vector::{
        distance::Metric,
        hnsw::{Hnsw, HnswParams, NodeScorer},
    },
    supertable::schema::FieldId,
};

/// One fine centroid: an id of its bytes, its cell in a placement graph (a
/// router graph has none), and 0.
pub(crate) type FineNodeKey = (Uuid, Option<u32>, u32);

/// What a cached graph is for. The two cover different node sets (a router
/// graph leaves out empty and superseded cells), so each is cached apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphRole {
    /// The drain's graph for placing rows in cells.
    Placement,
    /// The graph queries route with.
    Router,
}

/// Graphs kept at once. Each holds adjacency for every fine centroid of one
/// table column (about 1.2 GB at 8.5M centroids), so the cache stays small.
pub(crate) const MAX_CACHED_GRAPHS: usize = 4;

/// How many times over a graph's nodes may be removed or added, counted over
/// every update since its last full build, before it is rebuilt instead of
/// updated. Compaction re-clusters a table's newest files on every pass, so a
/// third of a small table's nodes can change at once, and an updated graph
/// searches as well as a fresh build through many such passes. The bound only
/// stops one graph from being patched forever.
const MAX_CHANGED_MULTIPLE: f64 = 4.0;

/// A graph over one table column's fine centroids, with the key of each node.
struct CachedGraph {
    role: GraphRole,
    column: FieldId,
    dim: usize,
    metric: Metric,
    /// `keys[node]` is the centroid behind graph node `node`; `None` for a
    /// hole.
    keys: Vec<Option<FineNodeKey>>,
    superfiles: HashSet<Uuid>,
    graph: Hnsw,
    /// Nodes removed (holes) plus nodes added over the updates since the
    /// last full build.
    changed_since_build: usize,
}

impl CachedGraph {
    /// Whether this is the `role` graph of the table column that owns any of
    /// `superfiles`.
    fn covers<'a>(
        &self,
        role: GraphRole,
        column: FieldId,
        dim: usize,
        metric: Metric,
        mut superfiles: impl Iterator<Item = &'a Uuid>,
    ) -> bool {
        self.role == role
            && self.column == column
            && self.dim == dim
            && self.metric == metric
            && superfiles.any(|id| self.superfiles.contains(id))
    }
}

/// The cache, usable after a panic elsewhere left the lock poisoned: every
/// entry is replaced whole, so none is ever left half-written.
fn lock_cache() -> MutexGuard<'static, Vec<CachedGraph>> {
    CACHE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Cached graphs, least recently stored first.
static CACHE: LazyLock<Mutex<Vec<CachedGraph>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// How a [`cached_graph`] call produced its graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphSource {
    /// No usable cached graph: built over every centroid.
    Built,
    /// A cached graph was updated with this many removed and added nodes.
    Updated { removed: usize, added: usize },
}

/// The `role` graph over `keys`, which must be sorted and distinct. A cached
/// graph of the same role and table column is updated while few enough of its
/// nodes have changed since its last full build; otherwise the graph is built
/// over every key. Returns the graph, its scorer, `order` (`order[node]` is
/// the index into `keys` of graph node `node`, or `None` for a hole) and how
/// the graph was produced. `superfiles` are the table's, which the cached graph
/// is matched by. `make_scorer` receives `order` and must score the
/// centroids of `keys` in that order, with any vector of the right dimension
/// in a hole's place (a hole is never scored). `parallel` inserts over the
/// caller's rayon pool; serial gives the same graph for the same inputs. The
/// result is cached for the next call.
pub(crate) fn cached_graph<S, F>(
    role: GraphRole,
    column: FieldId,
    dim: usize,
    metric: Metric,
    superfiles: HashSet<Uuid>,
    keys: &[FineNodeKey],
    parallel: bool,
    make_scorer: F,
) -> (Hnsw, S, Vec<Option<usize>>, GraphSource)
where
    S: NodeScorer + Sync,
    F: FnOnce(&[Option<usize>]) -> S,
{
    debug_assert!(
        keys.windows(2).all(|w| w[0] < w[1]),
        "keys must be sorted and distinct"
    );
    let params = HnswParams::default();
    let (graph, scorer, order, source, changed_since_build) =
        match take_cached(role, column, dim, metric, &superfiles).map(without_most_holes) {
            Some(cached) => match update_plan(&cached.keys, cached.changed_since_build, keys) {
                Some((gone, order, added)) => {
                    let scorer = make_scorer(&order);
                    let removed = gone.len();
                    let changed = cached.changed_since_build + removed + added;
                    let kept = cached.graph.unlink_nodes(&gone, &scorer);
                    let graph = if parallel {
                        kept.extend(&scorer, params)
                    } else {
                        kept.extend_serial(&scorer, params)
                    }
                    .link_unreached(&scorer);
                    (
                        graph,
                        scorer,
                        order,
                        GraphSource::Updated { removed, added },
                        changed,
                    )
                }
                None => build(keys, params, parallel, make_scorer),
            },
            None => build(keys, params, parallel, make_scorer),
        };
    store(CachedGraph {
        role,
        column,
        dim,
        metric,
        keys: order.iter().map(|i| i.map(|i| keys[i])).collect(),
        superfiles,
        graph: graph.clone(),
        changed_since_build,
    });
    (graph, scorer, order, source)
}

fn build<S, F>(
    keys: &[FineNodeKey],
    params: HnswParams,
    parallel: bool,
    make_scorer: F,
) -> (Hnsw, S, Vec<Option<usize>>, GraphSource, usize)
where
    S: NodeScorer + Sync,
    F: FnOnce(&[Option<usize>]) -> S,
{
    let order: Vec<Option<usize>> = (0..keys.len()).map(Some).collect();
    let scorer = make_scorer(&order);
    let graph = if parallel {
        Hnsw::build(&scorer, params)
    } else {
        Hnsw::build_serial(&scorer, params)
    }
    .link_unreached(&scorer);
    (graph, scorer, order, GraphSource::Built, 0)
}

/// How to turn a graph over `cached` into one over `keys`: the cached nodes
/// whose keys are gone (to become holes), the new node order (every cached
/// slot where it was, holes included, then the new keys in key order), and
/// the added count. `None` when this update together with the
/// `changed_before` nodes of earlier ones would change too much of the graph
/// to update rather than rebuild; a rebuild also clears the holes.
fn update_plan(
    cached: &[Option<FineNodeKey>],
    changed_before: usize,
    keys: &[FineNodeKey],
) -> Option<(Vec<u32>, Vec<Option<usize>>, usize)> {
    let mut present = vec![false; keys.len()];
    let mut gone = Vec::new();
    let mut order = Vec::with_capacity(cached.len() + keys.len());
    for (node, key) in cached.iter().enumerate() {
        match key.map(|key| keys.binary_search(&key)) {
            Some(Ok(i)) => {
                present[i] = true;
                order.push(Some(i));
            }
            Some(Err(_)) => {
                gone.push(node as u32);
                order.push(None);
            }
            None => order.push(None),
        }
    }
    let slots = order.len();
    order.extend((0..keys.len()).filter(|&i| !present[i]).map(Some));
    let added = order.len() - slots;
    let changed = changed_before + gone.len() + added;
    let live_before = cached.iter().filter(|key| key.is_some()).count();
    if changed as f64 > MAX_CHANGED_MULTIPLE * live_before.max(keys.len()) as f64 {
        return None;
    }
    Some((gone, order, added))
}

/// `cached` with its holes dropped once they outnumber its live nodes. This
/// renumbers the nodes, so a stored form written next is a fresh base.
fn without_most_holes(cached: CachedGraph) -> CachedGraph {
    let live = cached.keys.iter().flatten().count();
    if cached.keys.len() - live <= live {
        return cached;
    }
    let (graph, kept) = cached.graph.without_holes();
    let keys = kept
        .iter()
        .map(|&node| cached.keys[node as usize])
        .collect();
    CachedGraph {
        graph,
        keys,
        ..cached
    }
}

/// Remove and return the cached `role` graph of this table column, if any.
/// Taking it out keeps two concurrent builds for one table from updating the
/// same graph; the second builds from scratch.
fn take_cached(
    role: GraphRole,
    column: FieldId,
    dim: usize,
    metric: Metric,
    superfiles: &HashSet<Uuid>,
) -> Option<CachedGraph> {
    let mut cache = lock_cache();
    let at = cache
        .iter()
        .position(|c| c.covers(role, column, dim, metric, superfiles.iter()))?;
    Some(cache.remove(at))
}

/// Drop the cached `role` graph of the table column that owns any of
/// `superfiles`, so its next graph is built from scratch.
pub(crate) fn forget<'a>(
    role: GraphRole,
    column: FieldId,
    mut superfiles: impl Iterator<Item = &'a Uuid>,
) {
    let mut cache = lock_cache();
    let owned: HashSet<&Uuid> = superfiles.by_ref().collect();
    cache.retain(|c| {
        c.role != role || c.column != column || !c.superfiles.iter().any(|id| owned.contains(id))
    });
}

/// Cache `entry`, replacing any graph of the same table column a concurrent
/// build stored meanwhile, so the cache holds at most one per table column.
fn store(entry: CachedGraph) {
    let mut cache = lock_cache();
    cache.retain(|c| {
        !c.covers(
            entry.role,
            entry.column,
            entry.dim,
            entry.metric,
            entry.superfiles.iter(),
        )
    });
    cache.push(entry);
    if cache.len() > MAX_CACHED_GRAPHS {
        cache.remove(0);
    }
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;
    use crate::superfile::vector::hnsw::Fp32Scorer;

    /// Dimension of the test centroids.
    const DIM: usize = 16;
    /// Centroids per test cell.
    const PER_CELL: u32 = 50;

    /// Odd multipliers that spread each key part over the whole seed, so no
    /// two test keys share a seed (and so a centroid).
    const SEED_MIX: [u64; 3] = [
        0x9E37_79B9_7F4A_7C15,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
    ];

    fn centroid(key: &FineNodeKey) -> Vec<f32> {
        let seed = (key.0.as_u128() as u64).wrapping_mul(SEED_MIX[0])
            ^ u64::from(key.1.unwrap_or(0)).wrapping_mul(SEED_MIX[1])
            ^ u64::from(key.2).wrapping_mul(SEED_MIX[2]);
        let mut rng = StdRng::seed_from_u64(seed);
        (0..DIM).map(|_| rng.random::<f32>() - 0.5).collect()
    }

    fn cell_keys(superfile: u128, cell: u32) -> Vec<FineNodeKey> {
        (0..PER_CELL).map(|p| key(superfile, cell, p)).collect()
    }

    fn graph_over(
        column: FieldId,
        keys: &[FineNodeKey],
    ) -> (Hnsw, Fp32Scorer, Vec<Option<usize>>, GraphSource) {
        // A test key's first part stands for its superfile.
        graph_of(column, keys.iter().map(|key| key.0).collect(), keys)
    }

    fn graph_of(
        column: FieldId,
        superfiles: HashSet<Uuid>,
        keys: &[FineNodeKey],
    ) -> (Hnsw, Fp32Scorer, Vec<Option<usize>>, GraphSource) {
        cached_graph(
            GraphRole::Placement,
            column,
            DIM,
            Metric::L2Sq,
            superfiles,
            keys,
            true,
            |order| {
                let ordered: Vec<Vec<f32>> = order
                    .iter()
                    .map(|i| i.map_or_else(|| vec![0.0; DIM], |i| centroid(&keys[i])))
                    .collect();
                Fp32Scorer::from_vectors(&ordered, DIM, Metric::L2Sq)
            },
        )
    }

    #[test]
    fn a_second_drain_updates_the_cached_graph() {
        // A superfile id range no other test uses, so the shared cache cannot
        // match another test's graph.
        let base = 0xF1_0000_0000u128;
        let column = FieldId(7);
        let mut keys: Vec<FineNodeKey> = (0..20).flat_map(|c| cell_keys(base, c)).collect();
        keys.sort();
        let (_, _, _, source) = graph_over(column, &keys);
        assert_eq!(source, GraphSource::Built);

        // The next drain: one cell's clusters are gone, a new superfile adds two.
        let mut next: Vec<FineNodeKey> = keys.iter().copied().filter(|k| k.1 != Some(3)).collect();
        next.extend(cell_keys(base + 1, 0));
        next.extend(cell_keys(base + 1, 1));
        next.sort();
        let (graph, scorer, order, source) = graph_over(column, &next);
        assert_eq!(
            source,
            GraphSource::Updated {
                removed: PER_CELL as usize,
                added: 2 * PER_CELL as usize
            }
        );
        // The removed cell's nodes are holes; every key has a live node.
        assert_eq!(graph.len(), keys.len() + 2 * PER_CELL as usize);
        assert_eq!(graph.live_len(), next.len());
        // Every node is reachable by its own centroid, the new ones included.
        for (node, key) in order.iter().enumerate().step_by(17) {
            let Some(i) = key else {
                assert!(graph.is_hole(node as u32), "keyless node {node} is live");
                continue;
            };
            let found = graph.search(&scorer, &centroid(&next[*i]), 1, 64);
            assert_eq!(found[0].0, node as u32, "node {node} unreachable");
        }
    }

    #[test]
    fn tables_with_equal_centroids_keep_their_own_graphs() {
        // Superfile and key ids no other test uses.
        let base = 0xF9_0000_0000u128;
        let column = FieldId(19);
        let keys = cell_keys(base, 0);
        let table = |n: u128| HashSet::from([Uuid::from_u128(base + n)]);
        assert_eq!(graph_of(column, table(1), &keys).3, GraphSource::Built);
        assert_eq!(graph_of(column, table(2), &keys).3, GraphSource::Built);
        let unchanged = GraphSource::Updated {
            removed: 0,
            added: 0,
        };
        assert_eq!(graph_of(column, table(1), &keys).3, unchanged);
        assert_eq!(graph_of(column, table(2), &keys).3, unchanged);
    }

    #[test]
    fn a_surviving_centroid_keeps_its_node_id() {
        // A superfile id range no other test uses.
        let base = 0xF2_0000_0000u128;
        let column = FieldId(8);
        let mut keys: Vec<FineNodeKey> = (0..20).flat_map(|c| cell_keys(base, c)).collect();
        keys.sort();
        let (_, _, first, _) = graph_over(column, &keys);
        let id_of = |order: &[Option<usize>], keys: &[FineNodeKey], key: FineNodeKey| {
            order
                .iter()
                .position(|i| i.is_some_and(|i| keys[i] == key))
                .expect("key has a node")
        };
        let mut next: Vec<FineNodeKey> = keys.iter().copied().filter(|k| k.1 != Some(5)).collect();
        next.extend(cell_keys(base + 1, 0));
        next.sort();
        let (_, _, second, source) = graph_over(column, &next);
        assert!(matches!(source, GraphSource::Updated { .. }));
        for key in next
            .iter()
            .filter(|k| k.0 == Uuid::from_u128(base))
            .step_by(13)
        {
            assert_eq!(
                id_of(&first, &keys, *key),
                id_of(&second, &next, *key),
                "{key:?} moved"
            );
        }
    }

    fn key(superfile: u128, cell: u32, pos: u32) -> FineNodeKey {
        (Uuid::from_u128(superfile), Some(cell), pos)
    }

    #[test]
    fn an_update_keeps_survivors_in_order_and_appends_new_keys_sorted() {
        let cached = vec![
            key(2, 0, 0),
            key(1, 0, 0),
            key(1, 0, 1),
            key(3, 0, 0),
            key(3, 0, 1),
        ];
        let mut keys = vec![
            key(1, 0, 0),
            key(1, 0, 1),
            key(2, 0, 0),
            key(3, 0, 0),
            key(3, 0, 1),
            key(4, 0, 0),
        ];
        keys.sort();
        let cached: Vec<Option<FineNodeKey>> = cached.into_iter().map(Some).collect();
        let (gone, order, added) = update_plan(&cached, 0, &keys).expect("small change");
        assert!(gone.is_empty());
        assert_eq!(added, 1);
        let node_keys: Vec<Option<FineNodeKey>> =
            order.iter().map(|i| i.map(|i| keys[i])).collect();
        assert_eq!(&node_keys[..5], &cached[..]);
        assert_eq!(node_keys[5], Some(key(4, 0, 0)));
    }

    #[test]
    fn a_graph_is_rebuilt_only_once_replaced_many_times_over() {
        let cached: Vec<Option<FineNodeKey>> = (0..10).map(|p| Some(key(1, 0, p))).collect();
        // Seven of ten survive and five are added.
        let next: Vec<FineNodeKey> = (0..7).chain(10..15).map(|p| key(1, 0, p)).collect();
        let (gone, order, added) = update_plan(&cached, 0, &next).expect("update");
        assert_eq!((gone, added), (vec![7, 8, 9], 5));
        assert_eq!(order[9], None, "a removed key's slot stays, as a hole");
        // The same change after earlier updates replaced the graph four times.
        assert!(update_plan(&cached, 45, &next).is_none());
    }

    #[test]
    fn holes_are_dropped_once_they_outnumber_live_nodes() {
        let base = 0xF3_0000_0000u128;
        let column = FieldId(9);
        let keys: Vec<FineNodeKey> = (0..20).flat_map(|c| cell_keys(base, c)).collect();
        graph_over(column, &keys);
        let fewer: Vec<FineNodeKey> = keys.iter().copied().filter(|k| k.1 < Some(8)).collect();
        let (graph, _, _, source) = graph_over(column, &fewer);
        assert!(matches!(source, GraphSource::Updated { .. }));
        assert!(
            graph.len() > 2 * graph.live_len(),
            "holes outnumber live nodes"
        );

        let (graph, _, order, source) = graph_over(column, &fewer);
        assert_eq!(
            source,
            GraphSource::Updated {
                removed: 0,
                added: 0
            }
        );
        assert_eq!(graph.len(), fewer.len(), "the holes are gone");
        assert!(order.iter().all(Option::is_some));
    }
}
