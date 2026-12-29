// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Writes a fine-centroid graph in its stored form (see
//! [`fine_graph_store`](super::fine_graph_store)).
//!
//! The process keeps the last graph it wrote for a table. The next one is
//! written as a step from it. With none kept, or when a fresh base is due, a
//! base is written.

use std::{
    collections::HashSet,
    sync::{LazyLock, Mutex, MutexGuard, PoisonError},
};

use tokio::task::spawn_blocking;
use tracing::warn;
use uuid::Uuid;

use crate::{
    storage::StorageProvider,
    superfile::vector::hnsw::Hnsw,
    supertable::{
        manifest::list::RoutingRef,
        query::{
            fine_graph_cache::{GraphRole, MAX_CACHED_GRAPHS},
            fine_graph_store::{GraphBase, GraphHead, GraphStep, KeyedGraph},
        },
        schema::FieldId,
        slow_vector_state::write_resident_index_blob,
    },
};

/// The last graph written for one table column.
struct Written {
    head: GraphHead,
    reference: RoutingRef,
    graph: KeyedGraph,
    /// The table's superfiles at that write.
    superfiles: HashSet<Uuid>,
}

static WRITTEN: LazyLock<Mutex<Vec<Written>>> = LazyLock::new(|| Mutex::new(Vec::new()));

fn lock_written() -> MutexGuard<'static, Vec<Written>> {
    WRITTEN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether `next` is `last` with some nodes removed and some added after it.
fn continues(last: &KeyedGraph, next: &KeyedGraph) -> bool {
    next.keys.len() >= last.keys.len()
        && last
            .keys
            .iter()
            .zip(&next.keys)
            .all(|(before, after)| after.is_none() || after == before)
}

/// Forget the graph whose head is `reference`, so the next write of it stores
/// its base and head again. For a publish a sweep refused: an object it named,
/// which this record says is stored, may be gone.
pub(crate) fn forget(reference: &RoutingRef) {
    lock_written().retain(|w| w.reference != *reference);
}

/// Whether `reference` is the head of a graph this process wrote.
pub(crate) fn wrote(reference: &RoutingRef) -> bool {
    lock_written().iter().any(|w| w.reference == *reference)
}

/// Write `graph` and return the ref of its head. `superfiles` are the table's:
/// the last graph written is this table's only if it shares one, since two
/// tables can hold equal graphs in different storage. `None` if it could not be
/// written in this form; the caller then writes the graph whole.
pub(crate) async fn write(
    storage: &dyn StorageProvider,
    role: GraphRole,
    column: FieldId,
    dim: u32,
    superfiles: HashSet<Uuid>,
    graph: KeyedGraph,
) -> Option<RoutingRef> {
    let last = {
        let mut written = lock_written();
        written
            .iter()
            .position(|w| {
                w.head.role == role
                    && w.head.column == column
                    && !w.superfiles.is_disjoint(&superfiles)
                    && continues(&w.graph, &graph)
            })
            .map(|at| written.remove(at))
    };
    if last
        .as_ref()
        .is_some_and(|last| last.head.describes(&graph))
    {
        let last = last?;
        let reference = last.reference.clone();
        lock_written().push(Written { superfiles, ..last });
        return Some(reference);
    }
    let (graph, object) = spawn_blocking(move || {
        let object = match last.filter(|last| !last.head.fold_due()) {
            Some(last) => GraphStep::between(&last.graph, &graph)
                .ok()
                .map(|step| (step.to_bytes(), Object::Step(last.head, step))),
            None => GraphBase::new(graph.keys.clone(), Hnsw::clone(&graph.graph))
                .ok()
                .map(|base| (base.to_bytes(), Object::Base(base))),
        };
        (graph, object)
    })
    .await
    .ok()?;
    let (bytes, object) = object?;
    let len = bytes.len() as u64;
    let stored = put(storage, bytes).await?;
    let head = match object {
        Object::Step(head, step) => head.with_step(stored.content_hash, len, &step),
        Object::Base(base) => {
            GraphHead::of_base(role, column, dim, stored.content_hash, len, &base)
        }
    };
    let reference = put(storage, head.to_bytes()).await?;
    let mut written = lock_written();
    written.push(Written {
        head,
        reference: reference.clone(),
        graph,
        superfiles,
    });
    if written.len() > MAX_CACHED_GRAPHS {
        written.remove(0);
    }
    Some(reference)
}

enum Object {
    Step(GraphHead, GraphStep),
    Base(GraphBase),
}

async fn put(storage: &dyn StorageProvider, bytes: Vec<u8>) -> Option<RoutingRef> {
    write_resident_index_blob(storage, bytes)
        .await
        .map_err(|error| warn!(%error, "fine-centroid graph: write failed"))
        .ok()
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::{
        storage::LocalFsStorageProvider,
        superfile::vector::hnsw::{HnswParams, Sq16Scorer},
        supertable::{
            query::fine_graph_cache::FineNodeKey,
            slow_vector_state::{fetch_resident_index_blob, storage_path},
        },
    };

    const DIM: usize = 8;
    const NODES: usize = 60;
    const ADDED: usize = 4;

    fn vectors(count: usize) -> Vec<Vec<f32>> {
        (0..count)
            .map(|i| {
                let mut v = vec![0.0; DIM];
                v[i % DIM] = 1.0;
                v[(i / DIM) % DIM] += 0.5;
                v
            })
            .collect()
    }

    /// Keys of a table no other test writes.
    fn key(table: u128, i: usize) -> FineNodeKey {
        (Uuid::from_u128(table), None, i as u32)
    }

    fn first(table: u128) -> KeyedGraph {
        let scorer = Sq16Scorer::from_unit_vectors(&vectors(NODES), DIM);
        KeyedGraph::new(
            (0..NODES).map(|i| Some(key(table, i))).collect(),
            Hnsw::build_serial(&scorer, HnswParams::default()),
        )
    }

    /// `graph` with node 3 removed and `ADDED` nodes after the last.
    fn next(table: u128, graph: &KeyedGraph) -> KeyedGraph {
        let slots = graph.keys.len();
        let before = Sq16Scorer::from_unit_vectors(&vectors(slots), DIM);
        let after = Sq16Scorer::from_unit_vectors(&vectors(slots + ADDED), DIM);
        let mut keys = graph.keys.clone();
        keys[3] = None;
        keys.extend((slots..slots + ADDED).map(|i| Some(key(table, i))));
        KeyedGraph::new(
            keys,
            Hnsw::clone(&graph.graph)
                .unlink_nodes(&[3], &before)
                .extend_serial(&after, HnswParams::default()),
        )
    }

    /// The superfiles of a test table: the first part of its keys.
    fn files_of(graph: &KeyedGraph) -> HashSet<Uuid> {
        graph.keys.iter().flatten().map(|key| key.0).collect()
    }

    async fn head(storage: &dyn StorageProvider, graph: KeyedGraph) -> Option<GraphHead> {
        let files = files_of(&graph);
        let reference = write(
            storage,
            GraphRole::Router,
            FieldId(1),
            DIM as u32,
            files,
            graph,
        )
        .await?;
        let (bytes, _) = fetch_resident_index_blob(storage, &reference)
            .await
            .expect("fetch");
        GraphHead::from_bytes(&bytes)
    }

    #[tokio::test]
    async fn a_later_graph_is_written_as_a_step() {
        let table = 0xA1_0000;
        let dir = TempDir::new().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("storage");
        let one = first(table);
        let two = next(table, &one);

        let base = head(&storage, one.clone()).await.expect("base");
        assert!(base.steps.is_empty());
        assert!(base.describes(&one));

        let stepped = head(&storage, two.clone()).await.expect("step");
        assert_eq!(stepped.base, base.base);
        assert_eq!(stepped.steps.len(), 1);
        assert!(stepped.describes(&two));

        let again = head(&storage, two).await.expect("unchanged");
        assert_eq!(again, stepped);
    }

    #[tokio::test]
    async fn a_forgotten_graph_is_written_again_whole() {
        let table = 0xA3_0000;
        let dir = TempDir::new().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("storage");
        let graph = first(table);
        let reference = write(
            &storage,
            GraphRole::Router,
            FieldId(1),
            DIM as u32,
            files_of(&graph),
            graph.clone(),
        )
        .await
        .expect("first write");
        storage
            .delete(&reference.uri)
            .await
            .expect("sweep the head");

        forget(&reference);
        let again = write(
            &storage,
            GraphRole::Router,
            FieldId(1),
            DIM as u32,
            files_of(&graph),
            graph,
        )
        .await
        .expect("second write");

        assert_eq!(again, reference, "the same graph has the same head");
        fetch_resident_index_blob(&storage, &again)
            .await
            .expect("the head is stored again");
    }

    #[tokio::test]
    async fn a_graph_with_holes_and_nothing_kept_is_written_as_a_base() {
        let table = 0xA2_0000;
        let dir = TempDir::new().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("storage");
        let graph = next(table, &first(table));
        let base = head(&storage, graph.clone()).await.expect("base");
        assert!(base.steps.is_empty());
        assert!(base.describes(&graph));
    }

    /// Two tables in different storage with equal graphs each store their own.
    #[tokio::test]
    async fn an_equal_graph_of_another_table_is_written_to_its_own_storage() {
        let graph = first(0xA4_0000);
        for file in 0..2u128 {
            let dir = TempDir::new().expect("tempdir");
            let storage = LocalFsStorageProvider::new(dir.path()).expect("storage");
            let files = HashSet::from([Uuid::from_u128(0xA5_0000 + file)]);
            let reference = write(
                &storage,
                GraphRole::Router,
                FieldId(1),
                DIM as u32,
                files,
                graph.clone(),
            )
            .await
            .expect("write");
            let (bytes, _) = fetch_resident_index_blob(&storage, &reference)
                .await
                .expect("the head is in this table's storage");
            let head = GraphHead::from_bytes(&bytes).expect("a head");
            storage
                .head(&storage_path(&head.base.0))
                .await
                .expect("the base is in this table's storage");
        }
    }
}
