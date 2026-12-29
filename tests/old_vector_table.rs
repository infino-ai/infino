// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Vector tables written by release 1.4.1 keep working: each fixture is opened,
//! searched, appended to, deleted from, optimized and reopened by this engine,
//! and has to give the nearest rows at every step.
//!
//! Each case runs in a child process, because the configuration is read once
//! per process.

#![deny(clippy::unwrap_used)]

use std::{
    cmp::Ordering,
    collections::BTreeSet,
    env, fs,
    ops::Range,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

use datafusion::prelude::{col, lit};
use infino::{
    Bm25SearchOptions, Connection, OptimizeOptions, Supertable,
    arrow_array::{
        Array, FixedSizeListArray, Float32Array, Int64Array, LargeStringArray, RecordBatch,
    },
    arrow_schema::{DataType, Field, Schema},
    connect,
};
use tempfile::TempDir;

/// Width of the fixtures' vectors.
const DIM: usize = 16;
/// Rows the fixtures hold, and the rows of each append.
const FIXTURE_ROWS: i64 = 600;
const APPENDED_ROWS: i64 = 150;
/// Groups the vectors fall into, and how far a row strays from its group.
const GROUPS: i64 = 24;
const SPREAD: f32 = 0.6;
/// Rows below this id are deleted.
const DELETED_BELOW: i64 = 40;
/// Queries per check and neighbours per query.
const QUERIES: i64 = 50;
const K: usize = 10;
/// Lowest accepted recall. With the default settings 1.4.1 itself finds 0.854
/// on its table, which is too small for them; through the graph it finds all.
const MIN_RECALL_DEFAULT: f64 = 0.85;
const MIN_RECALL_GRAPH: f64 = 0.99;
/// Optimize runs after the append: the first places the new rows, the others
/// merge.
const OPTIMIZES: usize = 3;
/// A manifest names its saved centroid graph under this key.
const SAVED_GRAPH_KEY: &str = "slow_vector_state_centroid_graph_uri";

const ENV_TABLE: &str = "INFINO_TEST_OLD_VECTOR_TABLE";
const ENV_MIN_RECALL: &str = "INFINO_TEST_OLD_VECTOR_TABLE_MIN_RECALL";
const CHILD: &str = "child_uses_the_old_table";

/// A config file written for 1.4.1, with both settings that no longer exist.
const GRAPH_CONFIG: &str = "vector:
  ivf_router: centroid_graph
  compaction_target_mb: 2048
  compaction_min_superfiles_for_merge: 2
";

/// A number in `-0.5..0.5` that depends only on `seed` and `at`.
fn noise(seed: i64, at: usize) -> f32 {
    let mut x = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((at as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x = (x ^ (x >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

/// The unit vector of row `id`, the same as in the fixtures.
fn vector(id: i64) -> Vec<f32> {
    let group = id % GROUPS;
    let v: Vec<f32> = (0..DIM)
        .map(|at| noise(-1 - group, at) + SPREAD * noise(id, at))
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

fn batch(from: i64, rows: i64) -> RecordBatch {
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("title", DataType::LargeUtf8, false),
        Field::new(
            "emb",
            DataType::FixedSizeList(Arc::clone(&item), DIM as i32),
            false,
        ),
    ]));
    let ids = from..from + rows;
    let values: Vec<f32> = ids.clone().flat_map(vector).collect();
    let emb = FixedSizeListArray::new(item, DIM as i32, Arc::new(Float32Array::from(values)), None);
    let titles: Vec<String> = ids.clone().map(|id| format!("row{id}")).collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(ids)),
            Arc::new(LargeStringArray::from(titles)),
            Arc::new(emb),
        ],
    )
    .expect("batch")
}

fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            let column = b.column_by_name("id").expect("id column");
            let column = column.as_any().downcast_ref::<Int64Array>().expect("ids");
            column.values().to_vec()
        })
        .collect()
}

/// The table holds exactly the rows `live`, and its searches find them.
fn check(conn: &Connection, table: &Supertable, live: Range<i64>, when: &str) {
    let min_recall: f64 = env::var(ENV_MIN_RECALL)
        .expect(ENV_MIN_RECALL)
        .parse()
        .expect("a recall");
    let stored = ids(&conn.query_sql("SELECT id FROM t ORDER BY id").expect("sql"));
    assert_eq!(stored, live.clone().collect::<Vec<_>>(), "rows {when}");

    let mut found = 0;
    for query in 0..QUERIES {
        let q = vector(-1000 - query);
        let mut nearest: Vec<(f32, i64)> = live
            .clone()
            .map(|id| (vector(id).iter().zip(&q).map(|(a, b)| a * b).sum(), id))
            .collect();
        nearest.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let nearest: BTreeSet<i64> = nearest[..K].iter().map(|n| n.1).collect();
        let hits = table
            .vector_search("emb", &q, K, None, Some(&["id", "score"]))
            .unwrap_or_else(|e| panic!("vector search {when}: {e}"));
        let hits = ids(&hits);
        let distinct: BTreeSet<i64> = hits.iter().copied().collect();
        assert_eq!(hits.len(), K, "hits {when}");
        assert_eq!(distinct.len(), K, "a row came back twice {when}");
        found += distinct.intersection(&nearest).count();
    }
    let recall = found as f64 / (QUERIES as usize * K) as f64;
    eprintln!("{when}: recall {recall:.3}");
    assert!(recall >= min_recall, "recall {recall} {when}");

    let last = live.end - 1;
    let hits = table
        .bm25_search(
            "title",
            &format!("row{last}"),
            K,
            Bm25SearchOptions::new(),
            Some(&["id"]),
        )
        .unwrap_or_else(|e| panic!("text search {when}: {e}"));
    assert_eq!(ids(&hits), [last], "text search {when}");
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("create dir");
    for entry in fs::read_dir(from).expect("read dir") {
        let entry = entry.expect("dir entry");
        let target = to.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).expect("copy file");
        }
    }
}

/// Whether some manifest under `dir` names a saved centroid graph.
fn names_a_saved_graph(dir: &Path) -> bool {
    fs::read_dir(dir).expect("read dir").any(|entry| {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            names_a_saved_graph(&path)
        } else {
            path.extension().is_some_and(|e| e == "json")
                && fs::read_to_string(&path)
                    .expect("read manifest")
                    .contains(SAVED_GRAPH_KEY)
        }
    })
}

/// Use a copy of `fixture` in a child process whose config file is `config`.
/// `saved_graph` is whether 1.4.1 saved a centroid graph with it.
fn use_old_table(fixture: &str, saved_graph: bool, config: &str) {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    assert_eq!(names_a_saved_graph(&fixture), saved_graph, "saved graph");
    let data = TempDir::new().expect("data dir");
    copy_dir(&fixture, data.path());
    let home = TempDir::new().expect("config dir");
    fs::create_dir_all(home.path().join("infino")).expect("config dir");
    fs::write(home.path().join("infino/config.yaml"), config).expect("config file");

    let min_recall = if saved_graph {
        MIN_RECALL_GRAPH
    } else {
        MIN_RECALL_DEFAULT
    };
    let output = Command::new(env::current_exe().expect("current_exe"))
        .args(["--exact", "--test-threads=1", "--nocapture", CHILD])
        .env(ENV_TABLE, data.path())
        .env(ENV_MIN_RECALL, min_recall.to_string())
        .env("XDG_CONFIG_HOME", home.path())
        .current_dir(home.path())
        .output()
        .expect("spawn the child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    eprintln!("{stderr}");
    assert!(output.status.success(), "child failed: {}", output.status);
}

/// Does nothing unless a parent test started this process.
#[test]
fn child_uses_the_old_table() {
    let Ok(data) = env::var(ENV_TABLE) else {
        return;
    };
    let uri = format!("file://{data}");
    let conn = connect(&uri).expect("connect");
    let table = conn.open_table("t").expect("open the old table");
    check(&conn, &table, 0..FIXTURE_ROWS, "as written by 1.4.1");

    let end = FIXTURE_ROWS + APPENDED_ROWS;
    table
        .append(&batch(FIXTURE_ROWS, APPENDED_ROWS), None)
        .expect("append");
    check(&conn, &table, 0..end, "after an append");

    for run in 1..=OPTIMIZES {
        table
            .optimize(&OptimizeOptions::default())
            .expect("optimize");
        check(&conn, &table, 0..end, &format!("after optimize {run}"));
    }

    table
        .delete(col("id").lt(lit(DELETED_BELOW)))
        .expect("delete");
    check(&conn, &table, DELETED_BELOW..end, "after a delete");

    drop((table, conn));
    let conn = connect(&uri).expect("connect again");
    let table = conn.open_table("t").expect("reopen");
    check(&conn, &table, DELETED_BELOW..end, "after a reopen");
}

#[test]
fn an_old_table_works_with_the_default_settings() {
    use_old_table("v1_4_1_vector_table", false, "");
}

#[test]
fn an_old_table_works_through_the_centroid_graph() {
    use_old_table("v1_4_1_vector_table_graph", true, GRAPH_CONFIG);
}

/// The other form 1.4.1 saves its graph in: a base and the changes to it.
#[test]
fn an_old_table_whose_graph_is_stored_as_steps_works() {
    use_old_table("v1_4_1_vector_table_graph_steps", true, GRAPH_CONFIG);
}
