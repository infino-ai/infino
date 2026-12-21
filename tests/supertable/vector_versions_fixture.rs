// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A vector-only table written by releases from before the packed `_id`
//! sidecar, and what `optimize` makes of it.
//!
//! The fixture under `tests/fixtures/vector_versions_table` holds four
//! superfiles from `v0.5.3`, which wrote no sidecar, and four from `v0.8.3`,
//! which wrote the raw `i128` layout. None has an FTS index, so nothing
//! about a blob version marks them as behind; the sidecar does.

use std::{fs, path::Path, time::Duration};

use infino::{
    OptimizeOptions, OptimizeSteps, Supertable, VectorSearchOptions,
    arrow_array::{Array, Float32Array, Int64Array, RecordBatch},
    connect,
    superfile::format::{footer::read_kv_metadata, kv},
    test_helpers::copy_dir_recursive,
};
use tempfile::TempDir;

/// Directory of the fixture table, under the crate root.
const FIXTURE: &str = "tests/fixtures/vector_versions_table";
/// The fixture's table name.
const TABLE: &str = "vector_versions";
/// The fixture's vector column.
const COLUMN: &str = "emb";
/// Dimension of the fixture's vectors.
const DIM: usize = 16;
/// Superfiles each release wrote.
const SUPERFILES_PER_RELEASE: usize = 4;
/// Rows each query asks for.
const K: usize = 25;
/// Probes enough to visit every cell, so the answer is the exact top `K`
/// under each file's codec and does not depend on how cells were trained.
const EVERY_CELL: usize = 4_096;
/// Largest relative distance change a rebuild may make: re-summing the same
/// stored codes in another order moves the last float digit, no more.
const DISTANCE_TOLERANCE: f32 = 1e-6;
/// Rows used as queries, spread over both releases' files.
const QUERY_ROWS: [u64; 4] = [3, 517, 1_204, 1_999];

/// Row `i`'s vector, as the fixture's generator wrote it.
fn vector(i: u64) -> Vec<f32> {
    let mut s = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2_000) as f32 / 1_000.0 - 1.0
        })
        .collect()
}

/// A copy of the fixture in a temp dir, opened.
fn open_fixture() -> (TempDir, Supertable) {
    let dir = TempDir::new().expect("tempdir");
    copy_dir_recursive(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE),
        dir.path(),
    );
    let table = connect(dir.path().to_str().expect("utf-8 path"))
        .expect("connect")
        .open_table(TABLE)
        .expect("open table");
    (dir, table)
}

/// The sidecar layout each of the table's data files records: `None` for
/// no sidecar, `Some("")` for the raw layout, else the layout's name.
fn sidecar_layouts(root: &Path) -> Vec<Option<String>> {
    let table_dir = fs::read_dir(root)
        .expect("read root")
        .map(|e| e.expect("entry").path())
        .find(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(TABLE))
        })
        .expect("table directory");
    let mut layouts: Vec<Option<String>> = fs::read_dir(table_dir.join("data"))
        .expect("read data")
        .map(|e| {
            let bytes = fs::read(e.expect("entry").path()).expect("read superfile");
            let kvs = read_kv_metadata(&bytes).expect("footer");
            kvs.get(kv::IDS_OFFSET)
                .map(|_| kvs.get(kv::IDS_LAYOUT).cloned().unwrap_or_default())
        })
        .collect();
    layouts.sort_unstable();
    layouts
}

/// Each query row's top `K` as `(n, score)`, in rank order.
fn answers(table: &Supertable) -> Vec<Vec<(i64, f32)>> {
    QUERY_ROWS
        .iter()
        .map(|&q| {
            let batches = table
                .vector_search_with_options(
                    COLUMN,
                    &vector(q),
                    K,
                    VectorSearchOptions::new().with_nprobe(EVERY_CELL),
                    None,
                    Some(&["n", "score"]),
                )
                .expect("vector search");
            batches.iter().flat_map(rows).collect()
        })
        .collect()
}

fn rows(batch: &RecordBatch) -> Vec<(i64, f32)> {
    let n = batch
        .column_by_name("n")
        .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
        .expect("n column");
    let score = batch
        .column_by_name("score")
        .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
        .expect("score column");
    (0..batch.num_rows())
        .map(|i| (n.value(i), score.value(i)))
        .collect()
}

/// Optimize with defaults, then drop the files it replaced.
///
/// The hidden-index drain refuses a table that mixes rerank codecs, as this
/// one does, so it is left out; every other step runs.
fn optimize(table: &Supertable) {
    let mut steps = OptimizeSteps::default();
    steps.drain_hidden_cells = false;
    table
        .optimize(&OptimizeOptions::default().with_steps(steps))
        .expect("optimize");
    table.gc(Duration::ZERO).expect("gc");
}

#[test]
fn the_fixture_holds_no_packed_sidecar() {
    let (dir, table) = open_fixture();
    let mut expected = vec![None; SUPERFILES_PER_RELEASE];
    expected.extend(vec![Some(String::new()); SUPERFILES_PER_RELEASE]);
    assert_eq!(sidecar_layouts(dir.path()), expected);
    let first = &answers(&table)[0];
    assert_eq!(first.len(), K);
    assert_eq!(first[0].0, QUERY_ROWS[0] as i64, "a row finds itself");
}

#[test]
fn a_default_optimize_packs_every_sidecar() {
    let (dir, table) = open_fixture();
    let status = |t: &Supertable| {
        t.optimize_status(&OptimizeOptions::default())
            .expect("status")
    };
    assert_eq!(status(&table).needing_upgrade, 2 * SUPERFILES_PER_RELEASE);
    optimize(&table);
    assert!(status(&table).is_current(), "{:?}", status(&table));
    let expected = vec![Some(kv::IDS_LAYOUT_PACKED.to_string()); 2 * SUPERFILES_PER_RELEASE];
    assert_eq!(sidecar_layouts(dir.path()), expected);
}

#[test]
fn an_optimized_vector_table_answers_as_before() {
    let (_dir, table) = open_fixture();
    let before = answers(&table);
    optimize(&table);
    let after = answers(&table);
    for (got, want) in after.iter().zip(&before) {
        let ids = |a: &[(i64, f32)]| a.iter().map(|(n, _)| *n).collect::<Vec<_>>();
        assert_eq!(ids(got), ids(want), "the ranking changed");
        for ((_, g), (_, w)) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= DISTANCE_TOLERANCE * w.abs().max(1.0),
                "distance moved from {w} to {g}"
            );
        }
    }
}

#[test]
fn a_second_optimize_rewrites_nothing() {
    let (dir, table) = open_fixture();
    optimize(&table);
    let after_first = sidecar_layouts(dir.path());
    let files = |root: &Path| -> Vec<String> {
        let mut names: Vec<String> = walk(root);
        names.sort_unstable();
        names
    };
    let before_second = files(dir.path());
    optimize(&table);
    assert_eq!(
        files(dir.path()),
        before_second,
        "a current table is left alone"
    );
    assert_eq!(sidecar_layouts(dir.path()), after_first);
}

/// Every superfile path under `root`, relative to it.
fn walk(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                out.push(
                    path.strip_prefix(root)
                        .expect("under root")
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    out
}
