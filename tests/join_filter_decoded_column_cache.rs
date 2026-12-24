// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A hash join hands the scan of its probe side a filter built from its
//! build side's keys. Over kept decoded columns the scan drops the rows that
//! filter rules out before the join sees them, as the Parquet scan prunes
//! them a page at a time: a small build side whose keys spread over the
//! whole probe table skips no row group by its statistics, and without the
//! drop the join is probed with every row. The answer is the join's either
//! way. Its own binary, because the host configuration (and with it the
//! process's decoded-column cache) is read once per process.
#![deny(clippy::unwrap_used)]

use std::sync::Arc;

use infino::{
    Connection, IndexSpec,
    arrow_array::{Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
    test_helpers::plans::{count_of, decoded_columns_config, explain_text, printed_metric},
};
use tempfile::TempDir;

/// Rows in the probe table, `big`.
const BIG_ROWS: i64 = 400_000;

/// `small` holds every this many of `big`'s keys: a few hundred keys spread
/// over all of `big`'s row groups.
const SMALL_EVERY: i64 = 1_000;

/// Bytes of decoded columns the process keeps: room for both tables.
const KEPT_BYTES: u64 = 64 * 1024 * 1024;

/// How an analyzed plan names the scan of kept columns, and how it counts
/// the rows a scan dropped by a filter its parent handed down.
const CACHED_SCAN: &str = "CachedScanExec:";
const ROWS_DROPPED: &str = "rows_dropped";

/// The share of a count `EXPLAIN ANALYZE` may print below it: three
/// significant digits.
const PRINTED_SHARE: f64 = 0.99;

/// The join: `big`'s rows whose key `small` holds.
const JOIN: &str = "SELECT count(*) AS n FROM big JOIN small ON big.k = small.k";

/// A table `name` of one `Int64` column `k` holding `keys`, in one append.
fn table(conn: &Connection, name: &str, keys: Vec<i64>) {
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    conn.create_table(name, Arc::clone(&schema), IndexSpec::new())
        .unwrap_or_else(|e| panic!("create {name}: {e}"))
        .append(
            &RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(keys))]).expect("batch"),
            None,
        )
        .unwrap_or_else(|e| panic!("append {name}: {e}"));
}

#[test]
fn a_join_drops_the_probe_rows_its_build_side_rules_out() {
    let config = decoded_columns_config(KEPT_BYTES);
    // SAFETY: this is the only test in the binary and nothing else has
    // started yet, so no other thread reads the environment.
    unsafe { std::env::set_var("XDG_CONFIG_HOME", config.path()) };
    assert_eq!(
        infino::config::global().memory.decoded_column_cache_bytes,
        Some(KEPT_BYTES)
    );

    let root = TempDir::new().expect("tempdir");
    let conn = connect(format!("file://{}", root.path().display())).expect("connect");
    table(&conn, "big", (0..BIG_ROWS).collect());
    let small: Vec<i64> = (0..BIG_ROWS).step_by(SMALL_EVERY as usize).collect();
    let matches = small.len() as i64;
    table(&conn, "small", small);

    // The first run reads through the Parquet scan, the second keeps the
    // columns, and the later ones read them kept.
    for run in ["first", "keeping", "kept", "kept again"] {
        assert_eq!(count_of(&conn, JOIN), matches, "{run}");
    }
    let analyzed = explain_text(&conn, "EXPLAIN ANALYZE", JOIN);
    // The most any scan of kept columns dropped: the probe side's.
    let dropped = analyzed
        .lines()
        .filter(|line| line.contains(CACHED_SCAN))
        .map(|line| printed_metric(line, ROWS_DROPPED))
        .fold(0.0, f64::max);
    assert!(
        dropped >= ((BIG_ROWS - matches) as f64) * PRINTED_SHARE,
        "dropped {dropped} of {BIG_ROWS} rows: {analyzed}"
    );
}
