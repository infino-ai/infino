// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A `GROUP BY ... LIMIT k` with no `ORDER BY` returns `k` groups (fewer when
//! there are fewer), each with the aggregate a full `GROUP BY` gives it:
//! over keys that recur in every file, null keys, a `WHERE`, an `OFFSET`,
//! and a projection that reorders the output. It is planned over the rows of
//! the first keys found; under a volatile `WHERE`, which would not read the
//! same rows twice, it is planned as written.

use std::{collections::HashMap, sync::Arc};

use datafusion::arrow::util::display::array_value_to_string;
use infino::{
    IndexSpec,
    arrow_array::{Int64Array, RecordBatch, StringArray},
    arrow_schema::{DataType, Field, Schema},
    connect,
    test_helpers::plans::explain_text,
};
use tempfile::TempDir;

/// Superfiles, one append each.
const FILES: i64 = 12;

/// Rows in each superfile.
const ROWS: i64 = 400;

/// `a` cycles through this many values, a null among them, in every file:
/// each key recurs late, so a group's first rows are not its only ones.
const A_VALUES: i64 = 37;

/// `b` cycles through this many values.
const B_VALUES: i64 = 5;

/// Every row whose `a` value is this is null.
const NULL_A: i64 = 3;

/// The rows of one statement's result, each as its cells' text, keyed by
/// the cells of its key columns `keys`.
fn rows_by_key(batches: &[RecordBatch], keys: &[usize]) -> HashMap<Vec<String>, Vec<String>> {
    let mut out = HashMap::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = (0..batch.num_columns())
                .map(|c| array_value_to_string(batch.column(c), row).expect("cell"))
                .collect();
            let key = keys.iter().map(|&k| cells[k].clone()).collect();
            assert!(out.insert(key, cells).is_none(), "a group appears twice");
        }
    }
    out
}

#[test]
fn a_group_by_under_a_limit_returns_whole_groups() {
    let dir = TempDir::new().expect("tempdir");
    let conn = connect(format!("file://{}", dir.path().display())).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Utf8, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let t = conn
        .create_table("t", Arc::clone(&schema), IndexSpec::new())
        .expect("create t");
    for file in 0..FILES {
        let rows: Vec<i64> = (file * ROWS..(file + 1) * ROWS).collect();
        let a: Vec<Option<i64>> = rows
            .iter()
            .map(|r| Some(r % A_VALUES).filter(|a| *a != NULL_A))
            .collect();
        let b: Vec<String> = rows.iter().map(|r| format!("b{}", r % B_VALUES)).collect();
        t.append(
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(a)),
                    Arc::new(StringArray::from(b)),
                    Arc::new(Int64Array::from(rows)),
                ],
            )
            .expect("batch"),
            None,
        )
        .expect("append");
    }

    // (statement under a limit, the same with no limit, its key columns,
    // how many groups the limit allows)
    let cases = [
        (
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b LIMIT 10",
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b",
            vec![0, 1],
            10,
        ),
        (
            "SELECT a, SUM(v) AS s, MIN(v) AS lo, MAX(v) AS hi FROM t GROUP BY a LIMIT 8",
            "SELECT a, SUM(v) AS s, MIN(v) AS lo, MAX(v) AS hi FROM t GROUP BY a",
            vec![0],
            8,
        ),
        (
            "SELECT a, COUNT(*) AS n FROM t WHERE v % 3 = 0 GROUP BY a LIMIT 6",
            "SELECT a, COUNT(*) AS n FROM t WHERE v % 3 = 0 GROUP BY a",
            vec![0],
            6,
        ),
        (
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b LIMIT 5 OFFSET 3",
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b",
            vec![0, 1],
            5,
        ),
        (
            "SELECT COUNT(*) AS n, b FROM t GROUP BY b LIMIT 100",
            "SELECT COUNT(*) AS n, b FROM t GROUP BY b",
            vec![1],
            100,
        ),
    ];
    for (limited, full, keys, k) in cases {
        let whole = rows_by_key(&conn.query_sql(full).expect("full"), &keys);
        for run in ["first", "again"] {
            let got = rows_by_key(
                &conn
                    .query_sql(limited)
                    .unwrap_or_else(|e| panic!("{limited}: {e}")),
                &keys,
            );
            assert_eq!(got.len(), k.min(whole.len()), "{run}: {limited}");
            for (key, row) in &got {
                assert_eq!(whole.get(key), Some(row), "{run}: {limited}: {key:?}");
            }
        }
        let plan = explain_text(&conn, "EXPLAIN", limited);
        assert!(plan.contains("LeftSemi"), "{limited}: {plan}");
    }

    // A null key's group is whole too: it is among the groups of `a` alone.
    let all_a = "SELECT a, COUNT(*) AS n FROM t GROUP BY a LIMIT 1000";
    let got = rows_by_key(&conn.query_sql(all_a).expect("all of a"), &[0]);
    let whole = rows_by_key(
        &conn
            .query_sql("SELECT a, COUNT(*) AS n FROM t GROUP BY a")
            .expect("full a"),
        &[0],
    );
    assert_eq!(got, whole, "{all_a}");
    assert!(got.keys().any(|key| key[0].is_empty()), "a null key");

    // A volatile `WHERE` reads different rows each time: planned as written.
    let volatile = "SELECT a, COUNT(*) AS n FROM t WHERE random() < 2.0 GROUP BY a LIMIT 4";
    let plan = explain_text(&conn, "EXPLAIN", volatile);
    assert!(!plan.contains("LeftSemi"), "{plan}");
    let got = conn.query_sql(volatile).expect("volatile");
    assert_eq!(got.iter().map(|b| b.num_rows()).sum::<usize>(), 4);
}
