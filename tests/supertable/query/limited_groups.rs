// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A `GROUP BY ... LIMIT k` with no `ORDER BY` returns `k` groups (fewer when
//! there are fewer), each with the aggregate a full `GROUP BY` gives it:
//! over keys that recur in other files, null keys, a `WHERE`, an `OFFSET`,
//! and a projection that reorders the output. Over keys estimated to form
//! many groups, with no `WHERE` and a limit of a small share of them, it is
//! planned over the rows of the first keys found; over few groups, under a
//! `WHERE` (which may leave far fewer groups than the table holds), with a
//! limit near the groups' number, under an `ORDER BY`, a `HAVING` or a key
//! computed from a column, it is planned as written, and a count the
//! manifest's statistics answer stays so answered.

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
const FILES: i64 = 4;

/// Rows in each superfile.
const ROWS: i64 = 40_000;

/// `a` cycles through this many values, a null among them: more than the
/// rule's threshold of groups, each value in two files, so a group's first
/// rows are not its only ones.
const A_VALUES: i64 = 80_000;

/// `b` cycles through this many values: too few groups for the rule.
const B_VALUES: i64 = 5;

/// Every row whose `a` value is this is null.
const NULL_A: i64 = 3;

/// Rows whose `v` is below this, with the null `a` rows, give the null-key
/// statement its few groups, fewer than its limit.
const FEW_V: i64 = 10;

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
    // how many groups the limit allows, whether it reads the first keys'
    // rows)
    let nulls = format!("SELECT COUNT(*) AS n, a FROM t WHERE a IS NULL OR v < {FEW_V} GROUP BY a");
    let cases: [(&str, &str, Vec<usize>, usize, bool); 8] = [
        (
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b LIMIT 10",
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b",
            vec![0, 1],
            10,
            true,
        ),
        (
            "SELECT a, SUM(v) AS s, MIN(v) AS lo, MAX(v) AS hi FROM t GROUP BY a LIMIT 8",
            "SELECT a, SUM(v) AS s, MIN(v) AS lo, MAX(v) AS hi FROM t GROUP BY a",
            vec![0],
            8,
            true,
        ),
        (
            "SELECT a, COUNT(*) AS n FROM t WHERE v % 3 = 0 GROUP BY a LIMIT 6",
            "SELECT a, COUNT(*) AS n FROM t WHERE v % 3 = 0 GROUP BY a",
            vec![0],
            6,
            false,
        ),
        (
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b LIMIT 5 OFFSET 3",
            "SELECT a, b, COUNT(*) AS n FROM t GROUP BY a, b",
            vec![0, 1],
            5,
            true,
        ),
        // The null key's group among the few the `WHERE` keeps, all of
        // them under the limit.
        (&format!("{nulls} LIMIT 50"), &nulls, vec![1], 50, false),
        // A limit near the groups' number: most groups are kept anyway.
        (
            "SELECT a, COUNT(*) AS n FROM t GROUP BY a LIMIT 20000",
            "SELECT a, COUNT(*) AS n FROM t GROUP BY a",
            vec![0],
            20_000,
            false,
        ),
        // Few groups: the first keys would not stop the input.
        (
            "SELECT b, COUNT(*) AS n FROM t WHERE v % 2 = 0 GROUP BY b LIMIT 3",
            "SELECT b, COUNT(*) AS n FROM t WHERE v % 2 = 0 GROUP BY b",
            vec![0],
            3,
            false,
        ),
        // Answered from the manifest's value counts, which the rule leaves
        // as they are.
        (
            "SELECT COUNT(*) AS n, b FROM t GROUP BY b LIMIT 3",
            "SELECT COUNT(*) AS n, b FROM t GROUP BY b",
            vec![1],
            3,
            false,
        ),
    ];
    for (limited, full, keys, k, first_keys) in cases {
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
        assert_eq!(plan.contains("LeftSemi"), first_keys, "{limited}: {plan}");
    }
    // The rows below `FEW_V` hold `a` 0 to `FEW_V - 1`, `NULL_A` read as
    // null: `FEW_V` groups, the null one among them.
    let got = rows_by_key(&conn.query_sql(&nulls).expect("nulls"), &[1]);
    assert_eq!(got.len() as i64, FEW_V, "{nulls}");
    assert!(got.keys().any(|key| key[0].is_empty()), "a null key");

    // Planned as written: a volatile `WHERE`, which reads different rows
    // each time; an order, which asks for particular groups; a `HAVING`,
    // which keeps groups only their whole aggregate tells; and a key
    // computed from a column.
    for statement in [
        "SELECT a, COUNT(*) AS n FROM t WHERE random() < 2.0 GROUP BY a LIMIT 4",
        "SELECT a, COUNT(*) AS n FROM t GROUP BY a ORDER BY a LIMIT 4",
        "SELECT a, COUNT(*) AS n FROM t GROUP BY a HAVING COUNT(*) > 1 LIMIT 4",
        "SELECT a + 1 AS a1, COUNT(*) AS n FROM t GROUP BY a + 1 LIMIT 4",
    ] {
        let plan = explain_text(&conn, "EXPLAIN", statement);
        assert!(!plan.contains("LeftSemi"), "{statement}: {plan}");
        let got = conn.query_sql(statement).expect("as written");
        assert_eq!(
            got.iter().map(|b| b.num_rows()).sum::<usize>(),
            4,
            "{statement}"
        );
    }
}
