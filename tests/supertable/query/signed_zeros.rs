// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A comparison against a float zero keeps the rows SQL's comparison does,
//! where `-0.0 = 0.0`, though the table's own bounds order `-0.0` below
//! `0.0`: each superfile's minimum and maximum, the counts answered from
//! them, and a range index's keys. Each statement is checked against
//! DataFusion over the same rows held in memory, on a plain table and on
//! one with a range index, as written and after a merge; and `count_where`
//! and `delete` take the same rows.

use std::sync::Arc;

use arrow::util::pretty::pretty_format_batches;
use arrow_array::{Float64Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::{
    datasource::MemTable,
    prelude::{SessionContext, col, lit},
};
use infino::{CompactionSettings, Connection, IndexSpec, OptimizeOptions, connect};
use tempfile::TempDir;

/// Each superfile's prices: one holds only `-0.0`, one only `0.0`, and the
/// others mix a zero with other values on either side.
const FILES: [&[f64]; 5] = [
    &[-0.0, -0.0],
    &[0.0, 0.0],
    &[-0.0, 1.0],
    &[-2.0, -0.0],
    &[2.0, 3.0],
];

/// Rows whose price is a zero of either sign.
const ZEROS: u64 = 6;
/// Rows whose price is above zero.
const ABOVE_ZERO: u64 = 3;

/// Each filter checked, as SQL writes it.
const FILTERS: [&str; 14] = [
    "price = 0.0",
    "price = -0.0",
    "price >= 0.0",
    "price > -0.0",
    "price <= -0.0",
    "price < 0.0",
    "price <= 0.0",
    "price >= -0.0",
    "price > 0.0",
    "price < -0.0",
    "price IN (0.0)",
    "price BETWEEN 0.0 AND 0.5",
    "price BETWEEN -0.5 AND -0.0",
    "price <> 0.0",
];

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("price", DataType::Float64, true),
    ]))
}

/// One batch per file of [`FILES`], `seq` counting up across them.
fn batches() -> Vec<RecordBatch> {
    let mut first = 0i64;
    FILES
        .iter()
        .map(|prices| {
            let seqs: Vec<i64> = (first..first + prices.len() as i64).collect();
            first += prices.len() as i64;
            RecordBatch::try_new(
                schema(),
                vec![
                    Arc::new(Int64Array::from(seqs)),
                    Arc::new(Float64Array::from(prices.to_vec())),
                ],
            )
            .expect("batch")
        })
        .collect()
}

/// A plain table and a range-indexed one, each written one superfile per
/// file of [`FILES`].
fn create(db: &Connection) {
    for (name, spec) in [
        ("plain", IndexSpec::new()),
        ("ranged", IndexSpec::new().range("price")),
    ] {
        let table = db.create_table(name, schema(), spec).expect("create");
        for batch in batches() {
            table.append(&batch, None).expect("append");
        }
    }
}

fn formatted(batches: &[RecordBatch]) -> String {
    pretty_format_batches(batches).expect("format").to_string()
}

/// What DataFusion answers for `sql` over the rows in memory, as table `t`.
fn expected(sql: &str) -> String {
    let ctx = SessionContext::new();
    let table = MemTable::try_new(schema(), vec![batches()]).expect("memory table");
    ctx.register_table("t", Arc::new(table)).expect("register");
    let runtime = tokio::runtime::Runtime::new().expect("runtime");
    let batches = runtime.block_on(async {
        ctx.sql(sql)
            .await
            .expect("plan")
            .collect()
            .await
            .expect("collect")
    });
    formatted(&batches)
}

fn assert_answers_as_sql(db: &Connection, when: &str) {
    for filter in FILTERS {
        for statement in [
            "SELECT count(*) AS c FROM {t} WHERE {f}",
            "SELECT seq FROM {t} WHERE {f} ORDER BY seq",
        ] {
            let sql = statement.replace("{f}", filter);
            let want = expected(&sql.replace("{t}", "t"));
            for table in ["plain", "ranged"] {
                let got = db
                    .query_sql(&sql.replace("{t}", table))
                    .unwrap_or_else(|e| panic!("{sql} on {table}: {e}"));
                assert_eq!(formatted(&got), want, "{when}: {sql} on {table}");
            }
        }
    }
}

#[test]
fn a_float_zero_compares_as_both_zeros() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create(&db);
    assert_answers_as_sql(&db, "as written");
    for table in ["plain", "ranged"] {
        db.open_table(table)
            .expect("open")
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                target_superfile_size_mb: 1,
                min_fill_percent: 1,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
    }
    assert_answers_as_sql(&db, "after a merge");
}

#[test]
fn count_where_and_delete_take_both_zeros() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create(&db);
    for table in ["plain", "ranged"] {
        let handle = db.open_table(table).expect("open");
        assert_eq!(
            handle
                .count_where(&[col("price").eq(lit(0.0)), col("price").gt(lit(-0.0))])
                .expect("count"),
            [ZEROS, ABOVE_ZERO],
            "{table}"
        );
        let deleted = handle.delete(col("price").eq(lit(-0.0))).expect("delete");
        assert_eq!(deleted.matched() as u64, ZEROS, "{table}");
    }
}
