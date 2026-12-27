// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! `ORDER BY ... LIMIT n` returns the first `n` rows of the same statement
//! without the limit, over float columns that hold both zeros: one key or
//! several, up or down, nulls first or last, with and without a `WHERE`, on
//! tables of one file and of many, one of them all `-0.0` and one all `0.0`.

use std::sync::Arc;

use infino::{
    Connection, IndexSpec,
    arrow_array::{
        ArrayRef, Float32Array, Float64Array, Int64Array, LargeStringArray, RecordBatch,
    },
    arrow_schema::{DataType, Field, Schema},
    connect, set_decoded_column_cache_bytes,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use tempfile::TempDir;

/// Rows of each file of the tables.
const FILES: [&[usize]; 4] = [
    &[400],
    &[300, 50, 50],
    &[60, 9000, 40, 40, 40, 40, 700],
    &[60, 60, 200, 60, 60],
];
/// The table whose floats are not negative, but for one file of `-0.0`.
const POSITIVE: usize = 3;
/// Statements checked on each table.
const STATEMENTS: usize = 200;
/// The numbers the float columns draw from, zeros most often.
const FLOATS: [f64; 9] = [0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 1.5, -1.5, f64::NAN];
/// Bytes of the text column, which a top-k skips decoding.
const TEXT_BYTES: usize = 200;

fn table(conn: &Connection, at: usize, random: &mut StdRng) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d", DataType::Float64, true),
        Field::new("s", DataType::Float32, true),
        Field::new("i", DataType::Int64, true),
        Field::new("t", DataType::LargeUtf8, false),
    ]));
    let table = conn
        .create_table(&format!("t{at}"), Arc::clone(&schema), IndexSpec::new())
        .expect("create");
    let mut id = 0;
    for (file, &rows) in FILES[at].iter().enumerate() {
        let mut float = || match file {
            2 => Some(0.0),
            3 => Some(-0.0),
            _ => (random.random_range(0..6) > 0).then(|| {
                let float = FLOATS[random.random_range(0..FLOATS.len())];
                if at == POSITIVE { float.abs() } else { float }
            }),
        };
        let doubles: Vec<Option<f64>> = (0..rows).map(|_| float()).collect();
        let singles: Vec<Option<f32>> = (0..rows).map(|_| float().map(|v| v as f32)).collect();
        // Later files hold smaller ids, which come first among ties.
        let ids: Vec<i64> = (id..id + rows as i64).map(|id| -id).collect();
        id += rows as i64;
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(ids.clone())),
            Arc::new(Float64Array::from(doubles)),
            Arc::new(Float32Array::from(singles)),
            Arc::new(Int64Array::from_iter(ids.iter().map(|_| {
                (random.random_range(0..5) > 0).then(|| random.random_range(0..4))
            }))),
            Arc::new(LargeStringArray::from_iter_values(
                ids.iter().map(|id| format!("{:0>TEXT_BYTES$}", -id)),
            )),
        ];
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
        table.append(&batch, None).expect("append");
    }
}

/// A random order that leaves no tie: up to three keys, then the id.
fn order(random: &mut StdRng) -> String {
    let mut keys = vec!["d", "s", "i", "d * 2", "abs(d)", "-s"];
    let mut order: Vec<String> = Vec::new();
    for _ in 0..random.random_range(1..=3) {
        let key = keys.swap_remove(random.random_range(0..keys.len()));
        let direction = ["ASC", "DESC"][random.random_range(0..2)];
        let nulls = ["FIRST", "LAST"][random.random_range(0..2)];
        order.push(format!("{key} {direction} NULLS {nulls}"));
    }
    order.push("id".to_string());
    order.join(", ")
}

fn ids(conn: &Connection, sql: &str) -> Vec<i64> {
    let rows = conn.query_sql(sql).expect(sql);
    rows.iter()
        .flat_map(|batch| {
            let ids = batch.column_by_name("id").expect("id").as_any();
            let ids = ids.downcast_ref::<Int64Array>().expect("int64");
            ids.values().to_vec()
        })
        .collect()
}

/// Checks random limited orders in a process that keeps `kept_bytes` of
/// decoded columns.
pub fn a_limit_keeps_the_first_rows(kept_bytes: u64) {
    assert!(
        set_decoded_column_cache_bytes(kept_bytes),
        "the cache is built"
    );
    let dir = TempDir::new().expect("tempdir");
    let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
    let mut random = StdRng::seed_from_u64(7);
    for at in 0..FILES.len() {
        table(&conn, at, &mut random);
    }
    // Each file holds one zero, so its statistics alone show no other.
    for (name, zeros) in [("low_first", [-0.0, 0.0]), ("low_last", [0.0, -0.0])] {
        let schema = Schema::new(vec![
            Field::new("d", DataType::Float64, false),
            Field::new("id", DataType::Int64, false),
        ]);
        let zero_table = conn
            .create_table(name, Arc::new(schema.clone()), IndexSpec::new())
            .expect("create");
        for zero in zeros {
            let id = i64::from(f64::is_sign_negative(zero));
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Float64Array::from(vec![zero; 3])),
                Arc::new(Int64Array::from(vec![id; 3])),
            ];
            let rows = RecordBatch::try_new(Arc::new(schema.clone()), columns).expect("rows");
            zero_table.append(&rows, None).expect("append");
        }
        for (order, first) in [("ASC", 1), ("DESC", 0)] {
            let sql = format!("SELECT id FROM {name} ORDER BY d {order}, id LIMIT 2");
            assert_eq!(ids(&conn, &sql), [first; 2], "{sql}");
        }
    }
    let mut wrong = Vec::new();
    for at in 0..FILES.len() {
        for _ in 0..STATEMENTS {
            let order = order(&mut random);
            let filter = ["", " WHERE i > 0", " WHERE d <= 0", " WHERE t LIKE '%7%'"]
                [random.random_range(0..4)];
            let columns = ["id", "id, t", "id, d, s, i, t"][random.random_range(0..3)];
            let limit = random.random_range(1..60);
            let swapped = format!("(SELECT id, d AS s, s AS d, i, t FROM t{at}) swapped");
            let source = &[format!("t{at}"), swapped][random.random_range(0..2)];
            let sql = format!("SELECT {columns} FROM {source}{filter} ORDER BY {order}");
            let mut want = ids(&conn, &sql);
            want.truncate(limit);
            let sql = format!("{sql} LIMIT {limit}");
            if ids(&conn, &sql) != want {
                wrong.push(sql);
            }
        }
    }
    let all = FILES.len() * STATEMENTS;
    assert!(
        wrong.is_empty(),
        "{} of {all} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
