// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A ranking window over a union of tables whose filter makes one of its
//! partition columns a constant plans, and answers.

use std::sync::Arc;

use arrow::compute::concat_batches;
use infino::{
    Connection, FtsField, IndexSpec,
    arrow_array::{ArrayRef, Int64Array, LargeStringArray, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
};
use tempfile::TempDir;

/// Rows of each table the union reads.
const ROWS: [i64; 3] = [4, 8, 12];

/// Every this-many-th row has no `tag`.
const NO_TAG_EVERY: i64 = 3;

/// Tables `part_0` to `part_2`, `tag` indexed for text in all but the last.
fn tables() -> (Connection, TempDir) {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::LargeUtf8, false),
        Field::new("tag", DataType::LargeUtf8, true),
        Field::new("kind", DataType::LargeUtf8, true),
        Field::new("n", DataType::Int64, true),
    ]));
    for (part, rows) in ROWS.into_iter().enumerate() {
        let keyword = |column| FtsField::new(column).analyzer("keyword");
        let spec = IndexSpec::new().fts(keyword("doc")).fts(keyword("kind"));
        let spec = match part + 1 < ROWS.len() {
            true => spec.fts(keyword("tag")),
            false => spec,
        };
        let tag = |n: i64| (n % NO_TAG_EVERY != 0).then(|| format!("t{}", n % 2));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(LargeStringArray::from_iter_values(
                (0..rows).map(|n| format!("d{n}")),
            )),
            Arc::new(LargeStringArray::from_iter((0..rows).map(tag))),
            Arc::new(LargeStringArray::from_iter_values(
                (0..rows).map(|n| format!("k{}", n % 4)),
            )),
            Arc::new(Int64Array::from_iter_values(0..rows)),
        ];
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
        db.create_table(&format!("part_{part}"), Arc::clone(&schema), spec)
            .expect("create")
            .append(&batch, None)
            .expect("append");
    }
    (db, dir)
}

#[test]
fn a_window_partitioned_by_a_filtered_constant_over_a_union_plans() {
    let (db, _dir) = tables();
    let parts: Vec<String> = (0..ROWS.len())
        .map(|part| {
            format!("SELECT {part} AS shard, CAST(tag AS VARCHAR) AS tag, kind, n FROM part_{part}")
        })
        .collect();
    let every_part = format!("WITH every_part AS ({})", parts.join(" UNION ALL "));
    let ranked = "SELECT g.*, ROW_NUMBER() OVER (PARTITION BY k2, k0 ORDER BY docs DESC, k1) AS place \
         FROM (SELECT COALESCE(tag, 'zz') AS k0, kind AS k1, shard AS k2, COUNT(*) AS docs \
               FROM every_part AS rows_of \
               WHERE COALESCE(tag, 'zz') = 'zz' AND NOT EXISTS ( \
                 SELECT 1 FROM (SELECT k0 AS gone_k0, k1 AS gone_shard FROM ( \
                   SELECT h.*, ROW_NUMBER() OVER (PARTITION BY k1 ORDER BY k0 DESC) AS place \
                   FROM (SELECT COALESCE(tag, 'zz') AS k0, shard AS k1, COUNT(*) AS docs \
                         FROM every_part WHERE COALESCE(tag, 'zz') IS NOT NULL \
                         GROUP BY 1, 2) h) h WHERE place > 1) gone \
                 WHERE gone.gone_shard = shard \
                   AND gone.gone_k0 IS NOT DISTINCT FROM COALESCE(tag, 'zz')) \
               AND kind IS NOT NULL GROUP BY 1, 2, 3) g";
    let sums = format!(
        "{every_part} SELECT k0, SUM(dropped) AS dropped, SUM(kept) AS kept FROM ( \
           SELECT k0, SUM(CASE WHEN place > 1 THEN docs ELSE 0 END) AS dropped, \
                  SUM(CASE WHEN place = 1 THEN docs ELSE 0 END) AS kept \
           FROM ({ranked}) g GROUP BY k0, k2) s GROUP BY 1"
    );
    let answer = db.query_sql(&sums).expect("the statement plans");

    // Untagged rows are 0, 3, 6 and 9, of kinds k0, k3, k2 and k1: each table
    // keeps one group of one row and drops the rest.
    let untagged: i64 = ROWS.iter().map(|rows| (rows + 2) / NO_TAG_EVERY).sum();
    let kept = ROWS.len() as i64;
    let values = |batches: &[RecordBatch], names: &[&str]| -> Vec<Vec<i64>> {
        let rows = concat_batches(&batches[0].schema(), batches).expect("concat");
        let column = |name: &&str| {
            let column = rows.column_by_name(name).expect("column");
            let column = column.as_any().downcast_ref::<Int64Array>();
            column.expect("integers").values().to_vec()
        };
        names.iter().map(column).collect()
    };
    assert_eq!(
        values(&answer, &["dropped", "kept"]),
        [[untagged - kept], [kept]]
    );

    // The statement's own order holds over the ranks.
    let ordered = format!(
        "{every_part} SELECT k2, CAST(place AS BIGINT) AS place FROM ({ranked}) g \
         ORDER BY place DESC, k2"
    );
    let answer = db.query_sql(&ordered).expect("the ordered statement plans");
    let first = db
        .query_sql(&format!("{ordered} LIMIT 4"))
        .expect("the limited statement plans");
    assert_eq!(
        values(&first, &["k2", "place"]),
        [[2, 1, 2, 0], [4, 3, 3, 2]]
    );
    // A limit over a join of the ranks keeps no more rows than it names.
    let joined = db
        .query_sql(&format!(
            "{every_part} SELECT p.n FROM ({ranked}) g JOIN part_2 p ON p.kind = g.k1 LIMIT 2"
        ))
        .expect("the join plans");
    assert_eq!(values(&joined, &["n"])[0].len(), 2);
    let shards: Vec<i64> = vec![2, 1, 2, 0, 1, 2, 0, 1, 2];
    let places: Vec<i64> = vec![4, 3, 3, 2, 2, 2, 1, 1, 1];
    assert_eq!(values(&answer, &["k2", "place"]), [shards, places]);
}
