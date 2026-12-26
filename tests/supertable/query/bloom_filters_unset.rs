// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A table writes no bloom filters unless `supertable.sql_layout` asks for
//! them: an equality over values min/max can't rule out keeps every row
//! group.

use std::sync::Arc;

use infino::{
    ConnectOptions, IndexSpec,
    arrow_array::{Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect_with,
    test_helpers::{
        plans::{count_of, explain_text, plan_count},
        xorshift,
    },
};
use tempfile::TempDir;

/// Row groups in the superfile.
const GROUPS: usize = 4;

/// Rows in each row group: the writer's default row group.
const GROUP_ROWS: usize = 65_536;

/// Seed for the ids, so a failure reproduces.
const SEED: u64 = 0x5EED_B100_F11F;

/// How an analyzed plan counts the row groups bloom filters weighed and kept.
const BLOOM_PRUNED: &str = "row_groups_pruned_bloom_filter=";

/// How an analyzed plan counts the row groups min/max kept.
const STATISTICS_PRUNED: &str = "row_groups_pruned_statistics=";

#[test]
fn a_table_writes_no_bloom_filters_unless_asked() {
    let dir = TempDir::new().expect("tempdir");
    let conn = connect_with(
        dir.path().to_str().expect("utf-8 path"),
        ConnectOptions::new().without_decoded_columns(),
    )
    .expect("connect");
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let t = conn
        .create_table("t", Arc::clone(&schema), IndexSpec::new())
        .expect("create t");
    let mut next = xorshift(SEED);
    let ids: Vec<i64> = (0..GROUPS * GROUP_ROWS)
        .map(|_| (next() >> 1) as i64)
        .collect();
    let probe = ids[GROUP_ROWS + 1];
    t.append(
        &RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))])
            .expect("batch"),
        None,
    )
    .expect("append");
    let sql = format!("SELECT count(*) AS n FROM t WHERE id = {probe}");
    assert!(count_of(&conn, &sql) >= 1, "{sql}");
    let plan = explain_text(&conn, "EXPLAIN ANALYZE", &sql);
    // Scattered ids: min/max keep every row group, and with no filter
    // written none is ruled out after.
    assert!(plan.contains(STATISTICS_PRUNED), "{plan}");
    if plan.contains(BLOOM_PRUNED) {
        let at = plan.find(BLOOM_PRUNED).expect("found") + BLOOM_PRUNED.len();
        let rest = &plan[at..];
        let arrow = rest.find('→').expect("total → matched") + '→'.len_utf8();
        assert_eq!(
            plan_count(&rest[arrow..], " "),
            plan_count(plan.as_str(), BLOOM_PRUNED),
            "no row group is ruled out: {plan}"
        );
    }
}
