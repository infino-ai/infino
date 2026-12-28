// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! With `supertable.sql_layout.bloom_filters` set, a column of too many
//! values for a dictionary is written with a bloom filter per row group, and
//! an equality the filter rules out skips the row group: a probe for a value one row group of a superfile holds reads that
//! row group and hardly any of the superfile's others, and every probe, for
//! a present value or an absent one, answers what the rows hold. (A
//! superfile none of whose rows holds the value is ruled out whole by the
//! table's own statistics, before its row groups are weighed.) Pinned to the
//! Parquet scan, which reads the filters; a scan of kept decoded columns
//! keeps the rows a `WHERE` matched instead. A `WHERE` the filters can't
//! answer (`<>`) reads none of them.

use std::{collections::HashSet, iter, sync::Arc};

use infino::{
    ConnectOptions, IndexSpec,
    arrow_array::{Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect_with,
    test_helpers::{
        plans::{count_of, explain_text, host_config, plan_count},
        xorshift,
    },
};
use tempfile::TempDir;

/// Superfiles, one append each.
const FILES: usize = 2;

/// Row groups in each superfile.
const GROUPS: usize = 4;

/// Rows in each row group: the writer's default row group.
const GROUP_ROWS: usize = 65_536;

/// Seed for the ids, so a failure reproduces.
const SEED: u64 = 0x5EED_B100_F11E;

/// Probes for values rows hold, and for values none holds.
const PROBES: usize = 12;

/// The host config that has tables with no index write bloom filters.
const BLOOM_FILTERS_ON: &str = "supertable:\n  sql_layout:\n    bloom_filters: true\n";

/// How an analyzed plan counts the row groups bloom filters weighed, and how
/// many they kept: `16 total → 1 matched`.
const BLOOM_PRUNED: &str = "row_groups_pruned_bloom_filter=";

/// The number before the arrow in `plan`'s bloom count: the row groups the
/// filters weighed.
fn bloom_total(plan: &str) -> usize {
    plan_count(plan, BLOOM_PRUNED)
}

/// The number after the arrow in `plan`'s bloom count: the row groups the
/// filters kept.
fn bloom_matched(plan: &str) -> usize {
    let at = plan
        .find(BLOOM_PRUNED)
        .unwrap_or_else(|| panic!("the plan counts {BLOOM_PRUNED}: {plan}"));
    let rest = &plan[at..];
    let arrow = rest.find('→').expect("total → matched") + '→'.len_utf8();
    plan_count(&rest[arrow..], " ")
}

#[test]
fn an_equality_a_bloom_filter_rules_out_skips_the_row_group() {
    let config = host_config(BLOOM_FILTERS_ON);
    // SAFETY: this is the only test in the binary and nothing else has
    // started yet, so no other thread reads the environment.
    unsafe { std::env::set_var("XDG_CONFIG_HOME", config.path()) };
    assert_eq!(
        infino::config::global().supertable.sql_layout.bloom_filters,
        Some(true)
    );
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
    // Ids spread over the whole range: a dictionary of them is larger than
    // the values, and min/max rule out no row group.
    let mut next = xorshift(SEED);
    let mut held: Vec<i64> = Vec::new();
    for _ in 0..FILES {
        let ids: Vec<i64> = (0..GROUPS * GROUP_ROWS)
            .map(|_| (next() >> 1) as i64)
            .collect();
        held.extend(&ids);
        t.append(
            &RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))])
                .expect("batch"),
            None,
        )
        .expect("append");
    }
    let present: HashSet<i64> = held.iter().copied().collect();

    // A held value: one superfile holds it, in one of its row groups.
    let mut kept = 0;
    let mut weighed = 0;
    for &id in held.iter().step_by(held.len() / PROBES).take(PROBES) {
        let sql = format!("SELECT count(*) AS n FROM t WHERE id = {id}");
        assert!(count_of(&conn, &sql) >= 1, "{sql}");
        let plan = explain_text(&conn, "EXPLAIN ANALYZE", &sql);
        kept += bloom_matched(&plan);
        weighed += bloom_total(&plan);
    }
    // At a 1% false-positive rate a probe keeps its own row group and almost
    // never another; without bloom filters it would keep every one.
    assert!(
        weighed >= PROBES * GROUPS && kept * 2 < weighed,
        "bloom filters kept {kept} of {weighed} row groups"
    );
    // An absent value: no row holds it.
    let absent: Vec<i64> = iter::repeat_with(|| (next() >> 1) as i64)
        .filter(|id| !present.contains(id))
        .take(PROBES)
        .collect();
    for &id in &absent {
        let sql = format!("SELECT count(*) AS n FROM t WHERE id = {id}");
        assert_eq!(count_of(&conn, &sql), 0, "{sql}");
    }
    // `<>` keeps every row group a filter weighs: none is read.
    let sql = format!("SELECT count(*) AS n FROM t WHERE id <> {}", absent[0]);
    let plan = explain_text(&conn, "EXPLAIN ANALYZE", &sql);
    assert!(
        !plan.contains(BLOOM_PRUNED) || bloom_total(&plan) == 0,
        "{sql}: {plan}"
    );
}
