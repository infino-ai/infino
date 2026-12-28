// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Gates for the covered/residual aggregate rewrite: filter-aligned
//! range aggregates answer covered segments from manifest statistics
//! and scan only boundary segments.
//!
//! Observable: the rewritten plan aggregates `__resid_*` partials.
//! Correctness gates compare every supported aggregate against closed
//! forms on planted data — aligned ranges (rewrite fires), misaligned
//! ranges (falls back), and tombstoned segments (demote to residual).

#![deny(clippy::unwrap_used)]

use std::{collections::HashSet, sync::Arc};

use arrow_array::{
    Array, Float64Array, Int16Array, Int32Array, Int64Array, LargeStringArray, RecordBatch,
    StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::{
    prelude::{col, lit},
    scalar::ScalarValue,
};
use infino::{
    config::CrcVerification,
    storage::{LocalFsStorageProvider, StorageProvider},
    supertable::{
        Supertable, SupertableOptions,
        reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore, LruPolicy},
    },
    test_helpers::xorshift,
};
use tempfile::TempDir;

/// Commits in the fixture; each commit's ratings occupy a disjoint
/// thousand-block so range filters can align with (or deliberately
/// cut) commit boundaries.
const COMMITS: usize = 4;
/// Rows per commit.
const ROWS_PER_COMMIT: usize = 50;
/// Disk-cache budget for the tombstone fixture.
const DISK_CACHE_BUDGET_BYTES: u64 = 1 << 30;
/// Mmap promotion timers disabled in tests.
const MMAP_TIMER_DISABLED_SECS: u64 = 0;
/// A range that cuts into commits 0 and 3 and covers commits 1 and 2, so
/// the rewrite mixes covered statistics with a residual scan.
const CUT_RANGE_LO: i64 = 25;
const CUT_RANGE_HI: i64 = 3025;
/// The mixed-case column's value over a row's rating.
const PRICE_SCALE: i64 = 2;
/// The dotted column's value over a row's rating.
const BYTES_OFFSET: i64 = 1;
/// How far an AVG may sit from its closed form.
const AVG_TOLERANCE: f64 = 1e-9;

/// A column of the exact-name fixture: its name, and its value over a row's rating.
type NamedColumn = (&'static str, fn(i64) -> i64);

fn options_cat_rating() -> SupertableOptions {
    let schema = Arc::new(Schema::new(vec![
        Field::new("category", DataType::LargeUtf8, false),
        Field::new("rating", DataType::Int64, false),
        Field::new("bonus", DataType::Int64, true),
    ]));
    SupertableOptions::new(schema, vec![], vec![]).expect("valid options")
}

/// Row `r` of commit `idx`: its rating, and its bonus — the rating on an
/// even row, NULL on an odd one, so every commit's bonus column holds nulls
/// inside bounds that a range can cover.
fn fixture_row(idx: usize, r: usize) -> (i64, Option<i64>) {
    let rating = (idx * 1000 + r) as i64;
    (rating, r.is_multiple_of(2).then_some(rating))
}

/// Every row of the fixture as `(rating, bonus)`, the oracle for the
/// nullable-column gates.
fn fixture_rows() -> Vec<(i64, Option<i64>)> {
    (0..COMMITS)
        .flat_map(|idx| (0..ROWS_PER_COMMIT).map(move |r| fixture_row(idx, r)))
        .collect()
}

/// Commit `idx`: ratings `idx*1000 .. idx*1000 + ROWS_PER_COMMIT`.
fn build_batch(idx: usize, schema: Arc<Schema>) -> RecordBatch {
    let cats: Vec<String> = (0..ROWS_PER_COMMIT)
        .map(|r| format!("cat{idx}_{r:03}"))
        .collect();
    let (ratings, bonuses): (Vec<i64>, Vec<Option<i64>>) =
        (0..ROWS_PER_COMMIT).map(|r| fixture_row(idx, r)).unzip();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(LargeStringArray::from(
                cats.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(ratings)),
            Arc::new(Int64Array::from(bonuses)),
        ],
    )
    .expect("batch")
}

fn build_table() -> Supertable {
    let st = Supertable::create(options_cat_rating()).expect("create");
    let schema = st.options().schema.clone();
    let mut w = st.writer().expect("writer");
    for idx in 0..COMMITS {
        w.append(&build_batch(idx, schema.clone())).expect("append");
        w.commit().expect("commit");
    }
    drop(w);
    st
}

fn explain(st: &Supertable, sql: &str) -> String {
    let batches = st
        .reader()
        .expect("reader")
        .query_sql(&format!("EXPLAIN {sql}"))
        .expect("explain");
    let mut out = String::new();
    for batch in &batches {
        for column in batch.columns() {
            if let Some(strings) = column.as_any().downcast_ref::<arrow_array::StringArray>() {
                for i in 0..strings.len() {
                    if !strings.is_null(i) {
                        out.push_str(strings.value(i));
                        out.push('\n');
                    }
                }
            }
        }
    }
    out
}

fn scalar_i64(st: &Supertable, sql: &str) -> i64 {
    row_i64s(st, sql)[0]
}

/// Every column of a one-row result of `Int64` columns.
fn row_i64s(st: &Supertable, sql: &str) -> Vec<i64> {
    let batches = st.reader().expect("reader").query_sql(sql).expect("sql");
    let batch = batches.iter().find(|b| b.num_rows() > 0).expect("one row");
    batch
        .columns()
        .iter()
        .map(|column| {
            column
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("i64 result")
                .value(0)
        })
        .collect()
}

/// First-row string result. The provider serves non-FTS string columns
/// as `Utf8View`, so a covered bound comes back as a view array; the
/// LargeUtf8 arm covers plans that kept the stored type.
fn scalar_string(st: &Supertable, sql: &str) -> String {
    let batches = st.reader().expect("reader").query_sql(sql).expect("sql");
    let batch = batches.iter().find(|b| b.num_rows() > 0).expect("one row");
    let column = batch.column(0);
    if let Some(views) = column.as_any().downcast_ref::<StringViewArray>() {
        return views.value(0).to_string();
    }
    column
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .expect("string result")
        .value(0)
        .to_string()
}

fn scalar_f64(st: &Supertable, sql: &str) -> f64 {
    let batches = st.reader().expect("reader").query_sql(sql).expect("sql");
    let batch = batches.iter().find(|b| b.num_rows() > 0).expect("one row");
    batch
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("f64 result")
        .value(0)
}

/// Closed forms over commits `lo..=hi` (whole commits).
fn commit_range_count(lo: usize, hi: usize) -> i64 {
    ((hi - lo + 1) * ROWS_PER_COMMIT) as i64
}
fn commit_range_sum(lo: usize, hi: usize) -> i64 {
    (lo..=hi)
        .map(|idx| {
            (0..ROWS_PER_COMMIT as i64)
                .map(|r| (idx as i64) * 1000 + r)
                .sum::<i64>()
        })
        .sum()
}

#[test]
fn aligned_range_aggregates_use_covered_residual_and_stay_exact() {
    let st = build_table();

    // Range covering commits 1..=2 entirely, with slack inside the
    // empty thousand-block gaps — commits 1 and 2 are fully covered,
    // commits 0 and 3 disjoint, so nothing is left to scan.
    let where_range = "rating BETWEEN 1000 AND 2999";

    let count_sql = format!("SELECT COUNT(*) FROM supertable WHERE {where_range}");
    let sum_sql = format!("SELECT SUM(rating) FROM supertable WHERE {where_range}");
    let min_sql = format!("SELECT MIN(rating) FROM supertable WHERE {where_range}");
    let max_sql = format!("SELECT MAX(rating) FROM supertable WHERE {where_range}");
    let avg_sql = format!("SELECT AVG(rating) FROM supertable WHERE {where_range}");

    assert_eq!(scalar_i64(&st, &count_sql), commit_range_count(1, 2));
    assert_eq!(scalar_i64(&st, &sum_sql), commit_range_sum(1, 2));
    assert_eq!(scalar_i64(&st, &min_sql), 1000);
    assert_eq!(scalar_i64(&st, &max_sql), 2000 + ROWS_PER_COMMIT as i64 - 1);
    let expected_avg = commit_range_sum(1, 2) as f64 / commit_range_count(1, 2) as f64;
    let got_avg = scalar_f64(&st, &avg_sql);
    assert!(
        (got_avg - expected_avg).abs() < 1e-9,
        "avg {got_avg} vs {expected_avg}"
    );

    // Every segment the range keeps is covered, so every aggregate folds
    // all the way to a literal, with no residual scan.
    for sql in [&count_sql, &sum_sql, &min_sql, &max_sql, &avg_sql] {
        let plan = explain(&st, sql);
        assert!(
            !plan.contains("DataSourceExec") && !plan.contains("TableScan"),
            "{sql}: should fold without a scan; plan was:\n{plan}"
        );
    }
}

#[test]
fn unfiltered_aggregates_avoid_the_parquet_scan() {
    let st = build_table();
    let expected_count = (COMMITS * ROWS_PER_COMMIT) as i64;
    let expected_sum = commit_range_sum(0, COMMITS - 1);

    assert_eq!(
        scalar_i64(&st, "SELECT COUNT(*) FROM supertable"),
        expected_count
    );
    assert_eq!(
        scalar_i64(&st, "SELECT SUM(rating) FROM supertable"),
        expected_sum
    );
    assert_eq!(scalar_i64(&st, "SELECT MIN(rating) FROM supertable"), 0);
    assert_eq!(
        scalar_i64(&st, "SELECT MAX(rating) FROM supertable"),
        ((COMMITS - 1) * 1000 + ROWS_PER_COMMIT - 1) as i64
    );
    let expected_avg = expected_sum as f64 / expected_count as f64;
    let got_avg = scalar_f64(&st, "SELECT AVG(rating) FROM supertable");
    assert!((got_avg - expected_avg).abs() < 1e-9);

    for sql in [
        "SELECT COUNT(*) FROM supertable",
        "SELECT SUM(rating) FROM supertable",
        "SELECT MIN(rating) FROM supertable",
        "SELECT MAX(rating) FROM supertable",
        "SELECT AVG(rating) FROM supertable",
    ] {
        let plan = explain(&st, sql);
        assert!(
            !plan.contains("DataSourceExec") && !plan.contains("Parquet"),
            "{sql}: manifest-only aggregate must not retain a Parquet scan:\n{plan}"
        );
    }
}

#[test]
fn boundary_cutting_range_mixes_covered_and_residual_exactly() {
    let st = build_table();

    // Cuts INTO commits 0 and 3 (boundary) while fully covering
    // commits 1 and 2 (covered): the mixed covered + residual path.
    let where_range = "rating >= 25 AND rating <= 3025";
    let count_sql = format!("SELECT COUNT(*) FROM supertable WHERE {where_range}");
    let sum_sql = format!("SELECT SUM(rating) FROM supertable WHERE {where_range}");

    // Closed forms: commit 0 contributes rows 25.., commits 1 and 2
    // everything, commit 3 rows ..=25.
    let expected_count = (ROWS_PER_COMMIT - 25) as i64 + 2 * ROWS_PER_COMMIT as i64 + 26;
    let expected_sum: i64 = (25..ROWS_PER_COMMIT as i64).sum::<i64>()
        + commit_range_sum(1, 2)
        + (0..=25).map(|r| 3000 + r).sum::<i64>();

    assert_eq!(scalar_i64(&st, &count_sql), expected_count);
    assert_eq!(scalar_i64(&st, &sum_sql), expected_sum);

    let plan = explain(&st, &count_sql);
    assert!(
        !plan.contains("DataSourceExec") && !plan.contains("Parquet"),
        "exact count frequencies should eliminate the boundary scan; plan was:\n{plan}"
    );
    let sum_plan = explain(&st, &sum_sql);
    assert!(
        sum_plan.contains("__resid_0"),
        "SUM still needs the covered/residual boundary scan; plan was:\n{sum_plan}"
    );

    // COUNT of a column with nulls: the covered commits from their null
    // counts, the boundary commits from the residual's count(bonus).
    let count_bonus_sql = format!("SELECT COUNT(bonus) FROM supertable WHERE {where_range}");
    let expected_bonus = fixture_rows()
        .into_iter()
        .filter(|(rating, bonus)| (25..=3025).contains(rating) && bonus.is_some())
        .count() as i64;
    assert_eq!(scalar_i64(&st, &count_bonus_sql), expected_bonus);
    let count_bonus_plan = explain(&st, &count_bonus_sql);
    assert!(
        count_bonus_plan.contains("__resid_0"),
        "COUNT(bonus) takes the covered/residual path; plan was:\n{count_bonus_plan}"
    );
}

fn price_usd(rating: i64) -> i64 {
    rating * PRICE_SCALE
}

fn geo_bytes(rating: i64) -> i64 {
    rating + BYTES_OFFSET
}

/// A column whose name is not plain lower-case SQL (mixed case, or a dot,
/// as a flattened document path has) is aggregated by that exact name on
/// the residual scan. Rebuilt from SQL text, `PriceUsd` would read as
/// `priceusd` and `geo.bytes` as column `bytes` of a table `geo`, and the
/// query would fail.
#[test]
fn residual_aggregates_read_a_column_by_its_exact_name() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("rating", DataType::Int64, false),
        Field::new("PriceUsd", DataType::Int64, false),
        Field::new("geo.bytes", DataType::Int64, false),
    ]));
    let st = Supertable::create(
        SupertableOptions::new(schema.clone(), vec![], vec![]).expect("valid options"),
    )
    .expect("create");
    let mut w = st.writer().expect("writer");
    for idx in 0..COMMITS {
        let ratings: Vec<i64> = (0..ROWS_PER_COMMIT)
            .map(|r| fixture_row(idx, r).0)
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ratings.clone())),
                Arc::new(Int64Array::from(
                    ratings.iter().map(|&r| price_usd(r)).collect::<Vec<_>>(),
                )),
                Arc::new(Int64Array::from(
                    ratings.iter().map(|&r| geo_bytes(r)).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }
    drop(w);

    let where_range = format!("rating >= {CUT_RANGE_LO} AND rating <= {CUT_RANGE_HI}");
    let in_range: Vec<i64> = fixture_rows()
        .into_iter()
        .map(|(rating, _)| rating)
        .filter(|rating| (CUT_RANGE_LO..=CUT_RANGE_HI).contains(rating))
        .collect();
    let columns: [NamedColumn; 2] = [("PriceUsd", price_usd), ("geo.bytes", geo_bytes)];
    for (column, value_of) in columns {
        let values: Vec<i64> = in_range.iter().map(|&r| value_of(r)).collect();
        let sql = format!(
            "SELECT SUM(\"{column}\"), MIN(\"{column}\"), MAX(\"{column}\"), COUNT(\"{column}\") \
             FROM supertable WHERE {where_range}"
        );
        assert_eq!(
            row_i64s(&st, &sql),
            vec![
                values.iter().sum::<i64>(),
                *values.iter().min().expect("rows in range"),
                *values.iter().max().expect("rows in range"),
                values.len() as i64,
            ],
            "{sql}"
        );
        let plan = explain(&st, &sql);
        assert!(
            plan.contains("__resid_0"),
            "{sql}: expected the covered/residual rewrite; plan was:\n{plan}"
        );

        let avg_sql = format!("SELECT AVG(\"{column}\") FROM supertable WHERE {where_range}");
        let expected_avg = values.iter().sum::<i64>() as f64 / values.len() as f64;
        assert!(
            (scalar_f64(&st, &avg_sql) - expected_avg).abs() < AVG_TOLERANCE,
            "{avg_sql}"
        );
    }
}

/// A range over a column with nulls never answers a segment from its
/// statistics: a NULL never matches the range, but the segment's row count
/// and its other columns' statistics include that row. Covered by bounds
/// alone, commits 1 and 2 would count their odd rows (NULL bonus) too.
#[test]
fn range_over_a_nullable_column_never_counts_its_null_rows() {
    let st = build_table();
    for (lo, hi) in [(1000, 2999), (25, 3025)] {
        let sql = format!(
            "SELECT COUNT(*), COUNT(rating), SUM(rating) FROM supertable \
             WHERE bonus >= {lo} AND bonus <= {hi}"
        );
        let matching: Vec<i64> = fixture_rows()
            .into_iter()
            .filter(|(_, bonus)| bonus.is_some_and(|b| (lo..=hi).contains(&b)))
            .map(|(rating, _)| rating)
            .collect();
        let count = matching.len() as i64;
        assert_eq!(
            row_i64s(&st, &sql),
            vec![count, count, matching.iter().sum::<i64>()],
            "{sql}"
        );
    }
}

#[test]
fn non_range_conjunct_declines_rewrite_and_stays_exact() {
    let st = build_table();

    // The range alone would cover commits 1..=2, but the extra
    // non-range conjunct means manifest bounds can't answer any
    // segment — the rewrite must see the WHOLE predicate or decline.
    let where_clause = "rating BETWEEN 1000 AND 2999 AND category <> 'cat1_005'";
    let count_sql = format!("SELECT COUNT(*) FROM supertable WHERE {where_clause}");
    let sum_sql = format!("SELECT SUM(rating) FROM supertable WHERE {where_clause}");

    assert_eq!(scalar_i64(&st, &count_sql), commit_range_count(1, 2) - 1);
    assert_eq!(
        scalar_i64(&st, &sum_sql),
        commit_range_sum(1, 2) - DELETED_RATING
    );

    let plan = explain(&st, &count_sql);
    assert!(
        !plan.contains("__resid_0"),
        "a predicate with a non-range conjunct must not rewrite; plan was:\n{plan}"
    );
}

/// The rating of the one row [`build_tombstoned_table`] deletes, inside
/// commit 1.
const DELETED_RATING: i64 = 1005;

/// The fixture table on storage with a disk cache (so deletes are tracked
/// in a tombstone cache), with the row rated [`DELETED_RATING`] deleted.
/// The temp dirs are returned so they outlive the table.
fn build_tombstoned_table() -> (Supertable, TempDir, TempDir) {
    let dir = TempDir::new().expect("tempdir");
    let cache_dir = TempDir::new().expect("cache");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let cfg = DiskCacheConfig {
        cache_root: cache_dir.path().to_path_buf(),
        disk_budget_bytes: DISK_CACHE_BUDGET_BYTES,
        cold_fetch_mode: ColdFetchMode::HybridWithPrefetch,
        mmap_cold_threshold_secs: MMAP_TIMER_DISABLED_SECS,
        mmap_sweep_interval_secs: MMAP_TIMER_DISABLED_SECS,
        eviction: Box::new(LruPolicy::new()),
        crc_verification: CrcVerification::Always,
        ..Default::default()
    };
    let pinned: Arc<dyn Fn() -> HashSet<_> + Send + Sync> = Arc::new(HashSet::new);
    let disk_cache = DiskCacheStore::new(Arc::clone(&storage), cfg, pinned).expect("cache");

    let st = Supertable::create(
        options_cat_rating()
            .with_storage(storage)
            .with_disk_cache(disk_cache),
    )
    .expect("create");
    let schema = st.options().schema.clone();
    let mut w = st.writer().expect("writer");
    for idx in 0..COMMITS {
        w.append(&build_batch(idx, schema.clone())).expect("append");
        w.commit().expect("commit");
    }

    let pending = w
        .delete(col("rating").eq(lit(DELETED_RATING)))
        .expect("delete");
    assert_eq!(pending.matched, 1);
    w.commit().expect("commit delete");
    drop(w);
    (st, dir, cache_dir)
}

#[test]
fn tombstoned_covered_segment_demotes_to_residual() {
    // The deleted row sits INSIDE the would-be-covered range.
    let (st, _dir, _cache_dir) = build_tombstoned_table();
    let where_range = "rating BETWEEN 1000 AND 2999";
    let count_sql = format!("SELECT COUNT(*) FROM supertable WHERE {where_range}");
    let sum_sql = format!("SELECT SUM(rating) FROM supertable WHERE {where_range}");

    // Answering the tombstoned segment from stats would report the
    // pre-delete numbers; the demotion must surface the post-delete
    // truth.
    assert_eq!(scalar_i64(&st, &count_sql), commit_range_count(1, 2) - 1);
    assert_eq!(
        scalar_i64(&st, &sum_sql),
        commit_range_sum(1, 2) - DELETED_RATING
    );
    // A column's count from its null count would still hold the deleted row.
    let count_column_sql = format!("SELECT COUNT(category) FROM supertable WHERE {where_range}");
    assert_eq!(
        scalar_i64(&st, &count_column_sql),
        commit_range_count(1, 2) - 1
    );
}

/// An unfiltered aggregate over a table with deletes answers every segment
/// from statistics, the one with the delete corrected for its deleted row,
/// with no scan.
#[test]
fn unfiltered_aggregates_correct_segments_with_deletes() {
    let (st, _dir, _cache_dir) = build_tombstoned_table();
    let count_sql = "SELECT COUNT(*) FROM supertable";
    let sum_sql = "SELECT SUM(rating) FROM supertable";

    assert_eq!(
        scalar_i64(&st, count_sql),
        (COMMITS * ROWS_PER_COMMIT) as i64 - 1
    );
    assert_eq!(
        scalar_i64(&st, sum_sql),
        commit_range_sum(0, COMMITS - 1) - DELETED_RATING
    );
    for sql in [count_sql, sum_sql] {
        let plan = explain(&st, sql);
        assert!(
            !plan.contains("TableScan"),
            "{sql}: every segment must come from statistics:\n{plan}"
        );
    }
}

/// `IN`-list scalar pruning must keep every superfile holding a listed
/// value (the disjoint rating blocks put each value in its own superfile):
///  - a wrong prune would drop a superfile and undercount.
///  - `FilterExec` verifies rows, so the count is the exact oracle.
#[test]
fn in_list_filter_returns_every_matching_row_across_superfiles() {
    let st = build_table();

    // 5 → commit 0, 1005 → commit 1, 3005 → commit 3: three superfiles.
    let spanning = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating IN (5, 1005, 3005)",
    );
    assert_eq!(spanning, 3, "one row per value, across three superfiles");

    // A value outside every superfile's range matches nothing.
    let absent = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating IN (99999)",
    );
    assert_eq!(absent, 0);

    // Mixed present/absent → only the present values contribute.
    let mixed = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating IN (5, 99999, 2005)",
    );
    assert_eq!(mixed, 2);
}

// ---- How DataFusion reshapes a numeric IN before the provider ----
//
// Verified against DataFusion 53.1.0 source (`datafusion-optimizer`):
// `ShortenInListSimplifier` in `simplify_expressions/inlist_simplifier.rs`
// rewrites `expr IN (list)` when:
//   * `list.len() == 1`            → `expr = A` (any expr), OR
//   * `list.len() <= THRESHOLD_INLINE_INLIST` (=3) AND `expr` is a bare
//     column → `expr = A OR expr = B OR …` (negated → AND of `!=`).
// Otherwise the node is kept as `Expr::InList` (len ≥ 4, or a 2–3 list
// over a non-column expression).
//
// So, for a plain `col IN (...)` the scan sees:
//   IN (x)         → `col = x`               (BinaryExpr Eq)
//   IN (a,b,c) ≤3  → OR-of-equalities        (top-level Operator::Or)
//   IN (a,b,c,d)≥4 → `Expr::InList`          (kept)
//   IN (SELECT …)  → `Expr::InSubquery`, decorrelated to a LeftSemi join
//                    by `DecorrelatePredicateSubquery` → the OUTER scan
//                    gets ZERO pushed filters.
//
// Correctness pins — the count is identical regardless of shape, since
// `FilterExec` verifies above the scan.

#[test]
fn numeric_in_single_value_rewrites_to_equality() {
    let st = build_table();
    let n = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating IN (5)",
    );
    assert_eq!(n, 1);
}

#[test]
fn numeric_in_small_list_lowers_to_or() {
    // 2 elements → `rating=5 OR rating=1005`.
    let st = build_table();
    let n = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating IN (5, 1005)",
    );
    assert_eq!(n, 2);
}

#[test]
fn numeric_in_large_list_stays_inlist() {
    // 6 elements → kept as `Expr::InList` (≥ 4). 1,2,3 in commit 0;
    // 1001,1002 in commit 1; 2001 in commit 2.
    let st = build_table();
    let n = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating IN (1, 2, 3, 1001, 1002, 2001)",
    );
    assert_eq!(n, 6);
}

#[test]
fn subquery_in_becomes_a_semi_join_not_a_pushed_filter() {
    // `rating IN (SELECT rating FROM supertable WHERE rating < 10)` →
    // a semi-join: the inner scan filters `rating < 10` (commit 0's
    // ratings 0..9 = 10 rows), the outer scan gets no pushed filter, and
    // they join. The IN never reaches the provider as a prunable filter.
    let st = build_table();
    let n = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable \
         WHERE rating IN (SELECT rating FROM supertable WHERE rating < 10)",
    );
    assert_eq!(n, 10);
}

#[test]
fn function_wrapped_small_in_stays_inlist_not_or() {
    // A 2-value IN over a *function* expression stays `Expr::InList`:
    //  - the 2-3 element OR rewrite requires a bare column
    //    (`expr.try_as_col()` in ShortenInListSimplifier).
    //  - `lower(category)` fails that, so no OR rewrite.
    // category = 'cat{idx}_{r:03}'; 'cat0_005' + 'cat1_005' → 2 rows.
    let st = build_table();
    let n = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable \
         WHERE lower(category) IN ('cat0_005', 'cat1_005')",
    );
    assert_eq!(n, 2);
}

#[test]
fn not_in_returns_the_complement() {
    // NOT IN never prunes here:
    //  - small (≤3) → AND of `!=`; ≥4 → a negated InList.
    //  - `collect_in_list_leaves` bails on `negated`, and `!=` doesn't
    //    prune meaningfully → full scan + FilterExec.
    // So just assert the exact complement (no rows wrongly dropped).
    // 4 commits × 50 = 200 rows; ratings are unique.
    let st = build_table();
    let total = (COMMITS * ROWS_PER_COMMIT) as i64;

    // Small NOT IN (2 values) → `rating != 5 AND rating != 1005`.
    let n = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating NOT IN (5, 1005)",
    );
    assert_eq!(n, total - 2);

    // Large NOT IN (≥4) → negated InList (kept as-is, no leaf emitted).
    let n = scalar_i64(
        &st,
        "SELECT COUNT(*) AS n FROM supertable WHERE rating NOT IN (1, 2, 3, 1001)",
    );
    assert_eq!(n, total - 4);
}

/// MIN/MAX over a non-FTS string column: the scan serves it as
/// `Utf8View` while the manifest stores its bounds as `LargeUtf8`, and no
/// coercion pass runs after an optimizer rule — so an uncast covered
/// bound fails arrow's comparison kernel at execution (filtered arm) or
/// breaks the rewritten plan's schema (unfiltered arm). Both arms cast.
#[test]
fn string_min_max_survive_the_utf8view_retype() {
    let st = build_table();

    // Cuts into commit 2, so the residual least/greatest combiner runs.
    let where_range = "rating BETWEEN 1000 AND 2025";
    let min_sql = format!("SELECT MIN(category) FROM supertable WHERE {where_range}");
    let max_sql = format!("SELECT MAX(category) FROM supertable WHERE {where_range}");
    assert_eq!(scalar_string(&st, &min_sql), "cat1_000");
    assert_eq!(scalar_string(&st, &max_sql), "cat2_025");
    for sql in [&min_sql, &max_sql] {
        let plan = explain(&st, sql);
        assert!(
            plan.contains("__resid_0"),
            "{sql}: expected the covered/residual rewrite; plan was:\n{plan}"
        );
    }

    // Unfiltered arm: fully covered, answered without any scan.
    assert_eq!(
        scalar_string(&st, "SELECT MIN(category) FROM supertable"),
        "cat0_000"
    );
    assert_eq!(
        scalar_string(&st, "SELECT MAX(category) FROM supertable"),
        format!("cat{}_{:03}", COMMITS - 1, ROWS_PER_COMMIT - 1)
    );
    let plan = explain(&st, "SELECT MAX(category) FROM supertable");
    assert!(
        !plan.contains("DataSourceExec") && !plan.contains("Parquet"),
        "manifest-only string bound must not retain a Parquet scan:\n{plan}"
    );
}

/// Rows per commit in the narrow-numeric fixture.
const NARROW_ROWS: usize = 40;

/// AVG over a numeric narrower than the sum accumulator: the planner
/// coerces `avg(int32_col)` to `avg(CAST(... AS Float64))` and the rule
/// peels that cast — so the residual partial must re-apply it, because
/// DataFusion's `sum` has no return type for Int32 and nothing coerces
/// after an optimizer rule.
#[test]
fn narrow_numeric_avg_survives_the_peeled_cast() {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "score",
        DataType::Int32,
        false,
    )]));
    let options =
        SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("valid options");
    let st = Supertable::create(options).expect("create");
    let mut w = st.writer().expect("writer");
    for idx in 0..COMMITS {
        let scores: Vec<i32> = (0..NARROW_ROWS).map(|r| (idx * 1000 + r) as i32).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(scores))],
        )
        .expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }
    drop(w);

    // Cuts into commit 2 -> commit 1 covered, commit 2 scanned residually.
    let sql = "SELECT AVG(score) FROM supertable WHERE score BETWEEN 1000 AND 2019";
    let values: Vec<f64> = (1000..1000 + NARROW_ROWS as i64)
        .chain(2000..=2019)
        .map(|v| v as f64)
        .collect();
    let expected = values.iter().sum::<f64>() / values.len() as f64;
    let got = scalar_f64(&st, sql);
    assert!((got - expected).abs() < 1e-9, "avg {got} vs {expected}");
    let plan = explain(&st, sql);
    assert!(
        plan.contains("__resid_0"),
        "expected the covered/residual rewrite; plan was:\n{plan}"
    );
}

// ---------------------------------------------------------------------------
// Statistics answers for filters on a column's values, sums under a widening
// cast or an offset, and sums past `i64`: each answered from statistics and
// equal to the scan's answer on random tables, with and without deletes.
// ---------------------------------------------------------------------------

/// Commits of the random table; each commit is one superfile.
const RANDOM_COMMITS: usize = 5;
/// Rows per commit of the random table.
const RANDOM_ROWS: usize = 400;
/// Distinct non-null values of the random table's low-cardinality column.
const RANDOM_LEVELS: u64 = 5;
/// One row in this many holds a null in each nullable column.
const RANDOM_NULL_EVERY: u64 = 7;
/// Rows deleted from the random table, one in this many.
const RANDOM_DELETE_EVERY: i64 = 13;
/// How far a large column's values sit below `i64::MAX`: far enough that
/// each value fits, near enough that a few hundred of them overflow `i64`.
const LARGE_SPREAD: u64 = 1 << 40;
/// `width` spans this many values, from `-WIDTH_OFFSET`.
const WIDTH_SPAN: u64 = 2_000;
/// See [`WIDTH_SPAN`].
const WIDTH_OFFSET: i32 = 100;
/// A conjunct every row passes and no statistic answers: the same query with
/// it added is answered by the scan, the oracle for the statistics' answer.
const FORCE_SCAN: &str = "(pad >= 0 OR pad < 0)";

fn random_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("level", DataType::Int16, true),
        Field::new("width", DataType::Int32, true),
        Field::new("large", DataType::Int64, true),
        Field::new("pad", DataType::Int64, false),
    ]))
}

/// A storage-backed table of random rows (deleted-row statistics need
/// storage), with every `RANDOM_DELETE_EVERY`-th `pad` deleted when `delete`.
fn build_random_table(seed: u64, delete: bool) -> (Supertable, TempDir, TempDir) {
    let dir = TempDir::new().expect("tempdir");
    let cache_dir = TempDir::new().expect("cache");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let cfg = DiskCacheConfig {
        cache_root: cache_dir.path().to_path_buf(),
        disk_budget_bytes: DISK_CACHE_BUDGET_BYTES,
        cold_fetch_mode: ColdFetchMode::HybridWithPrefetch,
        mmap_cold_threshold_secs: MMAP_TIMER_DISABLED_SECS,
        mmap_sweep_interval_secs: MMAP_TIMER_DISABLED_SECS,
        eviction: Box::new(LruPolicy::new()),
        crc_verification: CrcVerification::Always,
        ..Default::default()
    };
    let pinned: Arc<dyn Fn() -> HashSet<_> + Send + Sync> = Arc::new(HashSet::new);
    let disk_cache = DiskCacheStore::new(Arc::clone(&storage), cfg, pinned).expect("cache");
    let schema = random_schema();
    let st = Supertable::create(
        SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_storage(storage)
            .with_disk_cache(disk_cache),
    )
    .expect("create");
    // Seeded, so a failure reproduces.
    let mut rng = xorshift(seed);
    let mut w = st.writer().expect("writer");
    let mut pad = 0i64;
    for _ in 0..RANDOM_COMMITS {
        let mut level = Vec::with_capacity(RANDOM_ROWS);
        let mut width = Vec::with_capacity(RANDOM_ROWS);
        let mut large = Vec::with_capacity(RANDOM_ROWS);
        let mut pads = Vec::with_capacity(RANDOM_ROWS);
        for _ in 0..RANDOM_ROWS {
            let mut null = || rng().is_multiple_of(RANDOM_NULL_EVERY);
            let (a, b, c) = (null(), null(), null());
            level.push((!a).then(|| (rng() % RANDOM_LEVELS) as i16));
            width.push((!b).then(|| (rng() % WIDTH_SPAN) as i32 - WIDTH_OFFSET));
            large.push((!c).then(|| i64::MAX - (rng() % LARGE_SPREAD) as i64));
            pads.push(pad);
            pad += 1;
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int16Array::from(level)),
                Arc::new(Int32Array::from(width)),
                Arc::new(Int64Array::from(large)),
                Arc::new(Int64Array::from(pads)),
            ],
        )
        .expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }
    if delete {
        let deleted = (0..pad)
            .filter(|p| p % RANDOM_DELETE_EVERY == 0)
            .map(lit)
            .collect::<Vec<_>>();
        w.delete(col("pad").in_list(deleted, false))
            .expect("delete");
        w.commit().expect("commit delete");
    }
    drop(w);
    (st, dir, cache_dir)
}

/// Every row of a result, each cell as a value of its type.
fn rows_of(st: &Supertable, sql: &str) -> Vec<Vec<ScalarValue>> {
    let batches = st
        .reader()
        .expect("reader")
        .query_sql(sql)
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    let mut rows = Vec::new();
    for batch in &batches {
        for row in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|column| ScalarValue::try_from_array(column, row).expect("cell"))
                    .collect(),
            );
        }
    }
    rows
}

/// `sql` with [`FORCE_SCAN`] added to its filter (or as its filter).
fn forced_scan(sql: &str) -> String {
    let (head, group) = match sql.split_once(" GROUP BY ") {
        Some((head, tail)) => (head, format!(" GROUP BY {tail}")),
        None => (sql, String::new()),
    };
    match head.split_once(" WHERE ") {
        Some((select, filter)) => format!("{select} WHERE {FORCE_SCAN} AND ({filter}){group}"),
        None => format!("{head} WHERE {FORCE_SCAN}{group}"),
    }
}

/// The queries the statistics now answer.
const STATISTICS_QUERIES: [&str; 12] = [
    "SELECT COUNT(*) FROM supertable WHERE level <> 0",
    "SELECT COUNT(*) FROM supertable WHERE level <> 9",
    "SELECT COUNT(*) FROM supertable WHERE level IN (1, 3)",
    "SELECT COUNT(*) FROM supertable WHERE level NOT IN (1, 3)",
    "SELECT COUNT(*) FROM supertable WHERE level <> 2 AND level >= 1",
    "SELECT level, COUNT(*) FROM supertable WHERE level <> 0 GROUP BY level ORDER BY level",
    "SELECT level, COUNT(*) FROM supertable WHERE level IN (2, 4) GROUP BY level ORDER BY level",
    "SELECT level, COUNT(*) FROM supertable WHERE level NOT IN (0, 1) GROUP BY level ORDER BY level",
    "SELECT SUM(level), COUNT(*), AVG(width), SUM(width), COUNT(width) FROM supertable",
    "SELECT SUM(width), SUM(width + 1), SUM(width + 7), SUM(width - 3), SUM(2 + width) FROM supertable",
    "SELECT AVG(large), COUNT(large), MIN(large), MAX(large) FROM supertable",
    "SELECT SUM(level - 1), SUM(level + 100) FROM supertable",
];

/// `sql` returns what the same statement forced to scan returns; `case`
/// names the table in a failure.
fn assert_matches_the_scan(st: &Supertable, sql: &str, case: &str) {
    let oracle = forced_scan(sql);
    assert!(
        !explain(st, &oracle).contains("EmptyRelation")
            && !explain(st, &oracle).contains("__statistics_groups"),
        "{oracle}: the oracle must scan"
    );
    let got = rows_of(st, sql);
    let want = rows_of(st, &oracle);
    assert_eq!(got.len(), want.len(), "{sql} ({case})");
    for (got, want) in got.iter().zip(&want) {
        for (got, want) in got.iter().zip(want) {
            match (got, want) {
                // An average from statistics divides the exact sum; the
                // scan's adds floats: they agree to rounding.
                (ScalarValue::Float64(Some(got)), ScalarValue::Float64(Some(want))) => assert!(
                    ((got - want) / want).abs() <= AVG_TOLERANCE,
                    "{sql} ({case}): {got} against {want}"
                ),
                _ => assert_eq!(got, want, "{sql} ({case})"),
            }
        }
    }
}

/// Sums under a cast beside sums with an offset: the offsets are split over
/// a new aggregate, and a cast output must stay itself there, not merge with
/// the uncast sum whose name it shares.
const CAST_BESIDE_OFFSET_QUERIES: [&str; 3] = [
    "SELECT SUM(width + 1), SUM(TRY_CAST(width AS TINYINT)) FROM supertable",
    "SELECT SUM(width + 1), SUM(CAST(width AS DOUBLE)) FROM supertable",
    "SELECT SUM(width - 3), SUM(TRY_CAST(width AS SMALLINT)) FROM supertable",
];

/// A cast sum beside an offset sum keeps its cast.
#[test]
fn a_cast_sum_beside_an_offset_sum_keeps_its_cast() {
    let (st, _dir, _cache_dir) = build_random_table(1, false);
    for sql in CAST_BESIDE_OFFSET_QUERIES {
        assert_matches_the_scan(&st, sql, "seed 1");
    }
}

/// An average over a decimal cast in a subquery is a decimal: it is left
/// to the scan, and answers as the scan does.
#[test]
fn an_average_over_a_decimal_cast_answers_as_the_scan() {
    let (st, _dir, _cache_dir) = build_random_table(1, false);
    let sql = "SELECT AVG(y) FROM (SELECT CAST(width AS DECIMAL(10, 2)) AS y FROM supertable)";
    let oracle = format!(
        "SELECT AVG(y) FROM (SELECT CAST(width AS DECIMAL(10, 2)) AS y FROM supertable WHERE {FORCE_SCAN})"
    );
    assert_eq!(rows_of(&st, sql), rows_of(&st, &oracle));
}

/// Each statistics answer equals the scan's, on several random tables, with
/// and without deletes; without deletes none of them scans the table.
#[test]
fn value_filters_widened_sums_and_offsets_match_the_scan() {
    for seed in [1u64, 2, 3] {
        for delete in [false, true] {
            let (st, _dir, _cache_dir) = build_random_table(seed, delete);
            for sql in STATISTICS_QUERIES {
                assert_matches_the_scan(&st, sql, &format!("seed {seed}, delete {delete}"));
                if !delete {
                    let plan = explain(&st, sql);
                    assert!(
                        !plan.contains("TableScan: supertable"),
                        "{sql}: every superfile must come from statistics:\n{plan}"
                    );
                }
            }
        }
    }
}

/// `AVG` of values whose sum overflows `i64` is answered from statistics,
/// exactly; `SUM` of them is left to the scan, which reports its own answer.
#[test]
fn a_sum_past_i64_answers_avg_and_leaves_sum_to_the_scan() {
    let (st, _dir, _cache_dir) = build_random_table(4, false);
    let avg_sql = "SELECT AVG(large) FROM supertable";
    let plan = explain(&st, avg_sql);
    assert!(
        !plan.contains("TableScan: supertable"),
        "AVG must come from statistics:\n{plan}"
    );
    // The exact mean, from the rows the scan reads one by one in i128.
    let batches = st
        .reader()
        .expect("reader")
        .query_sql("SELECT large FROM supertable WHERE large IS NOT NULL")
        .expect("rows");
    let (mut total, mut n) = (0i128, 0i128);
    for batch in &batches {
        let large = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("i64");
        for v in large.iter().flatten() {
            total += i128::from(v);
            n += 1;
        }
    }
    assert!(
        total > i128::from(i64::MAX),
        "the fixture's sum must overflow i64"
    );
    let exact = total as f64 / n as f64;
    let got = scalar_f64(&st, avg_sql);
    assert!(
        ((got - exact) / exact).abs() <= AVG_TOLERANCE,
        "AVG {got} against the exact {exact}"
    );
    let sum_sql = "SELECT SUM(large) FROM supertable";
    assert!(
        explain(&st, sum_sql).contains("TableScan: supertable"),
        "a sum past i64 is the scan's"
    );
}

/// `SUM(x - k)` over a column with nulls counts `k` once per value, not per
/// row; over a column with no values it is null.
#[test]
fn sum_minus_a_constant_skips_nulls() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, true),
    ]));
    let st = Supertable::create(
        SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("options"),
    )
    .expect("create");
    let mut w = st.writer().expect("writer");
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(10), None, Some(20), None])),
            Arc::new(Int32Array::from(vec![None::<i32>, None, None, None])),
        ],
    )
    .expect("batch");
    w.append(&batch).expect("append");
    w.commit().expect("commit");
    drop(w);
    let sql = "SELECT SUM(x - 5), SUM(x + 5) FROM supertable";
    assert_eq!(row_i64s(&st, sql), vec![20, 40]);
    assert!(!explain(&st, sql).contains("TableScan: supertable"));
    let empty = rows_of(&st, "SELECT SUM(y - 5) FROM supertable");
    assert_eq!(empty, vec![vec![ScalarValue::Int64(None)]]);
}

/// A value the filter rejects that no row holds rejects nothing, and `NOT IN`
/// a list holding a null keeps no row.
#[test]
fn absent_rejected_values_and_null_lists() {
    let (st, _dir, _cache_dir) = build_random_table(5, false);
    let all_values = scalar_i64(&st, "SELECT COUNT(level) FROM supertable");
    assert_eq!(
        scalar_i64(&st, "SELECT COUNT(*) FROM supertable WHERE level <> 77"),
        all_values
    );
    assert_eq!(
        scalar_i64(
            &st,
            "SELECT COUNT(*) FROM supertable WHERE level NOT IN (1, NULL)"
        ),
        0
    );
    assert!(
        rows_of(
            &st,
            "SELECT level, COUNT(*) FROM supertable WHERE level NOT IN (1, NULL) GROUP BY level"
        )
        .is_empty()
    );
}
