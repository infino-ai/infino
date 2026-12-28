// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Range index end to end, through the public API: a table that
//! range-indexes its numeric columns answers every range shape exactly as
//! the same rows in an unindexed table do — across several superfiles,
//! after a delete, after compaction, and after the connection is reopened.
//!
//! The unindexed table is the oracle: it answers by scanning. Every shape
//! the range index serves is here — a count (answered from the index alone),
//! a bucketed count (`COUNT(*) FILTER (WHERE range)` per bucket, likewise),
//! a range's rows, `BETWEEN`, two conjuncts folded into one interval, an
//! `ORDER BY ... LIMIT` the index serves in order, integer, float and date
//! columns — beside shapes it must leave to the scan: two columns, an `OR`.
//! A range-indexed column is found by its id, so a rename keeps its index
//! and a name dropped and reused for a new column does not inherit it.

use std::sync::Arc;

use arrow::{compute::cast, util::pretty::pretty_format_batches};
use arrow_array::{
    Array, Date32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, RecordBatch,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use datafusion::{
    logical_expr::LogicalPlanBuilder,
    prelude::{Expr, col, in_subquery, lit},
};
use infino::{
    ColumnIndex, ConnectOptions, Connection, FieldPatch, IndexSpec, OptimizeOptions, SchemaPatch,
    connect, connect_with, runtime_metrics::op_stats::with_op_stats,
};
use tempfile::TempDir;

/// The `seq` values a subquery predicate lists: some deleted, one past the
/// last row.
const SUBQUERY_SEQS: [i64; 4] = [3, 777, 4321, 999_999];
/// The name DataFusion gives a `VALUES` list's one column.
const VALUES_COLUMN: &str = "column1";
/// Rows in each committed superfile.
const ROWS_PER_FILE: i64 = 3000;
/// Superfiles each table is written as, one commit each.
const FILES: i64 = 4;
/// Superfiles of one row each in the one-row fixture.
const ONE_ROW_FILES: usize = 3;
/// Every this-many rows `qty` is null.
const QTY_NULL_EVERY: i64 = 17;
/// The first `day`: 2022-01-08 as days since the epoch.
const FIRST_DAY: i32 = 19_000;
/// Distinct days the rows spread over.
const DAYS: i64 = 365;
/// Width of one `price` bucket of the bucketed counts.
const PRICE_BUCKET: i64 = 50;
/// `price` buckets of the bucketed counts, from 0 up: past the greatest price.
const PRICE_BUCKETS: i64 = 21;
/// Width of one `qty` bucket of the bucketed counts.
const QTY_BUCKET: i32 = 25;
/// The bucketed counts' shared lower bound: `qty` above this.
const QTY_FLOOR: i32 = -100;
/// Past the greatest `qty`, where the last `qty` bucket ends.
const QTY_CEILING: i32 = 250;
/// Rows the delete removes: those with `seq` below this.
const DELETED_BELOW: i64 = 500;
/// Rows of the second superfile a later delete removes: more than half, so
/// their statistics are not read and that superfile is left to the scan.
const MOST_OF_A_FILE: i64 = 2000;
/// The physical operator a scan's rows pass through when a filter is
/// checked on them; a count the range index answers has none.
const FILTER_OPERATOR: &str = "FilterExec";

/// The shapes both tables answer, `{t}` standing for the table. Each is
/// ordered so its rows compare as text, and a top-k selects only the sort
/// column, as rows tied on it may come back in either order — unless a
/// later key (`seq`, unique) breaks the ties, which then must pick the same
/// rows from among them.
const QUERIES: &[&str] = &[
    "SELECT count(*) AS n FROM {t} WHERE qty > 100",
    "SELECT count(*) AS n FROM {t} WHERE qty >= -10 AND qty < 10",
    "SELECT count(*) AS n FROM {t} WHERE qty BETWEEN -5 AND 5",
    "SELECT count(*) AS n FROM {t} WHERE qty = 7",
    "SELECT count(*) AS n FROM {t} WHERE qty < -1000",
    "SELECT count(*) AS n FROM {t} WHERE 100 < qty",
    "SELECT count(*) AS n FROM {t} WHERE seq >= 1000 AND seq < 1100",
    "SELECT count(*) AS n FROM {t} WHERE price > 990.5",
    "SELECT seq FROM {t} WHERE price > 990.5 ORDER BY seq",
    "SELECT seq FROM {t} WHERE price BETWEEN 100 AND 101 ORDER BY seq",
    "SELECT seq, qty FROM {t} WHERE qty = 0 ORDER BY seq",
    "SELECT qty FROM {t} WHERE qty > 200 ORDER BY qty LIMIT 10",
    "SELECT qty FROM {t} WHERE qty < -200 ORDER BY qty DESC LIMIT 10",
    "SELECT price FROM {t} WHERE price < 50 ORDER BY price DESC LIMIT 5",
    "SELECT qty FROM {t} ORDER BY qty LIMIT 3",
    "SELECT seq FROM {t} WHERE day >= DATE '2022-06-01' AND day < DATE '2022-06-03' ORDER BY seq",
    "SELECT sum(seq) AS s FROM {t} WHERE qty > 0 AND price > 500",
    "SELECT count(*) AS n FROM {t} WHERE qty > 240 OR price < 1",
    "SELECT seq FROM {t} WHERE qty > 240 AND seq < 3000 ORDER BY seq",
    BUCKETED_QTY,
    "SELECT count(*) FILTER (WHERE qty < 0) AS low, count(*) FILTER (WHERE qty >= 0 AND qty < 200) AS high FROM {t} WHERE qty > -200",
    "SELECT count(*) AS n, count(*) FILTER (WHERE qty > 100) AS big FROM {t} WHERE qty > 0",
    BUCKETED_DAY,
    BUCKETED_WITH_TOTAL,
    "SELECT count(*) FILTER (WHERE price < 250) AS a, count(*) FILTER (WHERE price >= 250 AND price < 750.5) AS b, count(*) FILTER (WHERE price >= 750.5) AS c FROM {t}",
    // A histogram: buckets sharing their bounds, counted in one pass.
    "SELECT count(*) FILTER (WHERE qty >= -250 AND qty < -200) AS q0, count(*) FILTER (WHERE qty >= -200 AND qty < -150) AS q1, count(*) FILTER (WHERE qty >= -150 AND qty < -100) AS q2, count(*) FILTER (WHERE qty >= -100 AND qty < -50) AS q3, count(*) FILTER (WHERE qty >= -50 AND qty < 0) AS q4, count(*) FILTER (WHERE qty >= 0 AND qty < 50) AS q5, count(*) FILTER (WHERE qty >= 50 AND qty < 100) AS q6, count(*) FILTER (WHERE qty >= 100 AND qty < 150) AS q7, count(*) FILTER (WHERE qty >= 150 AND qty < 200) AS q8, count(*) FILTER (WHERE qty >= 200 AND qty < 250) AS q9 FROM {t}",
    "SELECT count(*) FILTER (WHERE day >= DATE '2022-06-01' AND day < DATE '2022-06-02') AS d1, count(*) FILTER (WHERE day >= DATE '2022-06-02' AND day < DATE '2022-06-03') AS d2, count(*) FILTER (WHERE day >= DATE '2022-06-03' AND day < DATE '2022-06-04') AS d3, count(*) FILTER (WHERE day >= DATE '2022-06-04' AND day < DATE '2022-06-05') AS d4, count(*) FILTER (WHERE day >= DATE '2022-06-05' AND day < DATE '2022-06-06') AS d5 FROM {t}",
    "SELECT count(*) FILTER (WHERE qty > 0) AS a, count(*) FILTER (WHERE price > 500) AS b FROM {t} WHERE seq < 6000",
    "SELECT count(*) FILTER (WHERE qty > 0) AS a, count(*) FILTER (WHERE qty > 100 OR qty < -100) AS b FROM {t}",
    TIE_BROKEN_TOP_K,
    ONE_FILTERED_COUNT,
    "SELECT count(*) FILTER (WHERE seq % 7 = 0) AS n FROM {t} WHERE qty > 0",
    "SELECT count(*) FILTER (WHERE qty > 100) AS n FROM {t} WHERE seq % 7 = 0",
    "SELECT seq, qty FROM {t} WHERE qty < -200 ORDER BY qty DESC, seq DESC LIMIT 7",
    "SELECT seq, price AS price FROM {t} WHERE price > 900 ORDER BY price ASC NULLS LAST, seq ASC NULLS LAST LIMIT 10",
    "SELECT seq, qty FROM {t} WHERE qty BETWEEN 240 AND 249 ORDER BY qty DESC, seq LIMIT 30",
    // Counts of a column's present rows reach the aggregate rewrite: the
    // statistics answer them, the range index when those can't.
    "SELECT count(*) AS n FROM {t} WHERE qty IS NOT NULL",
    "SELECT count(*) AS n FROM {t} WHERE price IS NOT NULL",
    "SELECT count(*) AS n FROM {t} WHERE qty IS NOT NULL AND qty > 100",
    "SELECT count(*) AS n FROM {t} WHERE qty IS NOT NULL AND qty >= -100 AND qty < 100",
    QTY_PRESENT_AGGREGATES,
    "SELECT seq, qty FROM {t} WHERE qty IS NOT NULL ORDER BY qty DESC NULLS LAST, seq LIMIT 7",
    "SELECT seq, qty FROM {t} WHERE qty IS NOT NULL ORDER BY qty ASC NULLS FIRST, seq LIMIT 7",
];

/// A top-k whose sort column ties on many rows (`qty` repeats every 500
/// rows), the ties broken by `seq`: a paged search's sort.
const TIE_BROKEN_TOP_K: &str =
    "SELECT seq, qty FROM {t} WHERE qty > 200 ORDER BY qty, seq LIMIT 10";
/// Most rows a tie-broken top-k over the range index may read: the first
/// `qty` above 200 holds the 10 answer rows and a few dozen ties.
const TIE_BROKEN_TOP_K_MAX_ROWS: f64 = 100.0;
/// Fewest rows a scan of `qty > 200` reads with no index: every row the
/// range holds (49 values, about 22 live rows each).
const TIE_BROKEN_TOP_K_SCAN_MIN_ROWS: f64 = 500.0;
/// Where an analyzed plan names the scan, and how it counts what it read.
const SCAN_OPERATOR: &str = "DataSourceExec";
const OUTPUT_ROWS: &str = "output_rows=";
/// How a scan of the rows a top-k handed it says how many it read: `reads 3 handed rows`.
const HANDED_READ: &str = "reads ";
const HANDED_ROWS: &str = " handed rows";

/// A bucketed range aggregation in one statement, its buckets overlapping
/// as a range aggregation's may.
const BUCKETED_QTY: &str = "SELECT count(*) FILTER (WHERE qty < -100) AS a, count(*) FILTER (WHERE qty >= -100 AND qty < 0) AS b, count(*) FILTER (WHERE qty >= 0 AND qty < 100) AS c, count(*) FILTER (WHERE qty >= 50) AS d FROM {t}";
/// Date buckets, quarter by quarter.
const BUCKETED_DAY: &str = "SELECT count(*) FILTER (WHERE day < DATE '2022-04-01') AS q1, count(*) FILTER (WHERE day >= DATE '2022-04-01' AND day < DATE '2022-07-01') AS q2, count(*) FILTER (WHERE day >= DATE '2022-07-01') AS rest FROM {t}";
/// Buckets beside the whole table's count, under a `WHERE` that holds every
/// row: a search request's range aggregation and its hit total together.
const BUCKETED_WITH_TOTAL: &str = "SELECT count(*) AS total, count(*) FILTER (WHERE price < 250) AS a, count(*) FILTER (WHERE price >= 250 AND price < 500) AS b, count(*) FILTER (WHERE price >= 500) AS c FROM {t} WHERE 1=1";
/// How a physical plan shows a count that checks no filter of its own (the
/// output keeps the name the filtered count gave it).
const UNFILTERED_COUNT: &str = "aggr=[count(1) as ";
/// One count with a filter on no range-indexed column: a search's hit total.
const ONE_FILTERED_COUNT: &str = "SELECT count(*) FILTER (WHERE seq % 7 = 0) AS n FROM {t}";
/// The `qty` a lone filtered count over the nullable column compares
/// against: a range the index answers.
const NULLABLE_QTY_BOUND: i32 = 100;
/// The divisor of a lone filtered count's predicate over the nullable
/// column that no index answers, so its plan shows the rewrite.
const NULLABLE_QTY_DIVISOR: i32 = 7;
/// A `WHERE` no row passes (`seq` is never negative): a count over empty
/// input.
const NO_ROWS: &str = "WHERE seq < 0";
/// How a plan shows an aggregate that checks its own filter on each row; a
/// bucketed count the range index answers has none.
const BUCKET_FILTER: &str = "FILTER (WHERE";
/// Where a logical plan reads the table; a count the statistics answer has
/// none.
const LOGICAL_SCAN: &str = "TableScan";
/// How a logical plan shows a count from the range index: a scan that reads
/// no column and holds the whole filter.
const INDEX_COUNT: &str = "projection=[], full_filters=";
/// A count of the rows a nullable column holds a value in.
const QTY_PRESENT: &str = "SELECT count(*) FROM {t} WHERE qty IS NOT NULL";
/// The same beside a range on the column, which already leaves out nulls.
const QTY_PRESENT_IN_RANGE: &str = "SELECT count(*) FROM {t} WHERE qty IS NOT NULL AND qty > 100";
/// Aggregates the `IS NOT NULL` changes none of: each skips nulls. (A `SUM`
/// of the `Int32` column reads as a sum of its cast, which no statistic
/// answers, filtered or not.)
const QTY_PRESENT_AGGREGATES: &str = "SELECT count(*) AS n, min(qty) AS lo, max(qty) AS hi, avg(qty) AS a FROM {t} WHERE qty IS NOT NULL";

/// The shapes both tables answer once `qty` is renamed `amount` and a new
/// `qty` is added: the range index follows `amount`, and the new `qty`
/// holds only the rows written after it.
const RENAMED_QUERIES: &[&str] = &[
    "SELECT count(*) AS n FROM {t} WHERE amount > 100",
    "SELECT count(*) AS n FROM {t} WHERE qty > 100",
    "SELECT count(*) AS n FROM {t} WHERE qty BETWEEN -5 AND 5",
    "SELECT seq FROM {t} WHERE qty BETWEEN -5 AND 5 ORDER BY seq",
    "SELECT amount FROM {t} WHERE amount > 200 ORDER BY amount LIMIT 10",
    "SELECT qty FROM {t} WHERE qty < -150 ORDER BY qty LIMIT 10",
];

/// The shapes both tables answer once `day` is retyped from days to
/// nanoseconds and `qty` widened to `Int64`. A superfile written before
/// keys `day` by days, which a nanosecond bound must not be read against.
const RETYPED_QUERIES: &[&str] = &[
    "SELECT count(*) AS n FROM {t} WHERE day >= TIMESTAMP '2022-06-01 00:00:00'",
    "SELECT seq FROM {t} WHERE day = TIMESTAMP '2022-01-08 00:00:00' ORDER BY seq",
    "SELECT seq FROM {t} WHERE day >= TIMESTAMP '2022-06-01 00:00:00' AND day < TIMESTAMP '2022-06-03 00:00:00' ORDER BY seq",
    "SELECT day FROM {t} WHERE day > TIMESTAMP '2022-03-01 00:00:00' ORDER BY day LIMIT 10",
    "SELECT day FROM {t} ORDER BY day DESC LIMIT 5",
    "SELECT count(*) AS n FROM {t} WHERE qty > 100",
    "SELECT qty FROM {t} WHERE qty < -200 ORDER BY qty DESC LIMIT 10",
];
/// Nanoseconds in a day.
const NANOS_PER_DAY: i64 = 86_400_000_000_000;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("qty", DataType::Int32, true),
        Field::new("price", DataType::Float64, false),
        Field::new("day", DataType::Date32, false),
    ]))
}

/// A predicate over `qty` in SQL, beside whether it holds for a row's `qty`.
type QtyPredicate = (String, fn(Option<i32>) -> bool);

/// Row `seq`'s `qty`: spread over `-250..250`, null every
/// [`QTY_NULL_EVERY`] rows.
fn qty_of(seq: i64) -> Option<i32> {
    (seq % QTY_NULL_EVERY != 0).then(|| ((seq * 37) % 500 - 250) as i32)
}

/// Rows `first..first + ROWS_PER_FILE`: `qty` spread over `-250..250` with
/// nulls, `price` over `0..1000`, `day` over a year — none of them in the
/// order the rows arrive.
fn rows(first: i64) -> RecordBatch {
    let seq: Vec<i64> = (first..first + ROWS_PER_FILE).collect();
    let qty: Vec<Option<i32>> = seq.iter().map(|i| qty_of(*i)).collect();
    let price: Vec<f64> = seq
        .iter()
        .map(|i| ((i * 7919) % 10_000) as f64 / 10.0)
        .collect();
    let day: Vec<i32> = seq
        .iter()
        .map(|i| FIRST_DAY + ((i * 13) % DAYS) as i32)
        .collect();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(seq)),
            Arc::new(Int32Array::from(qty)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Date32Array::from(day)),
        ],
    )
    .expect("batch")
}

/// The two tables, each written as [`FILES`] superfiles of the same rows.
fn create(db: &Connection) {
    let plain = db
        .create_table("plain", schema(), IndexSpec::new())
        .expect("create plain");
    let ranged = db
        .create_table(
            "ranged",
            schema(),
            IndexSpec::new()
                .range("seq")
                .range("qty")
                .range("price")
                .range("day"),
        )
        .expect("create ranged");
    for file in 0..FILES {
        let batch = rows(file * ROWS_PER_FILE);
        plain.append(&batch, None).expect("append plain");
        ranged.append(&batch, None).expect("append ranged");
    }
}

/// `query` on `table`, as text.
fn answer(db: &Connection, query: &str, table: &str) -> String {
    let batches = db
        .query_sql(&query.replace("{t}", table))
        .unwrap_or_else(|e| panic!("{query} on {table}: {e}"));
    pretty_format_batches(&batches).expect("format").to_string()
}

/// The counts `query` on `table` returns, one per row it keeps.
fn counts(db: &Connection, query: &str, table: &str) -> Vec<i64> {
    let batches = db
        .query_sql(&query.replace("{t}", table))
        .unwrap_or_else(|e| panic!("{query} on {table}: {e}"));
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 count")
                .values()
                .to_vec()
        })
        .collect()
}

/// The rows the scan of an analyzed plan read (its `output_rows`, which
/// DataFusion prints as `24` or `1.00 K`). Rows a top-k handed the scan are
/// read at once, which the scan's line says instead.
fn scan_rows(plan: &str) -> f64 {
    if let Some(handed) = plan
        .split(HANDED_READ)
        .nth(1)
        .filter(|rest| rest.contains(HANDED_ROWS))
    {
        let number: String = handed.chars().take_while(char::is_ascii_digit).collect();
        return number.parse::<f64>().expect("a handed row count");
    }
    let scan = &plan[plan.find(SCAN_OPERATOR).expect("the plan has a scan")..];
    let count =
        &scan[scan.find(OUTPUT_ROWS).expect("the scan counts its rows") + OUTPUT_ROWS.len()..];
    let count = &count[..count.find(',').expect("the count ends")];
    let (number, scale) = match count.split_once(' ') {
        Some((number, "K")) => (number, 1e3),
        Some((number, "M")) => (number, 1e6),
        _ => (count, 1.0),
    };
    number.parse::<f64>().expect("a row count") * scale
}

/// Rows `count_where` reads counting `qty`'s and `price`'s present rows on
/// `table`: none when the statistics or the range index count them.
fn present_count_rows_read(db: &Connection, table: &str) -> u64 {
    let (counts, stats) = with_op_stats(|| {
        db.open_table(table)
            .expect("open")
            .count_where(&[col("qty").is_not_null(), col("price").is_not_null()])
    });
    counts.unwrap_or_else(|e| panic!("count_where on {table}: {e}"));
    stats.rows_materialized
}

/// Every one of `queries`' answers from both tables, the same.
fn assert_same_answers(db: &Connection, queries: &[&str], when: &str) {
    for query in queries {
        assert_eq!(
            answer(db, query, "ranged"),
            answer(db, query, "plain"),
            "{when}: {query}"
        );
    }
    assert_same_counts(db, when);
}

/// `COUNT(*) FILTER (WHERE p)` of each of `predicates` (SQL) on the plain
/// table, which counts by scanning: the oracle of a `count_where`.
fn filtered_counts(db: &Connection, predicates: &[String]) -> Vec<u64> {
    let sql = format!(
        "SELECT {} FROM plain",
        predicates
            .iter()
            .map(|p| format!("count(*) FILTER (WHERE {p})"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let batches = db.query_sql(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    (0..predicates.len())
        .map(|i| {
            let counts = batches[0]
                .column(i)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 count");
            u64::try_from(counts.value(0)).expect("a count")
        })
        .collect()
}

/// `count_where` on both tables, and the same counts as SQL `COUNT(*) FILTER`
/// statements on the plain table: ranges the index counts, a `true`, a
/// conjunct that simplifies away, and shapes it must leave to the aggregate.
fn assert_same_counts(db: &Connection, when: &str) {
    let predicates = [
        (lit(true), "true"),
        (col("qty").gt(lit(100)), "qty > 100"),
        (
            lit(1).eq(lit(1)).and(col("price").gt(lit(500.0))),
            "1 = 1 AND price > 500.0",
        ),
        (
            col("price")
                .gt_eq(lit(250))
                .and(col("price").lt(lit(750.5))),
            "price >= 250 AND price < 750.5",
        ),
        (col("seq").lt(lit(1000i64)), "seq < 1000"),
        (
            col("qty").gt(lit(240)).or(col("price").lt(lit(1.0))),
            "qty > 240 OR price < 1.0",
        ),
        (
            col("qty").gt(lit(0)).and(col("price").gt(lit(500.0))),
            "qty > 0 AND price > 500.0",
        ),
    ];
    let exprs: Vec<_> = predicates.iter().map(|(expr, _)| expr.clone()).collect();
    let sql = format!(
        "SELECT {} FROM plain",
        predicates
            .iter()
            .map(|(_, sql)| format!("count(*) FILTER (WHERE {sql})"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let batches = db.query_sql(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let expected: Vec<u64> = (0..predicates.len())
        .map(|i| {
            let column = batches[0].column(i);
            let counts = column
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 count");
            u64::try_from(counts.value(0)).expect("a count")
        })
        .collect();
    for table in ["ranged", "plain"] {
        let counts = db
            .open_table(table)
            .expect("open")
            .count_where(&exprs)
            .unwrap_or_else(|e| panic!("{when}: count_where on {table}: {e}"));
        assert_eq!(counts, expected, "{when}: count_where on {table}");
    }

    // Only shapes the range index counts, so the counts come from it: a
    // column's present rows (`qty` is null every few rows, `price` never),
    // alone and beside a range on the same column.
    let indexed = [
        (col("qty").is_not_null(), "qty IS NOT NULL"),
        (
            col("qty").is_not_null().and(col("qty").gt(lit(100))),
            "qty IS NOT NULL AND qty > 100",
        ),
        (col("price").is_not_null(), "price IS NOT NULL"),
        (col("seq").lt(lit(1000i64)), "seq < 1000"),
    ];
    let exprs: Vec<_> = indexed.iter().map(|(expr, _)| expr.clone()).collect();
    let sql = format!(
        "SELECT {} FROM plain",
        indexed
            .iter()
            .map(|(_, sql)| format!("count(*) FILTER (WHERE {sql})"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let batches = db.query_sql(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let expected: Vec<u64> = (0..indexed.len())
        .map(|i| {
            let counts = batches[0]
                .column(i)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 count");
            u64::try_from(counts.value(0)).expect("a count")
        })
        .collect();
    for table in ["ranged", "plain"] {
        let counts = db
            .open_table(table)
            .expect("open")
            .count_where(&exprs)
            .unwrap_or_else(|e| panic!("{when}: count_where of present rows on {table}: {e}"));
        assert_eq!(
            counts, expected,
            "{when}: count_where of present rows on {table}"
        );
    }

    // A histogram's buckets, one interval each on one column, counted in one
    // pass: adjacent buckets, buckets beside a lower bound they share and
    // the column's IS NOT NULL, and buckets that skip, overlap, hold one
    // value or lie past every row.
    let price_buckets: Vec<(Expr, String)> = (0..PRICE_BUCKETS)
        .map(|i| {
            let (lo, hi) = (i * PRICE_BUCKET, (i + 1) * PRICE_BUCKET);
            (
                col("price")
                    .gt_eq(lit(lo as f64))
                    .and(col("price").lt(lit(hi as f64))),
                format!("price >= {lo} AND price < {hi}"),
            )
        })
        .collect();
    // From two buckets under the floor's, which the shared bound empties.
    let qty_buckets: Vec<(Expr, String)> = (QTY_FLOOR / QTY_BUCKET - 2..QTY_CEILING / QTY_BUCKET)
        .map(|i| {
            let (lo, hi) = (i * QTY_BUCKET, (i + 1) * QTY_BUCKET);
            (
                col("qty")
                    .is_not_null()
                    .and(col("qty").gt(lit(QTY_FLOOR)))
                    .and(col("qty").gt_eq(lit(lo)))
                    .and(col("qty").lt(lit(hi))),
                format!("qty IS NOT NULL AND qty > {QTY_FLOOR} AND qty >= {lo} AND qty < {hi}"),
            )
        })
        .collect();
    let seq_buckets: Vec<(Expr, String)> = vec![
        (col("seq").lt(lit(50i64)), "seq < 50".into()),
        (col("seq").eq(lit(777i64)), "seq = 777".into()),
        (
            col("seq").between(lit(100i64), lit(2500i64)),
            "seq BETWEEN 100 AND 2500".into(),
        ),
        (
            col("seq")
                .gt(lit(2000i64))
                .and(col("seq").lt_eq(lit(6000i64))),
            "seq > 2000 AND seq <= 6000".into(),
        ),
        (col("seq").gt_eq(lit(999_999i64)), "seq >= 999999".into()),
    ];
    for buckets in [price_buckets, qty_buckets, seq_buckets] {
        let (exprs, sqls): (Vec<Expr>, Vec<String>) = buckets.into_iter().unzip();
        let expected = filtered_counts(db, &sqls);
        for table in ["ranged", "plain"] {
            let counts = db
                .open_table(table)
                .expect("open")
                .count_where(&exprs)
                .unwrap_or_else(|e| panic!("{when}: count_where of buckets on {table}: {e}"));
            assert_eq!(
                counts, expected,
                "{when}: count_where of buckets on {table}: {sqls:?}"
            );
        }
    }

    // A predicate that reads another relation, which no FILTER clause can
    // hold, beside one the index counts.
    // A subquery's plan ends in the projection of its one column, as SQL
    // plans `seq IN (SELECT ...)`.
    let listed =
        LogicalPlanBuilder::values(SUBQUERY_SEQS.iter().map(|seq| vec![lit(*seq)]).collect())
            .and_then(|values| values.project(vec![col(VALUES_COLUMN)]))
            .and_then(|values| values.build())
            .expect("values");
    let with_subquery = [
        in_subquery(col("seq"), Arc::new(listed)),
        col("qty").gt(lit(100)),
    ];
    let listed_sql = SUBQUERY_SEQS
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT count(*) FILTER (WHERE seq IN ({listed_sql})), count(*) FILTER (WHERE qty > 100) FROM plain"
    );
    let batches = db.query_sql(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let expected: Vec<u64> = (0..with_subquery.len())
        .map(|i| {
            let counts = batches[0]
                .column(i)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 count");
            u64::try_from(counts.value(0)).expect("a count")
        })
        .collect();
    for table in ["ranged", "plain"] {
        let counts = db
            .open_table(table)
            .expect("open")
            .count_where(&with_subquery)
            .unwrap_or_else(|e| panic!("{when}: count_where with a subquery on {table}: {e}"));
        assert_eq!(
            counts, expected,
            "{when}: count_where with a subquery on {table}"
        );
    }
}

/// A connection at `path` whose SQL scans read no decoded-column cache: the
/// tests below read the plan's scan, and a repeated statement would otherwise
/// read the columns the cache kept from earlier ones.
fn connect_pinned(path: &str) -> Connection {
    connect_with(path, ConnectOptions::new().without_decoded_columns()).expect("connect")
}

#[test]
fn a_range_indexed_table_answers_as_a_scan_does_through_deletes_compaction_and_reopen() {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().to_str().expect("utf-8 path");
    let db = connect_pinned(path);
    create(&db);
    assert_same_answers(&db, QUERIES, "after load");

    // A count over a range-indexed column reads no row to check the range,
    // on an integer and on a float column alike. The integer is `seq`, whose
    // file holds a distinct value per row: `qty`'s 500 values fit the exact
    // value table, so the plain table counts a range of them from its
    // statistics too, and only a column past that table shows the scan the
    // index saves.
    for query in [
        "EXPLAIN SELECT count(*) FROM {t} WHERE seq >= 100 AND seq < 2000",
        "EXPLAIN SELECT count(*) FROM {t} WHERE price > 990.5",
    ] {
        assert!(
            answer(&db, query, "plain").contains(FILTER_OPERATOR),
            "{query}"
        );
        assert!(
            !answer(&db, query, "ranged").contains(FILTER_OPERATOR),
            "{query}"
        );
    }
    // A count of a column's present rows is that column's count, answered
    // from each superfile's null count on either table: with no delete yet,
    // no row is read at all. Beside a range on the column, the `IS NOT NULL`
    // narrows nothing, and the range is counted without checking a row.
    for table in ["plain", "ranged"] {
        for query in [QTY_PRESENT, QTY_PRESENT_AGGREGATES] {
            let plan = answer(&db, &format!("EXPLAIN {query}"), table);
            assert!(
                !plan.contains(FILTER_OPERATOR) && !plan.contains(LOGICAL_SCAN),
                "{table}: {plan}"
            );
        }
        assert_eq!(
            present_count_rows_read(&db, table),
            0,
            "after load: {table}"
        );
    }
    let plan = answer(&db, &format!("EXPLAIN {QTY_PRESENT_IN_RANGE}"), "ranged");
    assert!(!plan.contains(FILTER_OPERATOR), "{plan}");
    // Nor does a bucketed one check any bucket's range on a row.
    for bucketed in [BUCKETED_QTY, BUCKETED_DAY, BUCKETED_WITH_TOTAL] {
        let query = format!("EXPLAIN {bucketed}");
        assert!(
            answer(&db, &query, "plain").contains(BUCKET_FILTER),
            "{query}"
        );
        let ranged = answer(&db, &query, "ranged");
        assert!(
            !ranged.contains(BUCKET_FILTER) && !ranged.contains(FILTER_OPERATOR),
            "{query}: {ranged}"
        );
    }
    // A lone filtered count is a count over a filter the scan takes, on
    // either table: the aggregate checks no filter of its own on each row.
    // It counts what the same filter in the `WHERE` counts.
    for table in ["plain", "ranged"] {
        let plan = answer(&db, &format!("EXPLAIN {ONE_FILTERED_COUNT}"), table);
        assert!(plan.contains(UNFILTERED_COUNT), "{table}: {plan}");
        for (filtered, plain) in [
            (
                ONE_FILTERED_COUNT,
                "SELECT count(*) AS n FROM {t} WHERE seq % 7 = 0",
            ),
            (
                "SELECT count(*) FILTER (WHERE seq % 7 = 0) AS n FROM {t} WHERE qty > 0",
                "SELECT count(*) AS n FROM {t} WHERE qty > 0 AND seq % 7 = 0",
            ),
        ] {
            assert_eq!(
                answer(&db, filtered, table),
                answer(&db, plain, table),
                "{table}: {filtered}"
            );
        }
    }
    // A top-k broken by a later key reads the rows up to the cutoff from the
    // range index, ties included, not every row of the range.
    let query = format!("EXPLAIN ANALYZE {TIE_BROKEN_TOP_K}");
    let plain_rows = scan_rows(&answer(&db, &query, "plain"));
    let ranged_rows = scan_rows(&answer(&db, &query, "ranged"));
    assert!(
        plain_rows >= TIE_BROKEN_TOP_K_SCAN_MIN_ROWS,
        "{query}: the plain scan read {plain_rows} rows"
    );
    assert!(
        ranged_rows <= TIE_BROKEN_TOP_K_MAX_ROWS,
        "{query}: the indexed scan read {ranged_rows} rows"
    );

    for table in ["plain", "ranged"] {
        db.open_table(table)
            .expect("open")
            .delete(col("seq").lt(lit(DELETED_BELOW)))
            .expect("delete");
    }
    assert_same_answers(&db, QUERIES, "after a delete");
    // The deleted rows' statistics correct the null counts: still no scan.
    for table in ["plain", "ranged"] {
        let plan = answer(&db, &format!("EXPLAIN {QTY_PRESENT}"), table);
        assert!(!plan.contains(LOGICAL_SCAN), "{table}: {plan}");
        assert_eq!(
            present_count_rows_read(&db, table),
            0,
            "after a delete: {table}"
        );
    }

    // Past half a superfile, its deleted rows' statistics are not read: the
    // range index counts that superfile's present rows, the statistics the
    // rest, and the plain table scans it.
    for table in ["plain", "ranged"] {
        db.open_table(table)
            .expect("open")
            .delete(
                col("seq")
                    .gt_eq(lit(ROWS_PER_FILE))
                    .and(col("seq").lt(lit(ROWS_PER_FILE + MOST_OF_A_FILE))),
            )
            .expect("delete");
    }
    for query in [QTY_PRESENT, QTY_PRESENT_AGGREGATES] {
        assert_eq!(
            answer(&db, query, "ranged"),
            answer(&db, query, "plain"),
            "{query}"
        );
    }
    let plan = answer(&db, &format!("EXPLAIN {QTY_PRESENT}"), "ranged");
    assert!(
        plan.contains(INDEX_COUNT) && !plan.contains(FILTER_OPERATOR),
        "{plan}"
    );
    assert_eq!(present_count_rows_read(&db, "ranged"), 0, "ranged");
    // The plain table has no index to count from: the count scans, and the
    // op stats see it.
    assert!(present_count_rows_read(&db, "plain") > 0, "plain");

    for table in ["plain", "ranged"] {
        db.open_table(table)
            .expect("open")
            .optimize(&OptimizeOptions::default())
            .expect("optimize");
    }
    assert_same_answers(&db, QUERIES, "after compaction");

    drop(db);
    let reopened = connect_pinned(path);
    assert_same_answers(&reopened, QUERIES, "after a reopen");
}

/// A lone filtered count over a nullable column, under a `HAVING` over the
/// count, counts the rows its predicate holds for — a null `qty` in none of
/// them, unless the predicate asks for nulls — whether the count is a range
/// the index answers or a filter the scan checks, and over empty input
/// counts zero: the `HAVING` keeps the one row at its count and drops it
/// above.
#[test]
fn a_lone_filtered_count_over_a_nullable_column_under_a_having_counts_the_rows_it_holds_for() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create(&db);
    let predicates: [QtyPredicate; 4] = [
        (format!("qty > {NULLABLE_QTY_BOUND}"), |qty| {
            qty.is_some_and(|value| value > NULLABLE_QTY_BOUND)
        }),
        (format!("NOT (qty > {NULLABLE_QTY_BOUND})"), |qty| {
            qty.is_some_and(|value| value <= NULLABLE_QTY_BOUND)
        }),
        (format!("qty % {NULLABLE_QTY_DIVISOR} = 0"), |qty| {
            qty.is_some_and(|value| value % NULLABLE_QTY_DIVISOR == 0)
        }),
        ("qty IS NULL".to_string(), |qty| qty.is_none()),
    ];
    for (predicate, holds) in &predicates {
        let held = (0..FILES * ROWS_PER_FILE)
            .filter(|seq| holds(qty_of(*seq)))
            .count();
        let held = i64::try_from(held).expect("a count");
        assert!(held > 0, "{predicate} holds for no row");
        let count = format!("count(*) FILTER (WHERE {predicate})");
        for table in ["plain", "ranged"] {
            for (input, expected) in [("", held), (NO_ROWS, 0)] {
                let select = format!("SELECT {count} AS n FROM {{t}} {input}");
                let kept = format!("{select} HAVING {count} >= {expected}");
                assert_eq!(counts(&db, &kept, table), [expected], "{table}: {kept}");
                let dropped = format!("{select} HAVING {count} > {expected}");
                assert!(
                    counts(&db, &dropped, table).is_empty(),
                    "{table}: {dropped}"
                );
            }
        }
    }
    // The `HAVING` leaves the count for the rewrite: under it, a predicate
    // no index answers is a filter the scan takes, not the aggregate's own.
    let count = format!("count(*) FILTER (WHERE qty % {NULLABLE_QTY_DIVISOR} = 0)");
    let query = format!("EXPLAIN SELECT {count} AS n FROM {{t}} HAVING {count} > 0");
    for table in ["plain", "ranged"] {
        let plan = answer(&db, &query, table);
        assert!(plan.contains(UNFILTERED_COUNT), "{table}: {plan}");
    }
}

#[test]
fn a_range_index_follows_its_column_through_a_rename_and_not_into_a_reused_name() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create(&db);
    for table in ["plain", "ranged"] {
        let before = db
            .apply_schema(table, &SchemaPatch::new(vec![]), None)
            .expect("read the schema");
        let qty = before.id_of("qty").expect("qty");
        db.apply_schema(
            table,
            &SchemaPatch::new(vec![FieldPatch::named("amount").with_id(qty)]),
            None,
        )
        .expect("rename qty");
        let mut new_qty = FieldPatch::named("qty").with_type(DataType::Int32);
        if table == "ranged" {
            new_qty = new_qty.with_index(ColumnIndex::Range);
        }
        let after = db
            .apply_schema(table, &SchemaPatch::new(vec![new_qty]), None)
            .expect("add a new qty");
        assert_ne!(after.id_of("qty"), Some(qty), "a new column takes a new id");
    }
    // One more superfile, with values in both columns.
    let first = FILES * ROWS_PER_FILE;
    let old = rows(first);
    let new_qty: Int32Array = (first..first + ROWS_PER_FILE)
        .map(|i| Some(((i * 11) % 400 - 200) as i32))
        .collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("amount", DataType::Int32, true),
        Field::new("price", DataType::Float64, false),
        Field::new("day", DataType::Date32, false),
        Field::new("qty", DataType::Int32, true),
    ]));
    let mut columns = old.columns().to_vec();
    columns.push(Arc::new(new_qty) as Arc<dyn Array>);
    let batch = RecordBatch::try_new(schema, columns).expect("batch");
    for table in ["plain", "ranged"] {
        db.open_table(table)
            .expect("open")
            .append(&batch, None)
            .expect("append");
    }
    assert_same_answers(&db, RENAMED_QUERIES, "after a rename and a reused name");
}

#[test]
fn a_range_index_written_before_a_retype_answers_only_where_its_keys_still_hold() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect_pinned(dir.path().to_str().expect("utf-8 path"));
    create(&db);
    let retype = SchemaPatch::new(vec![
        FieldPatch::named("day").with_type(DataType::Timestamp(TimeUnit::Nanosecond, None)),
        FieldPatch::named("qty").with_type(DataType::Int64),
    ]);
    for table in ["plain", "ranged"] {
        db.apply_schema(table, &retype, None).expect("retype");
    }
    assert_same_answers(&db, RETYPED_QUERIES, "after a retype");
    // A wider integer keeps its keys, so the old index still serves `qty`.
    let query = format!("EXPLAIN ANALYZE {TIE_BROKEN_TOP_K}");
    let ranged_rows = scan_rows(&answer(&db, &query, "ranged"));
    assert!(
        ranged_rows <= TIE_BROKEN_TOP_K_MAX_ROWS,
        "{query}: the indexed scan read {ranged_rows} rows"
    );

    // One more superfile, written under the new types.
    let old = rows(FILES * ROWS_PER_FILE);
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("qty", DataType::Int64, true),
        Field::new("price", DataType::Float64, false),
        Field::new(
            "day",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ),
    ]));
    let qty = cast(old.column(1), &DataType::Int64).expect("qty");
    let days = old
        .column(3)
        .as_any()
        .downcast_ref::<Date32Array>()
        .expect("days");
    let day: TimestampNanosecondArray = days
        .values()
        .iter()
        .map(|d| Some(i64::from(*d) * NANOS_PER_DAY))
        .collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::clone(old.column(0)),
            qty,
            Arc::clone(old.column(2)),
            Arc::new(day),
        ],
    )
    .expect("batch");
    for table in ["plain", "ranged"] {
        db.open_table(table)
            .expect("open")
            .append(&batch, None)
            .expect("append");
    }
    assert_same_answers(&db, RETYPED_QUERIES, "after a retype and an append");
}

/// A search function's `WHERE` on a retyped range-indexed column answers
/// as it does with no range index: a superfile whose index no longer keys
/// the column's values is left to the filter, not reported as a planner
/// bug. Covers a change of key unit and of key kind.
#[test]
fn a_search_where_on_a_retyped_range_column_answers_as_without_the_index() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("day", DataType::Date32, false),
        Field::new("qty", DataType::Int64, false),
    ]));
    let n = 50;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(LargeStringArray::from(
                (0..n).map(|i| format!("rust {i}")).collect::<Vec<_>>(),
            )),
            Arc::new(Date32Array::from(
                (0..n).map(|i| FIRST_DAY + i % 5).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (0..n).map(|i| i64::from(i % 7)).collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("batch");
    for (table, spec) in [
        ("plain", IndexSpec::new().fts("title")),
        (
            "ranged",
            IndexSpec::new().fts("title").range("day").range("qty"),
        ),
    ] {
        db.create_table(table, Arc::clone(&schema), spec)
            .expect("create")
            .append(&batch, None)
            .expect("append");
        db.apply_schema(
            table,
            &SchemaPatch::new(vec![
                FieldPatch::named("day").with_type(DataType::Timestamp(TimeUnit::Nanosecond, None)),
                FieldPatch::named("qty").with_type(DataType::Float64),
            ]),
            None,
        )
        .expect("retype");
    }
    let search = "SELECT title FROM bm25_search('{t}', 'title', 'rust', 100)";
    let queries = [
        format!("{search} WHERE day = TIMESTAMP '2022-01-08 00:00:00' ORDER BY title"),
        format!("{search} WHERE qty = 3.0 ORDER BY title"),
    ];
    for query in &queries {
        let plain = answer(&db, query, "plain");
        assert!(
            plain.matches("rust").count() > 1,
            "premise: {query}: {plain}"
        );
        assert_eq!(answer(&db, query, "ranged"), plain, "{query}");
    }
}

/// Superfiles of a single row each, as a writer committing one document at
/// a time leaves them, answer as the scan does.
#[test]
fn one_row_superfiles_answer_as_a_scan_does() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let plain = db
        .create_table("plain", schema(), IndexSpec::new())
        .expect("create plain");
    let ranged = db
        .create_table(
            "ranged",
            schema(),
            IndexSpec::new()
                .range("seq")
                .range("qty")
                .range("price")
                .range("day"),
        )
        .expect("create ranged");
    let batch = rows(0);
    for row in 0..ONE_ROW_FILES {
        let one = batch.slice(row, 1);
        plain.append(&one, None).expect("append plain");
        ranged.append(&one, None).expect("append ranged");
    }
    assert_same_answers(&db, QUERIES, "over one-row superfiles");
}

#[test]
fn a_range_index_on_a_column_it_cannot_key_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("name", DataType::LargeUtf8, false),
        Field::new("n", DataType::Int64, false),
    ]));
    for spec in [
        IndexSpec::new().range("name"),
        IndexSpec::new().range("missing"),
        IndexSpec::new().range("n").range("n"),
        IndexSpec::new().fts("name").range("name"),
    ] {
        assert!(
            db.create_table("t", Arc::clone(&schema), spec).is_err(),
            "the table must not be created"
        );
    }
    db.create_table("t", schema, IndexSpec::new().range("n"))
        .expect("an integer column takes a range index");
}

/// A range beside an exact text filter is answered from the range index
/// too: the scan intersects the interval's rows with the term dictionary's,
/// and with every conjunct exact it is handed the `LIMIT`. Every answer
/// is a table's without range indexes, over files with deleted rows, and
/// nothing in the plan evaluates the range or the text.
#[test]
fn a_range_beside_an_exact_text_filter_answers_as_a_scan_does() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("day", DataType::Date32, false),
        Field::new("price", DataType::Float64, false),
        Field::new("title", DataType::LargeUtf8, false),
    ]));
    let words = ["rust async", "go channels", "rust traits", "java streams"];
    let batch = |first: i64| {
        let seq: Vec<i64> = (first..first + ROWS_PER_FILE).collect();
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(seq.clone())),
                Arc::new(Date32Array::from(
                    seq.iter()
                        .map(|i| FIRST_DAY + ((i * 13) % DAYS) as i32)
                        .collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    seq.iter().map(|i| (i % 100) as f64).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    seq.iter()
                        .map(|i| words[(*i as usize * 7) % words.len()])
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch")
    };
    for (table, spec) in [
        ("plain", IndexSpec::new().fts("title")),
        (
            "ranged",
            IndexSpec::new()
                .fts("title")
                .range("seq")
                .range("day")
                .range("price"),
        ),
    ] {
        let t = db
            .create_table(table, Arc::clone(&schema), spec)
            .expect("create");
        for file in 0..FILES {
            t.append(&batch(file * ROWS_PER_FILE), None)
                .expect("append");
        }
        t.delete(col("seq").lt(lit(DELETED_BELOW))).expect("delete");
    }
    let queries = [
        "SELECT seq FROM {t} WHERE text_match(title, 'rust') AND seq >= 300 AND seq < 4100 ORDER BY seq",
        "SELECT COUNT(*) FROM {t} WHERE text_match(title, 'rust') AND seq >= 300 AND seq < 4100",
        "SELECT COUNT(*) FROM (SELECT seq FROM {t} WHERE text_match(title, 'rust') AND seq > 450 AND seq <= 9000 LIMIT 7)",
        "SELECT COUNT(*) FROM (SELECT seq FROM {t} WHERE text_match(title, 'rust go') AND seq BETWEEN 100 AND 700 LIMIT 300)",
        "SELECT seq FROM {t} WHERE text_match(title, 'go') AND day >= DATE '2022-03-01' AND day < DATE '2022-03-10' ORDER BY seq",
        "SELECT COUNT(*) FROM {t} WHERE title ILIKE '%java%' AND seq >= 2000",
        "SELECT COUNT(*) FROM {t} WHERE text_match(title, 'rust') AND seq > 10 AND seq < 5",
        "SELECT COUNT(*) FROM {t} WHERE text_match(title, 'rust') AND seq = 1001",
        // A float range stays a verified bound beside the text.
        "SELECT COUNT(*) FROM {t} WHERE text_match(title, 'rust') AND price >= 10 AND price < 20",
        // So does a range alone.
        "SELECT COUNT(*) FROM {t} WHERE seq >= 300 AND seq < 4100",
    ];
    for query in queries {
        assert_eq!(
            answer(&db, query, "ranged"),
            answer(&db, query, "plain"),
            "{query}"
        );
    }
    let plan = answer(
        &db,
        "EXPLAIN SELECT seq FROM {t} WHERE text_match(title, 'rust') AND seq >= 300 AND seq < 4100 LIMIT 5",
        "ranged",
    );
    let physical = &plan[plan.find("physical_plan").expect("a physical plan")..];
    assert!(!physical.contains(FILTER_OPERATOR), "{physical}");
}

/// Present values in the edge-case table's columns: `f` holds a value in 9
/// rows (NaN, -NaN and the infinities are values), `late` in 2 (it was added
/// after the first append, so earlier rows hold none), `e` in none.
const F_PRESENT: i64 = 9;
const LATE_PRESENT: i64 = 2;
const E_PRESENT: i64 = 0;
/// Rows in the edge-case table.
const EDGE_ROWS: i64 = 12;

/// `COUNT(*) WHERE column IS NOT NULL`, in SQL and through `count_where`,
/// counts the rows holding a value: NaN and the infinities count, a column
/// added later counts none in the rows written before it, a column of nulls
/// counts none, and an empty table counts zero. With and without a range
/// index on the column.
#[test]
fn a_count_of_present_rows_counts_values_not_nulls() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("f", DataType::Float64, true),
        Field::new("e", DataType::Int64, true),
    ]));
    let first = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from((0..8).collect::<Vec<i64>>())),
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(f64::NAN),
                Some(-f64::NAN),
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
                None,
                Some(2.0),
                None,
            ])),
            Arc::new(Int64Array::from(vec![None::<i64>; 8])),
        ],
    )
    .expect("first batch");
    let second_schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("f", DataType::Float64, true),
        Field::new("e", DataType::Int64, true),
        Field::new("late", DataType::Int64, true),
    ]));
    let second = RecordBatch::try_new(
        second_schema,
        vec![
            Arc::new(Int64Array::from((8..12).collect::<Vec<i64>>())),
            Arc::new(Float64Array::from(vec![
                Some(3.0),
                None,
                Some(f64::NAN),
                Some(4.0),
            ])),
            Arc::new(Int64Array::from(vec![None::<i64>; 4])),
            Arc::new(Int64Array::from(vec![Some(1), None, Some(3), None])),
        ],
    )
    .expect("second batch");
    let tables = [
        ("edges", IndexSpec::new(), false),
        (
            "edges_ranged",
            IndexSpec::new().range("f").range("e"),
            false,
        ),
        ("edges_empty", IndexSpec::new(), true),
    ];
    for (table, spec, empty) in tables.clone() {
        db.create_table(table, Arc::clone(&schema), spec)
            .expect("create");
        let mut late = FieldPatch::named("late").with_type(DataType::Int64);
        if table == "edges_ranged" {
            late = late.with_index(ColumnIndex::Range);
        }
        if !empty {
            db.open_table(table)
                .expect("open")
                .append(&first, None)
                .expect("append");
        }
        db.apply_schema(table, &SchemaPatch::new(vec![late]), None)
            .expect("add late");
        if !empty {
            db.open_table(table)
                .expect("open")
                .append(&second, None)
                .expect("append");
        }
    }
    for (table, _, empty) in tables {
        let expected = |n: i64| if empty { 0 } else { n };
        for (column, present) in [("f", F_PRESENT), ("late", LATE_PRESENT), ("e", E_PRESENT)] {
            let query = format!("SELECT count(*) AS n FROM {{t}} WHERE {column} IS NOT NULL");
            assert_eq!(
                counts(&db, &query, table),
                [expected(present)],
                "{table}.{column}"
            );
        }
        let counted = db
            .open_table(table)
            .expect("open")
            .count_where(&[
                lit(true),
                col("f").is_not_null(),
                col("late").is_not_null(),
                col("e").is_not_null(),
            ])
            .expect("count_where");
        let as_u64 = |n: i64| u64::try_from(expected(n)).expect("a count");
        assert_eq!(
            counted,
            [
                as_u64(EDGE_ROWS),
                as_u64(F_PRESENT),
                as_u64(LATE_PRESENT),
                as_u64(E_PRESENT)
            ],
            "{table}: count_where"
        );
    }
}

/// A predicate the table's statistics rule out on every superfile counts 0,
/// alone, beside one they do not rule out, and with every predicate ruled
/// out, as the statement's `COUNT(*) FILTER (WHERE p)` counts it; a column
/// the table does not hold is still refused. No column here is
/// range-indexed, so no count comes from the range index.
#[test]
fn count_where_counts_zero_where_the_statistics_rule_every_superfile_out() {
    let db = connect("memory://").expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("qty", DataType::Int64, false),
        Field::new("name", DataType::LargeUtf8, false),
    ]));
    let table = db
        .create_table("pruned", Arc::clone(&schema), IndexSpec::new())
        .expect("create");
    // Two superfiles: qty 0..50 and 100..150, names n0.. and n100.. by qty.
    for start in [0_i64, 100] {
        let qty = Int64Array::from_iter_values(start..start + 50);
        let name = LargeStringArray::from_iter_values((start..start + 50).map(|q| format!("n{q}")));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(qty), Arc::new(name)])
            .expect("batch");
        table.append(&batch, None).expect("append");
    }
    let predicates = [
        (col("qty").gt(lit(1000_i64)), "qty > 1000"),
        (col("qty").lt(lit(10_i64)), "qty < 10"),
        (
            col("qty")
                .gt_eq(lit(50_i64))
                .and(col("qty").lt(lit(100_i64))),
            "qty >= 50 AND qty < 100",
        ),
        (col("name").eq(lit("zzz")), "name = 'zzz'"),
    ];
    let expected: Vec<u64> = predicates
        .iter()
        .map(|(_, sql)| {
            let batches = db
                .query_sql(&format!(
                    "SELECT count(*) FILTER (WHERE {sql}) AS c FROM pruned"
                ))
                .unwrap_or_else(|e| panic!("{sql}: {e}"));
            let counts = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 count");
            u64::try_from(counts.value(0)).expect("a count")
        })
        .collect();
    assert_eq!(expected, [0, 10, 0, 0], "the statement's counts");
    let exprs: Vec<Expr> = predicates.iter().map(|(expr, _)| expr.clone()).collect();
    assert_eq!(table.count_where(&exprs).expect("together"), expected);
    for ((expr, sql), count) in predicates.iter().zip(&expected) {
        let (counted, stats) = with_op_stats(|| table.count_where(std::slice::from_ref(expr)));
        assert_eq!(
            counted.unwrap_or_else(|e| panic!("{sql} alone: {e}")),
            [*count],
            "{sql} alone"
        );
        // A predicate the statistics rule out runs no statement: no scan
        // kernel spends time on it.
        if *count == 0 {
            assert_eq!(stats.kernel_cpu_ns, 0, "{sql} alone runs no statement");
        }
    }
    let (counted, stats) = with_op_stats(|| {
        table.count_where(&[exprs[0].clone(), exprs[2].clone(), exprs[3].clone()])
    });
    assert_eq!(counted.expect("every predicate ruled out"), [0, 0, 0]);
    // With every predicate ruled out no statement runs, so no row is read;
    // the aggregate's FILTER clauses would read every row of the table.
    assert_eq!(
        stats.rows_materialized, 0,
        "every predicate ruled out reads no row"
    );
    assert_eq!(
        stats.kernel_cpu_ns, 0,
        "every predicate ruled out runs no statement"
    );
    assert!(
        table.count_where(&[col("absent").gt(lit(1_i64))]).is_err(),
        "a column the table does not hold is refused"
    );
}
