// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! SQL through the catalog: the same statements run through
//! `Connection::query_sql` on a narrow table and on a wide one.
//!
//! The rest of the supertable SQL cells run a table reader's own
//! `query_sql`, which plans over one table it already holds. A connection
//! first parses the statement to find the tables and columns it names, then
//! registers each table with only those columns, and keeps the parsed plan
//! for the next run of the same text. Each statement is timed two ways:
//!
//! - first run: a text the connection has not seen (a trailing comment that
//!   changes every run), so it is parsed, its names collected and its plan
//!   built, as a new statement is;
//! - warm: the same text again, planned from the kept statement over the
//!   narrowed table, as a repeated statement is.
//!
//! The narrow table shows what collecting and narrowing cost a table with
//! little to trim; the wide one what planning over the named columns saves.
//! The tables are small and local: these statements are mostly planning,
//! which reads no data, so the store and the row count do not change what
//! they measure.
//!
//! Runs inside `cargo bench -- supertable sql` (warm phase).

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::{Connection, IndexSpec, connect};
use tempfile::TempDir;

use crate::{
    executors::{
        sample_batched,
        sql::{ITERS, WARMUP_ITERS},
        summarize, warm_percentile_cells,
    },
    markdown::fmt_count,
    report::{Block, Report, Section, text},
};

/// The table each connection holds.
const TABLE: &str = "events";
/// Rows each table holds: enough for every statement to return rows, few
/// enough that planning dominates.
const ROWS: usize = 2_000;
/// Columns of the narrow table.
const NARROW_COLUMNS: usize = 8;
/// Columns of the wide table, about as many as a wide event table holds.
const WIDE_COLUMNS: usize = 1_500;
/// Distinct values per column, so the filter and the grouping keep a few
/// rows each.
const CARDINALITY: i64 = 100;

/// The statements, by label. Each names columns both tables hold; the last
/// selects every column, so it narrows nothing and its first run pays only
/// the parse that finds that out.
const STATEMENTS: &[(&str, &str)] = &[
    (
        "SELECT c1, c2 WHERE c0 = ? (projection + filter)",
        "SELECT c1, c2 FROM events WHERE c0 = 7",
    ),
    (
        "c1, COUNT(*) GROUP BY c1 (grouping)",
        "SELECT c1, COUNT(*) FROM events GROUP BY c1",
    ),
    (
        "COUNT(*) (manifest-answered)",
        "SELECT COUNT(*) FROM events",
    ),
    (
        "SELECT * WHERE c0 = ? LIMIT 1 (every column)",
        "SELECT * FROM events WHERE c0 = 7 LIMIT 1",
    ),
];

/// A connection holding one table (see [`table`]), and the directory it
/// lives in.
struct Table {
    _dir: TempDir,
    conn: Connection,
}

/// A table of `columns` Int64 columns `c0..`, column `j` of row `i` holding
/// `(i + j) % CARDINALITY`: the columns the statements name hold the same
/// values in both tables.
fn table(columns: usize) -> Table {
    let dir = TempDir::new().expect("table dir");
    let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
    let schema = Arc::new(Schema::new(
        (0..columns)
            .map(|j| Field::new(format!("c{j}"), DataType::Int64, false))
            .collect::<Vec<_>>(),
    ));
    let values: Vec<ArrayRef> = (0..columns)
        .map(|j| {
            Arc::new(Int64Array::from_iter_values(
                (0..ROWS).map(|i| i64::try_from(i + j).expect("fits") % CARDINALITY),
            )) as ArrayRef
        })
        .collect();
    conn.create_table(TABLE, Arc::clone(&schema), IndexSpec::new())
        .expect("create table")
        .append(&RecordBatch::try_new(schema, values).expect("batch"), None)
        .expect("append");
    Table { _dir: dir, conn }
}

/// Rows `sql` returns on `conn`.
fn rows(conn: &Connection, sql: &str) -> usize {
    conn.query_sql(sql)
        .expect(sql)
        .iter()
        .map(RecordBatch::num_rows)
        .sum()
}

/// Measure every statement on a table of `columns` columns: one block of
/// the section, and the rows each statement returned.
fn measure(columns: usize) -> (Block, Vec<usize>) {
    eprintln!("[supertable_sql] catalog path: {columns}-column table...");
    let table = table(columns);
    let mut returned = Vec::with_capacity(STATEMENTS.len());
    let rows = STATEMENTS
        .iter()
        .map(|(label, sql)| {
            let mut count = 0;
            for _ in 0..WARMUP_ITERS {
                count = rows(&table.conn, sql);
            }
            assert!(count > 0, "{sql} returns rows");
            returned.push(count);
            // Built before the timing, so the samples hold only the runs.
            let unseen: Vec<String> = (0..ITERS).map(|run| format!("{sql} -- {run}")).collect();
            let mut next = unseen.iter();
            let mut first = sample_batched(ITERS, || {
                rows(&table.conn, next.next().expect("one text per run"))
            });
            let mut warm = sample_batched(ITERS, || rows(&table.conn, sql));
            let [first_p50, ..] = warm_percentile_cells(&summarize(&mut first));
            let mut cells = vec![text(*label), text(fmt_count(count)), first_p50];
            cells.extend(warm_percentile_cells(&summarize(&mut warm)));
            cells
        })
        .collect();
    let block = Block {
        subtitle: format!("{} columns", fmt_count(columns)),
        headers: [
            "Query",
            "Rows",
            "first run p50",
            "warm p50",
            "warm p90",
            "warm p99",
        ]
        .map(String::from)
        .to_vec(),
        rows,
    };
    (block, returned)
}

/// Run the statements on the narrow table and the wide one and emit the
/// section.
pub fn run(report: &mut Report) {
    let (narrow, narrow_rows) = measure(NARROW_COLUMNS);
    let (wide, wide_rows) = measure(WIDE_COLUMNS);
    assert_eq!(
        wide_rows, narrow_rows,
        "the wide table answers as the narrow one"
    );
    report.emit(&Section {
        anchor: "bench/sql/supertable/catalog".into(),
        title: format!(
            "Supertable SQL: statements through the catalog, narrow vs wide table ({} rows)",
            fmt_count(ROWS)
        ),
        note: "`Connection::query_sql`, which parses a statement for the tables and columns it names, plans over only those, and keeps the plan for the next run of the same text. First run: a text the connection has not seen, so it is parsed and planned. Warm: the same text again, planned from the kept statement. The same statements on a narrow table and a wide one, whose named columns hold the same values. `SELECT *` names every column, so it narrows nothing. Δ gates on p50.".into(),
        blocks: vec![narrow, wide],
    });
}
