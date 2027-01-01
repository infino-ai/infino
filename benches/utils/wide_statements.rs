// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What one small statement costs as its table gets wider.
//!
//! A statement that reads two or three columns should cost the same over a
//! table of ten columns and a table of a thousand. This diagnostic times the
//! same calls over small tables that differ only in how many columns they
//! declare, and over one narrow table of many rows, so work moved out of the
//! width shows up if it lands on the rows.
//!
//! Every call but the ones marked `repeated` carries a literal not used
//! before, so no kept plan or kept answer serves it.
//!
//! Invoked as `cargo bench -- wide-statements`; `INFINO_DIAG_ITERS` sets the
//! timed runs per call.

use std::{
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};

use arrow_array::{ArrayRef, Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{Expr, col, lit};
use infino::{Connection, FtsField, IndexSpec, Supertable, connect};
use tempfile::TempDir;

use crate::{
    cpu,
    diag_common::{env_usize, percentile},
    markdown::{fmt_count, fmt_time},
    report::{Better, Block, Cell, Report, Section, metric, text},
};

/// Rows and columns of each table.
const TABLES: [(usize, usize); 4] = [(3_000, 10), (3_000, 200), (3_000, 1_600), (1_000_000, 10)];

/// Rows per commit.
const ROWS_PER_COMMIT: usize = 250_000;

/// Distinct values of `kind`, of `host` and of `bytes`.
const KINDS: usize = 10;
const HOSTS: usize = 100;
const SIZES: usize = 100_000;

/// Step of `bytes` from row to row. `bytes` equals `ts` only in row 0 and,
/// past [`SIZES`] rows, in rows of kind `k0` alone, so in no row of
/// [`TIMED_KIND`].
const BYTES_STRIDE: usize = 7;

/// The `kind` the filtered calls ask for.
const TIMED_KIND: &str = "k3";

/// First `ts` the repeated grouped statement reads.
const GROUPED_FROM_TS: i64 = 5;

/// The columns the statements read; the rest only widen the table.
const READ_COLUMNS: usize = 4;

/// Of every this many widening columns, one is a range-indexed integer, one
/// an unindexed string and the others are `keyword` strings.
const WIDENING_CYCLE: usize = 4;

/// Timed runs per call; override with `INFINO_DIAG_ITERS`.
const DEFAULT_ITERS: usize = 200;

/// Untimed runs before them.
const WARMUP_ITERS: usize = 20;

const TABLE: &str = "wide";
const NS_PER_SEC: f64 = 1e9;
const P50: usize = 50;

/// One timed call: `n` is a number no earlier run of any call on the table was given.
type Call = fn(&Connection, &Supertable, i64);

/// The calls, by label.
const CALLS: [(&str, Call); 10] = [
    ("page", |db, _, n| {
        sql(
            db,
            &format!(
                "SELECT host, bytes FROM {TABLE} WHERE kind = '{TIMED_KIND}' AND bytes >= {n} \
                 LIMIT 10"
            ),
        )
    }),
    ("grouped", |db, _, n| {
        sql(
            db,
            &format!(
                "SELECT host, COUNT(*), SUM(bytes) FROM {TABLE} WHERE bytes >= {n} GROUP BY host"
            ),
        )
    }),
    ("grouped, repeated", |db, _, _| {
        sql(
            db,
            &format!(
                "SELECT host, COUNT(*), SUM(bytes) FROM {TABLE} WHERE ts >= {GROUPED_FROM_TS} \
                 GROUP BY host"
            ),
        )
    }),
    ("count_where", |_, table, n| {
        black_box(table.count_where(&[kind_from(n)]).expect("count"));
    }),
    ("count_where, every row, repeated", |_, table, _| {
        black_box(table.count_where(&[lit(true)]).expect("count"));
    }),
    ("value_counts, repeated", |_, table, _| {
        black_box(table.value_counts("bytes").expect("value counts"));
    }),
    // See `BYTES_STRIDE`; statistics can't tell that no row matches.
    ("delete of no row", |_, table, n| {
        let deleted = table
            .delete(kind_from(n).and(col("bytes").eq(col("ts"))))
            .expect("delete");
        assert_eq!(deleted.matched(), 0);
    }),
    ("may_match", |_, table, n| {
        black_box(table.may_match(&kind_from(n)).expect("may match"));
    }),
    // One row per commit holds a value there.
    ("exact_match of one row, repeated", |_, table, _| {
        let rows = table
            .exact_match("prop_0002", "v", Some(&["host", "bytes"]))
            .expect("exact match");
        black_box(rows);
    }),
    ("schema, repeated", |db, _, _| {
        black_box(db.schema(TABLE).expect("schema"));
    }),
];

fn sql(db: &Connection, statement: &str) {
    black_box(db.query_sql(statement).expect("query"));
}

/// Rows of [`TIMED_KIND`] with at least `n` bytes.
fn kind_from(n: i64) -> Expr {
    col("kind")
        .eq(lit(TIMED_KIND))
        .and(col("bytes").gt_eq(lit(n)))
}

/// The type of the `i`-th widening column.
fn widening_type(i: usize) -> DataType {
    match i % WIDENING_CYCLE {
        0 => DataType::Int64,
        _ => DataType::LargeUtf8,
    }
}

/// The schema and indexes of a table of `columns` columns.
fn declared(columns: usize) -> (Arc<Schema>, IndexSpec) {
    let mut fields = vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("kind", DataType::LargeUtf8, false),
        Field::new("host", DataType::LargeUtf8, false),
        Field::new("bytes", DataType::Int64, false),
    ];
    let mut spec = IndexSpec::new()
        .range("ts")
        .fts(FtsField::new("kind").analyzer("keyword"));
    for i in 0..columns - READ_COLUMNS {
        let name = format!("prop_{i:04}");
        fields.push(Field::new(&name, widening_type(i), true));
        spec = match i % WIDENING_CYCLE {
            0 => spec.range(name),
            1 => spec,
            _ => spec.fts(FtsField::new(name).analyzer("keyword")),
        };
    }
    (Arc::new(Schema::new(fields)), spec)
}

/// Rows `first..first + rows`. Each widening column has a value in one row.
fn batch(schema: &Arc<Schema>, first: usize, rows: usize) -> RecordBatch {
    let range = first..first + rows;
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(
            range.clone().map(|r| r as i64),
        )),
        Arc::new(LargeStringArray::from_iter_values(
            range.clone().map(|r| format!("k{}", r % KINDS)),
        )),
        Arc::new(LargeStringArray::from_iter_values(
            range.clone().map(|r| format!("h{}", r % HOSTS)),
        )),
        Arc::new(Int64Array::from_iter_values(
            range.map(|r| (r * BYTES_STRIDE % SIZES) as i64),
        )),
    ];
    for i in 0..schema.fields().len() - READ_COLUMNS {
        let filled = |r: usize| r == i % rows;
        columns.push(match widening_type(i) {
            DataType::Int64 => Arc::new(Int64Array::from_iter(
                (0..rows).map(|r| filled(r).then_some(i as i64)),
            )),
            _ => Arc::new(LargeStringArray::from_iter(
                (0..rows).map(|r| filled(r).then_some("v")),
            )),
        });
    }
    RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
}

/// The median wall time of `call`, given the numbers from `first` on, and the
/// process CPU time it took a run, where the platform reports one.
fn measure(
    db: &Connection,
    table: &Supertable,
    call: Call,
    first: usize,
    iters: usize,
) -> (f64, Option<f64>) {
    for n in 0..WARMUP_ITERS {
        call(db, table, (first + n) as i64);
    }
    let mut times: Vec<Duration> = Vec::with_capacity(iters);
    let cpu_before = cpu::process_cpu_ns();
    for n in 0..iters {
        let started = Instant::now();
        call(db, table, (first + WARMUP_ITERS + n) as i64);
        times.push(started.elapsed());
    }
    let cpu = cpu::cpu_seconds_since(cpu_before).map(|s| s * NS_PER_SEC / iters as f64);
    let p50 = percentile(&mut times, P50).as_secs_f64() * NS_PER_SEC;
    (p50, cpu)
}

/// Run the diagnostic.
pub fn run() {
    let iters = env_usize("INFINO_DIAG_ITERS", DEFAULT_ITERS).max(1);
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    for (table_rows, columns) in TABLES {
        let dir = TempDir::new().expect("table dir");
        let db = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let (schema, spec) = declared(columns);
        let table = db
            .create_table(TABLE, Arc::clone(&schema), spec)
            .expect("create");
        for first in (0..table_rows).step_by(ROWS_PER_COMMIT) {
            let rows = ROWS_PER_COMMIT.min(table_rows - first);
            table
                .append(&batch(&schema, first, rows), None)
                .expect("append");
        }
        let shape = format!("{} × {}", fmt_count(table_rows), fmt_count(columns));
        for (i, (label, call)) in CALLS.into_iter().enumerate() {
            let first = i * (WARMUP_ITERS + iters);
            let (p50, cpu) = measure(&db, &table, call, first, iters);
            let cpu_shown = cpu.map_or_else(|| "n/a".into(), fmt_time);
            eprintln!(
                "[wide-statements] {shape} {label}: p50 {}, cpu {}",
                fmt_time(p50),
                cpu_shown
            );
            rows.push(vec![
                text(shape.clone()),
                text(label),
                metric(p50, fmt_time(p50), Better::Lower),
                match cpu {
                    Some(cpu) => metric(cpu, cpu_shown, Better::Lower),
                    None => text(cpu_shown),
                },
            ]);
        }
    }

    let mut report = Report::load("wide-statements");
    report.emit(&Section {
        anchor: "bench/diagnostic/wide-statements".into(),
        title: "Small statements by table width".into(),
        note: format!(
            "Each call reads at most {READ_COLUMNS} columns, whatever the table declares. p50 of \
             {iters} runs after {WARMUP_ITERS} untimed ones, on local disk; CPU is the process's, \
             per run."
        ),
        blocks: vec![Block {
            subtitle: String::new(),
            headers: vec![
                "Rows × columns".into(),
                "Call".into(),
                "p50".into(),
                "CPU".into(),
            ],
            rows,
        }],
    });
    report.save();
}
