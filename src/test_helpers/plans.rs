// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A statement's plan as `EXPLAIN` prints it, the counts an analyzed plan's
//! operators print, a statement's count and integer column, and a host
//! configuration that sizes the process's decoded-column cache, for the
//! tests of what a scan reads.

use std::fs;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use tempfile::TempDir;

use crate::catalog::Connection;

/// The scale of each suffix `EXPLAIN ANALYZE` prints a count with.
const COUNT_SUFFIXES: [(&str, f64); 3] = [(" K", 1e3), (" M", 1e6), (" B", 1e9)];

/// The plan `explain` (`EXPLAIN` or `EXPLAIN ANALYZE`) prints for `sql`, its
/// lines joined. Panics when the statement fails.
pub fn explain_text(conn: &Connection, explain: &str, sql: &str) -> String {
    conn.query_sql(&format!("{explain} {sql}"))
        .unwrap_or_else(|e| panic!("{explain} {sql}: {e}"))
        .iter()
        .flat_map(|b| {
            let plans = b
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("plan column")
                .clone();
            (0..plans.len())
                .filter(|i| plans.is_valid(*i))
                .map(|i| plans.value(i).to_owned())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The count `sql` returns: the first value of its first column, an
/// `Int64`. Panics when the statement fails or returns none.
pub fn count_of(conn: &Connection, sql: &str) -> i64 {
    conn.query_sql(sql)
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .iter()
        .find(|b| b.num_rows() > 0)
        .and_then(|b| b.column(0).as_any().downcast_ref::<Int64Array>())
        .unwrap_or_else(|| panic!("{sql}: a count"))
        .value(0)
}

/// The `Int64` column `name` across `batches`, in order. Panics when a batch
/// holds no such column.
pub fn int64_column(batches: &[RecordBatch], name: &str) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            let column = b
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
                .unwrap_or_else(|| panic!("an Int64 column {name}"))
                .clone();
            (0..column.len()).map(move |i| column.value(i))
        })
        .collect()
}

/// The metric `name` an analyzed plan's `line` prints, read back from its
/// rounded form (`3.07 K`). Panics when the line prints none.
pub fn printed_metric(line: &str, name: &str) -> f64 {
    let value = line
        .split(&format!("{name}="))
        .nth(1)
        .and_then(|rest| rest.split([',', ']']).next())
        .unwrap_or_else(|| panic!("no {name} in {line}"));
    let (number, scale) = COUNT_SUFFIXES
        .iter()
        .find_map(|&(suffix, scale)| value.strip_suffix(suffix).map(|n| (n, scale)))
        .unwrap_or((value, 1.0));
    number.parse::<f64>().expect("a count") * scale
}

/// The whole number an analyzed plan prints right after `metric` (its name
/// and `=`), the first time it does. Panics when the plan prints none.
pub fn plan_count(plan: &str, metric: &str) -> usize {
    let at = plan
        .find(metric)
        .unwrap_or_else(|| panic!("the plan counts {metric}: {plan}"))
        + metric.len();
    let rest = &plan[at..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().expect("a count")
}

/// A new directory holding a host config that keeps `bytes` of decoded
/// columns. A test binary points `XDG_CONFIG_HOME` at it first, before
/// anything reads the configuration (read, with the cache, once per
/// process), and keeps it for the whole test.
pub fn decoded_columns_config(bytes: u64) -> TempDir {
    host_config(&format!("memory:\n  decoded_column_cache_bytes: {bytes}\n"))
}

/// A new directory holding the host config `yaml`. A test binary points
/// `XDG_CONFIG_HOME` at it first, before anything reads the configuration
/// (read once per process), and keeps it for the whole test.
pub fn host_config(yaml: &str) -> TempDir {
    let dir = TempDir::new().expect("config dir");
    fs::create_dir_all(dir.path().join("infino")).expect("config dir");
    fs::write(dir.path().join("infino/config.yaml"), yaml).expect("config file");
    dir
}
