// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A statement's plan as `EXPLAIN` prints it, the counts an analyzed plan's
//! operators print, and a host configuration that sizes the process's
//! decoded-column cache, for the tests of what a scan reads.

use std::fs;

use arrow_array::{Array, StringArray};
use tempfile::TempDir;

use crate::catalog::Connection;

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
    let dir = TempDir::new().expect("config dir");
    fs::create_dir_all(dir.path().join("infino")).expect("config dir");
    fs::write(
        dir.path().join("infino/config.yaml"),
        format!("memory:\n  decoded_column_cache_bytes: {bytes}\n"),
    )
    .expect("config file");
    dir
}
