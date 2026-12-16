// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! An embedder limits the I/O runtime's blocking threads in code, before the
//! first connection. A limit too low to be safe is raised: many cold tables
//! opened at once, more than the limit asked for, all open. A limit given
//! once the runtime is running is refused. Its own binary, because the
//! runtime starts once per process.
#![deny(clippy::unwrap_used)]

use std::{
    sync::{Arc, Barrier, mpsc},
    thread,
    time::Duration,
};

use infino::{
    IndexSpec,
    arrow_array::{Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
};
use tempfile::TempDir;

/// A limit that would leave the opens waiting for each other.
const TOO_FEW_THREADS: usize = 1;

/// Tables opened at once: twice the opens the engine runs on the pool.
const TABLES: usize = 128;

/// How long the opens may take together before they count as stalled.
const STALLED_AFTER: Duration = Duration::from_secs(120);

#[test]
fn many_cold_opens_finish_under_a_limit_too_low_and_a_later_limit_is_refused() {
    assert!(infino::set_io_blocking_threads(TOO_FEW_THREADS));

    let root = TempDir::new().expect("tempdir");
    let uri = format!("file://{}", root.path().display());
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let writer = connect(&uri).expect("connect");
    for i in 0..TABLES {
        writer
            .create_table(&format!("t{i}"), Arc::clone(&schema), IndexSpec::new())
            .expect("create")
            .append(
                &RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Int64Array::from(vec![1, 2, 3]))],
                )
                .expect("batch"),
                None,
            )
            .expect("append");
    }

    // A second connection has none of the tables open, so each query opens one.
    let reader = connect(&uri).expect("connect");
    let start = Arc::new(Barrier::new(TABLES));
    let (done, finished) = mpsc::channel();
    for i in 0..TABLES {
        let (reader, start, done) = (reader.clone(), Arc::clone(&start), done.clone());
        thread::spawn(move || {
            start.wait();
            let rows = reader
                .query_sql(&format!("SELECT v FROM t{i} WHERE v > 1"))
                .map(|batches| batches.iter().map(RecordBatch::num_rows).sum::<usize>());
            let _ = done.send(rows);
        });
    }
    for opened in 0..TABLES {
        let rows = finished
            .recv_timeout(STALLED_AFTER)
            .unwrap_or_else(|_| panic!("stalled with {opened} of {TABLES} tables open"));
        assert_eq!(rows.expect("query"), 2);
    }

    assert!(!infino::set_io_blocking_threads(TABLES * 2));
}
