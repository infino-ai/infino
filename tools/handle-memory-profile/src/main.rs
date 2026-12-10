//! Heap profile of what a table handle keeps of its commits.
//!
//! `handle-memory-profile <fts|plain> <write|open> <columns> <commits>`
//! loads a wide table of short text columns into a local directory, one
//! `append` (one commit) per batch, through one connection, as a long
//! ingest does. `fts` gives every text column a text index; `plain` none.
//!
//! - `write`: profiles the load itself; the profile is taken with the
//!   writing handle still open, so its "bytes at end" are what that handle
//!   keeps after the last commit.
//! - `open`: loads unprofiled, drops the connection, then profiles a fresh
//!   connection opening the finished table; "bytes at end" are what the
//!   open handle keeps.
//!
//! Writes `dhat-<index>-<mode>.json` in the working directory.

use std::sync::Arc;

use infino::{
    IndexSpec,
    arrow_array::{ArrayRef, Int64Array, LargeStringArray, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
};

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

const ROWS: usize = 64;
const TABLE: &str = "wide";

fn batch(schema: &Arc<Schema>, columns: usize, commit: usize) -> RecordBatch {
    let first = (commit * ROWS) as i64;
    let mut arrays: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(
        first..first + ROWS as i64,
    ))];
    arrays.extend((0..columns).map(|c| {
        Arc::new(LargeStringArray::from_iter_values((0..ROWS).map(|r| {
            format!("w{c} s{commit} r{} k{}", r % 16, (r + commit) % 7)
        }))) as ArrayRef
    }));
    RecordBatch::try_new(Arc::clone(schema), arrays).expect("batch")
}

/// Loads the table and returns the connection and the writing handle.
fn load(
    uri: &str,
    indexed: bool,
    columns: usize,
    commits: usize,
) -> (infino::Connection, infino::Supertable) {
    let mut fields = vec![Field::new("id", DataType::Int64, false)];
    fields.extend((0..columns).map(|c| Field::new(format!("t{c:04}"), DataType::LargeUtf8, false)));
    let schema = Arc::new(Schema::new(fields));
    let mut spec = IndexSpec::new();
    if indexed {
        for c in 0..columns {
            spec = spec.fts(format!("t{c:04}"));
        }
    }
    let db = connect(uri).expect("connect");
    let table = db
        .create_table(TABLE, Arc::clone(&schema), spec)
        .expect("create");
    for commit in 0..commits {
        table
            .append(&batch(&schema, columns, commit), None)
            .expect("append");
    }
    (db, table)
}

fn main() {
    const USAGE: &str = "usage: handle-memory-profile <fts|plain> <write|open> <columns> <commits>";
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let [index, mode, columns, commits] = argv.as_slice() else {
        panic!("{USAGE}");
    };
    let indexed = match index.as_str() {
        "fts" => true,
        "plain" => false,
        other => panic!("{USAGE}: {other:?}"),
    };
    let columns: usize = columns.parse().expect(USAGE);
    let commits: usize = commits.parse().expect(USAGE);
    let dir = tempfile::TempDir::new().expect("tempdir");
    let uri = format!("file://{}", dir.path().join("db").display());
    let file = format!("dhat-{index}-{mode}.json");
    match mode.as_str() {
        "write" => {
            let profiler = dhat::Profiler::builder()
                .file_name(&file)
                .trim_backtraces(None)
                .build();
            let held = load(&uri, indexed, columns, commits);
            drop(profiler);
            drop(held);
        }
        "open" => {
            drop(load(&uri, indexed, columns, commits));
            let profiler = dhat::Profiler::builder()
                .file_name(&file)
                .trim_backtraces(None)
                .build();
            let db = connect(&uri).expect("connect");
            let table = db.open_table(TABLE).expect("open");
            drop(profiler);
            drop((table, db));
        }
        other => panic!("{USAGE}: {other:?}"),
    }
}
