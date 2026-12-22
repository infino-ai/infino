// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Every sync call a server makes fits the stack of a default thread.
//!
//! A tokio worker, a `spawn_blocking` closure and a `std::thread::spawn` thread all get 2 MiB by
//! default, and a caller on any of them calls the sync API from there. The sync API drives its
//! async work with `block_on` on the caller's stack, so the whole call chain of an open, a write
//! or a maintenance pass, and the caller's side of a query, has to fit in what the caller's thread
//! has. (A query's statement itself runs on the engine's own query runtime.) Overflowing it aborts
//! the process; it does not return an error.
//!
//! Each test here builds one table shape and makes every call a server makes on it (connect,
//! create, open, append, append of JSON rows, a staged commit, update, delete, optimize, gc, the
//! BM25, token, exact, sorted, vector and hybrid searches, SQL, the filtered counts and value counts,
//! a schema change, reindex with its plan and staleness report, a bulk load and drop) from a task, a
//! blocking task and a plain thread, each with that test's budget: the stack its calls measured
//! plus a margin, less than the default. A call a shape refuses is left out of that shape: a staged
//! commit with vector columns, a sorted search with no range index, and reindex and its reports on
//! a connection that loads manifest parts on demand. A bulk load goes to a table of the shape's
//! columns with no full-text or vector index, which is the only kind it loads. A change that eats
//! the caller's headroom fails here, before any caller reaches the limit. A multi-field BM25 search
//! shares the BM25 search's path, and the SQL search functions run inside the SQL statement, so
//! neither is called apart. The threads are named after the call they run, so an overflow names
//! the call and the shape that overflowed.
//!
//! To see each shape's headroom, run the ignored `smallest_stack_of_each_shape`: it reruns every
//! shape in a child process at shrinking stacks and prints the smallest that passes. Rerun it after
//! a toolchain bump too, since the stacks [`MEASURED`] records move with the compiler.

#![deny(clippy::unwrap_used)]

use std::{
    env::{current_exe, var},
    path::Path,
    process::Command,
    sync::Arc,
    thread,
    time::Duration,
};

use datafusion::prelude::{col, lit};
use infino::{
    Bm25SearchOptions, BoolMode, CompactionSettings, ConnectOptions, Connection, FieldPatch,
    IndexSpec, InfinoError, Metric, OptimizeOptions, OptimizeSteps, ReindexOptions, SchemaPatch,
    Supertable,
    arrow_array::{
        ArrayRef, FixedSizeListArray, Float32Array, Int64Array, LargeStringArray, RecordBatch,
        RecordBatchIterator,
    },
    arrow_schema::{DataType, Field, Schema, SchemaRef},
    connect_with,
    serde_json::{Map, Value, json},
    storage::{LocalFsStorageProvider, StorageProvider},
    supertable,
    test_helpers::{
        build_title_batch, default_disk_cache, default_supertable_options, distinct_unit_vectors,
    },
};
use tempfile::TempDir;
use tokio::{
    runtime::{Builder, Runtime},
    spawn,
    task::spawn_blocking,
};

/// The stack of a thread the caller did not size: tokio's default for its workers and blocking
/// pool, and std's for a spawned thread.
const DEFAULT_STACK: usize = 2 << 20;

/// The smallest stack each test's calls need in a debug build, as `smallest_stack_of_each_shape`
/// measures it: the deepest of x86_64 Linux (with and without `target-cpu`, and with coverage
/// instrumentation, as CI builds it) and arm64 macOS. Each test gets its own budget, so a shallow
/// path cannot grow unseen up to the deepest one. A debug build's futures are the largest, so their
/// growth stands in for a release build's, which needs less. Raise a number here only with the
/// reason in the change that raises it, so the budgets cannot creep up unseen.
struct Measured {
    wide: usize,
    vector: usize,
    lazy: usize,
    many_part: usize,
}

#[cfg(not(feature = "detailed-tracing"))]
const MEASURED: Measured = Measured {
    wide: 832 << 10,
    vector: 896 << 10,
    lazy: 896 << 10,
    many_part: 768 << 10,
};

/// [`MEASURED`] with `detailed-tracing`, whose span wrappers deepen every call (measured with
/// `metering` on too, as the tracing lane builds it).
#[cfg(feature = "detailed-tracing")]
const MEASURED: Measured = Measured {
    wide: 1024 << 10,
    vector: 1024 << 10,
    lazy: 1024 << 10,
    many_part: 1024 << 10,
};

/// Room over a test's measured stack, which with it is the test's budget: growth under it passes,
/// while a large future held inline up a call chain fails, as each of the two such regressions so
/// far added over 400 KiB. The deepest budget leaves 896 KiB of [`DEFAULT_STACK`] for the caller's
/// own frames, or 768 KiB with `detailed-tracing`.
const STACK_MARGIN: usize = 256 << 10;

/// Overrides a test's budget in the child processes `smallest_stack_of_each_shape` starts.
const STACK_ENV: &str = "INFINO_TEST_WORKER_STACK";

/// What a child's test run prints when the one test it names passed, so a name that matches no
/// test does not read as a pass.
const ONE_PASSED: &str = "test result: ok. 1 passed";

/// What a thread prints as it overflows its stack, just before the process aborts.
const OVERFLOWED: &str = "has overflowed its stack";

/// The resolution `smallest_stack_of_each_shape` searches to.
const SEARCH_STEP: usize = 64 << 10;

/// The tests `smallest_stack_of_each_shape` measures, with their measured stacks.
const SHAPE_TESTS: [(&str, usize); 4] = [
    ("a_wide_table_fits_a_worker_stack", MEASURED.wide),
    ("a_vector_table_fits_a_worker_stack", MEASURED.vector),
    ("a_lazy_connection_fits_a_worker_stack", MEASURED.lazy),
    ("a_many_part_table_fits_a_worker_stack", MEASURED.many_part),
];

/// Workers on each test runtime: more than one, so `block_in_place` hands the worker off as it
/// does on a real multi-thread runtime.
const WORKERS: usize = 2;

/// Appends per table, each its own commit, so maintenance has superfiles to merge and gc has
/// objects to sweep.
const COMMITS: usize = 4;

/// Columns of the wide table besides its text column.
const WIDE_COLUMNS: usize = 2_000;

/// Rows per append.
const ROWS: usize = 8;

/// Dimension of the vector table's embeddings.
const DIM: usize = 16;

/// Seed of the search's query vector.
const QUERY_SEED: u64 = 7;

/// Hits each search asks for: fewer than the rows left, so every search fills it.
const TOP_K: usize = 3;

/// The word every title holds.
const SEARCHED: &str = "commit";

/// A row no call changes, which each shape's query selects.
const KEPT: &str = "commit 1 row 1";

/// The row the update replaces.
const UPDATED: &str = "commit 0 row 0";

/// The row the delete removes.
const DELETED: &str = "commit 0 row 1";

/// The commit written as JSON rows.
const JSON_COMMIT: usize = 1;

/// The commit staged and then committed, on a table that stages.
const STAGED_COMMIT: usize = 2;

/// The column the schema change adds.
const ADDED: &str = "note";

/// Superfiles per manifest part of the many-part table: one, so every commit adds a part and a
/// lazy handle walks them all.
const SUPERFILES_PER_PART: u64 = 1;

/// Superfiles a merge takes at the least: two, so the commits above are compacted.
const MIN_SUPERFILES_FOR_MERGE: u64 = 2;

/// Fill below which a superfile is merged: any, so the commits above are compacted.
const MIN_FILL_PERCENT: u8 = 100;

/// Where a caller calls the sync API from.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// A task on a runtime worker.
    Task,
    /// A closure on the runtime's blocking pool.
    BlockingTask,
    /// A plain thread with no runtime, as a CLI or a `std::thread::spawn` calls from.
    Thread,
}

/// Where a call runs, and on how much stack.
#[derive(Clone, Copy)]
struct Caller {
    kind: Kind,
    stack: usize,
}

/// A caller of each kind, each with `measured` plus [`STACK_MARGIN`], or what [`STACK_ENV`]
/// names in a measuring child.
fn callers(measured: usize) -> [Caller; 3] {
    let stack = var(STACK_ENV)
        .ok()
        .and_then(|bytes| bytes.parse().ok())
        .unwrap_or(measured + STACK_MARGIN);
    [Kind::Task, Kind::BlockingTask, Kind::Thread].map(|kind| Caller { kind, stack })
}

/// Every optimize step, with a compaction that merges the commits: the deepest write path.
fn compacting() -> OptimizeOptions {
    OptimizeOptions::compact(CompactionSettings {
        min_fill_percent: MIN_FILL_PERCENT,
        min_superfiles_for_merge: MIN_SUPERFILES_FOR_MERGE,
        ..CompactionSettings::default()
    })
}

/// Every optimize step but the compaction a handle that loads parts on demand refuses.
fn without_compaction() -> OptimizeOptions {
    let mut steps = OptimizeSteps::default();
    steps.compact = false;
    OptimizeOptions::default().with_steps(steps)
}

/// Run `call` from `caller` on a thread of its stack named `what`, so an overflow names the call. A
/// task or blocking task runs on a fresh runtime whose threads all have that stack.
fn from_caller<T: Send + 'static>(
    caller: Caller,
    what: &str,
    call: impl FnOnce() -> T + Send + 'static,
) -> T {
    let name = format!("{what} from {:?}", caller.kind);
    match caller.kind {
        Kind::Thread => thread::Builder::new()
            .name(name)
            .stack_size(caller.stack)
            .spawn(call)
            .expect("thread")
            .join()
            .expect("the call ran to its end"),
        Kind::Task => runtime(name, caller.stack)
            .block_on(async move { spawn(async move { call() }).await })
            .expect("the call ran to its end"),
        Kind::BlockingTask => runtime(name, caller.stack)
            .block_on(async move { spawn_blocking(call).await })
            .expect("the call ran to its end"),
    }
}

/// A runtime whose threads have `stack` and are named `name`.
fn runtime(name: String, stack: usize) -> Runtime {
    Builder::new_multi_thread()
        .worker_threads(WORKERS)
        .thread_stack_size(stack)
        .thread_name(name)
        .enable_all()
        .build()
        .expect("runtime")
}

fn text(rows: usize, commit: usize) -> ArrayRef {
    Arc::new(LargeStringArray::from(
        (0..rows)
            .map(|row| format!("commit {commit} row {row}"))
            .collect::<Vec<_>>(),
    ))
}

fn wide_schema() -> SchemaRef {
    let mut fields = vec![Field::new("title", DataType::LargeUtf8, false)];
    fields.extend((0..WIDE_COLUMNS).map(|c| Field::new(format!("c{c}"), DataType::Int64, false)));
    Arc::new(Schema::new(fields))
}

fn wide_batch(commit: usize) -> RecordBatch {
    let mut columns = vec![text(ROWS, commit)];
    columns.extend((0..WIDE_COLUMNS).map(|c| {
        Arc::new(Int64Array::from(
            (0..ROWS)
                .map(|row| (commit * ROWS + row + c) as i64)
                .collect::<Vec<_>>(),
        )) as ArrayRef
    }));
    RecordBatch::try_new(wide_schema(), columns).expect("wide batch")
}

/// [`wide_batch`]'s rows as JSON documents.
fn wide_rows(commit: usize) -> Vec<Value> {
    (0..ROWS)
        .map(|row| {
            let mut doc = Map::new();
            doc.insert("title".into(), json!(format!("commit {commit} row {row}")));
            for c in 0..WIDE_COLUMNS {
                doc.insert(format!("c{c}"), json!(commit * ROWS + row + c));
            }
            Value::Object(doc)
        })
        .collect()
}

fn embedding() -> DataType {
    DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Float32, false)),
        DIM as i32,
    )
}

fn vector_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("emb", embedding(), false),
    ]))
}

fn vector_batch(commit: usize) -> RecordBatch {
    let values = distinct_unit_vectors(ROWS, DIM, commit as u64 + 1);
    let emb = FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        DIM as i32,
        Arc::new(Float32Array::from(values)),
        None,
    );
    RecordBatch::try_new(vector_schema(), vec![text(ROWS, commit), Arc::new(emb)])
        .expect("vector batch")
}

/// [`vector_batch`]'s rows as JSON documents.
fn vector_rows(commit: usize) -> Vec<Value> {
    distinct_unit_vectors(ROWS, DIM, commit as u64 + 1)
        .chunks(DIM)
        .enumerate()
        .map(|(row, emb)| json!({"title": format!("commit {commit} row {row}"), "emb": emb}))
        .collect()
}

/// What one table shape is made of.
struct Shape {
    name: &'static str,
    schema: fn() -> SchemaRef,
    indexes: fn() -> IndexSpec,
    batch: fn(usize) -> RecordBatch,
    /// The same rows as JSON documents.
    rows: fn(usize) -> Vec<Value>,
    /// A query that decodes rows and selects exactly one.
    query: &'static str,
    /// Whether the table has an `emb` vector column, which optimize drains into its hidden vector
    /// index. A table with vector columns refuses a staged commit.
    vectors: bool,
    /// A range-indexed column, which a sorted search reads.
    sorted: Option<&'static str>,
}

const WIDE: Shape = Shape {
    name: "wide",
    schema: wide_schema,
    indexes: || IndexSpec::new().fts("title").range("c0"),
    batch: wide_batch,
    rows: wide_rows,
    query: "SELECT title, c0, c1999 FROM wide WHERE c0 = 9",
    vectors: false,
    sorted: Some("c0"),
};

const VECTOR: Shape = Shape {
    name: "vector",
    schema: vector_schema,
    indexes: || {
        IndexSpec::new()
            .fts("title")
            .vector("emb", DIM, Metric::Cosine)
    },
    batch: vector_batch,
    rows: vector_rows,
    query: "SELECT title FROM vector WHERE title = 'commit 1 row 1'",
    vectors: true,
    sorted: None,
};

/// A connection over `dir` made from `caller`, with a disk cache as a server keeps one, loading
/// manifest parts on demand when `lazy`.
fn connection(caller: Caller, dir: &Path, lazy: bool) -> Connection {
    let (uri, cache) = (dir.join("tables"), dir.join("cache"));
    from_caller(caller, "connect", move || {
        connect_with(
            uri.to_str().expect("utf-8 path"),
            ConnectOptions::new()
                .with_cache_dir(cache)
                .with_lazy_manifest(lazy),
        )
    })
    .expect("connect")
}

/// The rows `batches` hold.
fn rows(batches: &[RecordBatch]) -> usize {
    batches.iter().map(RecordBatch::num_rows).sum()
}

/// A query vector for the vector and hybrid searches.
fn query_vector() -> Vec<f32> {
    distinct_unit_vectors(1, DIM, QUERY_SEED)
}

/// The text searches both table handles offer, so [`text_searches`] makes them on either.
trait TextSearch: Clone + Send + 'static {
    fn bm25(&self) -> Result<Vec<RecordBatch>, InfinoError>;
    fn tokens(&self) -> Result<Vec<RecordBatch>, InfinoError>;
    fn exact(&self, value: &str) -> Result<Vec<RecordBatch>, InfinoError>;
}

impl TextSearch for Supertable {
    fn bm25(&self) -> Result<Vec<RecordBatch>, InfinoError> {
        self.bm25_search("title", SEARCHED, TOP_K, Bm25SearchOptions::new(), None)
    }
    fn tokens(&self) -> Result<Vec<RecordBatch>, InfinoError> {
        self.token_match("title", SEARCHED, BoolMode::Or, None)
    }
    fn exact(&self, value: &str) -> Result<Vec<RecordBatch>, InfinoError> {
        self.exact_match("title", value, None)
    }
}

impl TextSearch for Arc<supertable::Supertable> {
    fn bm25(&self) -> Result<Vec<RecordBatch>, InfinoError> {
        self.bm25_search("title", SEARCHED, TOP_K, Bm25SearchOptions::new(), None)
    }
    fn tokens(&self) -> Result<Vec<RecordBatch>, InfinoError> {
        self.token_match("title", SEARCHED, BoolMode::Or, None)
    }
    fn exact(&self, value: &str) -> Result<Vec<RecordBatch>, InfinoError> {
        self.exact_match("title", value, None)
    }
}

/// Search `table`'s titles from `caller` three ways: ranked, by token, and for the one row whose
/// title is `kept`. Every one of its `n_rows` holds [`SEARCHED`].
fn text_searches(
    caller: Caller,
    name: &str,
    table: &impl TextSearch,
    n_rows: usize,
    kept: &'static str,
) {
    let searching = table.clone();
    let found = from_caller(caller, &format!("bm25_search {name}"), move || {
        searching.bm25()
    })
    .expect("bm25_search");
    assert_eq!(rows(&found), TOP_K, "bm25_search {name}");
    let searching = table.clone();
    let found = from_caller(caller, &format!("token_match {name}"), move || {
        searching.tokens()
    })
    .expect("token_match");
    assert_eq!(rows(&found), n_rows, "token_match {name}");
    let searching = table.clone();
    let found = from_caller(caller, &format!("exact_match {name}"), move || {
        searching.exact(kept)
    })
    .expect("exact_match");
    assert_eq!(rows(&found), 1, "exact_match {name} {kept}");
}

/// Create `shape` in `dir`, then make every other call on it from `caller`, through a connection
/// that loads manifest parts on demand when `lazy`.
fn every_call(caller: Caller, dir: &Path, shape: &'static Shape, lazy: bool) {
    let (name, schema, indexes) = (shape.name, (shape.schema)(), (shape.indexes)());
    let creating = connection(caller, dir, false);
    from_caller(caller, &format!("create_table {name}"), move || {
        creating.create_table(name, schema, indexes)
    })
    .expect("create_table");
    calls_on(caller, &connection(caller, dir, lazy), shape, lazy);
}

/// Open `shape`'s table through `db`, then write, update, delete, optimize, collect garbage,
/// search, count, query, evolve, reindex, bulk-load and drop it, each from `caller`. A handle that
/// loads parts on demand refuses compaction and reindex, so `lazy` leaves both out.
fn calls_on(caller: Caller, db: &Connection, shape: &'static Shape, lazy: bool) {
    let name = shape.name;
    let opening = db.clone();
    let table = from_caller(caller, &format!("open_table {name}"), move || {
        opening.open_table(name)
    })
    .expect("open_table");
    for commit in 0..COMMITS {
        write(caller, &table, shape, commit);
    }
    let (updating, replacement) = (table.clone(), (shape.batch)(COMMITS).slice(0, 1));
    let updated = from_caller(caller, &format!("update {name}"), move || {
        updating.update(col("title").eq(lit(UPDATED)), &replacement)
    })
    .expect("update");
    assert_eq!(updated.matched(), 1, "update {UPDATED}");
    let deleting = table.clone();
    let deleted = from_caller(caller, &format!("delete {name}"), move || {
        deleting.delete(col("title").eq(lit(DELETED)))
    })
    .expect("delete");
    assert_eq!(deleted.matched(), 1, "delete {DELETED}");
    let (optimizing, optimize) = (
        table.clone(),
        if lazy {
            without_compaction()
        } else {
            compacting()
        },
    );
    from_caller(caller, &format!("optimize {name}"), move || {
        optimizing.optimize(&optimize)
    })
    .expect("optimize");
    if shape.vectors {
        let hidden = table
            .local_handle()
            .vector_index_table()
            .expect("a hidden vector index");
        assert!(
            hidden.reader().expect("reader").n_superfiles() > 0,
            "optimize drained {name}'s vectors"
        );
    }
    let collecting = table.clone();
    from_caller(caller, &format!("gc {name}"), move || {
        collecting.gc(Duration::ZERO)
    })
    .expect("gc");
    let live = COMMITS * ROWS - 1;
    text_searches(caller, name, &table, live, KEPT);
    counts(caller, name, &table, live);
    if let Some(column) = shape.sorted {
        let searching = table.clone();
        let found = from_caller(caller, &format!("sorted_search {name}"), move || {
            searching.sorted_search(column, true, TOP_K, Some(&[column]))
        })
        .expect("sorted_search");
        assert_eq!(rows(&found), TOP_K, "sorted_search {name}");
    }
    if shape.vectors {
        let searching = table.clone();
        let found = from_caller(caller, &format!("vector_search {name}"), move || {
            searching.vector_search("emb", &query_vector(), TOP_K, None, None)
        })
        .expect("vector_search");
        assert_eq!(rows(&found), TOP_K, "vector_search {name}");
        let searching = table.clone();
        let found = from_caller(caller, &format!("hybrid_search {name}"), move || {
            searching.hybrid_search(
                "title",
                SEARCHED,
                BoolMode::Or,
                "emb",
                &query_vector(),
                TOP_K,
                None,
            )
        })
        .expect("hybrid_search");
        assert_eq!(rows(&found), TOP_K, "hybrid_search {name}");
    }
    let (querying, sql) = (db.clone(), shape.query);
    let selected = from_caller(caller, &format!("query_sql {name}"), move || {
        querying.query_sql(sql)
    })
    .expect("query_sql");
    assert_eq!(rows(&selected), 1, "{sql}");
    let evolving = table.clone();
    let evolved = from_caller(caller, &format!("apply_schema {name}"), move || {
        let added = FieldPatch::named(ADDED)
            .with_type(DataType::LargeUtf8)
            .with_nullable(true);
        evolving.apply_schema(&SchemaPatch::new(vec![added]), None)
    })
    .expect("apply_schema");
    assert!(
        evolved.fields().iter().any(|f| f.name == ADDED),
        "{ADDED} added"
    );
    if lazy {
        drop(table);
    } else {
        reindex(caller, name, table);
    }
    load(caller, db, shape);
    let dropping = db.clone();
    from_caller(caller, &format!("drop_table {name}"), move || {
        dropping.drop_table(name, true)
    })
    .expect("drop_table");
}

#[test]
fn a_wide_table_fits_a_worker_stack() {
    for caller in callers(MEASURED.wide) {
        let dir = TempDir::new().expect("tempdir");
        every_call(caller, dir.path(), &WIDE, false);
    }
}

#[test]
fn a_vector_table_fits_a_worker_stack() {
    for caller in callers(MEASURED.vector) {
        let dir = TempDir::new().expect("tempdir");
        every_call(caller, dir.path(), &VECTOR, false);
    }
}

/// Write commit `commit` of `shape` to `table` from `caller`: [`JSON_COMMIT`] as JSON rows,
/// [`STAGED_COMMIT`] staged and then committed on a table with no vector columns, and every other
/// commit appended. Each way lands the same rows.
fn write(caller: Caller, table: &Supertable, shape: &'static Shape, commit: usize) {
    let name = shape.name;
    if commit == JSON_COMMIT {
        let (table, docs) = (table.clone(), (shape.rows)(commit));
        from_caller(caller, &format!("append_rows {name}"), move || {
            table.append_rows(&docs, None)
        })
        .expect("append_rows");
    } else if commit == STAGED_COMMIT && !shape.vectors {
        let (staging, batch) = (table.clone(), (shape.batch)(commit));
        let staged = from_caller(caller, &format!("stage {name}"), move || {
            staging.stage(&batch)
        })
        .expect("stage");
        let committing = table.clone();
        from_caller(caller, &format!("commit_staged {name}"), move || {
            committing.commit_staged(&[staged], None)
        })
        .expect("commit_staged");
    } else {
        let (table, batch) = (table.clone(), (shape.batch)(commit));
        from_caller(caller, &format!("append {name}"), move || {
            table.append(&batch, None)
        })
        .expect("append");
    }
}

/// Count `table`'s `live` rows from `caller`: every row and the one titled [`KEPT`] in one call,
/// and the rows per title, each held by one row.
fn counts(caller: Caller, name: &str, table: &Supertable, live: usize) {
    let counting = table.clone();
    let counted = from_caller(caller, &format!("count_where {name}"), move || {
        counting.count_where(&[lit(true), col("title").eq(lit(KEPT))])
    })
    .expect("count_where");
    assert_eq!(counted, [live as u64, 1], "count_where {name}");
    let counting = table.clone();
    let titles = from_caller(caller, &format!("value_counts {name}"), move || {
        counting.value_counts("title")
    })
    .expect("value_counts");
    assert_eq!(titles.num_rows(), live, "value_counts {name}");
}

/// Ask `table` from `caller` how far behind its indexes are and what a reindex would repair, then
/// reindex it.
fn reindex(caller: Caller, name: &str, table: Supertable) {
    let asking = table.clone();
    from_caller(caller, &format!("index_staleness {name}"), move || {
        asking.index_staleness(&ReindexOptions::default())
    })
    .expect("index_staleness");
    let planning = table.clone();
    from_caller(caller, &format!("reindex_plan {name}"), move || {
        planning.reindex_plan(&ReindexOptions::default())
    })
    .expect("reindex_plan");
    from_caller(caller, &format!("reindex {name}"), move || {
        table.reindex(&ReindexOptions::default())
    })
    .expect("reindex");
}

/// Bulk-load `shape`'s commits from `caller` into a table of its columns with no index, then drop
/// that table.
fn load(caller: Caller, db: &Connection, shape: &'static Shape) {
    let loaded = format!("{}_loaded", shape.name);
    let (creating, table_name, schema) = (db.clone(), loaded.clone(), (shape.schema)());
    let table = from_caller(caller, &format!("create_table {loaded}"), move || {
        creating.create_table(&table_name, schema, IndexSpec::new())
    })
    .expect("create_table");
    let batches = RecordBatchIterator::new(
        (0..COMMITS).map(|commit| Ok((shape.batch)(commit))),
        (shape.schema)(),
    );
    let n_rows = from_caller(caller, &format!("hydrate {loaded}"), move || {
        table.hydrate(batches, COMMITS * ROWS)
    })
    .expect("hydrate");
    assert_eq!(n_rows, COMMITS * ROWS, "hydrate {loaded}");
    let dropping = db.clone();
    from_caller(caller, &format!("drop_table {loaded}"), move || {
        dropping.drop_table(&loaded, true)
    })
    .expect("drop_table");
}

/// A connection that loads manifest parts on demand writes, maintains and reads a table another
/// connection created.
#[test]
fn a_lazy_connection_fits_a_worker_stack() {
    for caller in callers(MEASURED.lazy) {
        let dir = TempDir::new().expect("tempdir");
        every_call(caller, dir.path(), &VECTOR, true);
    }
}

/// Commit one row through `table` from `caller`.
fn commit_on(caller: Caller, what: &str, table: &Arc<supertable::Supertable>, commit: usize) {
    let table = Arc::clone(table);
    from_caller(caller, what, move || {
        let mut writer = table.writer().expect("writer");
        writer
            .append(&build_title_batch(&[&format!("commit {commit}")]))
            .expect("append");
        writer.commit().map(drop)
    })
    .expect("commit");
}

/// A table with a manifest part per superfile: a handle holding every part compacts it, then a
/// handle that loads parts on demand opens, writes, maintains and reads it, so every call walks the
/// parts.
#[test]
fn a_many_part_table_fits_a_worker_stack() {
    for caller in callers(MEASURED.many_part) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path().join("table")).expect("provider"));
        let cache = default_disk_cache(Arc::clone(&storage), &dir.path().join("cache"));
        let options = move || {
            default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_disk_cache(Arc::clone(&cache))
                .with_target_superfiles_per_part(SUPERFILES_PER_PART)
        };
        let creating = options.clone();
        let eager = Arc::new(
            from_caller(caller, "create many-part", move || {
                supertable::Supertable::create(creating())
            })
            .expect("create"),
        );
        for commit in 0..COMMITS {
            commit_on(caller, "commit many-part", &eager, commit);
        }
        let compacting_handle = Arc::clone(&eager);
        from_caller(caller, "compact many-part", move || {
            compacting_handle.optimize(&compacting())
        })
        .expect("compact");

        let lazy = Arc::new(
            from_caller(caller, "open many-part lazily", move || {
                supertable::Supertable::open(options().with_eager_load_threshold(0))
            })
            .expect("open lazily"),
        );
        for commit in COMMITS..2 * COMMITS {
            commit_on(caller, "commit many-part lazily", &lazy, commit);
        }
        let optimizing = Arc::clone(&lazy);
        from_caller(caller, "optimize many-part lazily", move || {
            optimizing.optimize(&without_compaction())
        })
        .expect("optimize");
        let collecting = Arc::clone(&lazy);
        from_caller(caller, "gc many-part lazily", move || {
            collecting.gc(Duration::ZERO).map(drop)
        })
        .expect("gc");
        text_searches(caller, "many-part lazily", &lazy, 2 * COMMITS, "commit 1");
        let selected = from_caller(caller, "query_sql many-part lazily", move || {
            lazy.reader()
                .expect("reader")
                .query_sql("SELECT title FROM supertable WHERE title = 'commit 1'")
        })
        .expect("query_sql");
        assert_eq!(rows(&selected), 1, "one row holds 'commit 1'");
    }
}

/// Whether the test `name` passes with its calls on a `stack`-byte stack, run in a child process
/// because an overflow aborts the process. Any other failure panics, so it cannot pass for a
/// deeper stack.
fn passes_with(name: &str, stack: usize) -> bool {
    let child = Command::new(current_exe().expect("this test binary"))
        .args([name, "--exact", "--test-threads=1"])
        .env(STACK_ENV, stack.to_string())
        .output()
        .expect("run the child");
    let stdout = String::from_utf8_lossy(&child.stdout);
    if child.status.success() && stdout.contains(ONE_PASSED) {
        return true;
    }
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(
        stderr.contains(OVERFLOWED),
        "{name} failed on a {stack}-byte stack without overflowing it:\n{stdout}{stderr}"
    );
    false
}

/// The smallest stack, to [`SEARCH_STEP`], each shape passes with, against its budget: the headroom
/// a change spends.
#[test]
#[ignore = "a diagnostic: reruns every shape many times"]
fn smallest_stack_of_each_shape() {
    for (name, measured) in SHAPE_TESTS {
        let (mut fails, mut passes) = (0, DEFAULT_STACK * 2);
        assert!(
            passes_with(name, passes),
            "{name} fails with {passes} bytes"
        );
        while passes - fails > SEARCH_STEP {
            let mid = (fails + passes) / 2 / SEARCH_STEP * SEARCH_STEP;
            match passes_with(name, mid) {
                true => passes = mid,
                false => fails = mid,
            }
        }
        eprintln!(
            "{name}: smallest stack {} KiB, budget {} KiB",
            passes >> 10,
            (measured + STACK_MARGIN) >> 10
        );
    }
}
