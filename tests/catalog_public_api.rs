// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! End-to-end tour of the public catalog surface on a local-filesystem
//! connection — the shipped `infino::*` API only, no engine internals.
//!
//! The public `Supertable` wrapper delegates every operation through the
//! `Table` trait seam to the engine handle; these tests pin that seam for
//! the operations no other test reaches through the catalog layer (schema,
//! vector + hybrid search, optimize, gc, SQL over a registered table, drop
//! with purge) so a wiring regression in the wrapper — not just in the
//! engine — fails loudly.

#![deny(clippy::unwrap_used)]

use std::{
    fmt::Debug,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use infino::datafusion_expr::{col, lit};
use infino::{
    BoolMode, Connection, FieldPatch, IdempotencyToken, IndexSpec, InfinoError, Metric,
    OptimizeOptions, SchemaPatch, Supertable, TokenStatus,
    arrow_array::{
        Array, FixedSizeListArray, Float32Array, LargeStringArray, RecordBatch, StringArray,
        StringViewArray, TimestampMillisecondArray, UInt64Array,
    },
    arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit},
    connect,
};
use serde_json::Value;
use tempfile::TempDir;

/// Embedding width for the vector column — the engine's minimum.
const EMB_DIM: usize = 16;
/// Top-K for every search here; larger than the corpus so ranking, not
/// truncation, decides the assertions.
const SEARCH_TOP_K: usize = 10;

/// Titles committed in the first batch (one commit == one superfile).
const FIRST_BATCH: &[&str] = &["the quick brown fox", "a lazy sleeping dog"];
/// Titles committed in the second batch, so maintenance has two
/// superfiles to compact.
const SECOND_BATCH: &[&str] = &["a red clever fox fox", "an old grey wolf"];

// Companion fixtures.
/// The purpose of the companion most tests declare: a ledger of what has
/// been loaded into the table.
const LEDGER: &str = "ledger";
/// A second companion's purpose.
const AUDIT: &str = "audit";
/// What every hidden table's directory name under its table starts with.
const HIDDEN_DIR_PREFIX: &str = "_infino_";
/// Directory-name suffix of the hidden vector index under a table.
const VECTOR_INDEX_DIR_SUFFIX: &str = "_vector_index";
/// The manifest-list key recording a table's companions.
const COMPANIONS_KEY: &str = "companions";
/// The directory holding a table's manifest pointer, and the pointer's name.
const POINTER_DIR: &str = "_supertable";
const POINTER_FILE: &str = "current";
/// The pointer line naming the current manifest list.
const MANIFEST_URI_LINE: &str = "manifest_uri=";
/// Keys the ledger records, and the rows each yielded.
const LEDGER_KEYS: [&str; 2] = [
    "events/2026-01-01/part-0.json",
    "events/2026-01-02/part-0.json",
];
const LEDGER_ROWS: [u64; 2] = [690, 12];
/// Events the audit companion records.
const AUDIT_EVENTS: [&str; 2] = ["loaded", "replaced"];
/// The column a schema patch adds to the ledger, and the value written to it.
const NOTE: &str = "note";
const NOTE_VALUE: &str = "rewritten upstream";
/// A purpose length one past the 64 characters a purpose may have.
const TOO_LONG_PURPOSE: usize = 65;
/// A uuid in the shape the engine names a companion's directory with, for a
/// second, unrecorded copy of one.
const STRAY_UUID: &str = "00000000-0000-4000-8000-000000000000";
/// What the error for an ambiguous re-attach says.
const AMBIGUOUS_MARK: &str = "none is attached";

fn vector_field(dim: usize) -> DataType {
    DataType::FixedSizeList(
        Arc::new(Field::new("item", DataType::Float32, false)),
        dim as i32,
    )
}

fn table_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("emb", vector_field(EMB_DIM), false),
    ]))
}

/// Deterministic unit embedding: one-hot at `row % EMB_DIM`, so a query
/// with row `r`'s own embedding ranks row `r` first under cosine.
fn unit_embedding(row: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; EMB_DIM];
    v[row % EMB_DIM] = 1.0;
    v
}

fn build_batch(schema: SchemaRef, titles: &[&str], first_row_offset: usize) -> RecordBatch {
    let title_arr = LargeStringArray::from(titles.to_vec());
    let flat: Vec<f32> = (0..titles.len())
        .flat_map(|i| unit_embedding(first_row_offset + i))
        .collect();
    let values = Float32Array::from(flat);
    let emb_arr = FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        EMB_DIM as i32,
        Arc::new(values),
        None,
    );
    RecordBatch::try_new(schema, vec![Arc::new(title_arr), Arc::new(emb_arr)]).expect("valid batch")
}

/// First projected `title` value across the returned batches.
fn first_title(batches: &[RecordBatch]) -> String {
    let batch = batches.iter().find(|b| b.num_rows() > 0).expect("a hit");
    let idx = batch.schema().index_of("title").expect("title projected");
    let column = batch.column(idx);
    if let Some(arr) = column.as_any().downcast_ref::<LargeStringArray>() {
        arr.value(0).to_string()
    } else {
        column
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("title is utf8")
            .value(0)
            .to_string()
    }
}

#[test]
fn public_surface_search_maintain_query_and_drop() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");

    let schema = table_schema();
    let docs = db
        .create_table(
            "docs",
            schema.clone(),
            IndexSpec::new()
                .fts("title")
                .vector("emb", EMB_DIM, Metric::Cosine),
        )
        .expect("create_table");

    // Two appends == two commits == two superfiles, so optimize below has
    // real work and gc has real orphans afterwards.
    docs.append(&build_batch(schema.clone(), FIRST_BATCH, 0), None)
        .expect("append 1");
    docs.append(
        &build_batch(schema.clone(), SECOND_BATCH, FIRST_BATCH.len()),
        None,
    )
    .expect("append 2");

    // Schema round-trips through the wrapper: exactly the declared payload
    // columns. The auto-injected `_id` primary key is not part of the
    // declared schema — it materializes in query projections only.
    let table_schema = docs.schema();
    assert!(table_schema.index_of("title").is_ok());
    assert!(table_schema.index_of("emb").is_ok());
    assert!(
        table_schema.index_of("_id").is_err(),
        "the engine-injected id column stays out of the declared schema"
    );

    // Vector kNN: querying with row 0's own embedding ranks row 0 first
    // under cosine.
    let knn = docs
        .vector_search(
            "emb",
            &unit_embedding(0),
            SEARCH_TOP_K,
            None,
            Some(&["_id", "title", "score"]),
        )
        .expect("vector_search");
    assert_eq!(first_title(&knn), FIRST_BATCH[0]);

    // Hybrid: the text leg pins "fox" rows — the second-batch fox
    // carries tf=2 so BM25 ranks it first under corpus-wide (global)
    // statistics — and the vector leg (row 2's own embedding) agrees,
    // so the combined ranking puts the second-batch fox on top.
    let hybrid = docs
        .hybrid_search(
            "title",
            "fox",
            BoolMode::Or,
            "emb",
            &unit_embedding(FIRST_BATCH.len()),
            SEARCH_TOP_K,
            Some(&["_id", "title", "score"]),
        )
        .expect("hybrid_search");
    assert_eq!(first_title(&hybrid), SECOND_BATCH[0]);

    // The public wrapper's Debug is hand-written (dyn Table is not Debug);
    // it must render without reaching the engine.
    assert!(format!("{docs:?}").contains("Supertable"));

    // SQL over the registered table goes through the connection's
    // DataFusion path.
    let counted = db
        .query_sql("SELECT COUNT(*) AS n FROM docs")
        .expect("query_sql");
    let n: i64 = counted
        .iter()
        .filter(|b| b.num_rows() > 0)
        .map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<infino::arrow_array::Int64Array>()
                .expect("count is int64")
                .value(0)
        })
        .sum();
    assert_eq!(n as usize, FIRST_BATCH.len() + SECOND_BATCH.len());

    // Storage accounting sees the committed superfiles.
    let bytes = db.table_storage_bytes("docs").expect("storage bytes");
    assert!(bytes > 0, "committed table must have a nonzero footprint");

    // Maintenance through the wrapper: optimize compacts the two small
    // superfiles, gc reclaims what the swap orphaned. Every row must
    // survive the rewrite.
    docs.optimize(&OptimizeOptions::default())
        .expect("optimize");
    let report = docs.gc(Duration::ZERO).expect("gc");
    assert_eq!(report.delete_errors, 0);
    let post_maintenance = docs
        .vector_search(
            "emb",
            &unit_embedding(0),
            SEARCH_TOP_K,
            None,
            Some(&["_id", "title", "score"]),
        )
        .expect("vector_search after optimize+gc");
    assert_eq!(first_title(&post_maintenance), FIRST_BATCH[0]);

    // Drop with purge deletes the table's storage subtree and unregisters
    // the name.
    db.drop_table("docs", true).expect("drop_table purge");
    assert!(
        db.list_tables().expect("list_tables").is_empty(),
        "dropped table must leave the catalog empty"
    );
    assert!(
        db.open_table("docs").is_err(),
        "dropped table must not reopen"
    );
}

#[test]
fn open_table_returns_a_live_handle_on_a_fresh_connection() {
    // A second connection to the same directory must see the table by
    // catalog lookup alone (no shared in-process state) and search it.
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    {
        let db = connect(&uri).expect("connect");
        let schema = table_schema();
        let docs = db
            .create_table(
                "docs",
                schema.clone(),
                IndexSpec::new()
                    .fts("title")
                    .vector("emb", EMB_DIM, Metric::Cosine),
            )
            .expect("create_table");
        docs.append(&build_batch(schema, FIRST_BATCH, 0), None)
            .expect("append");
    }

    let db = connect(&uri).expect("reconnect");
    assert_eq!(db.list_tables().expect("list"), vec!["docs".to_string()]);
    let docs = db.open_table("docs").expect("open_table");
    let hits = docs
        .vector_search(
            "emb",
            &unit_embedding(1),
            SEARCH_TOP_K,
            None,
            Some(&["_id", "title", "score"]),
        )
        .expect("vector_search");
    assert_eq!(first_title(&hits), FIRST_BATCH[1]);
}

/// A title-only schema: a table with no vector column, so no vector index.
fn title_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "title",
        DataType::LargeUtf8,
        false,
    )]))
}

fn title_batch(titles: &[&str]) -> RecordBatch {
    RecordBatch::try_new(
        title_schema(),
        vec![Arc::new(LargeStringArray::from(titles.to_vec()))],
    )
    .expect("title batch")
}

/// The ledger companion's schema, as a caller declares it: a key, full-text
/// indexed so exact matches run on it, and a row count.
fn ledger_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("key", DataType::LargeUtf8, false),
        Field::new("rows", DataType::UInt64, true),
    ]))
}

fn ledger_indexes() -> IndexSpec {
    IndexSpec::new().fts("key")
}

/// The audit companion's schema: one indexed event name.
fn audit_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "event",
        DataType::LargeUtf8,
        false,
    )]))
}

/// The docs table declared with the ledger companion.
fn docs_with_ledger() -> IndexSpec {
    IndexSpec::new()
        .fts("title")
        .companion(LEDGER, ledger_schema(), ledger_indexes())
}

/// One ledger row per fixture key.
fn ledger_batch(ledger: &Supertable) -> RecordBatch {
    RecordBatch::try_new(
        ledger.schema(),
        vec![
            Arc::new(LargeStringArray::from(LEDGER_KEYS.to_vec())),
            Arc::new(UInt64Array::from(LEDGER_ROWS.to_vec())),
        ],
    )
    .expect("ledger rows match the ledger schema")
}

/// The `rows` of every ledger row an exact match on `key` returns.
fn rows_for(ledger: &Supertable, key: &str) -> Vec<u64> {
    ledger
        .exact_match("key", key, Some(&["rows"]))
        .expect("exact_match on key")
        .iter()
        .flat_map(|b| {
            let arr = b
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .expect("rows is u64");
            (0..arr.len()).map(|i| arr.value(i)).collect::<Vec<_>>()
        })
        .collect()
}

/// Rows of `table` a token match for `word` on `column` finds.
fn matches(table: &Supertable, column: &str, word: &str) -> usize {
    table
        .token_match(column, word, BoolMode::Or, None)
        .expect("token_match")
        .iter()
        .map(RecordBatch::num_rows)
        .sum()
}

/// A connection's ledger handle, which the test expects to exist.
fn ledger_of(docs: &Supertable) -> Supertable {
    docs.companion(LEDGER)
        .expect("the ledger opens")
        .expect("the table has a ledger")
}

/// Every directory under `root` named like a hidden table with `suffix`.
fn hidden_dirs(root: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("dir entry").path();
            if !path.is_dir() {
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with(HIDDEN_DIR_PREFIX) && name.ends_with(suffix) {
                found.push(path.clone());
            }
            stack.push(path);
        }
    }
    found
}

/// The directory-name suffix of a companion of `purpose`.
fn companion_suffix(purpose: &str) -> String {
    format!("_{purpose}")
}

/// Files anywhere under `root`.
fn files_under(root: &Path) -> usize {
    let mut n = 0;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else {
                n += 1;
            }
        }
    }
    n
}

/// The user table's directory under `root`: the one holding a manifest
/// pointer outside every hidden table's directory.
fn table_dir(root: &Path) -> PathBuf {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if dir.join(POINTER_DIR).join(POINTER_FILE).is_file() {
            found.push(dir.clone());
        }
        for entry in fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("dir entry").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() && !name.starts_with(HIDDEN_DIR_PREFIX) {
                stack.push(path);
            }
        }
    }
    assert_eq!(found.len(), 1, "one user table under {root:?}: {found:?}");
    found.remove(0)
}

/// The manifest list the pointer of the table at `dir` names.
fn current_list(dir: &Path) -> PathBuf {
    let pointer =
        fs::read_to_string(dir.join(POINTER_DIR).join(POINTER_FILE)).expect("read pointer");
    let uri = pointer
        .lines()
        .find_map(|line| line.strip_prefix(MANIFEST_URI_LINE))
        .expect("the pointer names a list");
    dir.join(uri)
}

/// The table's current manifest list, as JSON.
fn current_list_json(root: &Path) -> Value {
    let bytes = fs::read(current_list(&table_dir(root))).expect("read list");
    serde_json::from_slice(&bytes).expect("the list is JSON")
}

/// The prefix the table's current manifest list records for `purpose`.
fn recorded_companion(root: &Path, purpose: &str) -> Option<String> {
    current_list_json(root)
        .get(COMPANIONS_KEY)
        .and_then(|companions| companions.get(purpose))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// Rewrite the table's current manifest list without its companions, as an
/// engine older than companions writes it on its next commit.
fn drop_companions_from_list(root: &Path) {
    let path = current_list(&table_dir(root));
    let mut list: Value =
        serde_json::from_slice(&fs::read(&path).expect("read list")).expect("the list is JSON");
    let removed = list
        .as_object_mut()
        .expect("the list is an object")
        .remove(COMPANIONS_KEY);
    assert!(removed.is_some(), "the list recorded companions");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&list).expect("encode list"),
    )
    .expect("write list");
}

/// Copy the directory `from` to `to`, files and all.
fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("create_dir");
    for entry in fs::read_dir(from).expect("read_dir") {
        let path = entry.expect("dir entry").path();
        let target = to.join(path.file_name().expect("a name"));
        if path.is_dir() {
            copy_dir(&path, &target);
        } else {
            fs::copy(&path, &target).expect("copy");
        }
    }
}

/// A table created with a companion has one: written and read through the
/// handle the table gives, recorded on the table's manifest, reopened from
/// it by a fresh connection, never listed, and purged with the table.
#[test]
fn a_companion_is_hidden_reopened_and_purged_with_its_table() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    {
        let db = connect(&uri).expect("connect");
        let docs = db
            .create_table("docs", title_schema(), docs_with_ledger())
            .expect("create_table with a companion");
        let ledger = ledger_of(&docs);
        ledger.append(&ledger_batch(&ledger), None).expect("append");
        assert_eq!(rows_for(&ledger, LEDGER_KEYS[0]), vec![LEDGER_ROWS[0]]);
        assert_eq!(db.list_tables().expect("list"), vec!["docs".to_string()]);
    }
    let ledger_dirs = hidden_dirs(dir.path(), &companion_suffix(LEDGER));
    assert_eq!(ledger_dirs.len(), 1, "one companion under the table");
    assert!(
        files_under(&ledger_dirs[0]) > 0,
        "the companion holds objects"
    );
    assert!(
        hidden_dirs(dir.path(), VECTOR_INDEX_DIR_SUFFIX).is_empty(),
        "no vector columns, no vector index"
    );
    let recorded = recorded_companion(dir.path(), LEDGER).expect("the manifest records it");
    assert!(ledger_dirs[0].ends_with(&recorded));

    // A fresh connection finds the companion from the manifest alone, and
    // a row can be replaced: delete it, append the new one.
    let db = connect(&uri).expect("reconnect");
    assert_eq!(db.list_tables().expect("list"), vec!["docs".to_string()]);
    let ledger = ledger_of(&db.open_table("docs").expect("open_table"));
    assert_eq!(rows_for(&ledger, LEDGER_KEYS[1]), vec![LEDGER_ROWS[1]]);
    let stats = ledger
        .delete(col("rows").eq(lit(LEDGER_ROWS[1])))
        .expect("delete a row");
    assert_eq!(stats.n_tombstoned(), 1);
    assert!(rows_for(&ledger, LEDGER_KEYS[1]).is_empty());
    assert_eq!(rows_for(&ledger, LEDGER_KEYS[0]), vec![LEDGER_ROWS[0]]);

    db.drop_table("docs", true).expect("drop_table purge");
    // Purge deletes objects; a local directory may outlive its last file.
    assert_eq!(
        hidden_dirs(dir.path(), &companion_suffix(LEDGER))
            .iter()
            .map(|d| files_under(d))
            .sum::<usize>(),
        0,
        "purge removes the companion's objects with the table"
    );
}

/// Event times (ms since the epoch) on one host for the window-order test:
/// gaps of 1 s and 5 s between them.
const EVENT_MS: [i64; 3] = [1_000, 2_000, 7_000];
const EVENT_HOST: &str = "app-01";

/// A window ordered by a time difference ranks its rows by it: the gap
/// between consecutive events, widest first. DataFusion before 56 refused
/// such an order from its type coercion; the engine still reports that
/// refusal, for a type DataFusion cannot order by, as `Unsupported` (see the
/// error mapping's own tests).
#[test]
fn a_window_ordered_by_a_time_difference_ranks_its_rows() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("h", DataType::LargeUtf8, false),
        Field::new("t", DataType::Timestamp(TimeUnit::Millisecond, None), false),
    ]));
    let events = db
        .create_table("events", schema.clone(), IndexSpec::new())
        .expect("create_table");
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(LargeStringArray::from(vec![EVENT_HOST; EVENT_MS.len()])),
            Arc::new(TimestampMillisecondArray::from(EVENT_MS.to_vec())),
        ],
    )
    .expect("events batch");
    events.append(&batch, None).expect("append");
    let batches = db
        .query_sql(
            "WITH e AS (SELECT h, t, LAG(t) OVER (PARTITION BY h ORDER BY t) prev FROM events) \
             SELECT t, ROW_NUMBER() OVER (PARTITION BY h ORDER BY t - prev DESC) rn \
             FROM e WHERE prev IS NOT NULL ORDER BY rn",
        )
        .expect("a window ordered by a duration");
    let ranked: Vec<(i64, u64)> = batches
        .iter()
        .flat_map(|batch| {
            let t = batch
                .column(0)
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .expect("t");
            let rn = batch
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .expect("rn");
            (0..batch.num_rows())
                .map(|i| (t.value(i), rn.value(i)))
                .collect::<Vec<_>>()
        })
        .collect();
    // The 5 s gap before the last event ranks first, the 1 s gap second.
    assert_eq!(ranked, vec![(EVENT_MS[2], 1), (EVENT_MS[1], 2)]);
}

/// A table created without companions has none, finds none under its
/// location, and its manifest list carries no key for them: it is the list
/// an engine without companions writes.
#[test]
fn a_table_without_companions_has_none_and_an_unchanged_list() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    let db = connect(&uri).expect("connect");
    let docs = db
        .create_table("docs", title_schema(), IndexSpec::new().fts("title"))
        .expect("create_table");
    docs.append(&title_batch(FIRST_BATCH), None)
        .expect("append");
    assert!(docs.companion(LEDGER).expect("no error").is_none());
    let reopened = connect(&uri)
        .expect("reconnect")
        .open_table("docs")
        .expect("open_table");
    assert!(reopened.companion(LEDGER).expect("no error").is_none());
    assert!(hidden_dirs(dir.path(), "").is_empty());
    assert!(
        current_list_json(dir.path()).get(COMPANIONS_KEY).is_none(),
        "no companions writes no key"
    );
}

/// Two companions of different purposes live side by side, each with its
/// own schema and its own full-text index, and both reopen.
#[test]
fn two_companions_each_keep_their_own_schema_and_index() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    {
        let db = connect(&uri).expect("connect");
        let docs = db
            .create_table(
                "docs",
                title_schema(),
                docs_with_ledger().companion(AUDIT, audit_schema(), IndexSpec::new().fts("event")),
            )
            .expect("create_table with two companions");
        let ledger = ledger_of(&docs);
        ledger
            .append(&ledger_batch(&ledger), None)
            .expect("append ledger");
        let audit = docs
            .companion(AUDIT)
            .expect("audit opens")
            .expect("audit exists");
        audit
            .append(
                &RecordBatch::try_new(
                    audit.schema(),
                    vec![Arc::new(LargeStringArray::from(AUDIT_EVENTS.to_vec()))],
                )
                .expect("audit rows"),
                None,
            )
            .expect("append audit");
        assert_eq!(db.list_tables().expect("list"), vec!["docs".to_string()]);
    }
    assert_eq!(hidden_dirs(dir.path(), &companion_suffix(LEDGER)).len(), 1);
    assert_eq!(hidden_dirs(dir.path(), &companion_suffix(AUDIT)).len(), 1);

    let docs = connect(&uri)
        .expect("reconnect")
        .open_table("docs")
        .expect("open_table");
    let ledger = ledger_of(&docs);
    let audit = docs
        .companion(AUDIT)
        .expect("audit opens")
        .expect("audit exists");
    assert_eq!(rows_for(&ledger, LEDGER_KEYS[0]), vec![LEDGER_ROWS[0]]);
    assert_eq!(matches(&audit, "event", AUDIT_EVENTS[1]), 1);
    assert!(ledger.schema().index_of("event").is_err());
    assert!(audit.schema().index_of("key").is_err());
    assert!(docs.companion("unknown").expect("no error").is_none());
}

/// A companion declaration the engine cannot honor is refused at create,
/// and nothing is registered.
#[test]
fn an_invalid_companion_declaration_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let ledger = |purpose: &str| {
        IndexSpec::new()
            .fts("title")
            .companion(purpose, ledger_schema(), ledger_indexes())
    };
    let refused = [
        ("an empty purpose", ledger("")),
        ("an uppercase purpose", ledger("Ledger")),
        ("a purpose with a dash", ledger("source-files")),
        ("the vector index's suffix", ledger("vector_index")),
        (
            "a purpose past the bound",
            ledger(&"a".repeat(TOO_LONG_PURPOSE)),
        ),
        (
            "a purpose declared twice",
            ledger(LEDGER).companion(LEDGER, ledger_schema(), ledger_indexes()),
        ),
        (
            "a companion with a companion",
            IndexSpec::new().fts("title").companion(
                LEDGER,
                ledger_schema(),
                ledger_indexes().companion(AUDIT, audit_schema(), IndexSpec::new()),
            ),
        ),
    ];
    for (what, spec) in refused {
        let err = db
            .create_table("docs", title_schema(), spec)
            .expect_err(what);
        assert!(matches!(err, InfinoError::Config(_)), "{what}: {err:?}");
    }
    assert!(db.list_tables().expect("list").is_empty());

    let docs = db
        .create_table("docs", title_schema(), IndexSpec::new().fts("title"))
        .expect("create_table");
    let err = docs.companion("Ledger").expect_err("an invalid purpose");
    assert!(matches!(err, InfinoError::Config(_)), "got {err:?}");
}

/// A companion whose pointer is gone does not stop its table opening: the
/// table reads and writes as before, and only the caller asking for the
/// companion sees its error.
#[test]
fn a_companion_that_fails_to_open_leaves_its_table_usable() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    {
        let db = connect(&uri).expect("connect");
        let docs = db
            .create_table("docs", title_schema(), docs_with_ledger())
            .expect("create_table");
        docs.append(&title_batch(FIRST_BATCH), None)
            .expect("append");
        let ledger = ledger_of(&docs);
        ledger.append(&ledger_batch(&ledger), None).expect("append");
    }
    let ledger_dir = hidden_dirs(dir.path(), &companion_suffix(LEDGER)).remove(0);
    fs::remove_file(ledger_dir.join(POINTER_DIR).join(POINTER_FILE)).expect("remove pointer");

    let docs = connect(&uri)
        .expect("reconnect")
        .open_table("docs")
        .expect("the table opens without its companion");
    let err = docs
        .companion(LEDGER)
        .expect_err("the companion does not open");
    assert!(
        err.to_string().contains(LEDGER),
        "names the companion: {err}"
    );
    assert_eq!(matches(&docs, "title", "fox"), 1);
    docs.append(&title_batch(SECOND_BATCH), None)
        .expect("the table still takes writes");
    assert_eq!(matches(&docs, "title", "fox"), 2);
    // The table's commits keep the record, so a repaired companion is found
    // again.
    assert!(recorded_companion(dir.path(), LEDGER).is_some());
}

/// The manifest's record of a companion, dropped as an engine without
/// companions drops it on commit, is recovered from the companion's
/// storage location: the companion re-attaches with its rows, and the
/// table's next commit records it again.
#[test]
fn a_lost_companion_record_is_reattached_and_written_back() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    {
        let db = connect(&uri).expect("connect");
        let docs = db
            .create_table("docs", title_schema(), docs_with_ledger())
            .expect("create_table");
        let ledger = ledger_of(&docs);
        ledger.append(&ledger_batch(&ledger), None).expect("append");
    }
    drop_companions_from_list(dir.path());
    assert!(recorded_companion(dir.path(), LEDGER).is_none());

    let docs = connect(&uri)
        .expect("reconnect")
        .open_table("docs")
        .expect("open_table");
    let ledger = ledger_of(&docs);
    assert_eq!(rows_for(&ledger, LEDGER_KEYS[0]), vec![LEDGER_ROWS[0]]);
    assert_eq!(rows_for(&ledger, LEDGER_KEYS[1]), vec![LEDGER_ROWS[1]]);

    docs.append(&title_batch(FIRST_BATCH), None)
        .expect("append");
    let recorded = recorded_companion(dir.path(), LEDGER).expect("the commit records it");
    assert!(hidden_dirs(dir.path(), &companion_suffix(LEDGER))[0].ends_with(&recorded));
}

/// When the record is lost and two companions of the purpose are stored
/// under the table, neither is a safe guess: none is attached.
#[test]
fn two_unrecorded_companions_of_one_purpose_attach_neither() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    {
        let db = connect(&uri).expect("connect");
        db.create_table("docs", title_schema(), docs_with_ledger())
            .expect("create_table");
    }
    let ledger_dir = hidden_dirs(dir.path(), &companion_suffix(LEDGER)).remove(0);
    let stray = ledger_dir
        .parent()
        .expect("under the table")
        .join(format!("{HIDDEN_DIR_PREFIX}{STRAY_UUID}_{LEDGER}"));
    copy_dir(&ledger_dir, &stray);
    drop_companions_from_list(dir.path());

    let docs = connect(&uri)
        .expect("reconnect")
        .open_table("docs")
        .expect("open_table");
    let err = docs.companion(LEDGER).expect_err("ambiguous");
    let message = err.to_string();
    assert!(message.contains(LEDGER), "names the purpose: {message}");
    assert!(
        message.contains(AMBIGUOUS_MARK) && message.contains(STRAY_UUID),
        "says why and names the candidates: {message}"
    );
}

/// A companion's schema evolves through its own handle, and the companion
/// reopens with the evolved schema.
#[test]
fn a_companion_schema_evolves_through_its_handle() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    {
        let db = connect(&uri).expect("connect");
        let docs = db
            .create_table("docs", title_schema(), docs_with_ledger())
            .expect("create_table");
        let ledger = ledger_of(&docs);
        ledger.append(&ledger_batch(&ledger), None).expect("append");
        let patch = SchemaPatch::new(vec![
            FieldPatch::named(NOTE)
                .with_type(DataType::LargeUtf8)
                .with_nullable(true),
        ]);
        let doc = ledger.apply_schema(&patch, None).expect("apply_schema");
        assert!(doc.fields().iter().any(|f| f.name == NOTE));
        let schema = ledger.schema();
        assert!(schema.index_of(NOTE).is_ok());
        let row = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeStringArray::from(vec![
                    "events/2026-01-03/part-0.json",
                ])),
                Arc::new(UInt64Array::from(vec![LEDGER_ROWS[0]])),
                Arc::new(LargeStringArray::from(vec![NOTE_VALUE])),
            ],
        )
        .expect("a row in the evolved schema");
        ledger.append(&row, None).expect("append evolved");
    }

    let docs = connect(&uri)
        .expect("reconnect")
        .open_table("docs")
        .expect("open_table");
    let ledger = ledger_of(&docs);
    assert!(ledger.schema().index_of(NOTE).is_ok());
    let notes = ledger
        .exact_match("key", "events/2026-01-03/part-0.json", Some(&[NOTE]))
        .expect("exact_match");
    let note = notes
        .iter()
        .find(|b| b.num_rows() > 0)
        .expect("the evolved row")
        .column(0)
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .expect("note is utf8")
        .value(0)
        .to_string();
    assert_eq!(note, NOTE_VALUE);
    assert_eq!(rows_for(&ledger, LEDGER_KEYS[0]), vec![LEDGER_ROWS[0]]);
}

/// A table with vector columns and a companion carries both hidden tables,
/// and vector search still runs over its own index.
#[test]
fn a_table_with_vectors_and_a_companion_has_both_hidden_tables() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = table_schema();
    let docs = db
        .create_table(
            "docs",
            schema.clone(),
            IndexSpec::new()
                .fts("title")
                .vector("emb", EMB_DIM, Metric::Cosine)
                .companion(LEDGER, ledger_schema(), ledger_indexes()),
        )
        .expect("create_table");
    docs.append(&build_batch(schema, FIRST_BATCH, 0), None)
        .expect("append");
    let ledger = ledger_of(&docs);
    ledger.append(&ledger_batch(&ledger), None).expect("append");
    assert_eq!(hidden_dirs(dir.path(), &companion_suffix(LEDGER)).len(), 1);
    assert_eq!(hidden_dirs(dir.path(), VECTOR_INDEX_DIR_SUFFIX).len(), 1);
    let hits = docs
        .vector_search(
            "emb",
            &unit_embedding(1),
            SEARCH_TOP_K,
            None,
            Some(&["_id", "title", "score"]),
        )
        .expect("vector_search");
    assert_eq!(first_title(&hits), FIRST_BATCH[1]);
}

/// A connection with no storage refuses companions rather than creating a
/// table without the companion it was asked for.
#[test]
fn a_memory_connection_refuses_companions() {
    let db = connect("memory://").expect("connect");
    let err = db
        .create_table("docs", title_schema(), docs_with_ledger())
        .expect_err("no storage, no companion");
    assert!(matches!(err, InfinoError::Unsupported(_)), "got {err:?}");
    assert!(db.list_tables().expect("list").is_empty());
}

// ---- Fence tokens: a writer that took a scope over cuts the old one off ----

/// The scope two writers of one table hand over between them.
const SHARD_SCOPE: &str = "shard-0";
/// The old writer's epoch and the epoch of the writer that takes over.
const OLD_EPOCH: u32 = 1;
const NEW_EPOCH: u32 = 2;
/// The `seq`s the writers commit at. The new writer's barrier commits at
/// the old writer's next `seq`: the epoch alone decides who is replaced.
const FIRST_SEQ: u32 = 0;
const NEXT_SEQ: u32 = 1;
const BARRIER_SEQ: u32 = NEXT_SEQ;
const AFTER_BARRIER_SEQ: u32 = BARRIER_SEQ + 1;
/// Where under a table a delete or update writes before its commit: the
/// WAL documents, and each superfile's tombstone sidecar.
const WAL_DIR: &str = "wal";
const SIDECAR_DIR: &str = "superfiles";
const SIDECAR_EXTENSION: &str = "tombstones";

fn fence(epoch: u32, seq: u32) -> Option<IdempotencyToken<'static>> {
    Some(IdempotencyToken::Fence {
        scope: SHARD_SCOPE,
        epoch,
        seq,
    })
}

/// Files a delete or update has written under the table at `root` ahead of
/// its commit: WAL documents and tombstone sidecars.
fn mutation_files(root: &Path) -> usize {
    let table = table_dir(root);
    let wal = table.join(WAL_DIR);
    let wal_files = if wal.is_dir() { files_under(&wal) } else { 0 };
    let sidecars = fs::read_dir(table.join(SIDECAR_DIR)).map_or(0, |entries| {
        entries
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|x| x == SIDECAR_EXTENSION))
            .count()
    });
    wal_files + sidecars
}

/// Rows the table holds, read through a fresh query.
fn row_count(db: &Connection, table: &str) -> usize {
    db.query_sql(&format!("SELECT title FROM {table}"))
        .expect("sql")
        .iter()
        .map(RecordBatch::num_rows)
        .sum()
}

/// Every `title` across `batches`, sorted.
fn sorted_titles(batches: &[RecordBatch]) -> Vec<String> {
    let mut titles = Vec::new();
    for batch in batches {
        let column = batch.column(batch.schema().index_of("title").expect("title projected"));
        for i in 0..batch.num_rows() {
            let title = if let Some(arr) = column.as_any().downcast_ref::<LargeStringArray>() {
                arr.value(i)
            } else if let Some(arr) = column.as_any().downcast_ref::<StringViewArray>() {
                arr.value(i)
            } else {
                column
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("title is utf8")
                    .value(i)
            };
            titles.push(title.to_string());
        }
    }
    titles.sort();
    titles
}

fn assert_fenced<T: Debug>(result: Result<T, InfinoError>, what: &str) {
    match result {
        Err(InfinoError::Fenced(_)) => {}
        other => panic!("{what}: expected Fenced, got {other:?}"),
    }
}

/// Two connections to one table stand for two processes. Once the new
/// writer commits its barrier (an empty commit under a later epoch), every
/// write the old writer makes under its epoch is refused with `Fenced`: an
/// append, an update and a delete, which leave no WAL document or tombstone
/// behind. The barrier's `seq` equals the old writer's next one, and that
/// write is still refused rather than skipped as a retry. The new writer's
/// own retry of a number the table holds is skipped, not applied twice.
#[test]
fn a_fence_barrier_cuts_the_old_writer_off() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    let old_db = connect(&uri).expect("connect");
    let old = old_db
        .create_table("docs", title_schema(), IndexSpec::new().fts("title"))
        .expect("create_table");
    old.append(
        &title_batch(&["alpha", "bravo"]),
        fence(OLD_EPOCH, FIRST_SEQ),
    )
    .expect("the old writer writes");

    let new_db = connect(&uri).expect("second connection");
    let new = new_db.open_table("docs").expect("open_table");
    new.commit_staged(&[], fence(NEW_EPOCH, BARRIER_SEQ))
        .expect("the barrier commits with no rows");
    assert!(matches!(
        new.idempotency_token_status(
            IdempotencyToken::Fence {
                scope: SHARD_SCOPE,
                epoch: NEW_EPOCH,
                seq: BARRIER_SEQ
            },
            0
        )
        .expect("status"),
        TokenStatus::Committed { seq: Some(_), .. }
    ));
    assert_eq!(row_count(&new_db, "docs"), 2, "the barrier adds no rows");

    assert_fenced(
        old.append(&title_batch(&["charlie"]), fence(OLD_EPOCH, NEXT_SEQ)),
        "an append at the barrier's own seq",
    );
    let before = mutation_files(dir.path());
    assert_fenced(
        old.delete_with_token(col("title").eq(lit("alpha")), fence(OLD_EPOCH, NEXT_SEQ)),
        "delete",
    );
    assert_fenced(
        old.update_with_token(
            col("title").eq(lit("bravo")),
            &title_batch(&["bravo again"]),
            fence(OLD_EPOCH, NEXT_SEQ),
        ),
        "update",
    );
    assert_eq!(
        mutation_files(dir.path()),
        before,
        "a refused delete or update writes no WAL and no tombstone"
    );

    new.append(
        &title_batch(&["delta"]),
        fence(NEW_EPOCH, AFTER_BARRIER_SEQ),
    )
    .expect("the new writer writes");
    new.append(
        &title_batch(&["delta"]),
        fence(NEW_EPOCH, AFTER_BARRIER_SEQ),
    )
    .expect("a retry of a held number is skipped");
    let titles = sorted_titles(&new_db.query_sql("SELECT title FROM docs").expect("sql"));
    assert_eq!(titles, ["alpha", "bravo", "delta"]);
}

/// The fence is the token's, not the handle's: only a write that carries
/// a replaced epoch is refused. The handle the old writer used still takes
/// writes without a token, and optimizes, as any handle does; and two
/// writers sharing one connection's handle are told apart by the epoch
/// each write carries.
#[test]
fn a_fence_binds_only_the_writes_that_carry_it() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    let db = connect(&uri).expect("connect");
    let docs = db
        .create_table("docs", title_schema(), IndexSpec::new().fts("title"))
        .expect("create_table");
    docs.append(&title_batch(&["alpha"]), fence(OLD_EPOCH, FIRST_SEQ))
        .expect("the old writer writes");

    // The new writer goes through the same connection, so the same handle.
    let same_handle = db.open_table("docs").expect("open_table");
    same_handle
        .commit_staged(&[], fence(NEW_EPOCH, BARRIER_SEQ))
        .expect("barrier");
    assert_fenced(
        docs.append(&title_batch(&["late"]), fence(OLD_EPOCH, NEXT_SEQ)),
        "the old writer, through the handle the new one uses",
    );
    same_handle
        .append(
            &title_batch(&["bravo"]),
            fence(NEW_EPOCH, AFTER_BARRIER_SEQ),
        )
        .expect("the new writer writes through the same handle");

    // From another connection the scope moves on again; the first
    // connection's handle, whose writers passed fences, is not itself cut
    // off.
    connect(&uri)
        .expect("second connection")
        .open_table("docs")
        .expect("open_table")
        .commit_staged(&[], fence(NEW_EPOCH + 1, FIRST_SEQ))
        .expect("a third writer takes over");
    docs.append(&title_batch(&["charlie"]), None)
        .expect("a write without a token is not fenced");
    docs.optimize(&OptimizeOptions::default())
        .expect("optimize is not fenced");
    let titles = sorted_titles(&db.query_sql("SELECT title FROM docs").expect("sql"));
    assert_eq!(titles, ["alpha", "bravo", "charlie"]);
}

/// A writer whose view of the table is behind builds its commit against a
/// manifest from before the barrier. Its token check passes there, the
/// pointer swap loses to the barrier, and the retry, built on the fenced
/// manifest, is refused: nothing lands. The barrier commits at the same
/// `seq` the late commit carries; the later epoch still refuses it, where
/// one number for both jobs would have skipped it as a retry and reported
/// it committed.
#[test]
fn a_fence_raised_while_a_commit_is_in_flight_refuses_the_retry() {
    let dir = TempDir::new().expect("tempdir");
    let uri = dir.path().to_str().expect("utf-8 path").to_string();
    let old_db = connect(&uri).expect("connect");
    let old = old_db
        .create_table("docs", title_schema(), IndexSpec::new().fts("title"))
        .expect("create_table");
    old.append(&title_batch(&["alpha"]), fence(OLD_EPOCH, FIRST_SEQ))
        .expect("the old writer writes");
    // Staged under the old view: built and written, not yet published.
    let staged = old.stage(&title_batch(&["late"])).expect("stage");

    let new = connect(&uri)
        .expect("second connection")
        .open_table("docs")
        .expect("open_table");
    new.commit_staged(&[], fence(NEW_EPOCH, BARRIER_SEQ))
        .expect("barrier");

    assert_fenced(
        old.commit_staged(&[staged], fence(OLD_EPOCH, NEXT_SEQ)),
        "a commit built before the barrier",
    );
    assert_eq!(row_count(&old_db, "docs"), 1, "the late rows did not land");
}

/// A `Sequence` token keeps its old rule: a number at or below the one the
/// table holds is skipped, never refused, so a loader replaying from an
/// older checkpoint still works.
#[test]
fn a_sequence_token_still_skips_an_earlier_number() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let docs = db
        .create_table("docs", title_schema(), IndexSpec::new().fts("title"))
        .expect("create_table");
    let seq = |seq: u32| {
        Some(IdempotencyToken::Sequence {
            scope: SHARD_SCOPE,
            seq: u64::from(seq),
        })
    };
    docs.append(&title_batch(&["alpha"]), seq(AFTER_BARRIER_SEQ))
        .expect("append");
    docs.append(&title_batch(&["bravo"]), seq(FIRST_SEQ))
        .expect("an earlier number is skipped");
    assert_eq!(row_count(&db, "docs"), 1);
}

/// An update retried under the number it committed with changes nothing:
/// the replacement rows land once.
#[test]
fn an_update_retried_under_its_token_lands_once() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let docs = db
        .create_table("docs", title_schema(), IndexSpec::new().fts("title"))
        .expect("create_table");
    docs.append(&title_batch(&["alpha"]), fence(OLD_EPOCH, FIRST_SEQ))
        .expect("append");
    let replace = || {
        docs.update_with_token(
            col("title").eq(lit("alpha")),
            &title_batch(&["alpha v2"]),
            fence(OLD_EPOCH, NEXT_SEQ),
        )
    };
    assert_eq!(replace().expect("update").matched(), 1);
    assert_eq!(
        replace().expect("retry").matched(),
        0,
        "the retry is skipped"
    );
    let titles = sorted_titles(&db.query_sql("SELECT title FROM docs").expect("sql"));
    assert_eq!(titles, ["alpha v2"]);
}
