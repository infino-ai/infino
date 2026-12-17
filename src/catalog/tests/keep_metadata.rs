// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A connection that keeps only metadata between queries
//! ([`KeepBetweenQueries::Metadata`]): a query asked again reads the same data
//! as it did the first time, and nothing it read from the data stays behind.

use std::{collections::BTreeSet, ops::Range, sync::Arc};

use arrow_array::{
    FixedSizeListArray, Float32Array, LargeStringArray, RecordBatch, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use datafusion::{
    prelude::{col, lit},
    scalar::ScalarValue,
};
use serde_json::json;

use super::{SUPERFILE_PATH_FRAGMENT, SlowStores, store_marks};
use crate::{
    Bm25FieldsOptions, Bm25SearchOptions, BoolMode, CompactionSettings, ConnectOptions, Connection,
    FieldClause, FtsField, IndexSpec, InfinoError, KeepBetweenQueries, Metric, OptimizeOptions,
    Supertable, connect_with, supertable::keep::dropped_outside_readers,
};

/// The table the tests query.
const TABLE: &str = "keep_logs";
/// Files appended, merged into one before the tests read the table: a merge
/// stores documents grouped by their terms, so the file carries a doc-id map.
const FILES: i64 = 3;
/// Rows in each appended file: enough that the merged file's postings, doc-id
/// map, norms and range index lie past the tail its manifest entry carries,
/// so a query reads them from the file, and that `host`, in every row, spans
/// enough posting blocks for its block table to be kept.
const ROWS_PER_FILE: i64 = 24_000;
/// The time between rows.
const STEP_NANOS: i64 = 9_000_000;
/// The services rows name, in turn: a keyword column to group by.
const SERVICES: [&str; 4] = ["api", "auth", "db", "web"];
/// Rows deleted from the start of the table, so statistics answering a count
/// read the deleted rows.
const DELETED_ROWS: i64 = 100;
/// Superfiles the table holds: the merged one, and one appended after it.
const TABLE_FILES: usize = 2;

/// Each query shape the option must hold for, with a query of the same shape
/// over other terms that runs first, so every file's metadata the shape needs
/// is kept before the query itself runs: the query's two runs then read only
/// its data, and read the same.
const SHAPES: &[(&str, &str, &str)] = &[
    (
        "single-term count",
        "SELECT count(*) FROM keep_logs WHERE text_match(body, 'error')",
        "SELECT count(*) FROM keep_logs WHERE text_match(body, 'warn')",
    ),
    (
        "multi-term count",
        "SELECT count(*) FROM keep_logs WHERE text_match(body, 'connection timeout')",
        "SELECT count(*) FROM keep_logs WHERE text_match(body, 'disk usage')",
    ),
    (
        "phrase count",
        "SELECT count(*) FROM keep_logs WHERE text_match(body, '\"connection timeout\"')",
        "SELECT count(*) FROM keep_logs WHERE text_match(body, '\"disk usage\"')",
    ),
    (
        "top-k rows",
        "SELECT _id, body, score FROM bm25_search('keep_logs', 'body', 'timeout', 10)",
        "SELECT _id, body, score FROM bm25_search('keep_logs', 'body', 'usage', 10)",
    ),
    (
        "keyword group count",
        "SELECT service, count(*) AS c FROM keep_logs WHERE text_match(body, 'error') \
         GROUP BY service ORDER BY service",
        "SELECT service, count(*) AS c FROM keep_logs WHERE text_match(body, 'warn') \
         GROUP BY service ORDER BY service",
    ),
    (
        "minute bucket count",
        "SELECT date_trunc('minute', ts) AS m, count(*) AS c FROM keep_logs \
         WHERE text_match(body, 'error') GROUP BY m ORDER BY m",
        "SELECT date_trunc('minute', ts) AS m, count(*) AS c FROM keep_logs \
         WHERE text_match(body, 'warn') GROUP BY m ORDER BY m",
    ),
    (
        "recent rows",
        "SELECT ts, body FROM keep_logs WHERE text_match(body, 'error') \
         ORDER BY ts DESC LIMIT 20",
        "SELECT ts, body FROM keep_logs WHERE text_match(body, 'warn') \
         ORDER BY ts DESC LIMIT 20",
    ),
    (
        "common-term top-k rows",
        "SELECT _id, score FROM bm25_search('keep_logs', 'body', 'host', 10)",
        "SELECT _id, score FROM bm25_search('keep_logs', 'body', 'served', 10)",
    ),
    (
        "first rows by id",
        "SELECT _id FROM keep_logs WHERE text_match(body, 'error') ORDER BY _id LIMIT 10",
        "SELECT _id FROM keep_logs WHERE text_match(body, 'warn') ORDER BY _id LIMIT 10",
    ),
    (
        "keyword counts with deletes",
        "SELECT service, count(*) AS c FROM keep_logs GROUP BY service ORDER BY service",
        "SELECT count(*) FROM keep_logs WHERE length(service) > 10",
    ),
    (
        "word pattern count",
        "SELECT count(*) FROM keep_logs WHERE regexp_like(lower(body), '(^|[^a-z0-9])timeo')",
        "SELECT count(*) FROM keep_logs WHERE regexp_like(lower(body), '(^|[^a-z0-9])usag')",
    ),
];

/// Write the table to a fresh directory: FILES appends of ROWS_PER_FILE rows
/// merged into one file, then the first DELETED_ROWS rows deleted, then one
/// more append. `ts` is
/// range-indexed, `body` full-text with positions under the analyzer word
/// patterns read a side dictionary for, `service` a keyword.
fn write_table() -> tempfile::TempDir {
    let (conn, dir) = super::storage_conn();
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("body", DataType::LargeUtf8, false),
        Field::new("service", DataType::LargeUtf8, false),
    ]));
    let table = conn
        .create_table(
            TABLE,
            Arc::clone(&schema),
            IndexSpec::new()
                .fts(
                    FtsField::new("body")
                        .analyzer("split_by_non_alpha")
                        .positions(true),
                )
                .fts(FtsField::new("service").analyzer("keyword"))
                .range("ts"),
        )
        .expect("create");
    for file in 0..FILES {
        table
            .append(&rows_batch(&schema, file), None)
            .expect("append");
    }
    table
        .optimize(&OptimizeOptions::compact(CompactionSettings {
            min_superfiles_for_merge: FILES as u64,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
    let deleted = table
        .delete(col("ts").lt(lit(ScalarValue::TimestampNanosecond(
            Some(DELETED_ROWS * STEP_NANOS),
            None,
        ))))
        .expect("delete");
    assert_eq!(deleted.n_tombstoned() as i64, DELETED_ROWS);
    // One more file beside the merged one, so a ranked query weighs more
    // than one file.
    table
        .append(&rows_batch(&schema, FILES), None)
        .expect("append");
    dir
}

/// Row `s`'s body text.
fn body_of(s: i64) -> String {
    match s % 3 {
        0 => format!("host error connection timeout s{s}"),
        1 => format!("host ok request served s{s}"),
        _ => format!("host warn disk usage high s{s}"),
    }
}

/// The `file`th batch of ROWS_PER_FILE rows, continuing the ones before.
fn rows_batch(schema: &Arc<Schema>, file: i64) -> RecordBatch {
    let rows = file * ROWS_PER_FILE..(file + 1) * ROWS_PER_FILE;
    let ts: Vec<i64> = rows.clone().map(|s| s * STEP_NANOS).collect();
    let bodies: Vec<String> = rows.clone().map(body_of).collect();
    let services: Vec<&str> = rows
        .map(|s| SERVICES[s as usize % SERVICES.len()])
        .collect();
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(TimestampNanosecondArray::from(ts)),
            Arc::new(LargeStringArray::from(
                bodies.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
            Arc::new(LargeStringArray::from(services)),
        ],
    )
    .expect("batch")
}

/// A connection to `dir` keeping `keep` between queries, with no disk cache,
/// over storage whose reads are slowed and logged, with the table opened.
fn slow_conn(dir: &tempfile::TempDir, keep: KeepBetweenQueries) -> (Connection, Arc<SlowStores>) {
    let stores = Arc::new(SlowStores::default());
    let wrapping = Arc::clone(&stores);
    let conn = connect_with(
        dir.path().to_str().expect("utf8 path"),
        ConnectOptions::new()
            .with_keep_between_queries(keep)
            .with_storage_wrapper(move |inner| wrapping.wrap(inner)),
    )
    .expect("connect");
    conn.open_table(TABLE).expect("open");
    (conn, stores)
}

/// A read of a superfile: the object and the bytes.
type Read = (String, Option<Range<u64>>);

/// Run `sql` on `conn`, returning its rows and the superfile reads it made,
/// sorted.
fn run(conn: &Connection, stores: &SlowStores, sql: &str) -> (Vec<RecordBatch>, Vec<Read>) {
    let marks = store_marks(stores);
    let rows = conn.query_sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let mut reads: Vec<Read> = marks
        .iter()
        .flat_map(|(store, mark)| store.reads_of_since(SUPERFILE_PATH_FRAGMENT, *mark))
        .collect();
    reads.sort_by(|a, b| {
        (&a.0, a.1.as_ref().map(|r| (r.start, r.end)))
            .cmp(&(&b.0, b.1.as_ref().map(|r| (r.start, r.end))))
    });
    (rows, reads)
}

/// For one shape on a fresh connection keeping `keep`: the other-terms query,
/// then the query twice; the query's two runs' rows and reads.
fn twice_after_warm_up(
    dir: &tempfile::TempDir,
    keep: KeepBetweenQueries,
    sql: &str,
    warm_up: &str,
) -> [(Vec<RecordBatch>, Vec<Read>); 2] {
    let (conn, stores) = slow_conn(dir, keep);
    run(&conn, &stores, warm_up);
    [run(&conn, &stores, sql), run(&conn, &stores, sql)]
}

#[test]
fn a_repeated_query_reads_the_same_data_as_its_first_run() {
    // Per shape (SHAPES), on a fresh connection keeping only metadata, with
    // no disk cache, over slowed and logged storage: the same shape over
    // other terms, then the query twice.
    //  - both runs return the same rows;
    //  - the second run reads superfile bytes, the same reads (object and
    //    range, as a multiset) as the first.
    // Then the same on a connection keeping everything, where some shapes'
    // second run reads less than the first: the comparison sees the caches
    // the option drops.
    // This test pins that nothing a query reads from a file's data serves the
    // query after it: a cache kept across queries makes the second run skip
    // some of the first's reads.
    let dir = write_table();
    let mut cached_by_default = Vec::new();
    for (shape, sql, warm_up) in SHAPES {
        let [(first_rows, first), (second_rows, second)] =
            twice_after_warm_up(&dir, KeepBetweenQueries::Metadata, sql, warm_up);
        assert_eq!(first_rows, second_rows, "{shape}: rows differ");
        assert!(!second.is_empty(), "{shape}: the second run read nothing");
        assert_eq!(
            first, second,
            "{shape}: the second run's reads differ from the first's"
        );
        let [(_, all_first), (_, all_second)] =
            twice_after_warm_up(&dir, KeepBetweenQueries::All, sql, warm_up);
        if all_second.len() < all_first.len() {
            cached_by_default.push(*shape);
        }
    }
    assert!(
        !cached_by_default.is_empty(),
        "keeping everything, no shape read less the second time"
    );
}

#[test]
fn after_a_query_no_dropped_cache_holds_anything() {
    // Every query shape, run on a connection keeping only metadata; after
    // each, for the table:
    //  - every cache CROSS_QUERY_CACHES marks dropped (outside the readers,
    //    and the readers' together) holds nothing;
    //  - its readers are still kept, with their metadata.
    // On a connection keeping everything the same queries leave some of those
    // caches holding something, so the check looks at caches that fill.
    // This test pins the per-query drop: a cache left out of
    // `Supertable::forget_query_data` holds what its query read.
    let dir = write_table();
    let (conn, stores) = slow_conn(&dir, KeepBetweenQueries::Metadata);
    let all_dir = write_table();
    let (all, all_stores) = slow_conn(&all_dir, KeepBetweenQueries::All);
    let mut filled_by_default = BTreeSet::new();
    for (shape, sql, warm_up) in SHAPES {
        for sql in [warm_up, sql] {
            run(&conn, &stores, sql);
            let table = conn.open_table_handle(TABLE).expect("open");
            let held = table.query_data_held();
            let reported: BTreeSet<String> = held.iter().map(|(n, _)| (*n).to_owned()).collect();
            let dropped: BTreeSet<String> = dropped_outside_readers().into_iter().collect();
            assert_eq!(reported, dropped, "every dropped cache is measured");
            for (cache, bytes) in &held {
                assert_eq!(*bytes, 0, "{shape}: {cache} holds {bytes} after `{sql}`");
            }
            let (readers, metadata) = table.kept_reader_bytes();
            assert_eq!(readers, TABLE_FILES, "{shape}: kept readers");
            assert!(
                metadata > 0,
                "{shape}: the kept readers hold their metadata"
            );

            run(&all, &all_stores, sql);
            let table = all.open_table_handle(TABLE).expect("open");
            for (cache, bytes) in table.query_data_held() {
                if bytes > 0 {
                    filled_by_default.insert(cache);
                }
            }
        }
    }
    // A delete reads the rows its predicate matches through the table's own
    // statement path, which keeps a session; it ends a query too.
    let more_deleted = col("ts").lt(lit(ScalarValue::TimestampNanosecond(
        Some(2 * DELETED_ROWS * STEP_NANOS),
        None,
    )));
    conn.open_table(TABLE)
        .expect("open")
        .delete(more_deleted.clone())
        .expect("delete");
    for (cache, bytes) in conn
        .open_table_handle(TABLE)
        .expect("open")
        .query_data_held()
    {
        assert_eq!(bytes, 0, "{cache} holds {bytes} after a delete");
    }
    all.open_table(TABLE)
        .expect("open")
        .delete(more_deleted)
        .expect("delete");
    for (cache, bytes) in all
        .open_table_handle(TABLE)
        .expect("open")
        .query_data_held()
    {
        if bytes > 0 {
            filled_by_default.insert(cache);
        }
    }
    // The table's own statement path keeps a session, which the catalog's
    // statements do not take; it is dropped all the same.
    let table = conn.open_table_handle(TABLE).expect("open");
    table.__debug_cached_session();
    assert!(
        table
            .query_data_held()
            .contains(&("SupertableInner::sql_session_cache", 1)),
        "the table kept a session"
    );
    table.forget_query_data();
    for (cache, bytes) in table.query_data_held() {
        assert_eq!(bytes, 0, "{cache} holds {bytes} once the query ended");
    }
    for cache in [
        "InMemoryReaderCache::kept_lazy",
        "InMemoryReaderCache::kept_ranges",
        "SupertableInner::global_idf_cache",
    ] {
        assert!(
            filled_by_default.contains(cache),
            "keeping everything, {cache} never filled: {filled_by_default:?}"
        );
    }
}

#[test]
fn keeping_only_metadata_refuses_a_disk_cache() {
    // A connection keeping only metadata with a cache directory set is
    // refused at connect, with a configuration error; keeping everything,
    // the same directory is accepted.
    // This test pins the refusal: a disk cache keeps the data it downloads.
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = tempfile::tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");
    let refused = connect_with(
        uri,
        ConnectOptions::new()
            .with_cache_dir(cache.path())
            .with_keep_between_queries(KeepBetweenQueries::Metadata),
    );
    assert!(
        matches!(refused, Err(InfinoError::Config(_))),
        "{:?}",
        refused.err()
    );
    connect_with(
        uri,
        ConnectOptions::new()
            .with_cache_dir(cache.path())
            .with_keep_between_queries(KeepBetweenQueries::All),
    )
    .expect("keeping everything takes a disk cache");
}

#[test]
fn a_query_that_reads_no_file_replaces_no_reader() {
    // A connection keeping only metadata runs a count, which leaves its
    // readers holding only metadata; then a statement that reads no table.
    //  - The second leaves every kept reader as it was, the same readers.
    // Then the count again, which loads data into the readers: after it they
    // are replaced, with metadata only.
    // This test pins that the drop after a query replaces only the readers
    // that query loaded data into.
    let dir = write_table();
    let (conn, stores) = slow_conn(&dir, KeepBetweenQueries::Metadata);
    let count = SHAPES[0].1;
    run(&conn, &stores, count);
    let table = conn.open_table_handle(TABLE).expect("open");
    let kept = table.kept_reader_addresses();
    assert_eq!(kept.len(), TABLE_FILES, "the count kept a reader per file");
    run(&conn, &stores, "SELECT 1");
    assert_eq!(
        table.kept_reader_addresses(),
        kept,
        "a statement reading no file replaced a reader"
    );
    run(&conn, &stores, count);
    let (readers, _) = table.kept_reader_bytes();
    assert_eq!(readers, TABLE_FILES);
    assert_eq!(
        table.query_data_held()[..]
            .iter()
            .map(|(_, b)| b)
            .sum::<usize>(),
        0
    );
}

/// The vector-indexed table.
const VECTOR_TABLE: &str = "keep_vecs";
/// The vector table's companion.
const LEDGER: &str = "ledger";
/// Dimension of the vector table's vectors.
const VECTOR_DIM: usize = 16;
/// Rows in each of the vector table's two appends, merged into one file, so
/// the file's ids are not contiguous and a hit's row is looked up by id.
const VECTOR_ROWS_PER_FILE: usize = 600;
/// Vector table appends, merged into one file.
const VECTOR_FILES: usize = 2;
/// Hits a vector search returns.
const VECTOR_K: usize = 10;

/// Row `row`'s vector: one-hot at its dimension, plus a little of the next,
/// so rows differ and every dimension is someone's nearest.
fn vector_of(row: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; VECTOR_DIM];
    v[row % VECTOR_DIM] = 1.0;
    v[(row + 1) % VECTOR_DIM] = (row % 7) as f32 / 10.0;
    v
}

/// Write the vector table to `dir`, on `conn`: `title` full-text, `emb` a
/// cosine vector index, a `ledger` companion with a full-text `key`; two
/// appends merged into one file, which drains the hidden vector index.
fn write_vector_table(conn: &Connection) {
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new(
            "emb",
            DataType::FixedSizeList(Arc::clone(&item), VECTOR_DIM as i32),
            false,
        ),
    ]));
    let ledger = Arc::new(Schema::new(vec![Field::new(
        "key",
        DataType::LargeUtf8,
        false,
    )]));
    let table = conn
        .create_table(
            VECTOR_TABLE,
            Arc::clone(&schema),
            IndexSpec::new()
                .fts("title")
                .vector("emb", VECTOR_DIM, Metric::Cosine)
                .companion(LEDGER, Arc::clone(&ledger), IndexSpec::new().fts("key")),
        )
        .expect("create");
    for file in 0..VECTOR_FILES {
        let rows = file * VECTOR_ROWS_PER_FILE..(file + 1) * VECTOR_ROWS_PER_FILE;
        let titles: Vec<String> = rows.clone().map(|r| format!("item {r} rust")).collect();
        let flat: Vec<f32> = rows.flat_map(vector_of).collect();
        let list = FixedSizeListArray::new(
            Arc::clone(&item),
            VECTOR_DIM as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    titles.iter().map(String::as_str).collect::<Vec<_>>(),
                )),
                Arc::new(list),
            ],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
    }
    table
        .optimize(&OptimizeOptions::compact(CompactionSettings {
            min_superfiles_for_merge: VECTOR_FILES as u64,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
    let keys = RecordBatch::try_new(
        ledger,
        vec![Arc::new(LargeStringArray::from(vec!["k1", "k2"]))],
    )
    .expect("keys");
    table
        .companion(LEDGER)
        .expect("companion")
        .expect("declared")
        .append(&keys, None)
        .expect("append keys");
}

/// The logs table and the vector table in one fresh directory.
fn write_both_tables() -> tempfile::TempDir {
    let dir = write_table();
    let conn = connect_with(
        dir.path().to_str().expect("utf8 path"),
        ConnectOptions::new(),
    )
    .expect("connect");
    write_vector_table(&conn);
    dir
}

/// Every cache a table drops after a query, summed: zero when nothing is held.
fn held(conn: &Connection, table: &str) -> Vec<(&'static str, usize)> {
    conn.open_table_handle(table)
        .expect("open")
        .query_data_held()
        .into_iter()
        .filter(|(_, bytes)| *bytes > 0)
        .collect()
}

/// One call on a catalog table.
type TableCall<'a> = Box<dyn Fn() + 'a>;

/// One call of each read and mutation on a catalog table, by name: the logs
/// table's `logs`, the vector table's `vecs`, its companion's `ledger`.
fn each_table_call<'a>(
    logs: &'a Supertable,
    vecs: &'a Supertable,
    ledger: &'a Supertable,
) -> Vec<(&'static str, &'static str, TableCall<'a>)> {
    let ts = |row: i64| {
        lit(ScalarValue::TimestampNanosecond(
            Some(row * STEP_NANOS),
            None,
        ))
    };
    let query = vector_of(0);
    let schema = logs.schema();
    vec![
        (
            "bm25_search",
            TABLE,
            Box::new(move || {
                logs.bm25_search(
                    "body",
                    "timeout",
                    10,
                    Bm25SearchOptions::new(),
                    Some(&["body"]),
                )
                .expect("bm25_search");
            }),
        ),
        (
            "bm25_search_fields",
            TABLE,
            Box::new(move || {
                logs.bm25_search_fields(
                    &[FieldClause::new("error", ["body"])],
                    10,
                    &Bm25FieldsOptions::new(),
                    None,
                )
                .expect("bm25_search_fields");
            }),
        ),
        (
            "token_match",
            TABLE,
            Box::new(move || {
                logs.token_match("body", "warn disk", BoolMode::And, Some(&["ts"]))
                    .expect("token_match");
            }),
        ),
        (
            "exact_match",
            TABLE,
            Box::new(move || {
                logs.exact_match("service", "db", Some(&["ts"]))
                    .expect("exact_match");
            }),
        ),
        (
            "sorted_search",
            TABLE,
            Box::new(move || {
                logs.sorted_search("ts", true, 10, Some(&["body"]))
                    .expect("sorted_search");
            }),
        ),
        (
            "count",
            TABLE,
            Box::new(move || {
                logs.count("body", "error", BoolMode::Or).expect("count");
            }),
        ),
        (
            "count_where",
            TABLE,
            Box::new(move || {
                logs.count_where(&[col("ts").gt(ts(ROWS_PER_FILE))])
                    .expect("count_where");
            }),
        ),
        (
            "may_match",
            TABLE,
            Box::new(move || {
                logs.may_match(&col("ts").gt(ts(ROWS_PER_FILE)))
                    .expect("may_match");
            }),
        ),
        (
            "value_counts",
            TABLE,
            Box::new(move || {
                logs.value_counts("service").expect("value_counts");
            }),
        ),
        (
            "vector_search",
            VECTOR_TABLE,
            Box::new(move || {
                vecs.vector_search("emb", &query, VECTOR_K, None, Some(&["title"]))
                    .expect("vector_search");
            }),
        ),
        (
            "hybrid_search",
            VECTOR_TABLE,
            Box::new(move || {
                vecs.hybrid_search(
                    "title",
                    "rust",
                    BoolMode::Or,
                    "emb",
                    &vector_of(1),
                    VECTOR_K,
                    Some(&["title"]),
                )
                .expect("hybrid_search");
            }),
        ),
        (
            "update",
            TABLE,
            Box::new(move || {
                let row = 3 * ROWS_PER_FILE + 1;
                let one = rows_batch(&schema, row / ROWS_PER_FILE)
                    .slice((row % ROWS_PER_FILE) as usize, 1);
                logs.update(col("body").like(lit(body_of(row))), &one)
                    .expect("update");
            }),
        ),
        (
            "update_rows",
            LEDGER,
            Box::new(move || {
                ledger
                    .update_rows(col("key").eq(lit("k1")), &[json!({"key": "k1"})])
                    .expect("update_rows");
            }),
        ),
        (
            "delete",
            TABLE,
            Box::new(move || {
                logs.delete(col("body").like(lit(body_of(3 * ROWS_PER_FILE + 2))))
                    .expect("delete");
            }),
        ),
    ]
}

#[test]
fn every_table_call_ends_its_query() {
    // The logs and vector tables, reopened keeping only metadata; one call of
    // each search, count, match and mutation on them and on the companion.
    //  - After each, the table it ran on, with its hidden vector index,
    //    holds nothing a query read.
    // The same calls keeping everything leave the searches' tables holding
    // something, the vector index's rows looked up by id among them.
    // This test pins the end of a query on each table method, and the drop
    // of the hidden vector index and of the id placements with it.
    let dir = write_both_tables();
    let all_dir = write_both_tables();
    let (conn, _stores) = slow_conn(&dir, KeepBetweenQueries::Metadata);
    let (all, _all_stores) = slow_conn(&all_dir, KeepBetweenQueries::All);
    let tables = |conn: &Connection| {
        let vecs = conn.open_table(VECTOR_TABLE).expect("open");
        let ledger = vecs
            .companion(LEDGER)
            .expect("companion")
            .expect("declared");
        (conn.open_table(TABLE).expect("open"), vecs, ledger)
    };
    let (logs, vecs, ledger) = tables(&conn);
    let (all_logs, all_vecs, all_ledger) = tables(&all);
    let ledger_held = |ledger: &Supertable| -> Vec<(&'static str, usize)> {
        ledger
            .local_handle()
            .query_data_held()
            .into_iter()
            .filter(|(_, bytes)| *bytes > 0)
            .collect()
    };
    let mut filled_by_default = BTreeSet::new();
    let calls = each_table_call(&logs, &vecs, &ledger);
    let all_calls = each_table_call(&all_logs, &all_vecs, &all_ledger);
    for ((name, table, call), (_, _, all_call)) in calls.iter().zip(&all_calls) {
        call();
        let left = match *table {
            LEDGER => ledger_held(&ledger),
            table => held(&conn, table),
        };
        assert!(left.is_empty(), "{name} left {left:?}");
        all_call();
        let kept = match *table {
            LEDGER => ledger_held(&all_ledger),
            table => held(&all, table),
        };
        for (cache, _) in kept {
            filled_by_default.insert((*name, cache));
        }
    }
    let filled = |name: &str, cache: &str| filled_by_default.contains(&(name, cache));
    for name in [
        "bm25_search",
        "token_match",
        "count",
        "sorted_search",
        "vector_search",
        "hybrid_search",
        "update",
        "delete",
    ] {
        assert!(
            filled_by_default.iter().any(|(call, _)| *call == name),
            "keeping everything, {name} kept nothing: {filled_by_default:?}"
        );
    }
    assert!(
        filled(
            "vector_search",
            "SupertableOptions::gapped_id_placement_cache"
        ),
        "keeping everything, a vector search keeps its id placements: {filled_by_default:?}"
    );
    // The hidden vector index keeps nothing of these searches over so few
    // rows, so a session its own statement path keeps stands in: the table's
    // drop reaches the index too.
    let index = vecs
        .local_handle()
        .reader()
        .expect("reader")
        .vector_index_table()
        .expect("a hidden vector index")
        .clone();
    index.__debug_cached_session();
    assert!(
        held(&conn, VECTOR_TABLE).contains(&("SupertableInner::sql_session_cache", 1)),
        "the index kept a session"
    );
    vecs.local_handle().forget_query_data();
    let left = held(&conn, VECTOR_TABLE);
    assert!(
        left.is_empty(),
        "the table's drop left the index holding {left:?}"
    );
}

#[test]
fn a_query_that_fails_after_reading_drops_what_it_read() {
    // A connection keeping only metadata; a statement that reads postings and
    // rows, then fails casting a row's text to a number.
    //  - It fails, and the table holds nothing the statement read.
    // This test pins that a failed query ends like one that succeeds.
    let dir = write_table();
    let (conn, stores) = slow_conn(&dir, KeepBetweenQueries::Metadata);
    run(&conn, &stores, SHAPES[0].1);
    let failing = "SELECT CAST(body AS BIGINT) FROM keep_logs WHERE text_match(body, 'error')";
    let marks = store_marks(&stores);
    assert!(conn.query_sql(failing).is_err(), "the cast fails");
    let read: usize = marks
        .iter()
        .map(|(store, mark)| store.reads_of_since(SUPERFILE_PATH_FRAGMENT, *mark).len())
        .sum();
    assert!(
        read > 0,
        "the statement read from the file before it failed"
    );
    let left = held(&conn, TABLE);
    assert!(left.is_empty(), "a failed query left {left:?}");
}

#[test]
fn tables_created_and_hidden_on_a_connection_keep_only_metadata() {
    // A connection keeping only metadata creates the vector table.
    //  - The table, its hidden vector index and its companion keep only
    //    metadata, and none keeps decoded columns.
    // This test pins that the option reaches a table created on the
    // connection and every hidden table beside it.
    let dir = tempfile::tempdir().expect("tempdir");
    let conn = connect_with(
        dir.path().to_str().expect("utf8 path"),
        ConnectOptions::new().with_keep_between_queries(KeepBetweenQueries::Metadata),
    )
    .expect("connect");
    write_vector_table(&conn);
    let table = conn.open_table(VECTOR_TABLE).expect("open");
    let handle = table.local_handle();
    let index = handle
        .reader()
        .expect("reader")
        .vector_index_table()
        .expect("a hidden vector index")
        .clone();
    let ledger = table
        .companion(LEDGER)
        .expect("companion")
        .expect("declared");
    for (what, keep, decoded) in [
        (
            "table",
            handle.keep_between_queries(),
            handle.options().decoded_columns.is_some(),
        ),
        (
            "vector index",
            index.keep_between_queries(),
            index.options().decoded_columns.is_some(),
        ),
        (
            "companion",
            ledger.local_handle().keep_between_queries(),
            ledger.local_handle().options().decoded_columns.is_some(),
        ),
    ] {
        assert_eq!(keep, KeepBetweenQueries::Metadata, "{what}");
        assert!(!decoded, "{what} keeps decoded columns");
    }
}

/// A ranked search that loads norms into every reader.
const RANKED_SEARCH: &str = "SELECT _id, score FROM bm25_search('keep_logs', 'body', 'served', 10)";

/// Whether `read`, of an object, covers any of `range` of `object`.
fn overlaps(read: &Read, object: &str, range: &Range<u64>) -> bool {
    read.0.ends_with(object)
        && read
            .1
            .as_ref()
            .is_none_or(|bytes| bytes.start < range.end && range.start < bytes.end)
}

#[test]
fn metadata_a_query_loaded_is_not_read_again() {
    // Per shape, on a fresh connection keeping only metadata: a word pattern
    // count, which loads each file's dictionary index, and a count by minute,
    // which loads each file's range directory. Each runs twice.
    //  - After the first run the readers keep that metadata, and the first
    //    run read it.
    //  - The second run reads none of it.
    // This test pins that the drop after a query keeps what describes a file:
    // a drop that took the dictionary index or the range directory too would
    // read them on every query.
    let dir = write_table();
    for (shape, wanted) in [
        ("word pattern count", "dictionary index"),
        ("minute bucket count", "range directory"),
    ] {
        let sql = SHAPES
            .iter()
            .find(|(name, _, _)| *name == shape)
            .map(|(_, sql, _)| *sql)
            .expect("a shape");
        let (conn, stores) = slow_conn(&dir, KeepBetweenQueries::Metadata);
        let (_, first) = run(&conn, &stores, sql);
        let kept = conn
            .open_table_handle(TABLE)
            .expect("open")
            .kept_metadata_ranges();
        assert!(
            kept.iter().any(|(_, what, _)| *what == wanted),
            "{shape}: the readers keep the {wanted}: {kept:?}"
        );
        // A ranked search loads norms into every reader, so the drop after it
        // replaces each with its metadata alone: what the second run finds
        // kept is what that replacement kept.
        let table = conn.open_table_handle(TABLE).expect("open");
        let before = table.kept_readers_by_path();
        run(&conn, &stores, RANKED_SEARCH);
        let replaced: Vec<String> = table
            .kept_readers_by_path()
            .into_iter()
            .filter(|reader| !before.contains(reader))
            .map(|(path, _)| path)
            .collect();
        let checked: Vec<_> = kept
            .iter()
            .filter(|(object, what, _)| *what == wanted && replaced.contains(object))
            .collect();
        assert!(
            !checked.is_empty(),
            "{shape}: the ranked search replaced a reader keeping the {wanted}: {replaced:?}"
        );
        let (_, second) = run(&conn, &stores, sql);
        for (object, what, range) in checked {
            assert!(
                first.iter().any(|read| overlaps(read, object, range)),
                "{shape}: the first run read the {what} of {object}"
            );
            assert!(
                !second.iter().any(|read| overlaps(read, object, range)),
                "{shape}: the second run read the {what} of {object} again"
            );
        }
    }
}
