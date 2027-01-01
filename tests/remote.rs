// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Hermetic tests for the remote (hosted) transport.
//!
//! A `wiremock` server stands in for the hosted endpoint: each test asserts the
//! request the sync client emits (method, path, auth header, body) and returns
//! a canned response, so the transport is exercised end-to-end with no real
//! service. The client runs on a blocking thread (`spawn_blocking`) so its
//! synchronous HTTP call never blocks the mock server's async runtime.

#![cfg(feature = "remote")]

use std::{collections::BTreeSet, io::Cursor, sync::Arc, time::Duration};

use arrow::ipc::{reader::StreamReader, writer::StreamWriter};
use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use datafusion::prelude::{col, lit};
use infino::{
    Analyzer, Bm25SearchOptions, BoolMode, ColumnIndex, ConnectOptions, FieldPatch, FtsField,
    IdempotencyToken, IndexSpec, InfinoError, Metric, OptimizeError, OptimizeOptions, SchemaPatch,
    Stemmer, Stopwords, VectorFilter, VectorSearchOptions,
    hosted::{
        Fact, FindOptions, LoadBatch, LoadChunk, LoadCsv, LoadEmbed, LoadFormat, LoadFts,
        LoadNotify, LoadRequest, LoadSource, LoadState, LoadSubmitted, PromptCardsOptions, Rerank,
        SubAgentOptions, TableCardOptions,
    },
};
use serde_json::json;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, body_partial_json, header, method, path, query_param},
};

const KEY: &str = "ik_test";
const ARROW_CT: &str = "application/vnd.apache.arrow.stream";

fn id_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]))
}

/// A one-column `id` batch, and its Arrow-IPC bytes (a canned search response).
fn id_batch(ids: Vec<i32>) -> RecordBatch {
    RecordBatch::try_new(id_schema(), vec![Arc::new(Int32Array::from(ids))]).expect("batch")
}

/// A schema's Arrow-IPC bytes: a schema message and nothing else, which is what
/// a describe response carries.
fn schema_ipc_bytes(schema: &Schema) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut w = StreamWriter::try_new(&mut out, schema).expect("ipc schema writer");
        w.finish().expect("ipc schema finish");
    }
    out
}

fn ipc_bytes(batch: &RecordBatch) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut w = StreamWriter::try_new(&mut out, &batch.schema()).expect("ipc writer");
        w.write(batch).expect("ipc write");
        w.finish().expect("ipc finish");
    }
    out
}

/// Connect to the mock endpoint on a blocking thread and run `f`, returning its
/// result. Keeps the synchronous client off the async runtime.
async fn with_connection<T, F>(uri: String, f: F) -> T
where
    T: Send + 'static,
    F: FnOnce(infino::Connection) -> T + Send + 'static,
{
    tokio::task::spawn_blocking(move || {
        let db = infino::connect_with(
            format!("{uri}/mydb"),
            ConnectOptions::new().with_api_key(KEY),
        )
        .expect("connect");
        f(db)
    })
    .await
    .expect("blocking task")
}

#[tokio::test]
async fn create_table_posts_expected_shape() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/create_table/mydb"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        // The client names every column's BM25 pair rather than sending a
        // bare column name, so the server builds the index with the pair
        // the client resolved and never with a default of its own.
        .and(body_partial_json(json!({
            "table_name": "posts",
            "indexes": {"fts": [{"column": "id", "k1": 1.2, "b": 0.75}]},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;

    with_connection(server.uri(), |db| {
        db.create_table("posts", id_schema(), IndexSpec::new().fts("id"))
            .expect("create_table");
    })
    .await;

    // The schema travels as base64 Arrow IPC. Assert on what it decodes to
    // rather than on exact bytes, so the test pins the contract and not the
    // encoder's byte layout.
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    let body: serde_json::Value =
        serde_json::from_slice(&requests[0].body).expect("json request body");
    let encoded = body["schema_ipc"]
        .as_str()
        .expect("schema_ipc is a base64 string");
    let bytes = BASE64.decode(encoded).expect("valid base64");
    let reader = StreamReader::try_new(Cursor::new(bytes), None).expect("an arrow ipc stream");
    assert_eq!(
        reader.schema().as_ref(),
        id_schema().as_ref(),
        "the posted schema decodes back to the declared one"
    );
    assert!(
        body.get("schema").is_none(),
        "the JSON descriptor form is no longer sent"
    );
}

/// The hosted service builds only `standard` indexes. So the client
/// refuses a `keyword` or `pattern` column, or an unknown analyzer, at
/// create and in a schema patch, before sending any request. A service that
/// did not know the analyzer could build the column as `standard`.
#[tokio::test]
async fn a_keyword_or_pattern_column_is_refused_before_any_request() {
    let server = MockServer::start().await;
    let errors = with_connection(server.uri(), |db| {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "tag",
            DataType::LargeUtf8,
            true,
        )]));
        let created = db
            .create_table(
                "posts",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("tag").analyzer("keyword")),
            )
            .err();
        let unknown = db
            .create_table(
                "posts",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("tag").analyzer("whitespace")),
            )
            .err();
        let patched = db
            .apply_schema(
                "posts",
                &SchemaPatch::new(vec![
                    FieldPatch::named("tag")
                        .with_type(DataType::LargeUtf8)
                        .with_index(ColumnIndex::fts(Analyzer::Keyword)),
                ]),
                None,
            )
            .err();
        let created_pattern = db
            .create_table(
                "hosts",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("tag").analyzer("pattern")),
            )
            .err();
        let patched_pattern = db
            .apply_schema(
                "hosts",
                &SchemaPatch::new(vec![
                    FieldPatch::named("tag")
                        .with_type(DataType::LargeUtf8)
                        .with_index(ColumnIndex::fts(Analyzer::Pattern)),
                ]),
                None,
            )
            .err();
        [
            (created, "\"keyword\""),
            (patched, "\"keyword\""),
            (created_pattern, "\"pattern\""),
            (patched_pattern, "\"pattern\""),
            (unknown, "unsupported analyzer \"whitespace\""),
        ]
    })
    .await;
    for (err, expected) in errors {
        let err = err.expect("the column is refused");
        assert!(matches!(err, InfinoError::Config(_)), "{err:?}");
        assert!(err.to_string().contains(expected), "{err}");
    }
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    assert!(requests.is_empty(), "nothing reached the service");
}

#[tokio::test]
async fn append_streams_arrow_body_with_table_query() {
    let server = MockServer::start().await;
    // open_table fetches the schema first.
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(schema_ipc_bytes(&id_schema()), ARROW_CT),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/append/mydb"))
        .and(query_param("table", "posts"))
        .and(header("content-type", ARROW_CT))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "rows": 3 })))
        .expect(1)
        .mount(&server)
        .await;

    with_connection(server.uri(), |db| {
        let table = db.open_table("posts").expect("open_table");
        table
            .append(&id_batch(vec![1, 2, 3]), None)
            .expect("append");
    })
    .await;
}

#[tokio::test]
async fn bm25_search_sends_json_and_decodes_arrow() {
    let server = MockServer::start().await;
    // open_table fetches the schema first.
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(schema_ipc_bytes(&id_schema()), ARROW_CT),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/bm25_search/mydb"))
        .and(header("accept", ARROW_CT))
        .and(body_partial_json(json!({
            "table_name": "posts",
            "field_name": "id",
            "query": "hello",
            "k": 10,
            "mode": "or",
        })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ipc_bytes(&id_batch(vec![1, 2, 3])), ARROW_CT),
        )
        .expect(1)
        .mount(&server)
        .await;

    let rows = with_connection(server.uri(), |db| {
        let table = db.open_table("posts").expect("open_table");
        table
            .bm25_search("id", "hello", 10, Bm25SearchOptions::new(), None)
            .expect("bm25_search")
    })
    .await;
    let total: usize = rows.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total, 3, "decoded the canned Arrow response into 3 rows");

    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    let body: serde_json::Value =
        serde_json::from_slice(&requests[0].body).expect("json request body");
    assert!(body.get("stats").is_none(), "no stats field: {body}");
}

#[tokio::test]
async fn query_sql_sends_json_and_decodes_arrow() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/query_sql/mydb"))
        .and(body_partial_json(
            json!({ "query": "SELECT id FROM posts" }),
        ))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ipc_bytes(&id_batch(vec![7, 8])), ARROW_CT),
        )
        .expect(1)
        .mount(&server)
        .await;

    let rows = with_connection(server.uri(), |db| {
        db.query_sql("SELECT id FROM posts").expect("query_sql")
    })
    .await;
    let total: usize = rows.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total, 2);
}

#[tokio::test]
async fn list_tables_parses_json_array() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/list_tables/mydb"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!(["a", "b"])))
        .mount(&server)
        .await;

    let names = with_connection(server.uri(), |db| db.list_tables().expect("list_tables")).await;
    assert_eq!(names, vec!["a".to_string(), "b".to_string()]);
}

#[tokio::test]
async fn open_table_missing_maps_to_not_found() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .respond_with(ResponseTemplate::new(404).set_body_string("no such table"))
        .mount(&server)
        .await;

    let err = with_connection(server.uri(), |db| {
        db.open_table("ghost")
            .expect_err("missing table must error")
    })
    .await;
    assert!(matches!(err, InfinoError::NotFound(_)), "got {err:?}");
}

/// A schema document as the endpoint serves it: the one a local table writes
/// for the same declaration, so these tests pin the codec the hosted side and
/// this client share rather than a hand-written sample of it.
///
/// Built on a plain thread: the local engine drives its own async work from
/// a sync call, which it may not do from inside the test's `current_thread`
/// runtime (and a `spawn_blocking` thread still carries that runtime).
fn posts_document() -> serde_json::Value {
    std::thread::spawn(|| {
        let db = infino::connect("memory://").expect("local connection");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("title", DataType::LargeUtf8, true),
        ]));
        db.create_table("posts", schema, IndexSpec::new().fts("title"))
            .expect("create_table");
        db.schema("posts").expect("schema").to_json()
    })
    .join()
    .expect("document thread")
}

/// The patch every schema-write test sends: one nullable text column.
fn body_patch() -> SchemaPatch {
    SchemaPatch::new(vec![
        FieldPatch::named("body")
            .with_type(DataType::LargeUtf8)
            .with_nullable(true),
    ])
}

#[tokio::test]
async fn schema_document_is_read_over_the_wire() {
    let server = MockServer::start().await;
    let document = posts_document();
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .and(body_partial_json(json!({
            "table_name": "posts",
            "encoding": "document",
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(document.clone()))
        .expect(1)
        .mount(&server)
        .await;

    let read = with_connection(server.uri(), |db| {
        db.schema("posts").expect("schema").to_json()
    })
    .await;
    assert_eq!(
        read, document,
        "the document reads back as the endpoint served it"
    );
    assert_eq!(
        read["fields"][1]["index"]["kind"], "fts",
        "the column's index role crosses the wire"
    );
}

#[tokio::test]
async fn apply_schema_posts_the_patch_and_reads_the_document_back() {
    let server = MockServer::start().await;
    let document = posts_document();
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .and(body_partial_json(json!({
            "table_name": "posts",
            "expected_schema_id": 1,
            "patch": {
                "fields": [{"name": "body", "type": "large_utf8", "nullable": true}],
            },
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(document.clone()))
        .expect(1)
        .mount(&server)
        .await;

    let read = with_connection(server.uri(), |db| {
        db.apply_schema("posts", &body_patch(), Some(1))
            .expect("apply_schema")
            .to_json()
    })
    .await;
    assert_eq!(read, document);

    // A write without a comparison sends no `expected_schema_id` at all: the
    // endpoint reads an absent key as "no precondition", and a null would be
    // a field the request schema does not define.
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    let body: serde_json::Value =
        serde_json::from_slice(&requests[0].body).expect("json request body");
    assert!(
        body.get("encoding").is_none(),
        "a write never names an encoding; the endpoint refuses the pair"
    );
}

#[tokio::test]
async fn apply_schema_through_the_table_handle_omits_the_precondition() {
    let server = MockServer::start().await;
    let document = posts_document();
    // The write's mock first: wiremock answers with the first mounted mock
    // that matches, and the catch-all below would otherwise serve the patch
    // an Arrow schema.
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .and(body_partial_json(
            json!({ "patch": { "fields": [{"name": "body"}] } }),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(document.clone()))
        .expect(1)
        .mount(&server)
        .await;
    mount_schema(&server).await;

    let read = with_connection(server.uri(), |db| {
        let table = db.open_table("posts").expect("open_table");
        table
            .apply_schema(&body_patch(), None)
            .expect("apply_schema")
            .to_json()
    })
    .await;
    assert_eq!(read, document);

    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    let write = requests
        .iter()
        .find(|r| r.body.windows(7).any(|w| w == b"\"patch\""))
        .expect("the write was sent");
    let body: serde_json::Value = serde_json::from_slice(&write.body).expect("json request body");
    assert!(
        body.get("expected_schema_id").is_none(),
        "no comparison asked for, none sent"
    );
}

#[tokio::test]
async fn apply_schema_lost_compare_and_set_maps_to_conflict() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .respond_with(
            ResponseTemplate::new(409).set_body_string("schema moved: expected 1, current 2"),
        )
        .mount(&server)
        .await;

    let err = with_connection(server.uri(), |db| {
        db.apply_schema("posts", &body_patch(), Some(1))
            .expect_err("a lost compare-and-set must error")
    })
    .await;
    assert!(matches!(err, InfinoError::Conflict(_)), "got {err:?}");
}

#[tokio::test]
async fn schema_document_of_missing_table_maps_to_not_found() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .respond_with(ResponseTemplate::new(404).set_body_string("no such table"))
        .mount(&server)
        .await;

    let err = with_connection(server.uri(), |db| {
        db.schema("ghost").expect_err("missing table must error")
    })
    .await;
    assert!(matches!(err, InfinoError::NotFound(_)), "got {err:?}");
}

/// Mount the schema endpoint so `open_table("posts")` succeeds — the other
/// table ops fetch the schema on open.
async fn mount_schema(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/schema/mydb"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(schema_ipc_bytes(&id_schema()), ARROW_CT),
        )
        .mount(server)
        .await;
}

#[tokio::test]
async fn token_match_sends_json_and_decodes_arrow() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/token_match/mydb"))
        .and(body_partial_json(json!({
            "table_name": "posts", "field_name": "id", "query": "a b", "mode": "and",
        })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ipc_bytes(&id_batch(vec![1, 2])), ARROW_CT),
        )
        .expect(1)
        .mount(&server)
        .await;

    let rows = with_connection(server.uri(), |db| {
        db.open_table("posts")
            .expect("open")
            .token_match("id", "a b", BoolMode::And, None)
            .expect("token_match")
    })
    .await;
    assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
}

#[tokio::test]
async fn exact_match_sends_json_and_decodes_arrow() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/exact_match/mydb"))
        .and(body_partial_json(json!({
            "table_name": "posts", "field_name": "id", "value": "7",
        })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ipc_bytes(&id_batch(vec![7])), ARROW_CT),
        )
        .expect(1)
        .mount(&server)
        .await;

    let rows = with_connection(server.uri(), |db| {
        db.open_table("posts")
            .expect("open")
            .exact_match("id", "7", None)
            .expect("exact_match")
    })
    .await;
    assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
}

#[tokio::test]
async fn count_parses_json_count() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/count/mydb"))
        .and(body_partial_json(json!({
            "table_name": "posts", "field_name": "id", "query": "x", "mode": "or",
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "count": 42 })))
        .expect(1)
        .mount(&server)
        .await;

    let n = with_connection(server.uri(), |db| {
        db.open_table("posts")
            .expect("open")
            .count("id", "x", BoolMode::Or)
            .expect("count")
    })
    .await;
    assert_eq!(n, 42);
}

#[tokio::test]
async fn vector_search_sends_query_filter_and_decodes_arrow() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/vector_search/mydb"))
        .and(body_partial_json(json!({
            "table_name": "posts",
            "field_name": "emb",
            "query": [1.0, 0.0],
            "k": 5,
            "filter": {"field_name": "id", "query": "1", "mode": "or"},
        })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ipc_bytes(&id_batch(vec![9])), ARROW_CT),
        )
        .expect(1)
        .mount(&server)
        .await;

    let rows = with_connection(server.uri(), |db| {
        let table = db.open_table("posts").expect("open");
        let filter = VectorFilter {
            column: "id",
            query: "1",
            mode: BoolMode::Or,
        };
        table
            .vector_search("emb", &[1.0, 0.0], 5, Some(filter), None)
            .expect("vector_search")
    })
    .await;
    assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
}

#[tokio::test]
async fn vector_tuning_overrides_are_rejected_on_the_remote_transport() {
    // Options never cross the wire; the test-only `_with_options` variants
    // must fail loudly against a hosted table rather than silently serve
    // engine defaults (a sweep or oracle run would record wrong numbers).
    // No search endpoint is mounted: the rejection must precede any wire I/O.
    let server = MockServer::start().await;
    mount_schema(&server).await;

    let err = with_connection(server.uri(), |db| {
        let table = db.open_table("posts").expect("open");
        table
            .vector_search_with_options(
                "emb",
                &[1.0, 0.0],
                5,
                VectorSearchOptions::new().with_nprobe(2),
                None,
                None,
            )
            .expect_err("override must be refused")
    })
    .await;
    assert!(err.to_string().contains("remote transport"), "got: {err}");
}

#[tokio::test]
async fn a_word_count_is_refused_before_any_request() {
    // The bm25_search request has no field for it, and a search without it
    // would return rows holding too few words. No search endpoint is mounted.
    let server = MockServer::start().await;
    mount_schema(&server).await;

    let err = with_connection(server.uri(), |db| {
        let table = db.open_table("posts").expect("open");
        table
            .bm25_search(
                "title",
                "rust async web",
                5,
                Bm25SearchOptions::new().with_min_should_match(2),
                None,
            )
            .expect_err("a word count must be refused")
    })
    .await;
    assert!(err.to_string().contains("min_should_match"), "got: {err}");
}

#[tokio::test]
async fn hybrid_search_sends_text_and_vector_fields() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/hybrid_search/mydb"))
        .and(body_partial_json(json!({
            "table_name": "posts",
            "text_field": "id",
            "text_query": "hi",
            "mode": "or",
            "vector_field": "emb",
            "vector_query": [1.0, 0.0],
            "k": 5,
        })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(ipc_bytes(&id_batch(vec![3])), ARROW_CT),
        )
        .expect(1)
        .mount(&server)
        .await;

    let rows = with_connection(server.uri(), |db| {
        db.open_table("posts")
            .expect("open")
            .hybrid_search("id", "hi", BoolMode::Or, "emb", &[1.0, 0.0], 5, None)
            .expect("hybrid_search")
    })
    .await;
    assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
}

#[tokio::test]
async fn update_unparses_predicate_and_returns_stats() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/update/mydb"))
        .and(query_param("table", "posts"))
        .and(header("content-type", ARROW_CT))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "matched": 1, "n_tombstoned": 1, "n_not_found": 0,
        })))
        .expect(1)
        .mount(&server)
        .await;

    let stats = with_connection(server.uri(), |db| {
        db.open_table("posts")
            .expect("open")
            .update(col("id").gt(lit(1_i32)), &id_batch(vec![7]))
            .expect("update")
    })
    .await;
    assert_eq!(stats.matched(), 1);
    assert_eq!(stats.n_tombstoned(), 1);
}

#[tokio::test]
async fn delete_unparses_predicate_and_returns_stats() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    Mock::given(method("POST"))
        .and(path("/v1/delete/mydb"))
        .and(query_param("table", "posts"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "matched": 2, "n_tombstoned": 2, "n_not_found": 0,
        })))
        .expect(1)
        .mount(&server)
        .await;

    let stats = with_connection(server.uri(), |db| {
        db.open_table("posts")
            .expect("open")
            .delete(col("id").lt(lit(5_i32)))
            .expect("delete")
    })
    .await;
    assert_eq!(stats.n_tombstoned(), 2);
}

#[tokio::test]
async fn an_idempotency_token_is_refused_before_any_request() {
    // The hosted append records no token yet. A retry that looked protected
    // would apply the rows twice, so a token is refused, and nothing is sent.
    let server = MockServer::start().await;
    mount_schema(&server).await;
    let errors = with_connection(server.uri(), |db| {
        let table = db.open_table("posts").expect("open");
        let keyed = table
            .append(&id_batch(vec![1]), Some(IdempotencyToken::Key("order-1")))
            .expect_err("a keyed append is refused");
        let rows = table
            .append_rows(
                &[json!({ "id": 1 })],
                Some(IdempotencyToken::Sequence {
                    scope: "loader",
                    seq: 1,
                }),
            )
            .expect_err("a sequenced append is refused");
        let status = table
            .idempotency_token_status(IdempotencyToken::Key("order-1"), 0)
            .expect_err("status is refused");
        [keyed, rows, status]
    })
    .await;
    for err in errors {
        assert!(matches!(err, InfinoError::Unsupported(_)), "{err:?}");
    }
    let appends = server
        .received_requests()
        .await
        .expect("request recording is enabled")
        .into_iter()
        .filter(|r| r.url.path() != "/v1/schema/mydb")
        .count();
    assert_eq!(
        appends, 0,
        "nothing but the schema read reached the service"
    );
}

#[tokio::test]
async fn optimize_is_client_unsupported_without_a_request() {
    let server = MockServer::start().await;
    mount_schema(&server).await;
    // No /v1/optimize mock: optimize is a server-side operation on a hosted
    // table, so it must short-circuit client-side and never send a request.
    let err = with_connection(server.uri(), |db| {
        db.open_table("posts")
            .expect("open")
            .optimize(&OptimizeOptions::default())
            .expect_err("optimize is server-side for a hosted table")
    })
    .await;
    assert!(matches!(err, OptimizeError::NoStorage), "got {err:?}");
}

#[tokio::test]
async fn create_database_posts_name_to_account_scoped_endpoint() {
    let server = MockServer::start().await;
    // The endpoint is account-scoped: no `/mydb` path segment, and the target
    // database travels in the body as `name`.
    Mock::given(method("POST"))
        .and(path("/v1/databases"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .and(body_partial_json(json!({ "name": "mydb" })))
        .respond_with(ResponseTemplate::new(201))
        .expect(1)
        .mount(&server)
        .await;

    with_connection(server.uri(), |db| {
        db.create_database().expect("create_database");
    })
    .await;
}

#[tokio::test]
async fn create_database_conflict_maps_to_already_exists() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/databases"))
        .respond_with(ResponseTemplate::new(409).set_body_string("database exists"))
        .mount(&server)
        .await;

    let err = with_connection(server.uri(), |db| {
        db.create_database()
            .expect_err("a duplicate database must error")
    })
    .await;
    assert!(matches!(err, InfinoError::AlreadyExists(_)), "got {err:?}");
}

/// A request timeout set on `ConnectOptions` ends a request whose answer
/// comes later, as `Unavailable`, at that deadline rather than the default.
#[tokio::test]
async fn request_timeout_from_connect_options_ends_a_slow_request() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/list_tables/mydb"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!([]))
                .set_delay(Duration::from_secs(5)),
        )
        .mount(&server)
        .await;

    let uri = server.uri();
    let (result, waited) = tokio::task::spawn_blocking(move || {
        let db = infino::connect_with(
            format!("{uri}/mydb"),
            ConnectOptions::new()
                .with_api_key(KEY)
                .with_request_timeout(Duration::from_millis(300)),
        )
        .expect("connect");
        let start = std::time::Instant::now();
        let result = db.list_tables();
        (result, start.elapsed())
    })
    .await
    .expect("blocking task");
    assert!(
        matches!(result, Err(InfinoError::Unavailable(_))),
        "got {result:?}"
    );
    assert!(waited < Duration::from_secs(4), "waited {waited:?}");
}

// ---------------------------------------------------------------------------
// Preview operations: the agent routes and the load routes.
// ---------------------------------------------------------------------------

/// The load name the load examples share.
const LOAD_JOB: &str = "hydrate/cust_example/analytics/support_tickets";

/// Mount one answer on the mock endpoint: `verb` on `route` carrying exactly
/// `sent` as its JSON body (when there is one) is answered `status` with
/// `answer` (no body when `None`). A request that differs in method, path or
/// body goes unmatched, so the client sees a 404 and the test fails.
async fn mount_route(
    server: &MockServer,
    verb: &str,
    route: &str,
    sent: Option<serde_json::Value>,
    status: u16,
    answer: Option<serde_json::Value>,
) {
    let mut mock = Mock::given(method(verb))
        .and(path(route))
        .and(header("authorization", format!("Bearer {KEY}").as_str()));
    if let Some(sent) = sent {
        mock = mock.and(body_json(sent));
    }
    let template = ResponseTemplate::new(status);
    mock.respond_with(match answer {
        Some(answer) => template.set_body_json(answer),
        None => template,
    })
    .expect(1)
    .mount(server)
    .await;
}

/// The query string of the one request the endpoint received, and whether it
/// carried a body.
async fn only_request(server: &MockServer) -> (Option<String>, bool) {
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    assert_eq!(requests.len(), 1, "exactly one request");
    (
        requests[0].url.query().map(str::to_owned),
        !requests[0].body.is_empty(),
    )
}

#[tokio::test]
async fn find_posts_the_request_and_reads_the_answer() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/find/mydb",
        Some(json!({
            "table_name": "code",
            "field_name": "content",
            "literal": "retry_budget",
            "projection": ["path", "start_line"],
            "group_by": "path",
            "line_base": "start_line",
            "limit": 2,
        })),
        200,
        Some(json!({
            "total": 3,
            "truncated": true,
            "lines": [
                {"columns": {"path": "src/client.rs", "start_line": 40}, "line_index": 3,
                 "file_line": 43, "line": "    let retry_budget = config.retry_budget;"},
                {"columns": {"path": "src/client.rs", "start_line": 40}, "line_index": 9,
                 "file_line": 49, "line": "    if attempts > retry_budget {"},
            ],
            "groups_total": 2,
            "groups": [
                {"value": "src/client.rs", "lines": 2},
                {"value": "src/config.rs", "lines": 1},
            ],
        })),
    )
    .await;

    let found = with_connection(server.uri(), |db| {
        let options = FindOptions::new()
            .with_projection(["path", "start_line"])
            .with_group_by("path")
            .with_line_base("start_line")
            .with_limit(2_u32);
        db.find("code", "content", "retry_budget", &options)
    })
    .await
    .expect("find");

    assert_eq!(found.total, 3);
    assert!(found.truncated);
    assert_eq!(found.lines.len(), 2);
    assert_eq!(found.lines[0].columns["path"], json!("src/client.rs"));
    assert_eq!(found.lines[1].line_index, 9);
    assert_eq!(found.lines[1].file_line, Some(49));
    assert_eq!(found.groups_total, 2);
    assert_eq!(found.groups[1].value, json!("src/config.rs"));
    assert_eq!(found.groups[1].lines, 1);
}

/// The options a plain find leaves unset are left out of the body, and the
/// ones set travel under the route's names.
#[tokio::test]
async fn find_sends_only_the_options_that_are_set() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/find/mydb",
        Some(json!({
            "table_name": "code",
            "field_name": "content",
            "literal": "x1",
            "ignore_case": true,
            "rerank": {"question": "where is x1 set?", "k": 5},
        })),
        200,
        Some(json!({"total": 0, "truncated": false, "lines": [], "groups_total": 0})),
    )
    .await;

    let found = with_connection(server.uri(), |db| {
        let options = FindOptions::new()
            .with_ignore_case(true)
            .with_rerank(Rerank::new("where is x1 set?").with_k(5_u32));
        db.find("code", "content", "x1", &options)
    })
    .await
    .expect("find");
    assert!(
        found.groups.is_empty(),
        "an answer with no groups reads as none"
    );
}

#[tokio::test]
async fn validate_posts_the_request_and_reads_the_verdict() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/validate/mydb",
        Some(json!({
            "table_name": "code",
            "field_name": "content",
            "statement": "SELECT path FROM code WHERE content ILIKE '%write_pointer%'",
            "rows": [{"path": "README.md"}],
            "question": "Where is `write_pointer` called?",
        })),
        200,
        Some(json!({
            "valid": false,
            "reason": "the rows do not mention `write_pointer`, which the question names",
            "check": "anchors",
            "anchors": ["write_pointer"],
            "rows": 1,
        })),
    )
    .await;

    let verdict = with_connection(server.uri(), |db| {
        db.validate(
            "code",
            "content",
            "SELECT path FROM code WHERE content ILIKE '%write_pointer%'",
            &[json!({"path": "README.md"})],
            Some("Where is `write_pointer` called?"),
        )
    })
    .await
    .expect("validate");

    assert!(!verdict.valid);
    assert_eq!(verdict.check, "anchors");
    assert_eq!(verdict.anchors, ["write_pointer"]);
    assert_eq!(verdict.rows, 1);
    assert!(
        verdict
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("write_pointer"))
    );
    assert!(verdict.absent.is_empty() && verdict.groups.is_empty());
}

#[tokio::test]
async fn join_keys_posts_the_tables_and_reads_the_joins() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/join_keys/mydb",
        Some(json!({"tables": ["logs", "issues"]})),
        200,
        Some(json!({
            "joins": [{
                "from_table": "logs", "from_column": "instance_id",
                "to_table": "issues", "to_column": "instance_id",
                "predicate": "logs.instance_id = issues.instance_id",
                "inclusion": 0.98, "coverage": 0.41, "verified": true,
            }],
            "pairs": 1,
            "counted": 1,
            "model_tokens": 1840,
        })),
    )
    .await;

    let keys = with_connection(server.uri(), |db| db.join_keys(&["logs", "issues"]))
        .await
        .expect("join_keys");

    assert_eq!((keys.pairs, keys.counted, keys.model_tokens), (1, 1, 1840));
    let join = &keys.joins[0];
    assert_eq!(join.predicate, "logs.instance_id = issues.instance_id");
    assert_eq!((join.inclusion, join.coverage), (0.98, 0.41));
    assert!(join.verified);
    assert_eq!(join.from_expression, None);
}

#[tokio::test]
async fn table_card_gets_one_table_and_reads_the_record() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "GET",
        "/v1/table_card/mydb",
        None,
        200,
        Some(json!({
            "card": {
                "table": "issues",
                "rows": 1250,
                "schema": [
                    {"name": "id", "type": "Int64", "index": "scalar", "count": 1250,
                     "min": "1", "max": "1250", "distinct": 1250},
                    {"name": "title", "type": "Utf8", "index": "fts", "count": 1250,
                     "max_chars": 140},
                ],
                "text_column": "title",
                "sample_rows": [{"id": 1, "status": "open"}],
            },
            "tier": "lean",
            "built_ms": 1772445600000_i64,
            "storage_bytes": 482113,
            "sketched": true,
            "card_version": 7,
            "logical_bytes": 391000,
        })),
    )
    .await;

    let record = with_connection(server.uri(), |db| {
        let options = TableCardOptions::new()
            .with_tier("enriched")
            .with_question("which issues mention a timeout")
            .with_limit(5_u32);
        db.table_card("issues", &options)
    })
    .await
    .expect("table_card");

    assert_eq!(record.card["table"], json!("issues"));
    assert_eq!(record.card["schema"][1]["index"], json!("fts"));
    assert_eq!(record.tier.as_deref(), Some("lean"));
    assert_eq!(record.built_ms, 1772445600000);
    assert_eq!(record.storage_bytes, 482113);
    assert_eq!(record.logical_bytes, Some(391000));
    assert_eq!(record.card_version, 7);
    assert!(record.sketched && !record.pages);
    let (query, has_body) = only_request(&server).await;
    assert_eq!(
        query.as_deref(),
        Some("table=issues&tier=enriched&question=which+issues+mention+a+timeout&limit=5")
    );
    assert!(!has_body, "a GET carries no body");
}

#[tokio::test]
async fn prompt_cards_gets_several_tables_and_reads_the_text() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "GET",
        "/v1/table_card/mydb",
        None,
        200,
        Some(json!({
            "database": "support",
            "tier": "lean",
            "cards": "[{\"table\":\"issues\",\"rows\":1250}]",
            "vocabulary": "",
            "shown": ["issues", "logs"],
            "listed": [],
            "missing": ["invoices"],
            "ranked": false,
            "graded": false,
        })),
    )
    .await;

    let cards = with_connection(server.uri(), |db| {
        db.prompt_cards(
            &["issues", "logs", "invoices"],
            &PromptCardsOptions::new().with_overview(true),
        )
    })
    .await
    .expect("prompt_cards");

    assert_eq!(cards.database, "support");
    assert_eq!(cards.shown, ["issues", "logs"]);
    assert_eq!(cards.missing, ["invoices"]);
    assert!(cards.cards.contains("issues") && !cards.ranked && !cards.graded);
    let (query, _) = only_request(&server).await;
    assert_eq!(
        query.as_deref(),
        Some("tables=issues%2Clogs%2Cinvoices&overview=true")
    );
}

#[tokio::test]
async fn sub_agent_posts_the_question_and_reads_the_facts() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/sub_agent/mydb",
        Some(json!({
            "question": "Which services logged a timeout calling `billing-api` last week?",
            "table": "logs",
            "projection": ["service", "ts"],
            "k": 2,
        })),
        200,
        Some(json!({
            "facts": [
                {"table": "logs", "row": {"service": "checkout", "ts": "2026-03-02T10:14:07Z",
                 "message": "timeout calling billing-api after 30s"}},
                {"table": "logs", "row": {"service": "invoicing", "ts": "2026-03-03T08:41:55Z",
                 "message": "billing-api: request timeout"}},
            ],
            "coverage": {"rows_total": 37, "rows_returned": 2, "truncated": true},
            "statement":
                "SELECT service, ts, message FROM bm25_search('logs', 'message', 'timeout billing-api', 20)",
            "terminate": "answered",
            "turns": 2,
            "retries": 0,
            "inference_tokens": 4210,
        })),
    )
    .await;

    let answer = with_connection(server.uri(), |db| {
        let options = SubAgentOptions::new()
            .with_table("logs")
            .with_projection(["service", "ts"])
            .with_k(2_u32);
        db.sub_agent(
            "Which services logged a timeout calling `billing-api` last week?",
            &options,
        )
    })
    .await
    .expect("sub_agent");

    assert_eq!(answer.facts.len(), 2);
    assert_eq!(answer.facts[0].table.as_deref(), Some("logs"));
    assert_eq!(answer.facts[1].row["service"], json!("invoicing"));
    assert_eq!(answer.coverage.rows_total, 37);
    assert!(answer.coverage.truncated && answer.coverage.ranker.is_none());
    assert_eq!(answer.terminate, "answered");
    assert_eq!(
        (answer.turns, answer.retries, answer.inference_tokens),
        (2, 0, 4210)
    );
    assert!(
        answer
            .statement
            .as_deref()
            .is_some_and(|s| s.contains("bm25_search"))
    );
}

#[tokio::test]
async fn graph_expand_posts_the_rows_and_reads_what_they_reach() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/graph_expand/mydb",
        Some(json!({
            "table_name": "issues",
            "rows": [{"_id": "1048", "title": "Checkout fails when the cart is empty"}],
            "query": "checkout empty cart",
        })),
        200,
        Some(json!({
            "seeds": 1,
            "connected": [{"table": "code", "rows": [{
                "path": "src/checkout/cart.rs", "start_line": 88,
                "content": "pub fn checkout(cart: &Cart) -> Result<Order, CheckoutError> {",
                "relation": "defines checkout",
            }]}],
            "facts": [{"subject": "checkout", "relation": "rejects", "object": "an empty cart",
                       "table": "issues", "via": "row"}],
        })),
    )
    .await;

    let expansion = with_connection(server.uri(), |db| {
        let rows = [json!({"_id": "1048", "title": "Checkout fails when the cart is empty"})];
        db.graph_expand("issues", &rows, Some("checkout empty cart"), None)
    })
    .await
    .expect("graph_expand");

    assert_eq!(expansion.seeds, 1);
    assert_eq!(expansion.connected[0].table, "code");
    assert_eq!(
        expansion.connected[0].rows[0]["relation"],
        json!("defines checkout")
    );
    assert_eq!(expansion.facts[0].via, "row");
    assert_eq!(expansion.facts[0].object, "an empty cart");
    assert_eq!(expansion.note, None);
}

#[tokio::test]
async fn graph_facts_posts_the_statement_and_reads_the_rows() {
    let sql = "SELECT subject, relation, object, document FROM facts WHERE subject = 'Acme Corp' LIMIT 20";
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/graph_facts/mydb",
        Some(json!({ "sql": sql })),
        200,
        Some(json!({"rows": [{
            "subject": "Acme Corp", "relation": "acquired", "object": "Globex",
            "document": "annual-report-2024",
        }]})),
    )
    .await;

    let facts = with_connection(server.uri(), move |db| db.graph_facts(sql))
        .await
        .expect("graph_facts");
    assert_eq!(facts.rows.len(), 1);
    assert_eq!(facts.rows[0]["object"], json!("Globex"));
    assert_eq!(facts.note, None);
}

#[tokio::test]
async fn load_posts_the_request_and_reads_the_accepted_load() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/hydrate/mydb",
        Some(json!({
            "table": "support_tickets",
            "source": {"kind": "bucket", "bucket": "example-exports", "prefix": "tickets/2026/"},
            "format": "ndjson",
            "fts": [{"column": "body"}],
            "embed": {"column": "body_embedding", "source": ["body"]},
        })),
        202,
        Some(json!({"job": LOAD_JOB, "state": "admitting"})),
    )
    .await;

    let submitted = with_connection(server.uri(), |db| {
        let request = LoadRequest::new(LoadSource::bucket("example-exports", "tickets/2026/"))
            .with_table("support_tickets")
            .with_format(LoadFormat::NDJSON)
            .with_fts(vec![LoadFts::new("body")])
            .with_embed(LoadEmbed::new("body_embedding", ["body"]));
        db.load(&request)
    })
    .await
    .expect("load");

    let LoadSubmitted::Accepted(load) = submitted else {
        panic!("expected an accepted load, got {submitted:?}");
    };
    assert_eq!(load.job, LOAD_JOB);
    assert_eq!(load.state, LoadState::ADMITTING);
}

/// One route, four answers: which one came back is read off its fields.
#[tokio::test]
async fn load_reads_each_of_its_other_answers() {
    let request = json!({"source": {"kind": "prefix", "prefix": "staged/"}});
    let folder_table = json!({"folder": "tickets", "table": "tickets", "job": LOAD_JOB});
    let answers = [
        (
            202,
            json!({
                "plan": "plan-1", "state": "admitting", "request": request,
                "started_ms": 1796212800000_i64, "updated_ms": 1796212800000_i64,
            }),
        ),
        (200, json!({"job": LOAD_JOB, "admissible": true})),
        (
            200,
            json!({"tables": [folder_table], "admissible": true, "files_left_out": 2}),
        ),
        // A dry run's answer is read as one whatever else it carries: a
        // `state` here must not make it an accepted load.
        (
            200,
            json!({"job": LOAD_JOB, "admissible": true, "state": "pending"}),
        ),
        // A shape this version does not know is kept whole.
        (202, json!({"batch": "b-1", "loads": 3})),
        (201, json!({"job": LOAD_JOB, "state": "pending"})),
    ];
    let mut submitted = Vec::new();
    for (status, answer) in answers {
        let server = MockServer::start().await;
        mount_route(
            &server,
            "POST",
            "/v1/hydrate/mydb",
            Some(json!({
                "source": {"kind": "prefix", "prefix": "staged/"},
                "dry_run": false,
            })),
            status,
            Some(answer),
        )
        .await;
        submitted.push(
            with_connection(server.uri(), |db| {
                db.load(&LoadRequest::new(LoadSource::prefix("staged/")).with_dry_run(false))
            })
            .await
            .expect("load"),
        );
    }

    assert!(
        matches!(&submitted[0], LoadSubmitted::Plan(plan)
            if plan.plan == "plan-1" && plan.state == "admitting" && plan.tables.is_empty()),
        "{:?}",
        submitted[0]
    );
    assert!(
        matches!(&submitted[1], LoadSubmitted::Checked(checked)
            if checked.job == LOAD_JOB && checked.admissible),
        "{:?}",
        submitted[1]
    );
    assert!(
        matches!(&submitted[2], LoadSubmitted::TablesChecked(checked)
            if checked.tables[0].folder == "tickets" && checked.files_left_out == 2),
        "{:?}",
        submitted[2]
    );
    assert!(
        matches!(&submitted[3], LoadSubmitted::Checked(checked) if checked.admissible),
        "{:?}",
        submitted[3]
    );
    assert!(
        matches!(&submitted[4], LoadSubmitted::Other(answer) if answer["batch"] == "b-1"),
        "{:?}",
        submitted[4]
    );
    assert!(
        matches!(&submitted[5], LoadSubmitted::Other(answer) if answer["job"] == LOAD_JOB),
        "{:?}",
        submitted[5]
    );
}

#[tokio::test]
async fn load_status_gets_the_table_and_reads_the_status() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "GET",
        "/v1/hydrate/mydb",
        None,
        200,
        Some(json!({
            "job": LOAD_JOB,
            "state": "running",
            "request": {
                "table": "support_tickets",
                "source": {"kind": "bucket", "bucket": "example-exports", "prefix": "tickets/2026/"},
                "format": "ndjson",
                "fts": [{"column": "body"}],
                "embed": {"column": "body_embedding", "source": ["body"]},
                "no_embed": false,
                "batch": {},
                "on_failure": "keep",
                "resume": false,
                "if_exists": "refuse",
                "on_type_drift": "rewrite",
            },
            "host": {"state": "running"},
            "progress": {
                "shard": 3, "row_group": 0, "rows_committed": 120000, "commits": 12,
                "optimizes": 0, "embedded_texts": 120000, "embedding_in_flight": 2048,
                "bytes_read": 73400320,
            },
            "schema": {
                "name_map": {},
                "fts": [{"column": "body"}],
                "embed": {"column": "body_embedding", "source": ["body"]},
            },
            "usage": {"rows": 120000, "vectors": 120000, "logical_bytes": 251658240,
                      "write_millitokens": 48000},
            "started_ms": 1796212800000_i64,
            "updated_ms": 1796213100000_i64,
        })),
    )
    .await;

    let status = with_connection(server.uri(), |db| db.load_status("support_tickets"))
        .await
        .expect("load_status");

    assert_eq!(status.job, LOAD_JOB);
    assert_eq!(status.state, LoadState::RUNNING);
    assert_eq!(status.request.table.as_deref(), Some("support_tickets"));
    assert_eq!(status.request.format, Some(LoadFormat::NDJSON));
    assert_eq!(
        status.request.source.bucket.as_deref(),
        Some("example-exports")
    );
    assert_eq!(status.request.if_exists.as_deref(), Some("refuse"));
    let progress = status.progress.expect("progress");
    assert_eq!((progress.shard, progress.rows_committed), (3, 120000));
    assert_eq!(progress.embedding_in_flight, 2048);
    assert_eq!(status.usage.expect("usage").write_millitokens, 48000);
    assert_eq!(status.schema.expect("schema").fts[0].column, "body");
    assert_eq!(status.host.expect("host").state.as_deref(), Some("running"));
    assert_eq!(
        (status.started_ms, status.updated_ms),
        (1796212800000, 1796213100000)
    );
    assert!(status.parts.is_empty() && status.error.is_none());
    let (query, has_body) = only_request(&server).await;
    assert_eq!(query.as_deref(), Some("table=support_tickets"));
    assert!(!has_body, "a GET carries no body");
}

/// The routes are in preview: an answer carrying fields, a state and a
/// format this version does not name still reads, and the names it does not
/// know come back as they were sent.
#[tokio::test]
async fn answers_from_a_newer_service_still_read() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "GET",
        "/v1/hydrate/mydb",
        None,
        200,
        Some(json!({
            "job": LOAD_JOB,
            "state": "paused_for_review",
            "request": {
                "source": {"kind": "bucket", "bucket": "b", "prefix": "p/", "later_field": 1},
                "format": "avro",
                "later_option": {"a": 1},
            },
            "progress": {"rows_committed": 5, "later_counter": 9},
            "started_ms": 1,
            "updated_ms": 2,
            "later_top_level": ["x"],
        })),
    )
    .await;
    mount_route(
        &server,
        "POST",
        "/v1/find/mydb",
        None,
        200,
        Some(json!({
            "total": 1,
            "truncated": false,
            "lines": [{"columns": {}, "line_index": 0, "line": "x", "later_field": true}],
            "groups_total": 0,
            "later_top_level": {"nested": 1},
        })),
    )
    .await;

    let (status, found) = with_connection(server.uri(), |db| {
        (
            db.load_status("t"),
            db.find("t", "body", "x", &FindOptions::new()),
        )
    })
    .await;

    let status = status.expect("load_status");
    assert_eq!(status.state.as_str(), "paused_for_review");
    assert_ne!(status.state, LoadState::RUNNING);
    assert_eq!(
        status.request.format.as_ref().map(LoadFormat::as_str),
        Some("avro")
    );
    assert_eq!(status.request.extra["later_option"], json!({"a": 1}));
    assert_eq!(status.request.source.extra["later_field"], json!(1));
    assert_eq!(status.progress.expect("progress").rows_committed, 5);
    let found = found.expect("find");
    assert_eq!(found.total, 1);
    assert_eq!(found.lines[0].file_line, None);
}

/// The raw variants the language bindings call return the body as the
/// service sent it: a field no type names is kept, a field left out is not
/// added, and an answer with no body is `None`. They refuse a local
/// connection as the typed methods do.
#[tokio::test]
async fn raw_variants_return_the_answer_as_the_service_sent_it() {
    let answer = json!({
        "total": 1,
        "truncated": false,
        "lines": [{"columns": {}, "line_index": 0, "line": "x", "later_field": [1, 2]}],
        "groups_total": 0,
        "later_top_level": {"nested": true},
    });
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/find/mydb",
        None,
        200,
        Some(answer.clone()),
    )
    .await;
    mount_route(&server, "DELETE", "/v1/hydrate/mydb", None, 200, None).await;

    let (found, cleared) = with_connection(server.uri(), |db| {
        (
            db.find_raw("t", "body", "x", &FindOptions::new()),
            db.cancel_load_raw("t"),
        )
    })
    .await;
    assert_eq!(found.expect("find_raw"), answer);
    assert_eq!(cleared.expect("cancel_load_raw"), None);

    let local = infino::connect("memory://").expect("connect");
    let refused = local.find_raw("t", "body", "x", &FindOptions::new());
    assert!(
        matches!(&refused, Err(InfinoError::Unsupported(m))
            if m.contains("needs an Infino Cloud connection")),
        "{refused:?}"
    );
}

/// A format this version does not name is sent as the caller gave it.
#[tokio::test]
async fn load_sends_a_format_this_version_does_not_name() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/hydrate/mydb",
        Some(json!({
            "source": {"kind": "prefix", "prefix": "staged/"},
            "table": "t",
            "format": "avro",
        })),
        202,
        Some(json!({"job": LOAD_JOB, "state": "pending"})),
    )
    .await;

    let submitted = with_connection(server.uri(), |db| {
        db.load(
            &LoadRequest::new(LoadSource::prefix("staged/"))
                .with_table("t")
                .with_format(LoadFormat::new("avro")),
        )
    })
    .await
    .expect("load");
    assert!(
        matches!(&submitted, LoadSubmitted::Accepted(load) if load.state == LoadState::PENDING),
        "{submitted:?}"
    );
}

#[tokio::test]
async fn load_plan_status_gets_the_plan() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "GET",
        "/v1/hydrate/mydb",
        None,
        200,
        Some(json!({
            "plan": "plan-1",
            "state": "admitted",
            "request": {"source": {"kind": "prefix", "prefix": "staged/"}},
            "started_ms": 1796212800000_i64,
            "updated_ms": 1796212900000_i64,
            "tables": [{"folder": "tickets", "table": "tickets", "job": LOAD_JOB,
                        "key_patterns": ["*.ndjson"]}],
            "copies_left_out": 1,
        })),
    )
    .await;

    let plan = with_connection(server.uri(), |db| db.load_plan_status("plan-1"))
        .await
        .expect("load_plan_status");

    assert_eq!(
        (plan.plan.as_str(), plan.state.as_str()),
        ("plan-1", "admitted")
    );
    assert_eq!(plan.tables[0].job, LOAD_JOB);
    assert_eq!(plan.tables[0].key_patterns, ["*.ndjson"]);
    assert_eq!((plan.copies_left_out, plan.files_left_out), (1, 0));
    let (query, _) = only_request(&server).await;
    assert_eq!(query.as_deref(), Some("plan=plan-1"));
}

/// A live load answers 202 with the load being cancelled; a load that had
/// ended answers 200 with no body, its record cleared.
#[tokio::test]
async fn cancel_load_deletes_and_tells_a_cancel_from_a_clear() {
    let cancelling = MockServer::start().await;
    mount_route(
        &cancelling,
        "DELETE",
        "/v1/hydrate/mydb",
        None,
        202,
        Some(json!({"job": LOAD_JOB, "state": "cancelling"})),
    )
    .await;
    let cleared = MockServer::start().await;
    mount_route(&cleared, "DELETE", "/v1/hydrate/mydb", None, 200, None).await;

    let live = with_connection(cancelling.uri(), |db| db.cancel_load("support_tickets"))
        .await
        .expect("cancel_load")
        .expect("a load being cancelled");
    assert_eq!(live.job, LOAD_JOB);
    assert_eq!(live.state, LoadState::CANCELLING);
    let ended = with_connection(cleared.uri(), |db| db.cancel_load("support_tickets"))
        .await
        .expect("cancel_load");
    assert_eq!(ended, None);

    for server in [&cancelling, &cleared] {
        let (query, has_body) = only_request(server).await;
        assert_eq!(query.as_deref(), Some("table=support_tickets"));
        assert!(!has_body, "a DELETE carries no body");
    }
}

#[tokio::test]
async fn sync_posts_to_the_table_and_reads_the_pass() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/hydrate/mydb/support_tickets/sync",
        None,
        202,
        Some(json!({
            "job": LOAD_JOB,
            "state": "pending",
            "new": [{
                "key": "2026-12-01/part-0007.ndjson", "file_no": 42, "change": "new",
                "marker": "\"9b2cf535f27731c974343645a3985328\"",
                "etag": "\"9b2cf535f27731c974343645a3985328\"",
                "size": 1048576, "mtime_ms": 1796126400000_i64, "rows": 0,
            }],
            "rewritten": [],
            "gone": [],
        })),
    )
    .await;
    let dry = MockServer::start().await;
    mount_route(
        &dry,
        "POST",
        "/v1/hydrate/mydb/support_tickets/sync",
        None,
        200,
        Some(json!({
            "job": LOAD_JOB, "state": "synced", "new": [], "rewritten": [], "gone": [],
            "dry_run": true, "deferred": 3,
        })),
    )
    .await;

    let pass = with_connection(server.uri(), |db| db.sync("support_tickets", false))
        .await
        .expect("sync");
    assert_eq!(pass.state, LoadState::PENDING);
    assert_eq!(pass.new[0].key, "2026-12-01/part-0007.ndjson");
    assert_eq!((pass.new[0].file_no, pass.new[0].size), (42, 1048576));
    assert_eq!(pass.new[0].change, "new");
    assert!(pass.rewritten.is_empty() && pass.gone.is_empty() && !pass.dry_run);
    let (query, has_body) = only_request(&server).await;
    assert_eq!(query, None, "a real pass sends no dry_run");
    assert!(!has_body, "the route takes no body");
    // A POST with no body says so; some front ends answer 411 otherwise.
    let sent = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    assert_eq!(
        sent[0]
            .headers
            .get("content-length")
            .and_then(|length| length.to_str().ok()),
        Some("0")
    );

    let report = with_connection(dry.uri(), |db| db.sync("support_tickets", true))
        .await
        .expect("sync dry run");
    assert_eq!(report.state, LoadState::SYNCED);
    assert!(report.dry_run);
    assert_eq!(report.deferred, 3);
    let (query, _) = only_request(&dry).await;
    assert_eq!(query.as_deref(), Some("dry_run=true"));
}

/// The table is a path segment of the sync route, so a name that would
/// change the path is refused before any request is sent.
#[tokio::test]
async fn sync_refuses_a_name_that_would_change_the_path() {
    let server = MockServer::start().await;
    let results = with_connection(server.uri(), |db| {
        [
            "",
            "a/b",
            "a?x=1",
            "a#b",
            "a%2Fb",
            "a b",
            // The HTTP client resolves dot segments and reads `\` as `/`:
            // each of these would land on another path, the last on
            // another database's.
            ".",
            "..",
            "a\\b",
            "..\\other\\t",
            "%2e%2e",
            "a\tb",
        ]
        .map(|name| db.sync(name, false))
    })
    .await;
    for result in results {
        assert!(matches!(result, Err(InfinoError::Config(_))), "{result:?}");
    }
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    assert!(requests.is_empty(), "nothing was sent");
}

/// A name the guard lets through is sent as one percent-encoded segment, so
/// a character that means something in a URL stays part of the name.
#[tokio::test]
async fn sync_sends_the_table_as_one_encoded_segment() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/hydrate/mydb/tickets%2B2026%3A%C3%A9.v1/sync",
        None,
        200,
        Some(json!({"job": LOAD_JOB, "state": "synced", "new": [], "rewritten": [], "gone": []})),
    )
    .await;
    let pass = with_connection(server.uri(), |db| db.sync("tickets+2026:é.v1", false))
        .await
        .expect("sync");
    assert_eq!(pass.state, LoadState::SYNCED);
}

/// The names of a `tables` query travel comma-separated, which can say
/// neither "no tables" nor a name holding a comma: both are refused before
/// any request.
#[tokio::test]
async fn prompt_cards_refuses_what_the_query_cannot_say() {
    let server = MockServer::start().await;
    let results = with_connection(server.uri(), |db| {
        let options = PromptCardsOptions::new();
        [
            db.prompt_cards(&[], &options),
            db.prompt_cards(&["issues", "a,b"], &options),
        ]
    })
    .await;
    for result in results {
        assert!(matches!(result, Err(InfinoError::Config(_))), "{result:?}");
    }
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    assert!(requests.is_empty(), "nothing was sent");
}

/// A key in `extra` that names a field the request already has would be
/// written over that field: it is refused, with the key named, before any
/// request.
#[tokio::test]
async fn load_refuses_an_extra_key_that_names_a_field() {
    let server = MockServer::start().await;
    let results = with_connection(server.uri(), |db| {
        let mut shadows_set = LoadRequest::new(LoadSource::prefix("staged/")).with_table("t");
        shadows_set.extra.insert("table".into(), json!("other"));
        let mut shadows_unset = LoadRequest::new(LoadSource::prefix("staged/"));
        shadows_unset.extra.insert("format".into(), json!("csv"));
        let mut shadows_source = LoadRequest::new(LoadSource::prefix("staged/"));
        shadows_source.extra.insert("source".into(), json!({}));
        let mut in_source = LoadRequest::new(LoadSource::prefix("staged/"));
        in_source
            .source
            .extra
            .insert("kind".into(), json!("bucket"));
        [
            (db.load(&shadows_set), "table"),
            (db.load(&shadows_unset), "format"),
            (db.load(&shadows_source), "source"),
            (db.load(&in_source), "kind"),
        ]
    })
    .await;
    for (result, key) in results {
        assert!(
            matches!(&result, Err(InfinoError::Config(m)) if m.contains(&format!("`{key}`"))),
            "{key}: {result:?}"
        );
    }
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");
    assert!(requests.is_empty(), "nothing was sent");
}

/// A 2xx whose body is not JSON, or is JSON of the wrong shape, is the
/// transport's `Backend` error naming the operation, never a panic or a
/// half-read answer.
#[tokio::test]
async fn a_malformed_or_misshapen_answer_is_a_backend_error() {
    let malformed = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/find/mydb"))
        .respond_with(ResponseTemplate::new(200).set_body_raw("{\"total\": ", "application/json"))
        .mount(&malformed)
        .await;
    let misshapen = MockServer::start().await;
    mount_route(
        &misshapen,
        "POST",
        "/v1/join_keys/mydb",
        None,
        200,
        Some(json!({"joins": "none", "pairs": 1, "counted": 1, "model_tokens": 0})),
    )
    .await;

    let found = with_connection(malformed.uri(), |db| {
        db.find("t", "body", "x", &FindOptions::new())
    })
    .await;
    assert!(
        matches!(&found, Err(InfinoError::Backend(m)) if m.starts_with("find: parsing response")),
        "{found:?}"
    );
    let keys = with_connection(misshapen.uri(), |db| db.join_keys(&["a", "b"])).await;
    assert!(
        matches!(&keys, Err(InfinoError::Backend(m)) if m.starts_with("join_keys: parsing response")),
        "{keys:?}"
    );
}

/// An explicit `null` where a field is optional, or has a default, reads as
/// the field being absent rather than failing the whole answer.
#[tokio::test]
async fn explicit_nulls_in_an_answer_read_as_absent() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/find/mydb",
        None,
        200,
        Some(json!({
            "total": 1,
            "truncated": false,
            "lines": [{"columns": {}, "line_index": 0, "file_line": null, "line": "x"}],
            "groups_total": 0,
            "groups": null,
        })),
    )
    .await;
    mount_route(
        &server,
        "GET",
        "/v1/hydrate/mydb",
        None,
        200,
        Some(json!({
            "job": LOAD_JOB,
            "state": "running",
            "request": {"source": {"kind": "prefix", "prefix": "p/"}, "table": null, "fts": null},
            "started_ms": 1,
            "updated_ms": 2,
            "error": null,
            "parts": null,
            "unmatched_paths": null,
            "progress": {"shard": null, "rows_committed": 5, "deferred_files": null},
            "schema": {"name_map": null, "fts": null, "embed": null},
            "usage": null,
        })),
    )
    .await;

    let (found, status) = with_connection(server.uri(), |db| {
        (
            db.find("t", "body", "x", &FindOptions::new()),
            db.load_status("t"),
        )
    })
    .await;
    let found = found.expect("find");
    assert!(found.groups.is_empty() && found.lines[0].file_line.is_none());
    let status = status.expect("load_status");
    assert!(status.parts.is_empty() && status.error.is_none() && status.usage.is_none());
    assert_eq!(status.unmatched_paths, 0);
    assert!(status.request.table.is_none() && status.request.fts.is_none());
    let progress = status.progress.expect("progress");
    assert_eq!((progress.shard, progress.rows_committed), (0, 5));
    assert!(progress.deferred_files.is_empty());
    let schema = status.schema.expect("schema");
    assert!(schema.name_map.is_empty() && schema.fts.is_empty() && schema.embed.is_none());
}

/// A query value is sent encoded and arrives as it was given, whatever it
/// holds.
#[tokio::test]
async fn query_values_arrive_as_given() {
    let awkward = "a,b c*&#/é";
    let server = MockServer::start().await;
    let answer = json!({
        "database": "d", "tier": "enriched", "cards": "", "vocabulary": "",
        "shown": [], "listed": [], "missing": [], "ranked": true, "graded": false,
    });
    Mock::given(method("GET"))
        .and(path("/v1/table_card/mydb"))
        .and(query_param("tables", "issues,logs"))
        .and(query_param("tier", "enriched"))
        .and(query_param("question", awkward))
        .respond_with(ResponseTemplate::new(200).set_body_json(answer))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/table_card/mydb"))
        .and(query_param("table", "issues"))
        .and(query_param("whole", "3"))
        .and(query_param("families", "2"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"card": {}, "built_ms": 1, "storage_bytes": 2})),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/table_card/mydb"))
        .and(query_param("table", "issues"))
        .and(query_param("pattern", awkward))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(
                json!({"card": {}, "built_ms": 1, "storage_bytes": 2, "matched": 4}),
            ),
        )
        .expect(1)
        .mount(&server)
        .await;

    let (cards, budgeted, matched) = with_connection(server.uri(), move |db| {
        (
            db.prompt_cards(
                &["issues", "logs"],
                &PromptCardsOptions::new()
                    .with_tier("enriched")
                    .with_question(awkward),
            ),
            db.table_card(
                "issues",
                &TableCardOptions::new().with_whole(3).with_families(2),
            ),
            db.table_card("issues", &TableCardOptions::new().with_pattern(awkward)),
        )
    })
    .await;
    assert!(cards.expect("prompt_cards").ranked);
    budgeted.expect("table_card with a budget");
    assert_eq!(matched.expect("table_card by pattern").matched, Some(4));
}

/// The preview routes report a refusal through the transport's one status
/// mapping. An agent route answers 403 until the account has the agent APIs
/// enabled: that is `Backend` with the status and the service's words in the
/// message, as every refused key is.
#[tokio::test]
async fn preview_routes_map_statuses_as_every_route_does() {
    let server = MockServer::start().await;
    let refusals = [
        (
            "POST",
            "/v1/find/mydb",
            403,
            "the agent APIs are not enabled for this account",
        ),
        (
            "GET",
            "/v1/table_card/mydb",
            404,
            "no card is stored for the table",
        ),
        (
            "POST",
            "/v1/join_keys/mydb",
            400,
            "fewer than two distinct tables",
        ),
        ("POST", "/v1/sub_agent/mydb", 429, "the model pool is full"),
        (
            "POST",
            "/v1/graph_facts/mydb",
            503,
            "the database is still activating",
        ),
        (
            "POST",
            "/v1/hydrate/mydb",
            409,
            "the table already has a load on record",
        ),
        (
            "GET",
            "/v1/hydrate/mydb",
            404,
            "the table has no load on record",
        ),
        (
            "DELETE",
            "/v1/hydrate/mydb",
            412,
            "the load's record changed",
        ),
        (
            "POST",
            "/v1/hydrate/mydb/t/sync",
            409,
            "the table was not loaded with sync",
        ),
    ];
    for (verb, route, status, message) in refusals {
        mount_route(
            &server,
            verb,
            route,
            None,
            status,
            Some(json!({ "error": message })),
        )
        .await;
    }

    let errors = with_connection(server.uri(), |db| {
        let message = |e: InfinoError| e.to_string();
        [
            db.find("t", "body", "x", &FindOptions::new())
                .map(drop)
                .map_err(message),
            db.table_card("t", &TableCardOptions::new())
                .map(drop)
                .map_err(message),
            db.join_keys(&["a"]).map(drop).map_err(message),
            db.sub_agent("why?", &SubAgentOptions::new())
                .map(drop)
                .map_err(message),
            db.graph_facts("SELECT 1 FROM facts")
                .map(drop)
                .map_err(message),
            db.load(&LoadRequest::new(LoadSource::prefix("staged/")).with_table("t"))
                .map(drop)
                .map_err(message),
            db.load_status("t").map(drop).map_err(message),
            db.cancel_load("t").map(drop).map_err(message),
            db.sync("t", false).map(drop).map_err(message),
        ]
        .map(|result| result.expect_err("a refusal"))
    })
    .await;

    // `Display` leads with the class, so the prefix says which variant it is.
    let expected = [
        ("backend: find: server returned 403: ", refusals[0].3),
        ("not found: table_card: ", refusals[1].3),
        ("backend: join_keys: server returned 400: ", refusals[2].3),
        ("backend: sub_agent: server returned 429: ", refusals[3].3),
        (
            "unavailable: graph_facts: server returned 503: ",
            refusals[4].3,
        ),
        ("already exists: load: ", refusals[5].3),
        ("not found: load_status: ", refusals[6].3),
        ("conflict: cancel_load: ", refusals[7].3),
        // Not "already exists": the table is not a sync table, or is busy.
        ("conflict: sync: ", refusals[8].3),
    ];
    for (error, (prefix, message)) in errors.iter().zip(expected) {
        assert!(error.starts_with(prefix), "{error}");
        assert!(error.contains(message), "{error}");
    }
}

/// The 403 an agent route gives is matchable on the variant and the status.
#[tokio::test]
async fn an_agent_route_403_is_a_backend_error_naming_the_status() {
    let server = MockServer::start().await;
    mount_route(
        &server,
        "POST",
        "/v1/validate/mydb",
        None,
        403,
        Some(json!({"error": "the agent APIs are not enabled for this account"})),
    )
    .await;
    let result = with_connection(server.uri(), |db| {
        db.validate("t", "body", "SELECT 1", &[], None)
    })
    .await;
    assert!(
        matches!(&result, Err(InfinoError::Backend(m))
            if m.contains("server returned 403") && m.contains("agent APIs are not enabled")),
        "{result:?}"
    );
}

/// A zero request timeout is refused at connect.
#[test]
fn zero_request_timeout_is_refused_at_connect() {
    let result = infino::connect_with(
        "http://127.0.0.1:1/mydb",
        ConnectOptions::new()
            .with_api_key(KEY)
            .with_request_timeout(Duration::ZERO),
    );
    assert!(
        matches!(result, Err(InfinoError::Config(_))),
        "got {:?}",
        result.err()
    );
}

/// Plain `http://` to a remote host is refused at connect unless the caller
/// opts in with `with_allow_http`.
#[test]
fn http_to_remote_host_needs_allow_http() {
    // `.invalid` never resolves; connect does not touch the network.
    let uri = "http://search.invalid:8080/mydb";
    let refused = infino::connect_with(uri, ConnectOptions::new().with_api_key(KEY));
    assert!(
        matches!(&refused, Err(InfinoError::Backend(m)) if m.contains("allow-http")),
        "got {:?}",
        refused.err()
    );
    let allowed = infino::connect_with(
        uri,
        ConnectOptions::new()
            .with_api_key(KEY)
            .with_allow_http(true),
    );
    assert!(allowed.is_ok(), "got {:?}", allowed.err());
}

/// Collect the sorted, deduped `<op>` segment from each `/v1/<op>/…` path.
fn path_segments(paths: impl Iterator<Item = String>) -> Vec<String> {
    let mut segs: Vec<String> = paths
        .filter_map(|p| {
            p.strip_prefix("/v1/")
                .map(|rest| rest.split('/').next().unwrap_or_default().to_string())
        })
        .collect();
    segs.sort();
    segs.dedup();
    segs
}

/// The request-body schema name the spec defines for `(method, <op>)`, if the
/// operation carries a JSON body. `None` for bodyless ops (binary/query-param).
/// Vector columns must be at least this wide; the smallest the engine accepts.
const CONFORMANCE_VECTOR_DIM: i32 = 16;

/// A schema with one column of each indexable kind, so the conformance
/// `create_table` can declare every index option the transport knows how to
/// send.
fn full_index_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::LargeUtf8, false),
        Field::new(
            "emb",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                CONFORMANCE_VECTOR_DIM,
            ),
            false,
        ),
    ]))
}

/// Every FTS option set to a non-default value, plus a vector index: the
/// widest `indexes` object the transport can emit. An empty spec sends no
/// nested object at all, which is how three per-column options shipped in
/// the engine before the hosted API knew any of them.
fn full_index_spec() -> IndexSpec {
    IndexSpec::new()
        .fts(
            FtsField::new("text")
                .bm25(1.6, 0.4)
                .stored(false)
                .positions(true)
                .stopwords(Stopwords::English)
                .stemmer(Stemmer::English),
        )
        .vector("emb", CONFORMANCE_VECTOR_DIM as usize, Metric::Cosine)
}

/// Walk `value` against `schema`, following `$ref`s into the spec and trying
/// each `oneOf` / `anyOf` alternative, and record every structural mismatch:
/// a required field absent, a field the schema does not define (the server's
/// `deny_unknown_fields` would 400 it), a value outside an `enum`, or an
/// element that fits no alternative. `at` names the position for the message.
fn conform(
    spec: &serde_json::Value,
    schema: &serde_json::Value,
    value: &serde_json::Value,
    at: &str,
    errors: &mut Vec<String>,
) {
    if let Some(r) = schema.get("$ref").and_then(serde_json::Value::as_str) {
        let Some(target) = spec.pointer(r.trim_start_matches('#')) else {
            errors.push(format!("{at}: unresolvable $ref {r}"));
            return;
        };
        return conform(spec, target, value, at, errors);
    }
    if value.is_null() {
        return; // nullability is the schema's business, not the transport's
    }
    // A declared JSON type must match, or a `oneOf` like `[null, Indexes]`
    // would accept an object through its null arm and never walk the object.
    if let Some(declared) = schema.get("type") {
        let allowed: Vec<&str> = match declared {
            serde_json::Value::String(t) => vec![t.as_str()],
            serde_json::Value::Array(ts) => {
                ts.iter().filter_map(serde_json::Value::as_str).collect()
            }
            _ => Vec::new(),
        };
        let actual = match value {
            serde_json::Value::Null => "null",
            serde_json::Value::Bool(_) => "boolean",
            serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
            serde_json::Value::Number(_) => "number",
            serde_json::Value::String(_) => "string",
            serde_json::Value::Array(_) => "array",
            serde_json::Value::Object(_) => "object",
        };
        let fits = allowed
            .iter()
            .any(|t| *t == actual || (*t == "number" && actual == "integer"));
        if !allowed.is_empty() && !fits {
            errors.push(format!("{at}: is {actual}, schema allows {allowed:?}"));
            return;
        }
    }
    if let Some(alts) = schema
        .get("oneOf")
        .or_else(|| schema.get("anyOf"))
        .and_then(serde_json::Value::as_array)
    {
        // Report the alternative that got past the type check: for a
        // `[null, Indexes]` union the null arm's "is object" says nothing,
        // while the Indexes arm names the field the service does not know.
        let mut attempts: Vec<Vec<String>> = Vec::new();
        for alt in alts {
            let mut attempt = Vec::new();
            conform(spec, alt, value, at, &mut attempt);
            if attempt.is_empty() {
                return;
            }
            attempts.push(attempt);
        }
        let type_only = |a: &Vec<String>| a.len() == 1 && a[0].contains(", schema allows ");
        let best = attempts
            .iter()
            .find(|a| !type_only(a))
            .or_else(|| attempts.first())
            .expect("a oneOf has at least one alternative");
        errors.push(format!(
            "{at}: fits none of the {} alternatives; closest: {}",
            alts.len(),
            best.join("; ")
        ));
        return;
    }
    if let Some(properties) = schema
        .get("properties")
        .and_then(serde_json::Value::as_object)
    {
        let Some(obj) = value.as_object() else {
            errors.push(format!("{at}: expected an object"));
            return;
        };
        let required: BTreeSet<&str> = schema["required"]
            .as_array()
            .map(|a| a.iter().filter_map(serde_json::Value::as_str).collect())
            .unwrap_or_default();
        let sent: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
        let defined: BTreeSet<&str> = properties.keys().map(String::as_str).collect();
        for missing in required.difference(&sent) {
            errors.push(format!("{at}: omits required field `{missing}`"));
        }
        for unknown in sent.difference(&defined) {
            errors.push(format!(
                "{at}: sends field `{unknown}` the schema does not define (the server would reject it)"
            ));
        }
        for (name, sub) in properties {
            if let Some(v) = obj.get(name) {
                conform(spec, sub, v, &format!("{at}.{name}"), errors);
            }
        }
        return;
    }
    if let Some(items) = schema.get("items") {
        let Some(arr) = value.as_array() else {
            errors.push(format!("{at}: expected an array"));
            return;
        };
        for (i, v) in arr.iter().enumerate() {
            conform(spec, items, v, &format!("{at}[{i}]"), errors);
        }
        return;
    }
    if let Some(allowed) = schema.get("enum").and_then(serde_json::Value::as_array)
        && !allowed.contains(value)
    {
        errors.push(format!("{at}: value {value} is not one of {allowed:?}"));
    }
}

/// Call every preview operation with every option the transport can send,
/// so each request body is as wide as it gets when it is checked against the
/// spec. The answers do not matter here; the requests are what is recorded.
fn drive_preview_operations(db: &infino::Connection) {
    let rows = [json!({"id": 1})];
    let find = FindOptions::new()
        .with_projection(["id"])
        .with_group_by("id")
        .with_line_base("id")
        .with_ignore_case(true)
        .with_limit(1_u32)
        .with_rerank(Rerank::new("q").with_k(1_u32));
    let _ = db.find("posts", "text", "x", &find);
    let _ = db.validate("posts", "text", "SELECT 1", &rows, Some("q"));
    let _ = db.join_keys(&["posts", "users"]);
    let _ = db.table_card(
        "posts",
        &TableCardOptions::new()
            .with_tier("lean")
            .with_question("q")
            .with_limit(1),
    );
    let _ = db.table_card(
        "posts",
        &TableCardOptions::new().with_whole(1).with_families(1),
    );
    let _ = db.table_card("posts", &TableCardOptions::new().with_pattern("*"));
    let _ = db.prompt_cards(
        &["posts", "users"],
        &PromptCardsOptions::new()
            .with_tier("lean")
            .with_question("q")
            .with_overview(true),
    );
    let sub_agent = SubAgentOptions::new()
        .with_table("posts")
        .with_tables(["posts"])
        .with_projection(["id"])
        .with_k(1_u32)
        .with_answer(true)
        .with_context("c")
        .with_facts(vec![Fact::new(serde_json::Map::new()).with_table("posts")])
        .with_include_transcript(true)
        .with_max_turns(1_u32)
        .with_max_wall_secs(1)
        .with_playbook("p");
    let _ = db.sub_agent("q", &sub_agent);
    let _ = db.graph_expand("posts", &rows, Some("q"), Some("SELECT 1"));
    let _ = db.graph_facts("SELECT 1 FROM facts");
    let key = json!({"kind": "aws_kms", "key_arn": "arn:aws:kms:r:1:key/k", "bucket_key": true});
    let load = LoadRequest::new(LoadSource::bucket("b", "p/").with_encryption(key))
        .with_path_columns(json!({"hive": true}))
        .with_path_filter(json!({"dt": {"gte": "2026-01-01", "in": ["a", 1]}}))
        .with_snapshot(json!({"index": "i", "snapshot": "s"}))
        .with_table("posts")
        .with_format(LoadFormat::CSV)
        .with_fts(vec![LoadFts::new("text").with_analyzer("standard")])
        .with_embed(LoadEmbed::new("emb", ["text"]))
        .with_no_embed(false)
        .with_no_fts(false)
        .with_dry_run(true)
        .with_resume(false)
        .with_sync(false)
        .with_columns(["text"])
        .with_text_columns(["text"])
        .with_key_patterns(["*.csv"])
        .with_docs(["README.md"])
        .with_if_exists("refuse")
        .with_on_failure("keep")
        .with_on_type_drift("rewrite")
        .with_parts(1)
        .with_batch(
            LoadBatch::new()
                .with_commit_target_mb(1)
                .with_max_rows_per_commit(1)
                .with_optimize_every_commits(1),
        )
        .with_chunk(
            LoadChunk::new("text")
                .with_max_tokens(8_u32)
                .with_overlap_tokens(1_u32)
                .with_markdown(true)
                .with_index_column("chunk")
                .with_path_column("path")
                .with_first_chunk_only(["title"]),
        )
        .with_csv(
            LoadCsv::new()
                .with_delimiter(";")
                .with_quote("\"")
                .with_header(true),
        )
        .with_notify(LoadNotify::new("a@example.com").with_link("https://example.com/t"));
    let _ = db.load(&load);
    // The other two source forms, and path columns in their list form.
    let listed =
        json!([{"column": "day", "from": "key", "pattern": "{value}/{_*}", "type": "date"}]);
    let _ = db.load(
        &LoadRequest::new(LoadSource::public_s3("b", "p/", "us-east-1")).with_path_columns(listed),
    );
    let _ = db.load(&LoadRequest::new(LoadSource::prefix("staged/")));
    let _ = db.load_status("posts");
    let _ = db.load_plan_status("plan-1");
    let _ = db.cancel_load("posts");
    let _ = db.sync("posts", true);
}

/// The spec's path template a request path fits, with its operations: the
/// template whose segments equal the path's, a `{parameter}` segment taking
/// any one. A template with more literal segments wins, so `/v1/databases`
/// is not read as some other route's parameter.
fn path_template<'a>(
    spec: &'a serde_json::Value,
    request_path: &str,
) -> Option<(&'a str, &'a serde_json::Value)> {
    let sent: Vec<&str> = request_path.split('/').collect();
    let is_parameter = |segment: &str| segment.starts_with('{') && segment.ends_with('}');
    spec["paths"]
        .as_object()?
        .iter()
        .filter(|(template, _)| {
            let segments: Vec<&str> = template.split('/').collect();
            segments.len() == sent.len()
                && segments
                    .iter()
                    .zip(&sent)
                    .all(|(segment, sent)| is_parameter(segment) || segment == sent)
        })
        .max_by_key(|(template, _)| template.split('/').filter(|s| !is_parameter(s)).count())
        .map(|(template, operations)| (template.as_str(), operations))
}

/// Check one recorded request against the spec and record every mismatch:
/// a path no template fits, a method the path does not define, a query key
/// the operation does not declare, a required query parameter left out,
/// and the body: a JSON object against the operation's request schema, and
/// anything else only as a content type the operation declares.
fn conform_request(
    spec: &serde_json::Value,
    verb: &str,
    request_path: &str,
    query: &BTreeSet<String>,
    content_type: Option<&str>,
    body: &[u8],
    errors: &mut Vec<String>,
) {
    let at = format!("{verb} {request_path}");
    let Some((template, operations)) = path_template(spec, request_path) else {
        errors.push(format!("{at}: no path in the spec fits"));
        return;
    };
    let Some(operation) = operations.get(verb.to_lowercase()) else {
        errors.push(format!("{at}: {template} does not define {verb}"));
        return;
    };
    let declared: Vec<&serde_json::Value> = operation["parameters"]
        .as_array()
        .map(|all| all.iter().filter(|p| p["in"] == "query").collect())
        .unwrap_or_default();
    fn name(parameter: &serde_json::Value) -> &str {
        parameter["name"].as_str().unwrap_or_default()
    }
    for key in query {
        if !declared.iter().any(|p| name(p) == key) {
            errors.push(format!(
                "{at}: sends query `{key}`, which {template} does not declare"
            ));
        }
    }
    for parameter in &declared {
        if parameter["required"] == true && !query.contains(name(parameter)) {
            errors.push(format!("{at}: omits required query `{}`", name(parameter)));
        }
    }
    let content = &operation["requestBody"]["content"];
    let body: serde_json::Value = serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
    match content.pointer("/application~1json/schema") {
        Some(schema) if body.is_object() => conform(spec, schema, &body, &at, errors),
        // Not a JSON object: it must be a body of another type the operation
        // takes (the Arrow stream of an append), when it requires one.
        _ if operation["requestBody"]["required"] == true
            && content_type.is_none_or(|sent| content.get(sent).is_none()) =>
        {
            errors.push(format!(
                "{at}: sends {content_type:?}, and {template} requires a body of a type it declares"
            ));
        }
        _ => {}
    }
}

/// The remote client's wire calls must match the published data-plane API spec.
///
/// The spec (`fixtures/hosted-openapi.json`) is the source of truth, refreshed
/// from the deployed `/openapi.json` by the `refresh-hosted-openapi` workflow.
/// This drives every public method against a mock server, captures the requests
/// the client emits, and checks them against the spec at two levels:
///
/// 1. **Operations** — the set of `/v1/<op>` paths called equals the spec's
///    paths. A hosted operation added or removed fails here.
/// 2. **Request signatures** — for each operation with a JSON body, the fields
///    the client sends conform to the spec's request schema: every required
///    field is present, and no field is undefined (the server's
///    `deny_unknown_fields` would 400 an undefined one). A renamed, newly
///    required, or removed field fails here. The check walks nested objects
///    through `$ref` and `oneOf`, so a per-column index option the service
///    does not know fails here too — `create_table` is driven with every
///    option set, because an empty spec sends no nested object to check.
///
/// For every request, with or without a body, it also checks the shape of
/// the call itself: the path fits a path of the spec, that path defines the
/// method used, every query key sent is one the operation declares, and
/// every query parameter it requires is sent. A wrong verb, sub-path or
/// query key fails here.
///
/// The Rust remote transport is the single place these requests are built; the
/// node and python bindings call through it, so this one check covers all three
/// bindings. A failure means: the hosted API changed — update the transport.
///
/// `#[ignore]`d on purpose: this checks conformance to an external, moving
/// contract (the hosted API), so it is deliberately kept out of `make ci` — a
/// hosted-service change must never gate an OSS engine release. It is run
/// explicitly by the `hosted-api-drift` workflow (on spec/transport changes)
/// via `cargo test … -- --ignored`.
#[tokio::test]
#[ignore = "hosted-API conformance; run by the hosted-api-drift workflow, not make ci"]
async fn remote_client_matches_the_published_api_spec() {
    let server = MockServer::start().await;
    mount_schema(&server).await;

    // Drive every operation. Only `open_table` needs a parseable response; the
    // rest go unmatched (404) but their requests are still recorded — we assert
    // on what the client sends, not on the responses. Searches pass a projection
    // so the required field is present (the projection-optionality question is
    // tracked separately). `optimize`/`gc` short-circuit and send nothing.
    with_connection(server.uri(), |db| {
        let _ = db.create_database();
        let _ = db.create_table("posts", full_index_schema(), full_index_spec());
        let _ = db.list_tables();
        let _ = db.drop_table("posts", false);
        let _ = db.query_sql("SELECT id FROM posts");
        let _ = db.schema("posts");
        let _ = db.apply_schema("posts", &body_patch(), Some(1));
        drive_preview_operations(&db);
        if let Ok(table) = db.open_table("posts") {
            let _ = table.append(&id_batch(vec![1]), None);
            let _ = table.update(col("id").gt(lit(0_i32)), &id_batch(vec![1]));
            let _ = table.delete(col("id").lt(lit(0_i32)));
            let _ = table.bm25_search("id", "x", 1, Bm25SearchOptions::new(), Some(&["_id"]));
            let _ = table.token_match("id", "x", BoolMode::Or, Some(&["_id"]));
            let _ = table.exact_match("id", "x", Some(&["_id"]));
            let _ = table.count("id", "x", BoolMode::Or);
            let _ = table.vector_search("id", &[1.0], 1, None, Some(&["_id"]));
            let _ = table.hybrid_search("id", "x", BoolMode::Or, "id", &[1.0], 1, Some(&["_id"]));
            let _ = table.optimize(&OptimizeOptions::default());
            let _ = table.gc(Duration::from_secs(0));
        }
    })
    .await;

    let spec: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/hosted-openapi.json"))
            .expect("valid hosted API spec fixture");
    let requests = server
        .received_requests()
        .await
        .expect("request recording is enabled");

    // Tier 1: operation-set parity.
    let client_ops = path_segments(requests.iter().map(|r| r.url.path().to_string()));
    let spec_ops = path_segments(spec["paths"].as_object().expect("paths").keys().cloned());
    assert_eq!(
        client_ops, spec_ops,
        "the remote client's operations drifted from the published API spec \
         (a hosted operation was added or removed); reconcile the transport"
    );

    // Tier 2: request-signature conformance, for every request: the path,
    // the method on it, the query keys, and the JSON body.
    let mut errors = Vec::new();
    for req in &requests {
        let query: BTreeSet<String> = req
            .url
            .query_pairs()
            .map(|(key, _)| key.into_owned())
            .collect();
        conform_request(
            &spec,
            req.method.as_str(),
            req.url.path(),
            &query,
            req.headers
                .get("content-type")
                .and_then(|value| value.to_str().ok()),
            &req.body,
            &mut errors,
        );
    }
    assert!(
        errors.is_empty(),
        "the client's requests drifted from the published API spec: the hosted API changed, \
         update the transport (or the service must learn the field):\n  {}",
        errors.join("\n  ")
    );
}

/// The service answers a grouped count with the count first, as DataFusion's
/// unparser writes it; each value must keep its own count.
#[tokio::test]
async fn value_counts_keep_each_value_with_its_count_when_the_count_comes_first() {
    use arrow_array::{Int64Array, StringArray};

    let schema = Schema::new(vec![
        Field::new("n", DataType::Int64, true),
        Field::new("s", DataType::Utf8, true),
    ]);
    let cases: Vec<(&str, Arc<dyn arrow_array::Array>)> = vec![
        ("n", Arc::new(Int64Array::from(vec![10, 20]))),
        ("s", Arc::new(StringArray::from(vec!["a", "b"]))),
    ];
    for (column, values) in cases {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/schema/mydb"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(schema_ipc_bytes(&schema), ARROW_CT),
            )
            .mount(&server)
            .await;
        let answer = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("count(*)", DataType::Int64, false),
                Field::new(column, values.data_type().clone(), true),
            ])),
            vec![Arc::new(Int64Array::from(vec![3, 1])), Arc::clone(&values)],
        )
        .expect("answer");
        Mock::given(method("POST"))
            .and(path("/v1/query_sql/mydb"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(ipc_bytes(&answer), ARROW_CT))
            .expect(1)
            .mount(&server)
            .await;

        let name = column.to_string();
        let counts = with_connection(server.uri(), move |db| {
            db.open_table("posts")
                .expect("open_table")
                .value_counts(&name)
                .expect("value_counts")
        })
        .await;
        assert_eq!(counts.schema().field(0).name(), column);
        assert_eq!(
            counts.column(0).as_ref(),
            values.as_ref(),
            "{column}: values"
        );
        assert_eq!(
            counts.column(1).as_ref(),
            &Int64Array::from(vec![3, 1]) as &dyn arrow_array::Array,
            "{column}: each value keeps its count"
        );
    }
}
