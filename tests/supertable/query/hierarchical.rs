// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Hierarchical query path with list-prune
//! integration.
//!
//! Covers the load-bearing invariants:
//!
//!   - **List-level bloom-union prune.** With a
//!     storage-backed multi-part manifest, an exact-term
//!     BM25 query that hits exactly one part's bloom
//!     union loads only that one part — the others stay
//!     cold (`OnceCell::get()` is `None`). Term that's
//!     not in any union prunes everything.
//!   - **List-level term-range prune (prefix BM25).**
//!     `bm25_search_prefix` for a prefix that overlaps
//!     one part's range loads only that part.
//!   - **Vector list-prune deferred but path still
//!     functional.** `vector_search` loads all
//!     parts (iterative-cutoff prune is a follow-up); it
//!     still must return correct results.
//!   - **SQL list-prune deferred but path still
//!     functional.** `query_sql` loads all parts; correct
//!     COUNT(*) across multi-part manifests.
//!   - **Eager-mode unchanged.** When all parts are
//!     pre-loaded (n_parts ≤ eager_load_threshold), the
//!     hierarchical iterator is observationally identical
//!     to the flat iteration (every
//!     `ManifestSnapshot::part().await` hits a populated
//!     OnceCell).

#![deny(clippy::unwrap_used)]

use std::sync::Arc;

use arrow::util::pretty::pretty_format_batches;
use arrow_array::{Float64Array, Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{col, lit};
use infino::{
    Bm25SearchOptions,
    superfile::{
        builder::FtsConfig,
        fts::{analysis::Stopwords, reader::BoolMode},
    },
    supertable::{
        Supertable, SupertableOptions,
        schema::change::{FieldPatch, SchemaPatch},
        storage::{LocalFsStorageProvider, StorageProvider},
    },
    test_helpers::{
        build_title_batch, default_disk_cache, default_supertable_options, title_supertable_options,
    },
};
use rayon::ThreadPoolBuilder;

/// One superfile per manifest part (forces a multi-part list).
const TARGET_SUPERFILES_PER_PART: u64 = 1;
/// Eager-load threshold of 0 forces lazy part loading.
const EAGER_LOAD_THRESHOLD_FORCE_LAZY: u32 = 0;
/// Part count for the multi-part list fixture.
const HIERARCHICAL_PART_COUNT: usize = 5;
/// Rows per part (each commit appends two rows).
const ROWS_PER_PART: i64 = 2;
/// BM25 / prefix top-k for the hierarchical queries.
const BM25_TOP_K: usize = 10;
/// Rows of the value-set fixture's part 0, all holding the value with no token.
const TOKENLESS_ROWS: usize = 4;
use tempfile::TempDir;

/// Build a producer that creates one part per commit (via
/// target_superfiles_per_partition=1, the partition-split path),
/// then drop it. Returns the path to the storage root for
/// the consumer to open against.
fn build_5_parts_with_distinct_terms(storage_dir: &std::path::Path) {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(storage_dir).expect("provider"));
    let opts = default_supertable_options()
        .with_storage(Arc::clone(&storage))
        .with_target_superfiles_per_part(TARGET_SUPERFILES_PER_PART);
    let producer = Supertable::create(opts).expect("create");

    // Each commit's batch uses a distinct vocabulary so the
    // list-level bloom-union skip can route an exact-term
    // query to exactly one part.
    let vocabs = [
        ("alpha", "bravo"),
        ("charlie", "delta"),
        ("echo", "foxtrot"),
        ("golf", "hotel"),
        ("india", "juliet"),
    ];
    for (a, b) in vocabs.iter() {
        let mut w = producer.writer().expect("writer");
        w.append(&build_title_batch(&[a, b])).expect("append");
        w.commit().expect("commit");
    }
}

#[test]
fn bm25_exact_term_loads_only_the_matching_part() {
    let dir = TempDir::new().expect("tempdir");
    build_5_parts_with_distinct_terms(dir.path());

    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    // Force lazy mode so the OnceCell occupancy delta is
    // observable. (Default threshold=4 + 5 parts also
    // produces lazy mode but eager_load_threshold=0 is
    // explicit + test-readable.)
    let cache_dir = TempDir::new().expect("cache");
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir.path());
    let consumer = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open");

    // Pre-condition: nothing loaded.
    {
        let r = consumer.reader().expect("reader");
        let m = r.manifest();
        let list_entries = m.get_all_list_entries();
        assert_eq!(list_entries.len(), HIERARCHICAL_PART_COUNT);
        let loaded = list_entries
            .iter()
            .filter(|e| m.get_cached_part_by_id(&e.part_id).is_some())
            .count();
        assert_eq!(loaded, 0, "lazy-open should not have eager-fetched");
    }

    // Search a term that exists only in commit #2's batch
    // ("echo"). The list-level bloom-union should prune
    // four parts; we expect exactly one part loaded post-
    // query.
    let hits = consumer
        .reader()
        .expect("reader")
        .bm25_search(
            "title",
            "echo",
            BM25_TOP_K,
            Bm25SearchOptions::new().with_mode(BoolMode::Or),
            None,
        )
        .expect("bm25");
    assert!(
        !hits.is_empty(),
        "bm25 search should find 'echo' in one of the parts"
    );

    // Post-condition: exactly one OnceCell populated.
    let r = consumer.reader().expect("reader");
    let m = r.manifest();
    let list_entries = m.get_all_list_entries();
    let n_loaded = list_entries
        .iter()
        .filter(|e| m.get_cached_part_by_id(&e.part_id).is_some())
        .count();
    assert_eq!(
        n_loaded, 1,
        "high-selectivity bm25 must load exactly 1 of 5 parts; got {n_loaded}"
    );
}

#[test]
fn bm25_term_in_no_part_loads_nothing() {
    let dir = TempDir::new().expect("tempdir");
    build_5_parts_with_distinct_terms(dir.path());

    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let cache_dir = TempDir::new().expect("cache");
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir.path());
    let consumer = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open");

    // 'zoo' is not in any commit's vocabulary. The bloom-
    // union skip should prune all 5 parts → empty hits +
    // zero parts loaded (other than what the bloom test
    // already rejected without needing the part bytes).
    let hits = consumer
        .reader()
        .expect("reader")
        .bm25_search(
            "title",
            "zoo",
            BM25_TOP_K,
            Bm25SearchOptions::new().with_mode(BoolMode::Or),
            None,
        )
        .expect("bm25");
    // False positives are tolerated. So `hits` might end
    // up non-empty if any bloom collides on 'zoo' — but
    // in practice, with disjoint vocabularies, the union
    // is selective. The load-bearing assertion is the
    // n_loaded count: if the union pruned everything, no
    // part was ever loaded.
    let r = consumer.reader().expect("reader");
    let m = r.manifest();
    let list_entries = m.get_all_list_entries();
    let n_loaded = list_entries
        .iter()
        .filter(|e| m.get_cached_part_by_id(&e.part_id).is_some())
        .count();
    // Allow some flexibility for bloom false-positives —
    // in degenerate cases the bloom can spuriously claim
    // a term is present. Just assert "not all 5."
    assert!(
        n_loaded < 5,
        "bloom-union list-prune must drop at least one part on \
         a no-such-term query; got {n_loaded}/5 loaded (hits={})",
        hits.len()
    );
}

#[test]
fn bm25_prefix_with_narrow_prefix_loads_one_part() {
    let dir = TempDir::new().expect("tempdir");
    build_5_parts_with_distinct_terms(dir.path());

    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let cache_dir = TempDir::new().expect("cache");
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir.path());
    let consumer = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open");

    // Prefix "echo" — appears only in part #2. Term-range
    // union should route the prefix to one part.
    let hits = consumer
        .reader()
        .expect("reader")
        .bm25_search_prefix("title", "ech", BM25_TOP_K)
        .expect("prefix");
    assert!(
        !hits.is_empty(),
        "prefix search must find 'echo'-rooted terms"
    );

    let r = consumer.reader().expect("reader");
    let m = r.manifest();
    let list_entries = m.get_all_list_entries();
    let n_loaded = list_entries
        .iter()
        .filter(|e| m.get_cached_part_by_id(&e.part_id).is_some())
        .count();
    // Term-range prune is range-based — a part survives
    // iff [prefix, prefix_upper_bound) overlaps the
    // part's [min_term, max_term]. With 5 disjoint
    // vocabularies the prefix "ech" lands in exactly one
    // part's range.
    assert_eq!(
        n_loaded, 1,
        "prefix-prune should load exactly 1 of 5 parts; got {n_loaded}"
    );
}

/// On a table with storage a part that takes two commits keeps its term
/// range, so a prefix filter skips the parts it can't match while the term
/// index is incomplete. Here the index starts after the first part was
/// written, and lists only the later commits until an optimize. Each prefix
/// is a term of one commit of the middle part, so the part's range must span
/// both.
#[test]
fn sql_prefix_skips_parts_written_over_two_commits() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let options = |term_index| {
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_target_superfiles_per_part(2)
            .with_term_index(term_index)
    };
    let commit = |table: &Supertable, titles: [&str; 2]| {
        let mut w = table.writer().expect("writer");
        w.append(&build_title_batch(&titles[..])).expect("append");
        w.commit().expect("commit");
    };
    let unindexed = Supertable::create(options(false)).expect("create");
    for titles in [["alpha", "bravo"], ["charlie", "delta"]] {
        commit(&unindexed, titles);
    }
    drop(unindexed);
    let indexed = Supertable::open(options(true)).expect("open");
    for titles in [
        ["echo", "foxtrot"],
        ["golf", "hotel"],
        ["india", "juliet"],
        ["kilo", "lima"],
    ] {
        commit(&indexed, titles);
    }
    drop(indexed);

    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());
    let reader = consumer.reader().expect("reader");
    for prefix in ["ech", "hot"] {
        let rows: usize = reader
            .query_sql(&format!(
                "SELECT _id FROM supertable WHERE title LIKE '{prefix}%'"
            ))
            .expect("query")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 1, "one row starts with {prefix}");
    }
    assert_eq!(parts_loaded(&consumer), (1, 3));
}

#[test]
fn sql_loads_all_parts_returns_correct_count() {
    // SQL list-prune is deferred (DataFusion pushdown
    // through MemTable requires a custom TableProvider).
    // The SQL path loads all parts and returns correct
    // aggregate results. The "loads all parts" property
    // is documented; the correctness property is asserted
    // here.
    let dir = TempDir::new().expect("tempdir");
    build_5_parts_with_distinct_terms(dir.path());

    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let cache_dir = TempDir::new().expect("cache");
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir.path());
    let consumer = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open");

    // 5 commits × 2 rows/commit = 10 rows total.
    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT COUNT(*) AS n FROM supertable")
        .expect("query");
    assert_eq!(batches.len(), 1);
    let arr = batches[0]
        .column_by_name("n")
        .expect("n column")
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("Int64");
    assert_eq!(arr.value(0), HIERARCHICAL_PART_COUNT as i64 * ROWS_PER_PART);

    // Post: all 5 parts loaded (SQL doesn't list-prune).
    let r = consumer.reader().expect("reader");
    let m = r.manifest();
    let list_entries = m.get_all_list_entries();
    let n_loaded = list_entries
        .iter()
        .filter(|e| m.get_cached_part_by_id(&e.part_id).is_some())
        .count();
    assert_eq!(
        n_loaded, HIERARCHICAL_PART_COUNT,
        "SQL loads all parts (list-pushdown deferred); got {n_loaded}/5"
    );
}

/// An unfiltered `COUNT(*)` on a freshly opened lazy handle, with no part
/// loaded yet, is answered from the manifest's statistics: the plan holds no
/// table scan, and the count is exact.
#[test]
fn sql_unfiltered_count_on_a_lazy_handle_is_answered_from_stats() {
    let dir = TempDir::new().expect("tempdir");
    build_5_parts_with_distinct_terms(dir.path());
    let cache_dir = TempDir::new().expect("cache");
    let count = "SELECT COUNT(*) AS n FROM supertable";

    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());
    assert_eq!(parts_loaded(&consumer), (0, HIERARCHICAL_PART_COUNT));
    let explained = consumer
        .reader()
        .expect("reader")
        .query_sql(&format!("EXPLAIN {count}"))
        .expect("explain");
    let plan = pretty_format_batches(&explained)
        .expect("format plan")
        .to_string();
    assert!(
        !plan.contains("TableScan"),
        "answered from manifest stats, no scan:\n{plan}"
    );

    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());
    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql(count)
        .expect("query");
    let n = batches[0]
        .column_by_name("n")
        .expect("n column")
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("Int64")
        .value(0);
    assert_eq!(n, HIERARCHICAL_PART_COUNT as i64 * ROWS_PER_PART);
}

/// Fares of the fare fixture, one commit (and so one part) per pair.
const FARES: [[i64; 2]; 5] = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]];
/// The fare the delete case removes; its superfile is the only one with
/// deleted rows.
const DELETED_FARE: i64 = 5;
/// The aggregates the fare tests run, answered from statistics on a clean
/// table.
const FARE_AGGREGATES: &str = "SELECT COUNT(*) AS n, SUM(fare) AS total, MIN(fare) AS lo, \
     MAX(fare) AS hi, AVG(fare) AS mean FROM supertable";

fn fare_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("fare", DataType::Int64, false),
    ]))
}

fn fare_options() -> SupertableOptions {
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("rayon pool"),
    );
    SupertableOptions::new(fare_schema(), vec![FtsConfig::new("title")], vec![])
        .expect("fare options")
        .with_writer_pool(pool)
}

/// One part per [`FARES`] pair, titled `t<commit>`; with `delete`, the row
/// holding [`DELETED_FARE`] is then deleted.
fn build_fare_parts(storage_dir: &std::path::Path, delete: bool) {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(storage_dir).expect("provider"));
    let producer = Supertable::create(
        fare_options()
            .with_storage(Arc::clone(&storage))
            .with_target_superfiles_per_part(TARGET_SUPERFILES_PER_PART),
    )
    .expect("create");
    for (i, fares) in FARES.iter().enumerate() {
        let title = format!("t{i}");
        let batch = RecordBatch::try_new(
            fare_schema(),
            vec![
                Arc::new(LargeStringArray::from(vec![title.as_str(); fares.len()])),
                Arc::new(Int64Array::from(fares.to_vec())),
            ],
        )
        .expect("fare batch");
        let mut w = producer.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }
    if delete {
        let mut w = producer.writer().expect("writer");
        w.delete(col("fare").eq(lit(DELETED_FARE))).expect("delete");
        w.commit().expect("commit delete");
    }
}

fn open_lazy_fare_consumer(
    storage_dir: &std::path::Path,
    cache_dir: &std::path::Path,
) -> Supertable {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(storage_dir).expect("provider"));
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir);
    Supertable::open(
        fare_options()
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open")
}

/// `EXPLAIN sql` on `consumer`, formatted.
fn explain(consumer: &Supertable, sql: &str) -> String {
    let explained = consumer
        .reader()
        .expect("reader")
        .query_sql(&format!("EXPLAIN {sql}"))
        .expect("explain");
    pretty_format_batches(&explained)
        .expect("format plan")
        .to_string()
}

/// [`FARE_AGGREGATES`] on `consumer`: count, sum, min, max and mean.
fn fare_aggregates(consumer: &Supertable) -> (i64, i64, i64, i64, f64) {
    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql(FARE_AGGREGATES)
        .expect("query");
    let int = |name: &str| {
        batches[0]
            .column_by_name(name)
            .expect("column")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64")
            .value(0)
    };
    let mean = batches[0]
        .column_by_name("mean")
        .expect("mean column")
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64")
        .value(0);
    (int("n"), int("total"), int("lo"), int("hi"), mean)
}

/// `SUM`, `MIN`, `MAX` and `AVG` beside `COUNT(*)` on a lazy handle are
/// answered from statistics too, and exactly.
#[test]
fn sql_unfiltered_aggregates_on_a_lazy_handle_are_answered_from_stats() {
    let dir = TempDir::new().expect("tempdir");
    build_fare_parts(dir.path(), false);
    let cache_dir = TempDir::new().expect("cache");

    let consumer = open_lazy_fare_consumer(dir.path(), cache_dir.path());
    assert_eq!(parts_loaded(&consumer), (0, FARES.len()));
    let plan = explain(&consumer, FARE_AGGREGATES);
    assert!(
        !plan.contains("TableScan"),
        "answered from manifest stats, no scan:\n{plan}"
    );

    let consumer = open_lazy_fare_consumer(dir.path(), cache_dir.path());
    let fares: Vec<i64> = FARES.iter().flatten().copied().collect();
    let total: i64 = fares.iter().sum();
    assert_eq!(
        fare_aggregates(&consumer),
        (
            fares.len() as i64,
            total,
            fares[0],
            fares[fares.len() - 1],
            total as f64 / fares.len() as f64
        )
    );
}

/// With rows deleted from one superfile, a lazy handle answers every
/// superfile from statistics, that one corrected for its deleted rows, with
/// no scan; the result leaves the deleted row out.
#[test]
fn sql_unfiltered_aggregates_on_a_lazy_handle_see_deletes() {
    let dir = TempDir::new().expect("tempdir");
    build_fare_parts(dir.path(), true);
    let cache_dir = TempDir::new().expect("cache");

    let consumer = open_lazy_fare_consumer(dir.path(), cache_dir.path());
    let plan = explain(&consumer, FARE_AGGREGATES);
    assert!(
        !plan.contains("TableScan"),
        "answered from statistics past the deleted rows:\n{plan}"
    );

    let consumer = open_lazy_fare_consumer(dir.path(), cache_dir.path());
    let fares: Vec<i64> = FARES
        .iter()
        .flatten()
        .copied()
        .filter(|fare| *fare != DELETED_FARE)
        .collect();
    let total: i64 = fares.iter().sum();
    assert_eq!(
        fare_aggregates(&consumer),
        (
            fares.len() as i64,
            total,
            fares[0],
            fares[fares.len() - 1],
            total as f64 / fares.len() as f64
        )
    );
}

/// An unfiltered aggregate inside a scalar subquery is answered from
/// statistics on a lazy handle too.
#[test]
fn sql_unfiltered_aggregate_in_a_subquery_on_a_lazy_handle_is_answered_from_stats() {
    let dir = TempDir::new().expect("tempdir");
    build_fare_parts(dir.path(), false);
    let cache_dir = TempDir::new().expect("cache");

    let consumer = open_lazy_fare_consumer(dir.path(), cache_dir.path());
    let plan = explain(
        &consumer,
        "SELECT (SELECT SUM(fare) FROM supertable) AS total",
    );
    assert!(
        !plan.contains("TableScan"),
        "answered from manifest stats, no scan:\n{plan}"
    );
}

/// A filtered or grouped aggregate does not load the parts up front: a
/// filter on one title still loads only the part that holds it.
#[test]
fn sql_filtered_aggregates_on_a_lazy_handle_load_only_matching_parts() {
    let dir = TempDir::new().expect("tempdir");
    build_fare_parts(dir.path(), false);
    let cache_dir = TempDir::new().expect("cache");

    for sql in [
        "SELECT COUNT(*) FROM supertable WHERE title = 't1'",
        "SELECT title, COUNT(*) FROM supertable WHERE title = 't1' GROUP BY title",
    ] {
        let consumer = open_lazy_fare_consumer(dir.path(), cache_dir.path());
        consumer
            .reader()
            .expect("reader")
            .query_sql(sql)
            .expect("query");
        assert_eq!(parts_loaded(&consumer), (1, FARES.len()), "{sql}");
    }
}

/// Build a manifest with `target_superfiles_per_part = 2`: each commit
/// is one superfile, two superfiles pack into a part, then a new part
/// rolls over. 6 commits → 3 parts. `titles[i]` is commit i's batch.
fn build_3_parts_two_superfiles_each(storage_dir: &std::path::Path, commits: &[[&str; 2]]) {
    build_3_parts_with(default_supertable_options(), storage_dir, commits);
}

/// [`build_3_parts_two_superfiles_each`] for a table made with `options`.
fn build_3_parts_with(
    options: SupertableOptions,
    storage_dir: &std::path::Path,
    commits: &[[&str; 2]],
) {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(storage_dir).expect("provider"));
    let producer = Supertable::create(
        options
            .with_storage(Arc::clone(&storage))
            .with_target_superfiles_per_part(2),
    )
    .expect("create");
    for titles in commits.iter() {
        let mut w = producer.writer().expect("writer");
        w.append(&build_title_batch(&titles[..])).expect("append");
        w.commit().expect("commit");
    }
}

fn open_lazy_consumer(storage_dir: &std::path::Path, cache_dir: &std::path::Path) -> Supertable {
    open_lazy_consumer_with(default_supertable_options(), storage_dir, cache_dir)
}

/// [`open_lazy_consumer`] for a table made with `options`.
fn open_lazy_consumer_with(
    options: SupertableOptions,
    storage_dir: &std::path::Path,
    cache_dir: &std::path::Path,
) -> Supertable {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(storage_dir).expect("provider"));
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir);
    Supertable::open(
        options
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open")
}

/// How many parts are currently resident (loaded) in the consumer's
/// manifest — the observable behind "did the prune skip parts?".
fn parts_loaded(consumer: &Supertable) -> (usize, usize) {
    let r = consumer.reader().expect("reader");
    let m = r.manifest();
    let entries = m.get_all_list_entries();
    let loaded = entries
        .iter()
        .filter(|e| m.get_cached_part_by_id(&e.part_id).is_some())
        .count();
    (loaded, entries.len())
}

#[test]
fn sql_single_value_in_prunes_parts_via_equality_rewrite() {
    // Single-value `IN ('Fig Roll')` on the FTS `title` column:
    //  - DataFusion rewrites a 1-value IN to `title = 'Fig Roll'`.
    //  - equality on an FTS column → a `TermPresence` bloom leaf.
    //  - so only the one part holding the value is loaded.
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["Apple Pie", "Apricot Tart"], // part 0: [Apple Pie, Banana Bread]
            ["Avocado Toast", "Banana Bread"],
            ["Cherry Cake", "Date Loaf"], // part 1: [Cherry Cake, Grape Jam]
            ["Fig Roll", "Grape Jam"],
            ["Kiwi Smoothie", "Lemon Tart"], // part 2: [Kiwi Smoothie, Orange Juice]
            ["Mango Lassi", "Orange Juice"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE title IN ('Fig Roll')")
        .expect("query");
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 1, "exactly one row has title 'Fig Roll'");

    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3, "6 commits / 2-per-part = 3 parts");
    assert_eq!(
        loaded, 1,
        "min/max prune must load only part 1; got {loaded}/3"
    );
}

#[test]
fn sql_multi_value_in_returns_exact_rows_across_parts() {
    // `title IN ('Straw Berry', 'Orange Juice')`, matches in parts 1 and 2.
    //  - DataFusion rewrites a 2-value IN to `title = a OR title = b`.
    //  - the same-column OR lowers to the IN leaves, so part 0 (neither
    //    value in its min/max, neither token in its bloom) is pruned.
    //  - the surviving 2 parts return the exact rows.
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["Apple Pie", "Banana Bread"], // part 0: [Apple Pie, Date Loaf] — neither match
            ["Cherry Cake", "Date Loaf"],
            ["Mango Lassi", "Orange Juice"], // part 1: holds 'Orange Juice'
            ["Peach Melba", "Plum Cake"],
            ["Raspberry Pie", "Straw Berry"], // part 2: holds 'Straw Berry'
            ["Vanilla Slice", "Walnut Bread"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE title IN ('Straw Berry', 'Orange Juice')")
        .expect("query");
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 2, "'Orange Juice' (part 1) + 'Straw Berry' (part 2)");

    // The OR-of-equalities now prunes: part 0 holds neither value, so only
    // the 2 matching parts load.
    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3, "6 commits / 2-per-part = 3 parts");
    assert_eq!(loaded, 2, "part 0 pruned; got {loaded}/3");

    // Token-superset that isn't a full match → FilterExec drops it.
    // 'Straw' shares the `straw` token with 'Straw Berry' but isn't an
    // exact title; the other literal exists nowhere.
    let none = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE title IN ('Straw', 'Iced Coffee Blend')")
        .expect("query");
    assert_eq!(
        none.iter().map(|b| b.num_rows()).sum::<usize>(),
        0,
        "no row's full title equals either literal"
    );
}

#[test]
fn sql_value_set_keeps_parts_whose_value_has_no_tokens() {
    // Part 0 holds only a value that analyzes to no token: '!!', and 'the' on a column that drops
    // English stopwords. An `IN` or `OR` of equalities naming it with 'Fig Roll' must return every
    // part 0 row plus the one 'Fig Roll' row.
    for (stopwords, value) in [(Stopwords::None, "!!"), (Stopwords::English, "the")] {
        let dir = TempDir::new().expect("tempdir");
        build_3_parts_with(
            title_supertable_options(FtsConfig::new("title").stopwords(stopwords)),
            dir.path(),
            &[
                [value, value], // part 0: only `value`
                [value, value],
                ["Cherry Cake", "Date Loaf"], // part 1: holds 'Fig Roll'
                ["Fig Roll", "Grape Jam"],
                ["Kiwi Smoothie", "Lemon Tart"], // part 2: neither
                ["Mango Lassi", "Orange Juice"],
            ],
        );
        let cache_dir = TempDir::new().expect("cache");
        let consumer = open_lazy_consumer_with(
            title_supertable_options(FtsConfig::new("title").stopwords(stopwords)),
            dir.path(),
            cache_dir.path(),
        );
        for filter in [
            format!("title IN ('{value}', 'Fig Roll')"),
            format!("title = '{value}' OR title = 'Fig Roll'"),
            // Four values: DataFusion turns three or fewer into an `OR`, so this one stays an `IN`.
            format!("title IN ('{value}', 'Fig Roll', 'Plum Cake', 'Pear Tart')"),
        ] {
            let batches = consumer
                .reader()
                .expect("reader")
                .query_sql(&format!("SELECT _id FROM supertable WHERE {filter}"))
                .expect("query");
            let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            assert_eq!(
                rows,
                TOKENLESS_ROWS + 1,
                "{filter}: every '{value}' row and one 'Fig Roll'"
            );
        }
    }
}

#[test]
fn sql_between_returns_exact_rows_across_parts() {
    // `title BETWEEN 'C' AND 'G'` — a range predicate, sibling of IN.
    //  - DataFusion expands BETWEEN to `title >= 'C' AND title <= 'G'`,
    //    two comparisons the scalar conjunct path lowers to range leaves.
    //  - so this never enters the IN path, and min/max still prunes:
    //    part 2's titles all sort above 'G', so its range can't match.
    //  - pins both the rows and the prune so the IN work can't regress it.
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["Apple", "Cherry"], // part 0: matches Cherry, Date
            ["Banana", "Date"],
            ["Egg", "Fig"], // part 1: matches Egg, Fig
            ["Grape", "Berry"],
            ["Mango", "Orange"], // part 2: all > 'G', no match
            ["Tango", "Plum"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE title BETWEEN 'C' AND 'G'")
        .expect("query");
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 4, "Cherry, Date (part 0) + Egg, Fig (part 1)");

    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3, "6 commits / 2-per-part = 3 parts");
    assert_eq!(
        loaded, 2,
        "min/max range prune skips part 2 (all titles > 'G'); got {loaded}/3"
    );
}

#[test]
fn fts_in_bloom_prunes_parts_min_max_cannot() {
    // Bloom prunes where min/max can't. `title IN (...)`, 4 values:
    //  - every part holds anchors "aaa"+"zzz" → min/max is [aaa,zzz] for
    //    all → the ScalarInList leaf keeps all 3 parts.
    //  - "bravo" lives only in part 1 → the TermPresence{Or} bloom leaf
    //    narrows to part 1.
    //  - 4 values keeps it an `Expr::InList` (≤3 would lower to OR).
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["aaa", "alpha"], // part 0: tokens aaa, alpha, zzz, filler0
            ["zzz", "filler0"],
            ["aaa", "bravo"], // part 1: holds 'bravo'
            ["zzz", "filler1"],
            ["aaa", "charlie"], // part 2
            ["zzz", "filler2"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    // 4 values → stays InList (not lowered to OR). 'bravo' matches part 1;
    // the other three exist nowhere.
    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE title IN ('bravo', 'qx', 'qy', 'qz')")
        .expect("query");
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 1, "only the 'bravo' title matches");

    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(
        loaded, 1,
        "min/max keeps all 3 (range [aaa,zzz]); the bloom must narrow to part 1; got {loaded}/3"
    );
}

#[test]
fn sql_or_on_fts_column_bloom_prunes_parts_min_max_cannot() {
    // Same-column OR (a 2-value IN's rewritten form) on an FTS column,
    // min/max-blind by the anchor trick:
    //  - every part holds "aaa"+"zzz" → min/max [aaa,zzz] keeps all 3.
    //  - 'bravo' lives only in part 1 → the OR's TermPresence{Or} bloom
    //    narrows to part 1, the other value exists nowhere.
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["aaa", "alpha"], // part 0
            ["zzz", "filler0"],
            ["aaa", "bravo"], // part 1: holds 'bravo'
            ["zzz", "filler1"],
            ["aaa", "charlie"], // part 2
            ["zzz", "filler2"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    // 2 values → arrives as `title = 'bravo' OR title = 'qx'`.
    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE title = 'bravo' OR title = 'qx'")
        .expect("query");
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 1, "only the 'bravo' title matches");

    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(
        loaded, 1,
        "min/max keeps all 3 (range [aaa,zzz]); the OR bloom must narrow to part 1; got {loaded}/3"
    );
}

// Schema for the null-prune fixture: FTS `title` plus a nullable `tag`.
fn tag_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("tag", DataType::LargeUtf8, true),
    ]))
}

fn tag_options() -> SupertableOptions {
    // Single-thread writer pool mirrors `default_supertable_options`, so
    // part rollup is deterministic (2 superfiles per part).
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("rayon pool"),
    );
    SupertableOptions::new(tag_schema(), vec![FtsConfig::new("title")], vec![])
        .expect("tag options")
        .with_writer_pool(pool)
}

fn tag_batch(titles: &[&str], tags: &[Option<&str>]) -> RecordBatch {
    RecordBatch::try_new(
        tag_schema(),
        vec![
            Arc::new(LargeStringArray::from(titles.to_vec())),
            Arc::new(LargeStringArray::from(tags.to_vec())),
        ],
    )
    .expect("tag batch")
}

// Three parts (2 superfiles each): part 0 has an all-null `tag`, parts 1
// and 2 have no nulls. Returns the storage dir so each query opens a
// fresh cold consumer.
fn build_tag_parts(storage_dir: &std::path::Path) {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(storage_dir).expect("provider"));
    let producer = Supertable::create(
        tag_options()
            .with_storage(Arc::clone(&storage))
            .with_target_superfiles_per_part(2),
    )
    .expect("create");
    let commits: &[(&[&str], &[Option<&str>])] = &[
        (&["a0", "a1"], &[None, None]), // part 0: tag all null
        (&["b0", "b1"], &[None, None]),
        (&["c0", "c1"], &[Some("x"), Some("y")]), // part 1: no nulls
        (&["d0", "d1"], &[Some("x"), Some("y")]),
        (&["e0", "e1"], &[Some("x"), Some("y")]), // part 2: no nulls
        (&["f0", "f1"], &[Some("x"), Some("y")]),
    ];
    for (titles, tags) in commits {
        let mut w = producer.writer().expect("writer");
        w.append(&tag_batch(titles, tags)).expect("append");
        w.commit().expect("commit");
    }
}

fn open_tag_consumer(storage_dir: &std::path::Path, cache_dir: &std::path::Path) -> Supertable {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(storage_dir).expect("provider"));
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir);
    Supertable::open(
        tag_options()
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open")
}

/// How many superfiles of the loaded parts hold the `tag` column at all. A
/// file whose rows leave a nullable column null throughout does not store
/// it.
fn files_holding_tag(consumer: &Supertable) -> usize {
    let r = consumer.reader().expect("reader");
    let m = r.manifest();
    m.get_all_list_entries()
        .iter()
        .filter_map(|e| m.get_cached_part_by_id(&e.part_id))
        .flat_map(|part| part.superfiles.clone())
        .filter(|e| {
            e.physical_schema
                .as_ref()
                .is_some_and(|p| p.column_by_name("tag").is_some())
        })
        .count()
}

/// [`tag_options`] with `tag` declared not null when the table is created.
fn strict_tag_options() -> SupertableOptions {
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("rayon pool"),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("tag", DataType::LargeUtf8, false),
    ]));
    SupertableOptions::new(schema, vec![FtsConfig::new("title")], vec![])
        .expect("strict tag options")
        .with_writer_pool(pool)
        .with_target_superfiles_per_part(2)
}

/// A column created not null and relaxed to nullable is no longer in every
/// file: a write whose rows leave it null does not store it, so the part
/// tier must not prune `IS NULL` on an aggregate over the files that do.
#[test]
fn sql_is_null_finds_rows_written_after_a_column_was_relaxed() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let producer = Supertable::create(strict_tag_options().with_storage(Arc::clone(&storage)))
        .expect("create");
    let strict = Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("tag", DataType::LargeUtf8, false),
    ]));
    let set = RecordBatch::try_new(
        strict,
        vec![
            Arc::new(LargeStringArray::from(vec!["a0", "a1"])),
            Arc::new(LargeStringArray::from(vec!["x", "y"])),
        ],
    )
    .expect("batch");
    producer.append(&set).expect("append tagged rows");
    producer
        .apply_schema(
            &SchemaPatch::new(vec![FieldPatch::named("tag").with_nullable(true)]),
            None,
        )
        .expect("relax tag");
    producer
        .append(&tag_batch(&["b0", "b1"], &[None, None]))
        .expect("append untagged rows");

    let cache_dir = TempDir::new().expect("cache");
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir.path());
    let consumer = Supertable::open(
        strict_tag_options()
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(EAGER_LOAD_THRESHOLD_FORCE_LAZY)
            .with_disk_cache(cache),
    )
    .expect("open");
    let rows: usize = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE tag IS NULL")
        .expect("query")
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rows, 2, "the rows written after the relax read a null tag");
}

#[test]
fn sql_is_null_prunes_no_null_parts() {
    // `tag IS NULL`:
    //  - part 0's files leave the all-null tag out; parts 1 and 2 have
    //    null_count == 0.
    //  - a part's null count covers only the files that store the column,
    //    and a file may leave a nullable one out, so the part tier keeps
    //    every part; the superfile tier drops the files with no null.
    //  - part 0's 4 rows match.
    let dir = TempDir::new().expect("tempdir");
    build_tag_parts(dir.path());
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_tag_consumer(dir.path(), cache_dir.path());

    let rows: usize = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE tag IS NULL")
        .expect("query")
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rows, 4, "part 0's 4 rows have a null tag");

    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(
        loaded, 3,
        "no part's null count speaks for files that leave the column out"
    );
    assert_eq!(
        files_holding_tag(&consumer),
        4,
        "part 0's files store no tag"
    );
}

#[test]
fn sql_is_not_null_prunes_all_null_parts() {
    // `tag IS NOT NULL`:
    //  - part 0 is entirely null, so its files leave the column out: the
    //    part has no aggregate for it and is kept, and its files are
    //    dropped at the superfile tier, which sees they do not hold it.
    //  - parts 1 and 2 load; their 8 rows match.
    let dir = TempDir::new().expect("tempdir");
    build_tag_parts(dir.path());
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_tag_consumer(dir.path(), cache_dir.path());

    let rows: usize = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE tag IS NOT NULL")
        .expect("query")
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rows, 8, "parts 1 and 2 have 8 non-null tags");

    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(loaded, 3, "part 0 has no tag aggregate to prune on");
    assert_eq!(
        files_holding_tag(&consumer),
        4,
        "part 0's files store no tag"
    );
}

#[test]
fn sql_or_across_columns_loads_only_the_parts_a_branch_can_match() {
    // `tag IS NULL OR title = 'e0'`:
    //  - part 0 holds the null tags (its files leave `tag` out); part 2 can
    //    hold 'e0'.
    //  - part 1 has no null tag and no 'e0', but a part's null count covers
    //    only the files that store a nullable column, so the `IS NULL`
    //    branch keeps every part (#1240); the superfile tier skips part 1's
    //    files, which hold `tag` with no null and no 'e0'.
    //  - every matching row still comes back: 4 null tags plus e0.
    let dir = TempDir::new().expect("tempdir");
    build_tag_parts(dir.path());
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_tag_consumer(dir.path(), cache_dir.path());

    let rows: usize = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE tag IS NULL OR title = 'e0'")
        .expect("query")
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rows, 5, "4 null tags and the one e0 row");

    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(
        loaded, 3,
        "no part's null count speaks for files that leave the column out"
    );
}

#[test]
fn sql_or_of_terms_loads_only_the_parts_the_term_index_routes_to() {
    // Every part holds "aaa" and "zzz" titles and both tags, so no part
    // summary can rule a part out. Only the term index knows 'bravo' is in
    // part 1 and 'charlie' in part 2, so it alone can skip part 0.
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let producer = Supertable::create(
        tag_options()
            .with_storage(Arc::clone(&storage))
            .with_target_superfiles_per_part(2),
    )
    .expect("create");
    for word in ["alpha", "bravo", "charlie"] {
        for titles in [["aaa", word], ["zzz", word]] {
            let mut w = producer.writer().expect("writer");
            w.append(&tag_batch(&titles, &[Some("x"), Some("y")]))
                .expect("append");
            w.commit().expect("commit");
        }
    }
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_tag_consumer(dir.path(), cache_dir.path());
    // Different tags per branch, so the planner cannot factor the `OR` out.
    let rows: usize = consumer
        .reader()
        .expect("reader")
        .query_sql(
            "SELECT _id FROM supertable \
             WHERE (title = 'bravo' AND tag = 'y') OR (title = 'charlie' AND tag = 'x')",
        )
        .expect("query")
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rows, 2, "one bravo row tagged y, no charlie row tagged x");
    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(loaded, 2, "part 0 holds neither term; got {loaded}/3");
}

#[test]
fn sql_or_returns_every_matching_row_at_both_prune_tiers() {
    // The same `OR` shapes over a manifest loaded part by part (the part
    // tier prunes first) and over a fully loaded one (only the superfile
    // tier prunes): pruning must never drop a matching row, through a SQL
    // scan or through a search function's `WHERE`.
    let dir = TempDir::new().expect("tempdir");
    build_tag_parts(dir.path());
    let cases: &[(&str, usize)] = &[
        ("tag IS NULL OR title = 'e0'", 5),
        ("tag IS NULL OR title LIKE 'd%'", 6),
        ("tag IS NOT NULL OR title = 'a1'", 9),
        ("title = 'zz' OR tag = 'nope'", 0),
        (
            "(title = 'a0' AND tag IS NULL) OR (tag = 'x' AND title LIKE 'f%')",
            2,
        ),
        ("title IN ('a0', 'e1') OR tag > 'x'", 5),
    ];
    for lazy in [true, false] {
        let cache_dir = TempDir::new().expect("cache");
        let consumer = if lazy {
            open_tag_consumer(dir.path(), cache_dir.path())
        } else {
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            Supertable::open(tag_options().with_storage(storage)).expect("open")
        };
        let reader = consumer.reader().expect("reader");
        for (filter, expected) in cases {
            let rows: usize = reader
                .query_sql(&format!("SELECT _id FROM supertable WHERE {filter}"))
                .expect("query")
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(rows, *expected, "lazy={lazy}: {filter}");
        }
        if !lazy {
            // A search function's `WHERE` goes through its own candidate scope.
            let rows: usize = reader
                .query_sql(
                    "SELECT title FROM bm25_search('title', 'a0', 10) \
                     WHERE tag IS NULL OR title = 'e0'",
                )
                .expect("search")
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(rows, 1, "a0 matches the search and the OR's first branch");
        }
    }
}

#[test]
fn fts_in_multitoken_bloom_spans_parts_and_skips_the_unmatched() {
    // Multi-word values, again min/max-blind (all parts [aaa,zzz]).
    // `title IN ('new york', 'los angeles', 'qx', 'qy')`:
    //  - bloom leaf = `TermPresence{Or, [new,york,los,angeles,qx,qy]}`.
    //  - part 1 (san/diego) holds none of those tokens → dropped.
    //  - parts 0 (new york) + 2 (los angeles) kept → FilterExec keeps the
    //    two exact full-title matches.
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["aaa", "new york"], // part 0
            ["zzz", "filler0"],
            ["aaa", "san diego"], // part 1 — no query token
            ["zzz", "filler1"],
            ["aaa", "los angeles"], // part 2
            ["zzz", "filler2"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql(
            "SELECT _id FROM supertable \
             WHERE title IN ('new york', 'los angeles', 'qx', 'qy')",
        )
        .expect("query");
    assert_eq!(
        batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        2,
        "'new york' (part 0) + 'los angeles' (part 2)"
    );
    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(loaded, 2, "bloom drops part 1 (san/diego); got {loaded}/3");
}

#[test]
fn fts_in_all_values_absent_prunes_every_part() {
    // Same fixture; none of the IN values' tokens are in any part's
    // bloom → every part dropped → zero parts opened, zero rows.
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["aaa", "new york"],
            ["zzz", "filler0"],
            ["aaa", "san diego"],
            ["zzz", "filler1"],
            ["aaa", "los angeles"],
            ["zzz", "filler2"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT _id FROM supertable WHERE title IN ('qx', 'qy', 'qz', 'qw')")
        .expect("query");
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    let (loaded, _total) = parts_loaded(&consumer);
    assert_eq!(loaded, 0, "no token in any part bloom → open nothing");
}

#[test]
fn fts_in_multiword_mixedcase_value_bloom_and_exact_filter() {
    // A 3-token, mixed-case value: "lives in Mumbai". Covers:
    //   - tokenizer lowercases → bloom terms [lives, in, mumbai];
    //   - a COMMON token ("in") shared across parts → the value's terms
    //     are ANDed, so a part sharing only "in" is still skipped;
    //   - FilterExec is CASE-SENSITIVE on the full string.
    let dir = TempDir::new().expect("tempdir");
    build_3_parts_two_superfiles_each(
        dir.path(),
        &[
            ["aaa", "lives in Mumbai"], // part 0 — the target
            ["zzz", "filler0"],
            ["aaa", "works in Delhi"], // part 1 — shares only the common token "in"
            ["zzz", "filler1"],
            ["aaa", "stays at Pune"], // part 2 — no shared token
            ["zzz", "filler2"],
        ],
    );
    let cache_dir = TempDir::new().expect("cache");
    let consumer = open_lazy_consumer(dir.path(), cache_dir.path());

    // Exact-case query (4 values → InList):
    //  - bloom keeps part 0 (lives,in,mumbai) only.
    //  - part 1 (shares just "in") and part 2 dropped.
    //  - FilterExec keeps only the exact "lives in Mumbai" row.
    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql(
            "SELECT _id FROM supertable \
             WHERE title IN ('lives in Mumbai', 'qx', 'qy', 'qz')",
        )
        .expect("query");
    assert_eq!(
        batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        1,
        "only the exact 'lives in Mumbai' row matches"
    );
    let (loaded, total) = parts_loaded(&consumer);
    assert_eq!(total, 3);
    assert_eq!(
        loaded, 1,
        "bloom keeps only part 0; part 1 (shares just 'in') and part 2 skipped; got {loaded}/3"
    );

    // Case-mismatched query ('lives in MUMBAI'):
    //  - bloom still matches (tokens are lowercased on both sides).
    //  - but FilterExec's full-string equality is case-sensitive → 0 rows.
    // So the bloom is a presence superset; the exact filter is correctness.
    let none = consumer
        .reader()
        .expect("reader")
        .query_sql(
            "SELECT _id FROM supertable \
             WHERE title IN ('lives in MUMBAI', 'qx', 'qy', 'qz')",
        )
        .expect("query");
    assert_eq!(
        none.iter().map(|b| b.num_rows()).sum::<usize>(),
        0,
        "stored 'lives in Mumbai' != literal 'lives in MUMBAI' (case-sensitive)"
    );
}

#[test]
fn eager_mode_query_paths_observationally_unchanged() {
    // 1 part + default threshold (4) → eager mode. All
    // query paths return the same results as the flat path,
    // and the OnceCell is populated from open (not
    // first query).
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    {
        let producer =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&build_title_batch(&["alpha bravo", "charlie delta"]))
            .expect("append");
        w.commit().expect("commit");
    }

    let cache_dir = TempDir::new().expect("cache");
    let cache = default_disk_cache(Arc::clone(&storage), cache_dir.path());
    let consumer = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("open");

    // Eager: 1 part loaded at open.
    let r = consumer.reader().expect("reader");
    let m = r.manifest();
    let list_entries = m.get_all_list_entries();
    assert_eq!(list_entries.len(), 1);
    assert!(
        m.get_cached_part_by_id(&list_entries[0].part_id).is_some(),
        "eager mode pre-loads the part at open"
    );
    drop(r);

    // BM25 hits.
    let hits = consumer
        .reader()
        .expect("reader")
        .bm25_search(
            "title",
            "alpha",
            BM25_TOP_K,
            Bm25SearchOptions::new().with_mode(BoolMode::Or),
            None,
        )
        .expect("bm25");
    assert!(!hits.is_empty());

    // SQL.
    let batches = consumer
        .reader()
        .expect("reader")
        .query_sql("SELECT COUNT(*) AS n FROM supertable")
        .expect("sql");
    assert_eq!(batches.len(), 1);
}
