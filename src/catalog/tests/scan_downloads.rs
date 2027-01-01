// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! On a connection with a disk cache that can hold the table, a statement downloads a whole file
//! only once it decodes rows of the file, whichever path decodes them: a statement answered from
//! the files' footers and indexes downloads none.

use std::{fs, path::Path, sync::Arc, time::Duration};

use arrow_array::{Array, Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{col, lit};
use tempfile::{TempDir, tempdir};

use super::{SUPERFILE_PATH_FRAGMENT, SlowStores, grouped_from_postings, store_marks};
use crate::{
    ConnectOptions, Connection, FtsField, IndexSpec, connect, connect_with,
    supertable::options::Consistency,
};

/// The table the tests query.
const TABLE: &str = "events";
/// Files appended, none merged.
const FILES: i64 = 8;
/// Rows per file: more distinct `ts` and `v` values than a file's exact value tables hold, as on
/// a real table, so no filter on them is answered by value counts.
const ROWS: i64 = 12_000;
/// Multiplier spreading `v` over a wide range, every value distinct.
const SPREAD: i64 = 2_654_435_761;
/// Modulus bounding `v`.
const V_MOD: i64 = 1_000_000_007;
/// Rows apart in each file that `s` is null: every fifth row.
const NULL_EVERY: i64 = 5;
/// The row of each deleted-from file that is deleted, its `s` not null.
const DELETED_ROW: i64 = 4_321;
/// Files apart that a row is deleted from: every fourth file, the first included.
const DELETE_EVERY: i64 = 4;
/// Distinct values of `s`.
const S_VALUES: i64 = 3;
/// Rows the range count leaves out at each end of the table.
const RANGE_MARGIN: i64 = 100;
/// Rows the top-k statement asks for.
const TOP_K: i64 = 10;
/// Longest a statement's downloads take to land.
const SETTLE: Duration = Duration::from_secs(30);
/// The table of text the row-read tests query, its `title` full-text indexed.
const DOCS: &str = "docs";
/// Files appended to [`DOCS`], each one commit.
const DOC_FILES: usize = 3;
/// Titles in each of those files.
const TITLES_PER_FILE: usize = 2;
/// Bytes of words in each file's first title: more than a planning open reads from a file's
/// tail, so a planning open leaves most of the file unread.
const TITLE_TEXT_BYTES: usize = 96 * 1024;
/// Letters in each of those words.
const WORD_LETTERS: usize = 8;
/// Multiplier of the generator drawing those words, so the text does not compress.
const WORD_LCG_MULT: u64 = 6_364_136_223_846_793_005;
/// Increment of that generator.
const WORD_LCG_INC: u64 = 1_442_695_040_888_963_407;
/// Shift taking the generator's top bits, its most random, for each letter.
const WORD_LCG_SHIFT: u32 = 59;
/// Letters from `a` the words draw on.
const ALPHABET: u8 = 26;
/// The table of text with a keyword column the grouped count queries.
const TAGGED: &str = "tagged";
/// The cache over the table, as a fraction of the table: room for it, not for it twice over.
const CACHE_OVER_TABLE: (u64, u64) = (5, 4);

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
        Field::new("s", DataType::LargeUtf8, true),
    ]))
}

fn batch(file: i64) -> RecordBatch {
    let rows: Vec<i64> = (file * ROWS..(file + 1) * ROWS).collect();
    let v = rows.iter().map(|r| r * SPREAD % V_MOD).collect::<Vec<_>>();
    let s = rows
        .iter()
        .map(|r| match r % NULL_EVERY {
            0 => None,
            1 => Some("a"),
            2 => Some("b"),
            _ => Some("c"),
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(rows)),
            Arc::new(Int64Array::from(v)),
            Arc::new(LargeStringArray::from(s)),
        ],
    )
    .expect("batch")
}

/// A table of [`FILES`] files with a range index on `ts`; with `deletes`, one row deleted from
/// every [`DELETE_EVERY`]th file. Returns the directory and the rows deleted.
fn write_table(deletes: bool) -> (TempDir, i64) {
    let dir = tempdir().expect("tempdir");
    let conn = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let table = conn
        .create_table(TABLE, schema(), IndexSpec::new().range("ts"))
        .expect("create");
    for file in 0..FILES {
        table.append(&batch(file), None).expect("append");
    }
    let mut deleted = 0;
    if deletes {
        let doomed: Vec<_> = (0..FILES)
            .step_by(DELETE_EVERY as usize)
            .map(|file| lit((file * ROWS + DELETED_ROW) * SPREAD % V_MOD))
            .collect();
        deleted = doomed.len() as i64;
        table
            .delete(col("v").in_list(doomed, false))
            .expect("delete");
    }
    (dir, deleted)
}

/// A connection to `dir` as a worker connects, with a disk cache that holds the table, over
/// storage that logs every read. It never looks for another process's commits, so the only
/// background reads are downloads.
fn cached_conn(dir: &TempDir) -> (Connection, TempDir, Arc<SlowStores>) {
    cached_conn_with(dir, |options| options)
}

/// [`cached_conn`] with `options` applied to the connection's options.
fn cached_conn_with(
    dir: &TempDir,
    options: impl FnOnce(ConnectOptions) -> ConnectOptions,
) -> (Connection, TempDir, Arc<SlowStores>) {
    let cache = tempdir().expect("cache dir");
    let stores = Arc::new(SlowStores::default());
    let wrapping = Arc::clone(&stores);
    let options = options(
        ConnectOptions::new()
            .with_cache_dir(cache.path())
            .with_read_consistency(Consistency::Snapshot)
            .with_storage_wrapper(move |inner| wrapping.wrap(inner)),
    );
    let conn = connect_with(dir.path().to_str().expect("utf8"), options).expect("connect");
    (conn, cache, stores)
}

/// Bytes of the superfiles under `dir`.
fn superfile_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .expect("read dir")
        .map(|entry| {
            let path = entry.expect("dir entry").path();
            match path.is_dir() {
                true => superfile_bytes(&path),
                false if path.to_string_lossy().contains(SUPERFILE_PATH_FRAGMENT) => {
                    fs::metadata(&path).expect("metadata").len()
                }
                false => 0,
            }
        })
        .sum()
}

/// `sql`'s answer over `table`, and the GETs of the downloads it started, once they landed.
fn answer_and_downloads(conn: &Connection, table: &str, sql: &str) -> (Vec<RecordBatch>, u64) {
    let meter = conn.usage_meter();
    let before = meter.snapshot();
    let batches = conn.query_sql(sql).expect(sql);
    conn.open_table(table)
        .expect("open")
        .local_handle()
        .wait_until_warm(SETTLE)
        .expect("downloads settle");
    (batches, meter.snapshot().since(&before).bg_get_count)
}

/// `sql`'s first column, and the GETs of the downloads it started, once they landed.
fn column_and_downloads(conn: &Connection, sql: &str) -> (Vec<i64>, u64) {
    let (batches, downloads) = answer_and_downloads(conn, TABLE, sql);
    let column = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 column")
                .values()
                .to_vec()
        })
        .collect();
    (column, downloads)
}

/// `sql`'s one value, and the GETs of the downloads it started, once they landed.
fn value_and_downloads(conn: &Connection, sql: &str) -> (i64, u64) {
    let (column, downloads) = column_and_downloads(conn, sql);
    (column[0], downloads)
}

/// The count over a `ts` range the range index answers, and its answer.
fn range_count() -> (String, i64) {
    let total = FILES * ROWS;
    let sql = format!(
        "SELECT COUNT(*) FROM {TABLE} WHERE ts BETWEEN {RANGE_MARGIN} AND {}",
        total - RANGE_MARGIN
    );
    (sql, total - 2 * RANGE_MARGIN + 1)
}

#[test]
fn a_count_downloads_only_the_files_whose_rows_it_decodes() {
    // Over a fresh cache that holds the table, each count is right, and:
    //  - a count over a `ts` range, answered from the range index, decodes no row and
    //    downloads nothing;
    //  - a distinct count of `s`, and on a table with deletes a count of `s`, decode `s` and
    //    download.
    // This test pins that opening a file for its footer or index starts no download, while
    // decoding its rows does.
    let total = FILES * ROWS;
    let (dir, _) = write_table(false);
    let cases = [
        (range_count(), false),
        (
            (format!("SELECT COUNT(DISTINCT s) FROM {TABLE}"), S_VALUES),
            true,
        ),
    ];
    for ((sql, expected), downloads) in cases {
        let (conn, _cache, _) = cached_conn(&dir);
        let (answer, gets) = value_and_downloads(&conn, &sql);
        assert_eq!(answer, expected, "{sql}");
        assert_eq!(gets > 0, downloads, "{sql}: {gets} download GETs");
    }
    let (dir, deleted) = write_table(true);
    let (conn, _cache, _) = cached_conn(&dir);
    let sql = format!("SELECT COUNT(s) FROM {TABLE}");
    let not_null = total - total / NULL_EVERY - deleted;
    let (answer, gets) = value_and_downloads(&conn, &sql);
    assert_eq!(answer, not_null, "{sql}");
    assert!(gets > 0, "{sql}: {gets} download GETs");
}

#[test]
fn a_file_opened_for_its_index_downloads_when_a_scan_decodes_its_rows() {
    // Over a fresh cache that holds the table: a count over a `ts` range opens every file for
    // its range index and downloads none. Then a filter no index answers decodes `v` from every
    // file, so it downloads every file. Asked again, it reads none from storage.
    // This test pins that a file a statement opened for its metadata alone still downloads when
    // a later statement decodes its rows, so the cache warms as before.
    let (dir, _) = write_table(false);
    let (conn, _cache, stores) = cached_conn(&dir);
    let (range, expected) = range_count();
    assert_eq!(value_and_downloads(&conn, &range), (expected, 0));
    let sql = format!("SELECT COUNT(*) FROM {TABLE} WHERE v > {}", V_MOD / 2);
    let (first, downloads) = value_and_downloads(&conn, &sql);
    assert!(
        downloads >= FILES as u64,
        "every file decoded is downloaded: {downloads} GETs"
    );
    let marks = store_marks(&stores);
    let (again, _) = value_and_downloads(&conn, &sql);
    let reads: usize = marks
        .iter()
        .map(|(store, mark)| store.reads_of_since(SUPERFILE_PATH_FRAGMENT, *mark).len())
        .sum();
    assert_eq!(again, first);
    assert_eq!(reads, 0, "the repeat reads its files from the cache");
}

#[test]
fn a_top_k_downloads_the_files_it_takes_rows_from() {
    // Over a fresh cache that holds the table: the first rows by `ts`, which the range index
    // finds, are taken from their file outside the scan. That file is downloaded.
    // This test pins that rows read outside the scan's read-ahead still warm the cache.
    let (dir, _) = write_table(false);
    let (conn, _cache, _) = cached_conn(&dir);
    let sql = format!("SELECT ts FROM {TABLE} ORDER BY ts ASC LIMIT {TOP_K}");
    let (rows, downloads) = column_and_downloads(&conn, &sql);
    assert_eq!(rows, (0..TOP_K).collect::<Vec<_>>(), "{sql}");
    assert!(downloads > 0, "the file the rows came from is downloaded");
}

/// [`TITLE_TEXT_BYTES`] of lowercase words drawn from `seed`.
fn words(seed: u64) -> String {
    let mut state = seed;
    let mut text = String::with_capacity(TITLE_TEXT_BYTES);
    while text.len() < TITLE_TEXT_BYTES {
        for _ in 0..WORD_LETTERS {
            state = state.wrapping_mul(WORD_LCG_MULT).wrapping_add(WORD_LCG_INC);
            text.push(char::from(
                b'a' + (state >> WORD_LCG_SHIFT) as u8 % ALPHABET,
            ));
        }
        text.push(' ');
    }
    text
}

/// A table of [`DOC_FILES`] files of two titles each: `alpha <file>` followed by
/// [`TITLE_TEXT_BYTES`] of words, and `beta`.
fn write_docs() -> TempDir {
    let dir = tempdir().expect("tempdir");
    let conn = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let schema = Arc::new(Schema::new(vec![Field::new(
        "title",
        DataType::LargeUtf8,
        false,
    )]));
    let table = conn
        .create_table(DOCS, Arc::clone(&schema), IndexSpec::new().fts("title"))
        .expect("create");
    for file in 0..DOC_FILES {
        let first = format!("alpha {file} {}", words(file as u64));
        let titles = LargeStringArray::from(vec![first.as_str(), "beta"]);
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(titles)]).expect("batch");
        table.append(&batch, None).expect("append");
    }
    dir
}

/// A table of [`DOC_FILES`] files of two rows each: the title `alpha <file>` followed by
/// [`TITLE_TEXT_BYTES`] of words with a null `s`, and the title `beta` with `s` of `x`. `s` is a
/// keyword column, so a grouping by it is counted from its postings.
fn write_tagged() -> TempDir {
    let dir = tempdir().expect("tempdir");
    let conn = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("s", DataType::LargeUtf8, true),
    ]));
    let table = conn
        .create_table(
            TAGGED,
            Arc::clone(&schema),
            IndexSpec::new()
                .fts("title")
                .fts(FtsField::new("s").analyzer("keyword")),
        )
        .expect("create");
    for file in 0..DOC_FILES {
        let first = format!("alpha {file} {}", words(file as u64));
        let titles = LargeStringArray::from(vec![first.as_str(), "beta"]);
        let s = LargeStringArray::from(vec![None, Some("x")]);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(titles), Arc::new(s)])
            .expect("batch");
        table.append(&batch, None).expect("append");
    }
    dir
}

/// Rows in `batches`.
fn rows(batches: &[RecordBatch]) -> usize {
    batches.iter().map(RecordBatch::num_rows).sum()
}

/// The one count in `batches`.
fn count(batches: &[RecordBatch]) -> i64 {
    batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("a count")
        .value(0)
}

#[test]
fn a_statement_downloads_the_files_whose_rows_it_reads() {
    // Over a fresh cache that holds a table of three files of text, each statement's answer and
    // whether it downloads:
    //  - counts of the rows two terms select together, or either selects, read every file's
    //    postings and decode no row, so they download nothing;
    //  - a count with a `LIKE`, which checks the text of the rows it may hold, downloads, also
    //    when the term index selects the rows the count opens and checks;
    //  - the titles a term selects, the titles a `LIKE` selects, and a grouping by title decode
    //    rows, and download.
    // This test pins that every path that decodes rows downloads, and only those.
    let dir = write_docs();
    let cases: [(String, fn(&[RecordBatch]) -> usize, usize, bool); 7] = [
        (
            format!(
                "SELECT COUNT(*) FROM {DOCS} WHERE text_match(title, 'alpha') \
                 AND text_match(title, 'beta')"
            ),
            |b| count(b) as usize,
            0,
            false,
        ),
        (
            format!(
                "SELECT COUNT(*) FROM {DOCS} WHERE text_match(title, 'alpha') \
                 OR text_match(title, 'beta')"
            ),
            |b| count(b) as usize,
            TITLES_PER_FILE * DOC_FILES,
            false,
        ),
        (
            format!("SELECT COUNT(*) FROM {DOCS} WHERE title LIKE '%alpha%'"),
            |b| count(b) as usize,
            DOC_FILES,
            true,
        ),
        (
            format!(
                "SELECT COUNT(*) FROM {DOCS} WHERE text_match(title, 'alpha') \
                 AND title LIKE '%pha 1%'"
            ),
            |b| count(b) as usize,
            1,
            true,
        ),
        (
            format!("SELECT title FROM {DOCS} WHERE text_match(title, 'beta')"),
            rows,
            DOC_FILES,
            true,
        ),
        (
            format!("SELECT title FROM {DOCS} WHERE title LIKE '%alpha%'"),
            rows,
            DOC_FILES,
            true,
        ),
        (
            format!(
                "SELECT title, COUNT(*) FROM {DOCS} WHERE text_match(title, 'alpha') \
                 GROUP BY title"
            ),
            rows,
            DOC_FILES,
            true,
        ),
    ];
    // Every case runs, so a failure names each wrong one.
    let wrong: Vec<String> = cases
        .into_iter()
        .filter_map(|(sql, answer, expected, downloads)| {
            let (conn, _cache, _) = cached_conn(&dir);
            let (batches, gets) = answer_and_downloads(&conn, DOCS, &sql);
            let got = answer(&batches);
            (got != expected || (gets > 0) != downloads)
                .then(|| format!("{sql}: answered {got}, {gets} download GETs"))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_grouped_count_downloads_the_files_whose_group_keys_it_reads() {
    // Over a fresh cache that holds a table of three files of text with a keyword column `s`: the
    // rows a term selects, grouped by `s`, are counted from the postings, which list no null key.
    // The selected rows' keys are null, so the count reads them from the rows: one group of every
    // selected row, and every file downloaded.
    // This test pins that a count from the postings arms the files it opens for them.
    let dir = write_tagged();
    let (conn, _cache, _) = cached_conn(&dir);
    let sql =
        format!("SELECT s, COUNT(*) FROM {TAGGED} WHERE text_match(title, 'alpha') GROUP BY s");
    assert!(grouped_from_postings(&conn, &sql), "{sql}");
    let (batches, downloads) = answer_and_downloads(&conn, TAGGED, &sql);
    let groups: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("a count");
            (0..batch.num_rows()).map(|row| (batch.column(0).is_null(row), counts.value(row)))
        })
        .collect();
    assert_eq!(groups, [(true, DOC_FILES as i64)], "{sql}");
    assert!(downloads > 0, "{sql}: {downloads} download GETs");
}

#[test]
fn a_file_armed_by_an_ended_statement_downloads_nothing_once_the_table_outgrows_the_cache() {
    // Over a cache a quarter larger than the table: a count over a `ts` range arms every file
    // and downloads none. Appends then double the table past the cache, so the next statement
    // reads by ranges alone: a filter no index answers decodes every file, those the count armed
    // included, and downloads none.
    // This test pins that a file's arm ends with the statement that armed it.
    let (dir, _) = write_table(false);
    let (over, under) = CACHE_OVER_TABLE;
    let budget = superfile_bytes(dir.path()) * over / under;
    let (conn, _cache, _) =
        cached_conn_with(&dir, |options| options.with_cache_budget_bytes(budget));
    let (range, expected) = range_count();
    assert_eq!(value_and_downloads(&conn, &range), (expected, 0));
    let table = conn.open_table(TABLE).expect("open");
    for file in FILES..2 * FILES {
        table.append(&batch(file), None).expect("append");
    }
    let threshold = V_MOD / 2;
    let sql = format!("SELECT COUNT(*) FROM {TABLE} WHERE v > {threshold}");
    let expected = (0..2 * FILES * ROWS)
        .filter(|row| row * SPREAD % V_MOD > threshold)
        .count() as i64;
    assert_eq!(value_and_downloads(&conn, &sql), (expected, 0), "{sql}");
}
