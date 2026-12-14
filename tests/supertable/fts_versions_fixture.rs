// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A table written by every released FTS blob version answers as the
//! current writer does, before and after a reindex brings it current.
//!
//! The fixture (`tests/fixtures/fts_versions_table/`) was written by four
//! releases in turn, each appending to the table the last one left; its
//! README records how. It holds one superfile of each version from 7 to
//! 11, deletes that tombstone rows in a version-8 and a version-9 file,
//! a positional `body` column and a `title` column under English
//! stopwords and stemming.
//!
//! The oracle is the same history replayed by the current writer: same
//! commits, same merge, same deletes. Match sets must agree with it, and
//! with the corpus, for every version. Scores agree bit for bit for every
//! file but those written before the manifest recorded a file's average
//! length (versions 7 and 8 here): those are scored at their own average,
//! a little off the table's, until a rewrite records one.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::Path,
    sync::Arc,
    time::Duration,
};

use bytes::Bytes;
use datafusion::prelude::{col, lit};
use infino::{
    Bm25SearchOptions, BoolMode, CompactionSettings, FtsField, IndexSpec, OptimizeOptions,
    ReindexOptions, Stemmer, Stopwords, Supertable,
    arrow_array::{Array, Float32Array, LargeStringArray, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
    superfile::{
        SuperfileReader,
        format::{fts, kv},
    },
    test_helpers::copy_dir_recursive,
};
use tempfile::TempDir;

/// The fixture, relative to the crate root.
const FIXTURE: &str = "tests/fixtures/fts_versions_table";
/// The fixture's table name.
pub(crate) const TABLE: &str = "fts_versions";

/// Distinct `wNNN` words the corpus draws from.
const VOCAB: u64 = 400;
/// Fewest `wNNN` words in a document.
const MIN_WORDS: u64 = 8;
/// Spread of the `wNNN` word count above [`MIN_WORDS`].
const WORD_SPREAD: u64 = 32;
/// Range of the uniform draw the skewed word pick squares.
const DRAW: u64 = 1_000;
/// Divisor that maps a squared draw onto the vocabulary, skewing the
/// pick toward low-numbered words so some lists run long.
const SKEW: u64 = 2_500;
/// Documents per `blockN` term: consecutive ids sharing one term.
const BLOCK_DOCS: u64 = 100;
/// Every this-many documents carries the phrase "quick brown fox".
const PHRASE_EVERY: u64 = 7;
/// Words a title takes from [`TITLE_WORDS`].
const TITLE_LEN: u64 = 4;
/// Step between a title's words in [`TITLE_WORDS`].
const TITLE_STRIDE: u64 = 5;
/// Consecutive documents that share a title.
const TITLE_RUN: u64 = 3;
/// The title vocabulary: inflections the English stemmer folds and a
/// stopword it drops.
const TITLE_WORDS: [&str; 8] = [
    "running",
    "runners",
    "ran",
    "the",
    "cats",
    "cat",
    "connection",
    "connected",
];

/// The commits the fixture's history made, in order, as document ranges.
/// The first two are merged into one reordered version-8 file.
const FIRST: (u64, u64) = (0, 2_500);
const SECOND: (u64, u64) = (2_500, 5_000);
const V7: (u64, u64) = (5_000, 6_000);
const V9: (u64, u64) = (6_000, 7_000);
const V10: (u64, u64) = (7_000, 8_000);
const V11: (u64, u64) = (8_000, 9_000);
/// Every document the history wrote.
const N_DOCS: u64 = 9_000;
/// The `blockN` terms whose rows the history deleted: one block in the
/// version-8 file and one in the version-9 file.
const DELETED_BLOCKS: [u64; 2] = [12, 61];
/// Documents below this id sit in files written before the manifest
/// recorded a file's average length.
const FIRST_RECORDED_AVERAGE_DOC: u64 = V9.0;
/// Largest relative score gap allowed for a file scored at its own
/// average rather than the table's.
const OWN_AVERAGE_TOLERANCE: f64 = 1e-3;
/// Superfiles a merge in the fixture's history took.
const MERGE_INPUTS: u64 = 2;
/// Enough results to return every match.
const ALL: usize = N_DOCS as usize;

/// The versions the fixture holds, one superfile each.
pub(crate) const FIXTURE_VERSIONS: [u32; 5] = [
    fts::VERSION_V7,
    fts::VERSION_V8,
    fts::VERSION_V9,
    fts::VERSION_V10,
    fts::VERSION_V11,
];

// The fixture grades versions older than the one the writer writes.
const _: () = assert!(fts::VERSION_CURRENT > fts::VERSION_V11);

/// Document `i`'s body: `every`, its `blockN`, `even` on even ids, skewed
/// `wNNN` words and, on every [`PHRASE_EVERY`]th, "quick brown fox".
fn body(i: u64) -> String {
    let mut s = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let len = MIN_WORDS + next() % WORD_SPREAD;
    let mut w = vec!["every".to_string(), format!("block{}", i / BLOCK_DOCS)];
    if i.is_multiple_of(2) {
        w.push("even".into());
    }
    for _ in 0..len {
        let r = next() % DRAW;
        w.push(format!("w{:03}", r * r / SKEW % VOCAB));
    }
    if i.is_multiple_of(PHRASE_EVERY) {
        w.push("quick brown fox".into());
    }
    w.join(" ")
}

/// Document `i`'s title.
fn title(i: u64) -> String {
    (0..TITLE_LEN)
        .map(|k| {
            TITLE_WORDS[((i / TITLE_RUN + k * TITLE_STRIDE) % TITLE_WORDS.len() as u64) as usize]
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn batch((lo, hi): (u64, u64)) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("body", DataType::LargeUtf8, false),
        Field::new("title", DataType::LargeUtf8, false),
    ]));
    let text = |f: fn(u64) -> String| {
        let v: Vec<String> = (lo..hi).map(f).collect();
        Arc::new(LargeStringArray::from(
            v.iter().map(String::as_str).collect::<Vec<_>>(),
        ))
    };
    RecordBatch::try_new(schema, vec![text(body), text(title)]).expect("batch")
}

fn is_deleted(i: u64) -> bool {
    DELETED_BLOCKS.contains(&(i / BLOCK_DOCS))
}

/// A compaction that merges as few as two superfiles.
fn merge_pairs() -> OptimizeOptions {
    OptimizeOptions::compact(CompactionSettings {
        min_superfiles_for_merge: MERGE_INPUTS,
        ..CompactionSettings::default()
    })
}

/// A copy of the fixture, opened.
pub(crate) fn open_fixture() -> (TempDir, Supertable) {
    let dir = TempDir::new().expect("tempdir");
    copy_dir_recursive(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE),
        dir.path(),
    );
    let table = open(dir.path());
    (dir, table)
}

pub(crate) fn open(root: &Path) -> Supertable {
    connect(root.to_str().expect("utf-8 path"))
        .expect("connect")
        .open_table(TABLE)
        .expect("open table")
}

/// The fixture's history replayed by the current writer.
pub(crate) fn replay_current() -> (TempDir, Supertable) {
    let dir = TempDir::new().expect("tempdir");
    let conn = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let spec = IndexSpec::new()
        .fts(FtsField::new("body").positions(true))
        .fts(
            FtsField::new("title")
                .stopwords(Stopwords::English)
                .stemmer(Stemmer::English),
        );
    let t = conn
        .create_table(TABLE, batch((0, 0)).schema(), spec)
        .expect("create table");
    let append = |range| t.append(&batch(range), None).expect("append");
    append(FIRST);
    append(SECOND);
    t.optimize(&merge_pairs())
        .expect("merge the first two commits");
    append(V7);
    append(V9);
    for block in DELETED_BLOCKS {
        t.delete(col("body").like(lit(format!("% block{block} %"))))
            .expect("delete");
    }
    append(V10);
    append(V11);
    t.gc(Duration::ZERO).expect("gc");
    drop(t);
    let table = open(dir.path());
    (dir, table)
}

/// The FTS blob version of every superfile in a fixture copy's data
/// directory, sorted.
pub(crate) fn data_file_versions(root: &Path) -> Vec<u32> {
    let table_dir = fs::read_dir(root)
        .expect("read root")
        .map(|e| e.expect("entry").path())
        .find(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(TABLE))
        })
        .expect("table directory");
    let mut versions: Vec<u32> = fs::read_dir(table_dir.join("data"))
        .expect("read data")
        .map(|e| {
            let bytes = Bytes::from(fs::read(e.expect("entry").path()).expect("read superfile"));
            let reader = SuperfileReader::open(bytes.clone()).expect("open superfile");
            fts_version(&bytes, &reader)
        })
        .collect();
    versions.sort_unstable();
    versions
}

/// The FTS section's version, read from the section header the Parquet
/// footer points at.
fn fts_version(bytes: &[u8], reader: &SuperfileReader) -> u32 {
    let offset: usize = reader
        .parquet_metadata()
        .file_metadata()
        .key_value_metadata()
        .and_then(|kvs| kvs.iter().find(|e| e.key == kv::FTS_OFFSET))
        .and_then(|e| e.value.as_deref())
        .expect("an FTS offset in the footer")
        .parse()
        .expect("a numeric FTS offset");
    assert_eq!(&bytes[offset..offset + fts::MAGIC.len()], fts::MAGIC);
    let at = offset + fts::MAGIC.len();
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four version bytes"))
}

/// One query of the battery.
struct Query {
    column: &'static str,
    text: &'static str,
    mode: BoolMode,
}

const QUERIES: [Query; 9] = [
    Query {
        column: "body",
        text: "w005",
        mode: BoolMode::Or,
    },
    Query {
        column: "body",
        text: "w003 w017",
        mode: BoolMode::And,
    },
    Query {
        column: "body",
        text: "w003 w017 w250",
        mode: BoolMode::Or,
    },
    Query {
        column: "body",
        text: "every",
        mode: BoolMode::Or,
    },
    Query {
        column: "body",
        text: "even block12",
        mode: BoolMode::Or,
    },
    Query {
        column: "body",
        text: "\"quick brown fox\"",
        mode: BoolMode::Or,
    },
    Query {
        column: "body",
        text: "\"brown quick\"",
        mode: BoolMode::Or,
    },
    Query {
        column: "title",
        text: "running",
        mode: BoolMode::Or,
    },
    Query {
        column: "title",
        text: "connect cats",
        mode: BoolMode::And,
    },
];

/// Document id to score bits, or to 0 for an unranked match.
pub(crate) type Answer = BTreeMap<u64, u32>;

/// Each query's ranked answer and its unranked match set.
pub(crate) struct Answers {
    pub(crate) ranked: Vec<Answer>,
    pub(crate) matched: Vec<BTreeSet<u64>>,
}

pub(crate) fn answers(t: &Supertable, ids: &HashMap<String, u64>) -> Answers {
    let projection: &[&str] = &["body", "score"];
    let mut out = Answers {
        ranked: vec![],
        matched: vec![],
    };
    for q in &QUERIES {
        let ranked = t
            .bm25_search(
                q.column,
                q.text,
                ALL,
                Bm25SearchOptions::new().with_mode(q.mode),
                Some(projection),
            )
            .unwrap_or_else(|e| panic!("bm25 {}: {e}", q.text));
        out.ranked.push(by_id(&ranked, ids));
        let matched = t
            .token_match(q.column, q.text, q.mode, Some(&["body"]))
            .unwrap_or_else(|e| panic!("match {}: {e}", q.text));
        out.matched.push(by_id(&matched, ids).into_keys().collect());
    }
    out
}

fn by_id(batches: &[RecordBatch], ids: &HashMap<String, u64>) -> Answer {
    let mut out = Answer::new();
    for b in batches {
        let bodies = b
            .column_by_name("body")
            .and_then(|c| c.as_any().downcast_ref::<LargeStringArray>())
            .expect("body column");
        let scores = b.column_by_name("score").map(|c| {
            c.as_any()
                .downcast_ref::<Float32Array>()
                .expect("f32 score")
        });
        for i in 0..bodies.len() {
            let id = ids[bodies.value(i)];
            let score = scores.map_or(0, |s| s.value(i).to_bits());
            assert!(
                out.insert(id, score).is_none(),
                "document {id} returned twice"
            );
        }
    }
    out
}

pub(crate) fn ids_by_body() -> HashMap<String, u64> {
    (0..N_DOCS).map(|i| (body(i), i)).collect()
}

/// The live documents whose body holds `token`.
fn holding(token: &str) -> BTreeSet<u64> {
    (0..N_DOCS)
        .filter(|&i| !is_deleted(i) && body(i).split(' ').any(|w| w == token))
        .collect()
}

#[test]
fn the_fixture_holds_one_superfile_of_every_released_version() {
    let (dir, table) = open_fixture();
    let mut expected = FIXTURE_VERSIONS.to_vec();
    expected.sort_unstable();
    assert_eq!(data_file_versions(dir.path()), expected);
    let staleness = table
        .index_staleness(&ReindexOptions::default())
        .expect("assess");
    assert_eq!(staleness.needing_rewrite, FIXTURE_VERSIONS.len());
    assert_eq!(staleness.awaiting_reanalysis, 0);
}

#[test]
fn every_version_matches_and_scores_as_the_current_writer_does() {
    let ids = ids_by_body();
    let (_old_dir, old) = open_fixture();
    let (_cur_dir, cur) = replay_current();
    let (old, cur) = (answers(&old, &ids), answers(&cur, &ids));

    assert_eq!(old.matched, cur.matched, "match sets");
    let every = QUERIES
        .iter()
        .position(|q| q.text == "every")
        .expect("query");
    assert_eq!(
        old.matched[every],
        holding("every"),
        "deleted rows stay deleted"
    );
    let w005 = QUERIES
        .iter()
        .position(|q| q.text == "w005")
        .expect("query");
    assert_eq!(old.matched[w005], holding("w005"));

    for (q, (o, c)) in QUERIES.iter().zip(old.ranked.iter().zip(&cur.ranked)) {
        assert_eq!(
            o.keys().collect::<Vec<_>>(),
            c.keys().collect::<Vec<_>>(),
            "{}",
            q.text
        );
        for (id, (&os, &cs)) in o.keys().zip(o.values().zip(c.values())) {
            if *id >= FIRST_RECORDED_AVERAGE_DOC {
                assert_eq!(
                    os, cs,
                    "{}: document {id} scores as the current writer's",
                    q.text
                );
            } else {
                let (os, cs) = (f64::from(f32::from_bits(os)), f64::from(f32::from_bits(cs)));
                assert!(
                    ((os - cs) / cs).abs() <= OWN_AVERAGE_TOLERANCE,
                    "{}: document {id} scored {os}, current writer {cs}",
                    q.text
                );
            }
        }
    }
}

#[test]
fn a_reindex_brings_every_version_current_and_scores_as_the_current_writer() {
    let ids = ids_by_body();
    let (_old_dir, old) = open_fixture();
    let (_cur_dir, cur) = replay_current();

    let report = old.reindex(&ReindexOptions::default()).expect("reindex");
    assert_eq!(report.rewritten, FIXTURE_VERSIONS.len());
    let staleness = old
        .index_staleness(&ReindexOptions::default())
        .expect("assess");
    assert_eq!(staleness.needing_rewrite, 0);

    let (old, cur) = (answers(&old, &ids), answers(&cur, &ids));
    assert_eq!(old.matched, cur.matched, "match sets");
    assert_eq!(old.ranked, cur.ranked, "scores");
}

#[test]
fn a_second_reindex_rewrites_nothing() {
    let (_dir, table) = open_fixture();
    table.reindex(&ReindexOptions::default()).expect("reindex");
    let again = table
        .reindex(&ReindexOptions::default())
        .expect("reindex again");
    assert_eq!(again.rewritten, 0);
    assert_eq!(again.already_current, FIXTURE_VERSIONS.len());
}
