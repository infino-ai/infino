// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What indexing a JSON column by path costs and buys, against promoting
//! the paths to columns: the same documents in a JSON column with no index,
//! under `standard`, under `json_path`, and whole under `standard` beside
//! every leaf path as its own typed column.
//!
//! The arms (`INFINO_BENCH_JSON_ARMS`, a comma list; all by default):
//! - `none`, `standard`, `json_path`: one `LargeUtf8` column of JSON text,
//!   with no index, a `standard` index, or a `json_path` index. The
//!   `standard` table's index is the bare words a `json_path` index also
//!   holds, so the difference between the two is what the path terms cost.
//! - `standard_positions`, `json_path_positions`: the same two indexes with
//!   positions kept, measured for write and size only; the difference in
//!   their positions is what positions on the path terms cost.
//! - `json_typed`, `json_path_typed`: the JSON column with typed paths
//!   ([`JsonPaths`]: each superfile stores its rows' paths as typed columns
//!   with per-path statistics), alone and beside a `json_path` index.
//! - `promoted`, `promoted_text`: the JSON column under `standard`, and the
//!   documents flattened by the engine's own mapper (`rows_to_batch`), each
//!   path a column of the type its values take, the table's schema growing
//!   from the batches.
//!   `promoted_text` also asks a `standard` index of each string column
//!   whose values are text (they average at least [`TEXT_MIN_WORDS`]
//!   words), not labels or ids. Past the table's field cap the cap is
//!   raised to the engine's most and the run says so.
//!
//! Measured per arm:
//! - **write**: the wall time of the appends and, apart, of the optimize to
//!   settled (the generation of the text, and for a promoted arm the
//!   mapping to Arrow, timed apart and not counted); the peak resident
//!   memory the write added; the columns the table ends with.
//! - **size**: the bytes on disk right after the build, and after a garbage
//!   collection with no safety gap (which leaves what the current version
//!   reads) by section: data pages, the full-text dictionary and postings,
//!   the rest of the full-text blob, the rest of each superfile (footer,
//!   page indexes, `_id` pages), the table-level term index, and the rest
//!   (manifests and the per-superfile summaries such as the term blooms);
//!   and the full-text bytes by kind of term, positions apart.
//! - **queries**: each predicate as the JSON functions spell it, on the
//!   `none` table (the function reads every row) and the `json_path` table
//!   (the index picks the rows it reads), and as a promoted table spells it
//!   natively, on both promoted arms; plus a range and an average on a
//!   common and a rare numeric path. Warm is the median of repeated runs on
//!   one connection after an untimed one; cold is the median of first
//!   runs, each on a fresh connection (no reader cache; the files are
//!   local, so the operating system may still hold their pages). Every arm
//!   must return the same answer. Each query also reports the superfiles
//!   the table holds and how many of them the prune kept (the manifest
//!   summaries, term blooms and term index), from one more warm run.
//!
//! The documents are synthetic and open-ended: [`SECTIONS`] objects of
//! [`FIELDS`] leaves each, a document holding 10 to 200 leaves (uniformly)
//! whose section and field are drawn with a skew, so a few paths are in
//! most documents and most paths are rare, with string, integer and boolean
//! leaves and an array of objects.
//!
//! With `INFINO_BENCH_JSON_KEYED_IDS` set to a count, each document also
//! holds a map keyed by one of that many ids (`"by_id":{"id7":3}`), so a
//! superfile's paths grow with its rows.
//!
//! Invoked as `cargo bench -- json-path`. `INFINO_BENCH_JSON_DOCS` sets the
//! document count, `INFINO_DIAG_QUERY_ITERS` the warm runs and
//! `INFINO_DIAG_COLD_ITERS` the cold ones; `INFINO_BENCH_JSON_SIZE_ONLY=1`
//! builds and measures the tables without timing the queries.
//! `INFINO_BENCH_JSON_TARGET_MB` sets optimize's target superfile size in
//! MiB (merging inputs up to twice that), so tables of different sizes can
//! be compared at the same superfile count.

use std::{
    collections::BTreeMap,
    env,
    fmt::Write as _,
    fs,
    hint::black_box,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use arrow_array::{Array, Float64Array, Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use infino::{
    CompactionSettings, Connection, FtsField, IndexSpec, JsonPaths, OptimizeOptions, SchemaError,
    SchemaPatch, TableSchema, connect, rows_to_batch,
    runtime_metrics::op_stats::with_op_stats,
    superfile::{
        format::{footer::read_kv_metadata, kv},
        fts::reader::TERM_KIND_LABELS,
        reader::SuperfileReader,
    },
    supertable::{
        schema::{INDEX_META_KEY, MAX_MAX_FIELDS},
        stats::process_rss_bytes,
    },
};
use serde_json::Value;
use tempfile::TempDir;

use crate::{
    diag_common::{env_usize, percentile},
    markdown::{fmt_count, fmt_time},
    report::{Better, Block, Cell, Report, Section, metric, text},
    rss::purge_allocator,
};

/// Documents indexed; override with `INFINO_BENCH_JSON_DOCS`.
const DEFAULT_DOCS: usize = 1_000_000;

/// Warm runs per query, after one untimed run; override with
/// `INFINO_DIAG_QUERY_ITERS`.
const DEFAULT_QUERY_ITERS: usize = 11;
/// Cold runs per query, each on a fresh connection; override with
/// `INFINO_DIAG_COLD_ITERS`.
const DEFAULT_COLD_ITERS: usize = 5;
/// The table each build creates.
const TABLE: &str = "docs";
/// The JSON column.
const COLUMN: &str = "doc";
/// The index a `promoted_text` table asks of each text column it adds, as
/// the schema document spells one.
const STANDARD_INDEX_JSON: &str = r#"{"kind":"fts","analyzer":"standard"}"#;
/// Words (whitespace-separated runs) a string column's values average, at
/// least, for `promoted_text` to index it as text.
const TEXT_MIN_WORDS: f64 = 3.0;
/// Fewest words of a text leaf.
const TEXT_LEAF_MIN_WORDS: u64 = 3;
/// Most words of a text leaf.
const TEXT_LEAF_MAX_WORDS: u64 = 8;
/// Documents per append during the build.
const APPEND_DOCS: usize = 50_000;
/// Median.
const P50: usize = 50;
const NS_PER_SEC: f64 = 1e9;
/// Bytes per MiB, for the size columns.
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;
/// How often the write's resident memory is sampled.
const RSS_SAMPLE_EVERY: Duration = Duration::from_millis(20);
/// Decimal places an average is compared and shown to.
const AVG_DECIMALS: usize = 6;
/// Seed of the document generator, so every build indexes the same text.
const SEED: u64 = 0x2545_F491_4F6C_DD1D;
/// Top-level objects a document draws from.
const SECTIONS: u64 = 200;
/// Leaves each top-level object draws from: [`SECTIONS`] × `FIELDS`
/// distinct leaf paths in all.
const FIELDS: u64 = 50;
/// Fewest leaves in a document.
const MIN_LEAVES: u64 = 10;
/// Most leaves in a document.
const MAX_LEAVES: u64 = 200;
/// Exclusive bound of an integer leaf.
const INT_BOUND: u64 = 1_000;
/// Exclusive bound of the number in an e-mail leaf.
const USER_BOUND: u64 = 100_000;
/// Every how many fields each kind of leaf falls: an integer, a two-word
/// label, a text of [`TEXT_LEAF_MIN_WORDS`] to [`TEXT_LEAF_MAX_WORDS`]
/// words, an e-mail id, a boolean.
const FIELD_KINDS: u64 = 5;
/// Most elements in the `items` array.
const MAX_ITEMS: u64 = 4;
/// Draws a skewed index takes the minimum of: higher skews further towards
/// the first sections and fields, so they are common and the last rare.
const SKEW_DRAWS: usize = 2;

/// The words a two-word leaf draws from.
const WORDS: [&str; 32] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "renewal", "invoice", "pending",
    "active", "churned", "trial",
];

/// One timed query: a single-value `SELECT` as the JSON functions spell it
/// (`{c}` is the JSON column) and as a promoted table spells it.
struct Query {
    label: &'static str,
    json: &'static str,
    promoted: &'static str,
}

/// The timed queries; `{t}` is the table.
const QUERIES: [Query; 17] = [
    Query {
        label: "presence, common path",
        json: "SELECT count(*) FROM {t} WHERE json_contains({c}, 's0', 'f1')",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s0.f1" IS NOT NULL"#,
    },
    Query {
        label: "presence, rare path",
        json: "SELECT count(*) FROM {t} WHERE json_contains({c}, 's150', 'f31')",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s150.f31" IS NOT NULL"#,
    },
    Query {
        label: "presence, array element",
        json: "SELECT count(*) FROM {t} WHERE json_contains({c}, 'items', 0, 'sku')",
        promoted: r#"SELECT count(*) FROM {t} WHERE "items.sku" IS NOT NULL"#,
    },
    Query {
        label: "string =, common path",
        json: "SELECT count(*) FROM {t} WHERE json_get_str({c}, 's0', 'f1') = 'renewal invoice'",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s0.f1" = 'renewal invoice'"#,
    },
    Query {
        label: "string =, rare path",
        json: "SELECT count(*) FROM {t} WHERE json_get_str({c}, 's150', 'f31') = 'renewal invoice'",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s150.f31" = 'renewal invoice'"#,
    },
    Query {
        label: "string IN (3)",
        json: "SELECT count(*) FROM {t} WHERE json_get_str({c}, 's1', 'f1') \
               IN ('alpha bravo', 'trial active', 'zulu kilo')",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s1.f1" IN ('alpha bravo', 'trial active', 'zulu kilo')"#,
    },
    Query {
        label: "string LIKE prefix",
        // The `_` escaped: unescaped it matches any one character, and the
        // pattern's literal prefix would be `user` alone.
        json: r"SELECT count(*) FROM {t} WHERE json_get_str({c}, 's0', 'f3') LIKE 'user\_123%' ESCAPE '\'",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s0.f3" LIKE 'user\_123%' ESCAPE '\'"#,
    },
    Query {
        label: "word in a text path, one word",
        json: "SELECT count(*) FROM {t} WHERE text_match(json_get_str({c}, 's0', 'f2'), 'renewal')",
        promoted: r#"SELECT count(*) FROM {t} WHERE text_match("s0.f2", 'renewal')"#,
    },
    Query {
        label: "words in a text path, two words",
        json: "SELECT count(*) FROM {t} WHERE \
               text_match(json_get_str({c}, 's0', 'f2'), 'renewal churned', 'and')",
        promoted: r#"SELECT count(*) FROM {t} WHERE text_match("s0.f2", 'renewal churned', 'and')"#,
    },
    Query {
        label: "integer range, common path",
        json: "SELECT count(*) FROM {t} WHERE json_get_int({c}, 's0', 'f0') > 900",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s0.f0" > 900"#,
    },
    Query {
        label: "integer range, rare path",
        json: "SELECT count(*) FROM {t} WHERE json_get_int({c}, 's150', 'f30') > 900",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s150.f30" > 900"#,
    },
    Query {
        label: "average, common path",
        json: "SELECT avg(json_get_int({c}, 's0', 'f0')) FROM {t}",
        promoted: r#"SELECT avg("s0.f0") FROM {t}"#,
    },
    Query {
        label: "average, rare path",
        json: "SELECT avg(json_get_int({c}, 's150', 'f30')) FROM {t}",
        promoted: r#"SELECT avg("s150.f30") FROM {t}"#,
    },
    Query {
        label: "boolean =, common path",
        json: "SELECT count(*) FROM {t} WHERE json_get_bool({c}, 's0', 'f4') = true",
        promoted: r#"SELECT count(*) FROM {t} WHERE "s0.f4" = true"#,
    },
    Query {
        label: "maximum, common path",
        json: "SELECT max(json_get_int({c}, 's0', 'f0')) FROM {t}",
        promoted: r#"SELECT max("s0.f0") FROM {t}"#,
    },
    Query {
        label: "integer range filter, then sum",
        json: "SELECT sum(json_get_int({c}, 's0', 'f0')) FROM {t} \
               WHERE json_get_int({c}, 's1', 'f0') BETWEEN 100 AND 199",
        promoted: r#"SELECT sum("s0.f0") FROM {t} WHERE "s1.f0" BETWEEN 100 AND 199"#,
    },
    Query {
        label: "group-by a string path, average",
        json: "SELECT count(*), sum(a) FROM (SELECT json_get_str({c}, 's0', 'f1') AS g, \
               round(avg(json_get_int({c}, 's0', 'f0')), 6) AS a FROM {t} GROUP BY 1) AS q",
        promoted: r#"SELECT count(*), sum(a) FROM (SELECT "s0.f1" AS g, round(avg("s0.f0"), 6) AS a FROM {t} GROUP BY 1) AS q"#,
    },
];

/// How one table holds the documents.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    None,
    Standard,
    StandardPositions,
    JsonPath,
    JsonPathPositions,
    JsonTyped,
    JsonPathTyped,
    Promoted,
    PromotedText,
}

/// Every arm, in the order they are built and reported.
const ARMS: [Arm; 9] = [
    Arm::None,
    Arm::Standard,
    Arm::StandardPositions,
    Arm::JsonPath,
    Arm::JsonPathPositions,
    Arm::JsonTyped,
    Arm::JsonPathTyped,
    Arm::Promoted,
    Arm::PromotedText,
];

impl Arm {
    fn label(self) -> &'static str {
        match self {
            Arm::None => "none",
            Arm::Standard => "standard",
            Arm::StandardPositions => "standard_positions",
            Arm::JsonPath => "json_path",
            Arm::JsonPathPositions => "json_path_positions",
            Arm::JsonTyped => "json_typed",
            Arm::JsonPathTyped => "json_path_typed",
            Arm::Promoted => "promoted",
            Arm::PromotedText => "promoted_text",
        }
    }

    fn promoted(self) -> bool {
        matches!(self, Arm::Promoted | Arm::PromotedText)
    }

    /// The schema and indexes the table is created with: the JSON column,
    /// to which a promoted arm's batches add the paths.
    fn create(self) -> (Arc<Schema>, IndexSpec) {
        let schema = Schema::new(vec![Field::new(COLUMN, DataType::LargeUtf8, false)]);
        let spec = match self {
            Arm::None => IndexSpec::new(),
            Arm::JsonPath => IndexSpec::new().fts(FtsField::new(COLUMN).analyzer("json_path")),
            Arm::JsonPathPositions => {
                IndexSpec::new().fts(FtsField::new(COLUMN).analyzer("json_path").positions(true))
            }
            Arm::JsonTyped => IndexSpec::new().json_paths(JsonPaths::new(COLUMN)),
            Arm::JsonPathTyped => IndexSpec::new()
                .fts(FtsField::new(COLUMN).analyzer("json_path"))
                .json_paths(JsonPaths::new(COLUMN)),
            Arm::StandardPositions => IndexSpec::new().fts(FtsField::new(COLUMN).positions(true)),
            Arm::Standard | Arm::Promoted | Arm::PromotedText => IndexSpec::new().fts(COLUMN),
        };
        (Arc::new(schema), spec)
    }

    /// The SQL of `query` on this arm, or `None` for an arm measured for
    /// write and size only.
    fn sql(self, query: &Query) -> Option<String> {
        let template = match self {
            Arm::Standard | Arm::StandardPositions | Arm::JsonPathPositions => return None,
            Arm::None | Arm::JsonPath | Arm::JsonTyped | Arm::JsonPathTyped => query.json,
            Arm::Promoted | Arm::PromotedText => query.promoted,
        };
        Some(template.replace("{t}", TABLE).replace("{c}", COLUMN))
    }
}

/// The arms `INFINO_BENCH_JSON_ARMS` names, or every arm.
fn selected_arms() -> Vec<Arm> {
    let Ok(names) = env::var("INFINO_BENCH_JSON_ARMS") else {
        return ARMS.to_vec();
    };
    let names: Vec<&str> = names.split(',').map(str::trim).collect();
    ARMS.into_iter()
        .filter(|arm| names.contains(&arm.label()))
        .collect()
}

/// A small xorshift generator: deterministic, no dependency. It writes the
/// documents, each with a map keyed by one of `ids` ids when `ids` is not
/// zero.
struct Docs {
    state: u64,
    ids: u64,
}

impl Docs {
    fn new() -> Self {
        Self {
            state: SEED,
            ids: env_usize("INFINO_BENCH_JSON_KEYED_IDS", 0) as u64,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// A number below `bound`.
    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }

    /// A number below `bound`, skewed towards 0.
    fn skewed(&mut self, bound: u64) -> u64 {
        (0..SKEW_DRAWS)
            .map(|_| self.below(bound))
            .min()
            .unwrap_or(0)
    }

    fn word(&mut self) -> &'static str {
        WORDS[self.below(WORDS.len() as u64) as usize]
    }

    /// The leaf of field `field`, as JSON.
    fn leaf(&mut self, field: u64, out: &mut String) {
        match field % FIELD_KINDS {
            0 => {
                let _ = write!(out, "{}", self.below(INT_BOUND));
            }
            4 => out.push_str(if self.below(2) == 0 { "true" } else { "false" }),
            2 => {
                let words =
                    TEXT_LEAF_MIN_WORDS + self.below(TEXT_LEAF_MAX_WORDS - TEXT_LEAF_MIN_WORDS + 1);
                out.push('"');
                for i in 0..words {
                    if i > 0 {
                        out.push(' ');
                    }
                    out.push_str(self.word());
                }
                out.push('"');
            }
            3 => {
                let _ = write!(out, "\"user_{}@example.com\"", self.below(USER_BOUND));
            }
            _ => {
                let _ = write!(out, "\"{} {}\"", self.word(), self.word());
            }
        }
    }

    /// One document.
    fn doc(&mut self) -> String {
        let leaves = MIN_LEAVES + self.below(MAX_LEAVES - MIN_LEAVES + 1);
        let mut sections: BTreeMap<u64, BTreeMap<u64, ()>> = BTreeMap::new();
        for _ in 0..leaves {
            let section = self.skewed(SECTIONS);
            let field = self.skewed(FIELDS);
            sections.entry(section).or_default().insert(field, ());
        }
        let mut out = String::from("{");
        for (i, (section, fields)) in sections.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"s{section}\":{{");
            for (j, field) in fields.keys().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"f{field}\":");
                self.leaf(*field, &mut out);
            }
            out.push('}');
        }
        let items = self.below(MAX_ITEMS + 1);
        if items > 0 {
            out.push_str(",\"items\":[");
            for i in 0..items {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"sku\":\"sku-{}\",\"qty\":{}}}",
                    self.below(USER_BOUND),
                    self.below(INT_BOUND)
                );
            }
            out.push(']');
        }
        if self.ids > 0 {
            let id = self.below(self.ids);
            let _ = write!(out, ",\"by_id\":{{\"id{id}\":{}}}", self.below(INT_BOUND));
        }
        out.push('}');
        out
    }
}

/// Bytes of every file under `dir`.
fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => dir_bytes(&entry.path()),
            Ok(_) => entry.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .sum()
}

/// The file name ending of a superfile.
const SUPERFILE_SUFFIX: &str = ".sf.parquet";
/// The directory the table-level term index is written under.
const TERM_INDEX_DIR: &str = "term-index";

/// A collected table's bytes by section.
#[derive(Default)]
struct Sections {
    data_pages: u64,
    dictionary: u64,
    postings: u64,
    positions: u64,
    fts_other: u64,
    superfile_other: u64,
    /// The typed JSON paths region ([`JsonPaths`]).
    paths: u64,
    term_index: u64,
    other: u64,
    /// The full-text bytes by kind of term ([`TERM_KIND_LABELS`]).
    kinds: Vec<KindBytes>,
}

/// One kind of term's full-text bytes, summed over a table's superfiles.
#[derive(Default)]
struct KindBytes {
    label: &'static str,
    terms: u64,
    postings: u64,
    key_bytes: u64,
    postings_bytes: u64,
    positions_bytes: u64,
}

impl Sections {
    fn total(&self) -> u64 {
        self.data_pages
            + self.dictionary
            + self.postings
            + self.positions
            + self.fts_other
            + self.superfile_other
            + self.paths
            + self.term_index
            + self.other
    }
}

/// Every file under `dir`.
fn files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .flat_map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => files(&entry.path()),
            Ok(_) => vec![entry.path()],
            Err(_) => Vec::new(),
        })
        .collect()
}

/// Optimize's options: the defaults, or a compaction to the target size in
/// `INFINO_BENCH_JSON_TARGET_MB`.
fn optimize_options() -> OptimizeOptions {
    match env_usize("INFINO_BENCH_JSON_TARGET_MB", 0) as u64 {
        0 => OptimizeOptions::default(),
        mb => OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: mb,
            max_merge_input_mb: 2 * mb,
            ..CompactionSettings::default()
        }),
    }
}

/// `dir`'s bytes by section: each superfile through its size report, the
/// term index by its directory, and the rest as other.
fn sections(dir: &Path) -> Sections {
    let mut out = Sections {
        kinds: TERM_KIND_LABELS
            .iter()
            .map(|&label| KindBytes {
                label,
                ..KindBytes::default()
            })
            .collect(),
        ..Sections::default()
    };
    for path in files(dir) {
        let len = fs::metadata(&path).map_or(0, |m| m.len());
        let name = path.to_string_lossy();
        if name.ends_with(SUPERFILE_SUFFIX) {
            let bytes = Bytes::from(fs::read(&path).expect("read superfile"));
            let paths = read_kv_metadata(&bytes)
                .expect("superfile metadata")
                .get(kv::PATHS_LENGTH)
                .map_or(0, |len| len.parse::<u64>().expect("a length"));
            let report = SuperfileReader::open(bytes)
                .expect("open superfile")
                .size_breakdown()
                .expect("size report")
                .expect("a resident superfile");
            out.data_pages += report.row_group_bytes;
            out.paths += paths;
            out.superfile_other +=
                report.total_bytes - report.row_group_bytes - report.fts_bytes - paths;
            if let Some(fts) = &report.fts {
                out.dictionary += fts.dict_bytes;
                out.postings += fts.postings_region_bytes;
                out.positions += fts.positions_region_bytes;
                out.fts_other += report.fts_bytes
                    - fts.dict_bytes
                    - fts.postings_region_bytes
                    - fts.positions_region_bytes;
                for column in &fts.columns {
                    for (sum, kind) in out.kinds.iter_mut().zip(&column.kinds) {
                        sum.terms += kind.terms;
                        sum.postings += kind.postings;
                        sum.key_bytes += kind.key_bytes;
                        sum.postings_bytes += kind.postings_region_bytes();
                        sum.positions_bytes += kind.positions_bytes;
                    }
                }
            }
        } else if path.components().any(|c| c.as_os_str() == TERM_INDEX_DIR) {
            out.term_index += len;
        } else {
            out.other += len;
        }
    }
    out
}

/// The peak resident memory of this process while it runs, sampled on a
/// thread through the engine's own reading (which macOS and Linux both
/// give).
struct PeakRss {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    sampler: JoinHandle<()>,
}

impl PeakRss {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(process_rss_bytes()));
        let sampler = {
            let (stop, peak) = (Arc::clone(&stop), Arc::clone(&peak));
            thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    peak.fetch_max(process_rss_bytes(), Ordering::Relaxed);
                    thread::sleep(RSS_SAMPLE_EVERY);
                }
            })
        };
        Self {
            stop,
            peak,
            sampler,
        }
    }

    /// The peak, in bytes, after one last sample.
    fn stop(self) -> u64 {
        self.stop.store(true, Ordering::Release);
        self.sampler.join().expect("rss sampler");
        self.peak
            .fetch_max(process_rss_bytes(), Ordering::Relaxed)
            .max(process_rss_bytes())
    }
}

/// A built table; its directory lives as long as it does.
struct Built {
    arm: Arm,
    dir: TempDir,
    /// Wall time of the appends, the text's generation and mapping apart.
    append: Duration,
    /// Wall time of the optimize to settled.
    optimize: Duration,
    /// Wall time of mapping the documents to Arrow (a promoted arm's own
    /// step before its appends).
    flatten: Duration,
    /// Peak resident memory of the process during the write, and how much
    /// above its resident memory before the write that is, in bytes.
    peak_memory: u64,
    added_memory: u64,
    /// Columns the table ends with.
    columns: usize,
    /// What the field cap did, when it refused a batch.
    cap_note: Option<String>,
    /// Bytes on disk right after the build.
    bytes: u64,
    /// The bytes by section after a garbage collection.
    sections: Sections,
}

impl Built {
    fn connect(&self) -> Connection {
        connect(self.dir.path().to_str().expect("utf8 path")).expect("connect")
    }
}

/// Mean words (whitespace-separated runs) of `column`'s non-null values, or
/// `None` for a column that holds no text.
fn mean_words(column: &dyn Array) -> Option<f64> {
    let strings = column.as_any().downcast_ref::<LargeStringArray>()?;
    let (words, values) = strings
        .iter()
        .flatten()
        .fold((0usize, 0usize), |(words, values), s| {
            (words + s.split_whitespace().count(), values + 1)
        });
    (values > 0).then(|| words as f64 / values as f64)
}

/// `mapped` (a promoted batch) with the JSON column `docs` beside it, and
/// under `promoted_text` a `standard` index asked of each text column the
/// table does not have yet.
fn promoted_batch(
    arm: Arm,
    mapped: RecordBatch,
    docs: &[String],
    table: &TableSchema,
) -> RecordBatch {
    let mut fields = Vec::with_capacity(mapped.num_columns() + 1);
    let mut columns = Vec::with_capacity(mapped.num_columns() + 1);
    for (field, column) in mapped.schema().fields().iter().zip(mapped.columns()) {
        if field.name() == COLUMN {
            continue;
        }
        let mut field = field.as_ref().clone();
        let is_text = mean_words(column.as_ref()).is_some_and(|words| words >= TEXT_MIN_WORDS);
        if arm == Arm::PromotedText && is_text && table.id_of(field.name()).is_none() {
            let mut metadata = field.metadata().clone();
            metadata.insert(INDEX_META_KEY.to_owned(), STANDARD_INDEX_JSON.to_owned());
            field = field.with_metadata(metadata);
        }
        fields.push(field);
        columns.push(Arc::clone(column));
    }
    fields.push(Field::new(COLUMN, DataType::LargeUtf8, false));
    columns.push(Arc::new(LargeStringArray::from_iter_values(
        docs.iter().map(String::as_str),
    )));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).expect("promoted batch")
}

/// Map `docs` to a promoted batch under the table's schema, raising the
/// field cap to the engine's most if it refuses them, and noting that in
/// `cap_note`.
fn map_promoted(
    arm: Arm,
    conn: &Connection,
    docs: &[String],
    cap_note: &mut Option<String>,
) -> RecordBatch {
    let rows: Vec<Value> = docs
        .iter()
        .map(|doc| serde_json::from_str(doc).expect("a generated document parses"))
        .collect();
    let mut schema = conn.schema(TABLE).expect("schema");
    let mapped = match rows_to_batch(&rows, &schema) {
        Ok(mapped) => mapped,
        Err(SchemaError::FieldCapExceeded {
            cap,
            current,
            fields,
        }) => {
            let note = format!(
                "the field cap of {cap} refused a batch adding {} columns to {current}; \
                 raised to {MAX_MAX_FIELDS}",
                fields.len()
            );
            eprintln!("[json-path] {}: {note}", arm.label());
            *cap_note = Some(note);
            let patch = SchemaPatch::from(&schema).with_max_fields(MAX_MAX_FIELDS);
            schema = conn
                .apply_schema(TABLE, &patch, None)
                .expect("raise the field cap");
            rows_to_batch(&rows, &schema).expect("map under the raised cap")
        }
        Err(e) => panic!("{}: mapping the documents: {e}", arm.label()),
    };
    promoted_batch(arm, mapped, docs, &schema)
}

/// Build `arm`'s table of `n_docs` documents: the write's wall times and
/// memory, its columns, and the bytes it holds.
fn build(arm: Arm, n_docs: usize) -> Built {
    let dir = TempDir::new().expect("table dir");
    let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
    let (schema, spec) = arm.create();
    let table = conn
        .create_table(TABLE, Arc::clone(&schema), spec)
        .expect("create table");
    let mut docs = Docs::new();
    let mut append = Duration::ZERO;
    let mut flatten = Duration::ZERO;
    let mut cap_note = None;
    purge_allocator();
    let base_memory = process_rss_bytes();
    let sampler = PeakRss::start();
    let mut left = n_docs;
    while left > 0 {
        let n = left.min(APPEND_DOCS);
        left -= n;
        let chunk: Vec<String> = (0..n).map(|_| docs.doc()).collect();
        let batch = if arm.promoted() {
            let mapping = Instant::now();
            let batch = map_promoted(arm, &conn, &chunk, &mut cap_note);
            flatten += mapping.elapsed();
            batch
        } else {
            let column = LargeStringArray::from_iter_values(chunk.iter().map(String::as_str));
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(column)]).expect("batch")
        };
        let appending = Instant::now();
        table.append(&batch, None).expect("append");
        append += appending.elapsed();
    }
    let optimizing = Instant::now();
    table.optimize(&optimize_options()).expect("optimize");
    let optimize = optimizing.elapsed();
    let peak_memory = sampler.stop();
    let added_memory = peak_memory.saturating_sub(base_memory);
    let columns = conn.schema(TABLE).expect("schema").fields().len();
    let bytes = dir_bytes(dir.path());
    table.gc(Duration::ZERO).expect("gc");
    let sections = sections(dir.path());
    Built {
        arm,
        dir,
        append,
        optimize,
        flatten,
        peak_memory,
        added_memory,
        columns,
        cap_note,
        bytes,
        sections,
    }
}

/// The one value `sql` returns on `conn`: a count, or an average to
/// [`AVG_DECIMALS`] places.
fn answer(conn: &Connection, sql: &str) -> String {
    let batches = conn.query_sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let column = batches
        .iter()
        .find(|b| b.num_rows() > 0)
        .unwrap_or_else(|| panic!("{sql}: no row"))
        .column(0);
    if column.is_null(0) {
        return "null".to_owned();
    }
    if let Some(counts) = column.as_any().downcast_ref::<Int64Array>() {
        return counts.value(0).to_string();
    }
    let averages = column
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap_or_else(|| panic!("{sql}: a count or an average"));
    format!("{:.*}", AVG_DECIMALS, averages.value(0))
}

/// One query's latencies (ns) on one table, and its answer.
struct Timed {
    warm: f64,
    cold: f64,
    answer: String,
    /// The superfiles the table holds, and those the prune kept.
    considered: u64,
    kept: u64,
}

/// Time `sql` on `built`: warm on one connection, cold on fresh ones.
fn time_query(built: &Built, sql: &str, warm_iters: usize, cold_iters: usize) -> Timed {
    let mut cold = Vec::with_capacity(cold_iters);
    let mut first = String::new();
    for _ in 0..cold_iters {
        let conn = built.connect();
        let started = Instant::now();
        first = black_box(answer(&conn, sql));
        cold.push(started.elapsed());
    }
    let conn = built.connect();
    answer(&conn, sql);
    let mut warm = Vec::with_capacity(warm_iters);
    for _ in 0..warm_iters {
        let started = Instant::now();
        black_box(answer(&conn, sql));
        warm.push(started.elapsed());
    }
    let (_, stats) = with_op_stats(|| answer(&conn, sql));
    Timed {
        warm: percentile(&mut warm, P50).as_secs_f64() * NS_PER_SEC,
        cold: percentile(&mut cold, P50).as_secs_f64() * NS_PER_SEC,
        answer: first,
        considered: stats.superfiles_considered,
        kept: stats.presence_pruning_survived,
    }
}

/// `bytes` as a MiB cell.
fn mib_cell(bytes: u64) -> Cell {
    let m = bytes as f64 / BYTES_PER_MIB;
    metric(m, format!("{m:.1} MiB"), Better::Lower)
}

/// Run the diagnostic.
pub fn run() {
    let n_docs = env_usize("INFINO_BENCH_JSON_DOCS", DEFAULT_DOCS).max(1);
    let warm_iters = env_usize("INFINO_DIAG_QUERY_ITERS", DEFAULT_QUERY_ITERS).max(1);
    let cold_iters = env_usize("INFINO_DIAG_COLD_ITERS", DEFAULT_COLD_ITERS).max(1);
    let arms = selected_arms();
    let mut sample = Docs::new();
    let sampled: Vec<String> = (0..APPEND_DOCS.min(n_docs)).map(|_| sample.doc()).collect();
    let avg_bytes = sampled.iter().map(String::len).sum::<usize>() / sampled.len();
    eprintln!(
        "[json-path] {} documents, about {avg_bytes} bytes each",
        fmt_count(n_docs)
    );

    let mut write_rows: Vec<Vec<Cell>> = Vec::new();
    let mut section_rows: Vec<Vec<Cell>> = Vec::new();
    let mut kind_rows: Vec<Vec<Cell>> = Vec::new();
    let mut built = Vec::new();
    for arm in arms {
        let table = build(arm, n_docs);
        let write = table.append + table.optimize;
        let docs_per_s = n_docs as f64 / write.as_secs_f64();
        let s = &table.sections;
        eprintln!(
            "[json-path] {}: {} columns, append {}, optimize {}, {docs_per_s:.0} docs/s, \
             mapping {}, peak write memory {:.0} MiB ({:.0} MiB above the start), \
             {:.1} MiB on disk, {:.1} MiB collected: \
             data pages {:.1}, superfile metadata {:.1}, typed paths {:.1}, dictionary {:.1}, \
             postings {:.1}, positions {:.1}, other full-text {:.1}, term index {:.1}, rest {:.1}",
            arm.label(),
            table.columns,
            fmt_time(table.append.as_secs_f64() * NS_PER_SEC),
            fmt_time(table.optimize.as_secs_f64() * NS_PER_SEC),
            fmt_time(table.flatten.as_secs_f64() * NS_PER_SEC),
            table.peak_memory as f64 / BYTES_PER_MIB,
            table.added_memory as f64 / BYTES_PER_MIB,
            table.bytes as f64 / BYTES_PER_MIB,
            s.total() as f64 / BYTES_PER_MIB,
            s.data_pages as f64 / BYTES_PER_MIB,
            s.superfile_other as f64 / BYTES_PER_MIB,
            s.paths as f64 / BYTES_PER_MIB,
            s.dictionary as f64 / BYTES_PER_MIB,
            s.postings as f64 / BYTES_PER_MIB,
            s.positions as f64 / BYTES_PER_MIB,
            s.fts_other as f64 / BYTES_PER_MIB,
            s.term_index as f64 / BYTES_PER_MIB,
            s.other as f64 / BYTES_PER_MIB,
        );
        write_rows.push(vec![
            text(arm.label()),
            text(fmt_count(table.columns)),
            metric(
                table.append.as_secs_f64() * NS_PER_SEC,
                fmt_time(table.append.as_secs_f64() * NS_PER_SEC),
                Better::Lower,
            ),
            metric(
                table.optimize.as_secs_f64() * NS_PER_SEC,
                fmt_time(table.optimize.as_secs_f64() * NS_PER_SEC),
                Better::Lower,
            ),
            metric(docs_per_s, format!("{docs_per_s:.0}"), Better::Higher),
            text(fmt_time(table.flatten.as_secs_f64() * NS_PER_SEC)),
            mib_cell(table.peak_memory),
            mib_cell(table.added_memory),
            text(table.cap_note.clone().unwrap_or_else(|| "-".to_owned())),
        ]);
        section_rows.push(vec![
            text(arm.label()),
            mib_cell(table.bytes),
            mib_cell(s.total()),
            mib_cell(s.data_pages),
            mib_cell(s.superfile_other),
            mib_cell(s.paths),
            mib_cell(s.dictionary),
            mib_cell(s.postings),
            mib_cell(s.positions),
            mib_cell(s.fts_other),
            mib_cell(s.term_index),
            mib_cell(s.other),
        ]);
        for kind in s.kinds.iter().filter(|k| k.terms > 0) {
            eprintln!(
                "[json-path] {}: {}: {} terms, {} postings, key {:.1} MiB, postings {:.1} MiB, \
                 positions {:.1} MiB",
                arm.label(),
                kind.label,
                fmt_count(kind.terms as usize),
                fmt_count(kind.postings as usize),
                kind.key_bytes as f64 / BYTES_PER_MIB,
                kind.postings_bytes as f64 / BYTES_PER_MIB,
                kind.positions_bytes as f64 / BYTES_PER_MIB,
            );
            kind_rows.push(vec![
                text(arm.label()),
                text(kind.label),
                text(fmt_count(kind.terms as usize)),
                text(fmt_count(kind.postings as usize)),
                mib_cell(kind.key_bytes),
                mib_cell(kind.postings_bytes),
                mib_cell(kind.positions_bytes),
            ]);
        }
        built.push(table);
    }

    let size_only = env::var("INFINO_BENCH_JSON_SIZE_ONLY").is_ok_and(|v| v == "1");
    let queries: &[Query] = if size_only { &[] } else { &QUERIES };
    let mut query_rows: Vec<Vec<Cell>> = Vec::new();
    for query in queries {
        let mut expected: Option<String> = None;
        for table in &built {
            let Some(sql) = table.arm.sql(query) else {
                continue;
            };
            let timed = time_query(table, &sql, warm_iters, cold_iters);
            let want = expected.get_or_insert_with(|| timed.answer.clone());
            assert_eq!(
                &timed.answer,
                want,
                "{}: {} answers differently",
                query.label,
                table.arm.label()
            );
            eprintln!(
                "[json-path] {}: {}: {}, warm {}, cold {}, superfiles kept {} of {}",
                query.label,
                table.arm.label(),
                timed.answer,
                fmt_time(timed.warm),
                fmt_time(timed.cold),
                timed.kept,
                timed.considered
            );
            query_rows.push(vec![
                text(query.label),
                text(table.arm.label()),
                text(timed.answer),
                metric(timed.warm, fmt_time(timed.warm), Better::Lower),
                metric(timed.cold, fmt_time(timed.cold), Better::Lower),
                text(format!("{} of {}", timed.kept, timed.considered)),
            ]);
        }
    }

    let mut report = Report::load("json-path");
    report.emit(&Section {
        anchor: "bench/diagnostic/json-path".into(),
        title: "A JSON column indexed by path, and promoted to columns".into(),
        note: format!(
            "{} synthetic open-ended JSON documents (about {avg_bytes} bytes, 10 to 200 \
             leaves each, over {} leaf paths of which a few are common and most rare), \
             appended in {}-document batches and optimized. Write time is the appends and \
             the optimize; mapping is a promoted arm's conversion of the documents to \
             Arrow, not counted in it. Peak write memory is the process's peak resident \
             memory during the write, and above the start how far that is over its resident \
             memory before it; an arm run alone in its process measures its own write. \
             Sizes are on disk right after the build, then by section after a garbage \
             collection with no safety gap. Queries: none and json_path run the \
             JSON functions, the promoted arms the same predicate on their columns; every \
             arm returned the same answer. Warm: median of {warm_iters} runs after one \
             untimed run. Cold: median of {cold_iters} first runs, each on a fresh \
             connection (local files).",
            fmt_count(n_docs),
            fmt_count((SECTIONS * FIELDS) as usize),
            fmt_count(APPEND_DOCS)
        ),
        blocks: vec![
            Block {
                subtitle: "Write".into(),
                headers: vec![
                    "Arm".into(),
                    "Columns".into(),
                    "Append".into(),
                    "Optimize".into(),
                    "Docs/s".into(),
                    "Mapping".into(),
                    "Peak write memory".into(),
                    "Above the start".into(),
                    "Field cap".into(),
                ],
                rows: write_rows,
            },
            Block {
                subtitle: "Size".into(),
                headers: vec![
                    "Arm".into(),
                    "On disk".into(),
                    "Collected".into(),
                    "Data pages".into(),
                    "Superfile metadata".into(),
                    "Typed paths".into(),
                    "Dictionary".into(),
                    "Postings".into(),
                    "Positions".into(),
                    "Other full-text".into(),
                    "Term index".into(),
                    "Rest".into(),
                ],
                rows: section_rows,
            },
            Block {
                subtitle: "Full-text bytes by kind of term (summed over superfiles)".into(),
                headers: vec![
                    "Arm".into(),
                    "Kind".into(),
                    "Terms".into(),
                    "Postings".into(),
                    "Key bytes".into(),
                    "Postings bytes".into(),
                    "Positions bytes".into(),
                ],
                rows: kind_rows,
            },
            Block {
                subtitle: "Queries".into(),
                headers: vec![
                    "Query".into(),
                    "Arm".into(),
                    "Answer".into(),
                    "Warm".into(),
                    "Cold".into(),
                    "Superfiles kept".into(),
                ],
                rows: query_rows,
            },
        ],
    });
    report.save();
}
