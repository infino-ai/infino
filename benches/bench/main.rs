// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The single Infino benchmark binary.
//!
//! Everything is selected by positional tokens after `cargo bench --`.
//! A bare `cargo bench` is identical to `cargo bench -- all`.
//!
//! ```text
//! cargo bench                              # everything, all phases
//! cargo bench -- all                       # same as above
//! cargo bench -- supertable                # all 3 supertable modalities
//! cargo bench -- superfile                 # all 3 superfile modalities
//! cargo bench -- superfile fts             # one cell
//! cargo bench -- supertable sql warm       # one cell, one phase
//! cargo bench -- supertable vector build cold
//!
//! # Diagnostics (standalone programs, same binary):
//! cargo bench -- diagnostic              # all ten
//! cargo bench -- diagnostic scale        # a subset, grouped
//! cargo bench -- tombstone               # bare names also work
//!
//! # Prepared datasets (supertable, real object store only):
//! cargo bench -- dataset prepare datasets/bench-10m          # ingest + sidecar
//! cargo bench -- dataset bench   datasets/bench-10m vector   # read phases only
//! cargo bench -- dataset run     datasets/bench-10m          # prepare if absent, then bench
//! ```
//!
//! Token vocabulary:
//!   tier        : `superfile` | `supertable`        (omitted => both)
//!   modality    : `fts` | `vector` | `sql`          (omitted => all three)
//!   phase       : `build` | `warm` | `cold` | `quality` | `search` (= warm+cold+quality)
//!                 (`quality` = FTS BM25 top-k parity vs a textbook oracle;
//!                 the two fts cells only, other cells ignore it)
//!                 (omitted => every phase)
//!   `all`       : explicit "every tier × modality × phase" (the default).
//!                 Matrix only — diagnostics are NEVER implied by `all` or
//!                 by a bare `cargo bench`.
//!   diagnostic  : `scale` | `tombstone` | `update` | `sql-diag` | `fts-diag` | `fts-merge` | `object-store` | `concurrent` | `disk-warm` | `write-diag` | `filtered-vector` | `wide-sparse` | `wide-statements` | `null-prune` | `hybrid-optimize` | `stats-deletes` | `fts-fields` | `commit-contention` | `commit-latency`,
//!                 by name, or grouped under the `diagnostic` keyword —
//!                 `cargo bench -- diagnostic` runs all ten,
//!                 `cargo bench -- diagnostic scale tombstone` a subset.
//!                 `filtered-vector` (builds 1M-row tables), `wide-sparse`
//!                 (a 2 500-column table), `wide-statements`, `null-prune`, `hybrid-optimize`, `stats-deletes`,
//!                 `fts-fields`, `commit-contention` and `commit-latency`
//!                 run by name only.
//!
//! The matrix tests run = (selected tiers) × (selected modalities).
//!
//! Scale (`INFINO_BENCH_SUPERFILE_DOCS`, `INFINO_BENCH_SUPERTABLE_DOCS` —
//! plain integers) and object-store backend (`INFINO_BENCH_STORE`) are env
//! knobs.

use infino_bench_utils::{corpus, supertable::Phases};
use tracing_subscriber::{EnvFilter, fmt::format::FmtSpan};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tier {
    Superfile,
    Supertable,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Modality {
    Fts,
    Vector,
    Sql,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Diagnostic {
    Scale,
    Tombstone,
    Update,
    SqlDiag,
    FtsDiag,
    FtsMerge,
    ObjectStore,
    Concurrent,
    CommitContention,
    CommitLatency,
    DiskWarm,
    RecallWhileIngest,
    WriteDiag,
    FilteredVector,
    WideSparse,
    WideStatements,
    NullPrune,
    HybridOptimize,
    StatsDeletes,
    FtsFields,
    Analyzers,
    JsonPath,
}

impl Diagnostic {
    fn label(self) -> &'static str {
        match self {
            Diagnostic::Scale => "scale",
            Diagnostic::Tombstone => "tombstone",
            Diagnostic::Update => "update",
            Diagnostic::SqlDiag => "sql-diag",
            Diagnostic::FtsDiag => "fts-diag",
            Diagnostic::FtsMerge => "fts-merge",
            Diagnostic::ObjectStore => "object-store",
            Diagnostic::Concurrent => "concurrent",
            Diagnostic::CommitContention => "commit-contention",
            Diagnostic::CommitLatency => "commit-latency",
            Diagnostic::DiskWarm => "disk-warm",
            Diagnostic::RecallWhileIngest => "recall_while_ingest",
            Diagnostic::WriteDiag => "write-diag",
            Diagnostic::FilteredVector => "filtered-vector",
            Diagnostic::WideSparse => "wide-sparse",
            Diagnostic::WideStatements => "wide-statements",
            Diagnostic::NullPrune => "null-prune",
            Diagnostic::HybridOptimize => "hybrid-optimize",
            Diagnostic::StatsDeletes => "stats-deletes",
            Diagnostic::FtsFields => "fts-fields",
            Diagnostic::Analyzers => "analyzers",
            Diagnostic::JsonPath => "json-path",
        }
    }

    fn run(self) {
        match self {
            Diagnostic::Scale => infino_bench_utils::scale::run(),
            Diagnostic::Tombstone => infino_bench_utils::tombstone_overhead::run(),
            Diagnostic::Update => infino_bench_utils::supertable_update::run(),
            Diagnostic::SqlDiag => infino_bench_utils::sql_diag::run(),
            Diagnostic::FtsDiag => infino_bench_utils::fts_diag::run(),
            Diagnostic::FtsMerge => infino_bench_utils::fts_merge::run(),
            Diagnostic::ObjectStore => infino_bench_utils::unified_object_store::run(),
            Diagnostic::Concurrent => infino_bench_utils::concurrent::run(),
            Diagnostic::CommitContention => infino_bench_utils::commit_contention::run(),
            Diagnostic::CommitLatency => infino_bench_utils::commit_latency::run(),
            Diagnostic::DiskWarm => {
                #[cfg(target_os = "linux")]
                infino_bench_utils::disk_warm::run();
                #[cfg(not(target_os = "linux"))]
                eprintln!(
                    "disk-warm diagnostic needs /proc/self/io and posix_fadvise \
                     (Linux-only); skipping on this platform"
                );
            }
            Diagnostic::RecallWhileIngest => infino_bench_utils::recall_while_ingest::run(),
            Diagnostic::WriteDiag => infino_bench_utils::write_diag::run(),
            Diagnostic::FilteredVector => infino_bench_utils::filtered_vector::run(),
            Diagnostic::WideSparse => infino_bench_utils::wide_sparse::run(),
            Diagnostic::WideStatements => infino_bench_utils::wide_statements::run(),
            Diagnostic::NullPrune => infino_bench_utils::null_prune::run(),
            Diagnostic::HybridOptimize => infino_bench_utils::hybrid_optimize::run(),
            Diagnostic::StatsDeletes => infino_bench_utils::stats_deletes::run(),
            Diagnostic::FtsFields => infino_bench_utils::fts_fields::run(),
            Diagnostic::Analyzers => infino_bench_utils::analyzers::run(),
            Diagnostic::JsonPath => infino_bench_utils::json_path::run(),
        }
    }
}

impl Tier {
    fn token(self) -> &'static str {
        match self {
            Tier::Superfile => "superfile",
            Tier::Supertable => "supertable",
        }
    }
}

impl Modality {
    fn token(self) -> &'static str {
        match self {
            Modality::Fts => "fts",
            Modality::Vector => "vector",
            Modality::Sql => "sql",
        }
    }
}

fn run_cell(tier: Tier, modality: Modality, phases: Phases) {
    let label = format!("{}_{}", tier.token(), modality.token());
    eprintln!(
        "[bench] === {label} (build={}, warm={}, cold={}, quality={}) ===",
        phases.build, phases.warm, phases.cold, phases.quality
    );
    match (tier, modality) {
        (Tier::Superfile, Modality::Fts) => infino_bench_utils::superfile::fts::run(phases),
        (Tier::Superfile, Modality::Vector) => infino_bench_utils::superfile::vector::run(phases),
        (Tier::Superfile, Modality::Sql) => infino_bench_utils::superfile::sql::run(phases),
        (Tier::Supertable, Modality::Fts) => infino_bench_utils::supertable::fts::run(phases),
        (Tier::Supertable, Modality::Vector) => infino_bench_utils::supertable::vector::run(phases),
        (Tier::Supertable, Modality::Sql) => infino_bench_utils::supertable::sql::run(phases),
    }
}

/// Run one cell in a fresh child process (re-exec of this binary with
/// exactly that cell's selectors). Multi-cell runs MUST isolate cells:
/// RSS is per-process, and a cell that runs after another inherits its
/// predecessors' residue — measured at 1M docs, the supertable FTS
/// cell reported ~9 GiB when run after the three superfile cells vs
/// ~1.1 GiB in a process of its own. Allocator purges don't fully
/// return that residue; a process boundary does, by construction.
///
/// Stdio is inherited so logs and README updates behave exactly as
/// inline; the per-cell report JSON is written by the child. Fails
/// fast on a non-zero child exit.
fn run_cell_in_child(tier: Tier, modality: Modality, phases: Phases, phase_selected: bool) {
    let exe = std::env::current_exe().expect("bench binary path");
    let mut cmd = std::process::Command::new(exe);
    cmd.arg(tier.token()).arg(modality.token());
    if phase_selected {
        if phases.build {
            cmd.arg("build");
        }
        if phases.warm {
            cmd.arg("warm");
        }
        if phases.cold {
            cmd.arg("cold");
        }
        if phases.quality {
            cmd.arg("quality");
        }
    }
    // The corpus selector is process-wide state installed from the
    // arguments, so a child that did not receive it would silently run
    // the default corpus under the parent's label.
    for arg in std::env::args().skip(1) {
        if arg.starts_with("corpus=") || arg.starts_with("corpus-dir=") {
            cmd.arg(arg);
        }
    }
    let status = cmd.status().expect("spawn bench cell child");
    if !status.success() {
        eprintln!(
            "[bench] cell {}_{} failed with {status}",
            tier.token(),
            modality.token()
        );
        std::process::exit(status.code().unwrap_or(1));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DatasetVerb {
    Prepare,
    Bench,
    Run,
}

fn dataset_usage_and_exit(code: i32) -> ! {
    eprintln!(
        "Usage:\n  cargo bench -- dataset <prepare|bench|run> <prefix> [fts|vector|sql ...] [warm|cold|quality|search]\n\
         \n\
         prepare : ingest the corpus to <prefix> and write the sidecar (fails if already there)\n\
         bench   : open the dataset at <prefix> and run the read phases (fails if absent)\n\
         run     : prepare if absent, then bench\n\
         \n\
         Modality defaults to all three; phase (bench/run only) defaults to search (warm+cold).\n\
         Doc count: INFINO_BENCH_SUPERTABLE_DOCS. Store: INFINO_BENCH_STORE (rustfs | s3 | azure).\n"
    );
    std::process::exit(code);
}

fn ingest_modality(m: Modality) -> infino_bench_utils::ingest::supertable::Modality {
    use infino_bench_utils::ingest::supertable::Modality as M;
    match m {
        Modality::Fts => M::Fts,
        Modality::Vector => M::Vector,
        Modality::Sql => M::Sql,
    }
}

/// `dataset <verb> <prefix> [modality ...] [phase ...]` — prepare a reusable
/// dataset on object storage, benchmark an existing one, or both.
fn run_dataset_command(tokens: &[String]) {
    use infino_bench_utils::{dataset, ingest::supertable as ingest, tiers};

    let verb = match tokens.first().map(String::as_str) {
        Some("prepare") => DatasetVerb::Prepare,
        Some("bench") => DatasetVerb::Bench,
        Some("run") => DatasetVerb::Run,
        _ => dataset_usage_and_exit(2),
    };
    let mut prefix: Option<&str> = None;
    let mut modalities: Vec<Modality> = Vec::new();
    let (mut warm, mut cold, mut quality) = (false, false, false);
    for tok in &tokens[1..] {
        match tok.as_str() {
            "fts" if !modalities.contains(&Modality::Fts) => modalities.push(Modality::Fts),
            "vector" if !modalities.contains(&Modality::Vector) => {
                modalities.push(Modality::Vector)
            }
            "sql" if !modalities.contains(&Modality::Sql) => modalities.push(Modality::Sql),
            "fts" | "vector" | "sql" => {}
            "warm" => warm = true,
            "cold" => cold = true,
            "quality" => quality = true,
            "search" => {
                warm = true;
                cold = true;
                quality = true;
            }
            other if prefix.is_none() => prefix = Some(other),
            other => {
                eprintln!("[dataset] unexpected token {other:?}");
                dataset_usage_and_exit(2);
            }
        }
    }
    let Some(prefix) = prefix else {
        dataset_usage_and_exit(2)
    };
    if let Err(reason) = tiers::supertable_backend_check() {
        eprintln!("[dataset] {reason}");
        std::process::exit(2);
    }
    dataset::set_prefix(prefix);
    if modalities.is_empty() {
        modalities = vec![Modality::Fts, Modality::Vector, Modality::Sql];
    }
    if !(warm || cold || quality) {
        warm = true;
        cold = true;
        quality = true;
    }

    for &m in &modalities {
        let dir = ingest_modality(m).dataset_dir();
        let exists = ingest::dataset_exists(ingest_modality(m));
        let phases = match (verb, exists) {
            (DatasetVerb::Prepare, true) => {
                eprintln!(
                    "[dataset] {prefix}/{dir} already exists — bench it or pick a new prefix"
                );
                std::process::exit(1);
            }
            (DatasetVerb::Bench, false) => {
                eprintln!("[dataset] {prefix}/{dir} not found — prepare it first");
                std::process::exit(1);
            }
            (DatasetVerb::Prepare, false) => Phases {
                build: true,
                warm: false,
                cold: false,
                quality: false,
            },
            (DatasetVerb::Bench, true) => Phases {
                build: false,
                warm,
                cold,
                quality,
            },
            (DatasetVerb::Run, exists) => {
                if exists {
                    eprintln!("[dataset] {prefix}/{dir} exists — skipping prepare");
                }
                Phases {
                    build: !exists,
                    warm,
                    cold,
                    quality,
                }
            }
        };
        run_cell(Tier::Supertable, m, phases);
    }
}

fn print_usage_and_exit(code: i32) -> ! {
    eprintln!(
        "Usage:\n  cargo bench -- [tier] [modality] [phase ...]\n  cargo bench -- <diagnostic>\n\
         \x20 cargo bench -- dataset <prepare|bench|run> <prefix> [modality ...] [phase]\n\
         \n\
         Tier      : superfile | supertable        (omitted => both)\n\
         Modality  : fts | vector | sql            (omitted => all three)\n\
         Phase     : build | warm | cold | quality | search  (search = warm+cold+quality; omitted => all;\n\
         \x20           quality = FTS BM25 parity vs a textbook oracle, the two fts cells only)\n\
         all       : every tier x modality x phase (the default for a bare\n\
         \x20           `cargo bench`); matrix only — never implies diagnostics\n\
         Diagnostic: scale | tombstone | update | sql-diag | fts-diag | fts-merge | object-store | concurrent | disk-warm | recall_while_ingest | filtered-vector | wide-sparse | wide-statements | null-prune | hybrid-optimize | stats-deletes | fts-fields | commit-contention | commit-latency,\n\
         \x20           or `diagnostic` for the grouped set / `diagnostic <names>` for a subset\n\
         \n\
         corpus=<spec>     : corpus source. Default: `realistic` for the two fts\n\
         \x20                   cells, `synthetic` for every other cell. Vector cells\n\
         \x20                   always consume it; supertable fts/sql consume its\n\
         \x20                   text (the dataset must carry a text column); the\n\
         \x20                   superfile sql cell ingests its schema; superfile\n\
         \x20                   fts takes only the two generated flavours.\n\
         \x20   synthetic          seeded planted-cluster generator, uniform text\n\
         \x20                      (200 tokens/doc from a closed 10K vocabulary)\n\
         \x20   realistic          the same generator with text calibrated to real\n\
         \x20                      articles (log-normal lengths, open vocabulary)\n\
         \x20   annb:<slug>        published ann-benchmarks dataset; ships official\n\
         \x20                      queries + top-k neighbours (glove-100-angular,\n\
         \x20                      sift-128-euclidean, deep-image-96-angular, ...)\n\
         \x20   hf:<owner/repo>    Hugging Face parquet dataset; real embeddings at\n\
         \x20                      scale, ground truth computed from the ingested rows\n\
         \x20   parquet:<dir>      local directory of *.parquet shards, read in\n\
         \x20                      name order (no download)\n\
         corpus-dir=<path> : where downloadable corpora are staged\n\
         \n\
         Examples:\n\
         \x20 cargo bench\n\
         \x20 cargo bench -- supertable\n\
         \x20 cargo bench -- superfile fts\n\
         \x20 cargo bench -- supertable sql warm\n\
         \x20 cargo bench -- tombstone\n\
         \x20 cargo bench -- supertable vector corpus=annb:glove-100-angular corpus-dir=/data/annb\n"
    );
    std::process::exit(code);
}

struct Selection {
    tiers: Vec<Tier>,
    modalities: Vec<Modality>,
    phases: Phases,
    diagnostics: Vec<Diagnostic>,
    /// Explicit `all` token.
    want_all: bool,
    /// Any of `build` / `warm` / `cold` / `search` was given.
    phase_selected: bool,
    /// No tokens at all → the bare `cargo bench` "run everything" case.
    empty: bool,
}

fn parse_args() -> Selection {
    // Drop harness flags (e.g. a stray `--bench`); only positional tokens
    // are ours.
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();

    if std::env::args().any(|a| matches!(a.as_str(), "help" | "-h" | "--help")) {
        print_usage_and_exit(0);
    }

    let mut tiers: Vec<Tier> = Vec::new();
    let mut modalities: Vec<Modality> = Vec::new();
    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    let mut build = false;
    let mut warm = false;
    let mut cold = false;
    let mut quality = false;
    let mut want_all = false;
    let mut want_diagnostics = false;
    let mut unknown: Vec<String> = Vec::new();
    // Corpus selection is an ARGUMENT, not an env var: the bench tier's
    // only env-tunable knobs are the two doc counts, and a corpus that can
    // change from the environment silently makes two runs incomparable.
    let mut corpus_spec: Option<String> = None;
    let mut corpus_dir: Option<String> = None;

    let push_tier = |t: Tier, tiers: &mut Vec<Tier>| {
        if !tiers.contains(&t) {
            tiers.push(t);
        }
    };

    for arg in &args {
        match arg.as_str() {
            "all" => want_all = true,
            "superfile" => push_tier(Tier::Superfile, &mut tiers),
            "supertable" => push_tier(Tier::Supertable, &mut tiers),
            "fts" => {
                if !modalities.contains(&Modality::Fts) {
                    modalities.push(Modality::Fts);
                }
            }
            "vector" => {
                if !modalities.contains(&Modality::Vector) {
                    modalities.push(Modality::Vector);
                }
            }
            "sql" => {
                if !modalities.contains(&Modality::Sql) {
                    modalities.push(Modality::Sql);
                }
            }
            "build" => build = true,
            "warm" => warm = true,
            "cold" => cold = true,
            "quality" => quality = true,
            "search" => {
                warm = true;
                cold = true;
                quality = true;
            }
            "scale" => diagnostics.push(Diagnostic::Scale),
            "tombstone" | "tombstone-overhead" => diagnostics.push(Diagnostic::Tombstone),
            "update" | "supertable-update" => diagnostics.push(Diagnostic::Update),
            "sql-diag" | "sql_diag" => diagnostics.push(Diagnostic::SqlDiag),
            "fts-diag" | "fts_diag" => diagnostics.push(Diagnostic::FtsDiag),
            "fts-merge" | "fts_merge" => diagnostics.push(Diagnostic::FtsMerge),
            "object-store" | "object_store" => diagnostics.push(Diagnostic::ObjectStore),
            "concurrent" => diagnostics.push(Diagnostic::Concurrent),
            "commit-contention" | "commit_contention" => {
                diagnostics.push(Diagnostic::CommitContention)
            }
            "commit-latency" | "commit_latency" => diagnostics.push(Diagnostic::CommitLatency),
            "disk-warm" | "disk_warm" => diagnostics.push(Diagnostic::DiskWarm),
            "recall_while_ingest" => diagnostics.push(Diagnostic::RecallWhileIngest),
            "write-diag" | "write_diag" => diagnostics.push(Diagnostic::WriteDiag),
            "filtered-vector" | "filtered_vector" => diagnostics.push(Diagnostic::FilteredVector),
            "wide-sparse" | "wide_sparse" => diagnostics.push(Diagnostic::WideSparse),
            "wide-statements" | "wide_statements" => diagnostics.push(Diagnostic::WideStatements),
            "null-prune" | "null_prune" => diagnostics.push(Diagnostic::NullPrune),
            "hybrid-optimize" | "hybrid_optimize" => diagnostics.push(Diagnostic::HybridOptimize),
            "stats-deletes" | "stats_deletes" => diagnostics.push(Diagnostic::StatsDeletes),
            "fts-fields" | "fts_fields" => diagnostics.push(Diagnostic::FtsFields),
            "analyzers" => diagnostics.push(Diagnostic::Analyzers),
            "json-path" | "json_path" => diagnostics.push(Diagnostic::JsonPath),
            "diagnostic" | "diagnostics" => want_diagnostics = true,
            other => match other.split_once('=') {
                Some(("corpus", spec)) => corpus_spec = Some(spec.to_string()),
                Some(("corpus-dir", dir)) => corpus_dir = Some(dir.to_string()),
                _ => unknown.push(other.to_string()),
            },
        }
    }

    if !unknown.is_empty() {
        eprintln!("[bench] unknown selector(s): {}", unknown.join(", "));
        print_usage_and_exit(2);
    }

    // Install before any tier runs: the source resolves once per process
    // and every corpus read goes through it.
    if let Some(spec) = corpus_spec.as_deref()
        && let Err(err) = corpus::set_source(spec, corpus_dir.as_deref())
    {
        eprintln!("[bench] {err}");
        print_usage_and_exit(2);
    } else if corpus_dir.is_some() && corpus_spec.is_none() {
        eprintln!("[bench] corpus-dir= given without corpus=; nothing would read it");
        print_usage_and_exit(2);
    }

    // Bare `diagnostic` (no names) selects every diagnostic; with names it
    // is a plain grouping word (`diagnostic scale tombstone`). Keeps the
    // matrix vocabulary (`all`, tiers, modalities) disjoint from the
    // diagnostics namespace.
    if want_diagnostics && diagnostics.is_empty() {
        diagnostics = vec![
            Diagnostic::Scale,
            Diagnostic::Tombstone,
            Diagnostic::Update,
            Diagnostic::SqlDiag,
            Diagnostic::FtsDiag,
            Diagnostic::FtsMerge,
            Diagnostic::ObjectStore,
            Diagnostic::Concurrent,
            Diagnostic::DiskWarm,
            Diagnostic::WriteDiag,
        ];
    }

    let phase_selected = build || warm || cold || quality;
    let phases = if phase_selected {
        Phases {
            build,
            warm,
            cold,
            quality,
        }
    } else {
        Phases::ALL
    };

    Selection {
        tiers,
        modalities,
        phases,
        diagnostics,
        want_all,
        phase_selected,
        empty: args.is_empty(),
    }
}

fn main() {
    // Every bench run installs a subscriber, unconditionally — but QUIET by
    // default: warnings and errors only, so the engine's declines (an index
    // refusing to register, a query falling back to ivf) still surface while
    // the per-query DEBUG chatter stays out of bench logs. The measured
    // tables are println-based and unaffected either way.
    //
    // `--debug` restores the full engine diagnostics (`info,infino=debug`).
    // An explicit `RUST_LOG` beats both — an operator who states a directive
    // gets that directive.
    //
    // Span-timing diagnosis: with a `--features detailed-tracing` build,
    // `INFINO_TRACE_SPANS=1` additionally prints every instrumented span's
    // busy time on close — per-stage attribution for query-path latency
    // without touching engine code.
    let debug_flag = std::env::args().any(|a| a == "--debug");
    let env_filter = move || {
        EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            EnvFilter::new(if debug_flag {
                "info,infino=debug"
            } else {
                "warn"
            })
        })
    };
    if std::env::var("INFINO_TRACE_SPANS").is_ok() {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter())
            .with_span_events(FmtSpan::CLOSE)
            .with_writer(std::io::stderr)
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter())
            .with_writer(std::io::stderr)
            .init();
    }

    // Isolated per-shape supertable ingest child (`INFINO_BENCH_SUPERTABLE_SHAPE`).
    if infino_bench_utils::supertable::handle_shape_child_from_env() {
        return;
    }

    // `dataset <verb> ...` is its own grammar, separate from the matrix.
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    if args.first().map(String::as_str) == Some("dataset") {
        run_dataset_command(&args[1..]);
        return;
    }

    let sel = parse_args();

    // Diagnostics are standalone programs that share this binary.
    for diag in &sel.diagnostics {
        eprintln!("[bench] === {} ===", diag.label());
        diag.run();
    }

    // Decide whether to run the tier × modality matrix. A bare
    // `cargo bench` (no tokens) runs everything; otherwise the matrix
    // runs when any matrix token was given (`all`, a tier, a modality,
    // or a phase). A pure-diagnostic invocation (only diagnostic tokens)
    // skips the matrix.
    let run_matrix = sel.empty
        || sel.want_all
        || !sel.tiers.is_empty()
        || !sel.modalities.is_empty()
        || sel.phase_selected;

    if !run_matrix {
        return;
    }

    let tiers = if sel.tiers.is_empty() {
        vec![Tier::Superfile, Tier::Supertable]
    } else {
        sel.tiers.clone()
    };
    let modalities = if sel.modalities.is_empty() {
        vec![Modality::Fts, Modality::Vector, Modality::Sql]
    } else {
        sel.modalities.clone()
    };

    // A single selected cell runs inline (its process IS the
    // isolation). Multi-cell runs fork one child per cell so each
    // cell's RSS sampling starts from a clean process — see
    // `run_cell_in_child`.
    if tiers.len() * modalities.len() == 1 {
        run_cell(tiers[0], modalities[0], sel.phases);
        return;
    }
    for tier in tiers {
        for &modality in &modalities {
            run_cell_in_child(tier, modality, sel.phases, sel.phase_selected);
        }
    }
}
