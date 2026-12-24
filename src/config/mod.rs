// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! System-wide configuration for infino.
//!
//! ## Sources
//!
//! [`Config::load`] merges, in increasing precedence:
//!
//!   1. **Embedded defaults.** `config.yaml` in this module is
//!      `include_str!`'d at compile time. Shipping with the binary
//!      means there's always a usable floor.
//!   2. **`/etc/infino/config.yaml`** — system-wide override.
//!   3. **User config.** `$XDG_CONFIG_HOME/infino/config.yaml`
//!      (or `$HOME/.config/infino/config.yaml` if `XDG_CONFIG_HOME`
//!      is unset).
//!   4. **`./infino.yaml`** — per-project / per-cwd override.
//!
//! Each layer is a partial override — keys absent from a higher
//! layer fall through to lower layers.
//!
//! **Environment variables never override config.** Engine behavior
//! is set exclusively in YAML so a run's effective configuration is
//! readable from files, not reconstructed from process env. (Env
//! overrides existed once and produced silent drift between runs;
//! `env_vars_do_not_override_config` pins the removal.)
//!
//! ## Adding a new field
//!
//! 1. Add the field to [`Config`] with a `serde` rename / default
//!    if appropriate.
//! 2. Add the same key to `config.yaml` with its default value.
//! 3. Add a docstring and a unit test exercising the YAML override
//!    path.

use std::{
    collections::HashMap,
    env, fmt, fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::OnceLock,
    thread::available_parallelism,
    time::Duration,
};

use figment::{
    Figment,
    providers::{Format, Serialized, Yaml},
};
use serde::{
    Deserialize, Serialize,
    de::{self, Deserializer, Visitor},
    ser::Serializer,
};

use crate::{
    runtime_metrics::rss::available_memory_bytes,
    supertable::reader_cache::config::{
        DEFAULT_COLD_FETCH_CHUNK_BYTES, DEFAULT_PROMOTION_DEFER_TIMEOUT,
    },
};

/// Embedded baseline. Compiled in via `include_str!`.
const EMBEDDED_DEFAULT: &str = include_str!("config.yaml");

/// Keys that used to exist, paired with what to write instead.
///
/// A retired key is REJECTED at load rather than ignored. Unknown keys are
/// dropped silently (no `deny_unknown_fields`, and figment discards what no
/// field claims), so a user who set the old key precisely to move off a default
/// would otherwise be handed that default back with nothing to indicate their
/// setting had stopped applying — resident memory and per-open cost changing
/// under them on an upgrade. Failing the load is the loud version.
const RETIRED_CONFIG_KEYS: &[(&str, &str)] = &[
    (
        "vector.hnsw_recall_slack",
        "vector.hnsw_register_floor — state the floor directly instead of a \
         shortfall below target_recall; the old default pair (0.99 - 0.01) is \
         a floor of 0.98",
    ),
    (
        "vector.hnsw_sq8_walk",
        "vector.hnsw_plane — `sq8` is the old `true`, `sq16` the old `false`",
    ),
    (
        "vector.global_fine_rerank_pool_floor",
        "vector.global_fine_rerank_mult (a non-zero value keeps `k` times it \
         rows per scanned cluster) or a per-query `rerank_mult`",
    ),
];

/// Keys that still load under their old name, as `(old, new)`. The loader
/// folds a value found under the old name into the new one and warns, so a
/// config using it keeps working until the old name is retired; a config
/// that sets both names is refused by name, since the two could disagree.
/// The fold runs over the layered files as one map, so the embedded default
/// must not set a renamed key under its new name: every config still using
/// the old name would then read as setting both.
const RENAMED_CONFIG_KEYS: &[(&str, &str)] =
    &[("compaction.max_memory_mb", "compaction.max_merge_input_mb")];

/// Engine default connection budget when none is configured; used by both
/// [`MemorySettings`] and the connect path. `0` is the deliberate measure-only
/// (no-ceiling) sentinel that `from_budget_bytes` maps to a measured budget.
///
/// A future non-trivial default (e.g. a fraction of system RAM) changes here.
/// `from_budget_bytes` stays a pure value mapper; the only added work then is
/// letting the config field distinguish "unset" from an explicit `0`.
pub(crate) const DEFAULT_CONNECTION_BUDGET_BYTES: u64 = 0;

/// Default `memory.decoded_column_cache_bytes`: `0`, no decoded columns kept.
/// How much memory a host gives the scan's decoded columns is its choice.
pub(crate) const DEFAULT_DECODED_COLUMN_CACHE_BYTES: u64 = 0;

/// Errors from config load + validation.
///
/// `figment::Error` is ~200 bytes; boxing keeps the `Result` size
/// small (clippy `result_large_err`) and gives us room to add
/// validation variants later.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("config load failed: {0}")]
    Figment(Box<figment::Error>),
    #[error("invalid config: {0}")]
    Invalid(String),
}

impl From<figment::Error> for ConfigError {
    fn from(e: figment::Error) -> Self {
        Self::Figment(Box::new(e))
    }
}

/// System-wide infino settings.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
pub struct Config {
    /// Supertable runtime knobs (thread pools, id column,
    /// commit threshold).
    #[serde(default)]
    pub supertable: SupertableSettings,
    /// Storage backend and disk-cache wiring. Defaults to
    /// in-memory-only; object-store deployments set this to
    /// `backend: s3` plus a bucket/prefix.
    #[serde(default)]
    pub storage: StorageSettings,
    /// Compaction settings.
    #[serde(default)]
    pub compaction: CompactionSettings,
    /// Vector-index build / search / drain tuning knobs.
    #[serde(default)]
    pub vector: VectorSettings,
    /// Diagnostic and hardware-capability toggles. These gate
    /// instrumentation (timers / tracing) or force a slower code
    /// path for A/B measurement; none of them change query
    /// results. Default: everything off.
    #[serde(default)]
    pub diagnostics: DiagnosticsSettings,
    /// Per-connection memory budget.
    #[serde(default)]
    pub memory: MemorySettings,
}

/// Memory subsection of [`Config`]. All memory-related settings for Infino here.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct MemorySettings {
    /// Per-connection memory (heap) budget in bytes. `0` (the default) is
    /// measure-only: usage is tracked but never refused. A positive value
    /// enforces a ceiling on what this connection's search and ingest work may
    /// hold. Compaction is not charged to it — see
    /// [`ConnectOptions::with_connection_memory_budget_bytes`] — so this is not
    /// a ceiling on the process.
    ///
    /// Applies to connections built from a config file (`apply_config`). Code
    /// that opens a connection programmatically sets the budget on
    /// [`ConnectOptions::with_connection_memory_budget_bytes`] instead.
    ///
    /// [`ConnectOptions::with_connection_memory_budget_bytes`]: crate::ConnectOptions::with_connection_memory_budget_bytes
    pub connection_budget_bytes: u64,
    /// Process-wide limit for SQL, in bytes of anonymous resident memory: a
    /// running statement is refused once the process passes it. Unset (the
    /// default) takes 90% of the process's cgroup memory limit, the lower of
    /// `memory.high` and `memory.max` up its cgroup v2 hierarchy, or less under
    /// 5 GiB, to leave 512 MiB free or a quarter of it, whichever is smaller.
    /// It sets no limit where the cgroup has none; `0` sets no limit; a positive value is the
    /// limit. Read once per process.
    pub process_limit_bytes: Option<u64>,
    /// Bytes of decoded columns the SQL scan keeps across statements, for
    /// the whole process: a scan of a column it has kept reads the arrays
    /// instead of decoding the file's pages again. Least recently used
    /// columns leave first. `0` (the default) keeps none. Read once per
    /// process, and not at all when the embedder sized the cache first
    /// ([`crate::set_decoded_column_cache_bytes`]).
    pub decoded_column_cache_bytes: u64,
}

impl Default for MemorySettings {
    fn default() -> Self {
        Self {
            connection_budget_bytes: DEFAULT_CONNECTION_BUDGET_BYTES,
            process_limit_bytes: None,
            decoded_column_cache_bytes: DEFAULT_DECODED_COLUMN_CACHE_BYTES,
        }
    }
}

/// Process-wide config, loaded once from the standard hierarchy
/// (see [`Config::load`]) on first access and cached for the life
/// of the process.
///
/// This is the source for tuning knobs that are read deep in leaf
/// code paths — SIMD dispatch, the I/O timeline, the vector drain —
/// where threading a per-table [`crate::supertable::SupertableOptions`]
/// down to the read site isn't practical. Such knobs were previously
/// bespoke `std::env::var("INFINO_…")` reads; they now live in
/// [`Config`] and are read from here, so YAML alone controls them. The
/// one exception is the decoded-column cache's size, which an embedder may
/// set in code first ([`crate::set_decoded_column_cache_bytes`]).
///
/// Load failure falls back to the embedded defaults so a read site
/// never panics on a malformed host config.
pub fn global() -> &'static Config {
    static GLOBAL: OnceLock<Config> = OnceLock::new();
    GLOBAL.get_or_init(|| match Config::load() {
        Ok(cfg) => cfg,
        // A load failure here silently reverts the operator's ENTIRE config
        // file — storage, commit thresholds, budgets, drain tuning — to the
        // embedded defaults. Never do that quietly: log loudly, then fall back
        // (a read site must not panic on a malformed host config).
        Err(error) => {
            tracing::error!(
                "operator config failed to load ({error}); falling back to embedded \
                 defaults — the host config file (storage, budgets, drain tuning) is NOT \
                 being applied. Fix the config and restart."
            );
            Config::default()
        }
    })
}

/// Resolve the root used for temporary scratch space.
pub(crate) fn scratch_root() -> PathBuf {
    global()
        .storage
        .scratch_root
        .clone()
        .unwrap_or_else(env::temp_dir)
}

/// Supertable subsection of [`Config`]. Keeps supertable-
/// specific knobs grouped so they don't crowd the top-level
/// namespace as the layer grows.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct SupertableSettings {
    /// Reader fan-out pool size. `auto` resolves to `num_cpus`.
    pub reader_threads: ThreadCount,
    /// Writer commit-build pool size. `auto` resolves to `num_cpus` on a
    /// host of up to two cores and `num_cpus - 2` otherwise.
    pub writer_threads: ThreadCount,
    /// Name of the system-managed primary-key column the
    /// supertable injects on every `append()`. Type is fixed
    /// at the supertable layer; this knob is only the column
    /// name as it appears in the schema and in SQL queries.
    /// Leading underscore signals a system-owned field —
    /// callers can override (e.g. `row_id`, `uuid`) when
    /// `_id` collides with a business field name, but the
    /// column type and generation semantics don't change.
    pub id_column: String,
    /// Threshold above which the supertable's writer triggers
    /// an internal `commit()` to flush the in-memory buffer.
    /// In mebibytes (1 MiB == 1024 × 1024 bytes). `0`
    /// disables auto-flush — only caller-driven `commit()`
    /// produces superfiles.
    pub commit_threshold_size_mb: u64,
    /// Split point for a commit's buffer, in mebibytes: the writer cuts the buffered rows
    /// every this many bytes and builds one superfile per piece, so the file count follows the
    /// data volume rather than the core count. `0` falls back to one piece per pool thread.
    pub superfile_buffer_split_mb: u64,
    /// Deprecated in favour of [`Self::crc_verification`], and still read so
    /// that a configuration naming it keeps the behaviour it asked for.
    /// `Some(true)` means [`CrcVerification::Always`], `Some(false)` means
    /// [`CrcVerification::Never`]. Unknown fields are dropped silently by
    /// this loader, so removing it outright would turn an operator's explicit
    /// choice into a default without saying so.
    pub verify_crc_on_open: Option<bool>,

    /// When the engine verifies a superfile's checksums. See
    /// [`CrcVerification`]. Takes precedence over
    /// [`Self::verify_crc_on_open`] when both are set.
    pub crc_verification: Option<CrcVerification>,
}

/// When the engine verifies a superfile's stored checksums.
///
/// Checksums are always written. This decides when they are read back, which
/// is a cost question rather than a correctness one: the bytes are the same
/// either way, and verification only decides whether a corrupt copy is
/// noticed before it is used.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum CrcVerification {
    /// Verify where bytes arrive and not where they are read, which is what
    /// Lucene, Elasticsearch and OpenSearch do. The default.
    #[default]
    Auto,
    /// Verify the whole blob and every subsection on each open. The
    /// strictest setting, and the most expensive by a wide margin: it reads
    /// every byte of every superfile it opens, including the bytes no query
    /// touches, so what it costs grows with the data rather than with the
    /// work being done.
    Always,
    /// Never verify. Appropriate only where the storage beneath already
    /// guarantees integrity end to end.
    Never,
}

impl CrcVerification {
    /// Whether an open verifies the blob's stored checksums.
    ///
    /// The single place the policy becomes a yes or no for an open, so what
    /// `Auto` does on that path is decided here and nowhere else.
    pub fn verifies_on_open(self) -> bool {
        match self {
            Self::Always => true,
            // `Auto` verifies where bytes arrive, not where they are read, so
            // an open verifies nothing. Lucene, Elasticsearch and OpenSearch
            // all read without recomputing a checksum, and this is the line
            // that makes us match them.
            Self::Auto | Self::Never => false,
        }
    }

    /// Whether bytes are verified as they land in the local disk cache.
    ///
    /// This is where `Auto` does its checking. A cached superfile is the one
    /// copy of the data nothing else guards: in flight it is covered by TLS,
    /// and at rest in the object store by the provider, but the local file is
    /// written by this process and validated by nobody. Checking it once as
    /// it lands costs a single pass over bytes already in hand, where
    /// checking at open costs that pass again on every process start.
    ///
    /// This is the same boundary Elasticsearch verifies at, where a segment
    /// received from another node is checksummed as it is written rather than
    /// when it is later read.
    pub fn verifies_on_landing(self) -> bool {
        match self {
            Self::Auto | Self::Always => true,
            Self::Never => false,
        }
    }
}

impl SupertableSettings {
    /// The checksum policy in force, reconciling the current field with the
    /// deprecated one.
    ///
    /// Explicit beats default in both directions, which is the point: an
    /// operator who asked for verification keeps it when the default moves,
    /// and one who turned it off does not have it turned back on.
    pub fn crc_policy(&self) -> CrcVerification {
        match (self.crc_verification, self.verify_crc_on_open) {
            (Some(policy), _) => policy,
            (None, Some(true)) => CrcVerification::Always,
            (None, Some(false)) => CrcVerification::Never,
            (None, None) => DEFAULT_CRC_VERIFICATION,
        }
    }
}

impl Default for SupertableSettings {
    fn default() -> Self {
        Self {
            reader_threads: ThreadCount::default(),
            writer_threads: ThreadCount::default(),
            id_column: default_id_column(),
            commit_threshold_size_mb: DEFAULT_COMMIT_THRESHOLD_SIZE_MB,
            superfile_buffer_split_mb: DEFAULT_SUPERFILE_BUFFER_SPLIT_MB,
            verify_crc_on_open: None,
            crc_verification: None,
        }
    }
}

const DEFAULT_COMMIT_THRESHOLD_SIZE_MB: u64 = 1024;
const DEFAULT_SUPERFILE_BUFFER_SPLIT_MB: u64 = 64;
/// The policy when a configuration names neither field.
const DEFAULT_CRC_VERIFICATION: CrcVerification = CrcVerification::Auto;

// Compaction defaults
const DEFAULT_COMPACTION_TARGET_SUPERFILE_SIZE_MB: u64 = 1024;
const DEFAULT_COMPACTION_MIN_FILL_PERCENT: u8 = 80;
/// Default fragment-count merge trigger for the user table: consolidate a
/// partition once it accumulates this many sub-target superfiles, even when
/// their combined live bytes are far below the size floor. Catches the
/// small-append fragmentation that would otherwise never reach `min_fill_percent`.
const DEFAULT_COMPACTION_MIN_SUPERFILES_FOR_MERGE: u64 = 50;
/// Default cap on the raw input bytes one merge packs: the target plus room
/// for a partition of unusually large superfiles.
const DEFAULT_COMPACTION_MAX_MERGE_INPUT_MB: u64 =
    DEFAULT_COMPACTION_TARGET_SUPERFILE_SIZE_MB + 2048;

/// How old a tombstone sidecar seal has to be before compaction treats
/// its owner as dead and takes over, instead of backing off.
/// Scale this up if target_superfile_size_mb is raised well past the default
pub const DEFAULT_STALE_SEAL_TIMEOUT_MS: u64 = 2 * 60 * 1000;

/// Which parts of a compaction pass run. All on by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CompactionSteps {
    /// Split vector cells that grew too big.
    pub split: bool,
    /// Merge small superfiles into bigger ones.
    pub merge_superfiles: bool,
    /// When to re-measure vector search settings.
    pub recalibrate: RecalibratePolicy,
}

impl Default for CompactionSteps {
    fn default() -> Self {
        Self {
            split: true,
            merge_superfiles: true,
            recalibrate: RecalibratePolicy::Auto,
        }
    }
}

/// Compaction settings: target size, fill floor, and merge input cap.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct CompactionSettings {
    /// Target size of a compacted superfile, in MiB.
    pub target_superfile_size_mb: u64,
    /// Minimum estimated live bytes to trigger a merge,
    /// as a percentage of `target_superfile_size_mb`.
    pub min_fill_percent: u8,
    /// Fragment-count merge trigger: consolidate a partition as soon as it has
    /// this many sub-target superfiles, regardless of `min_fill_percent`. A
    /// merge fires on size OR count, so a badly fragmented table (many tiny
    /// appends) consolidates without lowering the byte floor for healthy
    /// tables. Values below 2 are raised to 2 — merging fewer than two inputs
    /// is a no-op rewrite.
    pub min_superfiles_for_merge: u64,
    /// Ceiling on the raw input bytes one merge may accumulate, in MiB. The
    /// packer stops adding superfiles to a job once it would cross this.
    ///
    /// Independent of `target_superfile_size_mb`: raising the target does not
    /// raise this. Most jobs never approach it, because the output target
    /// closes them out first — it is the backstop for a partition of unusually
    /// large superfiles, not a typical job's size.
    ///
    /// It is also not what bounds a merge's memory: a merge streams its rows
    /// through a window of decoded bytes, writing a bounded number of
    /// columns at a time, so what it holds does not grow with its input
    /// (a merge that must rebuild an input's vector or full-text index from
    /// its rows still holds them). Nor does it govern how many merges run
    /// at once: the runner admits them against the host's free memory. It
    /// is a file-size choice.
    ///
    /// The YAML key `max_memory_mb` is the deprecated name of this setting;
    /// the loader folds it into this field with a warning, as the one entry
    /// of its renamed-keys list, and refuses a config that sets both names.
    /// The embedded default leaves this key unset for that reason: a value
    /// there would read as the second name beside every config still using
    /// the old one.
    pub max_merge_input_mb: u64,
    /// How many of a pass's merge jobs may be in flight at once.
    ///
    /// `None` (the default) derives the ceiling from the maintenance pool and
    /// lets the runner admit another merge only while the host reports free
    /// memory; `Some(n)` forces exactly `n`, and `Some(1)` is strictly serial.
    ///
    /// Not a thread count: a job is an async task whose CPU work runs on the
    /// shared maintenance pool, so this is how many merges may overlap, not
    /// how many threads they get.
    pub max_concurrent_jobs: Option<usize>,
    /// How old a sealed tombstone sidecar has to be, in milliseconds,
    /// before it's treated as abandoned
    pub stale_seal_timeout_ms: u64,
    /// Which parts of the pass run. Set by the caller.
    #[serde(skip)]
    pub steps: CompactionSteps,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self {
            target_superfile_size_mb: DEFAULT_COMPACTION_TARGET_SUPERFILE_SIZE_MB,
            min_fill_percent: DEFAULT_COMPACTION_MIN_FILL_PERCENT,
            min_superfiles_for_merge: DEFAULT_COMPACTION_MIN_SUPERFILES_FOR_MERGE,
            max_merge_input_mb: DEFAULT_COMPACTION_MAX_MERGE_INPUT_MB,
            max_concurrent_jobs: None,
            stale_seal_timeout_ms: DEFAULT_STALE_SEAL_TIMEOUT_MS,
            steps: CompactionSteps::default(),
        }
    }
}

/// Minimum age an unreferenced object must reach before [`crate::Supertable::optimize`] deletes it.
pub const DEFAULT_GC_SAFETY_GAP: Duration = Duration::from_secs(86_400);

// Vector-tuning defaults. Kept equal to the historical inline
// literals so folding these knobs into config preserves behavior.
/// Default cell-split doc cap; must equal config.yaml `cell_split_doc_cap` (see
/// there for the rationale behind the large 500K value).
const DEFAULT_VECTOR_CELL_SPLIT_DOC_CAP: u64 = 500_000;
/// Default modality-split threshold; `0.0` = off. Must equal config.yaml
/// `cell_split_modality_d` (see there for the working value and why it ships on).
const DEFAULT_VECTOR_CELL_SPLIT_MODALITY_D: f64 = 8.0;
/// Default [`VectorSettings::recal_growth_fraction`]: recalibrate after the
/// corpus grows 50% since the last one, so a long build recalibrates a few
/// times instead of on every drain.
const DEFAULT_VECTOR_RECAL_GROWTH_FRACTION: f64 = 0.5;
/// Default k-means training points per centroid for per-cell sub-builds.
const DEFAULT_VECTOR_KMEANS_PTS_PER_CENTROID: usize = 64;
/// Default fine-cluster fanout for `ivf_router = centroid_graph`. The default
/// leaves the per-table stamped `fanout_for_k` (auto-calibrated at drain) in
/// charge; an explicit non-default value overrides that stamp for the whole
/// table, and an explicit `0` also defers to the stamp (falling back to this
/// default when the table is unstamped) so it never disables an engaged graph.
pub(crate) const DEFAULT_VECTOR_GLOBAL_FINE_FANOUT: usize = 1024;
/// Default `global_fine_rerank_mult`: `0`, so the centroid-graph path sizes
/// each scanned fine cluster's exact-rerank depth from the vector width and
/// `k`. A non-zero value keeps `k·rerank_mult` rows per cluster instead.
const DEFAULT_VECTOR_GLOBAL_FINE_RERANK_MULT: usize = 0;
/// Default `global_fine_rerank_shortlist`: `0`, so the centroid-graph path
/// sizes the per-query exact-rerank shortlist from the vector width and `k`.
const DEFAULT_VECTOR_GLOBAL_FINE_RERANK_SHORTLIST: usize = 0;
/// Default `global_fine_centroid_graph_hybrid_widen`: the 1-bit walk proposes
/// twice the fanout for the fp32 rescore to cut back down.
const DEFAULT_VECTOR_GLOBAL_FINE_CENTROID_GRAPH_HYBRID_WIDEN: usize = 2;
/// Default for `global_fine_per_cluster_budget`: the grid-independent
/// per-cluster rerank budget, cut to `global_fine_rerank_shortlist`, is the
/// centroid-graph serving default. `false` restores the legacy per-cell
/// budget + global 1-bit shortlist cut (then set `global_fine_rerank_mult`
/// toward ~128).
const DEFAULT_VECTOR_GLOBAL_FINE_PER_CLUSTER_BUDGET: bool = true;
/// Default for `centroid_graph_as_steps`: off, so the graph is stored whole
/// until every reader can load the stored steps.
const DEFAULT_VECTOR_CENTROID_GRAPH_AS_STEPS: bool = false;
/// Default `ivf_router = auto` concentration threshold: `centroid_graph` only
/// when the calibrated fanout selects under half the fine clusters (a real
/// subset to concentrate on). A documented starting point, tuned per corpus.
const DEFAULT_CENTROID_GRAPH_CONCENTRATION_RATIO: f64 = 0.5;
/// Default `ivf_router = auto` scale floor: `centroid_graph` only at or above
/// 10M docs, where the selected clusters coalesce into a cold-read win (the
/// graph measured a win at 10M+, a loss at 1M). A documented starting point.
const DEFAULT_CENTROID_GRAPH_SCALE_FLOOR_DOCS: u64 = 10_000_000;
const DEFAULT_CENTROID_GRAPH_MAX_FANOUT: usize = 4096;
/// Default `ivf_router = auto` parity gap: how far below `hnsw_register_floor`
/// the router-fanout acceptance bar may relax toward the router's OWN measured
/// recall ceiling. The router reads the same Sq16 codes as the stamped grid, so
/// it shares the grid's within-cell ceiling — on hard/high-dim data that ceiling
/// is below 0.98 (laion-100M: router ~0.973, grid ~0.975), and an absolute bar
/// would reject the router at parity with the grid it replaces. 0.03 accepts a
/// router up to 3pt under the floor when that is its ceiling (the ~0.7pt codec
/// gap clears) while still rejecting a collapsed graph. `0` restores the strict
/// absolute floor.
const DEFAULT_CENTROID_GRAPH_PARITY_GAP: f64 = 0.03;
/// Default upper bound on the `hnsw` calibration ef grid. High-dimensional
/// cosine tables need a wide beam to reach the recall bar (e.g. glove-100
/// clears ~0.99 only at ef=1024), so the ceiling allows that; the stamped
/// per-table `ef` still lands well under it on easy tables.
const DEFAULT_VECTOR_HNSW_EF_CEIL: usize = 2048;
/// Default `ef_construction` for the `hnsw` HNSW build — the beam
/// width used while inserting nodes. Higher builds a better-connected graph
/// (same recall at a smaller search `ef`, so lower query latency) at a
/// linearly higher one-time build cost and NO extra resident memory (degree
/// is set by `m`, not this). 200 is the sweet spot for recall ~0.93–0.95;
/// raising it mainly helps the >0.97 end.
const DEFAULT_VECTOR_HNSW_EF_CONSTRUCTION: usize = 200;
/// Default serve-time beam override: `0` serves each query at the stamped k→ef
/// curve's beam (the calibrated default). A non-zero value overrides it — a
/// serve-only knob for sweeping an already-built graph's recall/latency curve.
const DEFAULT_VECTOR_HNSW_EF_SEARCH: usize = 0;
/// Default base-layer degree knob: `0` means the drain calibrator picks it
/// (search over `HNSW_M0_CANDIDATES`). A non-zero config value overrides.
const DEFAULT_VECTOR_HNSW_M0: usize = 0;
/// Recall/latency operating point the graph calibrator targets (shared with
/// the ivf stamping law — one point per table, engine-agnostic). The graph
/// aims to hit this recall *faster* than ivf; if it can't, ivf serves it.
const DEFAULT_VECTOR_TARGET_RECALL: f64 = 0.99;
/// Default register floor for the graph index: the value the shipped
/// `target_recall - hnsw_recall_slack` pair produced (0.99 - 0.01), so
/// behaviour is unchanged by stating it directly.
const DEFAULT_VECTOR_HNSW_REGISTER_FLOOR: f64 = 0.98;

/// Default register floor for the flat index: a broken-plane tripwire, not a
/// quality bar.
///
/// Deliberately NOT the graph's 0.98. The graph can reach that; a 4-bit plane
/// structurally cannot — 16 levels per coordinate measures ~0.93 recall@10 on
/// dbpedia-1536 — so a 0.98 default would leave the mode unable to register
/// without the operator lowering the floor first, a mode dead on arrival. A
/// healthy bare plane sits well above 0.80; a broken one (degenerate ruler,
/// mis-sliced section) collapses toward random and lands far below it.
const DEFAULT_VECTOR_FLAT_REGISTER_FLOOR: f64 = 0.80;
/// Default for `hnsw_refine_k`: re-rank the SQ8 walk's top 256 on full Sq16.
/// The knee for k ≤ 100 — recall matches the Sq16 walk and saturates here, so
/// a wider refine only adds tail cost.
const DEFAULT_VECTOR_HNSW_REFINE_K: usize = 256;
/// Base-layer degree candidates the drain calibrator sweeps (ascending).
pub const HNSW_M0_CANDIDATES: &[usize] = &[32, 64, 128, 256];
/// Query-beam (`ef`) candidates the drain calibrator sweeps (ascending),
/// bounded above by `hnsw_ef_ceil`.
pub const HNSW_EF_CANDIDATES: &[usize] = &[128, 256, 512, 1024, 2048];
/// Default scale ceiling for the `hnsw` **data** graph: the resident
/// per-row HNSW is built (at drain) and persisted only when the table's doc
/// count is at or below this. Above it, the whole-corpus graph would not fit
/// in RAM, so only the (far smaller) centroid graph is built and the query
/// falls back to the scan path. 10M rows of Sq16 codes at 768d is ~15 GiB
/// resident — the practical single-host ceiling.
const DEFAULT_VECTOR_HNSW_MAX_DOCS: u64 = 10_000_000;

/// Default for `flat_max_docs`: the corpus size past which an exhaustive
/// 4-bit scan stops being the right trade.
///
/// Not a memory bound — the plane is 0.5 B/dim, so 10M x 1536 would still fit
/// a single host at ~7.7 GiB. It is a LATENCY bound, and a ceiling rather
/// than a recommendation: measured on dbpedia-1536, the scan is ~1.6 ms at
/// 100K and ~20 ms at 1M (linear, as an exhaustive scan must be), while a
/// warm routed read at 1M serves ~2 ms at higher recall. What the scan keeps
/// at any scale is a pinned, cache-independent footprint and a
/// width-invariant worst case; the latency trade favors it up to a few
/// hundred thousand rows and has clearly turned by this ceiling.
const DEFAULT_VECTOR_FLAT_MAX_DOCS: u64 = 1_000_000;
/// Row cap for the cheap calibration *probe*. On a corpus larger than this,
/// the calibrator first builds + calibrates on a bounded subsample of this
/// many rows before committing to the expensive full-corpus build. Subsample
/// recall is optimistic (the `m0` requirement grows with N), so a probe that
/// cannot register is a hard "graph-hostile distribution" signal → skip the
/// full build and serve ivf. A probe that registers proceeds to the
/// authoritative full-corpus calibration. This gates on distribution, not
/// size: a large but graph-friendly corpus (e.g. a low-dim 10M set) passes the
/// probe and keeps its graph. Because the probe is re-derived every drain, no
/// pre-existing table is ever permanently locked out — a migrated table gets
/// probed and, if friendly, fully built on its first drain.
const DEFAULT_VECTOR_HNSW_PROBE_MAX_DOCS: u64 = 100_000;
/// Default per-cell fine-probe floor: the minimum fine IVF clusters probed
/// inside each selected cell. Small cells stay at this known-good minimum.
const DEFAULT_VECTOR_FINE_NPROBE_FLOOR: usize = 4;
/// Default proportional fine-probe fraction. `0.0` ⇒ proportional depth off:
/// the probe is the fixed floor. `> 0` probes `floor(pct × cell fine clusters)`
/// so depth tracks cell size (recall lever for large cells).
const DEFAULT_VECTOR_FINE_NPROBE_PCT: f64 = 0.0;
/// Default serve-time near-tie window on the exact-fine cell ranking
/// (#515): the measured truth-cell slack p99 on real query sets
/// (0.287–0.294 across the BioASQ diag configs; decisive-geometry
/// controls cliff shut below it, so they are unaffected by the value).
const DEFAULT_VECTOR_SERVE_NEAR_TIE_SLACK: f32 = 0.30;
/// Cap on the #515 admit extension as a multiple of the stamped
/// `width_for_k`: served cells are bounded to `mult * width` so the serve
/// stays anchored to the target-aware width instead of the unbounded
/// near-tie window. `1` = width-only (no extension). Default 3.
const DEFAULT_VECTOR_ADMIT_EXTENSION_MULT: usize = 3;
/// Default user superfiles the hidden-index drain materializes per batch.
const DEFAULT_VECTOR_DRAIN_BATCH_SUPERFILES: i64 = 64;
/// Default drain-side cell assignment path: route through a centroid HNSW
/// built once per drain (`true`) rather than the 1-bit shortlist + exact
/// rescore. The graph reaches the same placement much faster as the grid
/// grows; `false` is the kill-switch back to the shortlist path.
const DEFAULT_VECTOR_DRAIN_GRAPH_ASSIGN: bool = true;
/// Fine-centroid drain placement is on by default; `false` forces coarse
/// cell-centroid placement (the isolation switch for a placement A/B).
const DEFAULT_VECTOR_GLOBAL_FINE_DRAIN_PLACEMENT: bool = true;
/// Default boundary-replication budget (commit + drain). `<= 1.0` disables
/// replication, which is the default: at 10M it was a measured net loss —
/// the extra boundary copies inflated cell size (159K → 232K rows), crowding
/// the RaBitQ shortlist and displacing true neighbors before rerank (recall
/// 0.997 → 0.975) while adding ~50% storage and ~35% GETs/query. Grid+fine
/// union routing carries boundary coverage instead.
const DEFAULT_VECTOR_DRAIN_REPLICA_TARGET_FACTOR: f32 = 1.0;
/// Default `vector.drain_max_rows`: no fixed limit, so a drain is held only to
/// what its scratch disk can spill.
const DEFAULT_VECTOR_DRAIN_MAX_ROWS: u64 = 0;
/// Default cell count for the **user** table's grid — the grid trained at the
/// first commit, used to cell-pack user superfiles and to route the pre-drain
/// query. Finer cells make the default single-cell pre-drain probe both more
/// precise and cheaper.
const DEFAULT_VECTOR_USER_CELL_COUNT: usize = 256;
/// Default cell count for the **hidden** vector index. The drain trains and
/// reads its grid at this count; post-drain routing runs at this granularity.
/// Equal to the user count by default — one 256-cell grid drives packing,
/// pre-drain routing, the drain, and post-drain routing (`user_grid` is
/// trained only when the counts differ).
const DEFAULT_VECTOR_HIDDEN_CELL_COUNT: usize = 256;
/// Default hidden vector-index compaction target superfile size (MiB). Sized
/// to hold a full packed cell shard plus incremental deltas so the drain's
/// base shard stays a merge candidate and absorbs later deltas rather than
/// being sealed as over-target on the first pass.
const DEFAULT_VECTOR_COMPACTION_TARGET_MB: u64 = 2048;
/// Default hidden vector-index fragment-count merge trigger: `2` means a cell
/// consolidates on any two shards, so drain generations collapse and
/// post-compact cold GET stays at the post-drain level. The hidden index keeps
/// no byte floor of its own — it inherits the user table's `min_fill_percent`,
/// which this count trigger dominates.
const DEFAULT_VECTOR_COMPACTION_MIN_SUPERFILES_FOR_MERGE: u64 = 2;
/// Default hidden vector-index compaction per-pass memory ceiling (MiB). Must
/// stay >= the target or it caps the packed inputs below a full output.
const DEFAULT_VECTOR_COMPACTION_MAX_MEMORY_MB: u64 = DEFAULT_VECTOR_COMPACTION_TARGET_MB + 2048;

/// How the writer aligns user-superfile vector clusters to the global
/// cell grid. Selected by `vector.user_centroids`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum CentroidAlignment {
    /// Local per-superfile k-means (default). Each superfile trains
    /// its own clusters.
    #[default]
    Local,
    /// Build user superfiles aligned to the global cell grid
    /// (cluster `c` == cell `c`) so the drain routes cluster → cell
    /// doc-correctly without re-scoring.
    Global,
}

/// Per-cell consolidation op the hidden-index drain applies. Selected
/// by `vector.drain_consolidate`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum DrainConsolidate {
    /// Materialize each superfile's rows, assign to the nearest global
    /// cell, and re-cluster per cell (default).
    #[default]
    Kmeans,
    /// Route each superfile's local clusters to their nearest global
    /// cell and keep them verbatim as multi-cluster fragments (no
    /// re-cluster).
    Splice,
}

/// Resident plane the `hnsw_ivf` graph walk scores candidates on. Selected by
/// `vector.hnsw_plane`.
///
/// Every variant re-ranks its final beam on the full Sq16 plane, which is
/// always resident. So this decides which candidates reach the beam and what
/// the walk costs per candidate — never the returned order. That is why a
/// coarser walk plane buys latency rather than costing recall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VectorHnswPlane {
    /// Fixed-grid 16-bit plane (2 bytes/dim). The only variant that adds no
    /// plane, and so the smallest resident footprint; also the slowest walk.
    Sq16,
    /// DEFAULT. Int8 plane derived from the Sq16 high byte (+1 byte/dim),
    /// scored with an int8-VNNI kernel. Roughly halves warm walk latency at
    /// unchanged recall. Derivable from Sq16 on read, so selecting it never
    /// requires a rebuild.
    #[default]
    Sq8,
    /// Fitted 4-bit plane in rotated space (+0.5 bytes/dim), scored with the
    /// AVX-512 / VNNI nibble kernel: half SQ8's plane bytes and fewer bytes
    /// touched per candidate. NOT derivable on read — the fit needs a rotation
    /// and a moment pass over the corpus — so it is written at drain and takes
    /// effect at the next full rebuild. Incremental drains inherit the prior
    /// bundle's plane and ruler, as they inherit `(m0, ef)`.
    Sq4,
    /// [`Self::Sq4`] plus sub-step residual nibbles (+1 byte/dim total), which
    /// recover most of the 4-bit reconstruction error. Same rebuild caveat.
    Sq4Residual,
}

/// Query search mode for the hidden vector index on the UNFILTERED path.
/// Selected by `vector.search_mode`. Filtered queries and pre-drain user
/// tables always take the stamped grid path regardless of this setting.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum VectorSearchMode {
    /// DEFAULT. Grid routing to cells, then the manifest's stamped per-cell
    /// width. The established IVF cell-scan path — also the automatic
    /// fallback for any corpus above `hnsw_max_docs` (where the resident
    /// graph won't fit RAM) and for filtered / pre-drain / undrained-user
    /// queries.
    #[default]
    Ivf,
    /// OPT-IN (`hnsw_ivf`): walk a resident in-memory HNSW graph built over
    /// every row's Sq16 codes, bypassing the grid, cell selection, and disk
    /// reads. Built at drain and held resident (RAM-pinned) for corpora
    /// `<= hnsw_max_docs`; above that ceiling the graph is not built. The
    /// `_ivf` suffix names the fallback: correctness never depends on the
    /// graph being present — a missing graph (pre-drain, above the ceiling,
    /// or a different column) always serves `ivf`. Search walks the graph at
    /// the `k`-scaled `ef` law.
    HnswIvf,
    /// OPT-IN (`flat_ivf`): scan a resident 4-bit plane exhaustively and
    /// return the codes' own ranking. No grid, no cells, no graph — and no
    /// resident Sq16 plane, which is the point: 0.5 bytes/dim, against 2.0 for
    /// every other mode. The codec sets the recall ceiling: 16 levels per
    /// coordinate measures ~0.93 recall@10 on dbpedia-1536, a declared trade,
    /// not a defect. (The persisted form carries a codec tag, so a finer or
    /// coarser plane is a future variant, not a format change.)
    ///
    /// Per-query work is linear in the corpus, so this is the embedded-scale
    /// trade: lowest resident footprint at a declared recall, bounded by
    /// `flat_max_docs`. Above that ceiling — or pre-drain, or on a filtered
    /// query, or for a column the plane was not built for — queries serve
    /// `ivf`, exactly as they do when a graph is absent. The `_ivf` suffix
    /// names that fallback, as it does for [`Self::HnswIvf`]: a mode is
    /// spelled as the chain it actually serves, so nothing about where a query
    /// lands is hidden in the name.
    FlatIvf,
}

/// Cluster router for `search_mode = ivf`: how a query selects which cells or
/// clusters to read. Selected by `vector.ivf_router`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum IvfRouter {
    /// Grid routing to cells, then the manifest's stamped per-cell width — the
    /// established path. An explicit opt-out from `auto`: forced verbatim, no
    /// per-table gating.
    Stamped,
    /// Opt-in: score fine centroids via an HNSW over the resident fp32 fine
    /// centroids and read the top `global_fine_fanout` clusters, bypassing the
    /// grid. A cold-read win at scale. Forced verbatim (no per-table gating).
    CentroidGraph,
    /// DEFAULT. Pick the router per hidden-vector table at query time —
    /// `centroid_graph` only where it wins (a concentrated calibrated fanout at
    /// large scale, at or above the scale floor), else `stamped`. The floor is
    /// kept equal to `hnsw_max_docs` so the graph takes over exactly where the
    /// resident HNSW drops out. See
    /// [`VectorSettings::centroid_graph_concentration_ratio`] and
    /// [`VectorSettings::centroid_graph_scale_floor_docs`].
    #[default]
    Auto,
}

/// Vector-index build / search / drain tuning knobs. Grouped so the
/// vector-specific levers don't crowd the top-level namespace. All
/// have defaults equal to the engine's built-in behavior; a fresh
/// install never needs to set any of them.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct VectorSettings {
    /// Absolute cap on fine IVF centroids probed per vector search.
    /// `None` (the default) derives the budget from `nprobe` and the
    /// number of eligible superfiles at query time; `Some(n)` forces
    /// exactly `n`.
    pub inner_budget: Option<usize>,
    /// Per-cell fine-probe floor — the minimum number of fine IVF
    /// clusters probed inside each selected cell. The user-table routing
    /// default takes this value; the hidden index's per-table stamp in
    /// the manifest overrides it. Pairs with [`Self::fine_nprobe_pct`]
    /// as `max(floor, floor(pct × clusters))`.
    pub fine_nprobe_floor: usize,
    /// Recall the drain calibration targets when it stamps this table's
    /// probe laws — the recall/latency lever. The width crossing takes
    /// this value directly and the depth stages take a padded form of
    /// it (see `supertable::opann`), so lowering it narrows width,
    /// depth and the rerank budget together.
    ///
    /// Measured on Cohere-10M (768d cosine, 1K official queries):
    /// 0.99 → recall@10 0.9972 / p50 19.4 ms; 0.993 → 0.9959 / 16.1 ms;
    /// 0.93 → 0.9693 / 8.4 ms; 0.90 → 0.9577 / 8.4 ms. Serving recall
    /// runs ABOVE the target (the crossings are discrete, so the
    /// smallest width or depth that clears the bar usually overshoots
    /// it), and below ~0.93 the k=10 latency stops responding — the
    /// remaining cost is per-cell and per-query overhead, not rows.
    pub target_recall: f64,
    /// Proportional fine-probe fraction for UNFILTERED vector search:
    /// probe `floor(pct × the cell's fine-cluster count)` so depth scales
    /// with cell size. `0.0` (the default) turns the proportional depth
    /// off, leaving the fixed floor. Filtered queries always ignore it.
    pub fine_nprobe_pct: f64,
    /// Serve-time near-tie window on the exact-fine cell ranking, for
    /// the law-served DEFAULT path (#515): selection keeps following
    /// the ranking past the stamped width while each next cell's exact
    /// fine score stays within this relative window of the winner's.
    /// Decisive geometry cliffs below any sane value and serves
    /// byte-identically; flat-scored corpora (question-vs-passage
    /// retrieval) follow their own evidence. The default is the
    /// measured real-query truth-cell slack p99 — a per-deployment
    /// lever here because the drain sample (corpus rows) cannot
    /// measure real-query slack, the same distribution mismatch that
    /// under-stamped the width law on such corpora.
    pub serve_near_tie_slack: f32,
    /// Cap on the #515 admit extension as a multiple of the stamped
    /// `width_for_k` (see [`DEFAULT_VECTOR_ADMIT_EXTENSION_MULT`]). Anchors
    /// admission to the target-aware width; `1` disables the extension.
    pub admit_extension_mult: usize,
    /// K-means training points per centroid for the drain's per-cell
    /// sub-builds. Higher trains on more points (slower, tighter
    /// clusters).
    pub kmeans_pts_per_centroid: usize,
    /// Query search mode for the hidden vector index (unfiltered path).
    /// Default `ivf`; `global_fine_centroid` is experimental (see
    /// [`VectorSearchMode`]).
    pub search_mode: VectorSearchMode,
    /// For `search_mode = hnsw_ivf`: which resident plane the graph walk
    /// scores candidates on. Every variant re-ranks its final beam on the
    /// full Sq16 plane, so this decides which candidates reach the beam and
    /// what each costs — never the returned order. See
    /// [`VectorHnswPlane`] for each variant's bytes and rebuild semantics.
    /// Ignored under any other search mode.
    pub hnsw_plane: VectorHnswPlane,
    /// For `search_mode = ivf`: the cluster router — the established stamped
    /// grid, or the centroid-HNSW over the resident fp32 fine centroids.
    /// Ignored under `search_mode = hnsw_ivf`.
    pub ivf_router: IvfRouter,
    /// For `ivf_router = centroid_graph`: number of fine clusters the query
    /// reads (globally scored, clamped to the table's total). The default
    /// (1024) defers to the per-table stamped `fanout_for_k` (auto-calibrated at
    /// drain), falling back to 1024 only when the table carries no stamp; an
    /// explicit non-default value overrides the stamp for the whole table
    /// (manual tuning / fanout sweeps), capped at `centroid_graph_max_fanout`;
    /// an explicit `0` also defers to the stamp (never disabling an engaged
    /// graph). See `config.yaml` for sizing guidance. Ignored otherwise.
    pub global_fine_fanout: usize,
    /// For `ivf_router = centroid_graph`: the exact-rerank depth per
    /// scanned fine cluster. `0` (default) sizes it from the vector width
    /// and `k`; a non-zero value keeps `k·rerank_mult` rows per cluster. A
    /// caller-set `rerank_mult` wins over both. Scoped here so tuning it
    /// never touches the stamped / filtered / user-table paths.
    pub global_fine_rerank_mult: usize,
    /// For `ivf_router = centroid_graph`: apply the rerank budget PER FINE
    /// CLUSTER (pool `fanout·k·rerank_mult`, independent of how clusters
    /// group into coarse cells) and exact-rerank the pool's best 1-bit
    /// estimates (`global_fine_rerank_shortlist`), instead of a per-cell
    /// budget cut down by a proportional global 1-bit shortlist. On by
    /// default; `false` restores the legacy per-cell + proportional-cut path.
    pub global_fine_per_cluster_budget: bool,
    /// For `ivf_router = centroid_graph` with `global_fine_per_cluster_budget`
    /// on: how many of the pooled candidates, best 1-bit estimate first, are
    /// exact-reranked per query. `0` (default) sizes it from the vector width
    /// and `k` (about 5,000 at 768 dims and wider, at `k = 10`); a non-zero
    /// value is used as is (never under `k`). No effect until the pool is
    /// larger than the shortlist.
    pub global_fine_rerank_shortlist: usize,
    /// For `ivf_router = centroid_graph`: store the graph as a full copy plus
    /// one small change per drain, instead of whole after every drain.
    pub centroid_graph_as_steps: bool,
    /// For `ivf_router = centroid_graph`: coalesce the selected clusters
    /// within each cell into contiguous reads. Ignored otherwise.
    pub global_fine_coalesce: bool,
    /// For `ivf_router = centroid_graph`: the centroid-HNSW walk's `ef`
    /// (candidate breadth). `0` = auto (`fanout * 2`). Ignored otherwise.
    pub global_fine_graph_ef: usize,
    /// For `ivf_router = centroid_graph`: build and walk the centroid graph
    /// on 1-bit (sign-quantized) centroids instead of fp32. Shrinks the
    /// resident centroid set ~32x — the lever for 1T-scale routing — at the
    /// cost of a coarser walk. Off by default; the serve path rebuilds the
    /// router fresh from resident centroids when this flips, so no persisted
    /// fp32 topology is reused. Ignored otherwise.
    pub global_fine_centroid_graph_1bit: bool,
    /// Hybrid rescue for `global_fine_centroid_graph_1bit`: when > 1, the
    /// 1-bit walk fetches `fanout * this` candidates and fp32 EXACT-rescores
    /// them down to `fanout` (the admit path's 1-bit-shortlist → fp32-confirm,
    /// applied to centroid routing). Recovers the recall pure 1-bit selection
    /// loses at low sign-code resolution, dim-agnostically. `0`/`1` = off
    /// (pure 1-bit). Defaults to 2. Ignored unless the 1-bit knob is on.
    pub global_fine_centroid_graph_hybrid_widen: usize,
    /// For the 1-bit hybrid: build the centroid-graph TOPOLOGY (edges) under
    /// fp32 instead of 1-bit, so the walk follows true geometry and reaches
    /// the real-neighbor clusters (the 1-bit walk then only orders within
    /// reachable nodes, which the fp32 rescore fixes). Edges are built once at
    /// drain where fp32 is free; only 1-bit codes stay resident for the walk.
    /// Closes the coverage gap a 1-bit-built topology leaves. Off by default.
    pub global_fine_centroid_graph_fp32_topology: bool,
    /// For the 1-bit hybrid: admit candidates for fp32 refine by a self-measured
    /// error bound instead of refining the whole `widen*fanout` set. Exact-scores
    /// a top-k seed, measures the 1-bit-estimate-to-exact residual, and admits a
    /// further candidate only if its estimate minus that residual could still
    /// reach the k-th exact — so fp32 refine (and the on-demand fp32 fetch) touch
    /// only the few clusters that could be top-k (turbopuffer's "<1% reranked").
    /// `widen` then just sets the walk breadth. Off by default.
    pub global_fine_centroid_graph_error_bound: bool,
    /// For the 1-bit hybrid: generate candidates by a FLAT 1-bit scan over every
    /// centroid instead of the HNSW walk. Full coverage (no mis-navigation) and,
    /// at 1B-scale (~114k live centroids), ~1ms of Hamming — cheaper than a wide
    /// walk whose ef heap churn dominates. The graph walk is for the true-1T
    /// regime where a flat scan is too slow. Off by default.
    pub global_fine_centroid_graph_flat_scan: bool,
    /// The memory win. When set, the 1-bit-hybrid router does NOT
    /// hold the fp32 fine centroids resident: it keeps only the 1-bit code slab
    /// (BitScorer) plus per-node fetch keys, and reads the proposed clusters'
    /// fp32 centroids ON-DEMAND from the (NVMe-spilled, page-cache-evictable)
    /// CentroidSection for the refine. The resident routing set drops ~32×
    /// (fp32 centroids → 1-bit), which is the difference between fitting and
    /// OOM at 10B+. No-op unless `global_fine_centroid_graph_1bit` is also set.
    /// Off by default.
    pub global_fine_centroid_graph_ondemand_fp32: bool,
    /// For `ivf_router = auto`: the concentration threshold. `auto` uses
    /// `centroid_graph` only when the calibrated fanout selects a real SUBSET
    /// of the fine clusters — `stamped_fanout < ratio × total_fine_clusters`.
    /// When the fanout clamped to ≈ the total there is no subset to concentrate
    /// on, so the graph can buy nothing and `auto` picks `stamped`. Documented
    /// starting point, tunable; the final value comes from a real-corpus sweep.
    pub centroid_graph_concentration_ratio: f64,
    /// For `ivf_router = auto`: the scale floor (hidden-table doc count) below
    /// which `auto` picks `stamped`. The selected clusters coalesce into a
    /// cold-read win only at large N — the centroid graph measured a win at 10M+
    /// and a loss at 1M, where the selection is spread too thin across cells to
    /// coalesce. Documented starting point (10M), tunable; final value from a
    /// real-corpus sweep. A `0` value is rejected at load and reverts to the
    /// default (a 0 floor would route below-scale tables to a graph that loses
    /// there).
    pub centroid_graph_scale_floor_docs: u64,
    /// Ceiling on the fanout the router's recall calibration considers — the
    /// widest number of global fine clusters the calibration sweep selects and
    /// scores per query, and thus the deepest fanout it can stamp. It bounds the
    /// calibration cost regardless of corpus size (the total fine-cluster count
    /// grows with N): the sweep never selects more than this many clusters, so
    /// the single per-query cluster read the calibrator relies on stays bounded.
    /// The grid's `width × fine` prior remains the sweep's lower seed. Reads at
    /// query time are still governed by the stamped per-`k` fanout, which this
    /// only caps. Default 4096 (≈ `512 · √(N/1e6)` at 100M).
    pub centroid_graph_max_fanout: usize,
    /// For `ivf_router = auto`: how far below `hnsw_register_floor` the router's
    /// fanout-calibration acceptance bar may relax toward the router's OWN
    /// measured recall ceiling. The router scores the same Sq16 codes as the
    /// stamped grid and so shares its within-cell recall ceiling; on hard/high-
    /// dim data that ceiling sits under the absolute floor, and grading the
    /// router against a bar its shared codec can't reach would reject it at
    /// parity with the grid it replaces. This bounds the relaxation so a
    /// genuinely collapsed router (ceiling far under the floor) is still
    /// rejected. `0` keeps the strict absolute floor. Documented starting point.
    pub centroid_graph_parity_gap: f64,
    /// For `search_mode = hnsw_ivf`: the upper bound on the calibration ef grid —
    /// the drain sweeps [`HNSW_EF_CANDIDATES`] up to this ceiling and stamps
    /// the winning `ef` per table into the persisted bundle. Must be at least
    /// the smallest candidate (128). Ignored under any other search mode.
    pub hnsw_ef_ceil: usize,
    /// For `search_mode = hnsw_ivf`: the `ef_construction` beam used when
    /// building the resident HNSW (build-time only). Higher = better-
    /// connected graph => lower query latency at fixed recall, at a linear
    /// build cost and no extra resident memory. Ignored under any other
    /// search mode.
    pub hnsw_ef_construction: usize,
    /// For `search_mode = hnsw_ivf`: a serve-time override of the per-query beam.
    /// `0` (the default) serves each query at the beam from the stamped k→ef
    /// curve (`ef_for_k`). A non-zero value overrides that curve and walks every
    /// query at this fixed `ef` (still floored at the over-fetch width) — a
    /// serve-only knob (no rebuild) for tracing the recall/latency curve of an
    /// already-built graph at chosen beams. Ignored under any other search mode.
    pub hnsw_ef_search: usize,
    /// For `search_mode = hnsw_ivf`: base-layer (layer-0) graph degree. This is
    /// the recall lever for high-dimensional vectors — the base layer must be
    /// denser as dimension grows or greedy search under-finds the true
    /// neighbors. `0` (the default) lets the drain calibrator pick it (sweep
    /// over `HNSW_M0_CANDIDATES` to the recall bar); a non-zero value overrides
    /// that per table. Memory and the persisted graph scale with `docs × m0`,
    /// bounded by `hnsw_max_docs`. The upper-layer degree stays fixed (cheap) —
    /// only the base layer moves recall.
    pub hnsw_m0: usize,
    /// Register floor for the GRAPH index: the recall its calibrated `(m0, ef)`
    /// must reach before the drain publishes it. Below this the graph is not
    /// registered and queries serve `ivf`.
    ///
    /// Stated as a number rather than derived from `target_recall`. One derived
    /// value used to gate both index types, which meant the only way to accept
    /// a deliberately coarse flat plane was to lower `target_recall` — a
    /// table-wide knob that also detunes the ivf width laws answering filtered
    /// queries. Measured cost of that coupling: filtered recall@10 fell to
    /// 0.792 against the bench's 0.80 floor purely as a side effect of testing
    /// a coarse plane.
    pub hnsw_register_floor: f64,
    /// Register floor for the FLAT index, same contract, its own number.
    ///
    /// Separate because the two floors answer different questions. The graph is
    /// a latency optimization over a correct scan, so its floor is a quality
    /// bar: a graph that cannot match the table's target has no reason to
    /// exist. A flat plane is a memory trade the operator chose, and its
    /// recall ceiling is set by the codec — 16 levels per coordinate measures
    /// ~0.93 recall@10 on dbpedia-1536 — so a quality-bar default would leave
    /// the mode unable to register at all. This floor's job is narrower: catch
    /// a plane that is BROKEN (degenerate ruler, mis-sliced section, recall
    /// collapsed toward random) rather than one that is merely coarse. The
    /// default is a tripwire well below any healthy plane; an operator who
    /// wants a bar raises it.
    pub flat_register_floor: f64,

    /// For `search_mode = hnsw_ivf` with a lossy [`Self::hnsw_plane`]: how many
    /// of the walk's nearest candidates to re-rank on full Sq16 before
    /// returning the top `k`. Clamped to `[k, ef]`. Wider recovers more of the
    /// coarse walk's ranking loss but adds Sq16 scores to the tail; recall
    /// saturates well below `ef` (256 is the knee for k ≤ 100). Ignored when
    /// `hnsw_plane = sq16` (the walk already scores Sq16) or under any other
    /// search mode.
    pub hnsw_refine_k: usize,
    /// For `search_mode = hnsw_ivf`: scale ceiling for the per-row **data**
    /// graph. The resident data HNSW is built at drain and persisted only
    /// when the table's doc count ≤ this; above it, only the centroid graph
    /// is built and `hnsw` queries fall back to the scan path. The
    /// centroid graph itself is built at any scale.
    pub hnsw_max_docs: u64,
    /// For `search_mode = flat_ivf`: scale ceiling for the resident 4-bit plane.
    /// Built at drain and persisted only when the table's doc count ≤ this;
    /// above it queries fall back to `ivf`.
    ///
    /// Deliberately far below [`Self::hnsw_max_docs`], and for a different
    /// reason. The graph's ceiling is a RAM bound — the graph fits or it does
    /// not. A flat scan's cost is linear in the corpus, so its ceiling is a
    /// LATENCY bound: it is the point past which touching every row stops
    /// being the right trade, regardless of whether the plane still fits.
    pub flat_max_docs: u64,
    /// For `search_mode = hnsw_ivf`: row cap for the cheap calibration *probe*. On
    /// a larger corpus, calibrate on a subsample of this many rows first; a
    /// probe that cannot register (optimistic subsample recall) skips the
    /// expensive full build → ivf, while a probe that registers proceeds to the
    /// authoritative full-corpus calibration. Gates on distribution, not size.
    pub hnsw_probe_max_docs: u64,
    /// Doc count above which a merged cell superfile is split into two
    /// sub-cells during hidden-index maintenance.
    pub cell_split_doc_cap: u64,
    /// Ashman-D threshold that triggers a modality-driven cell split. `0.0`
    /// keeps the plain `cell_split_doc_cap` trigger; `> 0` splits a cell whose
    /// tentative two-means partition is bimodal by at least this D (with
    /// `cell_split_doc_cap` demoted to a hard ceiling).
    pub cell_split_modality_d: f64,
    /// How much the corpus must grow since the last full recalibration before
    /// `optimize` runs another one. A split or a lagging rerank law also
    /// trigger it; a drain that only appended rows does not. `0.0`
    /// recalibrates on any growth.
    pub recal_growth_fraction: f64,
    /// How user-superfile clusters align to the global cell grid.
    pub user_centroids: CentroidAlignment,
    /// Most user superfiles the hidden-index drain materializes per batch
    /// before publishing that batch's cell superfiles. A batch also closes
    /// at the rows a share of the process's free memory holds, so a few
    /// superfiles with many rows each are not loaded together. `-1` = no
    /// superfile count (batches bound by memory alone); `0` = skip the drain
    /// entirely.
    pub drain_batch_superfiles: i64,
    /// Target storage amplification for boundary-only drain
    /// replication. `1.2` lets the drain add at most `0.2 × rows`
    /// extra copies of rows near a Voronoi boundary; `<= 1.0` disables
    /// replication.
    pub drain_replica_target_factor: f32,
    /// Most user rows one hidden-index drain takes on; the rest wait for the
    /// next drain. `0` sets no fixed limit. Either way a drain also takes no
    /// more rows than its scratch disk can spill.
    pub drain_max_rows: u64,
    /// Per-cell consolidation op the drain applies.
    pub drain_consolidate: DrainConsolidate,
    /// Route drain-side cell assignment through a centroid HNSW built once
    /// per drain (default `true`), instead of the 1-bit shortlist + exact
    /// rescore. The graph reaches the same placement far faster as the grid
    /// grows; `false` is the kill-switch back to the shortlist path. Small
    /// grids always take the exact path regardless of this flag.
    pub drain_graph_assign: bool,
    /// Place each drained row in the cell of its nearest FINE centroid (found by
    /// walking the centroid-router graph, read from the hidden table's slow-state
    /// section) instead of the nearest coarse cell centroid, so drain placement
    /// matches how the `centroid_graph` router routes queries (default `true`).
    /// Only takes effect when the table's router resolves to `centroid_graph` and
    /// the drain graph-assign path is active; `false` forces coarse cell-centroid
    /// placement even then (the isolation switch for a placement A/B).
    pub global_fine_drain_placement: bool,
    /// Read fan-out for the drain's superfile opens. `auto` resolves
    /// to one in-flight read per hardware thread, floored at the
    /// background-fill default and capped at 64.
    pub drain_read_concurrency: ThreadCount,
    /// CPU threads for maintenance-compaction compute (cell splits'
    /// k-means, child builds, and the probe-law recalibration scan — the `optimize()` /
    /// hidden-compaction path; nothing on the ingest commit path rides
    /// this pool). `auto` (default) resolves to all hardware threads: an
    /// explicit optimize owns the machine it runs on. Cap it when
    /// optimize is scheduled CONCURRENTLY with latency-critical
    /// foreground work and must not contend for CPU.
    pub maintenance_threads: ThreadCount,
    /// Cell count for the **user** table's grid, trained at the first commit —
    /// controls user-superfile cell packing and pre-drain query routing.
    /// Stamped into the manifest at create; changing it later affects new
    /// tables only.
    pub user_cell_count: usize,
    /// Cell count for the **hidden** vector index grid, trained at the same
    /// first commit. Independent of `user_cell_count` so the pre-drain and
    /// post-drain grids can be tuned separately; the drain reads this grid
    /// verbatim.
    pub hidden_cell_count: usize,
    /// Hidden vector-index compaction target superfile size (MiB). Distinct
    /// from the user table's `compaction.target_superfile_size_mb`; a
    /// packed cell shard stays a merge candidate until it reaches this.
    pub compaction_target_mb: u64,
    /// Hidden vector-index fragment-count merge trigger: consolidate a cell
    /// once it has this many shards (default `2`, so any two shards merge). See
    /// [`CompactionSettings::min_superfiles_for_merge`] for the size-OR-count
    /// semantics; the hidden index carries no byte floor of its own.
    pub compaction_min_superfiles_for_merge: u64,
    /// Hidden vector-index compaction per-pass memory ceiling (MiB). Caps
    /// the input bytes packed into one merge, so it must stay >=
    /// `compaction_target_mb` or the target is never reached.
    pub compaction_max_memory_mb: u64,
}

impl Default for VectorSettings {
    fn default() -> Self {
        Self {
            inner_budget: None,
            fine_nprobe_floor: DEFAULT_VECTOR_FINE_NPROBE_FLOOR,
            target_recall: DEFAULT_VECTOR_TARGET_RECALL,
            fine_nprobe_pct: DEFAULT_VECTOR_FINE_NPROBE_PCT,
            serve_near_tie_slack: DEFAULT_VECTOR_SERVE_NEAR_TIE_SLACK,
            admit_extension_mult: DEFAULT_VECTOR_ADMIT_EXTENSION_MULT,
            kmeans_pts_per_centroid: DEFAULT_VECTOR_KMEANS_PTS_PER_CENTROID,
            search_mode: VectorSearchMode::Ivf,
            hnsw_plane: VectorHnswPlane::default(),
            ivf_router: IvfRouter::Auto,
            global_fine_fanout: DEFAULT_VECTOR_GLOBAL_FINE_FANOUT,
            global_fine_rerank_mult: DEFAULT_VECTOR_GLOBAL_FINE_RERANK_MULT,
            global_fine_per_cluster_budget: DEFAULT_VECTOR_GLOBAL_FINE_PER_CLUSTER_BUDGET,
            global_fine_rerank_shortlist: DEFAULT_VECTOR_GLOBAL_FINE_RERANK_SHORTLIST,
            centroid_graph_as_steps: DEFAULT_VECTOR_CENTROID_GRAPH_AS_STEPS,
            global_fine_coalesce: false,
            global_fine_graph_ef: 0,
            global_fine_centroid_graph_1bit: false,
            global_fine_centroid_graph_hybrid_widen:
                DEFAULT_VECTOR_GLOBAL_FINE_CENTROID_GRAPH_HYBRID_WIDEN,
            global_fine_centroid_graph_fp32_topology: false,
            global_fine_centroid_graph_error_bound: false,
            global_fine_centroid_graph_flat_scan: false,
            global_fine_centroid_graph_ondemand_fp32: false,
            centroid_graph_concentration_ratio: DEFAULT_CENTROID_GRAPH_CONCENTRATION_RATIO,
            centroid_graph_scale_floor_docs: DEFAULT_CENTROID_GRAPH_SCALE_FLOOR_DOCS,
            centroid_graph_max_fanout: DEFAULT_CENTROID_GRAPH_MAX_FANOUT,
            centroid_graph_parity_gap: DEFAULT_CENTROID_GRAPH_PARITY_GAP,
            hnsw_ef_ceil: DEFAULT_VECTOR_HNSW_EF_CEIL,
            hnsw_ef_construction: DEFAULT_VECTOR_HNSW_EF_CONSTRUCTION,
            hnsw_ef_search: DEFAULT_VECTOR_HNSW_EF_SEARCH,
            hnsw_m0: DEFAULT_VECTOR_HNSW_M0,
            hnsw_register_floor: DEFAULT_VECTOR_HNSW_REGISTER_FLOOR,
            flat_register_floor: DEFAULT_VECTOR_FLAT_REGISTER_FLOOR,
            hnsw_refine_k: DEFAULT_VECTOR_HNSW_REFINE_K,
            hnsw_max_docs: DEFAULT_VECTOR_HNSW_MAX_DOCS,
            flat_max_docs: DEFAULT_VECTOR_FLAT_MAX_DOCS,
            hnsw_probe_max_docs: DEFAULT_VECTOR_HNSW_PROBE_MAX_DOCS,
            cell_split_doc_cap: DEFAULT_VECTOR_CELL_SPLIT_DOC_CAP,
            cell_split_modality_d: DEFAULT_VECTOR_CELL_SPLIT_MODALITY_D,
            recal_growth_fraction: DEFAULT_VECTOR_RECAL_GROWTH_FRACTION,
            user_centroids: CentroidAlignment::Local,
            drain_batch_superfiles: DEFAULT_VECTOR_DRAIN_BATCH_SUPERFILES,
            drain_replica_target_factor: DEFAULT_VECTOR_DRAIN_REPLICA_TARGET_FACTOR,
            drain_max_rows: DEFAULT_VECTOR_DRAIN_MAX_ROWS,
            drain_consolidate: DrainConsolidate::Kmeans,
            drain_graph_assign: DEFAULT_VECTOR_DRAIN_GRAPH_ASSIGN,
            global_fine_drain_placement: DEFAULT_VECTOR_GLOBAL_FINE_DRAIN_PLACEMENT,
            drain_read_concurrency: ThreadCount::Auto,
            maintenance_threads: ThreadCount::Auto,
            user_cell_count: DEFAULT_VECTOR_USER_CELL_COUNT,
            hidden_cell_count: DEFAULT_VECTOR_HIDDEN_CELL_COUNT,
            compaction_target_mb: DEFAULT_VECTOR_COMPACTION_TARGET_MB,
            compaction_min_superfiles_for_merge: DEFAULT_VECTOR_COMPACTION_MIN_SUPERFILES_FOR_MERGE,
            compaction_max_memory_mb: DEFAULT_VECTOR_COMPACTION_MAX_MEMORY_MB,
        }
    }
}

/// Diagnostic and hardware-capability toggles. Each gates
/// instrumentation or forces a slower path for A/B measurement; none
/// change query results. Default: all `false`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(default)]
pub struct DiagnosticsSettings {
    /// Accumulate per-phase timers during the vector drain build.
    pub drain_build_timers: bool,
    /// Emit top-level optimize() phase timers ([optphase]: drain / split / merge
    /// / recalibrate / settle / compact_total / router_cache) plus the merge
    /// splice-vs-rebuild split ([optmerge]). Off by default; a measuring stick
    /// for compaction scaling work.
    pub optimize_phase_timers: bool,
    /// Emit the FTS builder's finish-phase profile.
    pub fts_profile: bool,
    /// Capture the object-store I/O timeline.
    pub io_timeline: bool,
    /// Force the AVX2 vector-distance path even where AVX-512 is
    /// available (A/B measurement).
    pub disable_avx512: bool,
    /// Force the scalar vector-distance path even where AVX2 is
    /// available (A/B measurement).
    pub disable_avx2: bool,
    /// Skip the disk cache's lazy background fill so foreground-only
    /// read behavior can be measured (A/B measurement).
    pub disable_background_fill: bool,
    /// Choose a ranked query's superfiles by their stored ceilings alone,
    /// never from the term index's tiers or level heads, so their effect on
    /// the same index can be measured (A/B measurement).
    pub disable_tier_selection: bool,
    /// Most rounds a tier merge or a level-head selection reads — a round
    /// is a block per term per superfile in play, or a level per term and
    /// layer — so the opens saved by further rounds can be measured against
    /// their cost; `0` leaves each to its own stop rule (A/B measurement).
    pub tier_rounds: u32,
}

/// Gc settings used by `optimize()`'s bundled gc sweep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcSettings {
    /// Minimum age an unreferenced object must reach before it's deleted.
    pub safety_gap: Duration,
}

impl Default for GcSettings {
    fn default() -> Self {
        Self {
            safety_gap: DEFAULT_GC_SAFETY_GAP,
        }
    }
}

impl GcSettings {
    /// Gc settings with the given safety gap;
    pub fn with_safety_gap(mut self, gap: Duration) -> Self {
        self.safety_gap = gap;
        self
    }
}

/// Which columns of an edge table carry the graph `optimize()` builds a
/// resident adjacency index over. A node is a row of some table — its
/// table's name and its stable `_id` — so an edge is four columns: the
/// source row's table (a string) and `_id` (the engine's `Decimal128` id
/// type), and the destination row's.
#[cfg(feature = "graph-index")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AdjacencySpec {
    pub(crate) src_table: String,
    pub(crate) src_id: String,
    pub(crate) dst_table: String,
    pub(crate) dst_id: String,
}

/// Which parts of `optimize()` run. All on by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct OptimizeSteps {
    /// Check the graph edge columns before changing anything.
    #[cfg(feature = "graph-index")]
    pub check_adjacency_spec: bool,
    /// Move pending vectors into their cells.
    pub drain_hidden_cells: bool,
    /// Run compaction (its own parts are picked by [`CompactionSteps`]).
    pub compact: bool,
    /// Pre-build the vector router so the next query doesn't have to.
    pub router_cache_warmup: bool,
    /// Index the superfiles the term index does not list.
    pub refresh_term_index: bool,
    /// Rebuild the graph adjacency index.
    #[cfg(feature = "graph-index")]
    pub refresh_adjacency_spec: bool,
    /// Delete superfiles no longer in use.
    pub gc: bool,
    /// Clean up finished update/delete logs.
    pub gc_sweep_once: bool,
}

impl Default for OptimizeSteps {
    fn default() -> Self {
        Self {
            #[cfg(feature = "graph-index")]
            check_adjacency_spec: true,
            drain_hidden_cells: true,
            compact: true,
            router_cache_warmup: true,
            refresh_term_index: true,
            #[cfg(feature = "graph-index")]
            refresh_adjacency_spec: true,
            gc: true,
            gc_sweep_once: true,
        }
    }
}

/// Options for [`crate::Supertable::optimize`].
///
/// Additional operation kinds (e.g. vector-index maintenance) will be
/// added here without breaking this type.
#[derive(Debug, Clone, Default)]
pub struct OptimizeOptions {
    pub(crate) compaction: CompactionSettings,
    pub(crate) gc: GcSettings,
    pub(crate) steps: OptimizeSteps,
    /// The edge columns of a table whose rows are a graph; set, `optimize()`
    /// builds and publishes the resident adjacency index the graph walks
    /// read, as it builds the `hnsw` graph over a vector column.
    #[cfg(feature = "graph-index")]
    pub(crate) adjacency: Option<AdjacencySpec>,
}

impl OptimizeOptions {
    /// Options for a compaction-only optimize with the given settings.
    pub fn compact(settings: CompactionSettings) -> Self {
        Self {
            compaction: settings,
            ..Self::default()
        }
    }

    /// Treat the table's rows as a graph's edges between rows — the source
    /// row's table name and `_id` in `src_table` / `src_id`, the
    /// destination's in `dst_table` / `dst_id` — and have `optimize()` build
    /// and publish the resident adjacency index over them, in the lifecycle
    /// of the `hnsw` graph: one content-addressed blob referenced from the
    /// manifest, fetched once per generation and decoded into memory, kept
    /// by GC while referenced, and rebuilt when the rows, the table's
    /// deletes or these columns change. Edges are directed: a walk follows
    /// an edge from its source row to its destination row only, so an
    /// undirected graph is written as two rows per edge. Behind the
    /// `graph-index` feature, off the curated public surface. The columns
    /// are checked against the table's schema before `optimize()` changes
    /// anything; a column that is missing or of the wrong type fails it
    /// there.
    #[cfg(feature = "graph-index")]
    pub fn with_adjacency(
        mut self,
        src_table: &str,
        src_id: &str,
        dst_table: &str,
        dst_id: &str,
    ) -> Self {
        self.adjacency = Some(AdjacencySpec {
            src_table: src_table.to_string(),
            src_id: src_id.to_string(),
            dst_table: dst_table.to_string(),
            dst_id: dst_id.to_string(),
        });
        self
    }

    /// Override the gc settings `optimize()`'s bundled sweep uses.
    pub fn with_gc(mut self, gc: GcSettings) -> Self {
        self.gc = gc;
        self
    }

    /// Pick which parts of `optimize()` run.
    pub fn with_steps(mut self, steps: OptimizeSteps) -> Self {
        self.steps = steps;
        self
    }
}

/// How compaction treats the probe-law recalibration — the O(N) query-serving
/// calibration, separate from the drain/split/merge storage work. Only
/// recalibration is gated by this; the storage work follows its own steps.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RecalibratePolicy {
    /// Engine decides: recalibrate when the live superfile set changed since the
    /// pre-pass snapshot, or the rerank law lags its pool.
    #[default]
    Auto,
    /// Always recalibrate this optimize, regardless of the Auto condition — for a
    /// final optimize before serving, when the laws must reflect the full corpus.
    Force,
    /// Skip recalibration this optimize; drain/split/merge still run if their
    /// steps are on. For a repeated-optimize ingest loop where no query is served
    /// until a later, deliberately recalibrated optimize.
    Skip,
}

/// What a reindex repairs, per superfile.
///
/// Two things go out of date independently — the on-disk layout and the
/// terms — and repairing the terms costs far more. The mode chooses how
/// much to repair; [`ReindexMode::Auto`] decides per superfile, so a file
/// that is only behind on layout never pays for a re-analysis it does not
/// need.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ReindexMode {
    /// Give each superfile the cheapest repair that makes it current:
    /// [`ReindexMode::Rewrite`] where only its layout is behind,
    /// [`ReindexMode::Reanalyze`] where its terms are.
    ///
    /// The default, because it is the only mode that leaves no stale
    /// superfile behind and charges the expensive repair only where it is
    /// the one that works.
    #[default]
    Auto,
    /// Bring each superfile's index into the current on-disk layout,
    /// keeping its terms.
    ///
    /// Cheap: postings are copied, not rebuilt. Recovers the pruning the
    /// newer layout allows. Does not fix terms produced by an older
    /// analyzer — nothing that copies postings can — so superfiles whose
    /// terms are stale are left alone and reported.
    Rewrite,
    /// Rebuild terms by re-analyzing the text each superfile stored, and
    /// bring the layout current as a side effect.
    ///
    /// Expensive: every document is tokenized again and every index
    /// rebuilt. This is what repairs a table whose terms predate a change
    /// in how text is analyzed — a query analyzed one way cannot find
    /// terms written another. Columns whose text was never stored cannot
    /// be repaired and are reported.
    ///
    /// Applies to every stale superfile, including ones whose recorded
    /// revision says their terms are already current — which is the only
    /// thing this offers over [`ReindexMode::Auto`], and the reason to
    /// reach for it is not trusting that record.
    Reanalyze,
}

/// What a reindex repairs.
///
/// Tiered by where the thing lives, so the two ways this grows are two
/// different edits: a new *kind* of target — the manifest, the tombstone
/// sidecars — is a variant here, while a new index inside a superfile is
/// a variant of [`SuperfileIndex`]. Only superfile indexes have a repair
/// today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReindexTarget {
    /// An index held inside each superfile.
    Superfile(SuperfileIndex),
}

impl Default for ReindexTarget {
    fn default() -> Self {
        Self::Superfile(SuperfileIndex::default())
    }
}

/// Which of a superfile's indexes a reindex repairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SuperfileIndex {
    /// The full-text index. Vectors, the Parquet body and the hidden
    /// vector index are copied or left untouched.
    #[default]
    Fts,
}

/// Knobs for [`crate::Supertable::reindex`].
///
/// No sizing knobs, because a reindex has nothing to decide there: it
/// rewrites every stale superfile, one in and one out, so there is no
/// target size to pack toward and no fill threshold to clear. Taking
/// [`CompactionSettings`] instead would hand a caller three knobs the
/// operation ignores.
// Every field's default is its type's, so the derive cannot drift from
// the enums it defers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ReindexOptions {
    /// What to repair. Defaults to the superfile full-text index, the
    /// only one with a repair today; a default naming one index can never
    /// silently widen to cover another.
    pub target: ReindexTarget,
    /// How much to repair. Defaults to [`ReindexMode::Auto`], which gives
    /// each superfile the cheapest repair that makes it current.
    pub mode: ReindexMode,
    /// How old a sealed tombstone sidecar has to be, in milliseconds,
    /// before a rewrite treats it as abandoned and takes it over.
    ///
    /// `None`, the default, uses the table's
    /// [`CompactionSettings::stale_seal_timeout_ms`]: the seal is the same
    /// guard and a reindex job takes it the same way, so a table that
    /// tuned it for compaction meant it for this too. A value here
    /// overrides that for one run.
    pub stale_seal_timeout_ms: Option<u64>,
}

impl ReindexOptions {
    /// Repair layouts only, leaving superfiles whose terms are stale
    /// untouched and reported.
    pub fn rewriting() -> Self {
        Self {
            mode: ReindexMode::Rewrite,
            ..Self::default()
        }
    }

    /// Re-analyze every stale superfile, including ones whose recorded
    /// revision says their terms are current.
    pub fn reanalyzing() -> Self {
        Self {
            mode: ReindexMode::Reanalyze,
            ..Self::default()
        }
    }

    /// Repair `target` instead of the default.
    pub fn with_target(mut self, target: ReindexTarget) -> Self {
        self.target = target;
        self
    }

    /// Repair to `mode` instead of the default.
    pub fn with_mode(mut self, mode: ReindexMode) -> Self {
        self.mode = mode;
        self
    }

    /// Override the table's seal-takeover age for this run.
    pub fn with_stale_seal_timeout_ms(mut self, ms: u64) -> Self {
        self.stale_seal_timeout_ms = Some(ms);
        self
    }
}

/// Persistent storage backend selected by [`StorageSettings`].
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StorageBackend {
    /// In-memory-only supertable; no durable storage is
    /// attached by config.
    #[default]
    None,
    /// Local filesystem provider rooted at
    /// [`StorageSettings::local_root`].
    LocalFs,
    /// AWS S3 provider rooted at
    /// `s3://storage.bucket/storage.prefix`.
    S3,
    /// Azure Blob provider; `storage.bucket` names the container,
    /// rooted at `azure://storage.bucket/storage.prefix`.
    Azure,
    /// GCS provider rooted at `gs://storage.bucket/storage.prefix`.
    Gcs,
}

/// Config-side spelling for disk-cache cold-fetch mode. Kept
/// separate from the runtime enum so serde naming stays stable
/// without coupling config format to internal module layout.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StorageColdFetchMode {
    /// Parallel range GETs serve both the foreground reader and the
    /// disk-cache fill. Foreground returns after the range fetches;
    /// pwrite, mmap, and cache registration finish in the background.
    /// Uses one copy of superfile bandwidth per cold miss.
    HybridWithPrefetch,
    /// Single-range sequential fetches (no background fill). Useful
    /// for constrained environments where parallelism is undesirable.
    RangeOnly,
    /// Foreground returns a lazy reader and a background task fills
    /// the disk cache asynchronously. With manifest open-batch bytes
    /// present, open issues zero superfile-object GETs; otherwise it
    /// fetches the parquet tail plus vector/FTS open ranges. First
    /// query pays per-cluster range GETs; subsequent queries resolve
    /// from mmap once the fill completes.
    #[default]
    LazyForegroundWithBackgroundFill,
}

/// Storage + disk-cache settings applied by
/// [`crate::supertable::SupertableOptions::apply_config`].
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct StorageSettings {
    /// Which backend to attach. `none` preserves the old
    /// in-memory-only behavior.
    pub backend: StorageBackend,
    /// Local filesystem root when `backend: local_fs`.
    pub local_root: Option<PathBuf>,
    /// Root directory for temporary scratch files. A table with a disk
    /// cache keeps its temporary files in the cache's folder instead, where
    /// they share the disk sized for the table.
    pub scratch_root: Option<PathBuf>,
    /// Object-store bucket name (used by the `s3` backend).
    pub bucket: Option<String>,
    /// Credentials/tuning for the backend, keyed by `object_store`
    /// config strings (`aws_*` / `azure_*`). Empty → ambient identity.
    pub storage_options: HashMap<String, String>,
    /// Logical key prefix inside the bucket. All manifest and
    /// superfile objects are written under
    /// `<bucket>/<prefix>/<manifest|superfiles>/…`. Empty means the
    /// bucket root. Not used by the `local_fs` backend (use
    /// `local_root` instead).
    pub prefix: String,
    /// Disk-cache root. When set with any persistent backend,
    /// `apply_config` attaches a `DiskCacheStore` so reads go
    /// through the object-store lazy/cached path.
    pub disk_cache_root: Option<PathBuf>,
    pub disk_budget_bytes: u64,
    /// Byte budget for the content-addressed manifest-part cache, kept
    /// in a `manifest-parts/` subdirectory of `disk_cache_root`. The
    /// loader reads part bytes from local disk on a hit instead of
    /// fetching from object storage. A limit of its own, and what the
    /// cache holds also counts against `disk_budget_bytes`, the budget of
    /// the superfile-content cache. Default 2 GiB. This is
    /// the working room for objects fetched a piece at a time (the term
    /// index's slices); on top of it the cache holds the table's current
    /// manifest whole (a hidden vector index's cache, its state and
    /// centroid section), growing and shrinking with them.
    pub manifest_disk_budget_bytes: u64,
    pub cold_fetch_mode: StorageColdFetchMode,
    pub cold_fetch_streams: usize,
    pub cold_fetch_chunk_bytes: u64,
    /// Global cap on concurrent background superfile fills. See
    /// [`crate::supertable::reader_cache::DiskCacheConfig::prefetch_concurrency`].
    pub prefetch_concurrency: usize,
    /// Minimum age (seconds) before an mmap'd superfile is
    /// considered cold and eligible for eviction by the sweep.
    /// Default: 300 s (5 min). Prevents thrashing on superfiles
    /// that just finished their background fill.
    pub mmap_cold_threshold_secs: u64,
    /// Interval (seconds) between mmap eviction sweeps. The sweep
    /// drops pages for superfiles older than
    /// `mmap_cold_threshold_secs` and not accessed since the
    /// previous sweep. Default: 75 s.
    pub mmap_sweep_interval_secs: u64,
    /// How long a background superfile fill yields to foreground
    /// queries holding the same superfile's lazy reader before it
    /// downloads anyway. Default: 10 s. `0` promotes immediately;
    /// a superfile under continuous query load would otherwise never
    /// go idle, so the fill would never run and the reader would stay
    /// in its heap-resident lazy state for the life of the process.
    /// See
    /// [`crate::supertable::reader_cache::DiskCacheConfig::promotion_defer_timeout`].
    pub promotion_defer_timeout_secs: u64,
}

impl Default for StorageSettings {
    fn default() -> Self {
        Self {
            backend: StorageBackend::None,
            local_root: None,
            scratch_root: None,
            bucket: None,
            storage_options: HashMap::new(),
            prefix: String::new(),
            disk_cache_root: None,
            disk_budget_bytes: DEFAULT_DISK_BUDGET_BYTES,
            manifest_disk_budget_bytes: DEFAULT_MANIFEST_DISK_BUDGET_BYTES,
            cold_fetch_mode: StorageColdFetchMode::LazyForegroundWithBackgroundFill,
            cold_fetch_streams: DEFAULT_COLD_FETCH_STREAMS,
            cold_fetch_chunk_bytes: DEFAULT_COLD_FETCH_CHUNK_BYTES,
            prefetch_concurrency: DEFAULT_PREFETCH_CONCURRENCY,
            mmap_cold_threshold_secs: DEFAULT_MMAP_COLD_THRESHOLD_SECS,
            mmap_sweep_interval_secs: DEFAULT_MMAP_SWEEP_INTERVAL_SECS,
            promotion_defer_timeout_secs: DEFAULT_PROMOTION_DEFER_TIMEOUT_SECS,
        }
    }
}

/// Default disk-cache byte budget exposed in the shipped config (10 GiB).
const DEFAULT_DISK_BUDGET_BYTES: u64 = 10 * (1 << 30);
/// Default manifest-part cache byte budget (2 GiB). Parts are small
/// (KB–few MB each), so this holds a large working set of parts.
const DEFAULT_MANIFEST_DISK_BUDGET_BYTES: u64 = 2 * (1 << 30);
/// Default parallel cold-fetch streams at the config layer.
const DEFAULT_COLD_FETCH_STREAMS: usize = 8;
/// Default concurrent background full-superfile fills.
pub(crate) const DEFAULT_PREFETCH_CONCURRENCY: usize = 8;
/// Default idle age (seconds) before an mmap is swept.
const DEFAULT_MMAP_COLD_THRESHOLD_SECS: u64 = 300;
/// Default background mmap-sweep period (seconds).
const DEFAULT_MMAP_SWEEP_INTERVAL_SECS: u64 = 75;
/// Default window a background fill yields to same-superfile foreground
/// queries before promoting anyway (seconds).
///
/// Derived from the runtime-side default rather than restated, so the YAML
/// default and [`DiskCacheConfig`]'s can never drift apart.
///
/// [`DiskCacheConfig`]: crate::supertable::reader_cache::DiskCacheConfig
const DEFAULT_PROMOTION_DEFER_TIMEOUT_SECS: u64 = DEFAULT_PROMOTION_DEFER_TIMEOUT.as_secs();

fn default_id_column() -> String {
    "_id".to_string()
}

/// Thread count specifier — either `auto` (defer to a runtime
/// default) or an explicit positive integer.
///
/// In YAML / env, the value can be the string `"auto"` (case-
/// insensitive) or a positive integer. The serialized form is
/// `"auto"` for [`ThreadCount::Auto`] and the integer otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreadCount {
    /// Resolve at runtime to a hardware-aware default supplied by
    /// the consumer (typically a function of `num_cpus`).
    #[default]
    Auto,
    /// Use exactly this many threads. Clamped to `≥ 1` at
    /// resolution time.
    Fixed(usize),
}

impl ThreadCount {
    /// Resolve to a concrete thread count. `Auto` falls back to
    /// `default_for_auto`; both branches clamp the result to
    /// `≥ 1` so we never construct a zero-thread rayon pool.
    pub fn resolve_or_default(self, default_for_auto: usize) -> usize {
        match self {
            Self::Auto => default_for_auto.max(1),
            Self::Fixed(n) => n.max(1),
        }
    }
}

impl<'de> Deserialize<'de> for ThreadCount {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ThreadCount;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"auto\" or a positive integer")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.eq_ignore_ascii_case("auto") {
                    Ok(ThreadCount::Auto)
                } else {
                    v.parse::<usize>().map(ThreadCount::Fixed).map_err(|e| {
                        de::Error::custom(format!(
                            "thread count must be \"auto\" or a positive integer; \
                                 got {v:?} ({e})"
                        ))
                    })
                }
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                self.visit_str(&v)
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(ThreadCount::Fixed(v as usize))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                if v < 0 {
                    Err(de::Error::custom("thread count must be ≥ 0"))
                } else {
                    Ok(ThreadCount::Fixed(v as usize))
                }
            }
        }
        d.deserialize_any(V)
    }
}

impl Serialize for ThreadCount {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_str("auto"),
            Self::Fixed(n) => s.serialize_u64(*n as u64),
        }
    }
}

impl Config {
    /// How many compaction merge jobs a pass may run at once.
    ///
    /// An explicit setting is honored as written. Unset, the width derives
    /// from the maintenance pool, because merges run on that pool and more
    /// concurrent jobs than it has threads is width without throughput.
    ///
    /// This is a CPU ceiling only. The memory bound lives in the compaction
    /// runner, which admits another merge only while the host reports free memory
    /// — an observation, where this layer could only guess from the
    /// `max_merge_input_mb` cap. The one exception is a host with no procfs:
    /// nothing downstream can bound the merges there, so the derived width is 1.
    /// `compaction` is the settings the pass actually runs with, not
    /// necessarily `self.compaction`: the hidden vector index compacts under
    /// its own derived settings and resolves its own width from them.
    pub(crate) fn compaction_concurrency(&self, compaction: &CompactionSettings) -> usize {
        let maintenance = self
            .vector
            .maintenance_threads
            .resolve_or_default(available_parallelism().map(NonZeroUsize::get).unwrap_or(1));
        let resolved = match available_memory_bytes() {
            // Memory is observable, so the runner reads what this process may
            // actually spend — its cgroup ceiling where it has one, the host's
            // `MemAvailable` otherwise — between admissions, and stops
            // widening once less than its reserve share is free. That measures
            // what merges cost on this corpus, where this layer could only
            // guess from the `max_merge_input_mb` CAP, which real jobs are
            // routinely a fraction of. The derived value is then just the CPU
            // ceiling.
            Some(_) => maintenance,
            // No procfs: nothing downstream can bound the merges, so stay serial
            // rather than invent a width.
            None => 1,
        };
        // No upper clamp. An explicit setting is honored as written, and the
        // real bounds are structural: the merges in flight never exceed the jobs
        // the pass actually planned, memory narrows it further wherever the
        // host reports any, and compaction's input opens ride a process-wide
        // semaphore that bounds object-store fan-out on its own.
        compaction.max_concurrent_jobs.unwrap_or(resolved).max(1)
    }

    /// Load from the standard hierarchy. See module docs for the
    /// precedence order.
    pub fn load() -> Result<Self, ConfigError> {
        Self::from_figment(default_figment())
    }

    /// Load from only the embedded defaults — no file or env
    /// overrides. Useful for tests and for documenting what the
    /// shipped default is independent of any host environment.
    pub fn defaults() -> Result<Self, ConfigError> {
        let mut cfg: Config = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .extract()?;
        cfg.clamp_vector_autotuning();
        cfg.validate()?;
        Ok(cfg)
    }

    /// Extract from a caller-provided figment. Used by tests so they
    /// don't have to touch the real filesystem or env. Public so
    /// downstream crates can build their own layered config (e.g. a
    /// CLI that adds a `--config-file` source) without duplicating
    /// the embedded-default + extraction machinery.
    pub fn from_figment(fig: Figment) -> Result<Self, ConfigError> {
        // Before extraction, because extraction is exactly where a retired key
        // would vanish without trace, and where a renamed one is folded into
        // its new field.
        Self::reject_retired_keys(&fig)?;
        let fig = Self::fold_renamed_keys(fig)?;
        let mut cfg: Config = fig.extract()?;
        cfg.clamp_vector_autotuning();
        cfg.validate()?;
        Ok(cfg)
    }

    /// Warn on and clamp the `ivf_router = auto` tuning knobs, which arrive off
    /// the same untrusted YAML surface as `target_recall` but — unlike it — had
    /// no guard, so a NaN / negative / nonsensical value silently disabled the
    /// gate (every `auto` table falling back to `stamped`) with no diagnostic.
    /// Clamp rather than reject: these are optional tuning knobs, so a bad value
    /// reverts to the shipped default with a loud warning instead of bricking
    /// the whole process. Mirrors [`WidthLawCalibration::new`]'s target_recall
    /// fallback, said once at load where the value is in hand.
    fn clamp_vector_autotuning(&mut self) {
        let v = &mut self.vector;
        // Concentration ratio: `fanout < ratio × total_fine`. A non-finite or
        // non-positive ratio makes the comparison meaningless (NaN is always
        // false → gate disabled); a ratio above 1 is nonsensical (the fanout is
        // clamped to the cluster total, so `> 1` makes concentration always
        // true). Valid range is (0, 1].
        if !(v.centroid_graph_concentration_ratio.is_finite()
            && v.centroid_graph_concentration_ratio > 0.0
            && v.centroid_graph_concentration_ratio <= 1.0)
        {
            tracing::warn!(
                got = v.centroid_graph_concentration_ratio,
                default = DEFAULT_CENTROID_GRAPH_CONCENTRATION_RATIO,
                "vector.centroid_graph_concentration_ratio must be finite and in (0, 1]; \
                 falling back to the default (a bad value silently disables ivf_router = auto)"
            );
            v.centroid_graph_concentration_ratio = DEFAULT_CENTROID_GRAPH_CONCENTRATION_RATIO;
        }
        // Scale floor: a 0 floor treats every table as "at scale", routing tiny
        // tables to the graph the floor exists to keep them off of (measured
        // loss below ~10M). Require a positive floor.
        if v.centroid_graph_scale_floor_docs == 0 {
            tracing::warn!(
                default = DEFAULT_CENTROID_GRAPH_SCALE_FLOOR_DOCS,
                "vector.centroid_graph_scale_floor_docs must be positive; falling back to the \
                 default (a 0 floor routes below-scale tables to a graph that loses there)"
            );
            v.centroid_graph_scale_floor_docs = DEFAULT_CENTROID_GRAPH_SCALE_FLOOR_DOCS;
        }
        // Max fanout: the calibration sweep's ceiling. A 0 collapses the sweep
        // to a single cluster (`max(1)`), stamping a degenerate fanout of 1.
        if v.centroid_graph_max_fanout == 0 {
            tracing::warn!(
                default = DEFAULT_CENTROID_GRAPH_MAX_FANOUT,
                "vector.centroid_graph_max_fanout must be positive; falling back to the default \
                 (a 0 ceiling collapses the fanout calibration sweep)"
            );
            v.centroid_graph_max_fanout = DEFAULT_CENTROID_GRAPH_MAX_FANOUT;
        }
        // Parity gap: a fraction in [0, 1). A negative gap is meaningless and a
        // gap at/above the floor would drive the acceptance bar to ~0 and engage
        // the router on any nonzero recall — reset either to the default.
        if !(0.0..1.0).contains(&v.centroid_graph_parity_gap) {
            tracing::warn!(
                default = DEFAULT_CENTROID_GRAPH_PARITY_GAP,
                got = v.centroid_graph_parity_gap,
                "vector.centroid_graph_parity_gap must be in [0, 1); falling back to the default"
            );
            v.centroid_graph_parity_gap = DEFAULT_CENTROID_GRAPH_PARITY_GAP;
        }
    }

    /// Fold every [`RENAMED_CONFIG_KEYS`] entry found under its old name into
    /// its new one, with a warning, and refuse a config that sets both.
    ///
    /// Over the layered files rather than per file: the layers fold into one
    /// map before extraction, so a serde alias on the field would have read
    /// a later file's old key beside an earlier file's new key as one field
    /// set twice, and failed the whole load on figment's duplicate-field
    /// error. Here the two names are seen as two keys, and the refusal says
    /// which one to rename.
    fn fold_renamed_keys(mut fig: Figment) -> Result<Figment, ConfigError> {
        for (old, new) in RENAMED_CONFIG_KEYS {
            let Ok(value) = fig.find_value(old) else {
                continue;
            };
            if fig.find_value(new).is_ok() {
                return Err(ConfigError::Invalid(format!(
                    "`{old}` and `{new}` are both set, and `{old}` is the old name of \
                     `{new}`: remove `{old}` (it may be in another of the layered \
                     config files) so one value is in force"
                )));
            }
            tracing::warn!(
                "`{old}` was renamed to `{new}`; the old key still loads but will be \
                 removed in a later release, so update the config file"
            );
            fig = fig.merge(Serialized::default(new, value));
        }
        Ok(fig)
    }

    /// Fail the load if any [`RETIRED_CONFIG_KEYS`] entry is present, naming
    /// its replacement.
    fn reject_retired_keys(fig: &Figment) -> Result<(), ConfigError> {
        for (retired, replacement) in RETIRED_CONFIG_KEYS {
            if fig.find_value(retired).is_ok() {
                return Err(ConfigError::Invalid(format!(
                    "`{retired}` was removed — use `{replacement}`. It is rejected \
                     rather than ignored so an upgrade cannot silently revert the \
                     behaviour this setting was pinning."
                )));
            }
        }
        Ok(())
    }

    /// Semantic checks that deserialization alone cannot express, run at
    /// load time so a bad config fails fast with a clear message instead of
    /// panicking or misbehaving at query time.
    fn validate(&self) -> Result<(), ConfigError> {
        // Create scratch root directory if it doesn't exist
        if let Some(path) = self.storage.scratch_root.as_deref() {
            fs::create_dir_all(path).map_err(|e| {
                ConfigError::Invalid(format!("storage.scratch_root {}: {e}", path.display()))
            })?;
        }

        let v = &self.vector;
        // The calibrator's ef grid starts at the smallest [`HNSW_EF_CANDIDATES`]
        // entry (128). A ceiling below that filters the grid to empty, so the
        // drain finds no registrable (m0, ef) and logs "graph-hostile" though
        // no sweep ever ran. Keep the ceiling at or above the smallest
        // candidate.
        const MIN_EF_CEIL: usize = 128;
        if v.hnsw_ef_ceil < MIN_EF_CEIL {
            return Err(ConfigError::Invalid(format!(
                "vector.hnsw_ef_ceil ({}) must be >= {MIN_EF_CEIL} (the smallest \
                 calibration ef candidate); a lower ceiling empties the sweep grid",
                v.hnsw_ef_ceil
            )));
        }
        // A recall target outside (0, 1] is meaningless and, shared with the
        // ivf stamping law, would silently mis-stamp both engines; an
        // unreachable one (e.g. > 1) would decline the graph on every table.
        if !(v.target_recall > 0.0 && v.target_recall <= 1.0) {
            return Err(ConfigError::Invalid(format!(
                "vector.target_recall must be in (0.0, 1.0], got {}",
                v.target_recall
            )));
        }
        if v.admit_extension_mult < 1 {
            return Err(ConfigError::Invalid(format!(
                "vector.admit_extension_mult ({}) must be >= 1 (1 = width-only)",
                v.admit_extension_mult
            )));
        }
        for (name, floor) in [
            ("vector.hnsw_register_floor", v.hnsw_register_floor),
            ("vector.flat_register_floor", v.flat_register_floor),
        ] {
            if !(0.0..=1.0).contains(&floor) {
                return Err(ConfigError::Invalid(format!(
                    "{name} must be in [0.0, 1.0], got {floor}"
                )));
            }
            // Warn, not reject: a floor above `target_recall` is a legal thing
            // to want (hold the resident index to a higher bar than the ivf
            // laws). It is warned because it is also what an unnoticed
            // MIGRATION looks like. The floors used to be derived as
            // `target_recall - hnsw_recall_slack`; a config that lowered
            // `target_recall` and never set the slack key carries nothing
            // retired, so the load succeeds and the floor silently snaps from
            // (say) 0.94 to the 0.98 default — after which an index that
            // calibrates at 0.96 de-registers at the next drain and the table
            // quietly serves ivf. Said once at load, where both numbers are in
            // hand, rather than at the drain that acts on it.
            if floor > v.target_recall {
                tracing::warn!(
                    "{name} = {floor} is above vector.target_recall = {}: an index that \
                     clears the target will still de-register, and the table will serve \
                     ivf. If you lowered target_recall and expected the floor to follow, \
                     set {name} explicitly — it is no longer derived from target_recall.",
                    v.target_recall
                );
            }
        }
        // An explicit base degree far above `ef_construction` is pure sentinel
        // padding: a build discovers at most ~`ef_construction` neighbors per
        // node, so slots beyond that stay empty (`ADJ_SENTINEL`) — wasted
        // persisted bytes (m0 = 1024 is ~40GB of sentinels at 10M rows for a
        // degree-<=200 graph). `hnsw_m0 = 0` means the calibrator picks it, so
        // only guard an explicit override. Allow modest headroom (the
        // calibrator's own top candidate slightly exceeds the default
        // `ef_construction`) but reject gross over-provisioning.
        const M0_HEADROOM_OVER_EF_CONSTRUCTION: usize = 2;
        let m0_ceiling = v
            .hnsw_ef_construction
            .saturating_mul(M0_HEADROOM_OVER_EF_CONSTRUCTION);
        if v.hnsw_m0 != 0 && v.hnsw_m0 > m0_ceiling {
            return Err(ConfigError::Invalid(format!(
                "vector.hnsw_m0 ({}) must be <= {m0_ceiling} ({M0_HEADROOM_OVER_EF_CONSTRUCTION}× \
                 vector.hnsw_ef_construction = {}) — a larger base degree is unreachable \
                 sentinel padding",
                v.hnsw_m0, v.hnsw_ef_construction
            )));
        }
        // The probe subsamples a corpus down to ~`hnsw_probe_max_docs` rows by
        // striding at `n / probe_cap`. A cap of 0 makes that stride a divide by
        // zero on any non-empty table, so require at least one row of headroom.
        if v.hnsw_probe_max_docs == 0 {
            return Err(ConfigError::Invalid(
                "vector.hnsw_probe_max_docs must be >= 1 — a 0 cap divides by zero when the \
                 probe strides the corpus down to the sample"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Build the standard layered figment used by [`Config::load`].
/// YAML files only — process env never participates.
fn default_figment() -> Figment {
    let mut fig = Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT));

    let etc = Path::new("/etc/infino/config.yaml");
    if etc.is_file() {
        fig = fig.merge(Yaml::file(etc));
    }

    if let Some(p) = user_config_path()
        && p.is_file()
    {
        fig = fig.merge(Yaml::file(p));
    }

    let cwd = Path::new("./infino.yaml");
    if cwd.is_file() {
        fig = fig.merge(Yaml::file(cwd));
    }

    fig
}

/// Resolve the user-level config path. Honors `XDG_CONFIG_HOME`
/// first; falls back to `$HOME/.config/infino/config.yaml`.
fn user_config_path() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        return Some(PathBuf::from(xdg).join("infino/config.yaml"));
    }
    env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".config/infino/config.yaml"))
}

#[cfg(test)]
mod tests {
    use std::{env, sync::Mutex};

    use figment::providers::Serialized;
    use serde_json::json;

    use super::*;
    use crate::supertable::reader_cache::DiskCacheConfig;

    /// Serialize tests that mutate process-global env so they don't
    /// race. `unsafe { std::env::set_var }` requires this in the 2024
    /// edition.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn embedded_default_loads_with_expected_value() {
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.supertable.commit_threshold_size_mb, 1024);
    }

    /// Drain graph-assign ships on, and the kill-switch parses to `false`.
    #[test]
    fn drain_graph_assign_defaults_on_and_toggles() {
        let cfg = Config::defaults().expect("defaults parse");
        assert!(
            cfg.vector.drain_graph_assign,
            "graph-routed drain assign is the shipped default"
        );
        let off = Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)).merge(
            Serialized::defaults(json!({ "vector": { "drain_graph_assign": false } })),
        ))
        .expect("kill-switch config loads");
        assert!(
            !off.vector.drain_graph_assign,
            "drain_graph_assign: false must reach the exact path"
        );
    }

    /// Fine-centroid drain placement ships on, and the isolation switch parses
    /// to `false` (the coarse arm of a placement A/B).
    #[test]
    fn global_fine_drain_placement_defaults_on_and_toggles() {
        let cfg = Config::defaults().expect("defaults parse");
        assert!(
            cfg.vector.global_fine_drain_placement,
            "fine-centroid drain placement is the shipped default"
        );
        let off = Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)).merge(
            Serialized::defaults(json!({ "vector": { "global_fine_drain_placement": false } })),
        ))
        .expect("isolation-switch config loads");
        assert!(
            !off.vector.global_fine_drain_placement,
            "global_fine_drain_placement: false must force coarse cell-centroid placement"
        );
    }

    /// A retired key must FAIL the load, not be quietly dropped.
    ///
    /// Nothing in the deserializer objects to an unknown key — no
    /// `deny_unknown_fields`, and figment discards what no field claims — so
    /// without this check a config that set `hnsw_sq8_walk: false` to walk Sq16
    /// would come back as the `sq8` default on upgrade: a different resident
    /// plane, a different per-open cost, and no diagnostic anywhere. The error
    /// has to name the replacement, because a bare "unknown key" would leave
    /// the reader to guess which knob took over.
    #[test]
    fn a_retired_config_key_is_rejected_and_names_its_replacement() {
        for value in [serde_json::json!(true), serde_json::json!(false)] {
            let fig =
                Figment::new()
                    .merge(Yaml::string(EMBEDDED_DEFAULT))
                    .merge(Serialized::defaults(serde_json::json!({
                        "vector": { "hnsw_sq8_walk": value }
                    })));
            let err = Config::from_figment(fig).expect_err("a retired key must fail the load");
            let ConfigError::Invalid(message) = &err else {
                panic!("expected a validation error, got {err:?}");
            };
            assert!(
                message.contains("hnsw_sq8_walk") && message.contains("hnsw_plane"),
                "the error must name both the retired key and its replacement: {message}"
            );
        }
        // Every entry in the table, not just the first: the generic scan covers
        // both today, but a refactor of `reject_retired_keys` could break
        // detection for an untested key with the suite green — handing an
        // operator's `hnsw_recall_slack: 0.02` a silent 0.98 floor, which is
        // the exact drift the retirement mechanism exists to prevent.
        for (retired, replacement) in RETIRED_CONFIG_KEYS {
            let key = retired
                .strip_prefix("vector.")
                .expect("every retired key is under `vector.` today");
            let fig =
                Figment::new()
                    .merge(Yaml::string(EMBEDDED_DEFAULT))
                    .merge(Serialized::defaults(serde_json::json!({
                        "vector": { key: 0.02 }
                    })));
            let err = Config::from_figment(fig).expect_err("a retired key must fail the load");
            let ConfigError::Invalid(message) = &err else {
                panic!("expected a validation error for `{retired}`, got {err:?}");
            };
            let named = replacement
                .split_whitespace()
                .next()
                .expect("a replacement names a key");
            assert!(
                message.contains(retired) && message.contains(named),
                "the error must name both `{retired}` and `{named}`: {message}"
            );
        }
        // The shipped default must not itself trip the check.
        Config::defaults().expect("embedded default carries no retired key");
        Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)))
            .expect("a clean config still loads");
    }

    /// The `hnsw` calibration knobs default to the shipped values, and
    /// validation rejects the cross-field combinations that would silently
    /// disable the recall bar or empty the calibration grid.
    #[test]
    fn hnsw_calibration_config_validates() {
        let cfg = Config::defaults().expect("defaults parse");
        assert_eq!(cfg.vector.hnsw_ef_ceil, 2048);
        // The serve-time beam override is off by default (the stamped k→ef curve
        // drives the beam) and accepts any positive fixed beam when set.
        assert_eq!(cfg.vector.hnsw_ef_search, 0);
        let overridden =
            Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)).merge(
                Serialized::defaults(json!({ "vector": { "hnsw_ef_search": 768 } })),
            ))
            .expect("ef override parses");
        assert_eq!(overridden.vector.hnsw_ef_search, 768);

        let invalid = |patch: serde_json::Value| {
            let fig = Figment::new()
                .merge(Yaml::string(EMBEDDED_DEFAULT))
                .merge(Serialized::defaults(patch));
            let err = Config::from_figment(fig).expect_err("must fail validation");
            assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        };

        // A ceiling below the smallest ef candidate empties the sweep grid.
        invalid(json!({ "vector": { "hnsw_ef_ceil": 64 } }));
        // Slack >= target collapses the register floor to zero.
        invalid(json!({ "vector": { "hnsw_register_floor": 1.5 } }));
        invalid(json!({ "vector": { "flat_register_floor": -0.1 } }));
        // An explicit m0 far above ef_construction is sentinel padding.
        invalid(json!({ "vector": { "hnsw_m0": 1024, "hnsw_ef_construction": 200 } }));
        // A 0 probe cap divides by zero when the probe strides the corpus.
        invalid(json!({ "vector": { "hnsw_probe_max_docs": 0 } }));
    }

    /// The `ivf_router = auto` thresholds default to the documented values and
    /// round-trip through a yaml/json override; the default router is `auto`.
    #[test]
    fn centroid_graph_auto_thresholds_default_and_override() {
        let cfg = Config::defaults().expect("defaults parse");
        assert_eq!(cfg.vector.centroid_graph_concentration_ratio, 0.5);
        assert_eq!(cfg.vector.centroid_graph_scale_floor_docs, 10_000_000);
        assert_eq!(
            cfg.vector.ivf_router,
            IvfRouter::Auto,
            "the default router is auto"
        );

        let overridden =
            Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)).merge(
                Serialized::defaults(json!({
                    "vector": {
                        "ivf_router": "stamped",
                        "centroid_graph_concentration_ratio": 0.25,
                        "centroid_graph_scale_floor_docs": 5_000_000
                    }
                })),
            ))
            .expect("auto thresholds parse");
        assert_eq!(overridden.vector.ivf_router, IvfRouter::Stamped);
        assert_eq!(overridden.vector.centroid_graph_concentration_ratio, 0.25);
        assert_eq!(overridden.vector.centroid_graph_scale_floor_docs, 5_000_000);
    }

    /// A misconfigured `ivf_router = auto` threshold clamps to the shipped
    /// default (with a load-time warning) instead of silently disabling the
    /// gate. Load still succeeds — these are tuning knobs, not hard errors.
    #[test]
    fn centroid_graph_auto_thresholds_clamp_on_misconfig() {
        let clamped = |patch: serde_json::Value| -> VectorSettings {
            Config::from_figment(
                Figment::new()
                    .merge(Yaml::string(EMBEDDED_DEFAULT))
                    .merge(Serialized::defaults(patch)),
            )
            .expect("clamped config still loads")
            .vector
        };

        // A negative / above-1 / NaN-equivalent ratio reverts to the default.
        assert_eq!(
            clamped(json!({ "vector": { "centroid_graph_concentration_ratio": -0.2 } }))
                .centroid_graph_concentration_ratio,
            DEFAULT_CENTROID_GRAPH_CONCENTRATION_RATIO,
        );
        assert_eq!(
            clamped(json!({ "vector": { "centroid_graph_concentration_ratio": 1.5 } }))
                .centroid_graph_concentration_ratio,
            DEFAULT_CENTROID_GRAPH_CONCENTRATION_RATIO,
        );
        // A 0 scale floor and a 0 max fanout both revert to their defaults.
        assert_eq!(
            clamped(json!({ "vector": { "centroid_graph_scale_floor_docs": 0 } }))
                .centroid_graph_scale_floor_docs,
            DEFAULT_CENTROID_GRAPH_SCALE_FLOOR_DOCS,
        );
        assert_eq!(
            clamped(json!({ "vector": { "centroid_graph_max_fanout": 0 } }))
                .centroid_graph_max_fanout,
            DEFAULT_CENTROID_GRAPH_MAX_FANOUT,
        );
        // A valid in-range ratio is left untouched.
        assert_eq!(
            clamped(json!({ "vector": { "centroid_graph_concentration_ratio": 0.75 } }))
                .centroid_graph_concentration_ratio,
            0.75,
        );
    }

    #[test]
    fn env_vars_do_not_override_config() {
        let _g = ENV_LOCK.lock().expect("acquire lock");
        // SAFETY: serialized via ENV_LOCK; cleanup at end.
        unsafe {
            env::set_var("INFINO_SUPERTABLE__COMMIT_THRESHOLD_SIZE_MB", "2048");
            env::set_var("INFINO_VECTOR__DRAIN_REPLICA_TARGET_FACTOR", "9.9");
            env::set_var("INFINO_DIAGNOSTICS__IO_TIMELINE", "true");
        }
        let cfg = Config::load().expect("load ignoring env");
        assert_eq!(
            cfg.supertable.commit_threshold_size_mb, 1024,
            "engine config must come from YAML only"
        );
        assert_eq!(cfg.vector.drain_replica_target_factor, 1.0);
        assert_eq!(cfg.vector.drain_max_rows, 0);
        assert!(!cfg.diagnostics.io_timeline);
        unsafe {
            env::remove_var("INFINO_SUPERTABLE__COMMIT_THRESHOLD_SIZE_MB");
            env::remove_var("INFINO_VECTOR__DRAIN_REPLICA_TARGET_FACTOR");
            env::remove_var("INFINO_DIAGNOSTICS__IO_TIMELINE");
        }
    }

    #[test]
    fn from_figment_with_yaml_layer_overrides_default() {
        let yaml = r#"
supertable:
  commit_threshold_size_mb: 512
"#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("layered yaml");
        assert_eq!(cfg.supertable.commit_threshold_size_mb, 512);
    }

    #[test]
    fn embedded_default_storage_is_in_memory_only() {
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.storage.backend, StorageBackend::None);
        assert_eq!(cfg.storage.bucket, None);
        assert_eq!(cfg.storage.disk_cache_root, None);
    }

    #[test]
    fn storage_s3_config_parses_bucket_prefix_and_cache() {
        let yaml = r#"
storage:
  backend: s3
  bucket: example-bucket
  prefix: infino-real-s3-integration/example
  disk_cache_root: /tmp/infino-cache
  cold_fetch_mode: lazy_foreground_with_background_fill
  cold_fetch_streams: 8
  cold_fetch_chunk_bytes: 4194304
"#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("parse config");
        assert_eq!(cfg.storage.backend, StorageBackend::S3);
        assert_eq!(cfg.storage.bucket.as_deref(), Some("example-bucket"));
        assert_eq!(cfg.storage.prefix, "infino-real-s3-integration/example");
        assert_eq!(
            cfg.storage.disk_cache_root.as_deref(),
            Some(Path::new("/tmp/infino-cache"))
        );
        assert_eq!(
            cfg.storage.cold_fetch_mode,
            StorageColdFetchMode::LazyForegroundWithBackgroundFill
        );
    }

    #[test]
    fn storage_azure_config_parses_container_as_bucket() {
        let yaml = r#"
storage:
  backend: azure
  bucket: infino-azure-container
  prefix: infino-real-azure-integration/example
"#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("parse config");
        assert_eq!(cfg.storage.backend, StorageBackend::Azure);
        assert_eq!(
            cfg.storage.bucket.as_deref(),
            Some("infino-azure-container")
        );
        assert_eq!(cfg.storage.prefix, "infino-real-azure-integration/example");
    }

    #[test]
    fn storage_gcs_config_parses_bucket() {
        let yaml = r#"
storage:
  backend: gcs
  bucket: infino-gcs-bucket
  prefix: tbl
"#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("parse config");
        assert_eq!(cfg.storage.backend, StorageBackend::Gcs);
        assert_eq!(cfg.storage.bucket.as_deref(), Some("infino-gcs-bucket"));
        assert_eq!(cfg.storage.prefix, "tbl");
    }

    #[test]
    fn last_yaml_wins_among_layers() {
        // Layer order: A (default 1024) → B (set 256) → C (set 4096).
        // Final value is 4096; the middle layer is shadowed.
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(
                "supertable:\n  commit_threshold_size_mb: 256\n",
            ))
            .merge(Yaml::string(
                "supertable:\n  commit_threshold_size_mb: 4096\n",
            ));
        let cfg = Config::from_figment(fig).expect("parse config");
        assert_eq!(cfg.supertable.commit_threshold_size_mb, 4096);
    }

    #[test]
    fn invalid_value_type_errors_clearly() {
        // String where number expected → figment surfaces a typed
        // deserialization error.
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(
                "supertable:\n  commit_threshold_size_mb: \"not-a-number\"\n",
            ));
        let err = Config::from_figment(fig).expect_err("expected error");
        let msg = err.to_string();
        assert!(
            msg.contains("commit_threshold_size_mb")
                || msg.contains("invalid type")
                || msg.contains("expected"),
            "expected a typed-error message; got {msg:?}"
        );
    }

    #[test]
    fn programmatic_override_via_serialized_provider() {
        // Demonstrates that downstream callers can layer a Rust
        // struct override on top of the file/env stack. Used in tests
        // and proves Serialized as a valid override surface.
        #[derive(Serialize)]
        struct SupertableOverride {
            commit_threshold_size_mb: u64,
        }
        #[derive(Serialize)]
        struct Override {
            supertable: SupertableOverride,
        }
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Serialized::defaults(Override {
                supertable: SupertableOverride {
                    commit_threshold_size_mb: 16,
                },
            }));
        let cfg = Config::from_figment(fig).expect("parse config");
        assert_eq!(cfg.supertable.commit_threshold_size_mb, 16);
    }

    #[test]
    fn user_config_path_uses_xdg_when_set() {
        let _g = ENV_LOCK.lock().expect("acquire lock");
        // SAFETY: serialized via ENV_LOCK.
        unsafe { env::set_var("XDG_CONFIG_HOME", "/tmp/xdg-test") };
        let p = user_config_path().expect("path");
        assert_eq!(p, PathBuf::from("/tmp/xdg-test/infino/config.yaml"));
        unsafe { env::remove_var("XDG_CONFIG_HOME") };
    }

    #[test]
    fn supertable_defaults_are_auto() {
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.supertable.reader_threads, ThreadCount::Auto);
        assert_eq!(cfg.supertable.writer_threads, ThreadCount::Auto);
    }

    #[test]
    fn memory_budget_defaults_to_measure_only() {
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.memory.connection_budget_bytes, 0);
    }

    #[test]
    fn process_limit_defaults_to_unset_and_parses_a_value() {
        // Unset means "take it from the cgroup", not "no limit".
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.memory.process_limit_bytes, None);
        let yaml = "memory:\n  process_limit_bytes: 1000\n";
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        assert_eq!(cfg.memory.process_limit_bytes, Some(1000));
    }

    #[test]
    fn decoded_column_cache_defaults_to_none_and_parses_a_value() {
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.memory.decoded_column_cache_bytes, 0);
        let yaml = "memory:\n  decoded_column_cache_bytes: 1000\n";
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        assert_eq!(cfg.memory.decoded_column_cache_bytes, 1000);
    }

    #[test]
    fn thread_count_parses_auto_string() {
        let yaml = r#"
commit_threshold_size_mb: 1024
supertable:
  reader_threads: auto
  writer_threads: AUTO
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        assert_eq!(cfg.supertable.reader_threads, ThreadCount::Auto);
        assert_eq!(cfg.supertable.writer_threads, ThreadCount::Auto);
    }

    #[test]
    fn thread_count_parses_integer() {
        let yaml = r#"
commit_threshold_size_mb: 1024
supertable:
  reader_threads: 8
  writer_threads: 4
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        assert_eq!(cfg.supertable.reader_threads, ThreadCount::Fixed(8));
        assert_eq!(cfg.supertable.writer_threads, ThreadCount::Fixed(4));
    }

    #[test]
    fn thread_count_rejects_garbage_string() {
        let yaml = r#"
commit_threshold_size_mb: 1024
supertable:
  reader_threads: banana
"#;
        let err = Config::from_figment(Figment::new().merge(Yaml::string(yaml)))
            .expect_err("expected error");
        let msg = err.to_string();
        assert!(
            msg.contains("auto") || msg.contains("positive integer") || msg.contains("banana"),
            "expected a typed-error message; got {msg:?}"
        );
    }

    #[test]
    fn thread_count_resolve_clamps_to_one() {
        assert_eq!(ThreadCount::Auto.resolve_or_default(0), 1);
        assert_eq!(ThreadCount::Fixed(0).resolve_or_default(8), 1);
        assert_eq!(ThreadCount::Auto.resolve_or_default(7), 7);
        assert_eq!(ThreadCount::Fixed(3).resolve_or_default(8), 3);
    }

    #[test]
    fn thread_count_yaml_layer_overrides_default() {
        let yaml = r#"
supertable:
  writer_threads: 4
  reader_threads: auto
"#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("layered yaml");
        assert_eq!(cfg.supertable.writer_threads, ThreadCount::Fixed(4));
        assert_eq!(cfg.supertable.reader_threads, ThreadCount::Auto);
    }

    #[test]
    fn user_config_path_falls_back_to_home() {
        let _g = ENV_LOCK.lock().expect("acquire lock");
        // SAFETY: serialized via ENV_LOCK.
        unsafe {
            env::remove_var("XDG_CONFIG_HOME");
            env::set_var("HOME", "/tmp/home-test");
        }
        let p = user_config_path().expect("path");
        assert_eq!(
            p,
            PathBuf::from("/tmp/home-test/.config/infino/config.yaml")
        );
        unsafe { env::remove_var("HOME") };
    }

    #[test]
    fn embedded_default_compaction_matches_spec() {
        let cfg = Config::defaults().expect("embedded default must parse");
        let c = &cfg.compaction;
        assert_eq!(
            c.target_superfile_size_mb,
            DEFAULT_COMPACTION_TARGET_SUPERFILE_SIZE_MB
        );
        assert_eq!(c.min_fill_percent, DEFAULT_COMPACTION_MIN_FILL_PERCENT);
        assert_eq!(
            c.max_merge_input_mb, DEFAULT_COMPACTION_MAX_MERGE_INPUT_MB,
            "target + 2048"
        );
    }

    #[test]
    fn cold_fetch_chunk_default_matches_the_reader_cache() {
        // A config built from defaults, through the shipped YAML or the
        // Rust `Default`, must download whole files in the chunk size the
        // reader cache was tuned for, not a smaller one.
        let cache_default = DiskCacheConfig::default().cold_fetch_chunk_bytes;
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.storage.cold_fetch_chunk_bytes, cache_default);
        assert_eq!(
            StorageSettings::default().cold_fetch_chunk_bytes,
            cache_default
        );
    }

    #[test]
    fn compaction_struct_default_equals_embedded_yaml() {
        // The Rust `Default` and the shipped YAML must not drift.
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.compaction, CompactionSettings::default());
    }

    #[test]
    fn compaction_yaml_layer_overrides_defaults() {
        let yaml = r#"
               compaction:
                    target_superfile_size_mb: 2048
                    min_fill_percent: 50
           "#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("layered yaml");
        assert_eq!(cfg.compaction.target_superfile_size_mb, 2048);
        assert_eq!(cfg.compaction.min_fill_percent, 50);
        assert_eq!(cfg.compaction.max_merge_input_mb, 3072);
    }

    /// A merge input cap set in the layered YAML, under the key's current
    /// name, is loaded.
    #[test]
    fn compaction_max_merge_input_mb_loads_under_its_name() {
        let yaml = r#"
               compaction:
                    max_merge_input_mb: 6144
           "#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("layered yaml");
        assert_eq!(cfg.compaction.max_merge_input_mb, 6144);
    }

    /// A config written before the rename keeps working: the old key
    /// `max_memory_mb` sets the same field. (The loader also logs a warning,
    /// which this does not capture.)
    #[test]
    fn compaction_max_memory_mb_is_the_legacy_key_of_max_merge_input_mb() {
        let yaml = r#"
               compaction:
                    max_memory_mb: 6144
           "#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("legacy key loads");
        assert_eq!(cfg.compaction.max_merge_input_mb, 6144);
        assert_eq!(
            RENAMED_CONFIG_KEYS,
            &[("compaction.max_memory_mb", "compaction.max_merge_input_mb")],
            "the legacy key is the one the loader warns about"
        );
    }

    /// The embedded default leaves every renamed key unset under its new
    /// name, or every config still using the old name would read as setting
    /// both and be refused.
    #[test]
    fn embedded_default_leaves_renamed_keys_unset() {
        let fig = Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT));
        for (old, new) in RENAMED_CONFIG_KEYS {
            assert!(
                fig.find_value(new).is_err(),
                "`{new}` is set in the embedded default, which would reject every \
                 config that still sets `{old}`"
            );
            assert!(
                fig.find_value(old).is_err(),
                "`{old}` in the embedded default"
            );
        }
        // The value still comes from the struct default, not from nowhere.
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(
            cfg.compaction.max_merge_input_mb,
            DEFAULT_COMPACTION_MAX_MERGE_INPUT_MB
        );
    }

    /// Both names in one file is a contradiction waiting to happen, so the
    /// load fails rather than picking one, and says which key to remove.
    #[test]
    fn compaction_max_memory_mb_beside_max_merge_input_mb_is_rejected() {
        let yaml = r#"
               compaction:
                    max_merge_input_mb: 6144
                    max_memory_mb: 3072
           "#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let err = Config::from_figment(fig).expect_err("both keys at once");
        let msg = err.to_string();
        assert!(
            msg.contains("remove `compaction.max_memory_mb`"),
            "the error says which key to remove: {msg}"
        );
    }

    /// The names clash across files too: a file updated to the new name
    /// under a later one still using the old name. The loader sees the
    /// layered files as one map, so this is refused by name rather than
    /// failing on a duplicate field, and a legacy key in a later file alone
    /// still wins over an earlier file that never set the new one.
    #[test]
    fn a_legacy_key_in_a_later_file_is_refused_beside_the_new_one_and_folded_alone() {
        let updated = "compaction:\n  max_merge_input_mb: 6144\n";
        let legacy = "compaction:\n  max_memory_mb: 4096\n";
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(updated))
            .merge(Yaml::string(legacy));
        let err = Config::from_figment(fig).expect_err("both names across files");
        let msg = err.to_string();
        assert!(
            msg.contains("remove `compaction.max_memory_mb`") && !msg.contains("duplicate"),
            "refused by name, not as a duplicate field: {msg}"
        );

        let unrelated = "compaction:\n  min_fill_percent: 40\n";
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(unrelated))
            .merge(Yaml::string(legacy));
        let cfg = Config::from_figment(fig).expect("the legacy key alone folds in");
        assert_eq!(cfg.compaction.max_merge_input_mb, 4096);
        assert_eq!(cfg.compaction.min_fill_percent, 40);
    }

    #[test]
    fn compaction_invalid_value_type_errors_clearly() {
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(
                "compaction:\n  target_superfile_size_mb: \"not-a-number\"\n",
            ));
        let err = Config::from_figment(fig).expect_err("expected error");
        let msg = err.to_string();
        assert!(
            msg.contains("target_superfile_size_mb")
                || msg.contains("invalid type")
                || msg.contains("expected"),
            "expected a typed-error message; got {msg:?}"
        );
    }

    #[test]
    fn compaction_min_fill_percent_rejects_out_of_u8_range() {
        // 256 overflows u8 — figment surfaces a typed error rather
        // than silently truncating.
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string("compaction:\n  min_fill_percent: 256\n"));
        let err = Config::from_figment(fig).expect_err("expected error");
        let msg = err.to_string();
        assert!(
            msg.contains("min_fill_percent")
                || msg.contains("256")
                || msg.contains("u8")
                || msg.contains("out of range")
                || msg.contains("invalid value"),
            "expected an out-of-range message; got {msg:?}"
        );
    }

    /// `ThreadCount` serializes back to its config spelling (`"auto"` /
    /// an integer), deserializes from an owned-string value, and
    /// rejects a negative integer and a wrong-typed value (the latter
    /// surfacing the visitor's `expecting` message).
    #[test]
    fn thread_count_serde_round_trips_and_rejects_bad_types() {
        // Serialize both variants.
        assert_eq!(
            serde_json::to_value(ThreadCount::Auto).expect("serialize auto"),
            json!("auto")
        );
        assert_eq!(
            serde_json::to_value(ThreadCount::Fixed(8)).expect("serialize fixed"),
            json!(8)
        );

        // Deserialize from an owned-string `Value` exercises the
        // `visit_string` arm (vs `visit_str` for borrowed input).
        let tc: ThreadCount =
            serde_json::from_value(json!("auto")).expect("deserialize owned string");
        assert!(matches!(tc, ThreadCount::Auto));

        // A negative integer is rejected by the signed-int visitor.
        assert!(serde_json::from_str::<ThreadCount>("-1").is_err());

        // A wrong-typed value (bool) fails through the default visitor,
        // which formats the `expecting` description.
        assert!(serde_json::from_str::<ThreadCount>("true").is_err());
    }

    #[test]
    fn embedded_default_vector_equals_struct_default() {
        // The shipped YAML and the Rust `Default` must not drift.
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.vector, VectorSettings::default());
        assert_eq!(cfg.vector.inner_budget, None);
        assert_eq!(cfg.vector.cell_split_doc_cap, 500_000);
        assert_eq!(cfg.vector.user_centroids, CentroidAlignment::Local);
        assert_eq!(cfg.vector.drain_consolidate, DrainConsolidate::Kmeans);
        assert_eq!(cfg.vector.drain_read_concurrency, ThreadCount::Auto);
    }

    /// What a deployment that says nothing gets. The shipped file leaves the
    /// key commented out, so this is the engine's own default arriving
    /// through the loader rather than the file echoing itself back.
    #[test]
    fn the_shipped_default_is_auto() {
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.supertable.crc_policy(), CrcVerification::Auto);
    }

    /// Where each policy verifies. The two questions are independent, and
    /// `Auto` is the only value that answers them differently: it is the
    /// whole of what "verify when bytes move, not when they are read" means.
    #[test]
    fn each_policy_decides_where_it_verifies() {
        let cases = [
            (CrcVerification::Always, true, true),
            (CrcVerification::Auto, false, true),
            (CrcVerification::Never, false, false),
        ];
        for (policy, on_open, on_landing) in cases {
            assert_eq!(policy.verifies_on_open(), on_open, "{policy:?} at an open");
            assert_eq!(
                policy.verifies_on_landing(),
                on_landing,
                "{policy:?} when bytes land"
            );
        }
    }

    /// `Never` means never, at either boundary. Worth its own assertion
    /// because the landing check was added after the open check, and an
    /// operator who turned verification off must not have it reappear
    /// somewhere new.
    #[test]
    fn never_verifies_at_neither_boundary() {
        assert!(!CrcVerification::Never.verifies_on_open());
        assert!(!CrcVerification::Never.verifies_on_landing());
    }

    /// A configuration naming neither field gets the default policy. This is
    /// the case every existing deployment without an opinion lands in.
    #[test]
    fn naming_neither_field_gives_the_default() {
        let settings = SupertableSettings::default();
        assert_eq!(settings.verify_crc_on_open, None);
        assert_eq!(settings.crc_verification, None);
        // Named, not compared against the constant: a test that reads the
        // constant back cannot notice the constant changing, which is the
        // one thing worth noticing here.
        assert_eq!(settings.crc_policy(), CrcVerification::Auto);
    }

    /// A user file naming only the deprecated boolean, layered over the
    /// shipped defaults the way a real deployment loads.
    ///
    /// This is the shape that matters, and the one a `Serialized` built from
    /// scratch cannot reproduce: whatever the shipped file sets is already
    /// present underneath, so a test that hands the loader a bare map proves
    /// nothing about what an operator's own config does.
    #[test]
    fn a_user_file_naming_only_the_deprecated_boolean_is_honoured() {
        for (set, expected) in [
            (true, CrcVerification::Always),
            (false, CrcVerification::Never),
        ] {
            let user_file = format!("supertable:\n  verify_crc_on_open: {set}\n");
            let cfg = Config::from_figment(
                Figment::new()
                    .merge(Yaml::string(EMBEDDED_DEFAULT))
                    .merge(Yaml::string(&user_file)),
            )
            .expect("a config naming only the deprecated field loads");
            assert_eq!(
                cfg.supertable.crc_policy(),
                expected,
                "verify_crc_on_open: {set} in a user file must still mean {expected:?}"
            );
        }
    }

    /// The deprecated boolean still decides the policy when it is the only
    /// thing set. The loader drops unknown fields silently, so dropping this
    /// field instead of honouring it would turn an operator's explicit choice
    /// into a default without any diagnostic.
    ///
    /// Nothing here sets `crc_verification`, not even to null: setting it is
    /// what hid this path in the first place, and a test that does it grades
    /// a configuration no operator writes.
    #[test]
    fn the_deprecated_boolean_is_still_honoured() {
        for (set, expected) in [
            (true, CrcVerification::Always),
            (false, CrcVerification::Never),
        ] {
            let cfg =
                Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)).merge(
                    Serialized::defaults(json!({
                        "supertable": { "verify_crc_on_open": set }
                    })),
                ))
                .expect("config with the deprecated field loads");
            assert_eq!(
                cfg.supertable.crc_policy(),
                expected,
                "verify_crc_on_open: {set} must still mean {expected:?}"
            );
        }
    }

    /// With both set the current field wins, so a deployment can adopt the
    /// new name without first deleting the old one.
    #[test]
    fn the_current_field_beats_the_deprecated_one() {
        let cfg = Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)).merge(
            Serialized::defaults(json!({
                "supertable": { "verify_crc_on_open": true, "crc_verification": "never" }
            })),
        ))
        .expect("config naming both loads");
        assert_eq!(cfg.supertable.crc_policy(), CrcVerification::Never);
    }

    /// Every value parses from the spelling the configuration file uses.
    #[test]
    fn every_policy_parses_from_yaml() {
        for (text, expected) in [
            ("auto", CrcVerification::Auto),
            ("always", CrcVerification::Always),
            ("never", CrcVerification::Never),
        ] {
            let cfg =
                Config::from_figment(Figment::new().merge(Yaml::string(EMBEDDED_DEFAULT)).merge(
                    Serialized::defaults(json!({
                        "supertable": { "crc_verification": text }
                    })),
                ))
                .unwrap_or_else(|e| panic!("crc_verification: {text} must parse: {e}"));
            assert_eq!(cfg.supertable.crc_policy(), expected);
        }
    }

    /// What each policy decides at an open. Pinned per value rather than
    /// left to the call sites, so moving any of them is a visible edit to a
    /// test that states the answer rather than an incidental change.
    #[test]
    fn each_policy_decides_whether_an_open_verifies() {
        assert!(CrcVerification::Always.verifies_on_open());
        assert!(!CrcVerification::Never.verifies_on_open());
        assert!(
            !CrcVerification::Auto.verifies_on_open(),
            "auto verifies where bytes arrive, so an open verifies nothing"
        );
    }

    #[test]
    fn embedded_default_diagnostics_all_off() {
        let cfg = Config::defaults().expect("embedded default must parse");
        assert_eq!(cfg.diagnostics, DiagnosticsSettings::default());
        assert!(!cfg.diagnostics.io_timeline);
        assert!(!cfg.diagnostics.disable_avx512);
    }

    #[test]
    fn vector_yaml_layer_overrides_defaults() {
        let yaml = r#"
vector:
  inner_budget: 4096
  cell_split_doc_cap: 100000
  user_centroids: global
  drain_consolidate: splice
  drain_replica_target_factor: 1.25
  drain_read_concurrency: 12
"#;
        let fig = Figment::new()
            .merge(Yaml::string(EMBEDDED_DEFAULT))
            .merge(Yaml::string(yaml));
        let cfg = Config::from_figment(fig).expect("layered yaml");
        assert_eq!(cfg.vector.inner_budget, Some(4096));
        assert_eq!(cfg.vector.cell_split_doc_cap, 100_000);
        assert_eq!(cfg.vector.user_centroids, CentroidAlignment::Global);
        assert_eq!(cfg.vector.drain_consolidate, DrainConsolidate::Splice);
        assert_eq!(cfg.vector.drain_replica_target_factor, 1.25);
        assert_eq!(cfg.vector.drain_read_concurrency, ThreadCount::Fixed(12));
        // Untouched keys fall through to the embedded default.
        assert_eq!(cfg.vector.drain_batch_superfiles, 64);
    }

    /// An arbitrary per-merge input cap. The figure carries no meaning: the
    /// test below asserts the derived width is INDEPENDENT of it.
    const ANY_BUDGET_MB: u64 = 3072;

    /// The derived width is a CPU ceiling, not a memory one.
    ///
    /// The memory bound belongs to the compaction runner, which admits merges
    /// only while the host reports free memory. Deriving it here could only
    /// divide by `max_merge_input_mb` — the cap the packer stops at, which real jobs
    /// rarely approach — so the width caps at the pool and nothing else.
    #[test]
    fn the_derived_width_is_the_pool_width_not_a_memory_estimate() {
        let cfg = Config::default();
        let derived = cfg.compaction_concurrency(&CompactionSettings {
            max_merge_input_mb: ANY_BUDGET_MB,
            ..CompactionSettings::default()
        });
        // Never zero, whatever the host — a zero would stall the merge loop.
        assert!(derived >= 1, "width must be at least one");
        // Crucially it does NOT scale with the memory budget: a four-fold
        // budget is the same width, because memory is judged downstream.
        let wide_budget = cfg.compaction_concurrency(&CompactionSettings {
            max_merge_input_mb: ANY_BUDGET_MB * 4,
            ..CompactionSettings::default()
        });
        assert_eq!(
            derived, wide_budget,
            "the config layer must not size width off the budget cap"
        );
    }

    /// An explicit setting is honored as written, in both directions.
    ///
    /// Deliberately unclamped: the merges in flight never exceed the jobs the
    /// pass planned, memory narrows it wherever the host reports any, and
    /// input opens ride a process-wide semaphore. A ceiling here would only
    /// second-guess an operator who asked for something specific.
    #[test]
    fn an_explicit_width_is_honored_as_written() {
        let cfg = Config::default();
        let serial = cfg.compaction_concurrency(&CompactionSettings {
            max_concurrent_jobs: Some(1),
            ..CompactionSettings::default()
        });
        assert_eq!(serial, 1, "an explicit 1 must stay serial");
        /// Wider than any pool this would run on, to prove nothing trims it.
        const VERY_WIDE: usize = 4096;
        let wide = cfg.compaction_concurrency(&CompactionSettings {
            max_concurrent_jobs: Some(VERY_WIDE),
            ..CompactionSettings::default()
        });
        assert_eq!(wide, VERY_WIDE, "an explicit width must not be trimmed");
    }

    /// The shipped default derives the width rather than forcing one: a serial
    /// pass was measured holding a 44-core box at a load average of 1.16.
    #[test]
    fn the_default_width_is_derived() {
        assert_eq!(CompactionSettings::default().max_concurrent_jobs, None);
    }
}
