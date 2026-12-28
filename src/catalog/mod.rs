// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Catalog layer — [`Connection`] and the `connect` entry points.
//!
//! A `Connection` is rooted at a URI (local dir, object-store prefix, or
//! `memory://`) and owns a `name → table` catalog. It is the entry point
//! to the public API: open a connection, then create / open / drop / list
//! tables, each of which is a [`Supertable`].
//!
//! The catalog is **validating** — `list_tables` reflects an
//! authoritative `name → record` map (persisted on the root storage for
//! durable backends, in-process for `memory://`), not a raw directory
//! scan, so it never lists a table that can't be opened.

mod cancel;
mod described;
pub mod hosted;
mod index_spec;
mod manifest;
mod options;
#[cfg(feature = "remote")]
mod remote;
mod search_tvf;
mod sql_page;
mod table;
mod uri;

#[cfg(test)]
use std::cell::Cell;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::{Error as IoError, ErrorKind},
    iter::once,
    ops::ControlFlow,
    panic,
    path::Path,
    sync::{
        Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use arrow::record_batch::RecordBatch;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
pub use cancel::QueryCancel;
use dashmap::DashMap;
use datafusion::{
    common::{
        SchemaError as DfSchemaError, TableReference,
        tree_node::{TreeNode, TreeNodeRecursion},
    },
    error::DataFusionError,
    execution::{context::SQLOptions, session_state::SessionState},
    logical_expr::{BinaryExpr, LogicalPlan, Operator},
    prelude::{Expr, SessionContext},
    sql::{
        parser::{DFParserBuilder, Statement as DFStatement},
        planner::{IdentNormalizer, object_name_to_table_reference},
        sqlparser::{
            ast::{
                CastKind, DataType as SqlDataType, ExactNumberInfo, Expr as SqlExpr, FunctionArg,
                FunctionArgExpr, FunctionArguments, GroupByExpr, Ident, Join, JoinConstraint,
                JoinOperator, Query, Select, SelectItem, SetExpr, Statement as SqlStatement,
                TableAlias, TableFactor, TableWithJoins, Value as SqlValue, Visit, Visitor,
                visit_expressions, visit_expressions_mut, visit_statements,
            },
            dialect::GenericDialect,
            keywords::Keyword,
            tokenizer::{Token, Tokenizer as SqlTokenizer},
        },
    },
};
use described::DescribedTable;
use futures::{StreamExt, TryStreamExt, stream};
pub(crate) use index_spec::DEFAULT_ROT_SEED;
pub use index_spec::{FtsField, IndexSpec, JsonPaths};
use manifest::{
    CATALOG_PATH, CatalogBody, KeptCatalog, TableEntry, VectorEntry, commit_catalog, read_catalog,
    read_catalog_kept, schema_from_ipc, schema_to_ipc,
};
pub use options::{ColdFetchMode, ConnectOptions, KeepBetweenQueries};
use sql_page::PlainRead;
pub use table::Supertable;
use tokio::{
    runtime::Runtime,
    sync::{Semaphore, SemaphorePermit},
};
use tracing::{Instrument, debug, info, warn};
use uri::{Backend, check_plain_http, parse_uri};

/// Most `AND` / `OR` connectives allowed in one SQL statement or mutation predicate: past a few
/// thousand, DataFusion's planner recursion overflows the stack and aborts. `IN (...)` is one
/// node, never counted.
pub(crate) const MAX_PREDICATE_CONNECTIVES: usize = 1024;

/// Fewest bytes one connective can occupy in SQL text; text shorter than
/// `MIN_BYTES_PER_CONNECTIVE * MAX_PREDICATE_CONNECTIVES` cannot reach the cap and skips the scan.
const MIN_BYTES_PER_CONNECTIVE: usize = 3;

/// Most digits a whole-number literal can carry and still be read exactly: `Decimal128`'s
/// precision, which is also the `_id` column's (`DECIMAL(38, 0)`).
const MAX_EXACT_INTEGER_DIGITS: usize = 38;

/// The file in a table's disk-cache directory naming the storage location of
/// the table generation its cached bytes belong to. The directory is keyed on
/// the stable table name, which a drop and re-create reuses; superfile keys
/// carry the location, so a later generation never reads an earlier one's
/// bytes, but nothing else would ever reclaim them. Not a superfile name, so
/// the cache's own scan leaves it alone.
const TABLE_CACHE_LOCATION_FILE: &str = ".table-location";

/// What `query_sql` answers a write with, from either read-only check.
const READ_ONLY_REFUSAL: &str =
    "query_sql is read-only; writes go through the table's append / update / delete API";

/// Most table opens a cancel can cut short that may be in flight at once, process-wide. Each holds
/// a thread of the I/O runtime's blocking pool (tokio's default 512), and an open needs more of
/// that pool for its own work (manifest decode, local file reads), so the bound stays well below
/// it: opens waiting on one table's build can never take every thread and stall the build they
/// wait on. Past it, an open runs on the calling thread, as it did before a cancel could reach it.
/// An `information_schema` describe and a freshness check made beside others take a slot too, and
/// wait for one rather than run inline.
const MAX_CANCELLABLE_OPENS: usize = 64;

/// The aggregates a statement may select and still read no statistics: a table's row count, which
/// the manifest holds. Matched against a call's printed text, upper-cased.
const ROW_COUNTS: [&str; 2] = ["COUNT(*)", "COUNT(1)"];

/// Most open tables one query checks for a newer commit, or tables it describes for
/// `information_schema`, at once. Each reads its pointer, and maybe its manifest, from storage: one
/// by one, the query would be as slow as the sum of those reads. Well below
/// [`MAX_CANCELLABLE_OPENS`], so one query leaves slots for others.
const TABLE_READ_CONCURRENCY: usize = 16;

/// Slots for the opens and describes [`MAX_CANCELLABLE_OPENS`] bounds.
static CANCELLABLE_OPENS: Semaphore = Semaphore::const_new(MAX_CANCELLABLE_OPENS);

#[cfg(test)]
thread_local! {
    /// How many opens this thread's queries sent to the blocking pool.
    static OPENS_ON_POOL: Cell<u64> = const { Cell::new(0) };
}

#[cfg(feature = "detailed-tracing")]
use crate::utils::trace::OpOrigin;
use crate::{
    InfinoError,
    config::{self, Config, DEFAULT_CONNECTION_BUDGET_BYTES},
    error::{datafusion_error, datafusion_planning_error},
    memory::{ConnectionMemoryBudget, SqlSpill, datafusion_pool::REPARTITION_FILE_MIN_BYTES},
    runtime_bridge::{bridge_on_runtime, bridge_sync_to_async, carry_span, shared_io_runtime},
    runtime_metrics::{
        io::{UsageMeter, UsageSnapshot},
        op_stats::{self, OpStatsCollector},
    },
    storage::{
        AzureStorageProvider, GcsStorageProvider, LocalFsStorageProvider, PrefixedStorageProvider,
        S3StorageProvider, StorageError, StorageProvider,
        gcs::{GCS_BEARER_TOKEN_OPTION, SwappableGcpCredential},
    },
    superfile::{
        builder::FtsConfig,
        fts::{
            analysis::{Stemmer, Stopwords, check_recorded_tokenizer},
            bm25,
        },
        vector::{builder::VectorConfig, distance::Metric},
    },
    supertable::{
        QueryError, Supertable as SupertableHandle, SupertableReader,
        gc::RECLAIM_CONCURRENCY,
        handle::TableSize,
        manifest::{
            ManifestLoadError, ManifestSnapshot, commit::POINTER_PATH,
            disk_cache::MetadataDiskCache,
        },
        options::SupertableOptions,
        query::{
            covered_agg::prepare_aggregate_inputs,
            exec::common::{collect_plan_metered, run_within_process_limit, spawn_for_statement},
            sql::{KeptTables, NamedColumns, SessionTemplate, StatementPlans},
        },
        reader_cache::{DiskCacheConfig, DiskCacheError, DiskCacheStore},
        schema::{ColumnIndex, TableSchema, change::SchemaPatch, error::SchemaError, sql_schema},
    },
    utils::{
        disk::disk_space,
        trace::{self, CloseOut, detail_span},
    },
};

/// Share of the disk holding the cache directory that a table's disk cache
/// may fill when the connection sets no budget, in percent of the disk's
/// total size.
const DEFAULT_CACHE_DISK_SHARE_PERCENT: u64 = 90;

/// Subdirectory under a tables cache root holding the manifest-part cache.
const MANIFEST_CACHE_SUBDIR: &str = "manifest-parts";
/// Working room in a table's metadata cache for objects fetched a piece at a
/// time (the term index's slices). The cache also holds the table's current
/// manifest whole, on top of this, and shrinks back as the manifest does.
const MANIFEST_CACHE_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Open (or create) a catalog rooted at `uri`.
///
/// The storage backend is derived from the URI scheme: a bare path or
/// `file://` → local filesystem, `s3://bucket/prefix` → S3,
/// `az://container/prefix` → Azure, `gs://bucket/prefix` → GCS,
/// `memory://` → in-process (non-persistent). Equivalent to
/// [`connect_with`]`(uri, ConnectOptions::default())`.
///
/// ```
/// let db = infino::connect("memory://")?;
/// assert!(db.list_tables()?.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn connect(uri: impl AsRef<str>) -> Result<Connection, InfinoError> {
    connect_with(uri, ConnectOptions::default())
}

/// Open (or create) a catalog rooted at `uri` with explicit storage
/// configuration (credentials / region / endpoint the URI can't carry).
///
/// With `ConnectOptions::with_validate(true)`, object-store backends are
/// probed before returning, so bad credentials fail at connect rather
/// than on the first table operation.
///
/// ```
/// use infino::{connect_with, ConnectOptions};
/// let db = connect_with("memory://", ConnectOptions::new())?;
/// # let _ = db;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn connect_with(
    uri: impl AsRef<str>,
    options: ConnectOptions,
) -> Result<Connection, InfinoError> {
    let backend = parse_uri(uri.as_ref())?;
    check_plain_http(&backend, options.allow_http)?;
    // A hosted (remote) target forwards over the wire — it never touches the
    // local storage path below.
    if matches!(backend, Backend::Remote { .. }) {
        return connect_remote(backend, options);
    }
    // A disk cache keeps the data it downloads for later queries, which is
    // what keeping only metadata rules out.
    if options.keep_between_queries == KeepBetweenQueries::Metadata && options.cache_dir.is_some() {
        return Err(InfinoError::Config(
            "keeping only metadata between queries rules out a disk cache: \
             unset the cache directory or keep everything"
                .to_string(),
        ));
    }
    let usage_meter = UsageMeter::new();
    let gcs_credential = match &backend {
        Backend::Gcs { .. } => options
            .storage_options
            .get(GCS_BEARER_TOKEN_OPTION)
            .map(|bearer| SwappableGcpCredential::new(bearer.clone())),
        _ => None,
    };
    let store = match &backend {
        Backend::Memory => CatalogStore::Memory(Mutex::new(HashMap::new())),
        _ => {
            let root = backend_to_provider(
                &backend,
                &options,
                Arc::clone(&usage_meter),
                gcs_credential.as_ref(),
            )?
            .expect("non-memory backend yields a storage provider");
            // Opt-in probe: fail at connect on bad credentials, not first use.
            if options.validate {
                bridge_sync_to_async(read_catalog(root.as_ref()))?;
            }
            CatalogStore::Storage {
                root,
                catalog: kept_catalog(&backend, &options),
                handles: DashMap::new(),
                building: DashMap::new(),
            }
        }
    };

    // Budget comes from `ConnectOptions`; unset falls back to the engine
    // default (measure-only today). The `config.yaml` default takes a separate
    // path (`apply_config`), so `connect` never reads config.
    let connection_memory_budget = ConnectionMemoryBudget::from_budget_bytes(
        options
            .connection_memory_budget_bytes
            .unwrap_or(DEFAULT_CONNECTION_BUDGET_BYTES),
    );

    let statement_plans = StatementPlans::new(&connection_memory_budget);

    // An in-memory catalog has no disk cache, so its SQL spills where it
    // always did.
    let sql_spill = options
        .cache_dir
        .as_deref()
        .filter(|_| !matches!(backend, Backend::Memory))
        .map(SqlSpill::under);

    debug!(backend = ?backend, validate = options.validate, "catalog connected");
    Ok(Connection {
        inner: Arc::new(ConnectionInner {
            backend,
            options,
            store,
            connection_memory_budget,
            sql_session_template: SessionTemplate::default(),
            statement_plans,
            sql_spill,
            usage_meter,
            gcs_credential,
            #[cfg(feature = "graph-index")]
            graph: Mutex::new(None),
        }),
    })
}

/// Build a hosted (remote) connection from a `Backend::Remote` target. The API
/// key comes from `ConnectOptions` or the `INFINO_API_KEY` env var.
#[cfg(feature = "remote")]
fn connect_remote(backend: Backend, options: ConnectOptions) -> Result<Connection, InfinoError> {
    let (base_url, database) = match &backend {
        Backend::Remote { base_url, database } => (base_url.clone(), database.clone()),
        _ => {
            return Err(InfinoError::Backend(
                "connect_remote requires a remote target".to_string(),
            ));
        }
    };
    let remote = remote::RemoteCatalog::new(
        base_url,
        database,
        options.api_key().map(str::to_owned),
        options.request_timeout(),
    )?;
    let connection_memory_budget = ConnectionMemoryBudget::from_budget_bytes(
        options
            .connection_memory_budget_bytes
            .unwrap_or(DEFAULT_CONNECTION_BUDGET_BYTES),
    );
    let statement_plans = StatementPlans::new(&connection_memory_budget);
    debug!(backend = ?backend, "catalog connected (remote)");
    Ok(Connection {
        inner: Arc::new(ConnectionInner {
            backend,
            options,
            store: CatalogStore::Remote(Arc::new(remote)),
            connection_memory_budget,
            sql_session_template: SessionTemplate::default(),
            statement_plans,
            sql_spill: None,
            usage_meter: UsageMeter::new(),
            gcs_credential: None,
            #[cfg(feature = "graph-index")]
            graph: Mutex::new(None),
        }),
    })
}

/// Without the `remote` feature a hosted target cannot be served: report it
/// clearly rather than silently falling through to the local path.
#[cfg(not(feature = "remote"))]
fn connect_remote(_backend: Backend, _options: ConnectOptions) -> Result<Connection, InfinoError> {
    Err(InfinoError::Config(
        "this build has no remote support; rebuild with the `remote` feature".to_string(),
    ))
}

/// A catalog connection. Cheap to clone (one `Arc`); clones share the
/// same catalog.
#[derive(Clone)]
pub struct Connection {
    inner: Arc<ConnectionInner>,
}

struct ConnectionInner {
    backend: Backend,
    options: ConnectOptions,
    store: CatalogStore,
    /// Per-connection memory budget, minted once at `connect` and shared
    /// (cloned `Arc`) into every table's `SupertableOptions`. See
    /// [`crate::memory`].
    connection_memory_budget: Arc<ConnectionMemoryBudget>,
    /// The parsed plans of statements run on this connection, by their text,
    /// held against `connection_memory_budget` (see [`StatementPlans`]).
    statement_plans: Arc<StatementPlans>,
    /// Where the connection's SQL spills when it has a disk cache folder,
    /// shared into every table's `SupertableOptions`.
    sql_spill: Option<Arc<SqlSpill>>,
    /// The session every statement on this connection plans in, built once
    /// and copied per statement (see [`SessionTemplate`]).
    sql_session_template: SessionTemplate,
    /// Sole object-store usage ledger for this connection (shared into every
    /// table provider). Benches and billing snapshot this meter.
    usage_meter: Arc<UsageMeter>,
    /// Swappable GCS credential shared by every provider on this connection.
    gcs_credential: Option<Arc<SwappableGcpCredential>>,
    /// A graph attached from another catalog (see [`Connection::attach_graph`]):
    /// the connection it lives in and its edge table, served to this
    /// connection's SQL as `graph_walk` / `graph_rank` with no table argument.
    /// Held weakly: the caller keeps the graph's connection open, and a
    /// strong handle here would let a connection attached to itself, or two
    /// attached to each other, keep both alive for good.
    #[cfg(feature = "graph-index")]
    graph: Mutex<Option<(Weak<ConnectionInner>, String)>>,
}

/// Where the `name → table` map lives. Durable backends persist it on the
/// root storage under optimistic concurrency; `memory://` keeps it (and
/// the tables themselves) in-process.
enum CatalogStore {
    Memory(Mutex<HashMap<String, SupertableHandle>>),
    /// Durable backend. `handles` is the warm cache (name → live `Supertable`);
    /// `building` is a per-name lock guarding the build or evict of an entry.
    /// Both, because the read must be lock-free but the build must be single:
    /// two `Supertable`s for one name would race their cold-fetch finalizers on
    /// the same cache file (a SIGBUS in the mmap path).
    ///
    /// Lifecycle of one name:
    ///   1. `open_table` / `query_sql` checks `handles` first: a hit is a
    ///      lock-free clone, the common path (`memory://` memoizes the same way
    ///      via `Memory`).
    ///   2. A miss takes that name's `building` lock, re-checks `handles` (a
    ///      peer may have just built it), then builds the `Supertable` once and
    ///      inserts it. Same-name openers queue on the lock so exactly one store
    ///      is built; different names build in parallel.
    ///   3. `create_table` inserts under the same lock, `drop_table` evicts
    ///      under it. So build, create, and drop of one name never overlap, and
    ///      a dropped name is never left behind in `handles`.
    Storage {
        root: Arc<dyn StorageProvider>,
        /// The catalog body last read from `root`, shared with every other
        /// connection to it in this process ([`kept_catalog`]).
        catalog: Arc<KeptCatalog>,
        /// Warm cache of live handles. Sharded so concurrent queries on one
        /// `Connection` don't serialize on a lock.
        handles: DashMap<String, SupertableHandle>,
        /// Per-name build/evict lock. Never removed once created: a concurrent
        /// opener may hold or await the `Arc`, so evicting it mid-use would let
        /// two builds proceed.
        ///
        /// One empty `Arc<Mutex<()>>` therefore lingers per distinct name ever
        /// seen. We can bound it with refcount-gated eviction (drop only when no
        /// one holds the `Arc`) later.
        building: DashMap<String, Arc<Mutex<()>>>,
    },
    /// Hosted (remote) connection: catalog operations forward over the wire.
    /// There is no local storage provider or handle cache — the endpoint owns
    /// the tables.
    #[cfg(feature = "remote")]
    Remote(Arc<remote::RemoteCatalog>),
}

impl Connection {
    /// Serve `table` of `graph` — an edge table over this connection's
    /// rows that `graph` has indexed with `OptimizeOptions::with_adjacency`
    /// — to this connection's [`query_sql`](Self::query_sql) as
    /// `graph_walk(table, seed_table, seed_ids, hops, k)` and
    /// `graph_rank(...)`, with no edge-table argument. The edge table
    /// stays `graph`'s: it is not listed, opened or scanned here, and a
    /// statement reaches it only through the two functions, which return
    /// rows of this connection's tables. So a graph can live in a catalog
    /// of its own and be walked from another. Attaching again replaces the
    /// earlier graph.
    ///
    /// The graph's connection is held weakly: keep `graph` (or a clone)
    /// open while it is attached. Once every handle to it is dropped, a
    /// statement that calls the functions fails and says so. Behind the
    /// `graph-index` feature, off the curated public surface.
    #[cfg(feature = "graph-index")]
    pub fn attach_graph(&self, graph: &Connection, table: &str) {
        *self
            .inner
            .graph
            .lock()
            .unwrap_or_else(PoisonError::into_inner) =
            Some((Arc::downgrade(&graph.inner), table.to_string()));
    }

    /// Cumulative object-store usage for this connection (read-only snapshot).
    /// Shared by every table provider created through this connection; take
    /// two snapshots and call [`UsageSnapshot::since`] for a window delta.
    /// Visible under `test-helpers`, `metering`, or `cfg(test)` — not part
    /// of the curated default public API.
    #[cfg(any(test, feature = "test-helpers", feature = "metering"))]
    pub fn usage_snapshot(&self) -> UsageSnapshot {
        self.inner.usage_meter.snapshot()
    }

    /// Object-store usage ledger for this connection. Shared by every table
    /// provider; benches and diagnostics hold the `Arc` across phases.
    /// Visible under `test-helpers`, `metering`, or `cfg(test)` — not part
    /// of the curated default public API.
    #[cfg(any(test, feature = "test-helpers", feature = "metering"))]
    pub fn usage_meter(&self) -> Arc<UsageMeter> {
        Arc::clone(&self.inner.usage_meter)
    }

    /// Put `table` in this in-memory catalog as `name`, so a test can query through the catalog a
    /// table built with options the catalog does not set.
    #[cfg(test)]
    pub(crate) fn register_for_test(&self, name: &str, table: SupertableHandle) {
        let CatalogStore::Memory(map) = &self.inner.store else {
            panic!("an in-memory catalog");
        };
        map.lock()
            .expect("catalog mutex poisoned")
            .insert(name.to_string(), table);
    }

    /// Provision the database this connection targets.
    ///
    /// A connection is bound to a single database — the path segment of a
    /// hosted URL (`https://host/<database>`), or the catalog root for a local
    /// backend. This registers that database so tables can be created in it,
    /// without a separate provisioning step outside the code.
    ///
    /// For a hosted connection it registers the database on the service and
    /// fails with [`InfinoError::AlreadyExists`] if it is already registered.
    /// For a local backend (`file://`, `s3://`, `memory://`, …) the catalog
    /// root *is* the database and comes into being with the first table, so
    /// this is a no-op success — kept on the surface so the same setup code
    /// runs against either target.
    ///
    /// ```
    /// # let db = infino::connect("memory://")?;
    /// db.create_database()?; // no-op for a local backend
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn create_database(&self) -> Result<(), InfinoError> {
        match &self.inner.store {
            // A local catalog root is created lazily by the first table; there
            // is no separate database to register.
            CatalogStore::Memory(_) | CatalogStore::Storage { .. } => Ok(()),
            #[cfg(feature = "remote")]
            CatalogStore::Remote(c) => c.create_database(),
        }
    }

    /// Create a new table named `name` with the given Arrow `schema` and
    /// search `indexes`. Fails with [`InfinoError::AlreadyExists`] if a
    /// table of that name already exists. Returns the open handle.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// use infino::{connect, IndexSpec};
    ///
    /// let db = connect("memory://")?;
    /// let schema = Arc::new(Schema::new(vec![Field::new("body", DataType::LargeUtf8, false)]));
    /// let posts = db.create_table("posts", schema, IndexSpec::new().fts("body"))?;
    /// assert_eq!(db.list_tables()?, ["posts"]);
    /// # let _ = posts;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn create_table(
        &self,
        name: &str,
        schema: SchemaRef,
        indexes: IndexSpec,
    ) -> Result<Supertable, InfinoError> {
        validate_name(name).map_err(|e| e.with_context("create_table", Some(name)))?;
        validate_schema(&schema).map_err(|e| e.with_context("create_table", Some(name)))?;
        indexes
            .check_analyzers()
            .map_err(|e| e.with_context("create_table", Some(name)))?;
        indexes
            .check_companions()
            .map_err(|e| e.with_context("create_table", Some(name)))?;
        indexes
            .check_ranges(&schema)
            .map_err(|e| e.with_context("create_table", Some(name)))?;
        indexes
            .check_json_paths(&schema)
            .map_err(|e| e.with_context("create_table", Some(name)))?;
        // The hosted service's table declaration has no typed JSON paths
        // yet: refuse them rather than create a table without them.
        if indexes.has_json_paths()
            && !matches!(
                self.inner.store,
                CatalogStore::Memory(_) | CatalogStore::Storage { .. }
            )
        {
            return Err(InfinoError::Unsupported(
                "typed JSON paths need a local or storage-backed connection".to_string(),
            )
            .with_context("create_table", Some(name)));
        }
        let (fts_cfg, vec_cfg) = indexes.to_configs();
        // A companion is a table on storage beside this one; a catalog with
        // no storage, or one forwarding to a hosted service, has nowhere to
        // put it.
        if indexes.has_companions() && !matches!(self.inner.store, CatalogStore::Storage { .. }) {
            return Err(InfinoError::Unsupported(
                "companion tables need a storage-backed connection".to_string(),
            )
            .with_context("create_table", Some(name)));
        }

        match &self.inner.store {
            CatalogStore::Memory(map) => {
                let opts = build_options(
                    schema,
                    fts_cfg,
                    vec_cfg,
                    None,
                    Arc::clone(&self.inner.connection_memory_budget),
                    config::global(),
                )
                .map_err(|e| e.with_context("create_table", Some(name)))?
                .with_range_indexes(indexes.range_columns())
                .with_json_paths(&indexes.json_paths_columns())
                .with_keep_between_queries(self.inner.options.keep_between_queries);
                let handle = SupertableHandle::create(opts)
                    .map_err(|e| InfinoError::from(e).with_context("create_table", Some(name)))?;
                let mut map = map.lock().expect("catalog mutex poisoned");
                if map.contains_key(name) {
                    return Err(InfinoError::AlreadyExists(name.to_string())
                        .with_context("create_table", Some(name)));
                }
                map.insert(name.to_string(), handle.clone());
                info!(table = name, backend = "memory", "created table");
                Ok(Supertable::from_local(handle))
            }
            CatalogStore::Storage {
                root,
                catalog,
                handles,
                building,
            } => {
                let (existing, _) = bridge_on_runtime(
                    read_catalog_kept(root.as_ref(), catalog),
                    &shared_io_runtime(),
                )
                .map_err(|e| e.with_context("create_table", Some(name)))?;
                if existing.tables.contains_key(name) {
                    return Err(InfinoError::AlreadyExists(name.to_string())
                        .with_context("create_table", Some(name)));
                }

                // Record what was actually used to build the table, so
                // `open_table` reconstructs matching options (the
                // supertable's options-hash check then validates them).
                let vectors: Vec<VectorEntry> = vec_cfg
                    .iter()
                    .map(|vc| VectorEntry {
                        column: vc.column.clone(),
                        dim: vc.dim,
                        metric: metric_to_str(vc.metric).to_string(),
                    })
                    .collect();
                // Physical subtree is unique per creation, not just the
                // table name. `drop_table` is logical — it unregisters the
                // name but leaves the bytes in place — so reusing `<root>/
                // <name>` would make a same-name re-create silently re-open
                // the dropped table's committed data (or fail the
                // options-hash check on a schema change) instead of
                // yielding a fresh, empty table. The catalog name stays the
                // stable identity; `location` is the storage path.
                let location = unique_location(name);
                let entry = TableEntry {
                    location: location.clone(),
                    schema_ipc: schema_to_ipc(&schema)
                        .map_err(|e| e.with_context("create_table", Some(name)))?,
                    fts: indexes.fts_columns(),
                    fts_analyzers: indexes
                        .fts_analyzers()
                        .iter()
                        .map(|a| a.as_str().to_string())
                        .collect(),
                    fts_stopwords: indexes
                        .fts_stopwords()
                        .iter()
                        .map(|s| s.as_str().unwrap_or_default().to_string())
                        .collect(),
                    fts_stemmers: indexes
                        .fts_stemmers()
                        .iter()
                        .map(|s| s.as_str().unwrap_or_default().to_string())
                        .collect(),
                    fts_positions: indexes.fts_positions(),
                    fts_stored: indexes.fts_stored(),
                    fts_k1: indexes.fts_bm25().iter().map(|p| p.k1).collect(),
                    fts_b: indexes.fts_bm25().iter().map(|p| p.b).collect(),
                    vectors,
                    created_at_unix: now_unix(),
                };

                let table_storage = backend_to_provider(
                    &self.inner.backend.join(&location),
                    &self.inner.options,
                    Arc::clone(&self.inner.usage_meter),
                    self.inner.gcs_credential.as_ref(),
                )
                .map_err(|e| e.with_context("create_table", Some(name)))?
                .expect("non-memory backend yields a storage provider");
                // Disk cache is keyed on the stable name (not the unique
                // location) so the producer and a later reopener share one
                // cache directory; superfile keys carry the location, so a
                // re-created table never reads a dropped generation's bytes,
                // and the directory is claimed for this location, so a
                // dropped generation's bytes do not stay on disk either.
                let disk_cache = build_disk_cache(
                    &self.inner.options,
                    &self.inner.connection_memory_budget,
                    &table_storage,
                    name,
                    &location,
                )
                .map_err(|e| e.with_context("create_table", Some(name)))?;
                // The range indexes ride in the schema the table's first
                // manifest records, which is what every later open reads.
                let mut opts = build_options(
                    schema,
                    fts_cfg,
                    vec_cfg,
                    Some(table_storage),
                    Arc::clone(&self.inner.connection_memory_budget),
                    config::global(),
                )
                .map_err(|e| e.with_context("create_table", Some(name)))?
                .with_range_indexes(indexes.range_columns())
                .with_json_paths(&indexes.json_paths_columns());
                if let Some((cache, manifest_cache)) = disk_cache {
                    opts = opts
                        .with_disk_cache(cache)
                        .with_metadata_disk_cache(manifest_cache);
                }
                if let Some(spill) = &self.inner.sql_spill {
                    opts = opts.with_sql_spill(Arc::clone(spill));
                }

                // Honor the connection's read-consistency policy (default
                // BoundedStaleness); `open_table` applies the same.
                opts = opts
                    .with_read_consistency(self.inner.options.read_consistency)
                    .with_keep_between_queries(self.inner.options.keep_between_queries)
                    .with_companions(indexes.companion_specs());
                if self.inner.options.lazy_manifest {
                    opts = opts.with_eager_load_threshold(0);
                }

                // Create the physical table at its unique location, then
                // register the name. A losing racer that also created a
                // (distinct) location just orphans its empty subtree; the
                // catalog OCC below decides the single name winner.
                let handle = SupertableHandle::create(opts)
                    .map_err(|e| InfinoError::from(e).with_context("create_table", Some(name)))?;

                // Gate the commit + memo insert: else a racing `open_table`
                // sees the commit, misses the memo, and builds a rival store.
                let gate = single_flight_gate(building, name);
                let _built = lock_gate(&gate);

                let name_owned = name.to_string();
                bridge_on_runtime(
                    commit_catalog(root.as_ref(), move |body| {
                        if body.tables.contains_key(&name_owned) {
                            return Err(InfinoError::AlreadyExists(name_owned.clone()));
                        }
                        body.tables.insert(name_owned.clone(), entry.clone());
                        Ok(())
                    }),
                    &shared_io_runtime(),
                )
                .map_err(|e| e.with_context("create_table", Some(name)))?;

                // Seed the memo: `query_sql` reads back through this same
                // handle, so in-process writes are visible at once.
                handles.insert(name.to_string(), handle.clone());

                info!(table = name, location = %location, "created table");
                Ok(Supertable::from_local(handle))
            }
            #[cfg(feature = "remote")]
            CatalogStore::Remote(c) => c.create_table(name, schema, indexes),
        }
    }

    /// Open the concrete engine handle for `name`, building and memoizing it on
    /// first use. Internal: callers needing engine-only methods (`reader` for
    /// the search TVFs) go through this; the public
    /// [`open_table`](Self::open_table) wraps the result. It always has the per-column statistics,
    /// so nothing written through it commits without them.
    pub(crate) fn open_table_handle(&self, name: &str) -> Result<SupertableHandle, InfinoError> {
        self.open_table_handle_for(name, true)
    }

    /// [`Self::open_table_handle`], opening a table without its per-column statistics unless
    /// `statistics`; with it, a cached handle without them reads them in place first.
    fn open_table_handle_for(
        &self,
        name: &str,
        statistics: bool,
    ) -> Result<SupertableHandle, InfinoError> {
        debug!(table = name, statistics, "opening table");
        match &self.inner.store {
            CatalogStore::Memory(map) => map
                .lock()
                .expect("catalog mutex poisoned")
                .get(name)
                .cloned()
                .ok_or_else(|| {
                    InfinoError::NotFound(name.to_string()).with_context("open_table", Some(name))
                }),

            CatalogStore::Storage {
                root,
                catalog,
                handles,
                building,
            } => {
                // Warm path: lock-free sharded lookup, no serialization. A
                // handle purged elsewhere is dropped here, so the cold path
                // re-resolves it against the catalog.
                if let Some(handle) = live_handle(handles, name) {
                    return ensure_statistics(handle, statistics, name);
                }

                // Cold path: build once under the gate. Blocks here if a
                // same-name peer is mid-build (same `Arc`, same mutex); the
                // winner builds, the rest wake to find a warm `handles`.
                let gate = single_flight_gate(building, name);
                let _built = lock_gate(&gate);

                // A peer may have built it while we waited on the gate. Reading statistics into it
                // waits on its own lock, not on the gate other opens of this name wait on.
                if let Some(handle) = live_handle(handles, name) {
                    drop(_built);
                    return ensure_statistics(handle, statistics, name);
                }

                let ResolvedTable {
                    mut options,
                    storage: table_storage,
                    location,
                } = self.resolve_table(root, catalog, name, "open_table")?;

                // Cache directory is keyed on the stable name, matching
                // `create_table` (the on-storage subtree is `entry.location`).
                let disk_cache = build_disk_cache(
                    &self.inner.options,
                    &self.inner.connection_memory_budget,
                    &table_storage,
                    name,
                    &location,
                )
                .map_err(|e| e.with_context("open_table", Some(name)))?;
                if let Some((cache, manifest_cache)) = disk_cache {
                    options = options
                        .with_disk_cache(cache)
                        .with_metadata_disk_cache(manifest_cache);
                }
                if let Some(spill) = &self.inner.sql_spill {
                    options = options.with_sql_spill(Arc::clone(spill));
                }
                // Honor the connection's read-consistency policy. Default is
                // BoundedStaleness(1s): the per-query pointer re-check is
                // amortized across the window rather than paid on every query.
                options = options
                    .with_read_consistency(self.inner.options.read_consistency)
                    .with_keep_between_queries(self.inner.options.keep_between_queries);
                if self.inner.options.lazy_manifest {
                    options = options.with_eager_load_threshold(0);
                }
                if !statistics {
                    options = options.without_statistics();
                }
                let handle = SupertableHandle::open(options)
                    .map_err(|e| InfinoError::from(e).with_context("open_table", Some(name)))?;
                handles.insert(name.to_string(), handle.clone());

                Ok(handle)
            }
            // The local handle backs the local SQL / search-TVF paths, which a
            // remote connection never takes (it forwards `query_sql`). Reaching
            // here on a remote connection is an internal invariant violation.
            #[cfg(feature = "remote")]
            CatalogStore::Remote(_) => Err(InfinoError::Backend(
                "internal: no local table handle for a remote connection".to_string(),
            )
            .with_context("open_table", Some(name))),
        }
    }

    /// Table `name` as the catalog at `root` records it: its options, built
    /// through the same path `create_table` used so the defaults it applies
    /// (rotation seed, rerank codec) are identical and the table's
    /// options-hash check passes, and its storage. What a describe needs
    /// and what an open adds its disk cache to. `context` names the
    /// operation in any error.
    fn resolve_table(
        &self,
        root: &Arc<dyn StorageProvider>,
        catalog: &KeptCatalog,
        name: &str,
        context: &'static str,
    ) -> Result<ResolvedTable, InfinoError> {
        let body =
            read_catalog_body(root, catalog).map_err(|e| e.with_context(context, Some(name)))?;
        let entry = body.tables.get(name).ok_or_else(|| {
            InfinoError::NotFound(name.to_string()).with_context(context, Some(name))
        })?;
        self.resolve_entry(name, entry, context, || {
            Ok(backend_to_provider(
                &self.inner.backend.join(&entry.location),
                &self.inner.options,
                Arc::clone(&self.inner.usage_meter),
                self.inner.gcs_credential.as_ref(),
            )?
            .expect("non-memory backend yields a storage provider"))
        })
    }

    /// Table `name` as `body` lists it, read through one prefix of the
    /// catalog's own storage: a describe of every table reads the catalog once
    /// and builds no storage client per table.
    fn resolve_listed(
        &self,
        root: &Arc<dyn StorageProvider>,
        body: &CatalogBody,
        name: &str,
        context: &'static str,
    ) -> Result<ResolvedTable, InfinoError> {
        let entry = body.tables.get(name).ok_or_else(|| {
            InfinoError::NotFound(name.to_string()).with_context(context, Some(name))
        })?;
        self.resolve_entry(name, entry, context, || {
            Ok(Arc::new(PrefixedStorageProvider::new(
                Arc::clone(root),
                entry.location.clone(),
            )))
        })
    }

    /// The options of the table `entry` records, reading through the storage
    /// `storage` builds once the recorded spec has checked out.
    fn resolve_entry(
        &self,
        name: &str,
        entry: &TableEntry,
        context: &'static str,
        storage: impl FnOnce() -> Result<Arc<dyn StorageProvider>, InfinoError>,
    ) -> Result<ResolvedTable, InfinoError> {
        let schema =
            schema_from_ipc(&entry.schema_ipc).map_err(|e| e.with_context(context, Some(name)))?;
        // Rebuild the index spec from the recorded declarations and
        // lower it through the *same* path `create_table` used, so
        // the defaults it applies (rotation seed, rerank codec) are
        // identical and the table's options-hash check passes.
        let mut spec = IndexSpec::new();
        for (i, column) in entry.fts.iter().enumerate() {
            let analyzer =
                check_recorded_tokenizer(column, entry.fts_analyzers.get(i).map(String::as_str))
                    .map_err(|e| {
                        InfinoError::Config(e.to_string()).with_context("open_table", Some(name))
                    })?;
            // A missing or short list reads as the default.
            let stored = entry.fts_stored.get(i).copied().unwrap_or(true);
            let positions = entry.fts_positions.get(i).copied().unwrap_or(false);
            // A missing or empty filter name means no filter; a
            // name that does not resolve is different — the
            // recorded analysis cannot be reproduced, so the
            // table is unusable rather than usable-with-a-guess.
            let stopwords = match entry.fts_stopwords.get(i).map(String::as_str) {
                None | Some("") => Stopwords::None,
                Some(set) => Stopwords::from_name(set).ok_or_else(|| {
                    InfinoError::Backend(format!(
                        "table '{name}' column {column:?} records unknown stopwords \
                                 {set:?}"
                    ))
                    .with_context("open_table", Some(name))
                })?,
            };
            let stemmer = match entry.fts_stemmers.get(i).map(String::as_str) {
                None | Some("") => Stemmer::None,
                Some(stem) => Stemmer::from_name(stem).ok_or_else(|| {
                    InfinoError::Backend(format!(
                        "table '{name}' column {column:?} records unknown stemmer \
                                 {stem:?}"
                    ))
                    .with_context("open_table", Some(name))
                })?,
            };
            // The BM25 fallback is the frozen standard pair, not
            // the crate default.
            let k1 = entry.fts_k1.get(i).copied().unwrap_or(bm25::K1);
            let b = entry.fts_b.get(i).copied().unwrap_or(bm25::B);
            spec = spec.fts(
                FtsField::new(column.clone())
                    .analyzer(analyzer.as_str())
                    .stopwords(stopwords)
                    .stemmer(stemmer)
                    .positions(positions)
                    .stored(stored)
                    .bm25(k1, b),
            );
        }
        for v in &entry.vectors {
            spec = spec.vector(
                v.column.clone(),
                v.dim,
                metric_from_str(&v.metric).map_err(|e| e.with_context("open_table", Some(name)))?,
            );
        }
        let (fts_cfg, vec_cfg) = spec.to_configs();
        let storage = storage().map_err(|e| e.with_context(context, Some(name)))?;
        let options = build_options(
            schema,
            fts_cfg,
            vec_cfg,
            Some(Arc::clone(&storage)),
            Arc::clone(&self.inner.connection_memory_budget),
            config::global(),
        )
        .map_err(|e| e.with_context(context, Some(name)))?;
        Ok(ResolvedTable {
            options,
            storage,
            location: entry.location.clone(),
        })
    }

    /// Open an existing table by name. Fails with
    /// [`InfinoError::NotFound`] if no such table is registered.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("body", DataType::LargeUtf8, false)]));
    /// # db.create_table("posts", schema, IndexSpec::new().fts("body"))?;
    /// let posts = db.open_table("posts")?;
    /// # let _ = posts;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn open_table(&self, name: &str) -> Result<Supertable, InfinoError> {
        #[cfg(feature = "remote")]
        if let CatalogStore::Remote(c) = &self.inner.store {
            return c.open_table(name);
        }
        Ok(Supertable::from_local(self.open_table_handle(name)?))
    }

    /// The schema document of table `name`: its live columns with their
    /// ids, types, nullability and indexes, the field cap, and the
    /// `schema_id` a write can compare against. What this returns is also
    /// what [`Connection::apply_schema`] accepts, so a document read back
    /// applies as a no-op.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("body", DataType::LargeUtf8, false)]));
    /// # db.create_table("posts", schema, IndexSpec::new().fts("body"))?;
    /// let doc = db.schema("posts")?;
    /// assert_eq!(doc.fields()[0].name, "body");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn schema(&self, name: &str) -> Result<TableSchema, InfinoError> {
        // A hosted connection reads the document the endpoint serves; the
        // local handle below is the engine's own.
        #[cfg(feature = "remote")]
        if let CatalogStore::Remote(c) = &self.inner.store {
            return c
                .schema_document(name)
                .map_err(|e| e.with_context("schema", Some(name)));
        }
        self.local_schema(name, "schema").map(|(schema, _)| schema)
    }

    /// A local table's schema document and its id column, as
    /// [`Self::schema`] reads them: on a storage-backed catalog from a handle
    /// already open, or else from the catalog, then the table's pointer and
    /// list alone, never by opening it; on an in-memory catalog from the table's handle, which
    /// lives in memory and reads nothing to open. `context` names the
    /// operation in any error.
    fn local_schema(
        &self,
        name: &str,
        context: &'static str,
    ) -> Result<(TableSchema, String), InfinoError> {
        self.local_schema_listed(name, None, context)
    }

    /// [`Self::local_schema`], resolving the table from `listed` when the
    /// caller has read the catalog already: a statement describing every
    /// table reads the catalog once, then each table's pointer and list. A
    /// table `listed` names that is gone by then is [`InfinoError::NotFound`].
    fn local_schema_listed(
        &self,
        name: &str,
        listed: Option<&CatalogBody>,
        context: &'static str,
    ) -> Result<(TableSchema, String), InfinoError> {
        match &self.inner.store {
            CatalogStore::Memory(_) => {
                let handle = self.open_table_handle(name)?;
                Ok((
                    (*handle.table_schema()).clone(),
                    handle.options().id_column.clone(),
                ))
            }
            CatalogStore::Storage {
                root,
                catalog,
                handles,
                ..
            } => {
                // A handle already open answers with the document it holds,
                // after the freshness check a read makes: unlike a read, a
                // describe touches no storage, so without it a table dropped
                // elsewhere would be described from cache indefinitely.
                if let Some(handle) = live_handle(handles, name) {
                    let _ = handle.ensure_fresh();
                    if !handle.pointer_vanished() {
                        return Ok((
                            (*handle.table_schema()).clone(),
                            handle.options().id_column.clone(),
                        ));
                    }
                }
                // Otherwise the pointer and the list, and nothing of the
                // parts: an open loads every part and keeps its entries and
                // each summaries section's header resident, which grows with
                // the table's superfiles and columns. A describe is not a
                // reason to pay that — or to hold a handle — and a describe
                // of every table in a database must fit in memory whatever
                // the tables' width.
                let resolved = match listed {
                    Some(body) => self.resolve_listed(root, body, name, context)?,
                    None => self.resolve_table(root, catalog, name, context)?,
                };
                let document = bridge_on_runtime(
                    ManifestSnapshot::read_schema_document(resolved.storage.as_ref()),
                    &shared_io_runtime(),
                )
                .map_err(|e| match e {
                    // A table the caller's catalog read lists whose pointer or
                    // list is gone was dropped since that read: not there, as
                    // a table the catalog no longer lists is.
                    ManifestLoadError::PointerNotFound
                    | ManifestLoadError::Storage(StorageError::NotFound { .. })
                        if listed.is_some() =>
                    {
                        InfinoError::NotFound(name.to_string()).with_context(context, Some(name))
                    }
                    e => InfinoError::from(e).with_context(context, Some(name)),
                })?;
                // A list from before the document was carried: the schema is
                // the creation record's, as an open reads it.
                let schema = document
                    .map(|document| (*document).clone())
                    .unwrap_or_else(|| (*resolved.options.table_schema).clone());
                Ok((schema, resolved.options.id_column))
            }
            #[cfg(feature = "remote")]
            CatalogStore::Remote(_) => Err(InfinoError::Backend(
                "internal: a remote connection answers a describe above".to_string(),
            )
            .with_context(context, Some(name))),
        }
    }

    /// The columns `name` declares as SQL shows them (`DESCRIBE`,
    /// `information_schema`): the schema a table opened for a statement that
    /// shows its columns plans against, built from [`Self::local_schema`]
    /// without opening the table, resolving it from `listed` when the caller
    /// has read the catalog already.
    fn declared_sql_schema(
        &self,
        name: &str,
        listed: Option<&CatalogBody>,
    ) -> Result<SchemaRef, InfinoError> {
        let (schema, id_column) = self.local_schema_listed(name, listed, "query_sql")?;
        Ok(sql_schema(schema.stored_schema(&id_column)))
    }

    /// Change the schema of table `name` by merging `patch` into it, or
    /// create the table from `patch` when there is none. The result is the
    /// document the table holds afterwards.
    ///
    /// Each field in the patch is matched to a live column by `id` when it
    /// carries one and by `name` otherwise. An unmatched field adds a
    /// column; a matched field with another name (possible only by id)
    /// renames it; another type changes it; `dropped` retires it; a field
    /// not mentioned is untouched. Nothing is dropped by omission, and a
    /// patch that changes nothing commits nothing. `expected` is an
    /// optional compare-and-set against the current `schema_id`; it fails
    /// with [`InfinoError::Conflict`] when the schema has moved.
    ///
    /// ```
    /// # use infino::arrow_schema::DataType;
    /// # use infino::{connect, FieldPatch, SchemaPatch};
    /// # let db = connect("memory://")?;
    /// let patch = SchemaPatch::new(vec![
    ///     FieldPatch::named("body")
    ///         .with_type(DataType::LargeUtf8)
    ///         .with_nullable(false),
    /// ]);
    /// let doc = db.apply_schema("posts", &patch, None)?;
    /// assert_eq!(doc.schema_id(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn apply_schema(
        &self,
        name: &str,
        patch: &SchemaPatch,
        expected: Option<u32>,
    ) -> Result<TableSchema, InfinoError> {
        // The endpoint creates the table from the patch when there is none,
        // as the local path below does, so a hosted write forwards whole.
        #[cfg(feature = "remote")]
        if let CatalogStore::Remote(c) = &self.inner.store {
            return c
                .apply_schema(name, patch, expected)
                .map_err(|e| e.with_context("apply_schema", Some(name)));
        }
        let handle = match self.open_table_handle(name) {
            Ok(handle) => handle,
            Err(InfinoError::NotFound(_)) => {
                if let Some(expected) = expected {
                    return Err(InfinoError::Conflict(
                        SchemaError::SchemaConflict {
                            expected,
                            current: 0,
                        }
                        .to_string(),
                    )
                    .with_context("apply_schema", Some(name)));
                }
                let (schema, indexes) = seed_from_patch(patch)
                    .map_err(|e| e.with_context("apply_schema", Some(name)))?;
                self.create_table(name, schema, indexes)?;
                // The seed carries the columns; the cap and anything else the
                // patch sets lands by the same merge an existing table takes.
                self.open_table_handle(name)?
            }
            Err(e) => return Err(e),
        };
        Ok((*handle.apply_schema(patch, expected)?).clone())
    }

    /// Rotate the GCS bearer token in place, returning `true` when it was
    /// swapped. Only the bearer (`google_bearer_token`) is honored; any other
    /// key in `storage_options` is ignored on this path. Returns `false` when
    /// the connection has no in-place-rotatable credential (a non-GCS backend)
    /// or no bearer key was supplied — in both cases the caller should reopen,
    /// which applies the full `storage_options`.
    pub fn update_storage_credentials(&self, storage_options: &[(String, String)]) -> bool {
        let Some(credential) = &self.inner.gcs_credential else {
            return false;
        };
        let Some((_, bearer)) = storage_options
            .iter()
            .find(|(key, _)| key == GCS_BEARER_TOKEN_OPTION)
        else {
            return false;
        };
        credential.set_bearer(bearer.clone());
        true
    }

    /// Remove a table from the catalog. **Idempotent**: dropping a table that
    /// is not registered is a no-op success, not an error. A caller may retry a
    /// drop whose first attempt committed the removal but whose success was not
    /// observed (a lost response, or a proxy retrying on a timeout); the retry
    /// finds the table already gone and must still succeed. This matches the
    /// object store's own delete semantics (deleting a missing key is not an
    /// error), which the whole engine is built on.
    ///
    /// Unregistering is O(1): the `name → location` entry leaves the
    /// catalog and the table's pointer is deleted, so a connection elsewhere
    /// that has the table open stops serving it at its next pointer check.
    /// Readers pinned to a pre-drop snapshot keep working. `purge`
    /// additionally deletes the table's
    /// storage subtree (its unique per-creation location) after the
    /// catalog commit — the name is gone first, so a crash mid-purge
    /// can only leave unreferenced orphans, never a half-deleted live
    /// table. When the table was already absent there is nothing to purge.
    /// For `memory://`, tables live in-process and free with the
    /// last handle, so `purge` has nothing extra to do.
    ///
    /// The hidden tables kept under the table's location — its vector
    /// index, and any companions declared with [`IndexSpec::companion`] —
    /// are part of those bytes: a drop without `purge` leaves them there,
    /// orphaned with the rest of the table, and `purge` removes them.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("body", DataType::LargeUtf8, false)]));
    /// # db.create_table("posts", schema, IndexSpec::new().fts("body"))?;
    /// db.drop_table("posts", true)?; // purge: reclaim the bytes too
    /// assert!(db.list_tables()?.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn drop_table(&self, name: &str, purge: bool) -> Result<(), InfinoError> {
        info!(table = name, purge, "dropping table");
        match &self.inner.store {
            CatalogStore::Memory(map) => {
                // Idempotent: an absent table is a no-op success, so a retried
                // drop never spuriously fails.
                map.lock().expect("catalog mutex poisoned").remove(name);
                Ok(())
            }
            CatalogStore::Storage {
                root,
                handles,
                building,
                ..
            } => {
                // Gate the evict + commit: else a racing `open_table` that read
                // the pre-commit catalog re-inserts the handle after we evict,
                // and the warm path keeps serving the dropped table.
                let gate = single_flight_gate(building, name);
                let _dropping = lock_gate(&gate);

                // Evict first: a later create/open rebuilds fresh, and this
                // frees the handle's `DiskCacheStore`.
                handles.remove(name);

                // Capture the removed entry's location out of the OCC
                // closure; on a retry the freshest body is re-read, so
                // the last successful attempt's location wins.
                // Idempotent: a missing entry is a no-op (a retried drop whose
                // first attempt already committed the removal must still
                // succeed). `location` then stays `None`, so the purge below is
                // skipped — there is nothing left to reclaim.
                let mut location: Option<String> = None;
                bridge_on_runtime(
                    commit_catalog(root.as_ref(), |body| {
                        if let Some(entry) = body.tables.remove(name) {
                            location = Some(entry.location);
                        }
                        Ok(())
                    }),
                    &shared_io_runtime(),
                )
                .map_err(|e| e.with_context("drop_table", Some(name)))?;
                match (purge, location) {
                    (true, Some(location)) => {
                        // Delete everything under the table's unique
                        // location. Listing is component-aware, so a sibling
                        // location sharing a string prefix never matches;
                        // deletes are idempotent, so re-running after a
                        // partial failure converges. At most
                        // `RECLAIM_CONCURRENCY` in flight, as GC deletes: a
                        // table can hold many thousands of objects, and dialing
                        // a connection for each at once crowds the client.
                        bridge_on_runtime(
                            async {
                                let objects = root.list_with_prefix(&location).await?;
                                stream::iter(&objects)
                                    .map(|uri| root.delete(uri))
                                    .buffer_unordered(RECLAIM_CONCURRENCY)
                                    .try_collect::<()>()
                                    .await?;
                                Ok::<(), StorageError>(())
                            },
                            &shared_io_runtime(),
                        )
                        .map_err(|e| InfinoError::from(e).with_context("drop_table", Some(name)))?;
                    }
                    // Without purge every file of the table stays but its
                    // pointer. Another connection that has the table open
                    // checks that pointer, and its absence is how it learns
                    // the table was dropped and opens whatever the catalog
                    // names now. The catalog commit above is the drop, and a
                    // retried drop finds no entry to delete the pointer for,
                    // so a delete that still fails after the store's own
                    // retries is logged rather than returned.
                    (false, Some(location)) => {
                        let pointer = format!("{location}/{POINTER_PATH}");
                        if let Err(e) =
                            bridge_on_runtime(root.delete(&pointer), &shared_io_runtime())
                        {
                            warn!(
                                table = name,
                                pointer = %pointer,
                                error = %e,
                                "could not delete a dropped table's pointer; a connection \
                                 that has the table open keeps serving it until it reopens it"
                            );
                        }
                    }
                    (_, None) => {}
                }
                // The table's local disk cache goes with it: its bytes belong
                // to a generation nothing will read again. Under the gate, so
                // no open of the same name is building a cache over it. The
                // catalog commit above is the drop; a cache that cannot be
                // removed here is cleared by the next open of the name
                // (`claim_table_cache`), so it does not fail the drop.
                if let Some(cache_root) = self.inner.options.cache_dir.as_ref() {
                    remove_table_cache(&cache_root.join(name));
                }
                Ok(())
            }
            #[cfg(feature = "remote")]
            CatalogStore::Remote(c) => c.drop_table(name, purge),
        }
    }

    /// On-storage byte footprint for `name` (user + hidden vector index).
    ///
    /// Loads lazy manifest parts before summing so cold tables are not
    /// under-counted. Visible under `metering` for platform billing / Grafana.
    #[cfg(any(test, feature = "test-helpers", feature = "metering"))]
    pub fn table_storage_bytes(&self, name: &str) -> Result<u64, InfinoError> {
        // `storage_bytes` is a local measurement of the on-storage superfile
        // footprint; a hosted connection has no local storage to measure, so
        // reject it there rather than reaching for a handle that doesn't exist.
        #[cfg(feature = "remote")]
        if matches!(self.inner.store, CatalogStore::Remote(_)) {
            return Err(InfinoError::Backend(
                "table_storage_bytes is a local measurement, not available over the remote transport"
                    .to_string(),
            )
            .with_context("table_storage_bytes", Some(name)));
        }
        // The concrete engine handle carries `storage_bytes`; the public
        // wrapper returned by `open_table` does not.
        self.open_table_handle(name)?
            .storage_bytes()
            .map_err(|e| InfinoError::from(e).with_context("table_storage_bytes", Some(name)))
    }

    /// List the names of every table registered in this catalog,
    /// alphabetically.
    ///
    /// ```
    /// # let db = infino::connect("memory://")?;
    /// let names: Vec<String> = db.list_tables()?;
    /// # let _ = names;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn list_tables(&self) -> Result<Vec<String>, InfinoError> {
        match &self.inner.store {
            CatalogStore::Memory(map) => {
                let mut names: Vec<String> = map
                    .lock()
                    .expect("catalog mutex poisoned")
                    .keys()
                    .cloned()
                    .collect();
                names.sort();
                Ok(names)
            }
            CatalogStore::Storage { root, catalog, .. } => Ok(read_catalog_body(root, catalog)?
                .tables
                .keys()
                .cloned()
                .collect()),
            #[cfg(feature = "remote")]
            CatalogStore::Remote(c) => c.list_tables(),
        }
    }

    /// Run SQL across the tables in this catalog. Every relation the query
    /// names is resolved through the catalog and registered into one
    /// DataFusion session, so cross-table joins and aggregations work.
    /// Returns the collected result batches.
    ///
    /// Read-only, and one statement per call: a query, `EXPLAIN` or
    /// `DESCRIBE`. A write of any kind is refused with [`InfinoError::Query`];
    /// writes go through a table's `append`, `update` and `delete`.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_array::{LargeStringArray, RecordBatch};
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("body", DataType::LargeUtf8, false)]));
    /// # let posts = db.create_table("posts", schema.clone(), IndexSpec::new().fts("body"))?;
    /// # posts.append(&RecordBatch::try_new(schema, vec![Arc::new(LargeStringArray::from(vec!["hello"]))])?, None)?;
    /// let rows = db.query_sql("SELECT _id, body FROM posts")?;
    /// assert_eq!(rows.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn query_sql(&self, sql: &str) -> Result<Vec<RecordBatch>, InfinoError> {
        self.query_sql_cancellable(sql, &QueryCancel::unheld())
    }

    /// [`query_sql`](Self::query_sql) that stops when `cancel` fires.
    ///
    /// Fire `cancel` from another thread and the call returns
    /// [`InfinoError::Cancelled`] soon after, whether the query is resolving
    /// its tables, planning (which opens the files it reads) or executing. The
    /// planning and execution it drops stop at their next await point and
    /// give back the cache and memory they reserved. A handle that has
    /// already fired returns at once, without reading anything.
    ///
    /// What a cancel does not cut short:
    /// - Work already handed off, which finishes after the call returns: the
    ///   batch each of the plan's tasks is computing, a table being opened or
    ///   checked for a newer manifest (the table is ready for the next
    ///   query), an object-store read a search function is
    ///   waiting on, CPU work on the reader pool, a manifest part being loaded
    ///   (it lands in the cache for the next query), and the background
    ///   download of a file the query opened, as after any query. Until a
    ///   table open handed off this way is done, its reads count as the
    ///   connection's foreground reads and the call's trace span stays open.
    ///   Under bounded staleness, the open has already taken the table's
    ///   freshness check, so a query right after the cancel is served the
    ///   snapshot from before it until the open lands, as a concurrent query
    ///   would be.
    /// - A table open while many others are in flight across the process: it
    ///   runs on the calling thread, and the call waits for it.
    /// - A hosted connection's request: the handle is checked only before it
    ///   is sent.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec, InfinoError, QueryCancel};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("body", DataType::LargeUtf8, false)]));
    /// # db.create_table("posts", schema, IndexSpec::new().fts("body"))?;
    /// let cancel = QueryCancel::new();
    /// // Typically fired from another thread, for example when a deadline passes.
    /// cancel.cancel();
    /// let result = db.query_sql_cancellable("SELECT _id FROM posts", &cancel);
    /// assert!(matches!(result, Err(InfinoError::Cancelled(_))));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(
        feature = "detailed-tracing",
        // Connection-level entry: no table handle yet, so no `role` — the
        // per-table spans beneath this one carry it. The empty fields are
        // filled in once the query has run: what it returned, the per-op
        // counters the meter collected for it, and the object-store
        // requests and bytes the connection issued meanwhile, so the span,
        // the billed read work and the GETs can be read against each other.
        // Named for `query_sql`, which every caller's trace already searches
        // by; the plain form adds no span of its own.
        tracing::instrument(name = "query_sql", skip_all, fields(
            sql = sql,
            origin = OpOrigin::Query.as_str(),
            rows_out = tracing::field::Empty,
            sql_page_bytes = tracing::field::Empty,
            planned_read_ranges = tracing::field::Empty,
            rows_materialized = tracing::field::Empty,
            tables_read = tracing::field::Empty,
            kernel_cpu_ns = tracing::field::Empty,
            fts_postings_bytes = tracing::field::Empty,
            vector_cells_scanned = tracing::field::Empty,
            vector_candidates_scanned = tracing::field::Empty,
            vector_rows_reranked = tracing::field::Empty,
            store_heads = tracing::field::Empty,
            store_gets = tracing::field::Empty,
            store_get_bytes = tracing::field::Empty,
            store_bg_gets = tracing::field::Empty,
            store_bg_get_bytes = tracing::field::Empty,
        ))
    )]
    pub fn query_sql_cancellable(
        &self,
        sql: &str,
        cancel: &QueryCancel,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        debug!(sql, "running sql query");

        cancel
            .check()
            .map_err(|e| e.with_context("query_sql", None))?;

        // A hosted connection forwards the SQL to the endpoint; the local
        // DataFusion path below runs only for local backends. The request
        // blocks until the endpoint answers, so the cancel above is the only
        // one it sees.
        #[cfg(feature = "remote")]
        if let CatalogStore::Remote(c) = &self.inner.store {
            return c.query_sql(sql);
        }

        // Past the cap the planner aborts instead of erroring; refuse before any planning work.
        ensure_sql_within_connective_cap(sql)?;

        // Gate SQL heap on the connection budget: DataFusion allocates the
        // working set (sort / aggregate / join), so its pool is the gate. The
        // same constructor as a table reader's, so covered aggregates are
        // answered from manifest statistics here too. A session built from
        // our own budget config failing is ours, not the query's.
        let template = &self.inner.sql_session_template;
        let (budget, spill) = (
            &self.inner.connection_memory_budget,
            self.inner.sql_spill.as_deref(),
        );
        let session_error = |e: DataFusionError| {
            InfinoError::Backend(e.to_string()).with_context("query_sql", None)
        };

        // Enough to parse, look up tables and read a small page. A context, which
        // costs more than such a page, is made once there is a statement to plan.
        let state = template.state(budget, spill).map_err(session_error)?;
        // A statement this connection planned before is not parsed again: its
        // kept plan names the catalog tables to register, and what the parse
        // found about them (see `StatementPlans`).
        let kept = self.inner.statement_plans.get(sql);
        // A page the walk answers keeps no plan. One it declined does, and is
        // held back when the walk is to try it again. A kept plan calls no table
        // function (see `StatementPlans`).
        let (statement, tables, page, calls_functions) = match &kept {
            Some((tables, _)) => (None, tables.clone(), None, false),
            None => {
                let statement = read_only_statement(state, sql)
                    .map_err(|e| e.with_context("query_sql", None))?;
                // Resolve the relations the query names and register each that
                // is a catalog table. Unknown names (CTEs, search TVFs, aliases)
                // are skipped — the planner resolves those by other means or errors.
                let refs = state
                    .resolve_table_references(&statement)
                    .map_err(|e| datafusion_planning_error(&e).with_context("query_sql", None))?;
                // An introspection view is no catalog table. Opening its bare
                // name would open (and count) a user table that shares it, such
                // as one named `columns`; the block below registers what the
                // views describe.
                // A table function the statement calls (`FROM bm25_search(...)`) is
                // resolved by the planner, never the catalog: looking its name up
                // would read the catalog on every such statement only to miss.
                let normalize = state
                    .config()
                    .options()
                    .sql_parser
                    .enable_ident_normalization;
                let calls = table_function_calls(&statement, normalize);
                let names = refs
                    .iter()
                    .filter(|r| r.schema() != Some(INFORMATION_SCHEMA))
                    .filter(|r| !calls.contains(*r))
                    .map(|r| r.table().to_string())
                    .collect();
                let describes_catalog =
                    references_information_schema(&refs) || shows_catalog(&statement);
                let declared_types = describes_table(&statement) || describes_catalog;
                let page = PlainRead::of(&statement, normalize);
                let tables = KeptTables {
                    page: page.is_some(),
                    names,
                    reads_data: reads_table_data(&statement),
                    statistics: uses_statistics(&statement),
                    declared_types,
                    describes_catalog,
                    // A statement that shows a table's columns shows them all.
                    columns: if declared_types {
                        None
                    } else {
                        named_columns(&statement, normalize).map(Arc::new)
                    },
                };
                (Some(statement), tables, page, !calls.is_empty())
            }
        };

        // Caller-thread pickup, same as reader mint: the drive future may
        // poll on runtime threads where the scope's slot is invisible.
        let op_stats = op_stats::current();
        // The tables the statement reads, counted once each across its
        // relations and its search and graph functions. A statement that
        // only describes tables counts none.
        let table_reads = op_stats
            .as_ref()
            .filter(|_| tables.reads_data)
            .map(|stats| Arc::new(search_tvf::TableReads::new(Arc::clone(stats))));

        let mut seen = HashSet::new();
        // Held until the statement ends: its scans reach a table through a weak
        // reference, and another caller may drop the table meanwhile.
        let mut opened: Vec<OpenedTable> = Vec::new();
        // The catalog table `name`, once open, as the statement reads it: under `registered_as`.
        let read_as = |name: &str, registered_as: &str, table: Option<StatementTable>| {
            let (handle, reader) = table?;
            // A relation the statement names and the catalog holds: a table
            // it reads. The introspection registration below only describes
            // the catalog, so it is not counted.
            if let Some(reads) = &table_reads {
                reads.record(self, name);
            }
            Some(OpenedTable {
                registered_as: registered_as.to_owned(),
                handle,
                reader,
            })
        };
        let names: Vec<&str> = tables
            .names
            .iter()
            .filter(|name| seen.insert(String::clone(name)))
            .map(String::as_str)
            .collect();
        let read = self
            .open_all_for_statement(&names, cancel, tables.statistics)
            .map_err(|e| e.with_context("query_sql", None))?;
        for (name, table) in names.into_iter().zip(read) {
            opened.extend(read_as(name, name, table));
        }

        // A plain page of one table's rows, `SELECT columns FROM t [WHERE p]
        // [ORDER BY columns] LIMIT k`, or a count of them, is read from the
        // table's files and indexes without planning the statement where they
        // answer (see `sql_page`). One they decline is planned below, over the
        // same snapshot.
        if let Some(page) = &page
            && let [table] = opened.as_slice()
            && tables.names == [page.table()]
        {
            let close_out = CloseOut::begin(
                || op_stats.clone(),
                || Some(Arc::clone(&self.inner.usage_meter)),
            );
            if let Some(batches) =
                sql_page::read_plain(state, table, page, tables.columns.as_deref(), cancel)
            {
                self.inner.statement_plans.walked(sql);
                // A cancel that fired during the walk answers as it would
                // have during the statement.
                let result = cancel
                    .check()
                    .map(|()| batches)
                    .map_err(|e| e.with_context("query_sql", None));
                match &result {
                    Ok(batches) => close_out.finish_batches(batches),
                    Err(_) => close_out.finish_failed(),
                }
                self.forget_query_data();
                return result;
            }
        }

        let ctx = template.context(budget, spill).map_err(session_error)?;

        // A query that reads `information_schema` — directly, or through a
        // `SHOW TABLES` / `SHOW COLUMNS` statement the planner rewrites into
        // one — describes the catalog rather than naming the tables it wants
        // registered: the only `FROM` relations it resolves are the
        // introspection views themselves. The views are synthesized from the
        // registered catalog, so every catalog table the statement does not
        // name is registered by its declared columns alone, read as
        // `Connection::schema` reads them: no table is opened, because opening
        // one loads its manifest, which grows with its columns and superfiles,
        // and a describe of every table in a catalog of wide tables must fit in
        // memory. A table the statement names was opened above.
        if tables.describes_catalog {
            // A storage catalog is read once here, and every describe resolves
            // its table from that read rather than reading the catalog again.
            let listed = match &self.inner.store {
                CatalogStore::Storage { root, catalog, .. } => Some(
                    read_catalog_body(root, catalog)
                        .map_err(|e| e.with_context("query_sql", None))?,
                ),
                _ => None,
            };
            let catalog: Vec<String> = match &listed {
                Some(body) => body.tables.keys().cloned().collect(),
                None => self
                    .list_tables()
                    .map_err(|e| e.with_context("query_sql", None))?,
            };
            // Each table goes in under the name an unquoted reference folds
            // to, so `SHOW COLUMNS FROM Docs` finds `Docs`. Tables whose names
            // fold to the same name (`Docs` and `docs`) each keep their exact
            // name instead, so none takes another's place.
            let mut folds: HashMap<String, usize> = HashMap::new();
            for name in &catalog {
                *folds.entry(name.to_ascii_lowercase()).or_default() += 1;
            }
            let mut names = Vec::new();
            for name in catalog {
                let folded = name.to_ascii_lowercase();
                let sql_name = match folds.get(&folded) {
                    Some(1) => folded,
                    _ => name.clone(),
                };
                // Named unquoted, `Docs` is `docs`, which opened nothing above:
                // it is opened under that name, so its rows read.
                if sql_name != name && tables.names.contains(&sql_name) {
                    let table = self
                        .open_for_statement_cancellable(&name, cancel, tables.statistics)
                        .map_err(|e| e.with_context("query_sql", None))?;
                    opened.extend(read_as(&name, &sql_name, table));
                } else if seen.insert(name.clone()) {
                    names.push((name, sql_name));
                }
            }
            self.describe_and_register_all(&ctx, &names, listed, cancel)
                .map_err(|e| e.with_context("query_sql", None))?;
        }

        for table in &opened {
            table
                .reader
                .register_into(
                    &ctx,
                    &table.registered_as,
                    tables.declared_types,
                    tables.columns.as_deref(),
                )
                .map_err(|e| InfinoError::from(e).with_context("query_sql", None))?;
        }

        // What the one table a statement reads holds, for `fit_partitions`. A
        // search or graph function finds its table when it is called, and an
        // introspection statement reads no table rows.
        let table_size = match opened.as_slice() {
            [table] if !calls_functions && !tables.declared_types => table.handle.committed_size(),
            _ => None,
        };

        // Search TVFs resolve their leading table-name argument through
        // the catalog at call time (so a table named only inside a TVF —
        // not as a `FROM` relation — still resolves).
        search_tvf::register_search_tvfs(&ctx, self.clone(), table_reads.clone());
        // The graph functions walk an edge table of this catalog by name, or
        // the one attached from another catalog with no name.
        #[cfg(feature = "graph-index")]
        {
            let attached = self
                .inner
                .graph
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            match attached {
                Some((graph, table)) => {
                    let graph = graph
                        .upgrade()
                        .map(|inner| Connection { inner })
                        .ok_or_else(|| {
                            InfinoError::Query(
                                "the attached graph's connection was dropped; keep it open while \
                                 it is attached, or attach it again"
                                    .to_string(),
                            )
                        })?;
                    search_tvf::register_graph_tvfs(
                        &ctx,
                        graph,
                        self.clone(),
                        Some(table),
                        table_reads,
                    );
                }
                None => search_tvf::register_graph_tvfs(
                    &ctx,
                    self.clone(),
                    self.clone(),
                    None,
                    table_reads,
                ),
            }
        }
        trace::follow_spans_into_datafusion_tasks();

        // What the span records when the query is done; see `CloseOut`.
        let close_out = CloseOut::begin(
            || op_stats.clone(),
            || Some(Arc::clone(&self.inner.usage_meter)),
        );
        let collector = op_stats.clone();
        let connection = self.clone();
        let statement_text = sql.to_owned();
        let kept_plan = kept.map(|(_, plan)| plan);
        // The tables registered narrowed, to register over every column
        // again should the statement fail to plan over the narrowed ones.
        let narrowed_tables: Vec<(String, SupertableReader)> = if tables.columns.is_some() {
            opened
                .iter()
                .map(|table| (table.registered_as.clone(), table.reader.clone()))
                .collect()
        } else {
            Vec::new()
        };
        let mut kept_tables = KeptTables {
            names: opened.iter().map(|t| t.registered_as.clone()).collect(),
            ..tables
        };
        let statement = async move {
            // Plan on this runtime's 16 MiB workers, not the calling thread `block_on` polls on:
            // planner recursion depth must not hang on a stack the engine does not own. A panic
            // surfaces through the join as a query error.
            let planner_ctx = ctx.clone();
            // The planning task runs on another thread, which inherits no
            // span on its own. `sql.plan` is made here, under this call's
            // span, and the task carries it along. The task tracer
            // (`trace::follow_spans_into_datafusion_tasks`) is installed only
            // with `detailed-tracing`, so the span is attached here too, or
            // planning's log lines lose this call's span in every other build.
            let planning = async move {
                // Plan the statement already parsed and checked, check the plan, execute.
                // `SessionContext::sql` would run a DDL or session statement while producing
                // the DataFrame, so the second read-only check sits between planning and
                // execution. It runs on the planned tree and catches what the statement does
                // not show: `SELECT ... INTO` reads like a query and plans to a CREATE TABLE.
                // Planning has no side effects; a refused statement has touched nothing.
                let bound = match kept_plan {
                    Some(plan) => StatementPlans::bind(plan, &planner_ctx)
                        .await
                        .map_err(|e| datafusion_planning_error(&e))?,
                    None => None,
                };
                let parsed = bound.is_none();
                let plan = match bound {
                    Some(plan) => plan,
                    None => {
                        // Not kept, or kept against a table that has changed
                        // since: parsed from its text.
                        let statement = match statement {
                            Some(statement) => statement,
                            None => read_only_statement(&planner_ctx.state(), &statement_text)?,
                        };
                        match planner_ctx.state().statement_to_plan(statement).await {
                            Ok(plan) => plan,
                            Err(error)
                                if !narrowed_tables.is_empty()
                                    && names_a_missing_column(&error) =>
                            {
                                // Planned again over every column: its error then
                                // lists the table's columns, so it can name the one
                                // a misspelt name meant, and a column the parse
                                // missed still plans. Only a statement naming a
                                // column its tables lack pays for the second plan;
                                // should registering them again fail, its own
                                // error stands.
                                let widened =
                                    narrowed_tables.iter().try_for_each(|(name, reader)| {
                                        planner_ctx
                                            .deregister_table(TableReference::bare(name.as_str()))
                                            .map_err(|e| datafusion_planning_error(&e))?;
                                        reader
                                            .register_into(&planner_ctx, name, false, None)
                                            .map_err(InfinoError::from)
                                    });
                                if widened.is_err() {
                                    return Err(datafusion_planning_error(&error));
                                }
                                let statement =
                                    read_only_statement(&planner_ctx.state(), &statement_text)?;
                                let plan = planner_ctx
                                    .state()
                                    .statement_to_plan(statement)
                                    .await
                                    .map_err(|e| datafusion_planning_error(&e))?;
                                warn!(
                                    "a statement planned only over every column of its tables; \
                                     its parse missed a column it names"
                                );
                                kept_tables.columns = None;
                                plan
                            }
                            Err(e) => return Err(datafusion_planning_error(&e)),
                        }
                    }
                };

                read_only_sql_options()
                    .verify_plan(&plan)
                    .map_err(|e| InfinoError::Query(format!("{READ_ONLY_REFUSAL} ({e})")))?;
                // Not kept, though `keep` would refuse these plans anyway (it
                // caches only plans whose scans are all tables): `SHOW COLUMNS
                // FROM t` checks `t` exists while planning, so a kept plan would
                // answer with an empty list once `t` is dropped.
                if parsed && !kept_tables.describes_catalog {
                    connection
                        .inner
                        .statement_plans
                        .keep(&statement_text, kept_tables, &plan);
                }

                // An aggregate's inputs are read before optimization (parts,
                // deleted rows), so the rewrite can answer it from manifest
                // statistics.
                prepare_aggregate_inputs(&plan, &planner_ctx.state())
                    .await
                    .map_err(InfinoError::from)?;

                if let Some(size) = table_size {
                    fit_partitions(&planner_ctx, &plan, size);
                }

                let df = planner_ctx
                    .execute_logical_plan(plan)
                    .await
                    .map_err(|e| datafusion_error(&e))?;

                // Execute through the physical plan (what `DataFrame::collect`
                // does internally) so the plan handle survives execution and
                // DataFusion's own operator metrics — elapsed compute, scan
                // output rows — can be folded into the per-query stats.
                let task_ctx = planner_ctx.task_ctx();
                let plan = df
                    .create_physical_plan()
                    .await
                    .map_err(|e| datafusion_error(&e))?;
                Ok::<_, InfinoError>((task_ctx, plan))
            }
            .instrument(detail_span!("sql.plan"))
            .in_current_span();
            let (task_ctx, plan) = spawn_for_statement(op_stats.clone(), planning)
                .await
                .map_err(|join| {
                    // A panic while planning is the engine's fault, never the query's.
                    InfinoError::Backend(format!("planning task failed: {join}"))
                })??;
            // The shared meter-collect-harvest step: the root wrapper
            // meters the whole plan (aggregation, sort and join work sits
            // above the scan and is this query's CPU too), the scan
            // wrapper still counts on spawned partitions where the root's
            // thread never runs, and the shared bracket depth keeps a
            // single-partition plan from counting both.
            let batches = collect_plan_metered(&plan, task_ctx, &op_stats)
                .instrument(detail_span!("sql.execute"))
                .await
                .map_err(|e| datafusion_error(&e))?;
            // An empty Vec carries no schema, so hand back one empty batch
            // instead. Its schema comes from the physical plan, not the
            // DataFrame: the scan types scalar strings as `Utf8View`, and
            // `expand_views_at_output` undoes that during optimization,
            // which the DataFrame's logical plan predates.
            let batches = if batches.is_empty() {
                vec![RecordBatch::new_empty(plan.schema())]
            } else {
                batches
            };
            // Field ids are the engine's bookkeeping; a result carries the
            // caller's columns.
            Ok(batches
                .into_iter()
                .map(crate::supertable::schema::strip_field_ids)
                .collect::<Vec<_>>())
        };
        // The process memory limit watches the whole statement: planning holds the metadata of
        // every file a scan keeps, and execution streams batches the budget never sees.
        let drive = async move {
            run_within_process_limit(collector, statement)
                .await
                .map_err(|e| datafusion_error(&e))?
        };
        // The cancel races the whole query. Dropping `drive` stops planning
        // (its `SpawnedTask`) and execution (DataFusion aborts its partition
        // tasks on drop).
        let drive = cancel.unless_cancelled(drive);
        // A query that names a `FROM` catalog table drives on that table's
        // runtime; otherwise the connection's own. The fallback still has to
        // be multi-thread: a table-free query can be a search TVF, which
        // fans out object-store reads under the hood. Every error out of
        // `drive` gets its `query_sql` context here, once.
        let result = match opened.first() {
            Some(table) => table
                .handle
                .block_on_query(drive)
                .map_err(|e: InfinoError| e.with_context("query_sql", None)),
            None => bridge_on_runtime(drive, &self.query_runtime())
                .map_err(|e: InfinoError| e.with_context("query_sql", None)),
        };

        // A failed or cancelled query records what it read too; for a cancelled one, the reads it
        // made before it stopped are the number worth seeing.
        match &result {
            Ok(batches) => close_out.finish_batches(batches),
            Err(_) => close_out.finish_failed(),
        }

        self.forget_query_data();
        result
    }

    /// End a query: under [`KeepBetweenQueries::Metadata`], every table this
    /// connection holds open drops what the query read from its data
    /// ([`SupertableHandle::forget_query_data`]). Every table rather than the
    /// statement's own, since a search function opens its table by name as
    /// the statement runs. A no-op on a connection that keeps everything.
    fn forget_query_data(&self) {
        if self.inner.options.keep_between_queries != KeepBetweenQueries::Metadata {
            return;
        }
        let tables: Vec<SupertableHandle> = match &self.inner.store {
            CatalogStore::Memory(map) => map
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .values()
                .cloned()
                .collect(),
            CatalogStore::Storage { handles, .. } => {
                handles.iter().map(|entry| entry.value().clone()).collect()
            }
            #[cfg(feature = "remote")]
            CatalogStore::Remote(_) => Vec::new(),
        };
        for table in tables {
            table.forget_query_data();
        }
        // A graph attached from another catalog was read on this connection's
        // behalf, so what the query read of it goes too, whatever its own
        // connection keeps.
        #[cfg(feature = "graph-index")]
        {
            let attached = self
                .inner
                .graph
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            if let Some((graph, table)) = attached
                && let Some(graph) = graph.upgrade()
                && let CatalogStore::Storage { handles, .. } = &graph.store
                && let Some(edges) = handles.get(&table)
            {
                edges.value().drop_query_data();
            }
        }
    }

    /// [`Self::open_for_statement`] for one query, returning `Cancelled` as soon
    /// as `cancel` fires.
    ///
    /// An open that may read storage moves to the I/O runtime's blocking pool
    /// and races the cancel: a table not built yet loads its whole manifest,
    /// which nothing can interrupt midway, and a snapshot due its freshness
    /// check reads the pointer, and a newer manifest if one was published. A
    /// cancelled open still finishes, so the next query finds the table
    /// built. An open that reads nothing stays on the calling thread, since
    /// the hop would cost more than the open, and so do one past
    /// [`MAX_CANCELLABLE_OPENS`] and a freshness check no caller can cancel. A
    /// table not built yet moves even then: its load is long, and the caller
    /// may be an async worker.
    fn open_for_statement_cancellable(
        &self,
        name: &str,
        cancel: &QueryCancel,
        statistics: bool,
    ) -> Result<Option<StatementTable>, InfinoError> {
        cancel.check()?;
        // A memory catalog opens without reading storage, and a hosted one
        // never opens tables here.
        if !matches!(self.inner.store, CatalogStore::Storage { .. }) {
            return self.open_for_statement(name, statistics);
        }
        if let Some(table) = self.open_handle(name, statistics)
            && (cancel.is_unheld() || !table.pointer_refresh_pending())
        {
            return with_reader(table);
        }
        let Ok(slot) = CANCELLABLE_OPENS.try_acquire() else {
            return self.open_for_statement(name, statistics);
        };
        // The reader takes the query's work counters from the thread that
        // makes it (`op_stats::current`), so they move with the open.
        let opened = self.open_on_pool(name, slot, op_stats::current(), statistics);
        bridge_on_runtime(cancel.unless_cancelled(opened), &shared_io_runtime())
    }

    /// [`Self::open_for_statement_cancellable`] for each of `names`, in their
    /// order. On an object store the open tables due a freshness check are
    /// checked first, side by side, and of several that fail the first in
    /// order is the error. The others open in turn, so a cancelled query opens
    /// no more of them.
    fn open_all_for_statement(
        &self,
        names: &[&str],
        cancel: &QueryCancel,
        statistics: bool,
    ) -> Result<Vec<Option<StatementTable>>, InfinoError> {
        cancel.check()?;
        let remote = match &self.inner.store {
            CatalogStore::Storage { root, .. } => root.local_path(CATALOG_PATH).is_none(),
            _ => false,
        };
        let is_due = |name: &&str| {
            self.open_handle(name, statistics)
                .is_some_and(|table| table.pointer_refresh_pending())
        };
        let due: Vec<&str> = names
            .iter()
            .copied()
            .filter(|name| remote && is_due(name))
            .collect();
        let mut checked = HashMap::new();
        if due.len() > 1 {
            let checks = stream::iter(&due)
                .map(|name| async {
                    let slot = CANCELLABLE_OPENS
                        .acquire()
                        .await
                        .expect("invariant: the open slots are never closed");
                    let table = self.open_on_pool(name, slot, op_stats::current(), statistics);
                    Ok((*name, table.await?))
                })
                .buffered(TABLE_READ_CONCURRENCY)
                .try_collect();
            checked = bridge_on_runtime(cancel.unless_cancelled(checks), &shared_io_runtime())?;
        }
        names
            .iter()
            .map(|name| match checked.remove(name) {
                Some(table) => Ok(table),
                None => self.open_for_statement_cancellable(name, cancel, statistics),
            })
            .collect()
    }

    /// The open handle of the stored table `name`, with its per-column
    /// statistics loaded for a statement that reads them (`statistics`).
    fn open_handle(&self, name: &str, statistics: bool) -> Option<SupertableHandle> {
        match &self.inner.store {
            CatalogStore::Storage { handles, .. } => {
                live_handle(handles, name).filter(|table| !statistics || table.statistics_loaded())
            }
            _ => None,
        }
    }

    /// Start [`Self::open_for_statement`] on the I/O runtime's blocking pool,
    /// holding `slot` until the open is done. Dropping the returned future
    /// leaves the open running, so a cancelled open still finishes.
    fn open_on_pool(
        &self,
        name: &str,
        slot: SemaphorePermit<'static>,
        collector: Option<Arc<OpStatsCollector>>,
        statistics: bool,
    ) -> impl Future<Output = Result<Option<StatementTable>, InfinoError>> + use<> {
        #[cfg(test)]
        OPENS_ON_POOL.set(OPENS_ON_POOL.get() + 1);
        let conn = self.clone();
        let table = name.to_owned();
        let opening = shared_io_runtime().spawn_blocking(carry_span(move || {
            let _slot = slot;
            op_stats::attached(collector, || conn.open_for_statement(&table, statistics))
        }));
        async {
            match opening.await {
                Ok(opened) => opened,
                // A panic reaches the caller as it does from an inline open.
                Err(join) => panic::resume_unwind(join.into_panic()),
            }
        }
    }

    /// Register every catalog table in `names` into `ctx` by its declared
    /// columns alone ([`DescribedTable`], from [`Self::declared_sql_schema`]),
    /// each under the name paired with it, so the `information_schema` views
    /// list it without the table being opened. A table dropped since `names` was listed is left out, as a
    /// table the statement names is when it is not there. `listed` is the
    /// catalog read `names` came from, when there was one, so no describe
    /// reads it again.
    ///
    /// Up to [`TABLE_READ_CONCURRENCY`] describes are in flight at once,
    /// each on the I/O runtime's blocking pool holding a
    /// [`CANCELLABLE_OPENS`] slot, and the next one starts as soon as any one
    /// ends, so one slow table never holds back the rest.
    fn describe_and_register_all(
        &self,
        ctx: &SessionContext,
        names: &[(String, String)],
        listed: Option<Arc<CatalogBody>>,
        cancel: &QueryCancel,
    ) -> Result<(), InfinoError> {
        cancel.check()?;
        let describes = stream::iter(names.iter())
            .map(|(name, registered_as)| {
                let conn = self.clone();
                let session = ctx.clone();
                let table = name.clone();
                let registered_as = registered_as.clone();
                let listed = listed.clone();
                async move {
                    let slot = CANCELLABLE_OPENS
                        .acquire()
                        .await
                        .expect("invariant: the open slots are never closed");
                    let describing = shared_io_runtime().spawn_blocking(carry_span(move || {
                        let _slot = slot;
                        conn.describe_and_register(
                            &session,
                            &table,
                            &registered_as,
                            listed.as_deref(),
                        )
                    }));
                    match describing.await {
                        Ok(described) => described,
                        // A panic reaches the caller as it does from an inline describe.
                        Err(join) => panic::resume_unwind(join.into_panic()),
                    }
                }
            })
            .buffer_unordered(TABLE_READ_CONCURRENCY)
            .try_collect::<Vec<()>>();
        bridge_on_runtime(
            cancel.unless_cancelled(describes).in_current_span(),
            &shared_io_runtime(),
        )?;
        Ok(())
    }

    /// Register the catalog table `name` into `ctx` as `registered_as` by its
    /// declared columns alone (see [`Self::describe_and_register_all`]);
    /// nothing for a table that is not there.
    fn describe_and_register(
        &self,
        ctx: &SessionContext,
        name: &str,
        registered_as: &str,
        listed: Option<&CatalogBody>,
    ) -> Result<(), InfinoError> {
        let schema = match self.declared_sql_schema(name, listed) {
            Ok(schema) => schema,
            Err(InfinoError::NotFound(_)) => return Ok(()),
            Err(e) => return Err(e),
        };
        // Registering a table we just built is ours to get right. A bare
        // reference, not one parsed as SQL, which would fold the name again
        // and cut `x--y` at the comment.
        ctx.register_table(
            TableReference::bare(registered_as),
            Arc::new(DescribedTable::new(name.to_owned(), schema)),
        )
        .map_err(|e| InfinoError::Backend(e.to_string()).with_context("query_sql", Some(name)))?;
        Ok(())
    }

    /// Open the catalog table `name` with a reader of its rows as fresh as the
    /// connection asks, or `None` for a table that is not there.
    fn open_for_statement(
        &self,
        name: &str,
        statistics: bool,
    ) -> Result<Option<StatementTable>, InfinoError> {
        match self.open_table_handle_for(name, statistics) {
            Ok(table) => with_reader(table),
            Err(InfinoError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Runtime for the table-free `query_sql` fallback.
    fn query_runtime(&self) -> Arc<Runtime> {
        shared_io_runtime()
    }
}

/// Parse `sql` into the one statement `query_sql` runs, refusing a write before it is planned.
///
/// ```text
///  sql ──► parse ──► one statement? ──no──► Query: "runs exactly one SQL statement"
///                          │
///                      reads only? ──no──► Query: read-only refusal
///                          │
///                   planned once from this statement, then the plan is checked again
/// ```
///
/// Checking the statement, not only the plan, is what refuses a write DataFusion cannot plan
/// (`ALTER TABLE`, an `INSERT` inside a CTE): planning fails on those before the plan check
/// runs, and they would otherwise read as SQL a later version might support.
fn read_only_statement(state: &SessionState, sql: &str) -> Result<DFStatement, InfinoError> {
    let recursion_limit = state.config().options().sql_parser.recursion_limit.get();

    let mut statements = DFParserBuilder::new(sql)
        .with_dialect(&GenericDialect {})
        .with_recursion_limit(recursion_limit)
        .build()
        .and_then(|mut parser| parser.parse_statements())
        .map_err(|e| datafusion_planning_error(&e))?;

    let (Some(mut statement), true) = (statements.pop_front(), statements.is_empty()) else {
        return Err(InfinoError::Query(
            "query_sql runs exactly one SQL statement".to_string(),
        ));
    };

    if !reads_only(&statement) {
        return Err(InfinoError::Query(READ_ONLY_REFUSAL.to_string()));
    }

    exact_wide_integers(&mut statement);
    Ok(statement)
}

/// Read every whole-number literal too wide for 64 bits as the exact decimal it spells.
///
/// DataFusion reads a number literal as an `i64`, else a `u64`, else a `Float64`. A row's `_id`
/// is a 32-digit `DECIMAL(38, 0)`, so `WHERE _id = 3304...` compared the column with a float:
/// the comparison is coerced to `Decimal128(38, 15)`, which overflows and fails the query, and a
/// float would not hold the 32 digits anyway. Each such literal becomes
/// `CAST('<digits>' AS DECIMAL(38, 0))`, which compares with the column exactly. A literal that
/// fits 64 bits, has a fraction or an exponent, or is past `MAX_EXACT_INTEGER_DIGITS` is left as
/// DataFusion reads it.
fn exact_wide_integers(statement: &mut DFStatement) {
    match statement {
        DFStatement::Statement(statement) => {
            let _ = visit_expressions_mut(statement.as_mut(), |expr| {
                if let Some(digits) = wide_integer_digits(expr) {
                    *expr = SqlExpr::Cast {
                        kind: CastKind::Cast,
                        expr: Box::new(SqlExpr::Value(SqlValue::SingleQuotedString(digits).into())),
                        data_type: SqlDataType::Decimal(ExactNumberInfo::PrecisionAndScale(
                            MAX_EXACT_INTEGER_DIGITS as u64,
                            0,
                        )),
                        format: None,
                    };
                }
                ControlFlow::<()>::Continue(())
            });
        }
        DFStatement::Explain(explain) => exact_wide_integers(&mut explain.statement),
        _ => {}
    }
}

/// The digits of `expr` when it is a whole-number literal DataFusion would read as a float: past
/// `u64` and within `MAX_EXACT_INTEGER_DIGITS`. A sign is a separate unary operator in the AST, so
/// the literal itself is digits alone.
fn wide_integer_digits(expr: &SqlExpr) -> Option<String> {
    let SqlExpr::Value(value) = expr else {
        return None;
    };
    let SqlValue::Number(text, _) = &value.value else {
        return None;
    };
    let whole = !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    (whole && text.len() <= MAX_EXACT_INTEGER_DIGITS && text.parse::<u64>().is_err())
        .then(|| text.clone())
}

/// Whether `statement`, and every statement nested in it, only reads: an `INSERT` can hide in a
/// CTE, in parentheses or under an `EXPLAIN`. An allowlist, so a statement kind nobody listed is
/// refused rather than run.
fn reads_only(statement: &DFStatement) -> bool {
    match statement {
        DFStatement::Statement(statement) => visit_statements(statement.as_ref(), |nested| {
            if is_read(nested) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        })
        .is_continue(),

        DFStatement::Explain(explain) => reads_only(&explain.statement),

        _ => false,
    }
}

/// The statements that change nothing: a query, and the ones that describe (`EXPLAIN`,
/// `DESCRIBE`, every `SHOW` form). Listing a read DataFusion cannot plan is deliberate: the
/// planner then reports it as unsupported, not as a write. A statement nested in one of these is
/// checked on its own.
fn is_read(statement: &SqlStatement) -> bool {
    matches!(
        statement,
        SqlStatement::Query(_)
            | SqlStatement::Explain { .. }
            | SqlStatement::ExplainTable { .. }
            | SqlStatement::ShowCatalogs { .. }
            | SqlStatement::ShowCharset(_)
            | SqlStatement::ShowCollation { .. }
            | SqlStatement::ShowColumns { .. }
            | SqlStatement::ShowCreate { .. }
            | SqlStatement::ShowDatabases { .. }
            | SqlStatement::ShowFunctions { .. }
            | SqlStatement::ShowObjects(_)
            | SqlStatement::ShowProcessList { .. }
            | SqlStatement::ShowSchemas { .. }
            | SqlStatement::ShowStatus { .. }
            | SqlStatement::ShowTables { .. }
            | SqlStatement::ShowVariable { .. }
            | SqlStatement::ShowVariables { .. }
            | SqlStatement::ShowViews { .. }
    )
}

/// `query_sql`'s second read-only check: refuse every plan node that acts on data, schema, or
/// session state (DDL, DML and `COPY`, session statements such as `SET`). **The check is on the
/// planned tree, so whatever the planner turns into a write is refused, however it was spelled.**
fn read_only_sql_options() -> SQLOptions {
    SQLOptions::new()
        .with_allow_ddl(false)
        .with_allow_dml(false)
        .with_allow_statements(false)
}

/// Occurrences of `or` / `and` as case-insensitive substrings: an upper bound on the true
/// connective count (`ORDER` or a literal only overcount), provable in one byte pass.
fn connective_upper_bound(sql: &str) -> usize {
    let bytes = sql.as_bytes();
    let mut count = 0usize;
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i].eq_ignore_ascii_case(&b'o') && bytes[i + 1].eq_ignore_ascii_case(&b'r') {
            count += 1;
            i += 2;
        } else if i + 2 < bytes.len()
            && bytes[i].eq_ignore_ascii_case(&b'a')
            && bytes[i + 1].eq_ignore_ascii_case(&b'n')
            && bytes[i + 2].eq_ignore_ascii_case(&b'd')
        {
            count += 1;
            i += 3;
        } else {
            i += 1;
        }
    }
    count
}

/// The opened `table` with a reader of it, made after the freshness check its
/// connection asks for.
///
/// `None` when the table was purged since it was opened: the name is then
/// skipped like one that was never a table, and the planner reports it, as
/// the search table functions do. Any other failure making the reader (a
/// storage fault, refused credentials) keeps its cause.
fn with_reader(table: SupertableHandle) -> Result<Option<StatementTable>, InfinoError> {
    match table
        .reader()
        .map_err(|e| InfinoError::from(QueryError::ManifestLoad(e)))
    {
        Ok(reader) => Ok(Some((table, reader))),
        Err(InfinoError::NotFound(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether `error` is a column no table of the plan holds: the one way a
/// statement planned over narrowed tables fails where one planned over every
/// column might not.
fn names_a_missing_column(error: &DataFusionError) -> bool {
    matches!(
        error.find_root(),
        DataFusionError::SchemaError(error, _)
            if matches!(error.as_ref(), DfSchemaError::FieldNotFound { .. })
    )
}

/// A catalog table a statement reads, opened for it: the name it is registered
/// under, and the reader whose snapshot the statement reads.
struct OpenedTable {
    registered_as: String,
    handle: SupertableHandle,
    reader: SupertableReader,
}

/// The columns `statement` may name, when it reads no others, or `None` when
/// it may read every column of a table, or name its columns by position:
///
/// - it is not a query (or an `EXPLAIN` of one);
/// - a `*` or `t.*` selects every column of a named relation it reads (a
///   table or a CTE), or `TABLE t` does, or a `SELECT` of no columns
///   (`FROM t`);
/// - a query pipes on (`|>`), or a `*` or `t.*` stands as an expression, or
///   a `t.*` or a `*` with options is a function's argument (a bare `*`, as
///   in `COUNT(*)`, passes no column);
/// - it joins `NATURAL`ly, on the columns two tables share, or `USING` a
///   column that is not a plain name;
/// - it renames a table's columns by position (`FROM t AS x(a, b)`);
/// - its body is of a kind not listed in [`reads_whole_rows`].
///
/// Otherwise the planner resolves every column it reads from a name it
/// holds: a bare identifier, a part of a dotted one, a `USING` column, or a
/// keyword called without parentheses (`user`). Each is normalized as the
/// planner normalizes it (`normalize`: unquoted folded to lower case, quoted
/// as written), and its tables are registered with only the columns those
/// names match.
fn named_columns(statement: &DFStatement, normalize: bool) -> Option<NamedColumns> {
    let inner = match statement {
        DFStatement::Statement(inner) => inner,
        DFStatement::Explain(explain) => return named_columns(&explain.statement, normalize),
        _ => return None,
    };
    match inner.as_ref() {
        SqlStatement::Query(_) => {}
        SqlStatement::Explain { statement, .. }
            if matches!(statement.as_ref(), SqlStatement::Query(_)) => {}
        _ => return None,
    }
    let mut names = ColumnNames {
        normalizer: IdentNormalizer::new(normalize),
        names: HashSet::new(),
    };
    if inner.visit(&mut names).is_break() {
        return None;
    }
    Some(NamedColumns::new(names.names))
}

/// Collects the names a query gives its tables' columns, and stops at one
/// that may read every column of a table (see [`named_columns`]).
struct ColumnNames {
    normalizer: IdentNormalizer,
    names: HashSet<String>,
}

impl ColumnNames {
    fn add(&mut self, ident: &Ident) {
        self.names.insert(self.normalizer.normalize(ident.clone()));
    }

    /// The `USING` columns of `joins`; stops at a `NATURAL` join, or a
    /// `USING` column that is not a plain name.
    fn add_joins(&mut self, joins: &[Join]) -> ControlFlow<()> {
        for join in joins {
            match join_constraint(&join.join_operator) {
                Some(JoinConstraint::Natural) => return ControlFlow::Break(()),
                Some(JoinConstraint::Using(columns)) => {
                    for part in columns.iter().flat_map(|column| &column.0) {
                        match part.as_ident() {
                            Some(ident) => self.add(ident),
                            None => return ControlFlow::Break(()),
                        }
                    }
                }
                Some(JoinConstraint::On(_) | JoinConstraint::None) | None => {}
            }
        }
        ControlFlow::Continue(())
    }
}

impl Visitor for ColumnNames {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
        if query.pipe_operators.is_empty() && !reads_whole_rows(&query.body) {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    }

    fn pre_visit_select(&mut self, select: &Select) -> ControlFlow<()> {
        for from in &select.from {
            self.add_joins(&from.joins)?;
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
        let renamed = |alias: &Option<TableAlias>| {
            alias
                .as_ref()
                .is_some_and(|alias| !alias.columns.is_empty())
        };
        match factor {
            TableFactor::Table {
                alias, args: None, ..
            } if renamed(alias) => ControlFlow::Break(()),
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                if renamed(alias) {
                    return ControlFlow::Break(());
                }
                self.add_joins(&table_with_joins.joins)
            }
            _ => ControlFlow::Continue(()),
        }
    }

    fn pre_visit_expr(&mut self, expr: &SqlExpr) -> ControlFlow<()> {
        match expr {
            SqlExpr::Identifier(ident) => self.add(ident),
            SqlExpr::CompoundIdentifier(idents) => {
                for ident in idents {
                    self.add(ident);
                }
            }
            SqlExpr::Wildcard(_) | SqlExpr::QualifiedWildcard(..) => {
                return ControlFlow::Break(());
            }
            SqlExpr::Function(function)
                if [&function.parameters, &function.args]
                    .into_iter()
                    .any(passes_whole_rows) =>
            {
                return ControlFlow::Break(());
            }
            // A keyword the parser reads as a call with no parentheses
            // (`user`, `localtime`): the planner reads its name as a column
            // when no function goes by it.
            SqlExpr::Function(function) if function.args == FunctionArguments::None => {
                for ident in function.name.0.iter().filter_map(|part| part.as_ident()) {
                    self.add(ident);
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }
}

/// The constraint `operator` joins on, if it takes one.
fn join_constraint(operator: &JoinOperator) -> Option<&JoinConstraint> {
    match operator {
        JoinOperator::Join(constraint)
        | JoinOperator::Inner(constraint)
        | JoinOperator::Left(constraint)
        | JoinOperator::LeftOuter(constraint)
        | JoinOperator::Right(constraint)
        | JoinOperator::RightOuter(constraint)
        | JoinOperator::FullOuter(constraint)
        | JoinOperator::CrossJoin(constraint)
        | JoinOperator::Semi(constraint)
        | JoinOperator::LeftSemi(constraint)
        | JoinOperator::RightSemi(constraint)
        | JoinOperator::Anti(constraint)
        | JoinOperator::LeftAnti(constraint)
        | JoinOperator::RightAnti(constraint)
        | JoinOperator::StraightJoin(constraint)
        | JoinOperator::AsOf { constraint, .. } => Some(constraint),
        JoinOperator::CrossApply
        | JoinOperator::OuterApply
        | JoinOperator::ArrayJoin
        | JoinOperator::LeftArrayJoin
        | JoinOperator::InnerArrayJoin => None,
    }
}

/// Whether `arguments` pass a function a table's whole row: a `t.*`, or a
/// `*` with options. A bare `*` (`COUNT(*)`) passes no column.
fn passes_whole_rows(arguments: &FunctionArguments) -> bool {
    let FunctionArguments::List(list) = arguments else {
        return false;
    };
    list.args.iter().any(|arg| {
        let (FunctionArg::Named { arg, .. }
        | FunctionArg::ExprNamed { arg, .. }
        | FunctionArg::Unnamed(arg)) = arg;
        matches!(
            arg,
            FunctionArgExpr::QualifiedWildcard(_) | FunctionArgExpr::WildcardWithOptions(_)
        )
    })
}

/// Whether `body` selects every column of a relation it names: a `*` or
/// `t.*`, or no column at all (`FROM t`), over a `FROM` that names a table
/// or a CTE (whose own columns are not followed), or `TABLE t`. A `*` over a
/// subquery selects the subquery's columns, which its own query names. A
/// body of a kind not listed here is taken to read every column.
fn reads_whole_rows(body: &SetExpr) -> bool {
    match body {
        SetExpr::Select(select) => {
            (select.projection.is_empty()
                || select.projection.iter().any(|item| {
                    matches!(
                        item,
                        SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(..)
                    )
                }))
                && select.from.iter().any(reads_a_table)
        }
        SetExpr::SetOperation { left, right, .. } => {
            reads_whole_rows(left) || reads_whole_rows(right)
        }
        SetExpr::Query(query) => reads_whole_rows(&query.body),
        SetExpr::Values(_) => false,
        _ => true,
    }
}

/// Whether `from` reads a table directly: a named relation that is not a
/// table function call, or a relation of a kind not listed here.
fn reads_a_table(from: &TableWithJoins) -> bool {
    once(&from.relation)
        .chain(from.joins.iter().map(|join| &join.relation))
        .any(|factor| match factor {
            TableFactor::Table { args, .. } => args.is_none(),
            TableFactor::Derived { .. } => false,
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => reads_a_table(table_with_joins),
            _ => true,
        })
}

/// Whether `statement` is a `DESCRIBE`, which lists a table's columns and
/// their types.
///
/// The scan reads a string column without a full-text index as a string
/// view, and query results convert it back. A statement that lists columns
/// would show that internal type instead of the one the table declares, so
/// its tables are registered with their declared types. It reads no rows, so
/// the faster comparisons the views buy are not needed.
fn describes_table(statement: &DFStatement) -> bool {
    matches!(
        statement,
        DFStatement::Statement(statement)
            if matches!(statement.as_ref(), SqlStatement::ExplainTable { .. })
    )
}

/// Schema name DataFusion exposes its introspection views under.
const INFORMATION_SCHEMA: &str = "information_schema";

/// The rows a statement's plan gives each partition: below this many per
/// partition, splitting a scan further costs more in repartitioning and
/// per-partition operators than the rows it spreads. The value was measured;
/// see `benches/README.md`.
const ROWS_PER_PARTITION: u64 = 131_072;

/// Plans `plan` on the partitions its table's rows call for (see
/// [`partitions_for_rows`]). A statement keeps the session's count when its
/// work is not in proportion to one table's rows (see
/// [`work_follows_rows`]), or it scans enough bytes for DataFusion to split
/// them.
fn fit_partitions(ctx: &SessionContext, plan: &LogicalPlan, size: TableSize) {
    if size.scan_bytes >= REPARTITION_FILE_MIN_BYTES as u64 || !work_follows_rows(plan) {
        return;
    }
    let state = ctx.state_ref();
    let mut session = state.write();
    let partitions = partitions_for_rows(size.rows, session.config().target_partitions());
    session
        .config_mut()
        .options_mut()
        .execution
        .target_partitions = partitions;
}

/// Whether `plan` works on every row of one scan of one table: no join, no
/// rows the statement makes itself, and no `MIN` or `MAX` over the whole
/// table. DataFusion hands a scan the best value so far, which skips row
/// groups, only when it splits that aggregate across partitions.
fn work_follows_rows(plan: &LogicalPlan) -> bool {
    let mut scans = 0;
    let walked = plan.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::TableScan(_) => scans += 1,
            LogicalPlan::Join(_)
            | LogicalPlan::Unnest(_)
            | LogicalPlan::Values(_)
            | LogicalPlan::RecursiveQuery(_)
            | LogicalPlan::Extension(_) => return Ok(TreeNodeRecursion::Stop),
            LogicalPlan::Aggregate(aggregate)
                if aggregate.group_expr.is_empty()
                    && aggregate.aggr_expr.iter().any(is_min_or_max) =>
            {
                return Ok(TreeNodeRecursion::Stop);
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    });
    scans == 1 && walked.is_ok_and(|end| end != TreeNodeRecursion::Stop)
}

/// Whether `expr` is a `MIN` or `MAX` call, aliased or not.
fn is_min_or_max(expr: &Expr) -> bool {
    match expr {
        Expr::Alias(alias) => is_min_or_max(&alias.expr),
        Expr::AggregateFunction(call) => matches!(call.func.name(), "min" | "max"),
        _ => false,
    }
}

/// The partitions a statement whose table holds `rows` rows is planned on:
/// one per [`ROWS_PER_PARTITION`] rows, at least one, and never more than
/// the session's `configured` count.
fn partitions_for_rows(rows: u64, configured: usize) -> usize {
    let wanted = usize::try_from(rows.div_ceil(ROWS_PER_PARTITION)).unwrap_or(usize::MAX);
    wanted.clamp(1, configured.max(1))
}

/// The relations `statement` only ever calls as table functions: named with
/// arguments (`FROM bm25_search('t', ...)`) and nowhere without them. A name
/// it also reads bare is left out, so a catalog table that shares a function's
/// name still resolves. Names compare as the planner resolves them, normalized
/// when `normalize` is.
fn table_function_calls(statement: &DFStatement, normalize: bool) -> HashSet<TableReference> {
    /// Each relation a statement names, split by whether it is called.
    #[derive(Default)]
    struct Relations {
        called: HashSet<TableReference>,
        bare: HashSet<TableReference>,
        normalize: bool,
    }
    impl Visitor for Relations {
        type Break = ();
        fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
            if let TableFactor::Table { name, args, .. } = factor
                && let Ok(reference) = object_name_to_table_reference(name.clone(), self.normalize)
            {
                match args {
                    Some(_) => self.called.insert(reference),
                    None => self.bare.insert(reference),
                };
            }
            ControlFlow::Continue(())
        }
    }
    let mut relations = Relations {
        normalize,
        ..Relations::default()
    };
    match statement {
        DFStatement::Statement(statement) => {
            let _ = statement.visit(&mut relations);
        }
        DFStatement::Explain(explain) => {
            return table_function_calls(&explain.statement, normalize);
        }
        _ => {}
    }
    let Relations { called, bare, .. } = relations;
    called.difference(&bare).cloned().collect()
}

/// Whether any resolved relation lives in `information_schema`: a direct
/// `SELECT ... FROM information_schema.columns` names one, so the query is
/// introspecting the catalog and wants every table registered.
fn references_information_schema(refs: &[TableReference]) -> bool {
    refs.iter().any(|r| r.schema() == Some(INFORMATION_SCHEMA))
}

/// Whether `statement` is a `SHOW` form (or an `EXPLAIN` of one), which
/// introspects the catalog as `information_schema` does: it wants every
/// table registered. Its table references don't say so, since the planner
/// answers it from the catalog without naming the views.
fn shows_catalog(statement: &DFStatement) -> bool {
    match statement {
        DFStatement::Statement(statement) => matches!(
            statement.as_ref(),
            SqlStatement::ShowFunctions { .. }
                | SqlStatement::ShowVariable { .. }
                | SqlStatement::ShowStatus { .. }
                | SqlStatement::ShowVariables { .. }
                | SqlStatement::ShowCreate { .. }
                | SqlStatement::ShowColumns { .. }
                | SqlStatement::ShowTables { .. }
                | SqlStatement::ShowCollation { .. }
        ),
        DFStatement::Explain(explain) => shows_catalog(&explain.statement),
        _ => false,
    }
}

/// Whether running `statement` reads table data: a query does, and so does
/// `EXPLAIN ANALYZE`, which runs the query it explains. `DESCRIBE`, a plain
/// `EXPLAIN` and every `SHOW` form only describe tables.
fn reads_table_data(statement: &DFStatement) -> bool {
    match statement {
        DFStatement::Statement(statement) => match statement.as_ref() {
            SqlStatement::Query(_) => true,
            SqlStatement::Explain {
                analyze, statement, ..
            } => *analyze && matches!(statement.as_ref(), SqlStatement::Query(_)),
            _ => false,
        },
        DFStatement::Explain(explain) => {
            explain.options.analyze && reads_table_data(&explain.statement)
        }
        _ => false,
    }
}

fn connective_cap_error(surface: &str) -> InfinoError {
    InfinoError::Query(format!(
        "{surface} has more than {MAX_PREDICATE_CONNECTIVES} AND/OR connectives; rewrite long value lists as IN (...)"
    ))
}

/// Refuse SQL with more than [`MAX_PREDICATE_CONNECTIVES`] `AND` / `OR` tokens, before planning.
/// Cheapest stage that can decide wins:
///
/// - shorter than the cap could occupy: pass, no scan,
/// - substring bound under the cap: pass, one byte scan, no lexing,
/// - exact token count decides: a keyword inside a string literal does not count, `BETWEEN`'s
///   `AND` does (refuses sooner, never admits more).
///
/// Text that fails to tokenize passes; the parser reports it right after.
fn ensure_sql_within_connective_cap(sql: &str) -> Result<(), InfinoError> {
    if sql.len() < MIN_BYTES_PER_CONNECTIVE * MAX_PREDICATE_CONNECTIVES {
        return Ok(());
    }

    if connective_upper_bound(sql) <= MAX_PREDICATE_CONNECTIVES {
        return Ok(());
    }

    if connective_count(sql).is_some_and(|count| count > MAX_PREDICATE_CONNECTIVES) {
        return Err(connective_cap_error("query").with_context("query_sql", None));
    }

    Ok(())
}

/// Exact `AND` / `OR` keyword count over the token stream; `None` when the text does not tokenize.
fn connective_count(sql: &str) -> Option<usize> {
    let tokens = SqlTokenizer::new(&GenericDialect {}, sql).tokenize().ok()?;
    Some(
        tokens
            .iter()
            .filter(|token| {
                matches!(token, Token::Word(word) if matches!(word.keyword, Keyword::AND | Keyword::OR))
            })
            .count(),
    )
}

/// Mutation-predicate side of [`ensure_sql_within_connective_cap`]: count `AND` / `OR` nodes in
/// a built `Expr`. The stack-protected `TreeNode` walk is safe on the input it refuses; stops at
/// the first node past the cap.
pub(crate) fn ensure_expr_within_connective_cap(predicate: &Expr) -> Result<(), InfinoError> {
    let mut connectives = 0usize;
    predicate
        .apply(|expr| {
            if let Expr::BinaryExpr(BinaryExpr {
                op: Operator::And | Operator::Or,
                ..
            }) = expr
            {
                connectives += 1;
            }

            Ok(if connectives > MAX_PREDICATE_CONNECTIVES {
                TreeNodeRecursion::Stop
            } else {
                TreeNodeRecursion::Continue
            })
        })
        .expect("invariant: the counting visitor never errors");

    if connectives > MAX_PREDICATE_CONNECTIVES {
        return Err(connective_cap_error("predicate"));
    }

    Ok(())
}

/// Build `SupertableOptions` from a schema + lowered configs, attaching
/// `storage` when present (absent → in-memory table).
///
/// `cfg` is the layered configuration (embedded defaults, `/etc/infino`,
/// the user config, `./infino.yaml`): its table settings (thread pools,
/// commit threshold, superfile split, CRC policy, id column, vector drain)
/// are applied here so a table reached through the catalog honours them
/// like one built from `SupertableOptions` directly. The config's
/// `storage` section is not: the connection chose this table's backend,
/// and a `memory://` table must stay storage-less whatever the host's
/// config says. The connection budget is set last so no step resets it.
fn build_options(
    schema: SchemaRef,
    fts: Vec<FtsConfig>,
    vectors: Vec<VectorConfig>,
    storage: Option<Arc<dyn StorageProvider>>,
    connection_memory_budget: Arc<ConnectionMemoryBudget>,
    cfg: &Config,
) -> Result<SupertableOptions, InfinoError> {
    let mut opts = SupertableOptions::new(schema, fts, vectors)?.apply_table_config(cfg)?;
    if let Some(s) = storage {
        opts = opts.with_storage(s);
    }
    // Set last so no builder step can reset the shared connection budget.
    opts.connection_memory_budget = connection_memory_budget;
    Ok(opts)
}

/// Construct the storage provider for `backend` (None for `memory://`).
/// Every durable provider records into the connection's `usage_meter`.
/// The [`KeptCatalog`] of the catalog root that `backend` and `options` name,
/// shared with every live connection to that root in this process. A
/// connection opened afresh to a root another connection here already reads
/// then reads the catalog with a conditional request instead of transferring
/// and parsing the whole object. Held weakly here, so it lives as long as a
/// connection to its root does.
fn kept_catalog(backend: &Backend, options: &ConnectOptions) -> Arc<KeptCatalog> {
    static KEPT: LazyLock<Mutex<HashMap<String, Weak<KeptCatalog>>>> =
        LazyLock::new(Mutex::default);
    // The storage options choose the account and endpoint behind a bucket or
    // container name, so two roots with one name never share.
    let settings: BTreeMap<_, _> = options.storage_options.iter().collect();
    let root = format!("{backend:?} {settings:?}");
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(catalog) = kept.get(&root).and_then(Weak::upgrade) {
        return catalog;
    }
    kept.retain(|_, catalog| catalog.strong_count() > 0);
    let catalog = Arc::new(KeptCatalog::default());
    kept.insert(root, Arc::downgrade(&catalog));
    catalog
}

fn backend_to_provider(
    backend: &Backend,
    options: &ConnectOptions,
    usage_meter: Arc<UsageMeter>,
    gcs_credential: Option<&Arc<SwappableGcpCredential>>,
) -> Result<Option<Arc<dyn StorageProvider>>, InfinoError> {
    let provider: Option<Arc<dyn StorageProvider>> = match backend {
        Backend::Memory => None,
        Backend::LocalFs { root } => Some(Arc::new(LocalFsStorageProvider::new_with_meter(
            root.clone(),
            usage_meter,
        )?)),
        Backend::S3 { bucket, prefix } => Some(Arc::new(
            S3StorageProvider::new_with_prefix(bucket, prefix, &options.storage_options)?
                .with_usage_meter(usage_meter),
        )),
        Backend::Azure { container, prefix } => Some(Arc::new(
            AzureStorageProvider::new_with_prefix(container, prefix, &options.storage_options)?
                .with_usage_meter(usage_meter),
        )),
        Backend::Gcs { bucket, prefix } => Some(Arc::new(
            GcsStorageProvider::new_with_shared_credential(
                bucket,
                prefix,
                &options.storage_options,
                gcs_credential.cloned(),
            )?
            .with_usage_meter(usage_meter),
        )),
        // A remote (hosted) connection forwards operations over the wire and
        // never opens a local storage provider; `connect_with` routes it away
        // before reaching here.
        Backend::Remote { .. } => {
            return Err(InfinoError::Backend(
                "remote backend has no storage provider".to_string(),
            ));
        }
    };
    // Tests slow or count reads by wrapping what the connection builds.
    #[cfg(any(test, feature = "test-helpers"))]
    let provider = match &options.storage_wrapper {
        Some(wrap) => provider.map(|provider| (wrap.0)(provider)),
        None => provider,
    };
    Ok(provider)
}

/// Build a per-table disk cache from the connection's options, or `None`
/// when no cache directory is configured. Rooted at `<cache_dir>/<name>`
/// so tables don't share cache files; the byte budget applies per table.
///
/// Budget semantics: an explicit `cache_budget_bytes` is respected
/// verbatim. With no explicit budget the cache may fill
/// [`DEFAULT_CACHE_DISK_SHARE_PERCENT`] of the disk holding the cache
/// directory, so a table that fits the disk is cached whole and one that
/// does not is held to the disk (see [`default_cache_budget`]). Either way
/// the engine warns once if the table's footprint outgrows the budget.
fn build_disk_cache(
    options: &ConnectOptions,
    memory_budget: &Arc<ConnectionMemoryBudget>,
    storage: &Arc<dyn StorageProvider>,
    name: &str,
    location: &str,
) -> Result<Option<(Arc<DiskCacheStore>, Arc<MetadataDiskCache>)>, InfinoError> {
    let Some(cache_root) = options.cache_dir.as_ref() else {
        return Ok(None);
    };
    let table_root = cache_root.join(name);
    claim_table_cache(&table_root, location)?;
    let cfg = DiskCacheConfig {
        cache_root: table_root.clone(),
        disk_budget_bytes: options
            .cache_budget_bytes
            .unwrap_or_else(|| default_cache_budget(&table_root)),
        cold_fetch_mode: options.cold_fetch_mode.to_internal(),
        fill_memory_budget: Some(Arc::clone(memory_budget)),
        ..Default::default()
    };
    let cache = DiskCacheStore::new_unpinned(Arc::clone(storage), cfg).map_err(|e| {
        if let DiskCacheError::Config(msg) = e {
            InfinoError::Config(msg)
        } else {
            InfinoError::Io(e.to_string())
        }
    })?;
    let manifest_cache = MetadataDiskCache::new(
        table_root.join(MANIFEST_CACHE_SUBDIR),
        MANIFEST_CACHE_BUDGET_BYTES,
        Some(Arc::clone(&cache)),
    )
    .map_err(|e| InfinoError::Io(e.to_string()))?;
    Ok(Some((cache, manifest_cache)))
}

/// The budget of a disk cache at `cache_root` whose connection set none:
/// [`DEFAULT_CACHE_DISK_SHARE_PERCENT`] of the total size of the disk
/// holding it, or the fixed default of [`DiskCacheConfig`] when the disk's
/// size cannot be read.
fn default_cache_budget(cache_root: &Path) -> u64 {
    match disk_space(cache_root) {
        Some((_, total)) if total > 0 => total / 100 * DEFAULT_CACHE_DISK_SHARE_PERCENT,
        _ => {
            let fallback = DiskCacheConfig::default().disk_budget_bytes;
            warn!(
                cache_root = %cache_root.display(),
                budget_bytes = fallback,
                "could not read the size of the disk holding the cache directory; \
                 using the fixed default disk cache budget"
            );
            fallback
        }
    }
}

/// Make `table_root` the disk cache of the table generation stored at
/// `location`. A directory holding another generation's bytes - the table was
/// dropped and re-created under the same name, by this process or another -
/// or bytes of no recorded generation (a cache written before the record
/// existed) is emptied first: those bytes are keyed by locations nothing will
/// read again, and the cache would otherwise count them against its budget
/// and keep them on disk until eviction. Then `location` is recorded.
fn claim_table_cache(table_root: &Path, location: &str) -> Result<(), InfinoError> {
    let record = table_root.join(TABLE_CACHE_LOCATION_FILE);
    let io = |e: IoError| InfinoError::Io(format!("disk cache {}: {e}", table_root.display()));
    match fs::read_to_string(&record) {
        Ok(held) if held == location => return Ok(()),
        Ok(_) => remove_table_cache(table_root),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let holds_files = fs::read_dir(table_root)
                .map(|mut entries| entries.next().is_some())
                .unwrap_or(false);
            if holds_files {
                remove_table_cache(table_root);
            }
        }
        Err(e) => return Err(io(e)),
    }
    fs::create_dir_all(table_root).map_err(io)?;
    fs::write(&record, location).map_err(io)
}

/// Remove a table's disk-cache directory, if there is one. A failure is
/// logged, not returned: the bytes are a cache, and the next claim of the
/// directory ([`claim_table_cache`]) clears what this left.
fn remove_table_cache(table_root: &Path) {
    match fs::remove_dir_all(table_root) {
        Ok(()) => info!(dir = %table_root.display(), "removed a table's disk cache"),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => {
            warn!(dir = %table_root.display(), error = %e, "could not remove a table's disk cache")
        }
    }
}

/// A table opened for one statement, with the reader of its rows.
type StatementTable = (SupertableHandle, SupertableReader);

/// A table as the catalog records it, resolved by [`Connection::resolve_table`]
/// before any of its manifest is read.
struct ResolvedTable {
    /// The table's options, without a disk cache: an open attaches one, a
    /// describe never claims one.
    options: SupertableOptions,
    /// The table's own subtree of the catalog's storage.
    storage: Arc<dyn StorageProvider>,
    /// That subtree's location relative to the catalog root, which keys the
    /// disk cache's generation.
    location: String,
}

/// The cached handle for `name`, or `None` (after evicting it) if its table was
/// dropped and purged elsewhere: `handles` is per-process, so such a drop never
/// reaches it. The `Ref` is dropped before `remove`, which would else deadlock.
fn live_handle(
    handles: &DashMap<String, SupertableHandle>,
    name: &str,
) -> Option<SupertableHandle> {
    let entry = handles.get(name)?;
    if !entry.pointer_vanished() {
        return Some(entry.clone());
    }
    drop(entry);
    handles.remove(name);
    None
}

/// `handle` for a caller that does (`statistics`) or does not need the per-column statistics,
/// reading them into it first when it was opened without them.
fn ensure_statistics(
    handle: SupertableHandle,
    statistics: bool,
    name: &str,
) -> Result<SupertableHandle, InfinoError> {
    if statistics {
        handle
            .load_statistics()
            .map_err(|e| InfinoError::from(e).with_context("open_table", Some(name)))?;
    }
    Ok(handle)
}

/// Whether `statement` can use the per-column statistics: "no" only for a plain read of one table
/// (no filter, grouping, ordering, join or subquery, no aggregate but a row count), "yes" if unsure.
fn uses_statistics(statement: &DFStatement) -> bool {
    let DFStatement::Statement(statement) = statement else {
        return true;
    };
    // A subquery anywhere, a `LIMIT` one included, reads a table of its own.
    let nested = visit_expressions(statement.as_ref(), |expr| match expr {
        SqlExpr::Subquery(_) | SqlExpr::InSubquery { .. } | SqlExpr::Exists { .. } => {
            ControlFlow::Break(())
        }
        _ => ControlFlow::Continue(()),
    });
    if nested.is_break() {
        return true;
    }
    let SqlStatement::Query(query) = statement.as_ref() else {
        return true;
    };
    if query.with.is_some()
        || query.order_by.is_some()
        || query.fetch.is_some()
        || !query.pipe_operators.is_empty()
    {
        return true;
    }
    let SetExpr::Select(select) = query.body.as_ref() else {
        return true;
    };
    let [from] = select.from.as_slice() else {
        return true;
    };
    let one_table =
        from.joins.is_empty() && matches!(&from.relation, TableFactor::Table { args: None, .. });
    let plain = select.selection.is_none()
        && select.prewhere.is_none()
        && select.having.is_none()
        && select.qualify.is_none()
        && select.distinct.is_none()
        && select.top.is_none()
        && select.into.is_none()
        && select.sort_by.is_empty()
        && select.lateral_views.is_empty()
        && select.connect_by.is_empty()
        && matches!(&select.group_by, GroupByExpr::Expressions(by, _) if by.is_empty());
    !(one_table && plain && select.projection.iter().all(plain_item))
}

/// Whether a select item reads no statistics: a column, a wildcard, or one of [`ROW_COUNTS`].
fn plain_item(item: &SelectItem) -> bool {
    let expr = match item {
        // `REPLACE` holds expressions, which may hold a subquery.
        SelectItem::Wildcard(options) | SelectItem::QualifiedWildcard(_, options) => {
            return options.opt_replace.is_none();
        }
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => expr,
        _ => return false,
    };
    match expr {
        SqlExpr::Identifier(_) | SqlExpr::CompoundIdentifier(_) => true,
        SqlExpr::Function(_) => {
            ROW_COUNTS.contains(&expr.to_string().to_ascii_uppercase().as_str())
        }
        _ => false,
    }
}

/// The per-name single-flight gate, created on first use. Returned as an owned
/// `Arc` (not a `DashMap` reference) so the caller locks it *after* the map
/// access returns, never holding a shard across the build's blocking I/O.
fn single_flight_gate(building: &DashMap<String, Arc<Mutex<()>>>, name: &str) -> Arc<Mutex<()>> {
    building
        .entry(name.to_string())
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

/// Grab the build gate. If it's poisoned, ignore that and use it anyway.
///
/// Why ignoring poison is safe: a lock gets poisoned when a thread crashes
/// while holding it, warning "the data might be half-written." But the only
/// shared write under this gate is `handles.insert`, on the last line, after
/// the build has fully succeeded. A crash happens before that, so nothing is
/// half-written and there's nothing to protect.
///
/// What this fixes: the old code crashed on poison instead. The gate is kept
/// forever (one per table name), so once poisoned, every later open of that
/// table crashed on it, restarted, and crashed again: a permanent crash loop.
///
/// Keep the write last: if you add a shared-state write in the middle of the
/// gated section, a crash could leave it half-done and ignoring poison would no
/// longer be safe.
fn lock_gate(gate: &Mutex<()>) -> MutexGuard<'_, ()> {
    gate.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Table names are flat, case-sensitive `[A-Za-z0-9_-]+` identifiers
/// that may not start with `_` — they are SQL identifiers and
/// object-store path segments, and the `_`-prefixed namespace is
/// reserved for catalog/table internals (`_catalog/`, `_supertable/`).
fn validate_name(name: &str) -> Result<(), InfinoError> {
    let ok = !name.is_empty()
        && !name.starts_with('_')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if ok {
        Ok(())
    } else {
        Err(InfinoError::Backend(format!(
            "invalid table name {name:?}: use non-empty [A-Za-z0-9_-], not starting with '_'"
        )))
    }
}

/// Reject a schema that the engine can build but can never query. Arrow
/// permits a `Schema` with duplicate field names, yet any query against a
/// table built from one fails on the ambiguous column. Catching it here turns
/// a table that would otherwise error on every read into a create-time
/// rejection.
/// The seed `create_table` takes for `patch`: every listed column with its
/// type (a new table's columns all need one), and the indexes they declare.
/// Fields marked `dropped` are left out.
fn seed_from_patch(patch: &SchemaPatch) -> Result<(SchemaRef, IndexSpec), InfinoError> {
    let mut fields = Vec::with_capacity(patch.fields.len());
    let mut indexes = IndexSpec::new();
    for field in patch.fields.iter().filter(|f| !f.dropped) {
        let data_type = field.data_type.clone().ok_or_else(|| {
            InfinoError::Schema(SchemaError::TypeRequired {
                column: field.name.clone(),
            })
        })?;
        match &field.index {
            Some(ColumnIndex::Fts {
                analyzer,
                stopwords,
                stemmer,
                positions,
                stored,
                bm25,
            }) => {
                indexes = indexes.fts(
                    FtsField::new(field.name.clone())
                        .analyzer(analyzer.as_str())
                        .stopwords(*stopwords)
                        .stemmer(*stemmer)
                        .positions(*positions)
                        .stored(*stored)
                        .bm25(bm25.k1, bm25.b),
                );
            }
            Some(ColumnIndex::Vector {
                metric,
                rot_seed,
                rerank_codec,
            }) => {
                let DataType::FixedSizeList(_, dim) = &data_type else {
                    return Err(InfinoError::Schema(SchemaError::InvalidIndex {
                        column: field.name.clone(),
                        reason: "a vector index needs a vector column".to_owned(),
                    }));
                };
                // Carry what the document recorded. Taking the defaults
                // instead would accept a patch naming a seed or a codec and
                // silently build the table with different ones, so cloning a
                // table's schema onto a new one would not reproduce it.
                indexes = indexes.vector_as_recorded(
                    field.name.clone(),
                    *dim as usize,
                    *metric,
                    *rot_seed,
                    *rerank_codec,
                );
            }
            Some(ColumnIndex::Range) => {
                indexes = indexes.range(field.name.clone());
            }
            None => {}
        }
        fields.push(Field::new(
            &field.name,
            data_type,
            field.nullable.unwrap_or(true),
        ));
    }
    Ok((Arc::new(Schema::new(fields)), indexes))
}

fn validate_schema(schema: &SchemaRef) -> Result<(), InfinoError> {
    let mut seen = HashSet::new();
    for field in schema.fields() {
        if !seen.insert(field.name().as_str()) {
            return Err(InfinoError::Schema(SchemaError::DuplicateColumn {
                name: field.name().clone(),
            }));
        }
    }
    Ok(())
}

/// The catalog a storage-backed connection keeps under `root`, as one read
/// of it finds it: a conditional read against the body `catalog` keeps for
/// every connection to the root, so an unchanged catalog is neither
/// transferred nor parsed again.
fn read_catalog_body(
    root: &Arc<dyn StorageProvider>,
    catalog: &KeptCatalog,
) -> Result<Arc<CatalogBody>, InfinoError> {
    bridge_on_runtime(
        read_catalog_kept(root.as_ref(), catalog),
        &shared_io_runtime(),
    )
    .map(|(body, _etag)| body)
}

/// A unique-per-creation physical subtree for a table. The catalog name
/// is the stable identity; this is only the storage location, made
/// unique so a `drop_table` (logical by default — without `purge` it
/// leaves the bytes in place)
/// followed by a re-create of the same name lands on a fresh subtree
/// rather than re-opening the dropped table's committed data. Stays a
/// single path segment (same depth as the old `<root>/<name>`).
fn unique_location(name: &str) -> String {
    /// Process-local tiebreaker so two creations within the same
    /// nanosecond tick still get distinct locations.
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{name}-{nanos:x}-{seq:x}")
}

/// The metric's lowercased name (`"cosine"` / `"l2sq"` / `"negdot"`),
/// matching the manifest's encoding. An explicit map — not the `Debug`
/// repr — so the on-disk catalog encoding can't drift if `Metric`'s
/// `Debug` ever changes.
fn metric_to_str(m: Metric) -> &'static str {
    match m {
        Metric::Cosine => "cosine",
        Metric::L2Sq => "l2sq",
        Metric::NegDot => "negdot",
    }
}

/// Inverse of [`metric_to_str`].
fn metric_from_str(s: &str) -> Result<Metric, InfinoError> {
    match s {
        "cosine" => Ok(Metric::Cosine),
        "l2sq" => Ok(Metric::L2Sq),
        "negdot" => Ok(Metric::NegDot),
        other => Err(InfinoError::Backend(format!(
            "unknown vector metric {other:?}"
        ))),
    }
}

/// Seconds since the Unix epoch (0 if the clock is before the epoch).
fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    mod keep_metadata;
    mod scan_downloads;

    use std::{
        collections::{BTreeMap, BTreeSet, HashSet},
        fs,
        ops::Range,
        path::{Path, PathBuf},
        slice,
        sync::{Arc, Mutex, MutexGuard, PoisonError, Weak, mpsc},
        thread,
        time::{Duration, Instant},
    };

    use arrow::{
        compute::cast,
        util::{display::array_value_to_string, pretty::pretty_format_batches},
    };
    use arrow_array::{
        Array, ArrayRef, BooleanArray, Decimal128Array, FixedSizeListArray, Float32Array,
        Float64Array, Int64Array, LargeStringArray, RecordBatchIterator, StringArray,
        StringViewArray, TimestampNanosecondArray,
        builder::{ListBuilder, StringBuilder},
        cast::AsArray,
        types::{Decimal128Type, Float32Type, Int64Type},
    };
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use chrono::{Duration as ChronoDuration, Utc};
    use datafusion::{
        error::DataFusionError,
        prelude::{SessionContext, col, lit},
    };
    use figment::{
        Figment,
        providers::{Format, Yaml},
    };
    use futures::executor::block_on;
    use proptest::prelude::*;
    use serde_json::{Map, Value, json};
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::{
        Analyzer, Bm25FieldsOptions, Bm25SearchOptions, BoolMode, CompactionSettings, Consistency,
        FieldClause, FieldPatch, Metric, OptimizeOptions, ReindexOptions, SchemaPatch, Stemmer,
        Stopwords,
        memory::stop::{current as current_stop, stopping},
        runtime_metrics::{io::UriClass, op_stats::with_op_stats},
        superfile::{
            builder::{FLAGS_COLUMN, PASS_FIELDS},
            fts::{fuzzy_term::MAX_EXPANSIONS, tokenize::MAX_TOKEN_CHARS},
        },
        supertable::{
            manifest::{
                ScalarStatsAgg,
                commit::{MANIFEST_PARTS_DIR, POINTER_PATH},
                list::VALUE_TABLES_BUDGET_BYTES,
                rollups::MANIFEST_ROLLUPS_DIR,
                summaries::MANIFEST_SUMMARIES_DIR,
            },
            options::default_id_column,
            query::{
                covered_agg::TERM_COUNTS_TABLE,
                provider::{TABLE_NAME, derive_stops},
                sql::{
                    STATEMENT_PLAN_MAX_BYTES, sql_session_context, statement_bytes,
                    value_count_schema,
                },
                value_count_carry::MAX_TABLE_VALUE_COUNTS,
            },
            schema::FieldId,
            wal::{
                WalStore,
                lease::DEFAULT_LEASE_DURATION,
                recovery_sweep_tests::seed_intent_delete_wal,
                state_doc::{Lease, SupertableHandleId, WalState, WalStateDoc},
            },
        },
        test_helpers::{
            build_title_batch,
            fault_storage::{FaultOp, FaultStorage},
            schema_id_title,
            slow_storage::SlowStorage,
            xorshift,
        },
    };

    const TOP_K: usize = 10;

    /// Register the catalog table `name` into `ctx` as a query that reads it
    /// does: with statistics, and planning against the scan's string views.
    fn register_table(conn: &Connection, ctx: &SessionContext, name: &str) {
        let (_, reader) = conn
            .open_for_statement(name, true)
            .expect("open")
            .expect("a catalog table");
        reader
            .register_into(ctx, name, false, None)
            .expect("register");
    }

    /// Total rows across the materialized search batches.
    fn n_rows(batches: &[RecordBatch]) -> usize {
        batches.iter().map(|b| b.num_rows()).sum()
    }

    /// `create_database` is a no-op success on a local backend (the catalog
    /// root is the database), so the same "provision then create a table" setup
    /// code that a hosted target needs runs unchanged against a durable local
    /// one — it doesn't error, and a table created afterward is queryable.
    #[test]
    fn local_create_database_is_a_noop_then_table_works() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");

        conn.create_database()
            .expect("create_database is a no-op success for a local backend");
        // Idempotent: a second call is still fine.
        conn.create_database().expect("second create_database");

        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table after create_database")
            .append(&build_title_batch(&["fox"]), None)
            .expect("append");
        assert_eq!(count_rows(&conn, "docs"), 1);
    }

    /// A durable (Storage-backed) connection over a fresh temp dir. The
    /// returned `TempDir` must stay in scope: dropping it deletes the catalog.
    fn storage_conn() -> (Connection, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        (conn, dir)
    }

    /// Borrow the Storage backend's `building` (build gates) and `handles`
    /// (warm memo) maps, or fail loudly if the connection is not durable.
    fn storage_maps(
        conn: &Connection,
    ) -> (
        &DashMap<String, Arc<Mutex<()>>>,
        &DashMap<String, SupertableHandle>,
    ) {
        match &conn.inner.store {
            CatalogStore::Storage {
                building, handles, ..
            } => (building, handles),
            _ => panic!("expected a Storage-backed catalog"),
        }
    }

    /// Poison a name's build gate exactly the way a panicking cold-path build
    /// does: lock the gate on another thread and panic while the guard is held,
    /// which drops the guard mid-unwind and marks the `Mutex` poisoned.
    fn poison_gate(building: &DashMap<String, Arc<Mutex<()>>>, name: &str) {
        let gate = single_flight_gate(building, name);
        let joined = thread::spawn(move || {
            let _guard = gate.lock().expect("lock gate to poison it");
            panic!("simulated build panic under the gate (e.g. rayon EAGAIN)");
        })
        .join();
        assert!(joined.is_err(), "the poisoning thread must have panicked");
        assert!(
            single_flight_gate(building, name).is_poisoned(),
            "the gate must be poisoned after a held-guard panic",
        );
    }

    /// Run `f`, returning `Err(())` if it panicked. The panic hook is silenced
    /// for the call so a caught panic does not spew to stderr; a real assertion
    /// failure elsewhere still prints normally.
    fn without_panic<T>(f: impl FnOnce() -> T) -> Result<T, ()> {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        std::panic::set_hook(prev);
        out.map_err(|_| ())
    }

    // ---- Regression: "catalog build gate poisoned" crash loop -------------
    //
    // A build that panics while holding a name's single-flight gate poisons
    // that gate's `Mutex`. In production the panic came from rayon's thread
    // pool failing to spawn OS threads (`EAGAIN` / "Resource temporarily
    // unavailable") during a cold-path build. The gate `Arc<Mutex<()>>` is
    // cached per name and never evicted, so a propagated `PoisonError` was
    // sticky: every later catalog op on that name re-locked the poisoned mutex
    // and panicked, turning one transient blip into a permanent crash loop.
    //
    // `lock_gate` recovers the poisoned guard instead of propagating it. Each
    // test below poisons a gate the way a panicking build would, then drives
    // one of the three ops that lock it (open / drop / create) and asserts the
    // op does not panic and still produces a correct result.

    /// Rows per superfile in the cacheless tests, and how many superfiles.
    const CACHELESS_ROWS: i64 = 2_000;
    const CACHELESS_SUPERFILES: i64 = 3;
    /// Payload bytes per row, incompressible, so a superfile is far larger
    /// than its footer and than its `n` column.
    const CACHELESS_PAYLOAD_BYTES: usize = 1_000;

    /// A storage-backed table `wide` of `CACHELESS_SUPERFILES` superfiles of
    /// incompressible rows under a connection with no cache dir, and the
    /// bytes its superfiles take on disk. The connection that wrote it is
    /// dropped: a test reopens the directory, so the in-memory tier is
    /// empty and every byte a query needs is fetched from storage.
    fn cacheless_wide_table() -> (tempfile::TempDir, u64) {
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("payload", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table("wide", Arc::clone(&schema), IndexSpec::new())
            .expect("create_table");
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        for file in 0..CACHELESS_SUPERFILES {
            let n: Vec<i64> = (0..CACHELESS_ROWS)
                .map(|i| file * CACHELESS_ROWS + i)
                .collect();
            let payload: Vec<String> = (0..CACHELESS_ROWS)
                .map(|_| {
                    (0..CACHELESS_PAYLOAD_BYTES)
                        .map(|_| {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            char::from(b'a' + (seed % 26) as u8)
                        })
                        .collect()
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(n)),
                    Arc::new(LargeStringArray::from(payload)),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let on_disk = walkdir_parquet_bytes(dir.path());
        assert!(on_disk > 0, "the table wrote superfiles");
        (dir, on_disk)
    }

    /// Reopen the directory `cacheless_wide_table` wrote.
    fn reopen(dir: &tempfile::TempDir) -> Connection {
        connect(dir.path().to_str().expect("utf8 path")).expect("reopen")
    }

    /// A connection with no disk cache opens superfiles by range. Measured on
    /// a reopened connection, whose in-memory tier is empty, with a question
    /// the manifest cannot answer from its statistics: a count under a
    /// residual predicate on `n` reads the one superfile the manifest keeps,
    /// and of it the footer and the `n` column, so it fetches less than that
    /// superfile holds. An open that fetched the object whole would fetch
    /// more.
    #[test]
    fn a_cacheless_query_fetches_less_than_the_superfile_it_reads() {
        let (dir, on_disk) = cacheless_wide_table();
        let conn = reopen(&dir);
        let before = conn.usage_snapshot();
        let last_file_from = (CACHELESS_SUPERFILES - 1) * CACHELESS_ROWS;
        let out = conn
            .query_sql(&format!(
                "SELECT COUNT(*) FROM wide WHERE n >= {last_file_from} AND n % 2 = 0"
            ))
            .expect("query");
        let count = out[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count")
            .value(0);
        assert_eq!(count, CACHELESS_ROWS / 2);
        let data = conn
            .usage_snapshot()
            .since(&before)
            .class_io(UriClass::UserData);
        let one_superfile = on_disk / CACHELESS_SUPERFILES as u64;
        assert!(
            data.get_bytes < one_superfile,
            "a query over the footer and one column of a {one_superfile}-byte superfile fetched {} bytes",
            data.get_bytes
        );
    }

    /// Bytes of every `.parquet` file under `root`.
    fn walkdir_parquet_bytes(root: &Path) -> u64 {
        let mut total = 0;
        if let Ok(entries) = fs::read_dir(root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    total += walkdir_parquet_bytes(&path);
                } else if path.extension().is_some_and(|e| e == "parquet") {
                    total += entry.metadata().map(|m| m.len()).unwrap_or(0);
                }
            }
        }
        total
    }

    #[test]
    fn poisoned_gate_does_not_wedge_open() {
        let (conn, _dir) = storage_conn();
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["fox"]), None)
            .expect("append");

        let (building, handles) = storage_maps(&conn);
        // Evict the warm handle so open takes the cold path and locks the gate,
        // exactly as a fresh worker does on first open.
        handles.remove("docs");
        poison_gate(building, "docs");

        let table = without_panic(|| conn.open_table("docs"))
            .expect("open_table must not panic on a poisoned gate (that was the crash loop)")
            .expect("open_table should rebuild after recovering the poisoned gate");
        assert_eq!(
            n_rows(
                &table
                    .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
                    .expect("bm25_search after recovery"),
            ),
            1,
            "the recovered table must still be queryable",
        );
    }

    #[test]
    fn poisoned_gate_does_not_wedge_drop() {
        let (conn, _dir) = storage_conn();
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table");

        let (building, _handles) = storage_maps(&conn);
        poison_gate(building, "docs");

        without_panic(|| conn.drop_table("docs", false))
            .expect("drop_table must not panic on a poisoned gate")
            .expect("drop_table should succeed after recovering the poisoned gate");
        assert!(
            conn.list_tables().expect("list").is_empty(),
            "the table must be unregistered after drop",
        );
    }

    #[test]
    fn poisoned_gate_does_not_wedge_create() {
        let (conn, _dir) = storage_conn();

        // Pre-poison the gate for a name that does not exist yet, then create
        // it: `create_table` commits the memo under this same gate.
        let (building, _handles) = storage_maps(&conn);
        poison_gate(building, "fresh");

        let table = without_panic(|| {
            conn.create_table("fresh", schema_id_title(), IndexSpec::new().fts("title"))
        })
        .expect("create_table must not panic on a poisoned gate")
        .expect("create_table should succeed after recovering the poisoned gate");
        table
            .append(&build_title_batch(&["fox"]), None)
            .expect("append to the created table");
        assert_eq!(count_rows(&conn, "fresh"), 1, "the created table is usable");
    }

    #[test]
    fn memory_create_open_search_drop() {
        let conn = connect("memory://").expect("connect");
        let table = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table");
        table
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");

        assert_eq!(conn.list_tables().expect("list"), vec!["docs".to_string()]);

        // Re-open by name and search.
        let reopened = conn.open_table("docs").expect("open_table");
        let hits = reopened
            .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search");
        assert_eq!(n_rows(&hits), 1, "expected one hit for 'fox'");

        conn.drop_table("docs", false).expect("drop_table");
        assert!(conn.list_tables().expect("list").is_empty());
        assert!(matches!(
            conn.open_table("docs"),
            Err(InfinoError::NotFound(_))
        ));
    }

    /// `standard` may be named explicitly; any other analyzer is refused
    /// at create, naming the column.
    #[test]
    fn create_table_accepts_only_the_standard_analyzer() {
        let conn = connect("memory://").expect("connect");
        conn.create_table(
            "pinned",
            schema_id_title(),
            IndexSpec::new().fts(FtsField::new("title").analyzer("standard")),
        )
        .expect("an explicit standard is accepted");

        let err = conn
            .create_table(
                "other",
                schema_id_title(),
                IndexSpec::new().fts(FtsField::new("title").analyzer("ascii_lower")),
            )
            .expect_err("a non-standard analyzer is refused");
        assert!(matches!(err, InfinoError::Config(_)), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("title") && msg.contains("ascii_lower"),
            "names the column and analyzer: {msg}"
        );
        assert!(
            !conn
                .list_tables()
                .expect("list")
                .contains(&"other".to_string()),
            "a refused create registers nothing"
        );
    }

    /// Stemming, end to end: one inflection finds the others because
    /// both sides of the search run through the same chain.
    #[test]
    fn stemming_folds_inflections_end_to_end() {
        let conn = connect("memory://").expect("connect");
        let stemmed = conn
            .create_table(
                "stemmed",
                schema_id_title(),
                IndexSpec::new().fts(FtsField::new("title").stemmer(Stemmer::English)),
            )
            .expect("create stemmed table");
        stemmed
            .append(
                &build_title_batch(&["running late", "she runs fast", "a walk"]),
                None,
            )
            .expect("append");

        // Every inflection reaches both documents holding one, whichever
        // one the query spells.
        for query in ["running", "runs", "run"] {
            let hits = stemmed
                .bm25_search("title", query, TOP_K, Bm25SearchOptions::new(), None)
                .expect("bm25_search");
            assert_eq!(
                n_rows(&hits),
                2,
                "{query:?} must reach both inflections on a stemmed column"
            );
        }

        // And the same corpus without the stemmer separates them, so the
        // declaration is what changed the answer.
        let plain = conn
            .create_table("plain", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create plain table");
        plain
            .append(
                &build_title_batch(&["running late", "she runs fast", "a walk"]),
                None,
            )
            .expect("append");
        let hits = plain
            .bm25_search("title", "run", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search");
        assert_eq!(
            n_rows(&hits),
            0,
            "an unstemmed column matches the word only"
        );
    }

    /// Stopword removal, end to end, including the consequence worth
    /// being explicit about: once a word is not indexed, no query can
    /// find it.
    #[test]
    fn stopwords_leave_the_index_and_the_query() {
        let conn = connect("memory://").expect("connect");
        let stopped = conn
            .create_table(
                "stopped",
                schema_id_title(),
                IndexSpec::new().fts(FtsField::new("title").stopwords(Stopwords::English)),
            )
            .expect("create stopped table");
        stopped
            .append(
                &build_title_batch(&["the fox and the hound", "a cat"]),
                None,
            )
            .expect("append");

        // The content words still search normally.
        let hits = stopped
            .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search");
        assert_eq!(n_rows(&hits), 1);

        // A stopword leaves the query too, so a query of nothing but
        // stopwords has no term left to match — not an error, no rows.
        let hits = stopped
            .bm25_search("title", "the and", TOP_K, Bm25SearchOptions::new(), None)
            .expect("a stopword-only query is not an error");
        assert_eq!(n_rows(&hits), 0, "nothing is left of the query to match");

        // And a query mixing the two searches only what survives, so the
        // stopword neither narrows nor widens the result.
        let hits = stopped
            .bm25_search("title", "the fox", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search");
        assert_eq!(n_rows(&hits), 1);
    }

    /// The hole a removed stopword leaves is what keeps a phrase honest:
    /// `"new york"` must not match `new the york`, and
    /// `"end of the world"` must still match the text it came from.
    #[test]
    fn stopword_holes_keep_phrase_spacing_end_to_end() {
        let conn = connect("memory://").expect("connect");
        let table = conn
            .create_table(
                "phrases",
                schema_id_title(),
                IndexSpec::new().fts(
                    FtsField::new("title")
                        .stopwords(Stopwords::English)
                        .positions(true),
                ),
            )
            .expect("create table");
        table
            .append(
                &build_title_batch(&[
                    "new york city",                // 0: the words are adjacent
                    "new the york city",            // 1: a removed word sits between them
                    "the end of the world is nigh", // 2
                    "end world",                    // 3: no gap where the phrase wants one
                ]),
                None,
            )
            .expect("append");

        let phrase = |q: &str| -> usize {
            n_rows(
                &table
                    .bm25_search("title", q, TOP_K, Bm25SearchOptions::new(), None)
                    .expect("phrase search"),
            )
        };

        // Adjacent in the text and adjacent in the phrase: a match. The
        // document with a removed word between them is *not* one — its
        // `york` sits one position further along, exactly where the hole
        // left it.
        assert_eq!(
            phrase("\"new york\""),
            1,
            "only the text whose words are really adjacent"
        );
        // The query's own removed words become the spacing it asks for:
        // `end` and `world` three positions apart, which is where the
        // same chain put them in document 2 — and not in document 3,
        // where they are adjacent.
        assert_eq!(
            phrase("\"end of the world\""),
            1,
            "the phrase asks for the spacing its own stopwords imply"
        );
        // Naming the surviving words as an adjacent phrase finds the
        // document where they *are* adjacent, and only that one.
        assert_eq!(phrase("\"end world\""), 1);
    }

    /// A column with filters survives a reopen: the catalog record
    /// carries the tokenizer and both filters, so query text is
    /// tokenized the same way after reopening as before, and the
    /// table's options-hash still verifies.
    #[test]
    fn a_chained_column_survives_reopen_on_storage() {
        let (conn, _dir) = storage_conn();
        {
            let table = conn
                .create_table(
                    "docs",
                    schema_id_title(),
                    IndexSpec::new().fts(
                        FtsField::new("title")
                            .stopwords(Stopwords::English)
                            .stemmer(Stemmer::English),
                    ),
                )
                .expect("create_table");
            table
                .append(&build_title_batch(&["the running studies"]), None)
                .expect("append");
        }
        // A fresh connection over the same root, so the spec is rebuilt
        // from the catalog rather than reused from memory.
        let uri = _dir.path().to_str().expect("utf8 path").to_string();
        let reopened = connect(&uri).expect("reconnect");
        let table = reopened.open_table("docs").expect("open_table");
        let hits = table
            .bm25_search(
                "title",
                "the studies",
                TOP_K,
                Bm25SearchOptions::new(),
                None,
            )
            .expect("bm25_search after reopen");
        assert_eq!(
            n_rows(&hits),
            1,
            "the reopened table still stems and still drops stopwords"
        );
    }

    /// Values a keyword column must keep apart: case, a trailing dot, a
    /// space and slashes, the empty string, and non-ASCII.
    const KEYWORD_VALUES: [&str; 6] = ["Foo", "foo", "foo.", "/a/b c", "", "Café ☕"];

    /// A table with `values` in column `kw`, indexed as `kw` declares, and
    /// in a `standard` column `body`. Written as two files, each holding
    /// every value and a null.
    fn analyzed_table(conn: &Connection, name: &str, kw: FtsField, values: &[&str]) -> Supertable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("kw", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, true),
        ]));
        let table = conn
            .create_table(
                name,
                Arc::clone(&schema),
                IndexSpec::new().fts(kw).fts("body"),
            )
            .expect("create table");
        let values: Vec<Option<&str>> = values.iter().copied().map(Some).chain([None]).collect();
        for _ in 0..2 {
            let column: ArrayRef = Arc::new(LargeStringArray::from(values.clone()));
            table
                .append(
                    &RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(&column), column])
                        .expect("batch"),
                    None,
                )
                .expect("append");
        }
        table
    }

    /// The `kw` values of `batches`, sorted; a null reads as `None`.
    fn kw_values(batches: &[RecordBatch]) -> Vec<Option<String>> {
        let mut out: Vec<Option<String>> = batches
            .iter()
            .flat_map(|b| {
                let kw = b
                    .column_by_name("kw")
                    .expect("kw projected")
                    .as_string::<i64>();
                (0..b.num_rows())
                    .map(|i| kw.is_valid(i).then(|| kw.value(i).to_string()))
                    .collect::<Vec<_>>()
            })
            .collect();
        out.sort();
        out
    }

    /// Every search path on a keyword column matches whole values only,
    /// while a `standard` column over the same text still matches words.
    fn assert_keyword_answers(conn: &Connection, name: &str) {
        let table = conn.open_table(name).expect("open");
        let kw = Some(&["kw"][..]);
        let both_files = |v: &str| vec![Some(v.to_string()); 2];
        for value in KEYWORD_VALUES {
            let hits = table
                .token_match("kw", value, BoolMode::Or, kw)
                .expect("token_match");
            assert_eq!(kw_values(&hits), both_files(value), "token_match {value:?}");
            let hits = table.exact_match("kw", value, kw).expect("exact_match");
            assert_eq!(kw_values(&hits), both_files(value), "exact_match {value:?}");
            let hits = table
                .bm25_search("kw", value, TOP_K, Bm25SearchOptions::new(), kw)
                .expect("bm25_search");
            assert_eq!(kw_values(&hits), both_files(value), "bm25_search {value:?}");
            let sql = format!("SELECT kw FROM {name} WHERE kw = '{value}'");
            let rows = conn.query_sql(&sql).expect("sql");
            assert_eq!(kw_values(&rows), both_files(value), "{sql}");
        }
        // Case and punctuation are part of the value.
        let hits = table
            .token_match("kw", "FOO", BoolMode::Or, kw)
            .expect("token_match");
        assert!(kw_values(&hits).is_empty(), "no value is FOO");
        let prefix = |p: &str| {
            let sql = format!("SELECT kw FROM bm25_search_prefix('{name}', 'kw', '{p}', 10)");
            kw_values(&conn.query_sql(&sql).expect("prefix"))
        };
        assert_eq!(prefix("Fo"), both_files("Foo"), "a prefix keeps its case");
        assert_eq!(prefix("foo").len(), 4, "foo and foo., in both files");

        // `standard` over the same text is unchanged: `foo` is a word of
        // three values.
        let hits = table
            .token_match("body", "foo", BoolMode::Or, Some(&["body"][..]))
            .expect("token_match body");
        assert_eq!(n_rows(&hits), 6, "Foo, foo and foo., in both files");
        // `text_match` is defined by `standard` tokens whatever the index,
        // so on a keyword column it still matches words.
        let rows = conn
            .query_sql(&format!(
                "SELECT kw FROM {name} WHERE text_match(kw, 'foo')"
            ))
            .expect("text_match");
        assert_eq!(n_rows(&rows), 6);
    }

    /// A keyword column indexes each value as one term, through reopen and
    /// compaction, and records its analyzer in the schema document.
    #[test]
    fn a_keyword_column_matches_whole_values_through_reopen_and_compaction() {
        let (conn, dir) = storage_conn();
        analyzed_table(
            &conn,
            "kws",
            FtsField::new("kw").analyzer("keyword"),
            &KEYWORD_VALUES,
        );
        assert_keyword_answers(&conn, "kws");

        let reopened = connect(dir.path().to_str().expect("utf8 path")).expect("reconnect");
        assert_keyword_answers(&reopened, "kws");
        let schema = reopened.schema("kws").expect("schema");
        let analyzer_of = |column: &str| {
            schema
                .fields()
                .iter()
                .find(|f| f.name == column)
                .and_then(|f| match &f.index {
                    Some(ColumnIndex::Fts { analyzer, .. }) => Some(*analyzer),
                    _ => None,
                })
        };
        assert_eq!(analyzer_of("kw"), Some(Analyzer::Keyword));
        assert_eq!(analyzer_of("body"), Some(Analyzer::Standard));

        let table = reopened.open_table("kws").expect("open");
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let files = reopened
            .open_table("kws")
            .expect("open")
            .local_handle()
            .reader()
            .expect("reader")
            .n_superfiles();
        assert_eq!(files, 1, "the compaction merged both files");
        assert_keyword_answers(&reopened, "kws");
    }

    /// `standard` cuts a token at 255 characters; a keyword value longer
    /// than that is still one term. Two values that share their first 300
    /// bytes stay apart, and a value of 200 two-byte characters matches
    /// whole, on every search path and after a reopen.
    #[test]
    fn a_keyword_value_over_255_bytes_stays_one_term() {
        let (conn, dir) = storage_conn();
        let head = "x".repeat(300);
        let longer = format!("{head}y");
        let wide = "é".repeat(200);
        assert!(head.len() > 255 && wide.len() > 255 && wide.chars().count() < 255);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "kw",
            DataType::LargeUtf8,
            true,
        )]));
        let table = conn
            .create_table(
                "long_kws",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("kw").analyzer("keyword")),
            )
            .expect("create");
        let column: ArrayRef = Arc::new(LargeStringArray::from(vec![
            head.as_str(),
            longer.as_str(),
            wide.as_str(),
        ]));
        table
            .append(
                &RecordBatch::try_new(Arc::clone(&schema), vec![column]).expect("batch"),
                None,
            )
            .expect("append");
        drop(table);

        let reopened = connect(dir.path().to_str().expect("utf8 path")).expect("reconnect");
        for conn in [&conn, &reopened] {
            let table = conn.open_table("long_kws").expect("open");
            let kw = Some(&["kw"][..]);
            for value in [&head, &longer, &wide] {
                let only = vec![Some(value.clone())];
                let hits = table
                    .token_match("kw", value, BoolMode::Or, kw)
                    .expect("token_match");
                assert_eq!(kw_values(&hits), only, "token_match {}", value.len());
                let hits = table.exact_match("kw", value, kw).expect("exact_match");
                assert_eq!(kw_values(&hits), only, "exact_match {}", value.len());
                let hits = table
                    .bm25_search("kw", value, TOP_K, Bm25SearchOptions::new(), kw)
                    .expect("bm25_search");
                assert_eq!(kw_values(&hits), only, "bm25_search {}", value.len());
            }
            let sql = format!("SELECT kw FROM bm25_search_prefix('long_kws', 'kw', '{head}', 10)");
            let rows = conn.query_sql(&sql).expect("prefix");
            assert_eq!(
                kw_values(&rows),
                vec![Some(head.clone()), Some(longer.clone())],
                "the shared head is a prefix of both values"
            );
        }
    }

    /// A keyword value of 32,766 bytes (the term limit) is stored. One byte
    /// more refuses the whole batch: the error names the column and the
    /// length, and no row is written. A `standard` column in the same batch
    /// takes the same long text.
    #[test]
    fn a_keyword_value_past_the_term_cap_refuses_its_batch() {
        const KEYWORD_TERM_MAX: usize = 32_766;
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("kw", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, true),
        ]));
        let table = conn
            .create_table(
                "capped_kws",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts(FtsField::new("kw").analyzer("keyword"))
                    .fts("body"),
            )
            .expect("create");
        let batch = |value: &str| {
            let kw: ArrayRef = Arc::new(LargeStringArray::from(vec![
                Some("short"),
                Some(value),
                None,
            ]));
            let body: ArrayRef = Arc::new(LargeStringArray::from(vec![value; 3]));
            RecordBatch::try_new(Arc::clone(&schema), vec![kw, body]).expect("batch")
        };
        let at_cap = "x".repeat(KEYWORD_TERM_MAX);
        table
            .append(&batch(&at_cap), None)
            .expect("a value at the cap is stored");
        assert_eq!(count_rows(&conn, "capped_kws"), 3);
        let hits = table
            .exact_match("kw", &at_cap, Some(&["kw"][..]))
            .expect("exact_match");
        assert_eq!(n_rows(&hits), 1, "and matched whole");

        let past = "x".repeat(KEYWORD_TERM_MAX + 1);
        let err = table
            .append(&batch(&past), None)
            .expect_err("one byte past is refused");
        assert!(
            matches!(
                &err,
                InfinoError::Schema(SchemaError::KeywordTooLong { column, len, max })
                    if column == "kw" && *len == KEYWORD_TERM_MAX + 1 && *max == KEYWORD_TERM_MAX
            ),
            "{err:?}"
        );
        assert!(err.to_string().contains("32767"), "{err}");
        assert_eq!(
            count_rows(&conn, "capped_kws"),
            3,
            "nothing of the batch was written"
        );
    }

    /// The rows of the table [`tagged_table`] writes, by name, and the tags
    /// each holds: repeated, absent, empty, with a null element, and with
    /// words and case a `keyword` term keeps.
    const TAGGED_ROWS: [(&str, Option<&[Option<&str>]>); 5] = [
        ("a", Some(&[Some("New York"), Some("us"), Some("us")])),
        ("b", Some(&[Some("us")])),
        ("c", None),
        ("d", Some(&[])),
        ("e", Some(&[None, Some("UK")])),
    ];

    /// The type of [`tagged_table`]'s `tags` column: a list of strings.
    fn tags_type() -> DataType {
        DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
    }

    /// A table of [`TAGGED_ROWS`] whose `tags` list is indexed by `keyword`,
    /// written as two files of the same rows.
    fn tagged_table(conn: &Connection, name: &str) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("name", DataType::LargeUtf8, false),
            Field::new("tags", tags_type(), true),
        ]));
        let table = conn
            .create_table(
                name,
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("tags").analyzer("keyword")),
            )
            .expect("create table");
        for _ in 0..2 {
            let mut tags = ListBuilder::new(StringBuilder::new());
            for (_, row) in TAGGED_ROWS {
                match row {
                    Some(elements) => {
                        for element in elements {
                            tags.values().append_option(*element);
                        }
                        tags.append(true);
                    }
                    None => tags.append(false),
                }
            }
            let names: ArrayRef = Arc::new(LargeStringArray::from(
                TAGGED_ROWS
                    .iter()
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>(),
            ));
            table
                .append(
                    &RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![names, Arc::new(tags.finish())],
                    )
                    .expect("batch"),
                    None,
                )
                .expect("append");
        }
    }

    /// The `name` values of `batches`, sorted.
    fn names_of(batches: &[RecordBatch]) -> Vec<String> {
        let mut out: Vec<String> = batches
            .iter()
            .flat_map(|b| {
                let names = b
                    .column_by_name("name")
                    .expect("name projected")
                    .as_string::<i64>();
                (0..b.num_rows())
                    .map(|i| names.value(i).to_string())
                    .collect::<Vec<_>>()
            })
            .collect();
        out.sort();
        out
    }

    /// An element matches the rows holding it, whole and case kept, in both
    /// files, through SQL's `array_has` and through `token_match`; a word of
    /// an element, or another case, matches none.
    fn assert_tag_answers(conn: &Connection, name: &str) {
        let table = conn.open_table(name).expect("open");
        let twice = |names: &[&str]| -> Vec<String> {
            let mut out: Vec<String> = names
                .iter()
                .flat_map(|name| [name.to_string(), name.to_string()])
                .collect();
            out.sort();
            out
        };
        for (tag, holders) in [
            ("New York", &["a"][..]),
            ("us", &["a", "b"][..]),
            ("UK", &["e"][..]),
            ("New", &[][..]),
            ("uk", &[][..]),
        ] {
            let sql = format!("SELECT name FROM {name} WHERE array_has(tags, '{tag}')");
            let rows = conn.query_sql(&sql).expect("sql");
            assert_eq!(names_of(&rows), twice(holders), "{sql}");
            let hits = table
                .token_match("tags", tag, BoolMode::Or, Some(&["name"][..]))
                .expect("token_match");
            assert_eq!(names_of(&hits), twice(holders), "token_match {tag:?}");
        }
        // Counted by whole lists, never by the elements the index holds.
        let sql = format!("SELECT DISTINCT tags FROM {name} WHERE tags IS NOT NULL");
        assert_eq!(n_rows(&conn.query_sql(&sql).expect("sql")), 4, "{sql}");
        let sql = format!("SELECT tags, COUNT(*) FROM {name} GROUP BY tags");
        assert_eq!(n_rows(&conn.query_sql(&sql).expect("sql")), 5, "{sql}");
        // Refused whether or not a row holds the element.
        for tag in ["us", "nowhere"] {
            let err = table
                .exact_match("tags", tag, Some(&["name"][..]))
                .expect_err("a list has no one value to compare");
            assert!(err.to_string().contains("array_has"), "{tag:?}: {err}");
        }
    }

    /// A list changed to a string reads as the text of the whole list, which
    /// the terms of its elements must not answer for.
    #[test]
    fn a_list_changed_to_a_string_is_compared_as_its_text() {
        let (conn, _dir) = storage_conn();
        tagged_table(&conn, "tagged");
        conn.apply_schema(
            "tagged",
            &SchemaPatch::new(vec![
                FieldPatch::named("tags").with_type(DataType::LargeUtf8),
            ]),
            None,
        )
        .expect("retype");
        for (value, holders) in [("us", &[][..]), ("[us]", &["b", "b"][..])] {
            let sql = format!("SELECT name FROM tagged WHERE tags = '{value}'");
            let rows = conn.query_sql(&sql).expect("sql");
            assert_eq!(names_of(&rows), holders, "{sql}");
        }
    }

    /// A list of strings indexed by `keyword` holds each element as one
    /// term, through reopen and compaction.
    #[test]
    fn a_keyword_list_column_matches_whole_elements_through_reopen_and_compaction() {
        let (conn, dir) = storage_conn();
        tagged_table(&conn, "tagged");
        assert_tag_answers(&conn, "tagged");

        let reopened = connect(dir.path().to_str().expect("utf8 path")).expect("reconnect");
        assert_tag_answers(&reopened, "tagged");
        reopened
            .open_table("tagged")
            .expect("open")
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let files = reopened
            .open_table("tagged")
            .expect("open")
            .local_handle()
            .reader()
            .expect("reader")
            .n_superfiles();
        assert_eq!(files, 1, "the compaction merged both files");
        assert_tag_answers(&reopened, "tagged");
    }

    /// A list takes a full-text index only under `keyword` and without
    /// positions; anything else is refused when the table is created.
    #[test]
    fn a_list_column_takes_only_keyword_without_positions() {
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new("tags", tags_type(), true)]));
        for (i, field) in [
            FtsField::new("tags"),
            FtsField::new("tags").analyzer("pattern"),
            FtsField::new("tags").analyzer("keyword").positions(true),
        ]
        .into_iter()
        .enumerate()
        {
            let err = conn
                .create_table(
                    &format!("refused_{i}"),
                    Arc::clone(&schema),
                    IndexSpec::new().fts(field),
                )
                .expect_err("refused");
            assert!(err.to_string().contains("list of strings"), "{err}");
        }
    }

    /// An element past the keyword term cap refuses its batch, as a
    /// `keyword` value does, and no row is written.
    #[test]
    fn a_list_element_past_the_term_cap_refuses_its_batch() {
        const KEYWORD_TERM_MAX: usize = 32_766;
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new("tags", tags_type(), true)]));
        let table = conn
            .create_table(
                "capped_tags",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("tags").analyzer("keyword")),
            )
            .expect("create");
        let batch = |element: &str| {
            let mut tags = ListBuilder::new(StringBuilder::new());
            tags.values().append_value("short");
            tags.values().append_value(element);
            tags.append(true);
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(tags.finish())]).expect("batch")
        };
        table
            .append(&batch(&"x".repeat(KEYWORD_TERM_MAX)), None)
            .expect("an element at the cap is stored");
        let err = table
            .append(&batch(&"x".repeat(KEYWORD_TERM_MAX + 1)), None)
            .expect_err("one byte past is refused");
        assert!(
            matches!(
                &err,
                InfinoError::Schema(SchemaError::KeywordTooLong { column, len, .. })
                    if column == "tags" && *len == KEYWORD_TERM_MAX + 1
            ),
            "{err:?}"
        );
        assert_eq!(count_rows(&conn, "capped_tags"), 1, "only the first batch");
    }

    /// Host names for a `pattern` column. The third has no `example`, and
    /// in the fourth the non-ASCII letter splits the label: `Café` is `caf`.
    const PATTERN_HOSTS: [&str; 4] = [
        "www.Example.com",
        "api.example.org:8443/v1/Users",
        "mail.other.net",
        "Café.example",
    ];

    /// Every search path finds a host by any one of its labels, in any case.
    /// The `standard` column keeps each host name whole.
    fn assert_pattern_answers(conn: &Connection, name: &str) {
        let table = conn.open_table(name).expect("open");
        let kw = Some(&["kw"][..]);
        let in_both_files = |hosts: &[usize]| {
            let mut out: Vec<Option<String>> = hosts
                .iter()
                .flat_map(|&i| vec![Some(PATTERN_HOSTS[i].to_string()); 2])
                .collect();
            out.sort();
            out
        };
        let bm25 = |query: &str| {
            kw_values(
                &table
                    .bm25_search("kw", query, TOP_K, Bm25SearchOptions::new(), kw)
                    .expect("bm25_search"),
            )
        };
        let with_example = in_both_files(&[0, 1, 3]);
        assert_eq!(bm25("example"), with_example, "a label is a term");
        assert_eq!(bm25("EXAMPLE"), with_example, "the query is lowercased");
        assert_eq!(bm25("caf"), in_both_files(&[3]), "Café is caf");
        // A phrase is consecutive labels.
        let www_example = in_both_files(&[0]);
        assert_eq!(bm25("\"Example.COM\""), www_example);
        assert!(
            bm25("\"com example\"").is_empty(),
            "labels keep their order"
        );

        let sql = format!("SELECT kw FROM bm25_search_prefix('{name}', 'kw', 'EXA', 10)");
        let rows = conn.query_sql(&sql).expect("prefix");
        assert_eq!(kw_values(&rows), with_example, "a prefix is lowercased");

        let hits = table
            .token_match("kw", "WWW.EXAMPLE.COM", BoolMode::And, kw)
            .expect("token_match");
        assert_eq!(kw_values(&hits), www_example, "every label of the name");
        let hits = table
            .exact_match("kw", PATTERN_HOSTS[0], kw)
            .expect("exact_match");
        assert_eq!(kw_values(&hits), www_example, "the whole value");
        let hits = table
            .exact_match("kw", "www.example.com", kw)
            .expect("exact_match");
        assert!(kw_values(&hits).is_empty(), "exact_match keeps the case");

        let hits = table
            .token_match("body", "example", BoolMode::Or, Some(&["body"][..]))
            .expect("token_match body");
        assert_eq!(n_rows(&hits), 0, "standard keeps each host name whole");

        // `text_match` splits the column's values and the query by `pattern`,
        // from the postings and row by row, wherever the table is read.
        let sql = |statement: &str| {
            let statement = statement.replace("{t}", name);
            kw_values(&conn.query_sql(&statement).expect(&statement))
        };
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE text_match(kw, 'example')"),
            with_example
        );
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE text_match(kw, 'WWW.Example', 'and')"),
            www_example
        );
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE text_match(kw, '\"Example.COM\"')"),
            www_example
        );
        assert!(sql("SELECT kw FROM {t} WHERE text_match(kw, '\"com example\"')").is_empty());
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE NOT text_match(kw, 'example')"),
            in_both_files(&[2]),
            "a NOT is checked row by row"
        );
        assert_eq!(
            sql("SELECT h.kw FROM {t} h WHERE text_match(h.kw, 'caf')"),
            in_both_files(&[3]),
            "through an alias"
        );
        assert_eq!(
            sql("SELECT kw FROM bm25_search('{t}', 'kw', 'example', 10) \
                 WHERE text_match(kw, 'www')"),
            www_example,
            "on a search function's rows"
        );
        let rows = conn
            .query_sql(&format!(
                "SELECT body FROM {name} WHERE text_match(body, 'example')"
            ))
            .expect("text_match body");
        assert_eq!(n_rows(&rows), 0, "a standard column keeps standard");
        let rows = table
            .local_handle()
            .reader()
            .expect("reader")
            .query_sql("SELECT kw FROM supertable WHERE text_match(kw, 'EXAMPLE')")
            .expect("the table's own SQL");
        assert_eq!(kw_values(&rows), with_example, "the table's own SQL");
    }

    /// Also checks that the catalog and the schema record the analyzer as
    /// `pattern`.
    #[test]
    fn a_pattern_column_finds_a_host_by_its_labels_through_reopen_and_compaction() {
        let (conn, dir) = storage_conn();
        let kw = FtsField::new("kw").analyzer("pattern").positions(true);
        analyzed_table(&conn, "hosts", kw, &PATTERN_HOSTS);
        assert_pattern_answers(&conn, "hosts");

        let reopened = connect(dir.path().to_str().expect("utf8 path")).expect("reconnect");
        assert_pattern_answers(&reopened, "hosts");
        let schema = reopened.schema("hosts").expect("schema");
        let kw_index = schema.fields().iter().find(|f| f.name == "kw");
        assert!(
            matches!(
                kw_index.and_then(|f| f.index.as_ref()),
                Some(ColumnIndex::Fts {
                    analyzer: Analyzer::Pattern,
                    ..
                })
            ),
            "{kw_index:?}"
        );
        let catalog = fs::read_to_string(dir.path().join(CATALOG_PATH)).expect("read catalog");
        assert!(
            catalog.contains(r#""fts_analyzers":["pattern","standard"]"#),
            "{catalog}"
        );

        let table = reopened.open_table("hosts").expect("open");
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let files = reopened
            .open_table("hosts")
            .expect("open")
            .local_handle()
            .reader()
            .expect("reader")
            .n_superfiles();
        assert_eq!(files, 1, "the compaction merged both files");
        assert_pattern_answers(&reopened, "hosts");
    }

    /// Log lines for a `split_by_non_alpha` column: `email` stands joined by
    /// `_`, `/` and `.`; the fifth line opens with the Kelvin sign, which the
    /// analyzer folds to `k`, and the sixth holds `ſ`, which it keeps.
    const LOG_LINES: [&str; 6] = [
        "send_email failed: SMTP_TIMEOUT",
        "POST /v1/email/send HTTP/1.1 500",
        "email.sent to=x@y.com",
        "connection refused by upstream_host",
        "\u{212A}ey_rotation done",
        "ſtatus=ok café_CAFÉ",
    ];

    /// `LIKE` / `ILIKE` patterns for [`assert_split_by_non_alpha_answers`],
    /// each compared with Arrow's own kernel on the raw text.
    const LOG_LIKE_PATTERNS: [&str; 14] = [
        "%email%",
        "%EMAIL%",
        "%mail%",
        "%key%",
        "%status%",
        "%host%",
        "%café%",
        "%timeout%",
        "%email.sent%",
        "%send\\_email%",
        "POST%",
        "%done",
        "conn%",
        "%v1/email%",
    ];

    /// Every search path finds a log line by any word of it, however the
    /// word is joined, and `LIKE` agrees with the text.
    fn assert_split_by_non_alpha_answers(conn: &Connection, name: &str) {
        let table = conn.open_table(name).expect("open");
        let kw = Some(&["kw"][..]);
        let lines = |rows: &[usize]| {
            let mut out: Vec<Option<String>> = rows
                .iter()
                .flat_map(|&i| vec![Some(LOG_LINES[i].to_string()); 2])
                .collect();
            out.sort();
            out
        };
        let bm25 = |query: &str| {
            kw_values(
                &table
                    .bm25_search("kw", query, TOP_K, Bm25SearchOptions::new(), kw)
                    .expect("bm25_search"),
            )
        };
        let with_email = lines(&[0, 1, 2]);
        assert_eq!(bm25("email"), with_email, "joined by _, / and .");
        assert_eq!(bm25("EMAIL"), with_email, "the query is lowercased");
        assert_eq!(bm25("timeout"), lines(&[0]));
        assert_eq!(bm25("key"), lines(&[4]), "the Kelvin sign is k");
        assert_eq!(bm25("ſtatus"), lines(&[5]), "ſ is kept");
        assert_eq!(
            bm25("cafÉ"),
            lines(&[5]),
            "a non-ASCII letter keeps its case"
        );
        assert_eq!(bm25("\"email send\""), lines(&[1]), "a phrase");
        assert_eq!(bm25("\"email failed\""), lines(&[0]), "across the `_`");
        assert!(
            bm25("\"failed email\"").is_empty(),
            "words keep their order"
        );

        let sql = format!("SELECT kw FROM bm25_search_prefix('{name}', 'kw', 'CONN', 10)");
        let rows = conn.query_sql(&sql).expect("prefix");
        assert_eq!(kw_values(&rows), lines(&[3]));

        let hits = table
            .token_match("kw", "upstream_HOST", BoolMode::And, kw)
            .expect("token_match");
        assert_eq!(kw_values(&hits), lines(&[3]));

        let sql = |statement: &str| {
            let statement = statement.replace("{t}", name);
            kw_values(&conn.query_sql(&statement).expect(&statement))
        };
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE text_match(kw, 'email')"),
            with_email
        );
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE text_match(kw, 'send EMAIL', 'and')"),
            lines(&[0, 1])
        );
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE text_match(kw, '\"send_email\"')"),
            lines(&[0])
        );
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE NOT text_match(kw, 'email')"),
            lines(&[3, 4, 5]),
            "a NOT is checked row by row"
        );
        assert_eq!(
            sql("SELECT kw FROM bm25_search('{t}', 'kw', 'email', 10) \
                 WHERE text_match(kw, 'send')"),
            lines(&[0, 1]),
            "on a search function's rows"
        );

        // The dictionary's answer to each pattern is Arrow's: `concat`
        // hides the column from the index, so the kernel reads the text.
        for pattern in LOG_LIKE_PATTERNS {
            for op in ["LIKE", "ILIKE"] {
                let indexed = sql(&format!("SELECT kw FROM {{t}} WHERE kw {op} '{pattern}'"));
                let text = sql(&format!(
                    "SELECT kw FROM {{t}} WHERE concat(kw, '') {op} '{pattern}'"
                ));
                assert_eq!(indexed, text, "{op} {pattern:?}");
            }
        }
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE kw ILIKE '%email%'"),
            with_email
        );
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE kw ILIKE '%KEY%'"),
            lines(&[4])
        );
        assert_eq!(
            sql("SELECT kw FROM {t} WHERE kw ILIKE '%status%'"),
            lines(&[5])
        );
    }

    /// Also checks that the catalog and the schema record the analyzer as
    /// `split_by_non_alpha`.
    #[test]
    fn a_split_by_non_alpha_column_finds_a_log_word_through_reopen_and_compaction() {
        let (conn, dir) = storage_conn();
        let kw = FtsField::new("kw")
            .analyzer("split_by_non_alpha")
            .positions(true);
        analyzed_table(&conn, "logs", kw, &LOG_LINES);
        assert_split_by_non_alpha_answers(&conn, "logs");

        let reopened = connect(dir.path().to_str().expect("utf8 path")).expect("reconnect");
        assert_split_by_non_alpha_answers(&reopened, "logs");
        let schema = reopened.schema("logs").expect("schema");
        let kw_index = schema.fields().iter().find(|f| f.name == "kw");
        assert!(
            matches!(
                kw_index.and_then(|f| f.index.as_ref()),
                Some(ColumnIndex::Fts {
                    analyzer: Analyzer::SplitByNonAlpha,
                    ..
                })
            ),
            "{kw_index:?}"
        );
        let catalog = fs::read_to_string(dir.path().join(CATALOG_PATH)).expect("read catalog");
        assert!(
            catalog.contains(r#""fts_analyzers":["split_by_non_alpha","standard"]"#),
            "{catalog}"
        );

        let table = reopened.open_table("logs").expect("open");
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let files = reopened
            .open_table("logs")
            .expect("open")
            .local_handle()
            .reader()
            .expect("reader")
            .n_superfiles();
        assert_eq!(files, 1, "the compaction merged both files");
        assert_split_by_non_alpha_answers(&reopened, "logs");
    }

    /// A run past the cap is cut into pieces, not refused as `pattern`
    /// refuses one: a log line carrying a long blob stays searchable.
    #[test]
    fn a_split_by_non_alpha_column_takes_a_long_run() {
        let (conn, _dir) = storage_conn();
        let blob = "ab".repeat(MAX_TOKEN_CHARS);
        let line = format!("payload={blob} done");
        let kw = FtsField::new("kw").analyzer("split_by_non_alpha");
        let table = analyzed_table(&conn, "blobs", kw, &[line.as_str()]);
        let hits = table
            .token_match("kw", "payload done", BoolMode::And, Some(&["kw"][..]))
            .expect("token_match");
        assert_eq!(n_rows(&hits), 2, "the line was appended, in both files");
    }

    /// On a `pattern` column without positions, a `text_match` phrase is
    /// narrowed by its words and checked row by row, split by `pattern`.
    #[test]
    fn a_text_match_phrase_on_a_positionless_pattern_column_is_checked_by_pattern() {
        let (conn, _dir) = storage_conn();
        let kw = FtsField::new("kw").analyzer("pattern");
        analyzed_table(&conn, "np_hosts", kw, &PATTERN_HOSTS);
        let rows = conn
            .query_sql("SELECT kw FROM np_hosts WHERE text_match(kw, '\"example COM\"')")
            .expect("text_match");
        let www = Some(PATTERN_HOSTS[0].to_string());
        assert_eq!(kw_values(&rows), vec![www.clone(), www]);
        let rows = conn
            .query_sql("SELECT kw FROM np_hosts WHERE text_match(kw, '\"com example\"')")
            .expect("text_match");
        assert_eq!(n_rows(&rows), 0, "the words keep their order");
    }

    /// A `text_match` call splits by the analyzer of the table its column
    /// is read from, when two tables of the statement share the column's
    /// name: a `pattern` table's rows, through a search function too, and an
    /// unindexed or `standard` table's rows beside them.
    #[test]
    fn text_match_follows_its_column_to_the_table_it_reads() {
        let (conn, _dir) = storage_conn();
        analyzed_table(
            &conn,
            "p",
            FtsField::new("kw").analyzer("pattern"),
            &PATTERN_HOSTS,
        );
        analyzed_table(&conn, "s", FtsField::new("kw"), &[PATTERN_HOSTS[0]]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "kw",
            DataType::LargeUtf8,
            true,
        )]));
        let unindexed = conn
            .create_table("u", Arc::clone(&schema), IndexSpec::new())
            .expect("create u");
        let kw: ArrayRef = Arc::new(LargeStringArray::from(vec![Some(PATTERN_HOSTS[0])]));
        unindexed
            .append(
                &RecordBatch::try_new(Arc::clone(&schema), vec![kw]).expect("batch"),
                None,
            )
            .expect("append u");
        let sql = |statement: &str| kw_values(&conn.query_sql(statement).expect(statement));
        let www = || vec![Some(PATTERN_HOSTS[0].to_string()); 2];

        assert!(
            sql("SELECT b.kw FROM p a CROSS JOIN u b WHERE text_match(b.kw, 'example')").is_empty(),
            "the unindexed table's column keeps standard"
        );
        assert_eq!(
            sql("SELECT a.kw FROM p a CROSS JOIN u b WHERE text_match(a.kw, 'www')"),
            www(),
            "the pattern table's column splits by pattern"
        );
        assert_eq!(
            sql("SELECT h.kw FROM bm25_search('p', 'kw', 'example', 10) h \
                 CROSS JOIN (SELECT kw FROM s LIMIT 1) t WHERE text_match(h.kw, 'www')"),
            www(),
            "a search function's rows split by its table's analyzer"
        );
        assert!(
            sql("SELECT t.kw FROM bm25_search('p', 'kw', 'example', 10) h \
                 CROSS JOIN (SELECT kw FROM s LIMIT 1) t WHERE text_match(t.kw, 'www')")
            .is_empty(),
            "the standard table's column beside them keeps standard"
        );
    }

    /// A `text_match` call follows its column through a grouping set, a
    /// `DISTINCT ON` and out of a correlated subquery to the enclosing
    /// query's table. A `DISTINCT ON` that computes the column, and a
    /// subquery's own `standard` column beside the outer one, keep
    /// `standard`.
    #[test]
    fn text_match_follows_its_column_through_grouping_sets_distinct_on_and_subqueries() {
        let (conn, _dir) = storage_conn();
        analyzed_table(
            &conn,
            "p",
            FtsField::new("kw").analyzer("pattern"),
            &PATTERN_HOSTS,
        );
        analyzed_table(&conn, "s", FtsField::new("kw"), &[PATTERN_HOSTS[0]]);
        let sql = |statement: &str| kw_values(&conn.query_sql(statement).expect(statement));
        let www = Some(PATTERN_HOSTS[0].to_string());
        assert_eq!(
            sql("SELECT kw FROM p GROUP BY GROUPING SETS ((kw), ()) \
                 HAVING text_match(kw, 'www')"),
            vec![www.clone()],
            "a grouped column of a grouping set"
        );
        assert_eq!(
            sql("SELECT kw FROM p GROUP BY kw HAVING text_match(kw, 'www')"),
            vec![www.clone()],
            "a grouped column"
        );
        assert_eq!(
            sql("SELECT kw FROM (SELECT DISTINCT ON (kw) kw FROM p) q \
                 WHERE text_match(kw, 'www')"),
            vec![www.clone()],
            "a column DISTINCT ON selects"
        );
        assert!(
            sql(
                "SELECT kw FROM (SELECT DISTINCT ON (kw) kw || '.foo' AS kw FROM p) q \
                 WHERE text_match(kw, 'www')"
            )
            .is_empty(),
            "a column DISTINCT ON computes keeps standard"
        );
        assert_eq!(
            sql("SELECT kw FROM p WHERE EXISTS (SELECT 1 WHERE text_match(p.kw, 'www'))"),
            vec![www.clone(), www.clone()],
            "an outer column of a correlated subquery"
        );
        assert_eq!(
            sql("SELECT kw FROM p WHERE EXISTS (SELECT 1 FROM s WHERE text_match(p.kw, 'www'))"),
            vec![www.clone(), www.clone()],
            "an outer column beside the subquery's own of that name"
        );
        assert!(
            sql("SELECT kw FROM p WHERE EXISTS (SELECT 1 FROM s WHERE text_match(s.kw, 'www'))")
                .is_empty(),
            "the subquery's own standard column keeps standard"
        );
    }

    /// A `text_match` call follows a column that passes an `unnest` beside
    /// it unchanged; the unnested column itself keeps `standard`.
    #[test]
    fn text_match_follows_a_column_that_passes_an_unnest_unchanged() {
        let (conn, _dir) = storage_conn();
        analyzed_table(
            &conn,
            "p",
            FtsField::new("kw").analyzer("pattern"),
            &PATTERN_HOSTS,
        );
        let sql = |statement: &str| kw_values(&conn.query_sql(statement).expect(statement));
        let matching = sql("SELECT kw FROM p WHERE text_match(kw, 'www')");
        assert!(!matching.is_empty(), "the fixture holds `www`");
        let beside = sql("SELECT kw FROM (SELECT kw, unnest([1, 2]) AS n FROM p) q \
             WHERE text_match(kw, 'www')");
        assert_eq!(
            beside.len(),
            matching.len() * 2,
            "each matching row, once per unnested value"
        );
        assert!(
            sql("SELECT kw FROM (SELECT unnest([kw]) AS kw FROM p) q \
                 WHERE text_match(kw, 'www')")
            .is_empty(),
            "an unnested column keeps standard"
        );
    }

    /// A kept statement's `text_match` is bound again on each run: after the
    /// table is created again with the column indexed by `standard` instead
    /// of `pattern`, the kept statement answers as a fresh one does.
    #[test]
    fn a_kept_text_match_splits_by_the_analyzer_of_each_run() {
        let (conn, _dir) = storage_conn();
        let statement = "SELECT kw FROM hosts WHERE text_match(kw, 'example')";
        analyzed_table(
            &conn,
            "hosts",
            FtsField::new("kw").analyzer("pattern"),
            &PATTERN_HOSTS,
        );
        let rows = conn.query_sql(statement).expect("pattern");
        assert_eq!(n_rows(&rows), 6, "three hosts hold `example`, in each file");
        assert!(conn.inner.statement_plans.get(statement).is_some(), "kept");

        conn.drop_table("hosts", true).expect("drop");
        analyzed_table(&conn, "hosts", FtsField::new("kw"), &PATTERN_HOSTS);
        let rows = conn.query_sql(statement).expect("standard");
        assert_eq!(n_rows(&rows), 0, "standard keeps each host name whole");
        let fresh = conn
            .query_sql(&format!("{statement} "))
            .expect("a fresh statement");
        assert_eq!(n_rows(&fresh), 0);
    }

    /// A `pattern` run keeps its length, as in Lucene: a run past the
    /// `standard` cap is one term, and one of the term limit (32,766 bytes)
    /// is stored. One byte more refuses the whole batch, as Lucene's index
    /// refuses the document, with an error that names the column.
    #[test]
    fn a_pattern_run_is_one_term_up_to_the_term_cap() {
        const PATTERN_TERM_MAX: usize = 32_766;
        const PAST_STANDARD_CAP: usize = 300;
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "kw",
            DataType::LargeUtf8,
            true,
        )]));
        let table = conn
            .create_table(
                "long_runs",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("kw").analyzer("pattern")),
            )
            .expect("create");
        let append = |value: &str| {
            let kw: ArrayRef = Arc::new(LargeStringArray::from(vec![Some(value)]));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![kw]).expect("batch");
            table.append(&batch, None)
        };
        let long = "A".repeat(PAST_STANDARD_CAP);
        append(&format!("x.{long}.y")).expect("a long run is stored");
        let at_cap = "b".repeat(PATTERN_TERM_MAX);
        append(&format!("{at_cap}/z")).expect("a run at the cap is stored");
        let hits = table
            .token_match("kw", &long, BoolMode::Or, Some(&["kw"][..]))
            .expect("token_match");
        assert_eq!(n_rows(&hits), 1, "the long run is one term");
        let head = &long[..PAST_STANDARD_CAP / 2];
        let hits = table
            .token_match("kw", head, BoolMode::Or, Some(&["kw"][..]))
            .expect("token_match");
        assert_eq!(n_rows(&hits), 0, "and not cut into pieces");
        let rows = conn
            .query_sql(&format!(
                "SELECT kw FROM long_runs WHERE text_match(kw, '{at_cap}')"
            ))
            .expect("text_match");
        assert_eq!(n_rows(&rows), 1, "the run at the cap is one term");

        let past = "c".repeat(PATTERN_TERM_MAX + 1);
        let err = append(&format!("a.{past}.b")).expect_err("one byte past is refused");
        assert!(
            matches!(
                &err,
                InfinoError::Schema(SchemaError::PatternTermTooLong { column, len, max })
                    if column == "kw" && *len == PATTERN_TERM_MAX + 1 && *max == PATTERN_TERM_MAX
            ),
            "{err:?}"
        );
        assert!(err.to_string().contains("pattern analyzer"), "{err}");
        assert_eq!(
            count_rows(&conn, "long_runs"),
            2,
            "nothing of it was written"
        );
    }

    /// Only Lucene's default pattern analyzer is supported. A `pattern`
    /// column with stopwords or a stemmer is refused at create and in a
    /// schema patch, with an error that names the column and the setting.
    #[test]
    fn a_pattern_column_with_a_filter_is_refused_naming_the_setting() {
        let conn = connect("memory://").expect("connect");
        for (field, setting) in [
            (
                FtsField::new("title")
                    .analyzer("pattern")
                    .stopwords(Stopwords::English),
                "stopwords",
            ),
            (
                FtsField::new("title")
                    .analyzer("pattern")
                    .stemmer(Stemmer::English),
                "a stemmer",
            ),
        ] {
            let err = conn
                .create_table("t", schema_id_title(), IndexSpec::new().fts(field))
                .expect_err("refused");
            let msg = err.to_string();
            assert!(matches!(err, InfinoError::Config(_)), "{err:?}");
            assert!(msg.contains("title"), "{msg}");
            assert!(msg.contains(setting), "{msg}");
            assert!(
                msg.contains("only Lucene's default pattern analyzer"),
                "{msg}"
            );
        }
        let (conn, _dir) = storage_conn();
        conn.create_table("t", schema_id_title(), IndexSpec::new())
            .expect("create");
        let err = conn
            .apply_schema(
                "t",
                &SchemaPatch::new(vec![
                    FieldPatch::named("host")
                        .with_type(DataType::LargeUtf8)
                        .with_index(ColumnIndex::Fts {
                            analyzer: Analyzer::Pattern,
                            stopwords: Stopwords::None,
                            stemmer: Stemmer::English,
                            positions: false,
                            stored: true,
                            bm25: bm25::Bm25Params::STANDARD,
                        }),
                ]),
                None,
            )
            .expect_err("a filtered pattern index is refused");
        assert!(err.to_string().contains("a stemmer"), "{err}");
    }

    /// An analyzer this engine does not ship is refused, and so is a
    /// keyword column with a filter, at create and in a schema patch.
    #[test]
    fn a_keyword_column_takes_no_filter_and_unknown_analyzers_stay_refused() {
        let conn = connect("memory://").expect("connect");
        for field in [
            FtsField::new("title").analyzer("whitespace"),
            FtsField::new("title")
                .analyzer("keyword")
                .stemmer(Stemmer::English),
            FtsField::new("title")
                .analyzer("keyword")
                .stopwords(Stopwords::English),
            FtsField::new("title")
                .analyzer("pattern")
                .stopwords(Stopwords::English),
        ] {
            let err = conn
                .create_table("t", schema_id_title(), IndexSpec::new().fts(field.clone()))
                .expect_err("refused");
            assert!(matches!(err, InfinoError::Config(_)), "{field:?}: {err:?}");
            assert!(err.to_string().contains("title"), "{err}");
        }
        let (conn, _dir) = storage_conn();
        conn.create_table("t", schema_id_title(), IndexSpec::new())
            .expect("create");
        let err = conn
            .apply_schema(
                "t",
                &SchemaPatch::new(vec![
                    FieldPatch::named("tag")
                        .with_type(DataType::LargeUtf8)
                        .with_index(ColumnIndex::Fts {
                            analyzer: Analyzer::Keyword,
                            stopwords: Stopwords::English,
                            stemmer: Stemmer::None,
                            positions: false,
                            stored: true,
                            bm25: bm25::Bm25Params::STANDARD,
                        }),
                ]),
                None,
            )
            .expect_err("a filtered keyword index is refused");
        assert!(err.to_string().contains("keyword"), "{err}");
    }

    /// The `positions` flag has to round-trip the catalog record, and
    /// the failure is not the obvious one: the flag joins the table's
    /// options-hash, so a record that lost it would make a positional
    /// table fail its **own** hash check on reopen — refusing to open
    /// at all — rather than merely forgetting how to answer a phrase.
    #[test]
    fn a_positional_column_reopens_and_still_answers_phrases() {
        let (conn, dir) = storage_conn();
        {
            let table = conn
                .create_table(
                    "docs",
                    schema_id_title(),
                    IndexSpec::new().fts(FtsField::new("title").positions(true)),
                )
                .expect("create_table");
            table
                .append(
                    &build_title_batch(&["new york city", "york new city"]),
                    None,
                )
                .expect("append");
            // The phrase works before the reopen, so a failure after it
            // is the round-trip and not the declaration.
            assert_eq!(
                n_rows(
                    &table
                        .bm25_search(
                            "title",
                            "\"new york\"",
                            TOP_K,
                            Bm25SearchOptions::new(),
                            None
                        )
                        .expect("phrase search")
                ),
                1
            );
        }
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let reopened = connect(&uri).expect("reconnect");
        let table = reopened
            .open_table("docs")
            .expect("a positional table must reopen — losing the flag fails the options-hash");
        assert_eq!(
            n_rows(
                &table
                    .bm25_search(
                        "title",
                        "\"new york\"",
                        TOP_K,
                        Bm25SearchOptions::new(),
                        None
                    )
                    .expect("phrase search after reopen")
            ),
            1,
            "the reopened table still records positions"
        );
    }

    /// The other half of exposing `positions`: a column without them
    /// answers a phrase query with an error naming the column, never a
    /// silent bag-of-words fallback that would return documents holding
    /// the words in the wrong order.
    #[test]
    fn a_positionless_column_rejects_a_phrase_query() {
        let conn = connect("memory://").expect("connect");
        let table = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table");
        table
            .append(&build_title_batch(&["york new city"]), None)
            .expect("append");
        let err = table
            .bm25_search(
                "title",
                "\"new york\"",
                TOP_K,
                Bm25SearchOptions::new(),
                None,
            )
            .expect_err("a phrase on a positionless column must be an error");
        let msg = err.to_string();
        assert!(
            msg.contains("title"),
            "the error must name the column, got: {msg}"
        );
    }

    /// A catalog record naming a filter this engine cannot reproduce
    /// makes the table unusable rather than usable-with-a-guess. Same
    /// rule as the superfile entry: an *absent* filter means off, and a
    /// *present* name that does not resolve is refused — analyzing
    /// without the set the postings were built with is a different
    /// index, not a degraded one.
    #[test]
    fn a_catalog_record_naming_an_unresolvable_filter_is_refused() {
        for (field, bad) in [("fts_stopwords", "german"), ("fts_stemmers", "porter")] {
            let (conn, dir) = storage_conn();
            conn.create_table(
                "docs",
                schema_id_title(),
                IndexSpec::new().fts(FtsField::new("title").stopwords(Stopwords::English)),
            )
            .expect("create_table");
            // Rewrite just that column's filter name in the catalog,
            // leaving everything else intact.
            let path = dir.path().join(CATALOG_PATH);
            let body = std::fs::read_to_string(&path).expect("read catalog");
            let patched = body.replace(
                &format!("\"{field}\":[\"english\"]"),
                &format!("\"{field}\":[\"{bad}\"]"),
            );
            let patched = match patched == body {
                // The stemmer list is empty in this fixture, so inject.
                true => body.replace(
                    &format!("\"{field}\":[\"\"]"),
                    &format!("\"{field}\":[\"{bad}\"]"),
                ),
                false => patched,
            };
            assert_ne!(patched, body, "{field}: fixture did not patch");
            std::fs::write(&path, &patched).expect("write catalog");

            let uri = dir.path().to_str().expect("utf8 path").to_string();
            let reopened = connect(&uri).expect("reconnect");
            let err = reopened
                .open_table("docs")
                .expect_err("an unresolvable filter must be refused");
            let msg = err.to_string();
            assert!(
                msg.contains(bad) && msg.contains("title"),
                "{field}: the error must name the value and the column, got: {msg}"
            );
        }
    }

    #[test]
    fn standard_analyzer_keeps_non_ascii_end_to_end() {
        // A bare declaration is analyzed by `standard`, which keeps
        // non-ASCII, so "café" matches through the full create → append →
        // search path.
        let conn = connect("memory://").expect("connect");
        let table = conn
            .create_table("dflt", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create default table");
        table
            .append(&build_title_batch(&["café latte"]), None)
            .expect("append");
        let hits = table
            .bm25_search("title", "café", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search");
        assert_eq!(
            n_rows(&hits),
            1,
            "a bare declaration keeps the non-ASCII term"
        );
    }

    fn schema_title_body() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]))
    }

    fn title_body_batch(schema: Arc<Schema>, title: &str, body: &str) -> RecordBatch {
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeStringArray::from(vec![title])),
                Arc::new(LargeStringArray::from(vec![body])),
            ],
        )
        .expect("batch shape matches schema")
    }

    /// Two text columns, different analysis: `title` plain, `body`
    /// stemmed. The same text holds `running` in both, so `run` reaches
    /// it through `body` but not `title` — each column is indexed AND
    /// queried with its own chain, not column 0's for all.
    #[test]
    fn mixed_per_column_analysis_indexes_and_queries_independently() {
        let conn = connect("memory://").expect("connect");
        let schema = schema_title_body();
        let table = conn
            .create_table(
                "docs",
                schema.clone(),
                IndexSpec::new()
                    .fts("title")
                    .fts(FtsField::new("body").stemmer(Stemmer::English)),
            )
            .expect("create_table");
        table
            .append(
                &title_body_batch(schema, "running late", "running late"),
                None,
            )
            .expect("append");

        let search = |column: &str, query: &str| {
            table
                .bm25_search(column, query, TOP_K, Bm25SearchOptions::new(), None)
                .map(|h| n_rows(&h))
                .unwrap_or(0)
        };
        assert_eq!(
            search("body", "run"),
            1,
            "the stemmed column folds the inflection"
        );
        assert_eq!(search("title", "run"), 0, "the plain column does not");
        assert_eq!(search("title", "running"), 1, "the plain column is indexed");
    }

    /// Rewrite table `docs`'s catalog record through `edit`.
    fn edit_catalog_entry(dir: &Path, edit: impl FnOnce(&mut Map<String, Value>)) {
        let catalog_file = dir.join(CATALOG_PATH);
        let mut body: Value =
            serde_json::from_slice(&fs::read(&catalog_file).expect("read catalog"))
                .expect("catalog json");
        edit(body["tables"]["docs"].as_object_mut().expect("table entry"));
        fs::write(
            &catalog_file,
            serde_json::to_vec(&body).expect("encode catalog"),
        )
        .expect("write catalog");
    }

    /// A new record names `standard` per column, and a recorded name is
    /// checked on open: absent or `standard` opens, any other name refuses
    /// the table with the re-create instruction rather than querying it
    /// with `standard`.
    #[test]
    fn open_table_checks_a_recorded_analyzer_name() {
        let (conn, dir) = storage_conn();
        conn.create_table(
            "docs",
            schema_title_body(),
            IndexSpec::new().fts("title").fts("body"),
        )
        .expect("create_table");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let mut written = None;
        edit_catalog_entry(dir.path(), |entry| {
            written = entry.get("fts_analyzers").cloned();
        });
        assert_eq!(
            written,
            Some(json!(["standard", "standard"])),
            "a new record names `standard` per column"
        );
        edit_catalog_entry(dir.path(), |entry| {
            entry.remove("fts_analyzers");
        });
        connect(&uri)
            .expect("reconnect")
            .open_table("docs")
            .expect("an absent analyzer list opens");

        edit_catalog_entry(dir.path(), |entry| {
            entry.insert("fts_analyzers".into(), json!(["standard", "standard"]));
        });
        connect(&uri)
            .expect("reconnect")
            .open_table("docs")
            .expect("a recorded standard opens");

        edit_catalog_entry(dir.path(), |entry| {
            entry.insert("fts_analyzers".into(), json!(["standard", "ascii_lower"]));
        });
        let err = connect(&uri)
            .expect("reconnect")
            .open_table("docs")
            .expect_err("a removed analyzer must be refused");
        assert!(matches!(err, InfinoError::Config(_)), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("docs")
                && msg.contains("body")
                && msg.contains("ascii_lower")
                && msg.contains("re-create"),
            "must name the table, column, analyzer and fix: {msg}"
        );

        // An unrelated catalog commit rewrites every record; the removed
        // analyzer must survive it, or the refusal silently disappears.
        connect(&uri)
            .expect("reconnect")
            .create_table("other", schema_title_body(), IndexSpec::new().fts("title"))
            .expect("an unrelated create_table");
        let err = connect(&uri)
            .expect("reconnect")
            .open_table("docs")
            .expect_err("the refusal survives an unrelated catalog commit");
        assert!(err.to_string().contains("ascii_lower"), "got: {err}");
    }

    /// An index-only column (`FtsField::stored(false)`) survives a
    /// storage-backed reopen: the catalog records the flag, `open_table`
    /// reconstructs it, and the reopened table both searches the column
    /// and keeps rejecting it as a projection target.
    #[test]
    fn index_only_column_survives_reopen() {
        let dir = std::env::temp_dir().join(format!("infino-idxonly-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let uri = format!("file://{}", dir.display());
        let schema = schema_title_body();
        {
            let conn = connect(&uri).expect("connect");
            let table = conn
                .create_table(
                    "docs",
                    schema.clone(),
                    IndexSpec::new()
                        .fts("title")
                        .fts(FtsField::new("body").stored(false)),
                )
                .expect("create_table");
            table
                .append(
                    &title_body_batch(schema.clone(), "stored title", "hidden signal text"),
                    None,
                )
                .expect("append");
        }
        let conn2 = connect(&uri).expect("reconnect");
        let table = conn2.open_table("docs").expect("open_table");
        // schema() keeps the ingest contract, index-only column included.
        assert_eq!(
            table
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>(),
            vec!["title", "body"],
        );
        // Searchable after reopen…
        let hits = table
            .bm25_search("body", "signal", TOP_K, Bm25SearchOptions::new(), None)
            .expect("index-only search after reopen");
        assert_eq!(n_rows(&hits), 1);
        // …and still not readable: projecting it fails with a clean,
        // caller-level error.
        let err = table
            .bm25_search(
                "body",
                "signal",
                TOP_K,
                Bm25SearchOptions::new(),
                Some(&["_id", "body", "score"]),
            )
            .expect_err("index-only column must not be projectable after reopen");
        let msg = err.to_string();
        assert!(msg.contains("body"), "error names the column: {msg}");
        assert!(!msg.contains("DataFusion"), "no engine internals: {msg}");
        // Appends still require the column (it is part of the write
        // contract even though it is never stored).
        let title_only = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let short = RecordBatch::try_new(
            title_only,
            vec![Arc::new(LargeStringArray::from(vec!["no body"]))],
        )
        .expect("batch");
        assert!(
            table.append(&short, None).is_err(),
            "append without the index-only column must be rejected"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_table_range_only_with_cache_dir_is_rejected() {
        let dir = std::env::temp_dir().join(format!("infino-test-ro-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let cache_dir = dir.join("cache");
        let opts = ConnectOptions::new()
            .with_cache_dir(&cache_dir)
            .with_cold_fetch_mode(ColdFetchMode::RangeOnly);
        let conn = connect_with(format!("file://{}", dir.display()), opts)
            .expect("connect succeeds; validation is deferred to table creation");
        let err = conn
            .create_table("t", schema_id_title(), IndexSpec::new().fts("title"))
            .expect_err("range_only + cache_dir must be rejected at table creation");
        assert!(
            matches!(err, InfinoError::Config(_)),
            "expected InfinoError::Config, got: {err:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_table_cache_dir_with_non_range_only_mode_is_accepted() {
        let dir = std::env::temp_dir().join(format!("infino-test-hybrid-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let cache_dir = dir.join("cache");
        let opts = ConnectOptions::new()
            .with_cache_dir(&cache_dir)
            .with_cold_fetch_mode(ColdFetchMode::HybridWithPrefetch);
        let conn = connect_with(format!("file://{}", dir.display()), opts).expect("connect");
        conn.create_table("t", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("cache_dir + HybridWithPrefetch must be accepted");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Regression: on durable storage, `open_table` on a table that was
    /// created but never appended to must succeed and yield an empty,
    /// usable table. `create` leaves no pointer file until the first commit,
    /// so a fresh `open` — any reconnect (another process, a restart) before
    /// the first append — must treat the missing pointer as an empty table
    /// rather than failing. Previously it surfaced a "manifest load error",
    /// and the create handle only worked because it never went through `open`.
    #[test]
    fn durable_open_before_first_append_yields_empty_usable_table() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");

        // Create, but do NOT append through the returned handle.
        let _created = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table");

        // Open fresh — the reconnect path. This must not error.
        let opened = conn
            .open_table("docs")
            .expect("open_table before first append");

        // Starts empty.
        let before = opened
            .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search on empty table");
        assert_eq!(n_rows(&before), 0, "freshly opened table starts empty");

        // Fully usable: the first commit lands through the reopened handle,
        // then the query round-trips.
        opened
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append via reopened handle");
        let hits = opened
            .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search after append");
        assert_eq!(n_rows(&hits), 1, "expected one hit for 'fox' after append");
    }

    /// A describe of a table this connection has not opened reads the
    /// manifest pointer and list and nothing of the parts: a table's cache
    /// directory, which an open claims before it loads a part, is not even
    /// created, and no handle is left behind. The document is still the
    /// committed one — a schema change made through another connection is
    /// in it — and once the table is open, the describe answers from the
    /// handle like every other read.
    #[test]
    fn schema_of_an_unopened_table_reads_the_list_and_no_part() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = format!("file://{}", dir.path().join("data").display());
        {
            let writer = connect(&uri).expect("connect");
            let docs = writer
                .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
                .expect("create_table");
            // Two commits, so the manifest has parts to not read.
            docs.append(&build_title_batch(&["the quick brown fox"]), None)
                .expect("append");
            docs.append(&build_title_batch(&["jumps over the lazy dog"]), None)
                .expect("append");
            let patch =
                SchemaPatch::new(vec![FieldPatch::named("views").with_type(DataType::Int64)]);
            writer
                .apply_schema("docs", &patch, None)
                .expect("apply_schema");
        }

        let cache_dir = dir.path().join("cache");
        let reader =
            connect_with(&uri, ConnectOptions::new().with_cache_dir(&cache_dir)).expect("connect");
        let document = reader.schema("docs").expect("schema");
        assert!(
            document.fields().iter().any(|f| f.name == "views"),
            "the describe reads the committed document, got {document:?}"
        );
        assert_eq!(
            document.schema_id(),
            2,
            "one change after the creation document"
        );
        assert!(
            !cache_dir.join("docs").exists(),
            "a describe claims no cache directory and loads no part"
        );
        let CatalogStore::Storage { handles, .. } = &reader.inner.store else {
            panic!("a file catalog is a storage catalog");
        };
        assert!(handles.is_empty(), "a describe leaves no handle open");

        let opened = reader.open_table("docs").expect("open_table");
        assert!(
            cache_dir.join("docs").exists(),
            "an open claims the cache directory the describe did not"
        );
        assert_eq!(
            reader.schema("docs").expect("schema"),
            document,
            "an open table's describe is the handle's document"
        );
        assert_eq!(
            document.user_schema(),
            opened.schema(),
            "the document's Arrow view is the open table's schema"
        );
    }

    /// Row count via SQL — used by the memoization tests below.
    fn count_rows(conn: &Connection, table: &str) -> i64 {
        let batches = conn
            .query_sql(&format!("SELECT COUNT(*) FROM {table}"))
            .expect("count query");
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("COUNT(*) yields Int64")
            .value(0)
    }

    /// The memoized storage handle must reuse its warm disk cache across
    /// `query_sql` calls: the first query cold-fetches the superfile, the
    /// second hits the cache and does no further cold fetch. Guards the
    /// `open_table` handle memoization for durable backends.
    #[test]
    fn storage_query_sql_reuses_warm_disk_cache_across_calls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache dir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        // Writer connection creates + fills the table. Its own writer path
        // populates the in-memory reader tier, so a reader that did NOT write
        // the superfile is needed to exercise the disk-cache cold path.
        let writer = connect(&uri).expect("connect writer");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");

        // Fresh reader connection with a disk cache: empty in-memory tier, so
        // the first read cold-fetches through the disk cache. A projecting
        // scan (reads `title`) forces a real superfile read, unlike `COUNT(*)`
        // which is answered from manifest stats.
        let reader = connect_with(
            &uri,
            ConnectOptions::new().with_cache_dir(cache.path().to_path_buf()),
        )
        .expect("connect reader");

        reader.query_sql("SELECT title FROM docs").expect("scan q1");
        let cold_after_q1 = reader
            .open_table_handle("docs")
            .expect("open")
            .stats()
            .n_cold_fetches
            .expect("disk cache attached");
        assert!(
            cold_after_q1 > 0,
            "first query should cold-fetch the superfile"
        );

        // Query 2 reuses the memoized handle: it must hit the warm cache, not
        // re-fetch. Before memoization this rebuilt the store and cold-fetched
        // again.
        reader.query_sql("SELECT title FROM docs").expect("scan q2");
        let cold_after_q2 = reader
            .open_table_handle("docs")
            .expect("open")
            .stats()
            .n_cold_fetches
            .expect("disk cache attached");
        assert_eq!(
            cold_after_q2, cold_after_q1,
            "second query must reuse the warm disk cache, not cold-fetch again"
        );
    }

    /// The files under a table's disk-cache directory, its location record
    /// aside, by path relative to the directory.
    fn table_cache_files(table_root: &Path) -> HashSet<PathBuf> {
        let mut found = HashSet::new();
        let mut pending = vec![table_root.to_path_buf()];
        while let Some(dir) = pending.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    pending.push(path);
                } else if !path.ends_with(TABLE_CACHE_LOCATION_FILE) {
                    found.insert(
                        path.strip_prefix(table_root)
                            .expect("under root")
                            .to_path_buf(),
                    );
                }
            }
        }
        found
    }

    /// A cached reader over `uri`, with strong reads so it sees a peer's drop.
    fn cached_reader(uri: &str, cache: &Path) -> Connection {
        connect_with(
            uri,
            ConnectOptions::new()
                .with_cache_dir(cache.to_path_buf())
                .with_read_consistency(Consistency::Strong),
        )
        .expect("connect cached reader")
    }

    /// Dropping a table removes its local disk cache: the bytes belong to a
    /// generation nothing will read again, and kept, they count against the
    /// disk the cache shares with every other table.
    #[test]
    fn dropping_a_table_removes_its_disk_cache() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache dir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        connect(&uri)
            .expect("connect writer")
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        let reader = cached_reader(&uri, cache.path());
        reader.query_sql("SELECT title FROM docs").expect("scan");
        let table_root = cache.path().join("docs");
        assert!(
            !table_cache_files(&table_root).is_empty(),
            "the scan cached the superfile"
        );

        reader.drop_table("docs", true).expect("drop");
        assert!(!table_root.exists(), "the dropped table's cache is gone");
    }

    /// A table dropped and re-created by another process keeps its name, and
    /// so its cache directory here; opening the new generation clears the old
    /// one's bytes rather than keep them beside its own until eviction.
    #[test]
    fn a_re_created_table_clears_the_dropped_generations_cache() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache dir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let writer = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect writer");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        let reader = cached_reader(&uri, cache.path());
        reader.query_sql("SELECT title FROM docs").expect("scan");
        let table_root = cache.path().join("docs");
        let first = table_cache_files(&table_root);
        assert!(!first.is_empty(), "the first generation is cached");

        writer.drop_table("docs", true).expect("drop elsewhere");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("re-create")
            .append(&build_title_batch(&["a slow green turtle"]), None)
            .expect("append");
        // Trip the reader's freshness probe, as a peer's drop is first seen
        // (`storage_recreated_table_after_a_peer_drop_reads_the_new_generation`).
        let _ = reader.query_sql("SELECT COUNT(*) FROM docs");
        reader
            .query_sql("SELECT title FROM docs")
            .expect("scan again");

        let second = table_cache_files(&table_root);
        assert!(!second.is_empty(), "the new generation is cached");
        assert!(
            first.is_disjoint(&second),
            "no file of the dropped generation is left: {first:?} {second:?}"
        );
    }

    /// A cache directory with no location record - written before the record
    /// existed - holds bytes of no known generation, and is emptied when the
    /// table is opened.
    #[test]
    fn a_table_cache_of_no_recorded_generation_is_emptied_on_open() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache dir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        connect(&uri)
            .expect("connect writer")
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        let table_root = cache.path().join("docs");
        fs::create_dir_all(&table_root).expect("mkdir");
        let leftover = table_root.join("seg-leftover.sf.parquet");
        fs::write(&leftover, b"bytes of an unknown generation").expect("seed");

        cached_reader(&uri, cache.path())
            .open_table_handle("docs")
            .expect("open");
        assert!(!leftover.exists(), "the unrecorded bytes are gone");
        assert!(
            table_root.join(TABLE_CACHE_LOCATION_FILE).exists(),
            "the directory now records its generation"
        );
    }

    /// Every `_supertable/current` pointer file under `root`, recursively — the
    /// on-storage evidence that a supertable exists.
    fn pointer_files(root: &Path) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let Ok(entries) = fs::read_dir(root) else {
            return found;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                found.extend(pointer_files(&path));
            } else if path.ends_with(POINTER_PATH) {
                found.push(path);
            }
        }
        found
    }

    /// A pointer delete that fails does not fail a drop without purge: the
    /// catalog commit before it is the drop, and a retry would find no entry to
    /// delete the pointer for.
    #[test]
    fn a_failed_pointer_delete_does_not_fail_a_drop_without_purge() {
        let dir = tempfile::tempdir().expect("tempdir");
        let faults = Arc::new(Mutex::new(Vec::<Arc<FaultStorage>>::new()));
        let wrapping = Arc::clone(&faults);
        let options = ConnectOptions::new().with_storage_wrapper(move |inner| {
            let faulty = FaultStorage::wrap(inner);
            wrapping
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Arc::clone(&faulty));
            faulty
        });
        let conn = connect_with(dir.path().to_str().expect("utf8 path"), options).expect("connect");
        write_fox_table(&conn, "docs", 1, 1);
        faults
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .for_each(|f| f.fail(FaultOp::Delete, POINTER_PATH, usize::MAX));

        conn.drop_table("docs", false)
            .expect("the drop succeeds though its pointer could not be deleted");
        assert!(
            !conn
                .list_tables()
                .expect("list")
                .iter()
                .any(|t| t == "docs"),
            "the name is gone"
        );
    }

    /// Superfiles under `root`, recursively.
    fn superfile_count(root: &Path) -> usize {
        let Ok(entries) = fs::read_dir(root) else {
            return 0;
        };
        entries
            .flatten()
            .map(|entry| entry.path())
            .map(|path| {
                if path.is_dir() {
                    superfile_count(&path)
                } else {
                    usize::from(path.to_string_lossy().ends_with(".sf.parquet"))
                }
            })
            .sum()
    }

    /// Two connections over one storage root, the shape of a database served by
    /// more than one process. One drops and purges a table; the other has it warm
    /// in its per-process handle cache, which the drop never reaches, and must
    /// stop serving it rather than answer from deleted superfiles forever.
    #[test]
    fn storage_purged_table_is_not_served_from_a_peer_connections_warm_handle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect writer");
        let peer = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect peer");

        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");

        // Warm the peer's handle cache, and confirm it really is serving.
        assert_eq!(count_rows(&peer, "docs"), 1, "peer reads the seeded row");

        writer.drop_table("docs", true).expect("drop_table");

        // The next freshness probe discovers the deletion, and it runs inside
        // the query path after the cached handle was taken — so this call is the
        // trigger and recovery lands on the one after it.
        let _ = peer.query_sql("SELECT COUNT(*) FROM docs");

        let err = peer
            .open_table("docs")
            .expect_err("the purged table must not open");
        assert!(
            matches!(err, InfinoError::NotFound(_)),
            "expected NotFound, got {err:?}"
        );
        // `query_sql` reports the planner's failure to resolve the relation,
        // not our typed `NotFound` — an unregistrable name is skipped during
        // registration (it may be a CTE or a TVF argument), so the refusal
        // surfaces one layer up. The typed assertion is on `open_table` above;
        // what matters here is that the message is a missing *table* and not a
        // fetch of a purged superfile off the stale manifest, which is exactly
        // how this failed before.
        let err = peer
            .query_sql("SELECT COUNT(*) FROM docs")
            .expect_err("the purged table must not be queryable");
        let msg = err.to_string();
        assert!(
            msg.contains("docs") && !msg.contains(".sf.parquet"),
            "expected a missing-table error naming docs, got {err:?}"
        );
    }

    /// Two connections over one storage root. One drops a table without purging
    /// it and creates a new table under the same name; the other has the old
    /// table warm, and must open the table the catalog now names.
    #[test]
    fn a_table_re_created_under_its_name_is_served_from_a_peer_connections_warm_handle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let strong = || ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let writer = connect_with(&uri, strong()).expect("connect writer");
        let peer = connect_with(&uri, strong()).expect("connect peer");

        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        assert_eq!(count_rows(&peer, "docs"), 1, "peer reads the seeded row");

        writer
            .drop_table("docs", false)
            .expect("drop without purge");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("re-create")
            .append(&build_title_batch(&["a lazy dog", "a sleepy cat"]), None)
            .expect("append to the new table");

        // The first use finds the pointer gone; the next one opens anew.
        let _ = peer.query_sql("SELECT COUNT(*) FROM docs");
        assert_eq!(
            count_rows(&peer, "docs"),
            2,
            "peer reads the re-created table, not the dropped one"
        );
    }

    /// A read of no column counts its rows from a file written before the
    /// table gained a column, as from one written after: in one table, by
    /// each search function, and in a union.
    #[test]
    fn a_read_of_no_column_keeps_its_row_count_across_a_schema_change() {
        const ROWS: usize = 40;
        const MATCHES: i64 = 3;
        let words: Vec<&str> = (0..ROWS)
            .map(|i| {
                if i < MATCHES as usize {
                    "rare word"
                } else {
                    "word"
                }
            })
            .collect();
        let dir = tempfile::tempdir().expect("tempdir");
        for conn in [
            connect("memory://").expect("memory"),
            connect(dir.path().to_str().expect("utf8 path")).expect("local"),
        ] {
            for name in ["grown", "plain"] {
                let table = conn
                    .create_table(name, schema_id_title(), IndexSpec::new().fts("title"))
                    .expect("create");
                for _ in 0..2 {
                    table
                        .append(&build_title_batch(&words), None)
                        .expect("append");
                }
            }
            conn.apply_schema(
                "grown",
                &SchemaPatch::new(vec![FieldPatch::named("tag").with_type(DataType::Int64)]),
                None,
            )
            .expect("add tag");
            let count = |from: &str| {
                let sql = format!("SELECT COUNT(*) AS n FROM {from}");
                let rows = conn
                    .query_sql(&sql)
                    .unwrap_or_else(|error| panic!("{sql}: {error}"));
                rows[0].column(0).as_primitive::<Int64Type>().value(0)
            };
            let (matches, all) = (2 * MATCHES, 2 * ROWS as i64);
            for table in ["grown", "plain"] {
                for (call, rows) in [
                    (
                        format!("token_match('{table}', 'title', 'rare', 'or')"),
                        matches,
                    ),
                    (
                        format!("exact_match('{table}', 'title', 'rare word')"),
                        matches,
                    ),
                    (
                        format!("bm25_search('{table}', 'title', 'rare', 100)"),
                        matches,
                    ),
                    (
                        format!("bm25_search_prefix('{table}', 'title', 'rar', 100)"),
                        matches,
                    ),
                    (table.to_string(), all),
                ] {
                    assert_eq!(count(&call), rows, "{call}");
                    assert_eq!(count(&format!("{call} WHERE TRUE")), rows, "{call}");
                    let nulls =
                        format!("(SELECT NULL AS gone, title FROM {call}) WHERE gone IS NULL");
                    assert_eq!(count(&nulls), rows, "{nulls}");
                }
            }
            let union = "(SELECT tag, title FROM token_match('grown', 'title', 'rare', 'or') \
                         UNION ALL \
                         SELECT arrow_cast(NULL, 'Int64') AS tag, title \
                         FROM token_match('plain', 'title', 'rare', 'or')) WHERE tag IS NULL";
            assert_eq!(count(union), 2 * matches, "{union}");
        }

        let conn = conn_with_vector_table();
        conn.apply_schema(
            "vecs",
            &SchemaPatch::new(vec![FieldPatch::named("tag").with_type(DataType::Int64)]),
            None,
        )
        .expect("add tag");
        let v = one_hot_csv(0);
        let fields = r#"'[{"query": "rust", "fields": ["title"]}]'"#;
        for call in [
            format!("vector_search('vecs', 'emb', '{v}', 1)"),
            format!("hybrid_search('vecs', 'title', 'rust', 'emb', '{v}', 1)"),
            format!("bm25_search_fields('vecs', {fields}, 1)"),
        ] {
            let sql = format!(
                "SELECT COUNT(*) AS n FROM (SELECT NULL AS gone, title FROM {call}) \
                 WHERE gone IS NULL"
            );
            let rows = conn
                .query_sql(&sql)
                .unwrap_or_else(|error| panic!("{sql}: {error}"));
            assert_eq!(
                rows[0].column(0).as_primitive::<Int64Type>().value(0),
                1,
                "{sql}"
            );
        }
    }

    /// A statement that has opened its tables answers from them when another
    /// caller drops one without purging it; dropped before that, it is not
    /// found.
    #[test]
    fn a_statement_outlives_a_drop_of_its_second_table() {
        const RUNS: u64 = 60;
        const DROP_STEP: Duration = Duration::from_micros(150);
        // A fuzzy `text_match` reads the table's terms once the statement is
        // planned, and `*` keeps the tables from being registered twice.
        let sql = "SELECT z.* FROM a JOIN z ON a.title = z.title \
                   WHERE text_match(z.title, 'commn~1')";
        for run in 0..RUNS {
            let conn = connect("memory://").expect("connect");
            for name in ["a", "z"] {
                conn.create_table(name, schema_id_title(), IndexSpec::new().fts("title"))
                    .expect("create")
                    .append(&build_title_batch(&["common words"; 100]), None)
                    .expect("append");
            }
            let answer = thread::scope(|scope| {
                let running = scope.spawn(|| conn.query_sql(sql));
                thread::sleep(DROP_STEP * run as u32);
                conn.drop_table("z", false).expect("drop");
                running.join().expect("no panic")
            });
            if let Err(error) = answer {
                assert!(
                    error.to_string().contains("not found"),
                    "run {run}: {error}"
                );
            }
        }
    }

    /// A table another connection drops without purging is no longer served
    /// from a warm handle, and every file of it but its pointer is kept.
    #[test]
    fn a_table_dropped_elsewhere_without_purge_is_not_served() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let strong = || ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let writer = connect_with(&uri, strong()).expect("connect writer");
        let peer = connect_with(&uri, strong()).expect("connect peer");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        assert_eq!(count_rows(&peer, "docs"), 1, "peer reads the seeded row");
        let pointers = pointer_files(dir.path()).len();
        let superfiles = superfile_count(dir.path());
        assert!(superfiles > 0, "the table has superfiles to keep");

        writer
            .drop_table("docs", false)
            .expect("drop without purge");

        let _ = peer.query_sql("SELECT COUNT(*) FROM docs");
        let err = peer
            .open_table("docs")
            .expect_err("the dropped table must not open");
        assert!(matches!(err, InfinoError::NotFound(_)), "got {err:?}");
        assert_eq!(
            pointer_files(dir.path()).len(),
            pointers - 1,
            "the table's pointer is deleted"
        );
        assert_eq!(
            superfile_count(dir.path()),
            superfiles,
            "its superfiles are kept"
        );
    }

    /// The purge seen from a table handle the caller is *holding*, rather than
    /// re-resolving by name — and with a disk cache, which is what makes this
    /// the sharpest case.
    ///
    /// Re-resolving recovers, because the catalog drops the dead handle and
    /// rebuilds. A held handle has no name to re-resolve, and the freshness
    /// probe inside it swallows errors by design, so nothing stops the read:
    /// the pinned manifest still names the purged superfiles and the cache
    /// still holds their bytes, so every search answers — correctly shaped,
    /// from a table that no longer exists — for as long as the handle lives.
    /// Storage never gets asked, so the deletion cannot surface on its own.
    #[test]
    fn storage_reads_on_a_purged_handle_refuse_instead_of_serving_cached_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache dir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect writer");
        let peer = connect_with(
            &uri,
            ConnectOptions::new()
                .with_cache_dir(cache.path())
                .with_read_consistency(Consistency::Strong),
        )
        .expect("connect peer");

        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");

        // Read once through the held handle so the superfile bytes are resident
        // in the peer's disk cache — the state that lets a purged table keep
        // answering without ever touching storage again.
        let peer_table = peer.open_table("docs").expect("peer opens the table");
        assert_eq!(
            n_rows(
                &peer_table
                    .bm25_search("title", "quick", TOP_K, Bm25SearchOptions::new(), None)
                    .expect("warm read")
            ),
            1,
            "peer reads the seeded row, warming its cache"
        );

        writer.drop_table("docs", true).expect("drop_table");

        // Every read verb, twice: the first trips the probe that discovers the
        // purge, and the second proves the refusal is latched rather than a
        // one-shot side effect of that discovery.
        for attempt in 0..2 {
            let err = peer_table
                .bm25_search("title", "quick", TOP_K, Bm25SearchOptions::new(), None)
                .expect_err("bm25_search on a purged table must not return rows");
            assert!(
                matches!(err, InfinoError::NotFound(_)),
                "attempt {attempt}: expected NotFound, got {err:?}"
            );
            for err in [
                peer_table
                    .token_match("title", "quick", BoolMode::Or, None)
                    .expect_err("token_match must refuse"),
                peer_table
                    .exact_match("title", "the quick brown fox", None)
                    .expect_err("exact_match must refuse"),
                peer_table
                    .count("title", "quick", BoolMode::Or)
                    .expect_err("count must refuse"),
            ] {
                assert!(
                    matches!(err, InfinoError::NotFound(_)),
                    "attempt {attempt}: expected NotFound, got {err:?}"
                );
            }
        }

        // Mutations refuse at predicate resolution, before writing any WAL
        // state, and report the same missing table rather than a backend fault.
        let err = peer_table
            .delete(col("_id").eq(lit(1_i64)))
            .expect_err("delete on a purged table must refuse");
        assert!(
            matches!(err, InfinoError::NotFound(_)),
            "expected NotFound, got {err:?}"
        );
    }

    /// The same stale handle, written to rather than read from. A commit fences
    /// on the pointer's etag, and an absent pointer used to mean "initial
    /// commit" — republishing one from the stale manifest and resurrecting the
    /// table under a name the catalog no longer lists. Hence the assertion on
    /// storage state, not just on the error.
    #[test]
    fn storage_append_on_a_purged_handle_refuses_and_republishes_no_pointer() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect(&uri).expect("connect writer");
        let peer = connect(&uri).expect("connect peer");

        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");

        // Write once through the peer, so its handle carries real manifest state.
        let peer_table = peer.open_table("docs").expect("peer opens the table");
        peer_table
            .append(&build_title_batch(&["peer row"]), None)
            .expect("peer append before the drop");

        writer.drop_table("docs", true).expect("drop_table");
        assert!(
            pointer_files(dir.path()).is_empty(),
            "the purge should leave no pointer behind"
        );

        let err = peer_table
            .append(&build_title_batch(&["after the drop"]), None)
            .expect_err("appending to a purged table must fail");
        // The same answer the read path gives. It has to survive the commit →
        // build → mutation-commit error hops the append path takes, or a caller
        // sees an indistinguishable backend fault and retries — and every retry
        // uploads another superfile before reaching the fence that refuses it.
        assert!(
            matches!(err, InfinoError::NotFound(_)),
            "expected NotFound, got {err:?}"
        );

        assert!(
            pointer_files(dir.path()).is_empty(),
            "the refused append must not republish a pointer (resurrecting the \
             dropped table as unreachable, unreclaimable data): {err:?}"
        );
        assert!(
            writer.list_tables().expect("list").is_empty(),
            "the table stays dropped"
        );
    }

    /// The write-only twin of the read-path recovery. A handle that has never
    /// served a read has never run a freshness probe, so the commit's pointer
    /// fence is the only thing that can notice the purge — and unless that
    /// observation latches, the catalog goes on serving the dead handle from
    /// cache and every later append fences against a location a re-create has
    /// already replaced. Correctly refusing forever is still broken.
    #[test]
    fn storage_appends_recover_after_a_peer_drop_and_recreate() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect(&uri).expect("connect writer");
        let peer = connect(&uri).expect("connect peer");

        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["seeded"]), None)
            .expect("append");

        // The peer only ever writes — no query, so no freshness probe.
        let peer_table = peer.open_table("docs").expect("peer opens the table");
        peer_table
            .append(&build_title_batch(&["peer row"]), None)
            .expect("peer append before the drop");

        writer.drop_table("docs", true).expect("drop_table");

        let err = peer_table
            .append(&build_title_batch(&["after the drop"]), None)
            .expect_err("appending to a purged table must refuse");
        assert!(
            matches!(err, InfinoError::NotFound(_)),
            "expected NotFound, got {err:?}"
        );

        // The name comes back at a fresh location. Re-resolving through the
        // connection must rebuild rather than hand back the dead handle.
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("re-create")
            .append(&build_title_batch(&["new one"]), None)
            .expect("append to the new generation");

        peer.open_table("docs")
            .expect("peer re-opens the re-created table")
            .append(&build_title_batch(&["peer writes again"]), None)
            .expect("a write-only peer must recover after the re-create");
        assert_eq!(
            count_rows(&writer, "docs"),
            2,
            "the new generation holds its own row plus the peer's"
        );
    }

    /// Drop-then-recreate through different connections: the name is back, but at
    /// a fresh location, so the peer must rebuild rather than serve the old rows.
    #[test]
    fn storage_recreated_table_after_a_peer_drop_reads_the_new_generation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect writer");
        let peer = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect peer");

        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(
                &build_title_batch(&["old one", "old two", "old three"]),
                None,
            )
            .expect("append");
        assert_eq!(count_rows(&peer, "docs"), 3, "peer warms on the old table");

        writer.drop_table("docs", true).expect("drop_table");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("re-create")
            .append(&build_title_batch(&["new one"]), None)
            .expect("append to the new generation");

        // Trip the peer's freshness probe (see the read-path test above).
        let _ = peer.query_sql("SELECT COUNT(*) FROM docs");
        assert_eq!(
            count_rows(&peer, "docs"),
            1,
            "peer must rebuild against the re-created table, not serve the \
             dropped generation's rows"
        );
    }

    /// Two strong connections over one directory, with `docs` created by the
    /// first and its handle cached by the second through a query.
    fn peer_with_cached_docs() -> (tempfile::TempDir, Connection, Connection) {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let strong = || ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let writer = connect_with(&uri, strong()).expect("connect writer");
        let reader = connect_with(&uri, strong()).expect("connect reader");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        assert_eq!(count_rows(&reader, "docs"), 1, "reader caches the handle");
        (dir, writer, reader)
    }

    /// `docs` again, with a `body` column the dropped generation lacked.
    fn recreate_docs_wider(writer: &Connection) {
        let wider = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, true),
        ]));
        writer
            .create_table("docs", wider, IndexSpec::new().fts("title"))
            .expect("re-create with another schema");
    }

    /// A describe answers from a cached handle without reading storage, so it
    /// checks the handle first: a table dropped and re-created by another
    /// process is seen with no query in between.
    #[test]
    fn schema_sees_a_peer_drop_and_recreate() {
        let (_dir, writer, reader) = peer_with_cached_docs();

        writer.drop_table("docs", true).expect("drop elsewhere");
        assert!(matches!(
            reader.schema("docs"),
            Err(InfinoError::NotFound(_))
        ));

        recreate_docs_wider(&writer);
        let described = reader.schema("docs").expect("schema");
        assert!(described.fields().iter().any(|f| f.name == "body"));
        let reopened = reader.open_table("docs").expect("open the new table");
        assert!(reopened.schema().field_with_name("body").is_ok());
    }

    /// A handle cached before a peer drop is never served: the first open or
    /// read after the drop reports it, and the next open resolves the
    /// re-created table. Which of the two reports it depends on whether the
    /// open has to read storage (for statistics the handle lacks), so either
    /// is accepted.
    #[test]
    fn a_peer_dropped_handle_is_reported_on_first_use() {
        let (_dir, writer, reader) = peer_with_cached_docs();

        writer.drop_table("docs", true).expect("drop elsewhere");
        recreate_docs_wider(&writer);
        let first = reader.open_table("docs").and_then(|stale| {
            stale.bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
        });
        assert!(
            matches!(first, Err(InfinoError::NotFound(_))),
            "the dropped generation must be reported gone: {first:?}"
        );

        let reopened = reader.open_table("docs").expect("open the new table");
        assert!(reopened.schema().field_with_name("body").is_ok());
    }

    /// The same purge, against a peer handle that has never served a read, on a
    /// backend that returns no etags.
    ///
    /// Freshness is discovered by re-probing the pointer, and the probe carries
    /// the etag of the last pointer read. On a backend that omits etags the
    /// handle holds none, whether it was read by the open or by a probe.
    /// Keying "did we have a pointer?" on that etag therefore reads this
    /// deletion as "nothing newer to load", and since the miss also leaves the
    /// etag unset, every later probe repeats it: the handle serves the purged
    /// table off its in-memory manifest for as long as the process lives, and
    /// a re-create never reaches it either. The pointer's absence is what makes
    /// it fatal — not our record of it.
    #[test]
    fn storage_purged_table_is_not_served_from_a_handle_that_never_read() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect(&uri).expect("connect writer");
        // A window of zero, so the peer's first query probes the pointer: the
        // open's own read starts a staleness window, inside which a handle
        // serves its snapshot without probing. Its storage returns no etags,
        // so it holds none when it probes.
        let peer = connect_with(
            &uri,
            ConnectOptions::new()
                .with_read_consistency(Consistency::BoundedStaleness(Duration::ZERO))
                .with_storage_wrapper(|inner| {
                    let without_etags = FaultStorage::wrap(inner);
                    without_etags.drop_etags();
                    without_etags
                }),
        )
        .expect("connect peer");

        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(
                &build_title_batch(&["old one", "old two", "old three"]),
                None,
            )
            .expect("append");

        // Warm the peer's handle cache *without* querying through it, so no
        // query has probed the pointer yet.
        peer.open_table("docs").expect("peer opens the table");

        writer.drop_table("docs", true).expect("drop_table");

        // Trip the probe (it runs inside the query path, after the cached
        // handle has been taken — so recovery lands on the call after it).
        let _ = peer.query_sql("SELECT COUNT(*) FROM docs");

        let err = peer
            .query_sql("SELECT COUNT(*) FROM docs")
            .expect_err("the purged table must not be queryable");
        assert!(
            !err.to_string().contains(".sf.parquet"),
            "the peer must report the table gone, not fail fetching a purged \
             superfile off its stale manifest: {err:?}"
        );

        // And the handle is genuinely replaced, not just poisoned: a re-create
        // under the same name is visible to this connection.
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("re-create")
            .append(&build_title_batch(&["new one"]), None)
            .expect("append to the new generation");
        assert_eq!(
            count_rows(&peer, "docs"),
            1,
            "peer must rebuild against the re-created table"
        );
    }

    /// The premise the read-path check rests on: `create` publishes a pointer
    /// before any writer runs, so a table with nothing appended to it still has
    /// one and reads as empty. That is what makes an *absent* pointer
    /// unambiguous — never "not committed yet", always "deleted under us".
    #[test]
    fn storage_table_with_no_appends_still_reads_as_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let conn = connect(&uri).expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table");

        assert_eq!(
            count_rows(&conn, "docs"),
            0,
            "an unwritten table reads empty"
        );
        conn.open_table("docs")
            .expect("an unwritten table still opens");

        // And from a second connection, which builds its handle from scratch.
        let peer = connect(&uri).expect("connect peer");
        assert_eq!(count_rows(&peer, "docs"), 0);
    }

    /// A server holds one `Connection` and fans out concurrent queries. Many
    /// parallel first-opens of the same table must single-flight: build exactly
    /// one `Supertable`/`DiskCacheStore`, so the one superfile is cold-fetched
    /// once, not once per racing thread. A double-build would spin up rival
    /// stores that each cold-fetch (and race their finalizers on the same cache
    /// file, the SIGBUS in the mmap path).
    #[test]
    fn storage_concurrent_first_opens_build_one_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache dir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect(&uri).expect("connect writer");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");

        let reader = connect_with(
            &uri,
            ConnectOptions::new().with_cache_dir(cache.path().to_path_buf()),
        )
        .expect("connect reader");

        // 8 threads race through open_table for the same, not-yet-open table.
        thread::scope(|s| {
            let joins: Vec<_> = (0..8)
                .map(|_| s.spawn(|| reader.query_sql("SELECT title FROM docs").expect("scan")))
                .collect();
            for j in joins {
                j.join().expect("query thread");
            }
        });

        // One store built (single-flight) and one superfile, so exactly one
        // cold fetch despite 8 concurrent queries. More would mean rival stores.
        let cold = reader
            .open_table_handle("docs")
            .expect("open")
            .stats()
            .n_cold_fetches
            .expect("disk cache attached");
        assert_eq!(
            cold, 1,
            "concurrent first-opens must build one store and cold-fetch the superfile once"
        );
    }

    /// Sequential self-heal: dropping a table clears its memoized handle, so a
    /// later `open_table` reads the catalog and reports `NotFound` rather than
    /// serving the dropped table from the warm memo fast path.
    #[test]
    fn storage_drop_invalidates_memo_then_open_is_not_found() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["fox"]), None)
            .expect("append");
        // Warm the memo so the drop must actively evict it.
        conn.open_table("docs").expect("open before drop");

        conn.drop_table("docs", true).expect("drop");

        assert!(
            matches!(conn.open_table("docs"), Err(InfinoError::NotFound(_))),
            "open after drop must be NotFound, not a stale memoized handle"
        );
    }

    /// A retried `drop_table` must be idempotent. In a distributed deployment a
    /// caller retries a drop whose first attempt committed the catalog removal
    /// but whose response was not observed as success (a later purge step
    /// failed, or a proxy retried on a timeout). The retry then finds the table
    /// already gone: it must succeed as a no-op, not hard-error `NotFound`, or
    /// the caller sees a spurious "not found" for a drop that in fact succeeded
    /// (and, under a retry loop, exhausts its budget failing on every attempt).
    #[test]
    fn storage_drop_table_is_idempotent_on_retry() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["fox"]), None)
            .expect("append");

        // First drop removes the table from the catalog and purges its bytes.
        conn.drop_table("docs", true).expect("first drop succeeds");
        assert!(
            conn.list_tables().expect("list").is_empty(),
            "the table is gone from the catalog after the first drop"
        );

        // The retry: dropping an already-removed table must be a no-op success,
        // not a NotFound error.
        conn.drop_table("docs", true)
            .expect("a retried drop of an already-removed table must be idempotent");
    }

    /// `drop_table` racing `open_table` on the same name must not leave a stale
    /// memoized handle: an open that read the pre-commit catalog must not
    /// re-insert after the drop evicts. The `building` gate (held across evict +
    /// commit) serializes them, so once the drop settles the table stays gone.
    /// Loop many rounds to hit the window; post-join `open_table` is `NotFound`.
    #[test]
    fn storage_concurrent_drop_and_open_never_serves_dropped() {
        const ROUNDS: usize = 20;
        const OPENERS: usize = 4;

        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");

        for round in 0..ROUNDS {
            let name = format!("t{round}");
            conn.create_table(&name, schema_id_title(), IndexSpec::new().fts("title"))
                .expect("create_table")
                .append(&build_title_batch(&["fox"]), None)
                .expect("append");
            // Warm the memo, so a racing open can observe (and must not restore)
            // an entry the drop is removing.
            conn.open_table(&name).expect("open before race");

            thread::scope(|s| {
                for _ in 0..OPENERS {
                    s.spawn(|| {
                        // Both Ok (raced before the drop) and NotFound (raced
                        // after) are valid mid-race; neither may panic.
                        let _ = conn.open_table(&name);
                    });
                }
                s.spawn(|| {
                    conn.drop_table(&name, false).expect("drop");
                });
            });

            assert!(
                matches!(conn.open_table(&name), Err(InfinoError::NotFound(_))),
                "round {round}: table must stay dropped, no stale handle in the memo"
            );
        }
    }

    /// `create_table` racing `open_table` on the same name: benign, but must
    /// stay so. The gate serializes the create's commit + memo insert against
    /// the open, so no rival store is memoized. A racing open sees the table or
    /// `NotFound`, never a panic or other error; afterward the table queries.
    #[test]
    fn storage_concurrent_create_and_open_stays_consistent() {
        const ROUNDS: usize = 20;
        const OPENERS: usize = 4;

        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");

        for round in 0..ROUNDS {
            let name = format!("t{round}");

            thread::scope(|s| {
                s.spawn(|| {
                    conn.create_table(&name, schema_id_title(), IndexSpec::new().fts("title"))
                        .expect("create_table")
                        .append(&build_title_batch(&["fox"]), None)
                        .expect("append");
                });
                for _ in 0..OPENERS {
                    s.spawn(|| {
                        // Pre-commit opens see NotFound; post-commit opens see
                        // the table. Both are fine; a panic or other error is
                        // not.
                        match conn.open_table(&name) {
                            Ok(_) | Err(InfinoError::NotFound(_)) => {}
                            Err(e) => panic!("round {round}: unexpected open error: {e}"),
                        }
                    });
                }
            });

            // After the race the table is present and the appended row is
            // readable through the memoized handle (one store, writes visible).
            assert_eq!(
                count_rows(&conn, &name),
                1,
                "round {round}: created table must be queryable with its row"
            );
        }
    }

    /// A commit made after a table has been queried (so its handle is
    /// memoized and warm) must be visible to the next query. Guards that
    /// memoizing the handle does not serve a stale manifest.
    #[test]
    fn storage_query_sql_sees_commit_after_the_handle_is_memoized() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        let table = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table");
        table
            .append(&build_title_batch(&["one"]), None)
            .expect("append 1");

        // First query memoizes + warms the handle.
        assert_eq!(count_rows(&conn, "docs"), 1);

        // Commit a second row through a handle from the same connection
        // (the memoized one), then re-query: the memoized handle must see it.
        conn.open_table("docs")
            .expect("open")
            .append(&build_title_batch(&["two"]), None)
            .expect("append 2");
        assert_eq!(
            count_rows(&conn, "docs"),
            2,
            "the memoized handle must reflect the new commit, not a stale snapshot"
        );
    }

    /// Cross-connection freshness: memoizing must not pin the snapshot a handle
    /// first saw. A second connection commits on the same storage; the first
    /// connection's memoized handle sees it on the next query, because it opens
    /// `Strong` and re-reads the manifest pointer. This is the guarantee the old
    /// rebuild-per-query gave for free and the reason memoized handles use
    /// `Strong` rather than the default bounded staleness.
    #[test]
    fn storage_memoized_handle_sees_another_connections_commit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let writer = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect writer");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["one"]), None)
            .expect("append 1");

        // A separate connection memoizes + warms its own handle for `docs`.
        let reader = connect_with(
            &uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect reader");
        assert_eq!(count_rows(&reader, "docs"), 1);

        // The other connection commits a second row.
        writer
            .open_table("docs")
            .expect("reopen for append")
            .append(&build_title_batch(&["two"]), None)
            .expect("append 2");

        assert_eq!(
            count_rows(&reader, "docs"),
            2,
            "memoized handle must reflect another connection's commit, not a pinned snapshot"
        );
    }

    #[test]
    fn connection_memory_budget_is_measured_by_default() {
        let conn = connect("memory://").expect("connect");
        assert_eq!(conn.inner.connection_memory_budget.limit(), None);
    }

    #[test]
    fn with_connection_memory_budget_bytes_mints_a_bounded_budget_at_the_gate() {
        let conn = connect_with(
            "memory://",
            ConnectOptions::new().with_connection_memory_budget_bytes(1000),
        )
        .expect("connect");
        // 90% headroom gate: 1000 configured -> 900 enforced.
        assert_eq!(conn.inner.connection_memory_budget.limit(), Some(900));
    }

    #[test]
    fn zero_connection_memory_budget_is_measured() {
        let conn = connect_with(
            "memory://",
            ConnectOptions::new().with_connection_memory_budget_bytes(0),
        )
        .expect("connect");
        assert_eq!(conn.inner.connection_memory_budget.limit(), None);
    }

    #[test]
    fn all_tables_share_one_connection_memory_budget() {
        let conn = connect_with(
            "memory://",
            ConnectOptions::new().with_connection_memory_budget_bytes(1000),
        )
        .expect("connect");
        let a = conn
            .create_table("a", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create a");
        let b = conn
            .create_table("b", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create b");

        // Every table sees the one budget the connection minted, not a copy.
        assert!(Arc::ptr_eq(
            &a.local_handle().options().connection_memory_budget,
            &b.local_handle().options().connection_memory_budget
        ));
        assert!(Arc::ptr_eq(
            &a.local_handle().options().connection_memory_budget,
            &conn.inner.connection_memory_budget
        ));
    }

    #[test]
    fn reopened_table_shares_the_connection_memory_budget() {
        // open_table threads the same shared budget as create_table.
        let conn = connect_with(
            "memory://",
            ConnectOptions::new().with_connection_memory_budget_bytes(1000),
        )
        .expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        let reopened = conn.open_table("docs").expect("open");

        assert!(Arc::ptr_eq(
            &reopened.local_handle().options().connection_memory_budget,
            &conn.inner.connection_memory_budget
        ));
    }

    /// A table's disk cache charges its background downloads to the connection's budget, the one
    /// its queries use, whether the table was created or opened.
    #[test]
    fn table_disk_cache_downloads_charge_the_connection_memory_budget() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache dir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect_with(
            &uri,
            ConnectOptions::new().with_cache_dir(cache.path().to_path_buf()),
        )
        .expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        let reopened = connect_with(
            &uri,
            ConnectOptions::new().with_cache_dir(cache.path().to_path_buf()),
        )
        .expect("connect again");

        for conn in [&conn, &reopened] {
            let handle = conn.open_table_handle("docs").expect("open");
            let store = handle
                .options()
                .disk_cache
                .as_ref()
                .expect("disk cache attached");
            assert!(Arc::ptr_eq(
                store
                    .fill_memory_budget()
                    .expect("downloads charge a budget"),
                &conn.inner.connection_memory_budget
            ));
        }
    }

    #[test]
    fn duplicate_create_is_already_exists() {
        let conn = connect("memory://").expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("first create");
        let again = conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"));
        assert!(matches!(again, Err(InfinoError::AlreadyExists(_))));
    }

    #[test]
    fn open_missing_is_not_found() {
        let conn = connect("memory://").expect("connect");
        assert!(matches!(
            conn.open_table("nope"),
            Err(InfinoError::NotFound(_))
        ));
    }

    #[test]
    fn invalid_table_name_rejected() {
        let conn = connect("memory://").expect("connect");
        let bad = conn.create_table("has space", schema_id_title(), IndexSpec::new());
        assert!(bad.is_err());
    }

    #[test]
    fn duplicate_column_names_rejected() {
        // Arrow accepts a schema with two fields named `a`, but a table built
        // from it can never be queried — every query fails on the ambiguous
        // column. `create_table` rejects it up front rather than yielding a
        // table that errors on every read.
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("a", DataType::LargeUtf8, true),
        ]));
        let err = conn
            .create_table("dupcol", schema, IndexSpec::new())
            .expect_err("a schema with duplicate column names is rejected");
        assert!(matches!(err, InfinoError::Schema(_)), "got {err:?}");
        assert!(err.to_string().contains("duplicate column name: a"));
    }

    /// A single-column schema whose one column `emb` is a
    /// `FixedSizeList<Float32, dim>` — the vector-column shape.
    fn emb_schema(dim: i32) -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        )]))
    }

    #[test]
    fn vector_index_dim_out_of_range_rejected_at_create() {
        // A vector index's `dim` is validated when the table is created, not
        // deferred to the first append: a `dim` outside the supported range is
        // rejected up front, so a caller can't create a table whose vector
        // column can never be built.
        let conn = connect("memory://").expect("connect");

        // Zero (below the floor) and an oversized dim both fail at create time.
        for dim in [0_i32, 100_000] {
            let spec = IndexSpec::new().vector("emb", dim as usize, Metric::Cosine);
            let err = conn
                .create_table(&format!("v{dim}"), emb_schema(dim), spec)
                .expect_err("an out-of-range vector dim is rejected");
            assert!(matches!(err, InfinoError::Schema(_)), "got {err:?}");
        }
    }

    #[test]
    fn vector_index_dim_within_range_accepted_at_create() {
        // The complement of the rejection test: both inclusive boundaries of
        // the supported range (16 and 4096) are valid dims, so a table with a
        // vector index at either bound is created successfully.
        let conn = connect("memory://").expect("connect");
        for dim in [16_i32, 4096] {
            let spec = IndexSpec::new().vector("emb", dim as usize, Metric::Cosine);
            conn.create_table(&format!("v{dim}"), emb_schema(dim), spec)
                .expect("an in-range vector dim is accepted");
        }
    }

    #[test]
    fn underscore_prefixed_name_rejected() {
        // The `_`-prefixed namespace is reserved for catalog/table
        // internals (`_catalog/`, `_supertable/`).
        let conn = connect("memory://").expect("connect");
        assert!(
            conn.create_table("_catalog", schema_id_title(), IndexSpec::new())
                .is_err()
        );
        assert!(
            conn.create_table("_hidden", schema_id_title(), IndexSpec::new())
                .is_err()
        );
    }

    #[test]
    fn drop_then_recreate_same_name_is_empty() {
        // `drop_table` is logical (leaves bytes in place); a re-create of
        // the same name must yield a FRESH, empty table — not re-open the
        // dropped generation's committed rows.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");

        let first = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        first
            .append(&build_title_batch(&["a lazy sleeping fox"]), None)
            .expect("append");
        assert_eq!(
            n_rows(
                &first
                    .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
                    .expect("search")
            ),
            1
        );

        conn.drop_table("docs", false).expect("drop");

        // Re-create the same name: the old subtree is orphaned, the new
        // table starts empty.
        let second = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("recreate");
        assert_eq!(
            n_rows(
                &second
                    .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
                    .expect("search")
            ),
            0,
            "re-created table must not resurrect the dropped table's rows"
        );
    }

    #[test]
    fn create_without_append_reopens_as_empty_table() {
        // A table created but never appended to is still durably
        // registered in the catalog. Reopening it in a fresh connection
        // (i.e. after a program restart) must succeed and yield an empty
        // table — not fail because no manifest pointer was ever written.
        // The pointer is only written on the first commit, so `create`
        // alone leaves the physical table with a catalog entry but no
        // `_supertable/current`; open must tolerate that the same way
        // `create` does when it probes and finds no pointer.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        {
            let conn = connect(&uri).expect("connect");
            conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
                .expect("create");
            // No append/commit: the manifest pointer is never written.
        }

        // Reopen in a fresh connection, simulating a program restart.
        let conn = connect(&uri).expect("reconnect");
        assert_eq!(conn.list_tables().expect("list"), vec!["docs".to_string()]);
        let docs = conn
            .open_table("docs")
            .expect("open a created-but-empty table");
        assert_eq!(
            n_rows(
                &docs
                    .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
                    .expect("search")
            ),
            0,
            "a created-but-empty table has no hits"
        );
    }

    #[test]
    fn drop_with_purge_reclaims_the_storage_subtree() {
        /// Count regular files under `dir` whose path contains a
        /// component starting with `prefix` (the table's unique
        /// `<name>-<nanos>-<seq>` location).
        fn files_under_location(dir: &Path, prefix: &str) -> usize {
            let mut n = 0;
            let mut stack = vec![dir.to_path_buf()];
            while let Some(d) = stack.pop() {
                let Ok(entries) = fs::read_dir(&d) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path
                        .components()
                        .any(|c| c.as_os_str().to_string_lossy().starts_with(prefix))
                    {
                        n += 1;
                    }
                }
            }
            n
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");

        let table = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        table
            .append(&build_title_batch(&["a lazy sleeping fox"]), None)
            .expect("append");
        assert!(
            files_under_location(dir.path(), "docs-") > 0,
            "committed table must have bytes under its unique location"
        );

        conn.drop_table("docs", true).expect("drop with purge");
        assert!(conn.list_tables().expect("list").is_empty());
        assert_eq!(
            files_under_location(dir.path(), "docs-"),
            0,
            "purge must delete every object under the dropped table's location"
        );
    }

    /// Rows in the common-keyword test's table; [`COMMON_KEYWORD_RARE_EVERY`] decides
    /// which hold the rare value.
    const COMMON_KEYWORD_ROWS: usize = 64;
    /// Every this many rows holds `rare`; the rest hold `common`, far past the share
    /// a keyword value is read from its postings at alone.
    const COMMON_KEYWORD_RARE_EVERY: usize = 8;

    /// Rows in each file of the time-bucket test's table.
    const BUCKET_ROWS: i64 = 30;
    /// Nanoseconds in a second and a minute, for the time-bucket test's timestamps.
    const SECOND_NANOS: i64 = 1_000_000_000;
    const MINUTE_NANOS: i64 = 60 * SECOND_NANOS;

    /// A per-minute (or per-hour, per-second) count of a text match is counted from the index
    /// for the files whose every row falls in one bucket, and scanned for the rest, and equals
    /// the scan's grouping either way.
    #[test]
    fn a_count_by_time_bucket_counts_one_bucket_files_from_the_index() {
        // Per zone (none, UTC and +05:30) of a nanosecond `ts`, and a millisecond `ts` with no
        // zone, a table of five files of BUCKET_ROWS rows, `ts` a timestamp in that zone,
        // `body` full-text, `error` in every third row: the first file's rows within minute 0,
        // the second's within minute 5, the third's across minutes 9 and 10, the fourth's within
        // minute 12 but one `error` row with no `ts`, and the fifth's within minute 20, `error`
        // in its first row alone. One `error` row of the first file is deleted, and the fifth
        // file's only one.
        //  - each unit's grouping of the `error` rows equals the grouping the scan makes over
        //    `ts + 0 seconds`, which the rewrite does not take: a bucket in the column's own
        //    unit, and none for a file whose every match is deleted;
        //  - with no zone or UTC, by minute or hour the plan counts from the index, and by
        //    minute scans the two files it cannot place; by second every file spans buckets;
        //  - in +05:30 the plan never counts from the index: an hour or a day starts at a local
        //    instant.
        // This test pins the counts from the index against the scan's, and which files they take.
        let (conn, _dir) = storage_conn();
        let starts = [
            0,
            5 * MINUTE_NANOS + 10 * SECOND_NANOS,
            9 * MINUTE_NANOS + 45 * SECOND_NANOS,
            12 * MINUTE_NANOS,
            20 * MINUTE_NANOS,
        ];
        // The file whose only `error` row is deleted.
        let all_deleted = starts.len() - 1;
        let rows = |sql: &str| -> Vec<String> {
            conn.query_sql(sql)
                .expect("sql")
                .iter()
                .flat_map(|batch| {
                    (0..batch.num_rows())
                        .map(|i| {
                            (0..batch.num_columns())
                                .map(|c| {
                                    let column =
                                        cast(batch.column(c), &DataType::Utf8).expect("cast");
                                    let column = column.as_string::<i32>();
                                    match column.is_null(i) {
                                        true => "NULL".to_owned(),
                                        false => column.value(i).to_owned(),
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join("|")
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let plan_of = |sql: &str| -> String {
            conn.query_sql(&format!("EXPLAIN {sql}"))
                .expect("explain")
                .iter()
                .flat_map(|batch| {
                    let lines = batch.column(1).as_string::<i32>();
                    (0..lines.len())
                        .map(|i| lines.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        for (name, zone, time_unit, floors) in [
            ("logs_plain", None, TimeUnit::Nanosecond, true),
            ("logs_utc", Some("UTC"), TimeUnit::Nanosecond, true),
            ("logs_ist", Some("+05:30"), TimeUnit::Nanosecond, false),
            ("logs_millis", None, TimeUnit::Millisecond, true),
        ] {
            let ts_type = DataType::Timestamp(time_unit, zone.map(Arc::from));
            let schema = Arc::new(Schema::new(vec![
                Field::new("ts", ts_type.clone(), true),
                Field::new("body", DataType::LargeUtf8, false),
            ]));
            let table = conn
                .create_table(name, Arc::clone(&schema), IndexSpec::new().fts("body"))
                .expect("create");
            for (file, start) in starts.into_iter().enumerate() {
                let ts: Vec<Option<i64>> = (0..BUCKET_ROWS)
                    .map(|row| (file != 3 || row != 3).then_some(start + row * SECOND_NANOS))
                    .collect();
                let bodies: Vec<String> = (0..BUCKET_ROWS)
                    .map(|row| {
                        let error = match file == all_deleted {
                            true => row == 0,
                            false => row % 3 == 0,
                        };
                        match error {
                            true => format!("error f{file} r{row}"),
                            false => format!("ok f{file} r{row}"),
                        }
                    })
                    .collect();
                let ts: ArrayRef =
                    Arc::new(TimestampNanosecondArray::from(ts).with_timezone_opt(zone));
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        cast(&ts, &ts_type).expect("cast"),
                        Arc::new(LargeStringArray::from(
                            bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                        )),
                    ],
                )
                .expect("batch");
                table.append(&batch, None).expect("append");
            }
            for deleted in ["error f0 r3".to_owned(), format!("error f{all_deleted} r0")] {
                table.delete(col("body").eq(lit(deleted))).expect("delete");
            }
            for (unit, counted) in [("minute", floors), ("hour", floors), ("second", false)] {
                let query = |ts: &str| {
                    format!(
                        "SELECT date_trunc('{unit}', {ts}) AS bucket, count(*) AS cnt FROM {name} \
                         WHERE text_match(body, 'error') GROUP BY bucket ORDER BY bucket"
                    )
                };
                let sql = query("ts");
                assert_eq!(
                    rows(&sql),
                    rows(&query("ts + INTERVAL '0' SECOND")),
                    "{sql}"
                );
                let plan = plan_of(&sql);
                assert_eq!(plan.contains("__time_buckets"), counted, "{sql}: {plan}");
                if counted && unit == "minute" {
                    assert!(
                        plan.contains("scans 2 superfiles whose rows span buckets"),
                        "{sql}: {plan}"
                    );
                }
            }
        }
    }

    /// A count by time bucket over a file whose lowest timestamp has no representable minute
    /// start plans, scans that file, and still counts a one-minute file from the index.
    #[test]
    fn a_count_by_time_bucket_scans_a_file_whose_bucket_start_overflows() {
        // A table of two files, `ts` a timestamp, `body` full-text: the first holds `i64::MIN`
        // (`ok`) and one second (`error`), the second two `error` rows within minute 1.
        //  - the per-minute grouping of the `error` rows equals the scan's over
        //    `ts + 0 seconds`, rather than failing to plan on flooring `i64::MIN`;
        //  - the plan counts the second file from the index and scans the first.
        // This test pins a bucket start below `i64::MIN` as a file to scan, not an overflow.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_min",
                Arc::clone(&schema),
                IndexSpec::new().fts("body"),
            )
            .expect("create");
        for (ts, bodies) in [
            (vec![i64::MIN, SECOND_NANOS], ["ok", "error"]),
            (
                vec![MINUTE_NANOS, MINUTE_NANOS + SECOND_NANOS],
                ["error", "error"],
            ),
        ] {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(TimestampNanosecondArray::from(ts)),
                    Arc::new(LargeStringArray::from(bodies.to_vec())),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let query = |ts: &str| {
            format!(
                "SELECT date_trunc('minute', {ts}) AS bucket, count(*) AS cnt FROM logs_min \
                 WHERE text_match(body, 'error') GROUP BY bucket ORDER BY bucket"
            )
        };
        let counts = |sql: &str| -> Vec<(i64, i64)> {
            conn.query_sql(sql)
                .expect("sql")
                .iter()
                .flat_map(|batch| {
                    let buckets = cast(batch.column(0), &DataType::Int64).expect("cast");
                    let buckets = buckets.as_primitive::<Int64Type>().clone();
                    let cnt = batch.column(1).as_primitive::<Int64Type>().clone();
                    (0..batch.num_rows())
                        .map(|i| (buckets.value(i), cnt.value(i)))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let sql = query("ts");
        assert_eq!(counts(&sql), vec![(0, 1), (MINUTE_NANOS, 2)], "{sql}");
        assert_eq!(
            counts(&sql),
            counts(&query("ts + INTERVAL '0' SECOND")),
            "{sql}"
        );
        let plan: String = conn
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain")
            .iter()
            .flat_map(|batch| {
                let lines = batch.column(1).as_string::<i32>();
                (0..lines.len())
                    .map(|i| lines.value(i).to_owned())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(plan.contains("__time_buckets"), "{sql}: {plan}");
        assert!(
            plan.contains("scans 1 superfiles whose rows span buckets"),
            "{sql}: {plan}"
        );
    }

    /// Rows in each file of the spanning time-bucket test.
    const SPANNING_ROWS: i64 = 60;

    /// A count by time bucket over a range-indexed timestamp splits a file whose rows span a few
    /// buckets by the range index, and scans one with a NULL or too many buckets.
    #[test]
    fn a_count_by_time_bucket_splits_a_spanning_file_by_its_range_index() {
        // One table, `ts` a range-indexed timestamp and `body` full-text, of files of
        // SPANNING_ROWS rows evenly apart, `error` every third row:
        //  - within minute 0; across minutes 1–2; across 3–5; across 6–7 with one NULL `ts`;
        //    across 0–20;
        //  - across 9–24 (MAX_SPANNED_BUCKETS) from a nanosecond before minute 10, its `error`
        //    rows on buckets' last values; across 30–44 from minute 30, on buckets' first values;
        //    across 50–66, one bucket too many;
        //  - the last two minutes a timestamp holds, ending at `i64::MAX`.
        // One `error` row is deleted in each of the two- and three-minute files.
        //  - per minute and per hour, the counts equal the scan's over `ts + 0 seconds`;
        //  - the plan counts from the index, scanning only the NULL file and the 21- and
        //    17-minute ones.
        // This test pins the split of a spanning file to the rows' own buckets, at their edges,
        // deletes left out, and the most buckets a file may span.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_spanning",
                Arc::clone(&schema),
                IndexSpec::new().fts("body").range("ts"),
            )
            .expect("create");
        let files: [(i64, i64, Option<i64>); 9] = [
            (0, SECOND_NANOS, None),
            (MINUTE_NANOS + 50 * SECOND_NANOS, SECOND_NANOS, None),
            (3 * MINUTE_NANOS + 40 * SECOND_NANOS, 2 * SECOND_NANOS, None),
            (6 * MINUTE_NANOS + 30 * SECOND_NANOS, SECOND_NANOS, Some(4)),
            (0, 20 * SECOND_NANOS, None),
            (10 * MINUTE_NANOS - 1, 15 * SECOND_NANOS, None),
            (30 * MINUTE_NANOS, 15 * SECOND_NANOS, None),
            (50 * MINUTE_NANOS, 17 * SECOND_NANOS, None),
            (
                i64::MAX - (SPANNING_ROWS - 1) * SECOND_NANOS,
                SECOND_NANOS,
                None,
            ),
        ];
        for (file, (start, step, null_at)) in files.into_iter().enumerate() {
            let ts: Vec<Option<i64>> = (0..SPANNING_ROWS)
                .map(|row| (Some(row) != null_at).then_some(start + row * step))
                .collect();
            let bodies: Vec<String> = (0..SPANNING_ROWS)
                .map(|row| match row % 3 == 0 {
                    true => format!("error f{file} r{row}"),
                    false => format!("ok f{file} r{row}"),
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(TimestampNanosecondArray::from(ts)),
                    Arc::new(LargeStringArray::from(
                        bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        for deleted in ["error f1 r3", "error f1 r30", "error f2 r57"] {
            table.delete(col("body").eq(lit(deleted))).expect("delete");
        }
        let rows = |sql: &str| -> Vec<String> {
            conn.query_sql(sql)
                .expect("sql")
                .iter()
                .flat_map(|batch| {
                    let buckets = cast(batch.column(0), &DataType::Int64).expect("cast");
                    let buckets = buckets.as_primitive::<Int64Type>().clone();
                    let cnt = batch.column(1).as_primitive::<Int64Type>().clone();
                    (0..batch.num_rows())
                        .map(|i| format!("{}:{}", buckets.value(i), cnt.value(i)))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        for unit in ["minute", "hour"] {
            let query = |ts: &str| {
                format!(
                    "SELECT date_trunc('{unit}', {ts}) AS bucket, count(*) AS cnt FROM \
                     logs_spanning WHERE text_match(body, 'error') GROUP BY bucket ORDER BY bucket"
                )
            };
            let sql = query("ts");
            let want = rows(&query("ts + INTERVAL '0' SECOND"));
            assert!(!want.is_empty(), "{sql}");
            assert_eq!(rows(&sql), want, "{sql}");
            let plan: String = conn
                .query_sql(&format!("EXPLAIN {sql}"))
                .expect("explain")
                .iter()
                .flat_map(|batch| {
                    let lines = batch.column(1).as_string::<i32>();
                    (0..lines.len())
                        .map(|i| lines.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert!(plan.contains("__time_buckets"), "{sql}: {plan}");
            if unit == "minute" {
                assert!(
                    plan.contains("scans 3 superfiles whose rows span buckets"),
                    "{sql}: {plan}"
                );
            }
        }
    }

    /// Rows in the round-count test's file, ROUNDS_SPANNING_STEP_NANOS apart, across three
    /// minutes: enough distinct words that its postings and range index lie past the tail of the
    /// file its manifest entry carries, so the count reads them.
    const ROUNDS_SPANNING_ROWS: i64 = 20_000;
    /// The time between the round-count test's rows.
    const ROUNDS_SPANNING_STEP_NANOS: i64 = 9_000_000;
    /// What a superfile's path holds, so the test counts only the file's reads.
    const SUPERFILE_PATH_FRAGMENT: &str = "seg-";
    /// Most rounds of superfile reads the spanning count takes: the selection's postings, and the
    /// buckets' range-index rows, which start with the count and so land beside the postings or,
    /// while the term index is looked up, before them. Read after the selection, they are a third.
    const SPANNING_COUNT_MOST_ROUNDS: usize = 2;

    /// How far apart the files of the time-pruning test lie.
    const LATER_FILE_NANOS: i64 = 10 * MINUTE_NANOS;
    /// The time-pruning test's `ts` filter: the first file's minutes only.
    const FIRST_FILE_WINDOW: &str =
        "ts BETWEEN TIMESTAMP '1970-01-01 00:00:00' AND TIMESTAMP '1970-01-01 00:05:00'";

    /// A table `logs_rounds` in a fresh directory of one file per entry of `starts`, each of
    /// ROUNDS_SPANNING_ROWS rows from its start across three minutes, `ts` range-indexed and
    /// `body` full-text, `error` on every third row; then reopened over storage whose every read
    /// is slowed and logged, with no cache. The connection, its slowed stores, and the directory.
    fn spanning_files_over_slow_storage(
        starts: &[i64],
    ) -> (Connection, Arc<SlowStores>, tempfile::TempDir) {
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_rounds",
                Arc::clone(&schema),
                IndexSpec::new().fts("body").range("ts"),
            )
            .expect("create");
        for &start in starts {
            let ts: Vec<i64> = (0..ROUNDS_SPANNING_ROWS)
                .map(|s| start + s * ROUNDS_SPANNING_STEP_NANOS)
                .collect();
            let bodies: Vec<String> = (0..ROUNDS_SPANNING_ROWS)
                .map(|s| match s % 3 {
                    0 => format!("error s{s}"),
                    _ => format!("ok s{s}"),
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(TimestampNanosecondArray::from(ts)),
                    Arc::new(LargeStringArray::from(
                        bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        drop(conn);
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let slow_conn = connect_with(
            dir.path().to_str().expect("utf8 path"),
            ConnectOptions::new().with_storage_wrapper(move |inner| wrapping.wrap(inner)),
        )
        .expect("connect");
        slow_conn.open_table("logs_rounds").expect("open");
        (slow_conn, stores, dir)
    }

    /// Each minute's count of `error` in `logs_rounds` under `filter` (`and`ed with the text
    /// match), as `minute:count` strings: from the index, or with `scanned` from a scan of each
    /// row's minute, which no index answers.
    fn minute_counts_of_error(conn: &Connection, filter: &str, scanned: bool) -> Vec<String> {
        let minute = match scanned {
            true => "date_trunc('minute', ts + INTERVAL '0' SECOND)",
            false => "date_trunc('minute', ts)",
        };
        let sql = format!(
            "SELECT {minute} AS m, count(*) AS c FROM logs_rounds \
             WHERE text_match(body, 'error') AND {filter} GROUP BY m ORDER BY m"
        );
        conn.query_sql(&sql)
            .expect("sql")
            .iter()
            .flat_map(|batch| {
                let buckets = cast(batch.column(0), &DataType::Int64).expect("cast");
                let buckets = buckets.as_primitive::<Int64Type>().clone();
                let cnt = batch.column(1).as_primitive::<Int64Type>().clone();
                (0..batch.num_rows())
                    .map(|i| format!("{}:{}", buckets.value(i), cnt.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The marks of every store `stores` built so far, to count what is read after them.
    fn store_marks(stores: &SlowStores) -> Vec<(Arc<SlowStorage>, usize)> {
        stores
            .lock()
            .iter()
            .map(|store| (Arc::clone(store), store.log_mark()))
            .collect()
    }

    /// A count by time bucket reads a spanning file's bucket rows beside its selection's postings,
    /// not after them.
    #[test]
    fn a_count_by_time_bucket_reads_bucket_rows_beside_the_postings() {
        // One spanning file, reopened over slowed, logged storage:
        //  - the minute count of `error` equals the scan's over `ts + 0 seconds`;
        //  - the file's reads for the count take at most SPANNING_COUNT_MOST_ROUNDS rounds.
        // This test pins the overlap: read after the selection, the bucket rows are a round of
        // their own, and before that the bucket counts were another.
        let (conn, stores, _dir) = spanning_files_over_slow_storage(&[0]);
        let marks = store_marks(&stores);
        let from_index = minute_counts_of_error(&conn, "true", false);
        // The table's store is the one that read the file.
        let rounds = marks
            .iter()
            .map(|(store, mark)| store.busy_periods_of_since(SUPERFILE_PATH_FRAGMENT, *mark))
            .max()
            .unwrap_or_default();
        assert_eq!(from_index, minute_counts_of_error(&conn, "true", true));
        assert_eq!(from_index.len(), 3, "three minutes: {from_index:?}");
        assert!(
            (1..=SPANNING_COUNT_MOST_ROUNDS).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// A count by time bucket reads nothing of a spanning file its selection rules out.
    #[test]
    fn a_count_by_time_bucket_reads_no_spanning_file_its_selection_rules_out() {
        // Two files, the second LATER_FILE_NANOS after the first, both spanning minutes, reopened
        // over slowed, logged storage; a minute count of `error` within the first file's minutes:
        //  - it equals the scan's;
        //  - it reads one file: the `ts` range rules the second out from its statistics, and its
        //    bucket rows are not read either.
        // This test pins that the bucket rows read beside the selection are those of the files
        // the selection keeps, not of every spanning file in the table.
        let (conn, stores, _dir) = spanning_files_over_slow_storage(&[0, LATER_FILE_NANOS]);
        let marks = store_marks(&stores);
        let from_index = minute_counts_of_error(&conn, FIRST_FILE_WINDOW, false);
        let files_read = marks
            .iter()
            .map(|(store, mark)| store.objects_read_since(SUPERFILE_PATH_FRAGMENT, *mark))
            .max()
            .unwrap_or_default();
        assert_eq!(
            from_index,
            minute_counts_of_error(&conn, FIRST_FILE_WINDOW, true)
        );
        assert_eq!(
            from_index.len(),
            3,
            "the first file's minutes: {from_index:?}"
        );
        assert_eq!(files_read, 1, "the count read the first file only");
    }

    /// Rows in the grouped-rounds test's file: enough distinct words that the postings lie past
    /// the tail of the file its manifest entry carries, so the grouped count reads them.
    const GROUPED_ROUNDS_ROWS: usize = 20_000;
    /// Most rounds of superfile reads the grouped count takes: the selection's postings and both
    /// keys' value postings, read together. Read after the selection, the value postings are a
    /// round of their own, and each key's after the other's another.
    const GROUPED_COUNT_MOST_ROUNDS: usize = 1;
    /// The grouped-rounds test's `sev` values, one to a row in turn; and its `scope` values.
    const GROUPED_SEVERITIES: [&str; 3] = ["ERROR", "INFO", "WARN"];
    const GROUPED_SCOPES: [&str; 4] = ["db", "http", "cache", "queue"];

    /// A grouped count of two `keyword` keys under a `text_match` reads each key's value postings
    /// beside the selection's postings, and the two keys' beside each other.
    #[test]
    fn a_grouped_count_reads_the_value_postings_beside_the_selection() {
        // One file of GROUPED_ROUNDS_ROWS rows, `sev` and `scope` keyword-indexed with a value on
        // every row (a NULL is counted from its row, a read of its own), `body` full-text with a
        // distinct word on every row, reopened over slowed, logged storage, no cache:
        //  - grouped by `sev, scope` under `text_match(body, 'error')`, the groups the rows make,
        //    counted from the postings;
        //  - the file's reads for the count take at most GROUPED_COUNT_MOST_ROUNDS rounds.
        // This test pins the overlap of the selection's reads with the keys' value postings.
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("sev", DataType::LargeUtf8, true),
            Field::new("scope", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_grouped",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts("body")
                    .fts(FtsField::new("sev").analyzer("keyword"))
                    .fts(FtsField::new("scope").analyzer("keyword")),
            )
            .expect("create");
        let all: Vec<usize> = (0..GROUPED_ROUNDS_ROWS).collect();
        let keys = |row: usize| (GROUPED_SEVERITIES[row % 3], GROUPED_SCOPES[row % 4]);
        let body = |row: usize| match row % 3 {
            0 => format!("error s{row}"),
            _ => format!("ok s{row}"),
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    all.iter().map(|&r| keys(r).0).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    all.iter().map(|&r| keys(r).1).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    all.iter().map(|&r| body(r)).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
        drop(conn);
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let slow_conn = connect_with(
            dir.path().to_str().expect("utf8 path"),
            ConnectOptions::new().with_storage_wrapper(move |inner| wrapping.wrap(inner)),
        )
        .expect("connect");
        slow_conn.open_table("logs_grouped").expect("open");
        let sql = "SELECT sev, scope, count(*) FROM logs_grouped \
                   WHERE text_match(body, 'error') GROUP BY sev, scope";
        let marks = store_marks(&stores);
        let groups = group_rows(&slow_conn.query_sql(sql).expect("sql"));
        let rounds = marks
            .iter()
            .map(|(store, mark)| store.busy_periods_of_since(SUPERFILE_PATH_FRAGMENT, *mark))
            .max()
            .unwrap_or_default();
        // Asked after the count, so its plan's own reads are not the count's.
        assert!(grouped_from_postings(&slow_conn, sql), "{sql}");
        let expected = expected_groups(
            &all,
            |row| row.is_multiple_of(3),
            |row| {
                let (sev, scope) = keys(row);
                vec![Some(sev.to_string()), Some(scope.to_string())]
            },
        );
        assert_eq!(groups, expected);
        assert!(
            (1..=GROUPED_COUNT_MOST_ROUNDS).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// Rows in the complemented-value test's table: enough that the common value's postings are
    /// a large share of what the grouped count would read for it.
    const COMPLEMENT_ROWS: usize = 60_000;
    /// One row in this many holds `error`, the selection the complemented-value test counts.
    const COMPLEMENT_SELECTED_EVERY: usize = 7;
    /// One run of three rows in this many holds a rare severity; the rest hold the common one.
    const COMPLEMENT_RARE_EVERY: usize = 10;
    /// The common severity, and the rare ones the runs hold in turn. The common one sorts last,
    /// so its postings follow the others' and a read of theirs does not span it.
    const COMPLEMENT_COMMON: &str = "WARN";
    const COMPLEMENT_RARE: [&str; 3] = ["DEBUG", "ERROR", "INFO"];
    /// The row `sev_n` holds a NULL on: one the selection does not hold.
    const COMPLEMENT_NULL_ROW: usize = 1;
    /// Rows deleted from the start of the table for the last comparison, so the file is read in
    /// rows rather than in its index's ids.
    const COMPLEMENT_DELETED: usize = 500;

    /// The complemented-value test's row `row`: its `sev`, `sev_n`, `scope` and body.
    fn complement_row(row: usize) -> (&'static str, Option<&'static str>, &'static str, String) {
        let sev = match (row / 3).is_multiple_of(COMPLEMENT_RARE_EVERY) {
            true => COMPLEMENT_RARE[row % COMPLEMENT_RARE.len()],
            false => COMPLEMENT_COMMON,
        };
        let sev_n = (row != COMPLEMENT_NULL_ROW).then_some(sev);
        let scope = GROUPED_SCOPES[row % GROUPED_SCOPES.len()];
        let body = match row.is_multiple_of(COMPLEMENT_SELECTED_EVERY) {
            true => format!("error s{row}"),
            false => format!("ok s{row}"),
        };
        (sev, sev_n, scope, body)
    }

    /// Bytes of superfiles `stores` read since `marks`.
    fn superfile_bytes_since(marks: &[(Arc<SlowStorage>, usize)]) -> u64 {
        marks
            .iter()
            .flat_map(|(store, mark)| store.reads_of_since(SUPERFILE_PATH_FRAGMENT, *mark))
            .map(|(_, range)| range.map_or(u64::MAX, |range| range.end - range.start))
            .sum()
    }

    /// A grouped count leaves its common value's postings unread where every row holds a listed
    /// value, and counts that value as the selection's rows no other value holds.
    #[test]
    fn a_grouped_count_reads_no_postings_of_a_value_every_other_row_holds() {
        // One file of COMPLEMENT_ROWS rows: `sev` keyword-indexed with a value on every row,
        // mostly COMPLEMENT_COMMON; `sev_n` the same values but a NULL on a row the selection
        // does not hold; `scope` keyword-indexed; `body` full-text, `error` on every
        // COMPLEMENT_SELECTED_EVERY-th row. Over slowed, logged storage keeping only metadata,
        // after a warm-up that keeps each reader's metadata:
        //  - grouped by `sev`, by `sev_n`, and by `sev, scope` under `text_match(body, 'error')`,
        //    each counted from the postings and equal to a scan's grouping of `sev || ''`;
        //  - the count by `sev` reads under half of the bytes the count by `sev_n` reads, which
        //    the NULL makes read the common value's postings; both in one round;
        //  - after COMPLEMENT_DELETED rows are deleted, the groupings still equal the scan's.
        // This test pins the common value read as the complement of the others.
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("sev", DataType::LargeUtf8, false),
            Field::new("sev_n", DataType::LargeUtf8, true),
            Field::new("scope", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_complement",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts("body")
                    .fts(FtsField::new("sev").analyzer("keyword"))
                    .fts(FtsField::new("sev_n").analyzer("keyword"))
                    .fts(FtsField::new("scope").analyzer("keyword")),
            )
            .expect("create");
        let rows: Vec<_> = (0..COMPLEMENT_ROWS).map(complement_row).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    rows.iter().map(|row| row.0).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    rows.iter().map(|row| row.1).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    rows.iter().map(|row| row.2).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    rows.iter().map(|row| row.3.as_str()).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
        drop(table);
        drop(conn);
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let slow_conn = connect_with(
            dir.path().to_str().expect("utf8 path"),
            ConnectOptions::new()
                .with_keep_between_queries(KeepBetweenQueries::Metadata)
                .with_storage_wrapper(move |inner| wrapping.wrap(inner)),
        )
        .expect("connect");
        slow_conn.open_table("logs_complement").expect("open");
        let grouped = |keys: &str| {
            format!(
                "SELECT {keys}, count(*) FROM logs_complement \
                 WHERE text_match(body, 'error') GROUP BY {keys}"
            )
        };
        let scanned = |keys: &[&str]| {
            let exprs: Vec<String> = keys.iter().map(|key| format!("{key} || ''")).collect();
            let exprs = exprs.join(", ");
            format!(
                "SELECT {exprs}, count(*) FROM logs_complement \
                 WHERE text_match(body, 'error') GROUP BY {exprs}"
            )
        };
        let sorted = |batches: &[RecordBatch]| {
            let mut groups = group_rows(batches);
            groups.sort();
            groups
        };
        // Each reader keeps its metadata before the measured counts run.
        slow_conn.query_sql(&grouped("scope")).expect("warm-up sql");
        let mut bytes = Vec::new();
        for keys in [&["sev"][..], &["sev_n"], &["sev", "scope"]] {
            let sql = grouped(&keys.join(", "));
            let marks = store_marks(&stores);
            let groups = sorted(&slow_conn.query_sql(&sql).expect("sql"));
            let rounds = marks
                .iter()
                .map(|(store, mark)| store.busy_periods_of_since(SUPERFILE_PATH_FRAGMENT, *mark))
                .max()
                .unwrap_or_default();
            bytes.push(superfile_bytes_since(&marks));
            assert!(grouped_from_postings(&slow_conn, &sql), "{sql}");
            assert_eq!(
                groups,
                sorted(&slow_conn.query_sql(&scanned(keys)).expect("scan")),
                "{sql}"
            );
            assert_eq!(rounds, 1, "{sql}: the file's reads took {rounds} rounds");
        }
        assert!(
            bytes[0] * 2 < bytes[1],
            "by `sev` read {} bytes, by `sev_n` {}",
            bytes[0],
            bytes[1]
        );
        let table = slow_conn.open_table("logs_complement").expect("open");
        let deleted = table
            .delete(
                col("body").in_list(
                    (0..COMPLEMENT_DELETED)
                        .map(|row| lit(complement_row(row).3))
                        .collect(),
                    false,
                ),
            )
            .expect("delete");
        assert_eq!(deleted.n_tombstoned(), COMPLEMENT_DELETED);
        for keys in [&["sev"][..], &["sev", "scope"]] {
            let sql = grouped(&keys.join(", "));
            assert!(grouped_from_postings(&slow_conn, &sql), "{sql}");
            assert_eq!(
                sorted(&slow_conn.query_sql(&sql).expect("sql")),
                sorted(&slow_conn.query_sql(&scanned(keys)).expect("scan")),
                "{sql} after deletes"
            );
        }
    }

    /// Rows in the ranked-search round tests' table: enough that its postings, page index and id
    /// sidecar lie past the tail of the file its manifest entry carries.
    const RANKED_ROUNDS_ROWS: usize = 200_000;
    /// Appends the reordered ranked-search table merges, so its rows' `_id` are not its row
    /// order and resolving them reads the id sidecar.
    const RANKED_ROUNDS_APPENDS: usize = 4;
    /// Hits each ranked search of the round tests asks for.
    const RANKED_ROUNDS_HITS: usize = 10;
    /// Most rounds of superfile reads a prefix search whose rows are read takes on the single
    /// file: the search with its page index beside it, then the rows. The page index read after
    /// the search is a third.
    const PREFIX_ROWS_MOST_ROUNDS: usize = 2;
    /// Most rounds of superfile reads an `_id`-only ranked search takes on the merged file: the
    /// term's dictionary, its postings with the id directory beside them, then the hits' id
    /// blocks. The directory read after the postings is a fourth.
    const RANKED_IDS_MOST_ROUNDS: usize = 3;
    /// Rows the three-term ranked search of the round tests matches: one per term.
    const RANKED_TERMS_HITS: usize = 3;
    /// Most rounds of superfile reads a ranked search of rare terms takes on the appended file
    /// when no floor names candidates: their postings, located by the term index, with the length
    /// array beside them. The array read after the postings is a second.
    const RANKED_TERMS_MOST_ROUNDS: usize = 1;
    /// Rows of the ranked-rows test that hold `error` a number of times of their own.
    const RANKED_DISTINCT_ROWS: usize = 20;
    /// Most rounds of superfile reads a SQL search for rows takes on the merged file: the
    /// term's postings, the doc-id map's pages for the hits, then their rows. The hits' ids
    /// read before their rows are a fourth.
    const RANKED_ROWS_MOST_ROUNDS: usize = 3;
    /// Rows of the phrase-count round test: enough that its phrase's words take the long form,
    /// whose positions lie apart from their postings.
    const PHRASE_ROUNDS_ROWS: usize = 30_000;
    /// Most rounds of superfile reads the phrase count takes: its members' postings with their
    /// positions beside them. The positions read after the postings are a second.
    const PHRASE_ROUNDS_MOST: usize = 1;
    /// Rows of the grouped-lookup test: enough distinct words that its term index's slices are
    /// past the size read whole.
    const GROUPED_LOOKUP_ROWS: usize = 30_000;
    /// Spreads each row's second word over many values, so no two rows share it.
    const GROUPED_LOOKUP_SPREAD: usize = 7919;
    /// Most rounds of term-index slice reads the grouped count takes: its own terms and the
    /// values it groups by, beside the equality's value frequency. Looked up after, they are a
    /// second.
    const GROUPED_LOOKUP_MOST_ROUNDS: usize = 1;
    /// What a term index slice's path holds.
    const TERM_INDEX_SLICE_FRAGMENT: &str = "term-index/slice";
    /// Most rounds of superfile reads a ranked search under a keyword `WHERE` takes on the
    /// appended file: the `WHERE`'s postings with the search's postings and length array beside
    /// them, then the hits' rows. The search's reads after the `WHERE`'s are a third.
    const RANKED_SCOPED_MOST_ROUNDS: usize = 2;
    /// Rows of the file the scoped read-ahead test appends, every one in the scope and holding
    /// none of the search's terms.
    const SCOPED_SPARE_ROWS: usize = 50_000;

    /// A table `logs_ranked` in a fresh directory of RANKED_ROUNDS_ROWS rows, `body` full-text
    /// with `error` on every third row and a distinct word on each, and `svc` a plain column:
    /// one file, or RANKED_ROUNDS_APPENDS appends merged into one reordered file.
    fn ranked_rounds_table(merged: bool) -> tempfile::TempDir {
        ranked_rounds_table_indexed(merged, IndexSpec::new().fts("body"))
    }

    /// [`ranked_rounds_table`] indexed as `spec` says.
    fn ranked_rounds_table_indexed(merged: bool, spec: IndexSpec) -> tempfile::TempDir {
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("svc", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table("logs_ranked", Arc::clone(&schema), spec)
            .expect("create");
        let all: Vec<usize> = (0..RANKED_ROUNDS_ROWS).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    all.iter()
                        .map(|&r| format!("svc{}", r % 7))
                        .collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    all.iter()
                        .map(|&r| match r % 3 {
                            0 => format!("error s{r}"),
                            _ => format!("ok s{r}"),
                        })
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        if !merged {
            table.append(&batch, None).expect("append");
            return dir;
        }
        let part = RANKED_ROUNDS_ROWS / RANKED_ROUNDS_APPENDS;
        for at in 0..RANKED_ROUNDS_APPENDS {
            table
                .append(&batch.slice(at * part, part), None)
                .expect("append");
        }
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let files = table
            .local_handle()
            .reader()
            .expect("reader")
            .n_superfiles();
        assert_eq!(files, 1, "the compaction merged every file");
        dir
    }

    /// `sql`'s rows over `dir`'s `logs_ranked`, reopened over slowed, logged storage with no
    /// cache, and the most rounds of superfile reads any store took for it.
    fn ranked_rounds_of(dir: &tempfile::TempDir, sql: &str) -> (Vec<RecordBatch>, usize) {
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let conn = connect_with(
            dir.path().to_str().expect("utf8 path"),
            ConnectOptions::new().with_storage_wrapper(move |inner| wrapping.wrap(inner)),
        )
        .expect("connect");
        conn.open_table("logs_ranked").expect("open");
        let marks = store_marks(&stores);
        let batches = conn.query_sql(sql).expect("sql");
        let rounds = marks
            .iter()
            .map(|(store, mark)| store.busy_periods_of_since(SUPERFILE_PATH_FRAGMENT, *mark))
            .max()
            .unwrap_or_default();
        (batches, rounds)
    }

    /// A SQL prefix search whose rows are read reads each file's page index beside the search,
    /// not after it.
    #[test]
    fn a_sql_prefix_search_reads_the_page_index_beside_it() {
        // One file of RANKED_ROUNDS_ROWS rows, searched cold for the prefix `err` with `svc`
        // read:
        //  - RANKED_ROUNDS_HITS rows, each a row holding `error`;
        //  - the file's reads take at most PREFIX_ROWS_MOST_ROUNDS rounds.
        // This test pins the SQL search passing on that rows follow it.
        let dir = ranked_rounds_table(false);
        let sql = format!(
            "SELECT svc, body FROM bm25_search_prefix('logs_ranked', 'body', 'err', \
             {RANKED_ROUNDS_HITS})"
        );
        let (batches, rounds) = ranked_rounds_of(&dir, &sql);
        let bodies: Vec<String> = batches
            .iter()
            .flat_map(|batch| {
                let body = batch.column(1).as_string::<i64>();
                (0..batch.num_rows())
                    .map(|i| body.value(i).to_string())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(bodies.len(), RANKED_ROUNDS_HITS);
        assert!(
            bodies.iter().all(|body| body.starts_with("error ")),
            "{bodies:?}"
        );
        assert!(
            (1..=PREFIX_ROWS_MOST_ROUNDS).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// A ranked search for `_id` alone reads the id sidecar's directory beside its postings, so
    /// resolving the hits reads only their blocks after them.
    #[test]
    fn a_ranked_search_reads_the_id_directory_beside_its_postings() {
        // RANKED_ROUNDS_APPENDS appends merged into one reordered file, so its rows' `_id` come
        // from the id sidecar, searched for `error` with `_id` alone:
        //  - the ids equal the same search's over a warm connection;
        //  - the file's reads, searched cold, take at most RANKED_IDS_MOST_ROUNDS rounds.
        // This test pins the search's read of the id directory ahead of the resolve that needs it.
        let dir = ranked_rounds_table(true);
        let sql = format!(
            "SELECT _id FROM bm25_search('logs_ranked', 'body', 'error', {RANKED_ROUNDS_HITS}) \
             ORDER BY _id"
        );
        let ids = |batches: &[RecordBatch]| -> Vec<i128> {
            batches
                .iter()
                .flat_map(|batch| {
                    let ids = batch.column(0).as_primitive::<Decimal128Type>();
                    (0..batch.num_rows())
                        .map(|i| ids.value(i))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let (batches, rounds) = ranked_rounds_of(&dir, &sql);
        let warm = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        warm.open_table("logs_ranked").expect("open");
        let expected = ids(&warm.query_sql(&sql).expect("sql"));
        assert_eq!(expected.len(), RANKED_ROUNDS_HITS);
        assert_eq!(ids(&batches), expected);
        assert!(
            (1..=RANKED_IDS_MOST_ROUNDS).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// A ranked search of several terms that starts with no floor to name candidates by reads the
    /// file's length array beside its postings, not after them.
    #[test]
    fn a_ranked_search_with_no_floor_yet_reads_the_norms_beside_its_postings() {
        // One appended file of RANKED_ROUNDS_ROWS rows, searched cold for three terms each in one
        // row, fewer than the hits asked for, so no floor is ever published:
        //  - the three rows' `_id`s, equal to a warm connection's;
        //  - the file's reads take at most RANKED_TERMS_MOST_ROUNDS rounds.
        // This test pins the length array's read beside the postings when candidate norms cannot
        // apply.
        let dir = ranked_rounds_table(false);
        let sql = format!(
            "SELECT _id FROM bm25_search('logs_ranked', 'body', 's3 s5 s7', {RANKED_ROUNDS_HITS}, \
             'or') ORDER BY _id"
        );
        let ids = |batches: &[RecordBatch]| -> Vec<i128> {
            batches
                .iter()
                .flat_map(|batch| {
                    let ids = batch.column(0).as_primitive::<Decimal128Type>();
                    (0..batch.num_rows())
                        .map(|i| ids.value(i))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let (batches, rounds) = ranked_rounds_of(&dir, &sql);
        let warm = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        warm.open_table("logs_ranked").expect("open");
        let expected = ids(&warm.query_sql(&sql).expect("sql"));
        assert_eq!(expected.len(), RANKED_TERMS_HITS);
        assert_eq!(ids(&batches), expected);
        assert!(
            (1..=RANKED_TERMS_MOST_ROUNDS).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// A ranked search under a `WHERE` its index bounds reads the search's postings and length
    /// array while the `WHERE` reads its own, not after.
    #[test]
    fn a_scoped_ranked_search_reads_its_postings_beside_its_scope() {
        // One appended file of RANKED_ROUNDS_ROWS rows, `svc` keyword-indexed, searched cold for
        // `error` where `svc = 'svc3'`:
        //  - RANKED_ROUNDS_HITS rows, each holding `error` and `svc3`, equal to a warm
        //    connection's;
        //  - the file's reads take at most RANKED_SCOPED_MOST_ROUNDS rounds.
        // This test pins the search's reads ahead of the scope that admits its rows.
        let dir = ranked_rounds_table_indexed(
            false,
            IndexSpec::new()
                .fts("body")
                .fts(FtsField::new("svc").analyzer("keyword")),
        );
        let sql = format!(
            "SELECT _id, svc, body FROM bm25_search('logs_ranked', 'body', 'error', \
             {RANKED_ROUNDS_HITS}) WHERE svc = 'svc3' ORDER BY _id"
        );
        let rows = |batches: &[RecordBatch]| -> Vec<(i128, String, String)> {
            batches
                .iter()
                .flat_map(|batch| {
                    let ids = batch.column(0).as_primitive::<Decimal128Type>();
                    let svc = batch.column(1).as_string::<i64>();
                    let body = batch.column(2).as_string::<i64>();
                    (0..batch.num_rows())
                        .map(|i| {
                            (
                                ids.value(i),
                                svc.value(i).to_owned(),
                                body.value(i).to_owned(),
                            )
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let (batches, rounds) = ranked_rounds_of(&dir, &sql);
        let warm = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        warm.open_table("logs_ranked").expect("open");
        let expected = rows(&warm.query_sql(&sql).expect("sql"));
        assert_eq!(expected.len(), RANKED_ROUNDS_HITS);
        assert!(
            expected
                .iter()
                .all(|(_, svc, body)| svc == "svc3" && body.starts_with("error ")),
            "{expected:?}"
        );
        assert_eq!(rows(&batches), expected);
        assert!(
            (1..=RANKED_SCOPED_MOST_ROUNDS).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// A ranked search under a `WHERE` reads ahead nothing of a file holding none of its terms,
    /// which the search never opens.
    #[test]
    fn a_scoped_ranked_search_reads_nothing_ahead_of_a_file_without_its_terms() {
        // The scoped search's table, `svc` keyword-indexed, with a second appended file of
        // SCOPED_SPARE_ROWS `svc3` rows whose bodies hold neither `error` nor `s3`, searched
        // cold for each where `svc = 'svc3'`:
        //  - the rows equal a warm connection's, each holding the term and `svc3`;
        //  - the second file's reads come to fewer bytes than it has rows: its length array,
        //    a byte a row, is not read.
        // This test pins the read ahead of a search's scope to the files the search opens.
        let dir = ranked_rounds_table_indexed(
            false,
            IndexSpec::new()
                .fts("body")
                .fts(FtsField::new("svc").analyzer("keyword")),
        );
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let table = conn.open_table("logs_ranked").expect("open");
        let schema = table.schema();
        let spare = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeStringArray::from(vec!["svc3"; SCOPED_SPARE_ROWS])),
                Arc::new(LargeStringArray::from(
                    (0..SCOPED_SPARE_ROWS)
                        .map(|r| format!("quiet q{r}"))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        table.append(&spare, None).expect("append");
        let spare_name = table
            .local_handle()
            .reader()
            .expect("reader")
            .manifest()
            .superfiles
            .iter()
            .max_by_key(|entry| entry.id_min)
            .expect("a file")
            .uri
            .storage_path();
        let spare_file = spare_name
            .rsplit('/')
            .next()
            .expect("a file name")
            .to_owned();
        let rows = |batches: &[RecordBatch]| -> Vec<(i128, String)> {
            batches
                .iter()
                .flat_map(|batch| {
                    let ids = batch.column(0).as_primitive::<Decimal128Type>();
                    let body = batch.column(1).as_string::<i64>();
                    (0..batch.num_rows())
                        .map(|i| (ids.value(i), body.value(i).to_owned()))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        for term in ["error", "s3"] {
            let sql = format!(
                "SELECT _id, body FROM bm25_search('logs_ranked', 'body', '{term}', \
                 {RANKED_ROUNDS_HITS}) WHERE svc = 'svc3' ORDER BY _id"
            );
            let stores = Arc::new(SlowStores::default());
            let wrapping = Arc::clone(&stores);
            let cold = connect_with(
                dir.path().to_str().expect("utf8 path"),
                ConnectOptions::new().with_storage_wrapper(move |inner| wrapping.wrap(inner)),
            )
            .expect("connect");
            cold.open_table("logs_ranked").expect("open");
            let marks = store_marks(&stores);
            let got = rows(&cold.query_sql(&sql).expect("sql"));
            let reads: Vec<(String, Option<Range<u64>>)> = marks
                .iter()
                .flat_map(|(store, mark)| store.reads_of_since(&spare_file, *mark))
                .collect();
            let spare_bytes: u64 = reads
                .iter()
                .map(|(_, range)| range.as_ref().map_or(u64::MAX, |r| r.end - r.start))
                .fold(0, u64::saturating_add);
            let expected = rows(&conn.query_sql(&sql).expect("sql"));
            assert!(!expected.is_empty(), "{term}");
            assert!(
                expected
                    .iter()
                    .all(|(_, body)| body.split(' ').any(|w| w == term)),
                "{term}: {expected:?}"
            );
            assert_eq!(got, expected, "{term}");
            assert!(
                spare_bytes < SCOPED_SPARE_ROWS as u64,
                "{term}: the second file read {spare_bytes} bytes: {reads:?}"
            );
        }
    }

    /// A grouped count under a `keyword` equality looks up its own terms, and the values it
    /// groups by, beside the equality's value frequency: one round of term-index reads, where
    /// the frequency's lookup and the plan's were two.
    #[test]
    fn a_grouped_count_looks_up_its_terms_beside_the_value_frequencies() {
        // GROUPED_LOOKUP_ROWS rows, `svc` and `sev` keyword-indexed and `body` full-text under
        // `split_by_non_alpha`, which `text_match` is bound to only when the statement is
        // analyzed, each body holding words no other row holds, so the term index's slices are
        // read by range;
        // `error` on every third row. Counted cold per `sev` where `svc = 'svc3'` and the body
        // holds `error`:
        //  - the counts equal a warm connection's, and sum to the rows the filter holds;
        //  - the term index's slices are read in at most GROUPED_LOOKUP_MOST_ROUNDS rounds.
        // This test pins the statement's lookups made beside the planning ones.
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("svc", DataType::LargeUtf8, false),
            Field::new("sev", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_grouped",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts(FtsField::new("body").analyzer("split_by_non_alpha"))
                    .fts(FtsField::new("svc").analyzer("keyword"))
                    .fts(FtsField::new("sev").analyzer("keyword")),
            )
            .expect("create");
        let rows: Vec<usize> = (0..GROUPED_LOOKUP_ROWS).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    rows.iter()
                        .map(|&r| format!("svc{}", r % 7))
                        .collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    rows.iter()
                        .map(|&r| format!("sev{}", r % 3))
                        .collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    rows.iter()
                        .map(|&r| match r % 3 {
                            0 => format!("error w{r} x{}", r * GROUPED_LOOKUP_SPREAD),
                            _ => format!("ok w{r} x{}", r * GROUPED_LOOKUP_SPREAD),
                        })
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
        drop(table);
        drop(conn);
        let sql = "SELECT sev, count(*) AS n FROM logs_grouped WHERE svc = 'svc3' \
                   AND text_match(body, 'error') GROUP BY sev ORDER BY sev";
        let counts = |batches: &[RecordBatch]| -> Vec<(String, i64)> {
            batches
                .iter()
                .flat_map(|batch| {
                    let sev = batch.column(0).as_string::<i64>();
                    let n = batch.column(1).as_primitive::<Int64Type>();
                    (0..batch.num_rows())
                        .map(|i| (sev.value(i).to_owned(), n.value(i)))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let cold = connect_with(
            dir.path().to_str().expect("utf8 path"),
            ConnectOptions::new().with_storage_wrapper(move |inner| wrapping.wrap(inner)),
        )
        .expect("connect");
        cold.open_table("logs_grouped").expect("open");
        let marks = store_marks(&stores);
        let got = counts(&cold.query_sql(sql).expect("sql"));
        let rounds = marks
            .iter()
            .map(|(store, mark)| store.busy_periods_of_since(TERM_INDEX_SLICE_FRAGMENT, *mark))
            .max()
            .unwrap_or_default();
        let warm = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        warm.open_table("logs_grouped").expect("open");
        let expected = counts(&warm.query_sql(sql).expect("sql"));
        let held = rows.iter().filter(|&&r| r % 7 == 3 && r % 3 == 0).count() as i64;
        assert_eq!(expected.iter().map(|(_, n)| n).sum::<i64>(), held);
        assert_eq!(got, expected);
        assert!(
            (1..=GROUPED_LOOKUP_MOST_ROUNDS).contains(&rounds),
            "the term index's slices took {rounds} rounds"
        );
    }

    /// A phrase count reads its members' positions beside their postings, where the term index
    /// says where they sit, not after the postings' headers name them.
    #[test]
    fn a_phrase_count_reads_its_positions_beside_its_postings() {
        // One appended file of PHRASE_ROUNDS_ROWS rows, `body` full-text with positions, `error
        // in` on every third row and `ok in` on the rest, each with a word of its own; counted
        // cold for the phrase `"error in"`:
        //  - the count is the rows holding the phrase, equal to a warm connection's;
        //  - the file's reads take at most PHRASE_ROUNDS_MOST rounds.
        // This test pins the positions read beside the postings.
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let table = conn
            .create_table(
                "logs_phrase",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("body").positions(true)),
            )
            .expect("create");
        let rows: Vec<usize> = (0..PHRASE_ROUNDS_ROWS).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(LargeStringArray::from(
                rows.iter()
                    .map(|&r| match r % 3 {
                        0 => format!("error in s{r}"),
                        _ => format!("ok in s{r}"),
                    })
                    .collect::<Vec<_>>(),
            ))],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
        drop(table);
        drop(conn);
        let sql = "SELECT count(*) FROM logs_phrase WHERE text_match(body, '\"error in\"')";
        let count = |batches: &[RecordBatch]| -> i64 {
            batches[0].column(0).as_primitive::<Int64Type>().value(0)
        };
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let cold = connect_with(
            dir.path().to_str().expect("utf8 path"),
            ConnectOptions::new().with_storage_wrapper(move |inner| wrapping.wrap(inner)),
        )
        .expect("connect");
        cold.open_table("logs_phrase").expect("open");
        let marks = store_marks(&stores);
        let got = count(&cold.query_sql(sql).expect("sql"));
        let rounds = marks
            .iter()
            .map(|(store, mark)| store.busy_periods_of_since(SUPERFILE_PATH_FRAGMENT, *mark))
            .max()
            .unwrap_or_default();
        let warm = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        warm.open_table("logs_phrase").expect("open");
        let expected = count(&warm.query_sql(sql).expect("sql"));
        assert_eq!(
            expected,
            rows.iter().filter(|&&r| r % 3 == 0).count() as i64
        );
        assert_eq!(got, expected);
        assert!(
            (1..=PHRASE_ROUNDS_MOST).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// A SQL search whose hits tie across files returns the rows the table API returns, in its
    /// order: ties go by `_id`, whether a hit sits in a merged file whose ids are stored or in an
    /// appended one, at a cut inside the ties and past the last hit.
    #[test]
    fn a_ranked_search_with_ties_across_files_orders_them_as_the_table_api_does() {
        // TIES_MERGED_APPENDS appends merged into one reordered file, then TIES_LATER_APPENDS more
        // left as they are; every row `error sN` or `ok sN`, so every hit of `error` scores the
        // same. For k of TIES_CUT_HITS and TIES_PAST_HITS, the SQL search's bodies equal the
        // table API's, which resolves every hit's `_id`. This test pins the SQL search resolving
        // `_id`s only for tied hits: a tie it ordered without one would differ.
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let table = conn
            .create_table(
                "logs_ties",
                Arc::clone(&schema),
                IndexSpec::new().fts("body"),
            )
            .expect("create");
        let append = |from: usize| {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(LargeStringArray::from(
                    (from..from + TIES_ROWS_PER_APPEND)
                        .map(|r| match r % 3 {
                            0 => format!("error s{r}"),
                            _ => format!("ok s{r}"),
                        })
                        .collect::<Vec<_>>(),
                ))],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        };
        for at in 0..TIES_MERGED_APPENDS {
            append(at * TIES_ROWS_PER_APPEND);
        }
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        for at in TIES_MERGED_APPENDS..TIES_MERGED_APPENDS + TIES_LATER_APPENDS {
            append(at * TIES_ROWS_PER_APPEND);
        }
        let bodies = |batches: &[RecordBatch]| -> Vec<String> {
            batches
                .iter()
                .flat_map(|batch| {
                    let body = batch.column(0).as_string::<i64>();
                    (0..batch.num_rows())
                        .map(|i| body.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        for k in [TIES_CUT_HITS, TIES_PAST_HITS] {
            let sql = format!("SELECT body FROM bm25_search('logs_ties', 'body', 'error', {k})");
            let got = bodies(&conn.query_sql(&sql).expect("sql"));
            let want = bodies(
                &table
                    .bm25_search(
                        "body",
                        "error",
                        k,
                        Bm25SearchOptions::new(),
                        Some(&["body"]),
                    )
                    .expect("bm25_search"),
            );
            assert!(!want.is_empty(), "{sql}: hits");
            assert!(want.iter().all(|b| b.starts_with("error ")), "{want:?}");
            assert_eq!(got, want, "{sql}");
        }
    }

    /// A SQL search for rows, not `_id`, on a merged file whose ids are stored reads no id
    /// before its rows: hits of distinct scores need no `_id` to order them.
    #[test]
    fn a_ranked_search_for_rows_reads_no_ids_before_them() {
        // RANKED_ROUNDS_APPENDS appends of RANKED_ROUNDS_ROWS rows merged into one reordered file;
        // rows 0 to RANKED_DISTINCT_ROWS - 1 hold `error` once more each than the one before, so
        // the best RANKED_ROUNDS_HITS hits of `error` score apart. Searched cold for `svc` and
        // `body`:
        //  - the rows hold `error` and equal a warm connection's, best first;
        //  - the file's reads take at most RANKED_ROWS_MOST_ROUNDS rounds.
        // This test pins the search resolving no `_id` for hits it orders without one.
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("svc", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_ranked",
                Arc::clone(&schema),
                IndexSpec::new().fts("body"),
            )
            .expect("create");
        let all: Vec<usize> = (0..RANKED_ROUNDS_ROWS).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    all.iter()
                        .map(|&r| format!("svc{}", r % 7))
                        .collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    all.iter()
                        .map(|&r| match r < RANKED_DISTINCT_ROWS {
                            true => format!("{}s{r}", "error ".repeat(r + 1)),
                            false if r % 3 == 0 => format!("error s{r}"),
                            false => format!("ok s{r}"),
                        })
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        let part = RANKED_ROUNDS_ROWS / RANKED_ROUNDS_APPENDS;
        for at in 0..RANKED_ROUNDS_APPENDS {
            table
                .append(&batch.slice(at * part, part), None)
                .expect("append");
        }
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        drop(table);
        drop(conn);
        let sql = format!(
            "SELECT svc, body FROM bm25_search('logs_ranked', 'body', 'error', \
             {RANKED_ROUNDS_HITS})"
        );
        let bodies = |batches: &[RecordBatch]| -> Vec<String> {
            batches
                .iter()
                .flat_map(|batch| {
                    let body = batch.column(1).as_string::<i64>();
                    (0..batch.num_rows())
                        .map(|i| body.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let (batches, rounds) = ranked_rounds_of(&dir, &sql);
        let warm = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        warm.open_table("logs_ranked").expect("open");
        let expected = bodies(&warm.query_sql(&sql).expect("sql"));
        assert_eq!(expected.len(), RANKED_ROUNDS_HITS);
        assert!(
            expected.iter().all(|body| body.starts_with("error ")),
            "{expected:?}"
        );
        assert_eq!(bodies(&batches), expected);
        assert!(
            (1..=RANKED_ROWS_MOST_ROUNDS).contains(&rounds),
            "the file's reads took {rounds} rounds"
        );
    }

    /// Files merged into the reordered spanning file, rows in each (together past the 4,096
    /// documents a merge reorders above), and the time between rows.
    const MERGED_SPANNING_FILES: i64 = 4;
    const MERGED_SPANNING_ROWS: i64 = 1_100;
    const MERGED_SPANNING_STEP_NANOS: i64 = SECOND_NANOS / 32;

    /// A count by time bucket splits a merged file, whose documents are stored out of row order,
    /// by the rows its range index holds in each bucket.
    #[test]
    fn a_count_by_time_bucket_splits_a_merged_file_in_rows() {
        // One table, `ts` a range-indexed timestamp and `body` full-text, of
        // MERGED_SPANNING_FILES appends of MERGED_SPANNING_ROWS rows, interleaved
        // MERGED_SPANNING_STEP_NANOS apart, `error` on rows of differing lengths, then merged into one
        // file across minutes 0–2 with nothing deleted.
        //  - per minute, the counts equal the scan's over `ts + 0 seconds`;
        //  - the plan splits the file from its index, scanning none.
        // This test pins the split of a spanning file to its rows, not its blob ids.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs_merged",
                Arc::clone(&schema),
                IndexSpec::new().fts("body").range("ts"),
            )
            .expect("create");
        for file in 0..MERGED_SPANNING_FILES {
            let steps: Vec<i64> = (0..MERGED_SPANNING_ROWS)
                .map(|row| row * MERGED_SPANNING_FILES + file)
                .collect();
            let ts: Vec<i64> = steps
                .iter()
                .map(|s| s * MERGED_SPANNING_STEP_NANOS)
                .collect();
            let bodies: Vec<String> = steps
                .iter()
                .map(|s| match (s % 5, s % 7) {
                    (0, _) => format!("error s{s}"),
                    (_, 0) => format!("error error and a longer line s{s}"),
                    _ => format!("ok s{s}"),
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(TimestampNanosecondArray::from(ts)),
                    Arc::new(LargeStringArray::from(
                        bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let files = conn
            .open_table("logs_merged")
            .expect("open")
            .local_handle()
            .reader()
            .expect("reader")
            .n_superfiles();
        assert_eq!(files, 1, "the compaction merged every file");
        let rows = |sql: &str| -> Vec<String> {
            conn.query_sql(sql)
                .expect("sql")
                .iter()
                .flat_map(|batch| {
                    let buckets = cast(batch.column(0), &DataType::Int64).expect("cast");
                    let buckets = buckets.as_primitive::<Int64Type>().clone();
                    let cnt = batch.column(1).as_primitive::<Int64Type>().clone();
                    (0..batch.num_rows())
                        .map(|i| format!("{}:{}", buckets.value(i), cnt.value(i)))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let query = |ts: &str| {
            format!(
                "SELECT date_trunc('minute', {ts}) AS bucket, count(*) AS cnt FROM logs_merged \
                 WHERE text_match(body, 'error') GROUP BY bucket ORDER BY bucket"
            )
        };
        let sql = query("ts");
        let want = rows(&query("ts + INTERVAL '0' SECOND"));
        assert_eq!(want.len(), 3, "{sql}: {want:?}");
        assert_eq!(rows(&sql), want, "{sql}");
        let plan: String = conn
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain")
            .iter()
            .flat_map(|batch| {
                let lines = batch.column(1).as_string::<i32>();
                (0..lines.len())
                    .map(|i| lines.value(i).to_owned())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(plan.contains("__time_buckets"), "{sql}: {plan}");
        assert!(!plan.contains("whose rows span buckets"), "{sql}: {plan}");
    }

    /// Files in the every-row range test's tables, and rows in each.
    const EVERY_ROW_FILES: i64 = 3;
    const EVERY_ROW_ROWS: i64 = 50;

    /// A range on a range-indexed column that every file's statistics show holds every row is
    /// checked nowhere in the plan, and a count or sum under it alone is answered from the
    /// statistics; one they cannot show is checked.
    #[test]
    fn a_range_every_row_of_the_table_holds_is_not_checked() {
        // Two tables of EVERY_ROW_FILES files of EVERY_ROW_ROWS rows, `seq` (range indexed,
        // nullable) running on across files, `svc` unindexed, `x` in every third row; `holes`
        // has one NULL `seq`.
        //  - over `full`, `seq` over its every value, alone, beside `svc = 'x'` and under a
        //    LIMIT: the rows the same filter on `seq + 0` keeps, and no plan line checks `seq`;
        //  - over `full` leaving out the lowest value, or over `holes`: the same rows, with the
        //    range checked.
        // This test pins the conjunct left unchecked only where every row holds it.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, true),
            Field::new("svc", DataType::LargeUtf8, false),
        ]));
        for (name, null_at) in [("full", None), ("holes", Some(EVERY_ROW_ROWS + 1))] {
            let table = conn
                .create_table(name, Arc::clone(&schema), IndexSpec::new().range("seq"))
                .expect("create");
            for file in 0..EVERY_ROW_FILES {
                let rows = file * EVERY_ROW_ROWS..(file + 1) * EVERY_ROW_ROWS;
                let seq: Vec<Option<i64>> = rows
                    .clone()
                    .map(|r| (Some(r) != null_at).then_some(r))
                    .collect();
                let svc: Vec<&str> = rows.map(|r| if r % 3 == 0 { "x" } else { "y" }).collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(seq)),
                        Arc::new(LargeStringArray::from(svc)),
                    ],
                )
                .expect("batch");
                table.append(&batch, None).expect("append");
            }
        }
        let last = EVERY_ROW_FILES * EVERY_ROW_ROWS - 1;
        let checks_seq = |sql: &str| -> bool {
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            plan.iter().any(|batch| {
                let lines = batch.column(1).as_string::<i32>();
                (0..lines.len()).any(|i| {
                    let line = lines.value(i);
                    // The expressions a line checks: a `FilterExec`'s, or a scan's predicates,
                    // not its projection.
                    let checked = match (line.find("FilterExec:"), line.find("predicate=")) {
                        (Some(at), _) => &line[at..],
                        (None, Some(at)) => &line[at..],
                        (None, None) => "",
                    };
                    let checked = checked.split(", projection=").next().unwrap_or_default();
                    checked.contains("seq")
                })
            })
        };
        let count = |sql: &str| -> i64 {
            conn.query_sql(sql).expect("sql")[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count")
                .value(0)
        };
        let rows = |sql: &str| -> usize {
            conn.query_sql(sql)
                .expect("sql")
                .iter()
                .map(RecordBatch::num_rows)
                .sum()
        };
        for (table, lo, dropped) in [("full", 0, true), ("full", 1, false), ("holes", 0, false)] {
            for (filter, oracle) in [
                (
                    format!("seq BETWEEN {lo} AND {last}"),
                    format!("seq + 0 BETWEEN {lo} AND {last}"),
                ),
                (
                    format!("svc = 'x' AND seq >= {lo}"),
                    format!("svc = 'x' AND seq + 0 >= {lo}"),
                ),
            ] {
                let sql = format!("SELECT count(*) FROM {table} WHERE {filter}");
                let want = count(&format!("SELECT count(*) FROM {table} WHERE {oracle}"));
                assert_eq!(count(&sql), want, "{sql}");
                let sum = format!("SELECT sum(seq) FROM {table} WHERE {filter}");
                let sum_want = count(&format!("SELECT sum(seq) FROM {table} WHERE {oracle}"));
                assert_eq!(count(&sum), sum_want, "{sum}");
                // A range every row holds leaves the count and the sum to the statistics, reading
                // no file.
                if dropped && !filter.contains("svc") {
                    for sql in [&sql, &sum] {
                        let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
                        assert!(
                            !scans(&plan),
                            "answered from manifest stats, no scan: {sql}"
                        );
                    }
                }
                let select = format!("SELECT seq, svc FROM {table} WHERE {filter}");
                assert_eq!(checks_seq(&select), !dropped, "{select}");
                let limited = format!("{select} LIMIT 7");
                assert_eq!(rows(&limited), 7usize.min(want as usize), "{limited}");
                assert_eq!(checks_seq(&limited), !dropped, "{limited}");
            }
        }
    }

    /// The count `sql` answers on `conn`, and whether its plan keeps a `FilterExec`.
    fn count_and_filtered(conn: &Connection, sql: &str) -> (i64, bool) {
        let count = conn.query_sql(sql).expect("count")[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count")
            .value(0);
        let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
        let filtered = plan.iter().any(|batch| {
            let lines = batch.column(1).as_string::<i32>();
            (0..lines.len()).any(|i| lines.value(i).contains("FilterExec"))
        });
        (count, filtered)
    }

    /// Rows in each file of the sloppy-phrase test.
    const SLOPPY_ROWS_PER_FILE: usize = 60;
    /// Largest slop the sloppy-phrase test asks for.
    const SLOPPY_MAX_SLOP: usize = 3;

    /// A sloppy phrase in `text_match` counts and selects exactly the rows a
    /// scan of the words gives, from the postings (no `FilterExec`), over two
    /// files and after a delete, at every slop; `bm25_search` takes the same
    /// syntax and returns the same rows. For two distinct words Lucene's slop
    /// means `order` within `slop` of the position right after `failed`:
    /// after it, or before it once the slop reaches 2.
    #[test]
    fn a_sloppy_phrase_counts_and_selects_from_the_postings() {
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let body = |row: usize| match row % 6 {
            0 => format!("failed to place order {row}"),
            1 => format!("order failed {row}"),
            2 => format!("failed a b c order {row}"),
            3 => format!("Failed-order {row}"),
            4 => format!("order x failed {row}"),
            _ => format!("nothing here {row}"),
        };
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new().fts(
                    FtsField::new("body")
                        .analyzer("split_by_non_alpha")
                        .positions(true),
                ),
            )
            .expect("create");
        for file in 0..2 {
            let rows: Vec<usize> =
                (file * SLOPPY_ROWS_PER_FILE..(file + 1) * SLOPPY_ROWS_PER_FILE).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(
                        rows.iter().map(|&r| r as i64).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(
                        rows.iter().map(|&r| body(r)).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let deleted = 3_i64;
        table.delete(col("id").eq(lit(deleted))).expect("delete");
        let words = |row: usize| -> Vec<String> {
            body(row)
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_ascii_lowercase)
                .collect()
        };
        let holds = |row: usize, slop: usize| {
            let w = words(row);
            let at = |word: &str| (0..w.len()).filter(|&i| w[i] == word).collect::<Vec<_>>();
            at("failed").iter().any(|&f| {
                at("order")
                    .iter()
                    .any(|&o| (o as i64 - f as i64 - 1).unsigned_abs() as usize <= slop)
            })
        };
        let ids = |batches: &[RecordBatch]| {
            let mut ids: Vec<i64> = batches
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
                .collect();
            ids.sort_unstable();
            ids
        };
        for slop in 0..=SLOPPY_MAX_SLOP {
            let expected: Vec<i64> = (0..2 * SLOPPY_ROWS_PER_FILE)
                .filter(|&r| r as i64 != deleted && holds(r, slop))
                .map(|r| r as i64)
                .collect();
            assert!(!expected.is_empty(), "slop {slop} matches some row");
            let filter = format!("text_match(body, '\"failed order\"~{slop}')");
            let count = format!("SELECT count(*) FROM logs WHERE {filter}");
            assert_eq!(
                count_and_filtered(&conn, &count),
                (expected.len() as i64, false),
                "{count}"
            );
            let select = format!("SELECT id FROM logs WHERE {filter}");
            assert_eq!(
                ids(&conn.query_sql(&select).expect("select")),
                expected,
                "{select}"
            );
            let search = format!(
                "SELECT id FROM bm25_search('logs', 'body', '\"failed order\"~{slop}', {})",
                2 * SLOPPY_ROWS_PER_FILE
            );
            assert_eq!(
                ids(&conn.query_sql(&search).expect("search")),
                expected,
                "{search}"
            );
        }
    }

    /// Rows of each word in the fuzzy-term test, per file: the target and
    /// its common neighbour many times, the typos once.
    const FUZZY_COMMON_ROWS: usize = 12;

    /// A fuzzy term in `bm25_search` (`connection~N`) matches the rows holding
    /// a term within `N` edits, a transposition counting once, and scores as
    /// Lucene's fuzzy rewrite does: every expansion at the largest document
    /// count among them (one idf), times `1 − edits / min(lengths)`. So rows
    /// of one length and one occurrence score in the ratio of their boosts,
    /// and a rare typo does not outrank the word itself, as it would on its
    /// own idf. A negated fuzzy term excludes its expansions; a required one
    /// stands alone; one expanding to a phrase's word is refused.
    #[test]
    fn a_fuzzy_term_ranks_its_expansions_as_lucene_does() {
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new().fts(
                    FtsField::new("body")
                        .analyzer("split_by_non_alpha")
                        .positions(true),
                ),
            )
            .expect("create");
        // Every body is two words, so every row has one length.
        let mut bodies: Vec<String> = Vec::new();
        for _ in 0..FUZZY_COMMON_ROWS {
            bodies.push("connection open".into());
            bodies.push("connections open".into());
            bodies.push("error open".into());
        }
        for typo in ["conection", "connectoin", "collection", "conversion"] {
            bodies.push(format!("{typo} open"));
        }
        let half = bodies.len() / 2;
        for (file, rows) in [&bodies[..half], &bodies[half..]].into_iter().enumerate() {
            let base = if file == 0 { 0 } else { half };
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(
                        (0..rows.len())
                            .map(|i| (base + i) as i64)
                            .collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(rows.to_vec())),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let search = |query: &str| -> Result<Vec<(String, f32)>, InfinoError> {
            let batches = table.bm25_search(
                "body",
                query,
                bodies.len(),
                Bm25SearchOptions::new(),
                Some(&["id", "score"]),
            )?;
            let mut hits = Vec::new();
            for b in &batches {
                let ids = b.column(0).as_primitive::<Int64Type>();
                let scores = b.column(1).as_primitive::<Float32Type>();
                for i in 0..b.num_rows() {
                    hits.push((bodies[ids.value(i) as usize].clone(), scores.value(i)));
                }
            }
            Ok(hits)
        };
        let first_word = |hits: &[(String, f32)]| -> BTreeSet<String> {
            hits.iter()
                .map(|(b, _)| b.split(' ').next().unwrap_or_default().to_owned())
                .collect()
        };
        let score_of = |hits: &[(String, f32)], word: &str| -> f32 {
            hits.iter()
                .find(|(b, _)| b.starts_with(&format!("{word} ")))
                .map(|h| h.1)
                .expect(word)
        };
        let one = search("connection~1").expect("one edit");
        assert_eq!(
            first_word(&one),
            ["conection", "connection", "connections", "connectoin"]
                .into_iter()
                .map(String::from)
                .collect()
        );
        // Same length, one occurrence: scores in the ratio of the boosts.
        let exact = score_of(&one, "connection");
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-4 * b.abs();
        assert!(close(score_of(&one, "connections"), exact * 0.9), "{one:?}");
        assert!(close(score_of(&one, "connectoin"), exact * 0.9), "{one:?}");
        assert!(
            close(score_of(&one, "conection"), exact * (1.0 - 1.0 / 9.0)),
            "{one:?}"
        );
        assert!(
            one[0].0.starts_with("connection "),
            "the word itself ranks first: {one:?}"
        );
        let two = search("connection~").expect("two edits");
        assert!(first_word(&two).contains("collection"));
        assert!(!first_word(&two).contains("conversion"), "three edits away");
        let negated = search("open -connection~1").expect("negated");
        assert_eq!(
            first_word(&negated),
            ["collection", "conversion", "error"]
                .into_iter()
                .map(String::from)
                .collect()
        );
        assert_eq!(
            first_word(&search("+connection~1").expect("alone")),
            first_word(&one)
        );
        assert!(
            search("+connection~1 error").is_err(),
            "required fuzzy beside a should"
        );
        assert!(
            search("connection~1 \"connections open\"").is_err(),
            "expands to a phrase word"
        );
        assert!(search("zzzzzzzz~1").expect("no expansion").is_empty());
        // A should fuzzy term with no expansion beside a negation matches
        // nothing, as it does alone or required; it is not a negation-only
        // query, on either path.
        assert!(
            search("zzzzzzzz~1 -open")
                .expect("no expansion, negated word")
                .is_empty()
        );
        let unranked = table
            .token_match("body", "zzzzzzzz~1 -open", BoolMode::Or, Some(&["id"]))
            .expect("unranked, no expansion, negated word");
        assert_eq!(unranked.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        // The word beside its own fuzzy form adds as Lucene sums the clauses:
        // each naming of the word once, the fuzzy clause once. Here every
        // expansion's document count is at most the word's, so the fuzzy clause
        // scores the word as the word alone does.
        let alone = score_of(&search("connection").expect("alone"), "connection");
        for (named, query) in [
            (1.0, "connection connection~1"),
            (2.0, "connection connection connection~1"),
        ] {
            let got = score_of(&search(query).expect(query), "connection");
            assert!(
                close(got, (named + 1.0) * alone),
                "{query}: {got} vs {alone}"
            );
        }
    }

    /// Bodies of the fuzzy-term tests' tables, by file: each file one append;
    /// with `range_id`, `id` is range indexed too, so an `ORDER BY id LIMIT`
    /// walks it.
    fn fuzzy_test_table(conn: &Connection, files: &[Vec<String>], range_id: bool) -> Supertable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let spec = IndexSpec::new().fts(
            FtsField::new("body")
                .analyzer("split_by_non_alpha")
                .positions(true),
        );
        let spec = match range_id {
            true => spec.range("id"),
            false => spec,
        };
        let table = conn
            .create_table("logs", Arc::clone(&schema), spec)
            .expect("create");
        let mut next = 0_i64;
        for bodies in files {
            let ids: Vec<i64> = (next..next + bodies.len() as i64).collect();
            next += bodies.len() as i64;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(LargeStringArray::from(bodies.clone())),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        table
    }

    /// The `id`s of `batches`, sorted.
    fn sorted_ids(batches: &[RecordBatch]) -> Vec<i64> {
        let mut ids: Vec<i64> = batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
            .collect();
        ids.sort_unstable();
        ids
    }

    /// A lone fuzzy term under `And` asks for any of its expansions, ranked
    /// and unranked, whether the rows holding them are in one file or two.
    #[test]
    fn a_fuzzy_term_under_and_matches_any_of_its_expansions() {
        for files in [
            vec![
                vec!["connection".to_owned()],
                vec!["connections".to_owned()],
            ],
            vec![vec!["connection".to_owned(), "connections".to_owned()]],
        ] {
            let (conn, _dir) = storage_conn();
            let table = fuzzy_test_table(&conn, &files, false);
            let ranked = table
                .bm25_search(
                    "body",
                    "connection~1",
                    10,
                    Bm25SearchOptions::new().with_mode(BoolMode::And),
                    Some(&["id"]),
                )
                .expect("ranked");
            assert_eq!(sorted_ids(&ranked), [0, 1], "ranked, {files:?}");
            let unranked = table
                .token_match("body", "connection~1", BoolMode::And, Some(&["id"]))
                .expect("unranked");
            assert_eq!(sorted_ids(&unranked), [0, 1], "unranked, {files:?}");
        }
    }

    /// Rows of each body in the boost-floor test.
    const BOOST_FLOOR_ROWS: usize = 100;

    /// An expansion as many edits away as the shorter of it and the target is
    /// long has no positive boost, and is not kept: `it~` (two edits) does not
    /// match the term `a`, so a row holding `a` beside `it` scores as `it`
    /// alone would, and one holding only `a` is not a hit.
    #[test]
    fn a_fuzzy_expansion_with_no_positive_boost_is_not_kept() {
        let (conn, _dir) = storage_conn();
        let bodies: Vec<String> = ["it", "it a", "a"]
            .iter()
            .flat_map(|body| (0..BOOST_FLOOR_ROWS).map(|_| (*body).to_owned()))
            .collect();
        let table = fuzzy_test_table(&conn, slice::from_ref(&bodies), false);
        let hits = table
            .bm25_search(
                "body",
                "it~",
                bodies.len(),
                Bm25SearchOptions::new(),
                Some(&["id", "score"]),
            )
            .expect("every hit");
        let mut kept = BTreeSet::new();
        for batch in &hits {
            let ids = batch.column(0).as_primitive::<Int64Type>();
            let scores = batch.column(1).as_primitive::<Float32Type>();
            for i in 0..batch.num_rows() {
                assert!(
                    scores.value(i) > 0.0,
                    "row {}: {}",
                    ids.value(i),
                    scores.value(i)
                );
                kept.insert(bodies[ids.value(i) as usize].clone());
            }
        }
        assert_eq!(kept, ["it", "it a"].into_iter().map(String::from).collect());
        let top = table
            .bm25_search("body", "it~", 5, Bm25SearchOptions::new(), Some(&["id"]))
            .expect("top 5");
        assert_eq!(top.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);
    }

    /// A fuzzy word checked on rows (`NOT`, or beside a conjunct the index
    /// does not answer) keeps the terms the index reads it as, Lucene's top
    /// 50 over the table, so every row matches the predicate or its negation.
    #[test]
    fn a_fuzzy_word_checked_on_rows_keeps_the_index_s_terms() {
        let (conn, _dir) = storage_conn();
        let target = "abcde";
        let mut bodies = vec![target.to_owned(), "other".to_owned()];
        for at in 0..target.len() {
            for c in 'a'..='z' {
                let mut chars: Vec<char> = target.chars().collect();
                if chars[at] != c {
                    chars[at] = c;
                    bodies.push(chars.into_iter().collect());
                }
            }
        }
        let table = fuzzy_test_table(&conn, slice::from_ref(&bodies), false);
        drop(table);
        let count = |sql: &str| count_and_filtered(&conn, sql).0;
        let matched = count("SELECT count(*) FROM logs WHERE text_match(body, 'abcde~1')");
        assert_eq!(matched, MAX_EXPANSIONS as i64);
        for filter in [
            "NOT text_match(body, 'abcde~1')",
            "id >= 0 AND NOT text_match(body, 'abcde~1')",
        ] {
            assert_eq!(
                count(&format!("SELECT count(*) FROM logs WHERE {filter}")),
                bodies.len() as i64 - matched,
                "{filter}"
            );
        }
        assert_eq!(
            count("SELECT count(*) FROM logs WHERE id >= 0 AND text_match(body, 'abcde~1')"),
            matched
        );
    }

    /// Rows of each file in the sorted fuzzy test.
    const SORTED_FUZZY_ROWS: usize = 20;
    /// Rows the sorted fuzzy test asks for.
    const SORTED_FUZZY_LIMIT: usize = 5;

    /// An `ORDER BY ... LIMIT` over a `text_match` holding a fuzzy word reads
    /// the files holding the word's expansions, though the term index counts
    /// none of the query's plain words there.
    #[test]
    fn a_sorted_scan_reads_the_files_a_fuzzy_word_matches_in() {
        let (conn, _dir) = storage_conn();
        let refused: Vec<String> = (0..SORTED_FUZZY_ROWS)
            .map(|_| "refused".to_owned())
            .collect();
        let fuzzy: Vec<String> = (0..SORTED_FUZZY_ROWS)
            .map(|_| "conection".to_owned())
            .collect();
        let table = fuzzy_test_table(&conn, &[refused, fuzzy], true);
        drop(table);
        let sql = format!(
            "SELECT id FROM logs WHERE text_match(body, 'connection~1 refused') \
             ORDER BY id DESC NULLS LAST LIMIT {SORTED_FUZZY_LIMIT}"
        );
        let mut ids = sorted_ids(&conn.query_sql(&sql).expect("sorted"));
        ids.reverse();
        let last = 2 * SORTED_FUZZY_ROWS as i64 - 1;
        let expected: Vec<i64> = (0..SORTED_FUZZY_LIMIT as i64).map(|i| last - i).collect();
        assert_eq!(ids, expected);
    }

    /// A fuzzy word in `text_match` (`connection~1`) selects and counts the rows
    /// holding a term within its edits, from the postings (no `FilterExec`),
    /// over two files and after a delete; beside a word under `'and'` and
    /// `'or'`; and negated beside a positive conjunct.
    #[test]
    fn a_fuzzy_word_in_text_match_selects_from_the_postings() {
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let words = [
            "connection",
            "Conection",
            "connections",
            "connectoin",
            "collection",
            "conversion",
        ];
        let body = |row: usize| {
            let tail = if row.is_multiple_of(4) {
                "refused"
            } else {
                "ok"
            };
            format!("{} {tail} {row}", words[row % words.len()])
        };
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new().fts(
                    FtsField::new("body")
                        .analyzer("split_by_non_alpha")
                        .positions(true),
                ),
            )
            .expect("create");
        let per_file = 30usize;
        for file in 0..2 {
            let rows: Vec<usize> = (file * per_file..(file + 1) * per_file).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(
                        rows.iter().map(|&r| r as i64).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(
                        rows.iter().map(|&r| body(r)).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let deleted = 0_i64;
        table.delete(col("id").eq(lit(deleted))).expect("delete");
        let live = |r: &usize| *r as i64 != deleted;
        let within_one = |row: usize| (row % words.len()) < 4;
        let refused = |row: usize| row.is_multiple_of(4);
        let ids = |sql: &str| {
            let batches = conn.query_sql(sql).expect(sql);
            let mut ids: Vec<i64> = batches
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
                .collect();
            ids.sort_unstable();
            ids
        };
        let rows = |keep: &dyn Fn(usize) -> bool| -> Vec<i64> {
            (0..2 * per_file)
                .filter(live)
                .filter(|&r| keep(r))
                .map(|r| r as i64)
                .collect()
        };
        let cases: [(&str, Box<dyn Fn(usize) -> bool>); 4] = [
            ("text_match(body, 'connection~1')", Box::new(within_one)),
            (
                "text_match(body, 'connection~1 refused', 'and')",
                Box::new(move |r| within_one(r) && refused(r)),
            ),
            (
                "text_match(body, 'connection~2 refused')",
                Box::new(move |r| (r % words.len()) < 5 || refused(r)),
            ),
            (
                "text_match(body, 'refused') AND NOT text_match(body, 'connection~1')",
                Box::new(move |r| refused(r) && !within_one(r)),
            ),
        ];
        for (filter, keep) in cases {
            let expected = rows(&*keep);
            assert!(!expected.is_empty(), "{filter}");
            assert_eq!(
                ids(&format!("SELECT id FROM logs WHERE {filter}")),
                expected,
                "{filter}"
            );
            let count = format!("SELECT count(*) FROM logs WHERE {filter}");
            assert_eq!(
                count_and_filtered(&conn, &count),
                (expected.len() as i64, false),
                "{count}"
            );
        }
    }

    /// A common `keyword` value beside a `text_match` is answered from its postings:
    /// the scan makes the whole selection.
    #[test]
    fn a_common_keyword_value_beside_a_text_match_is_answered_from_the_postings() {
        // A `svc` keyword column where `common` holds seven rows in eight and
        // `rare` the rest, and a `body` where every third row says `error`.
        //  - `svc = 'common' AND text_match(body, 'error')` counts the rows
        //    holding both, with no `FilterExec`;
        //  - so does `svc = 'rare'` beside it;
        //  - `svc = 'common'` alone still counts right.
        // This test pins the common value exact under a text conjunct.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("svc", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let svc = |row: usize| match row % COMMON_KEYWORD_RARE_EVERY {
            0 => "rare",
            _ => "common",
        };
        let body = |row: usize| match row % 3 {
            0 => format!("error number {row}"),
            _ => format!("fine number {row}"),
        };
        let rows: Vec<usize> = (0..COMMON_KEYWORD_ROWS).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    rows.iter().map(|&r| svc(r)).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    rows.iter().map(|&r| body(r)).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        conn.create_table(
            "logs",
            schema,
            IndexSpec::new()
                .fts("body")
                .fts(FtsField::new("svc").analyzer("keyword")),
        )
        .expect("create")
        .append(&batch, None)
        .expect("append");
        let both = |value: &str| {
            rows.iter()
                .filter(|&&r| svc(r) == value && r % 3 == 0)
                .count() as i64
        };
        for value in ["common", "rare"] {
            let sql = format!(
                "SELECT count(*) FROM logs WHERE svc = '{value}' AND text_match(body, 'error')"
            );
            assert_eq!(
                count_and_filtered(&conn, &sql),
                (both(value), false),
                "{sql}"
            );
        }
        let alone = rows.iter().filter(|&&r| svc(r) == "common").count() as i64;
        assert_eq!(
            count_and_filtered(&conn, "SELECT count(*) FROM logs WHERE svc = 'common'").0,
            alone
        );
    }

    /// Log lines for the word-pattern test, in two files: words joined by `_`,
    /// capitals, a non-ASCII letter before a word, the Kelvin sign, a dotted
    /// capital I, and two words longer than the tokenizer's cut length, one
    /// with `charg` right after the cut and one with `charge` across it.
    fn word_pattern_lines() -> Vec<String> {
        let cut = MAX_TOKEN_CHARS;
        let mut lines: Vec<String> = [
            "Charge failed for order 7",
            "recharge ok",
            "send_charge timeout",
            "ÉCHARGE ici",
            "CHARGING card",
            "cache hit c4che",
            "caches warm",
            "connection refused",
            "\u{212A}HARGE done",
            "ſcharge long s",
            "ſharge long s",
            "İnfo İ x",
            "xcharge nope",
            "error: charge declined",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        lines.push(format!("{}charge after the cut", "x".repeat(cut)));
        lines.push(format!("{}charge across the cut", "x".repeat(cut - 3)));
        lines
    }

    /// Word patterns for the word-pattern test, each counted from the postings
    /// and compared with the row filter's count.
    const WORD_PATTERNS: [&str; 8] = [
        "(^|[^a-z0-9])charg",
        "(^|[^a-z0-9])c[a-z0-9]che([^a-z0-9]|$)",
        "tion([^a-z0-9]|$)",
        // A literal, which the planner turns into `LIKE '%charge%'`.
        "char[g]e",
        "(^|[^a-z0-9])i([^a-z0-9]|$)",
        "(^|[^a-z0-9])kharg",
        "(?:^|[^a-z0-9])charg([^a-z0-9]|$)",
        // The long s lowercases to itself: `ſharge` holds no `sharg`, `ſcharge` holds `charg`.
        "(^|[^a-z0-9])sharg",
    ];

    /// A `regexp_like` of a word pattern over a lowercased `split_by_non_alpha`
    /// column is answered from the dictionary, and counts what the text holds.
    #[test]
    fn a_word_pattern_over_the_lowercased_text_is_answered_from_the_dictionary() {
        // A `split_by_non_alpha` body over two files, with the edge cases of
        // [`word_pattern_lines`].
        //  - each of WORD_PATTERNS, as `regexp_like` and as `~`, counts what the
        //    row filter counts over the same text (`concat(body, ' ')` keeps the
        //    planner off the index), with no `FilterExec`;
        //  - under `text_match(body, 'charge')` and negated beside it;
        //  - the same after a delete.
        // This test pins the word-pattern rows against the regex over the rows.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("body").analyzer("split_by_non_alpha")),
            )
            .expect("create");
        let lines = word_pattern_lines();
        for half in lines.chunks(lines.len().div_ceil(2)) {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(LargeStringArray::from(
                    half.iter().map(String::as_str).collect::<Vec<_>>(),
                ))],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let check = |stage: &str| {
            for pattern in WORD_PATTERNS {
                let scanned = count_and_filtered(
                    &conn,
                    &format!(
                        "SELECT count(*) FROM logs WHERE regexp_like(lower(concat(body, ' ')), '{pattern}')"
                    ),
                );
                assert!(scanned.1, "{stage} {pattern}: the oracle filters rows");
                for sql in [
                    format!(
                        "SELECT count(*) FROM logs WHERE regexp_like(lower(body), '{pattern}')"
                    ),
                    format!("SELECT count(*) FROM logs WHERE lower(body) ~ '{pattern}'"),
                ] {
                    assert_eq!(
                        count_and_filtered(&conn, &sql),
                        (scanned.0, false),
                        "{stage} {sql}"
                    );
                }
                for (sql, oracle) in [
                    (
                        format!(
                            "SELECT count(*) FROM logs WHERE text_match(body, 'charge') \
                             AND regexp_like(lower(body), '{pattern}')"
                        ),
                        format!(
                            "SELECT count(*) FROM logs WHERE text_match(body, 'charge') \
                             AND regexp_like(lower(concat(body, ' ')), '{pattern}')"
                        ),
                    ),
                    (
                        format!(
                            "SELECT count(*) FROM logs WHERE text_match(body, 'charge') \
                             AND NOT regexp_like(lower(body), '{pattern}')"
                        ),
                        format!(
                            "SELECT count(*) FROM logs WHERE text_match(body, 'charge') \
                             AND NOT regexp_like(lower(concat(body, ' ')), '{pattern}')"
                        ),
                    ),
                ] {
                    assert_eq!(
                        count_and_filtered(&conn, &sql),
                        (count_and_filtered(&conn, &oracle).0, false),
                        "{stage} {sql}"
                    );
                }
            }
        };
        check("loaded");
        // The expected counts of the first pattern, so a wrong oracle cannot pass.
        let starts =
            "SELECT count(*) FROM logs WHERE regexp_like(lower(body), '(^|[^a-z0-9])charg')";
        assert_eq!(count_and_filtered(&conn, starts).0, 6);
        table
            .delete(col("body").eq(lit("send_charge timeout")))
            .expect("delete");
        check("after a delete");
        assert_eq!(count_and_filtered(&conn, starts).0, 5);
    }

    /// Log lines for the word-distance test, in two files, each with a scope: the target's
    /// spellings and near misses, capitals, words joined by `_`, a non-ASCII letter before and
    /// after the word, a dotted capital I, the Kelvin sign, and words cut by the tokenizer.
    fn word_distance_lines() -> Vec<(String, String)> {
        let cut = MAX_TOKEN_CHARS;
        let mut lines: Vec<String> = [
            "Connection refused",
            "conection reset",
            "CONNECTIONS dropped",
            "send_conection failed",
            "éconnection x",
            "connectioné y",
            "İconnection z",
            "\u{212A}onnection ok",
            "conn ection split",
            "disconnected",
            "nothing here",
            "connectoin typo",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        lines.push(format!("{}connection after the cut", "x".repeat(cut)));
        lines.push(format!("{}connection across the cut", "x".repeat(cut - 4)));
        lines.push(format!("connection{} before the cut", "x".repeat(cut)));
        lines
            .into_iter()
            .enumerate()
            .map(|(row, line)| (["api", "db", "web"][row % 3].to_string(), line))
            .collect()
    }

    /// The elements of a `keyword` list are counted from its terms, and where the
    /// terms cannot tell, from the rows.
    #[test]
    fn list_elements_are_counted_from_their_terms() {
        // Lists of up to six of `values` elements, some repeated, some lists null or empty.
        //  - Every count equals the lists' own, whichever way it is answered.
        //  - The terms answer one file, several, and an empty string beside the others.
        //  - The rows answer a table with a null element, a deleted row or a filter, one with too
        //    many values to pay, and a count that does not drop repeated elements.
        const FILE_ROWS: usize = 1_000;
        type Row = Option<Vec<Option<String>>>;
        let lists = |files: usize, values: usize, null_element: bool| -> Vec<Row> {
            (0..files * FILE_ROWS)
                .map(|row| {
                    let mix = |salt: usize| (row + 1).wrapping_mul(0x9E37_79B9) >> salt;
                    (row % 11 != 3).then(|| {
                        (0..mix(5) % 7)
                            .map(|at| match mix(at + 7) % values {
                                0 => Some(String::new()),
                                1 if null_element && row % 97 == 0 => None,
                                value => Some(format!("e{value}")),
                            })
                            .collect()
                    })
                })
                .collect()
        };
        let (conn, _dir) = storage_conn();
        let tables = [
            ("one", 1, 10, false, true),
            ("three", 3, 10, false, true),
            ("deleted", 2, 10, false, false),
            ("nulls", 2, 10, true, false),
            ("many", 2, 900, false, false),
        ];
        for (name, files, values, null_element, from_terms) in tables {
            let schema = Arc::new(Schema::new(vec![
                Field::new("n", DataType::Int64, false),
                Field::new("tags", tags_type(), true),
            ]));
            let spec = IndexSpec::new().fts(FtsField::new("tags").analyzer("keyword"));
            let table = conn
                .create_table(name, Arc::clone(&schema), spec)
                .expect("create");
            let mut rows = lists(files, values, null_element);
            for (file, rows) in rows.chunks(FILE_ROWS).enumerate() {
                let mut tags = ListBuilder::new(StringBuilder::new());
                for row in rows {
                    match row {
                        Some(list) => tags.append_value(list.iter().map(Option::as_deref)),
                        None => tags.append_null(),
                    }
                }
                let from = (file * FILE_ROWS) as i64;
                let columns: Vec<ArrayRef> = vec![
                    Arc::new(Int64Array::from_iter_values(from..from + rows.len() as i64)),
                    Arc::new(tags.finish()),
                ];
                let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
                table.append(&batch, None).expect("append");
            }
            if name == "deleted" {
                table.delete(col("n").lt(lit(10_i64))).expect("delete");
                rows.drain(..10);
            }
            let count = |from: usize, distinct: bool| {
                let mut counts: BTreeMap<Option<String>, i64> = BTreeMap::new();
                for list in rows[from..].iter().flatten() {
                    let mut seen = HashSet::new();
                    for element in list {
                        if seen.insert(element) || !distinct {
                            *counts.entry(element.clone()).or_default() += 1;
                        }
                    }
                }
                counts
            };
            let counted = |sql: &str| -> BTreeMap<Option<String>, i64> {
                let mut counts = BTreeMap::new();
                for batch in conn.query_sql(sql).expect(sql) {
                    let values = cast(batch.column(0), &DataType::Utf8).expect("text");
                    for (at, value) in values.as_string::<i32>().iter().enumerate() {
                        let n = match batch.num_columns() {
                            1 => 1,
                            _ => batch.column(1).as_primitive::<Int64Type>().value(at),
                        };
                        let earlier = counts.insert(value.map(str::to_owned), n);
                        assert_eq!(earlier, None, "{sql}");
                    }
                }
                counts
            };
            let reads_terms = |sql: &str| {
                let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
                let text = pretty_format_batches(&plan).expect("text").to_string();
                text.contains(TERM_COUNTS_TABLE)
            };
            let every = count(0, true);
            for (sql, wanted, terms) in [
                (
                    format!(
                        "SELECT v AS k0, COUNT(*) AS n FROM (SELECT unnest(array_distinct(\"tags\")) \
                         AS v FROM \"{name}\") r GROUP BY 1 LIMIT 1001"
                    ),
                    &every,
                    from_terms,
                ),
                (
                    format!(
                        "SELECT v, COUNT(*) FROM (SELECT unnest(tags) AS v FROM {name}) GROUP BY v"
                    ),
                    &count(0, false),
                    false,
                ),
                (
                    format!(
                        "SELECT v, COUNT(*) FROM (SELECT unnest(array_distinct(tags)) AS v FROM {name} \
                         WHERE n >= 500) GROUP BY v"
                    ),
                    &count(if name == "deleted" { 490 } else { 500 }, true),
                    false,
                ),
            ] {
                assert_eq!(reads_terms(&sql), terms, "{sql}");
                assert_eq!(&counted(&sql), wanted, "{sql}");
            }
        }
    }

    /// A distinct over the words of a lowercased text near a target is answered from the
    /// dictionary, with no unnest, and counts what the unnest counts.
    #[test]
    fn a_distinct_over_words_near_a_target_is_answered_from_the_dictionary() {
        // A `split_by_non_alpha` body and a `keyword` scope over two files of
        // [`word_distance_lines`].
        //  - the distinct rows, and the distinct rows by scope, with a word within 1 and 2 edits
        //    of `connection`, beside a word-start regex too, equal the unnest's (the oracle
        //    adds `+ 0` to the distance, which the rewrite leaves alone);
        //  - the rewritten plans unnest nothing and filter nothing above the scan, while a count
        //    of the words and a grouping by the word keep their unnest;
        //  - the same after a delete.
        // This test pins the rewrite and the dictionary's answer against the words of the rows.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("scope", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
            Field::new("raw", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts(FtsField::new("body").analyzer("split_by_non_alpha"))
                    .fts(FtsField::new("scope").analyzer("keyword")),
            )
            .expect("create");
        let lines = word_distance_lines();
        for half in lines.chunks(lines.len().div_ceil(2)) {
            let bodies = || {
                Arc::new(LargeStringArray::from(
                    half.iter()
                        .map(|(_, body)| body.as_str())
                        .collect::<Vec<_>>(),
                ))
            };
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(
                        half.iter()
                            .map(|(scope, _)| scope.as_str())
                            .collect::<Vec<_>>(),
                    )),
                    bodies(),
                    bodies(),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let words =
            "unnest(string_to_array(regexp_replace(lower(body), '[^a-z0-9]+', ' ', 'g'), ' '))";
        let rows = |sql: &str| -> Vec<String> {
            let mut out: Vec<String> = conn
                .query_sql(sql)
                .expect("sql")
                .iter()
                .flat_map(|batch| {
                    (0..batch.num_rows())
                        .map(|i| {
                            (0..batch.num_columns())
                                .map(|c| {
                                    let column =
                                        cast(batch.column(c), &DataType::Utf8).expect("cast");
                                    column.as_string::<i32>().value(i).to_owned()
                                })
                                .collect::<Vec<_>>()
                                .join("|")
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            out.sort();
            out
        };
        let plan_of = |sql: &str| -> String {
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            plan.iter()
                .flat_map(|batch| {
                    let lines = batch.column(1).as_string::<i32>();
                    (0..lines.len())
                        .map(|i| lines.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let check = |stage: &str| {
            for max_edits in [1, 2] {
                for (shape, regex) in [
                    ("", ""),
                    (
                        "body, ",
                        "regexp_like(lower(body), '(^|[^a-z0-9])conn') AND ",
                    ),
                ] {
                    let query = |distance: &str| {
                        format!(
                            "SELECT count(DISTINCT rid) FROM (SELECT _id AS rid, {shape}{words} AS tok \
                             FROM logs) WHERE {regex}tok <> '' AND {distance} <= {max_edits}"
                        )
                    };
                    let grouped = |distance: &str| {
                        format!(
                            "SELECT scope, count(DISTINCT rid) AS cnt FROM (SELECT _id AS rid, scope, \
                             {shape}{words} AS tok FROM logs) WHERE {regex}tok <> '' AND {distance} <= \
                             {max_edits} GROUP BY scope"
                        )
                    };
                    for build in [&query as &dyn Fn(&str) -> String, &grouped] {
                        let sql = build("levenshtein(tok, 'connection')");
                        let oracle = build("levenshtein(tok, 'connection') + 0");
                        assert_eq!(rows(&sql), rows(&oracle), "{stage} {sql}");
                        let plan = plan_of(&sql);
                        assert!(!plan.contains("UnnestExec"), "{stage} {sql}: {plan}");
                        assert!(!plan.contains("FilterExec"), "{stage} {sql}: {plan}");
                        assert!(plan_of(&oracle).contains("UnnestExec"), "{stage} {oracle}");
                    }
                }
            }
        };
        check("loaded");
        // Spellings of the bound, and `raw`, the same text with no index, which the rewritten
        // filter reads row by row: each rewritten, each counting what its unnest counts.
        let distinct = |text: &str, condition: &str| {
            format!(
                "SELECT count(DISTINCT rid) FROM (SELECT _id AS rid, unnest(string_to_array(\
                 regexp_replace(lower({text}), '[^a-z0-9]+', ' ', 'g'), ' ')) AS tok FROM logs) \
                 WHERE tok <> '' AND {condition}"
            )
        };
        for (text, distance, bound) in [
            ("body", "levenshtein(tok, 'connection')", "< 2"),
            ("body", "levenshtein(tok, 'connection')", "< 3"),
            ("body", "levenshtein('connection', tok)", "<= 1"),
            ("raw", "levenshtein(tok, 'connection')", "<= 1"),
            ("raw", "levenshtein(tok, 'connection')", "<= 2"),
        ] {
            let sql = distinct(text, &format!("{distance} {bound}"));
            let oracle = distinct(text, &format!("{distance} + 0 {bound}"));
            assert_eq!(rows(&sql), rows(&oracle), "{sql}");
            assert!(!plan_of(&sql).contains("UnnestExec"), "{sql}");
        }
        // A cast that changes the text is not seen through.
        let recast = distinct(
            "CAST(TRY_CAST(body AS BIGINT) AS VARCHAR)",
            "levenshtein(tok, '7') <= 0",
        );
        assert!(plan_of(&recast).contains("UnnestExec"), "{recast}");
        // A count of the words, and a grouping by the word, depend on every word: no rewrite.
        for sql in [
            format!(
                "SELECT count(*) FROM (SELECT _id AS rid, {words} AS tok FROM logs) \
                 WHERE tok <> '' AND levenshtein(tok, 'connection') <= 1"
            ),
            format!(
                "SELECT tok, count(DISTINCT rid) FROM (SELECT _id AS rid, {words} AS tok FROM logs) \
                 WHERE tok <> '' AND levenshtein(tok, 'connection') <= 1 GROUP BY tok"
            ),
        ] {
            assert!(plan_of(&sql).contains("UnnestExec"), "{sql}");
        }
        // The expected count for one edit, so a wrong oracle cannot pass: the target and its
        // one-edit spellings in a word of their own (`connectoin` is a transposition, two
        // edits), not across or beyond a cut.
        let one = format!(
            "SELECT count(DISTINCT rid) FROM (SELECT _id AS rid, {words} AS tok FROM logs) \
             WHERE tok <> '' AND levenshtein(tok, 'connection') <= 1"
        );
        assert_eq!(rows(&one), vec!["8".to_string()]);
        table
            .delete(col("body").eq(lit("Connection refused")))
            .expect("delete");
        check("after a delete");
        assert_eq!(rows(&one), vec!["7".to_string()]);
    }

    /// Files in the limited word-pattern test's table, and rows in each.
    const LIMITED_FILES: usize = 4;
    const LIMITED_ROWS: usize = 6;

    /// How many files `sql`'s scan reads, from its plan's file groups.
    fn scanned_files(conn: &Connection, sql: &str) -> usize {
        let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
        let mut files = HashSet::new();
        for batch in &plan {
            let lines = batch.column(1).as_string::<i32>();
            for i in 0..lines.len() {
                for part in lines.value(i).split(['[', ']', ',', ' ']) {
                    if let Some(at) = part.find(".sf.parquet") {
                        files.insert(part[..at].to_string());
                    }
                }
            }
        }
        files.len()
    }

    /// A word pattern over a column its scan decodes for every row it returns, under a plain
    /// `LIMIT` too, is checked over those rows; as a count, or with the column not read, the
    /// dictionary answers it.
    #[test]
    fn a_word_pattern_over_a_column_the_scan_decodes_anyway_is_checked_over_its_rows() {
        // A `split_by_non_alpha` body and a `keyword` svc, over the lines of
        // [`word_pattern_lines`], every other one `svc = 'web'`.
        //  - `SELECT body ... WHERE regexp_like(lower(body), p)` returns the rows the regex
        //    over the text keeps, through a `FilterExec`;
        //  - so with a plain `LIMIT`, which returns the same rows; a top-k's rows are the same,
        //    and as a `count(*)` there is no `FilterExec`;
        //  - beside `text_match(body, 'charge')`, negated, and beside `svc = 'web'` (exact only
        //    beside a text conjunct), the rows are the regex's too, the last through a
        //    `FilterExec` checking both when `svc` is read.
        // This test pins which plan checks the pattern, and the rows either way.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("svc", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts(FtsField::new("body").analyzer("split_by_non_alpha"))
                    .fts(FtsField::new("svc").analyzer("keyword")),
            )
            .expect("create");
        let lines = word_pattern_lines();
        let svc: Vec<&str> = (0..lines.len())
            .map(|row| match row % 2 {
                0 => "web",
                _ => "db",
            })
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(svc)),
                Arc::new(LargeStringArray::from(
                    lines.iter().map(String::as_str).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
        let bodies = |sql: &str| -> (BTreeSet<String>, bool) {
            let rows: BTreeSet<String> = conn
                .query_sql(sql)
                .expect("sql")
                .iter()
                .flat_map(|batch| {
                    let column = cast(batch.column(0), &DataType::Utf8).expect("cast");
                    let column = column.as_string::<i32>().clone();
                    (0..column.len())
                        .map(|i| column.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect();
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            let filtered = plan.iter().any(|batch| {
                let lines = batch.column(1).as_string::<i32>();
                (0..lines.len()).any(|i| lines.value(i).contains("FilterExec"))
            });
            (rows, filtered)
        };
        for pattern in WORD_PATTERNS {
            for (with, oracle) in [
                (
                    format!("regexp_like(lower(body), '{pattern}')"),
                    format!("regexp_like(lower(concat(body, ' ')), '{pattern}')"),
                ),
                (
                    format!(
                        "text_match(body, 'charge') AND NOT regexp_like(lower(body), '{pattern}')"
                    ),
                    format!(
                        "text_match(body, 'charge') AND NOT regexp_like(lower(concat(body, ' ')), '{pattern}')"
                    ),
                ),
                (
                    format!("svc = 'web' AND regexp_like(lower(body), '{pattern}')"),
                    format!("svc = 'web' AND regexp_like(lower(concat(body, ' ')), '{pattern}')"),
                ),
            ] {
                let sql = format!("SELECT body FROM logs WHERE {with}");
                let (want, _) = bodies(&format!("SELECT body FROM logs WHERE {oracle}"));
                let (got, _) = bodies(&sql);
                assert_eq!(got, want, "{sql}");
            }
            // `svc` read too: the equality, exact only beside the pattern, is checked with it.
            let keyed = format!(
                "SELECT body, svc FROM logs WHERE svc = 'web' AND regexp_like(lower(body), '{pattern}')"
            );
            let (want, _) = bodies(&format!(
                "SELECT body, svc FROM logs WHERE svc = 'web' \
                 AND regexp_like(lower(concat(body, ' ')), '{pattern}')"
            ));
            assert_eq!(bodies(&keyed), (want, true), "{keyed}");
            let sql = format!("SELECT body FROM logs WHERE regexp_like(lower(body), '{pattern}')");
            assert!(bodies(&sql).1, "the decoded rows are checked: {sql}");
            // Under a plain `LIMIT` too; a top-k ranks from the index.
            let limited = format!("{sql} LIMIT {}", lines.len());
            assert_eq!(bodies(&limited), bodies(&sql), "{limited}");
            let ranked = format!("{sql} ORDER BY body LIMIT {}", lines.len());
            assert_eq!(bodies(&ranked).0, bodies(&sql).0, "{ranked}");
            // A `LIMIT` short of the matches returns that many of them.
            let (all, _) = bodies(&sql);
            if all.len() > 1 {
                let short = format!("{sql} LIMIT 1");
                let (got, _) = bodies(&short);
                assert!(got.len() == 1 && got.is_subset(&all), "{short}: {got:?}");
            }
            let counted =
                format!("SELECT count(*) FROM logs WHERE regexp_like(lower(body), '{pattern}')");
            assert!(!count_and_filtered(&conn, &counted).1, "{counted}");
        }
    }

    /// Under a plain `LIMIT`, a word pattern no word prefix narrows is checked over the rows
    /// even when the statement does not return its column; one a prefix narrows keeps the index.
    #[test]
    fn a_limited_pattern_without_a_word_prefix_is_checked_over_the_rows() {
        // A `split_by_non_alpha` body with the edge cases of [`word_pattern_lines`], over two
        // files, and a `svc` column; statements return `svc` alone.
        //  - under `LIMIT`, each of WORD_PATTERNS returns as many rows as the row filter keeps
        //    (`concat(body, ' ')` keeps the planner off the index), and only `svc`;
        //  - a suffix and a literal (the planner's `LIKE '%charge%'`) are checked through a
        //    `FilterExec`, the patterns a prefix narrows are not;
        //  - without `LIMIT`, or as a count, the suffix keeps the index;
        //  - `LIMIT 1` returns one row.
        // This test pins where a limited pattern is checked, and its rows either way.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("svc", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts(FtsField::new("body").analyzer("split_by_non_alpha"))
                    .fts(FtsField::new("svc").analyzer("keyword")),
            )
            .expect("create");
        let lines = word_pattern_lines();
        for half in lines.chunks(lines.len().div_ceil(2)) {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(vec!["web"; half.len()])),
                    Arc::new(LargeStringArray::from(
                        half.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let unprefixed = ["tion([^a-z0-9]|$)", "char[g]e"];
        let returned = |sql: &str| -> (usize, Vec<String>, bool) {
            let batches = conn.query_sql(sql).expect("sql");
            let rows = batches.iter().map(RecordBatch::num_rows).sum();
            let columns = batches
                .first()
                .map(|batch| {
                    batch
                        .schema()
                        .fields()
                        .iter()
                        .map(|field| field.name().clone())
                        .collect()
                })
                .unwrap_or_default();
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            let filtered = plan.iter().any(|batch| {
                let lines = batch.column(1).as_string::<i32>();
                (0..lines.len()).any(|i| lines.value(i).contains("FilterExec"))
            });
            (rows, columns, filtered)
        };
        for pattern in WORD_PATTERNS {
            let (want, _) = count_and_filtered(
                &conn,
                &format!(
                    "SELECT count(*) FROM logs WHERE regexp_like(lower(concat(body, ' ')), '{pattern}')"
                ),
            );
            let sql = format!(
                "SELECT svc FROM logs WHERE regexp_like(lower(body), '{pattern}') LIMIT {}",
                lines.len()
            );
            let (rows, columns, filtered) = returned(&sql);
            assert_eq!(rows as i64, want, "{sql}");
            assert_eq!(columns, ["svc"], "{sql}");
            assert_eq!(filtered, unprefixed.contains(&pattern), "{sql}");
        }
        let suffix = "regexp_like(lower(body), 'tion([^a-z0-9]|$)')";
        let (rows, _, filtered) = returned(&format!("SELECT svc FROM logs WHERE {suffix}"));
        assert!(rows > 0 && !filtered, "without LIMIT the index answers");
        let counted = format!("SELECT count(*) FROM logs WHERE {suffix}");
        assert_eq!(count_and_filtered(&conn, &counted), (rows as i64, false));
        let (one, _, _) = returned(&format!("SELECT svc FROM logs WHERE {suffix} LIMIT 1"));
        assert_eq!(one, 1);
    }

    /// Rows in each file of the ranked-pattern test.
    const RANKED_PATTERN_ROWS: i64 = 200;
    /// Rows the ranked-pattern test's sort keeps.
    const RANKED_PATTERN_K: usize = 3;

    /// Under `ORDER BY ... LIMIT`, a word pattern no word prefix narrows is checked over the rows
    /// of a scan the sort above ranks; one a prefix narrows keeps the index.
    #[test]
    fn a_ranked_pattern_without_a_word_prefix_is_checked_over_the_rows() {
        // Two files of a range-indexed `seq` and a `split_by_non_alpha` body cycling through
        // `connection lost`, `action taken`, `conn retry` and `plain`.
        //  - `ORDER BY seq DESC LIMIT 3` under a suffix returns the three last rows the row
        //    filter keeps, through a `FilterExec`;
        //  - under a word-start pattern it returns its three last rows, with no `FilterExec`;
        //  - `ORDER BY seq LIMIT 3`, which the range index hints, returns the suffix's first three
        //    rows, through a `FilterExec`, alone and beside a range on `seq`: the scan below ranks
        //    nothing before the check.
        // This test pins where a ranked pattern is checked, and its rows either way.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new()
                    .range("seq")
                    .fts(FtsField::new("body").analyzer("split_by_non_alpha")),
            )
            .expect("create");
        let line = |seq: i64| match seq % 4 {
            0 => "connection lost",
            1 => "action taken",
            2 => "conn retry",
            _ => "plain",
        };
        for file in 0..2 {
            let seqs: Vec<i64> =
                (file * RANKED_PATTERN_ROWS..(file + 1) * RANKED_PATTERN_ROWS).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(seqs.clone())),
                    Arc::new(LargeStringArray::from(
                        seqs.iter().map(|&seq| line(seq)).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let ranked_where = |filter: &str, order: &str| -> (Vec<i64>, bool) {
            let sql = format!(
                "SELECT seq FROM logs WHERE {filter} ORDER BY seq {order} LIMIT {RANKED_PATTERN_K}"
            );
            let seqs = conn
                .query_sql(&sql)
                .expect("sql")
                .iter()
                .flat_map(|batch| {
                    let column = batch.column(0).as_primitive::<Int64Type>();
                    (0..column.len())
                        .map(|i| column.value(i))
                        .collect::<Vec<_>>()
                })
                .collect();
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            let filtered = plan.iter().any(|batch| {
                let lines = batch.column(1).as_string::<i32>();
                (0..lines.len()).any(|i| lines.value(i).contains("FilterExec"))
            });
            (seqs, filtered)
        };
        let ranked_by = |pattern: &str, order: &str| {
            ranked_where(&format!("regexp_like(lower(body), '{pattern}')"), order)
        };
        let ranked = |pattern: &str| ranked_by(pattern, "DESC");
        let last = |keep: &dyn Fn(i64) -> bool| -> Vec<i64> {
            (0..2 * RANKED_PATTERN_ROWS)
                .rev()
                .filter(|&seq| keep(seq))
                .take(RANKED_PATTERN_K)
                .collect()
        };
        // `connection` and `action` end in `tion`.
        assert_eq!(
            ranked("tion([^a-z0-9]|$)"),
            (last(&|seq| seq % 4 <= 1), true)
        );
        // `connection` and `conn` start with `conn`.
        assert_eq!(
            ranked("(^|[^a-z0-9])conn"),
            (last(&|seq| seq % 4 == 0 || seq % 4 == 2), false)
        );
        let first: Vec<i64> = (0..2 * RANKED_PATTERN_ROWS)
            .filter(|&seq| seq % 4 <= 1)
            .take(RANKED_PATTERN_K)
            .collect();
        assert_eq!(ranked_by("tion([^a-z0-9]|$)", "ASC"), (first.clone(), true));
        assert_eq!(
            ranked_where(
                "seq >= 0 AND regexp_like(lower(body), 'tion([^a-z0-9]|$)')",
                "ASC"
            ),
            (first, true)
        );
    }

    /// Lines in each table of [`a_whole_dictionary_walk_is_taken_only_where_it_pays`]: enough
    /// distinct terms for the walk's gate to apply.
    const WALK_GATE_ROWS: usize = 70_000;
    /// Words every line of that test's dense table carries besides its id.
    const WALK_GATE_SHARED_WORDS: usize = 20;
    /// Words every line of that test's middling table carries besides its id: about 11 tokens
    /// per distinct term, under the gate's 18 but well above the sparse table's 2.5.
    const WALK_GATE_MIDDLING_WORDS: usize = 10;

    /// A word pattern or fuzzy word whose walk visits every term is answered from the
    /// dictionary only where the column holds enough tokens per distinct term; elsewhere it is a
    /// row filter. A pattern with a word prefix keeps the index either way.
    #[test]
    fn a_whole_dictionary_walk_is_taken_only_where_it_pays() {
        // Two tables of WALK_GATE_ROWS lines, past the gate's floor of distinct terms:
        //  - `sparse`: each line `req <id> code <n> done`, two of its five words its own,
        //    about 2.5 tokens per distinct term;
        //  - `middling`: each line its own id and the same WALK_GATE_MIDDLING_WORDS words, one
        //    of them `done`, about 11 tokens per distinct term;
        //  - `dense`: each line its own id and the same WALK_GATE_SHARED_WORDS words, one of
        //    them `done`, about 21 tokens per distinct term.
        // In each, a suffix count, a fuzzy distinct and a word-start count equal the row
        // filter's; over `sparse` and `middling` the suffix and the fuzzy word are checked
        // through a `FilterExec`, over `dense` neither is; the word-start count keeps the index
        // in all three.
        // This test pins the gate on tokens per distinct term, and the rows either way.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let shared = |words: usize| -> String {
            (0..words - 1)
                .map(|word| format!("word{word}"))
                .chain(["done".to_string()])
                .collect::<Vec<_>>()
                .join(" ")
        };
        let (middling, dense) = (
            shared(WALK_GATE_MIDDLING_WORDS),
            shared(WALK_GATE_SHARED_WORDS),
        );
        let tables: [(&str, Box<dyn Fn(usize) -> String>, bool); 3] = [
            (
                "sparse",
                Box::new(|row| format!("req {row:05}x code {row} done")),
                false,
            ),
            (
                "middling",
                Box::new(|row| format!("id{row:05} {middling}")),
                false,
            ),
            ("dense", Box::new(|row| format!("id{row:05} {dense}")), true),
        ];
        for (name, line, walks) in tables {
            let lines: Vec<String> = (0..WALK_GATE_ROWS).map(&line).collect();
            let table = conn
                .create_table(
                    name,
                    Arc::clone(&schema),
                    IndexSpec::new().fts(FtsField::new("body").analyzer("split_by_non_alpha")),
                )
                .expect("create");
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(LargeStringArray::from(
                    lines.iter().map(String::as_str).collect::<Vec<_>>(),
                ))],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
            let suffix = format!(
                "SELECT count(*) FROM {name} WHERE regexp_like(lower(body), 'one([^a-z0-9]|$)')"
            );
            let oracle = format!(
                "SELECT count(*) FROM {name} \
                 WHERE regexp_like(lower(concat(body, ' ')), 'one([^a-z0-9]|$)')"
            );
            let (want, _) = count_and_filtered(&conn, &oracle);
            assert_eq!(want, WALK_GATE_ROWS as i64, "{oracle}");
            assert_eq!(
                count_and_filtered(&conn, &suffix),
                (want, !walks),
                "{suffix}"
            );
            let fuzzy = format!(
                "SELECT count(DISTINCT rid) FROM (SELECT _id AS rid, \
                 unnest(string_to_array(regexp_replace(lower(body), '[^a-z0-9]+', ' ', 'g'), ' ')) \
                 AS tok FROM {name}) WHERE tok <> '' AND levenshtein(tok, 'dome') <= 1"
            );
            assert_eq!(count_and_filtered(&conn, &fuzzy), (want, !walks), "{fuzzy}");
            let prefix = format!(
                "SELECT count(*) FROM {name} WHERE regexp_like(lower(body), '(^|[^a-z0-9])don')"
            );
            assert_eq!(
                count_and_filtered(&conn, &prefix),
                (want, false),
                "{prefix}"
            );
        }
    }

    /// A word pattern under a plain `LIMIT` scans only the first files whose
    /// matches reach it.
    #[test]
    fn a_limited_word_pattern_scans_only_the_files_its_rows_need() {
        // Four files of six rows, every other row holding `Charge`.
        //  - `LIMIT 2` reads the first file alone, and `LIMIT 5` two, every row
        //    returned matching;
        //  - after deleting the first file's matches, `LIMIT 2` scans the second alone.
        // This test pins the limited exact scan's file count and rows.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("body").analyzer("split_by_non_alpha")),
            )
            .expect("create");
        for file in 0..LIMITED_FILES {
            let bodies: Vec<String> = (0..LIMITED_ROWS)
                .map(|row| match row % 2 {
                    0 => format!("Charge {file}-{row} ok"),
                    _ => format!("refund {file}-{row}"),
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(LargeStringArray::from(
                    bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                ))],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        // The ids only: a scan returning the text would check the pattern over it instead.
        let limited = |n: usize| {
            format!(
                "SELECT _id FROM logs WHERE regexp_like(lower(body), '(^|[^a-z0-9])charg') LIMIT {n}"
            )
        };
        let ids = |sql: &str| -> Vec<String> {
            conn.query_sql(sql)
                .expect("query")
                .iter()
                .flat_map(|batch| {
                    let ids = cast(batch.column(0), &DataType::Utf8).expect("cast");
                    let ids = ids.as_string::<i32>();
                    (0..ids.len())
                        .map(|i| ids.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        // The matching rows' ids, by the regex over the text, which the index does not answer.
        let matching = || -> HashSet<String> {
            ids("SELECT _id FROM logs WHERE regexp_like(lower(concat(body, ' ')), '(^|[^a-z0-9])charg')")
                .into_iter()
                .collect()
        };
        let all_match = |got: &[String]| {
            let matching = matching();
            got.iter().all(|id| matching.contains(id))
        };
        for (n, files) in [(2, 1), (5, 2)] {
            let got = ids(&limited(n));
            assert_eq!((got.len(), all_match(&got)), (n, true), "LIMIT {n}");
            assert_eq!(scanned_files(&conn, &limited(n)), files, "LIMIT {n}");
        }
        for row in (0..LIMITED_ROWS).step_by(2) {
            table
                .delete(col("body").eq(lit(format!("Charge 0-{row} ok"))))
                .expect("delete");
        }
        let got = ids(&limited(2));
        assert_eq!((got.len(), all_match(&got)), (2, true));
        assert_eq!(
            scanned_files(&conn, &limited(2)),
            1,
            "the first file holds no live match, so only the second is scanned"
        );
    }

    /// Files in the moved-conjuncts test's table, and rows in each.
    const MOVED_FILES: usize = 4;
    const MOVED_ROWS: usize = 10;

    /// The conjuncts that move with a word pattern checked over the decoded rows are checked
    /// there too, and still bound the scan.
    #[test]
    fn conjuncts_exact_only_beside_a_decoded_word_pattern_are_checked_and_still_prune() {
        // Four files of ten rows, `seq` 0..9 (range-indexed) in each, every body holding
        // `charge`, `svc = 'billing'` in the first file only.
        //  - `SELECT body ... WHERE regexp_like(...) AND seq >= 2` returns the rows of
        //    `seq >= 2`, as do the `BETWEEN` and `LIKE` spellings and a plain `LIMIT`;
        //  - `SELECT svc, body ... AND svc = 'billing'` returns the first file's rows and scans
        //    that file alone.
        // This test pins that a range or keyword value moved with the pattern is still applied.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("svc", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts(FtsField::new("body").analyzer("split_by_non_alpha"))
                    .fts(FtsField::new("svc").analyzer("keyword"))
                    .range("seq"),
            )
            .expect("create");
        for file in 0..MOVED_FILES {
            let seq: Vec<i64> = (0..MOVED_ROWS as i64).collect();
            let svc = if file == 0 { "billing" } else { "web" };
            let bodies: Vec<String> = (0..MOVED_ROWS)
                .map(|row| format!("charge {file}-{row}"))
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(seq)),
                    Arc::new(LargeStringArray::from(vec![svc; MOVED_ROWS])),
                    Arc::new(LargeStringArray::from(
                        bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let count = |sql: &str| -> usize {
            conn.query_sql(sql)
                .expect("query")
                .iter()
                .map(RecordBatch::num_rows)
                .sum()
        };
        let regex = "regexp_like(lower(body), '(^|[^a-z0-9])charg')";
        for (sql, oracle) in [
            (
                format!("SELECT body FROM logs WHERE {regex} AND seq >= 2"),
                "SELECT body FROM logs WHERE seq + 0 >= 2".to_string(),
            ),
            (
                format!("SELECT body FROM logs WHERE {regex} AND seq >= 2 LIMIT 100"),
                "SELECT body FROM logs WHERE seq + 0 >= 2".to_string(),
            ),
            (
                "SELECT body FROM logs WHERE lower(body) LIKE '%charg%' AND seq BETWEEN 2 AND 4"
                    .to_string(),
                "SELECT body FROM logs WHERE seq + 0 BETWEEN 2 AND 4".to_string(),
            ),
        ] {
            assert_eq!(count(&sql), count(&oracle), "{sql}");
        }
        let keyed = format!("SELECT svc, body FROM logs WHERE {regex} AND svc = 'billing'");
        assert_eq!(count(&keyed), MOVED_ROWS, "{keyed}");
        assert_eq!(scanned_files(&conn, &keyed), 1, "{keyed}");
    }

    /// Rows in the grouped-count test's table, in two files.
    const GROUPED_ROWS: usize = 96;

    /// The grouped-count test's row `row`: `(sev, scope, body)`, with NULL and
    /// empty `sev` values, and `error` in every third body.
    fn grouped_row(row: usize) -> (Option<&'static str>, Option<&'static str>, String) {
        let sev = match row % 6 {
            0 => Some("ERROR"),
            1 | 2 => Some("INFO"),
            3 => Some("WARN"),
            4 => None,
            _ => Some(""),
        };
        let scope = match row % 4 {
            0 => Some("db"),
            1 => Some("http"),
            2 => None,
            _ => Some("cache"),
        };
        let body = match row % 3 {
            0 => format!("error in step {row}"),
            _ => format!("ok in step {row}"),
        };
        (sev, scope, body)
    }

    /// `(group, count)` rows of a grouping's batches, the groups' keys first, sorted.
    fn group_rows(batches: &[RecordBatch]) -> Vec<(Vec<Option<String>>, i64)> {
        let mut out = Vec::new();
        for batch in batches {
            let n = batch.num_columns();
            let keys: Vec<_> = (0..n - 1)
                .map(|c| cast(batch.column(c), &DataType::Utf8).expect("cast key"))
                .collect();
            let counts = batch
                .column(n - 1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count");
            for row in 0..batch.num_rows() {
                let group = keys
                    .iter()
                    .map(|k| {
                        let k = k.as_string::<i32>();
                        k.is_valid(row).then(|| k.value(row).to_string())
                    })
                    .collect();
                out.push((group, counts.value(row)));
            }
        }
        out.sort();
        out
    }

    /// The groups of the grouped-count test's `rows` under `keep`, keyed by `key`.
    fn expected_groups(
        rows: &[usize],
        keep: impl Fn(usize) -> bool,
        key: impl Fn(usize) -> Vec<Option<String>>,
    ) -> Vec<(Vec<Option<String>>, i64)> {
        let mut counts: BTreeMap<Vec<Option<String>>, i64> = BTreeMap::new();
        for &row in rows.iter().filter(|&&row| keep(row)) {
            *counts.entry(key(row)).or_default() += 1;
        }
        counts.into_iter().collect()
    }

    /// Whether `sql`'s plan counts its groups from the postings.
    fn grouped_from_postings(conn: &Connection, sql: &str) -> bool {
        conn.query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain")
            .iter()
            .any(|batch| {
                let lines = batch.column(1).as_string::<i32>();
                (0..lines.len()).any(|i| lines.value(i).contains("__group_counts"))
            })
    }

    /// A grouping of `keyword` columns under a `text_match` is counted from the
    /// postings, and answers as the rows do.
    #[test]
    fn a_grouping_of_keyword_columns_under_a_text_match_is_counted_from_the_postings() {
        // Two keyword keys with NULL and empty values, a text body, two files.
        //  - one key, then two, under `text_match(body, 'error')`: the groups the
        //    rows make, NULL and empty groups included, from the postings;
        //  - the same after a delete;
        //  - under a regex the scan does not answer, the scan groups them, still
        //    right.
        // This test pins the grouped count from the postings against the rows.
        let (conn, _dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("sev", DataType::LargeUtf8, true),
            Field::new("scope", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "logs",
                Arc::clone(&schema),
                IndexSpec::new()
                    .fts("body")
                    .fts(FtsField::new("sev").analyzer("keyword"))
                    .fts(FtsField::new("scope").analyzer("keyword")),
            )
            .expect("create");
        let all: Vec<usize> = (0..GROUPED_ROWS).collect();
        for half in all.chunks(GROUPED_ROWS / 2) {
            let rows: Vec<_> = half.iter().map(|&r| grouped_row(r)).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(
                        rows.iter().map(|(sev, _, _)| *sev).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(
                        rows.iter().map(|(_, scope, _)| *scope).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(
                        rows.iter()
                            .map(|(_, _, body)| body.as_str())
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let error = |row: usize| row.is_multiple_of(3);
        let sev = |row: usize| grouped_row(row).0.map(str::to_string);
        let scope = |row: usize| grouped_row(row).1.map(str::to_string);
        let one = "SELECT sev, count(*) FROM logs WHERE text_match(body, 'error') GROUP BY sev";
        let two = "SELECT sev, scope, count(*) FROM logs WHERE text_match(body, 'error') \
                   GROUP BY sev, scope";
        let check = |rows: &[usize]| {
            for (sql, key) in [
                (
                    one,
                    &(|r| vec![sev(r)]) as &dyn Fn(usize) -> Vec<Option<String>>,
                ),
                (two, &|r| vec![sev(r), scope(r)]),
            ] {
                assert!(grouped_from_postings(&conn, sql), "{sql}");
                assert_eq!(
                    group_rows(&conn.query_sql(sql).expect("grouping")),
                    expected_groups(rows, error, key),
                    "{sql}"
                );
            }
        };
        check(&all);
        table
            .delete(col("body").eq(lit("error in step 0")))
            .expect("delete");
        let kept: Vec<usize> = all.iter().copied().filter(|&r| r != 0).collect();
        check(&kept);

        let regex = "SELECT sev, count(*) FROM logs WHERE regexp_like(body, 'error') GROUP BY sev";
        assert!(!grouped_from_postings(&conn, regex));
        assert_eq!(
            group_rows(&conn.query_sql(regex).expect("regex grouping")),
            expected_groups(&kept, error, |r| vec![sev(r)])
        );
    }

    /// A grouping counted from the postings finds its keys by exact name: one
    /// with a dot is no table's column, and upper case letters stay.
    #[test]
    fn a_grouping_counted_from_the_postings_takes_any_column_name() {
        const ROWS: usize = 40;
        let (conn, _dir) = storage_conn();
        let keys = ["o.a", "o.b", "Sev"];
        let mut fields: Vec<Field> = keys
            .iter()
            .map(|key| Field::new(*key, DataType::LargeUtf8, false))
            .collect();
        fields.push(Field::new("body", DataType::LargeUtf8, false));
        let schema = Arc::new(Schema::new(fields));
        let index = keys
            .iter()
            .fold(IndexSpec::new().fts("body"), |index, key| {
                index.fts(FtsField::new(*key).analyzer("keyword"))
            });
        let table = conn
            .create_table("logs", Arc::clone(&schema), index)
            .expect("create");
        let text = |of: &dyn Fn(usize) -> String| -> ArrayRef {
            Arc::new(LargeStringArray::from_iter_values((0..ROWS).map(of)))
        };
        let columns = vec![
            text(&|row| format!("a{}", row % 2)),
            text(&|row| format!("b{}", row % 3)),
            text(&|row| format!("S{}", row % 5)),
            text(&|row| ["error", "fine"][row % 4 / 3].to_string()),
        ];
        table
            .append(&RecordBatch::try_new(schema, columns).expect("batch"), None)
            .expect("append");
        for keys in [r#""o.a""#, r#""o.a", "o.b""#, r#""Sev""#, r#""Sev", "o.b""#] {
            let counts = |filter: &str| {
                format!("SELECT {keys}, COUNT(*) FROM logs WHERE {filter} GROUP BY {keys}")
            };
            let indexed = counts("text_match(body, 'error')");
            let scanned = counts("regexp_like(body, 'error')");
            assert!(grouped_from_postings(&conn, &indexed), "{indexed}");
            assert!(!grouped_from_postings(&conn, &scanned), "{scanned}");
            assert_eq!(
                group_rows(&conn.query_sql(&indexed).expect("from the postings")),
                group_rows(&conn.query_sql(&scanned).expect("from the rows")),
                "{indexed}"
            );
        }
    }

    /// A statement that calls a search function reads no catalog to resolve the
    /// call, and a table named like a search function still resolves when read
    /// by name.
    #[test]
    fn a_search_function_call_reads_no_catalog() {
        // A table, and one named `bm25_search`; a peer connection whose
        // catalog reads fail once the tables are open.
        //  - a statement calling `bm25_search('docs', ...)` answers, and no
        //    catalog read was tried;
        //  - with catalog reads allowed, `SELECT ... FROM bm25_search` reads the
        //    table of that name, also in a statement that calls the function.
        // This test pins that a table function's name is not looked up as a table.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let writer = connect(&uri).expect("connect writer");
        for (name, titles) in [
            ("docs", &["old one", "charge two"][..]),
            ("bm25_search", &["a", "b", "c"][..]),
        ] {
            writer
                .create_table(name, schema_id_title(), IndexSpec::new().fts("title"))
                .expect("create_table")
                .append(&build_title_batch(titles), None)
                .expect("append");
        }
        let wrappers = Arc::new(Mutex::new(Vec::<Arc<FaultStorage>>::new()));
        let wrapping = Arc::clone(&wrappers);
        let peer = connect_with(
            &uri,
            ConnectOptions::new().with_storage_wrapper(move |inner| {
                let wrapped = FaultStorage::wrap(inner);
                wrapping
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(Arc::clone(&wrapped));
                wrapped
            }),
        )
        .expect("connect peer");
        peer.open_table("docs").expect("open docs");
        let catalogs = wrappers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        for storage in &catalogs {
            storage.fail(FaultOp::Get, CATALOG_PATH, usize::MAX);
        }
        let hits = peer
            .query_sql("SELECT title FROM bm25_search('docs', 'title', 'charge', 10)")
            .expect("search");
        assert_eq!(hits.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        assert_eq!(
            catalogs
                .iter()
                .map(|storage| storage.fired())
                .sum::<usize>(),
            0,
            "no catalog read"
        );
        for storage in &catalogs {
            storage.clear();
        }
        let rows = peer
            .query_sql("SELECT title FROM bm25_search")
            .expect("the table named bm25_search");
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        // One statement that reads the table named `bm25_search` and calls the
        // function of that name: the table is still opened.
        let both = peer
            .query_sql(
                "SELECT (SELECT count(*) FROM bm25_search) AS rows, \
                 (SELECT count(*) FROM bm25_search('docs', 'title', 'charge', 10)) AS hits",
            )
            .expect("the table and the function in one statement");
        let counts: Vec<i64> = (0..both[0].num_columns())
            .map(|c| {
                both[0]
                    .column(c)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("a count")
                    .value(0)
            })
            .collect();
        assert_eq!(counts, vec![3, 1]);
    }

    /// A purge keeps at most `RECLAIM_CONCURRENCY` deletes in flight, as GC
    /// does, however many objects the table holds, and still deletes them
    /// all.
    #[test]
    fn drop_with_purge_bounds_deletes_in_flight() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wrappers = Arc::new(Mutex::new(Vec::<Arc<FaultStorage>>::new()));
        let wrapping = Arc::clone(&wrappers);
        let options = ConnectOptions::new().with_storage_wrapper(move |inner| {
            let wrapped = FaultStorage::wrap(inner);
            wrapping
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Arc::clone(&wrapped));
            wrapped
        });
        let conn = connect_with(dir.path().to_str().expect("utf8 path"), options).expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create")
            .append(&build_title_batch(&["a lazy sleeping fox"]), None)
            .expect("append");

        // More objects under the table's location than one round of
        // deletes may take.
        let location = fs::read_dir(dir.path())
            .expect("read catalog root")
            .flatten()
            .map(|entry| entry.path())
            .find(|path| {
                path.is_dir()
                    && path
                        .file_name()
                        .is_some_and(|name| name.to_string_lossy().starts_with("docs-"))
            })
            .expect("the table's location");
        let filler = location.join("filler");
        fs::create_dir_all(&filler).expect("filler dir");
        for i in 0..RECLAIM_CONCURRENCY + 64 {
            fs::write(filler.join(i.to_string()), b"x").expect("filler object");
        }

        conn.drop_table("docs", true).expect("drop with purge");

        let mut left = 0;
        let mut dirs = vec![location];
        while let Some(d) = dirs.pop() {
            for entry in fs::read_dir(&d).into_iter().flatten().flatten() {
                if entry.path().is_dir() {
                    dirs.push(entry.path());
                } else {
                    left += 1;
                }
            }
        }
        assert_eq!(left, 0, "the purge deletes every object");
        let most = wrappers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|wrapped| wrapped.most_deletes_in_flight())
            .max()
            .expect("a wrapped provider");
        assert!(
            (2..=RECLAIM_CONCURRENCY).contains(&most),
            "the purge runs deletes side by side, at most {RECLAIM_CONCURRENCY}; saw {most}"
        );
    }

    #[test]
    fn duplicate_create_on_storage_leaks_no_subtree() {
        // Top-level physical roots for the table are its unique
        // `<name>-...` location directories under the catalog root.
        fn location_dirs(dir: &Path, prefix: &str) -> usize {
            fs::read_dir(dir)
                .expect("read catalog root")
                .flatten()
                .filter(|e| {
                    e.path().is_dir() && e.file_name().to_string_lossy().starts_with(prefix)
                })
                .count()
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");

        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("first create");
        assert_eq!(location_dirs(dir.path(), "docs-"), 1);

        let again = conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"));
        assert!(matches!(again, Err(InfinoError::AlreadyExists(_))));
        assert_eq!(
            location_dirs(dir.path(), "docs-"),
            1,
            "a rejected re-create must not leave an orphaned location"
        );
    }

    #[test]
    fn query_sql_resolves_tables_by_catalog_name() {
        use arrow_array::Int64Array;

        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(
            &build_title_batch(&["the quick brown fox", "a lazy dog"]),
            None,
        )
        .expect("append docs");
        let more = conn
            .create_table("more", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create more");
        more.append(&build_title_batch(&["hello world"]), None)
            .expect("append more");

        // Resolved by catalog name (not the old hardcoded `supertable`).
        let batches = conn
            .query_sql("SELECT COUNT(*) AS n FROM docs")
            .expect("count docs");
        let n = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64 count")
            .value(0);
        assert_eq!(n, 2, "docs has two rows");

        // Two catalog tables registered into one query.
        let rows: usize = conn
            .query_sql("SELECT title FROM docs UNION ALL SELECT title FROM more")
            .expect("union across tables")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 3, "2 from docs + 1 from more");
    }

    /// A three-value `title` over two superfiles, so a grouped count merges two superfiles'
    /// value counts.
    fn create_cab_types(conn: &Connection, name: &str) {
        let table = conn
            .create_table(name, schema_id_title(), IndexSpec::new())
            .expect("create");
        table
            .append(&build_title_batch(&["yellow", "green", "yellow"]), None)
            .expect("append 1");
        table
            .append(&build_title_batch(&["fhv", "yellow"]), None)
            .expect("append 2");
    }

    /// `(group, count)` rows of a grouped count, sorted by group.
    fn grouped_counts(batches: &[RecordBatch]) -> Vec<(String, i64)> {
        let mut rows = Vec::new();
        for batch in batches {
            let groups = batch
                .column(0)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("LargeUtf8 group");
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 count");
            for i in 0..batch.num_rows() {
                rows.push((groups.value(i).to_string(), counts.value(i)));
            }
        }
        rows.sort();
        rows
    }

    /// Whether `EXPLAIN` output plans a scan of any table.
    fn scans(explained: &[RecordBatch]) -> bool {
        crate::supertable::query::covered_agg::reads_a_table(
            &pretty_format_batches(explained)
                .expect("format plan")
                .to_string(),
        )
    }

    /// `GROUP BY col, COUNT(*)` and a single-column filtered `COUNT(*)` are answered from the
    /// manifest's value counts through the public API, with no scan.
    #[test]
    fn query_sql_answers_covered_aggregates_from_manifest_stats() {
        let conn = connect("memory://").expect("connect");
        create_cab_types(&conn, "cabs");

        let grouped = "SELECT title, count(*) FROM cabs GROUP BY title";
        assert_eq!(
            grouped_counts(&conn.query_sql(grouped).expect("grouped")),
            vec![
                ("fhv".to_string(), 1),
                ("green".to_string(), 1),
                ("yellow".to_string(), 3)
            ]
        );
        let filtered = "SELECT count(*) FROM cabs WHERE title = 'yellow'";
        let n = conn.query_sql(filtered).expect("filtered")[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64 count")
            .value(0);
        assert_eq!(n, 3);

        for sql in [grouped, filtered] {
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            assert!(
                !scans(&plan),
                "answered from manifest stats, no scan: {sql}"
            );
        }
        // The groups are one batch the plan scans, not a `VALUES` list of
        // literals, which every optimizer pass would rewrite.
        let plan = pretty_format_batches(
            &conn
                .query_sql(&format!("EXPLAIN {grouped}"))
                .expect("explain"),
        )
        .expect("format plan")
        .to_string();
        assert!(
            plan.contains(crate::supertable::query::covered_agg::STATISTICS_GROUPS_TABLE)
                && !plan.contains("Values:"),
            "{plan}"
        );
    }

    /// `count(col)` over files that leave the column out, because none of their rows set it,
    /// is still answered from the manifest's statistics: such a file holds the column null in
    /// every row. And it counts right.
    #[test]
    fn count_of_a_column_some_files_leave_out_is_answered_from_stats() {
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("note", DataType::Int64, true),
        ]));
        let table = conn
            .create_table("notes", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let rows = |titles: &[&str], notes: Vec<Option<i64>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(Int64Array::from(notes)),
                ],
            )
            .expect("batch")
        };
        table
            .append(&rows(&["a", "b", "c"], vec![Some(1), None, Some(3)]), None)
            .expect("append with notes");
        table
            .append(&rows(&["d", "e"], vec![None, None]), None)
            .expect("append without notes");
        let entries = table
            .local_handle()
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        assert!(
            entries.iter().any(|e| e
                .physical_schema
                .as_ref()
                .is_some_and(|p| p.column_by_name("note").is_none())),
            "the second write leaves `note` out"
        );

        let sql = "SELECT count(note), count(*) FROM notes";
        let batch = &conn.query_sql(sql).expect("count")[0];
        let column = |i: usize| {
            batch
                .column(i)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 count")
                .value(0)
        };
        assert_eq!((column(0), column(1)), (2, 5));
        let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
        assert!(!scans(&plan), "answered from manifest stats, no scan");
    }

    /// A filter on a flag column alone (`flag`, `NOT flag`, `flag IS TRUE`), which the planner
    /// simplifies `flag = true` to, is counted from the manifest's value counts with no scan, and
    /// reads only the files that can hold a match.
    #[test]
    fn a_flag_filter_is_counted_from_stats() {
        flag_filter_counts(false);
    }

    /// [`a_flag_filter_is_counted_from_stats`] on a stored table read after a reopen: the flag's
    /// value counts come back from storage and the manifest is opened again.
    #[test]
    fn a_flag_filter_is_counted_from_stats_after_a_reopen() {
        flag_filter_counts(true);
    }

    /// The flag counts and rows of [`a_flag_filter_is_counted_from_stats`], on a table in memory,
    /// or, when `durable`, on one stored and reopened before it is read.
    fn flag_filter_counts(durable: bool) {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = match durable {
            true => dir.path().to_str().expect("utf8 path"),
            false => "memory://",
        };
        let conn = connect(uri).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("quiet", DataType::Boolean, true),
        ]));
        let table = conn
            .create_table("flags", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let rows = |titles: &[&str], quiet: Vec<Option<bool>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(BooleanArray::from(quiet)),
                ],
            )
            .expect("batch")
        };
        table
            .append(&rows(&["a", "b", "c"], vec![Some(false); 3]), None)
            .expect("append all false");
        table
            .append(
                &rows(&["d", "e", "f"], vec![Some(true), None, Some(false)]),
                None,
            )
            .expect("append mixed");
        let conn = match durable {
            true => reopen(&dir),
            false => conn,
        };
        let count = |sql: &str| {
            conn.query_sql(sql).expect(sql)[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 count")
                .value(0)
        };
        for (sql, want) in [
            ("SELECT count(*) FROM flags WHERE quiet", 1),
            ("SELECT count(*) FROM flags WHERE quiet = true", 1),
            ("SELECT count(*) FROM flags WHERE quiet IS TRUE", 1),
            ("SELECT count(*) FROM flags WHERE NOT quiet", 4),
            ("SELECT count(*) FROM flags WHERE quiet IS FALSE", 4),
        ] {
            assert_eq!(count(sql), want, "{sql}");
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            assert!(
                !scans(&plan),
                "answered from manifest stats, no scan: {sql}"
            );
        }
        let titles = |sql: &str| {
            let mut out: Vec<String> = conn
                .query_sql(sql)
                .expect(sql)
                .iter()
                .flat_map(|b| {
                    let t = b.column(0).as_string::<i64>();
                    (0..b.num_rows())
                        .map(|i| t.value(i).to_string())
                        .collect::<Vec<_>>()
                })
                .collect();
            out.sort();
            out
        };
        assert_eq!(titles("SELECT title FROM flags WHERE quiet"), vec!["d"]);
        assert_eq!(
            titles("SELECT title FROM flags WHERE NOT quiet"),
            vec!["a", "b", "c", "f"]
        );
        assert_eq!(
            titles("SELECT title FROM flags WHERE quiet IS NOT TRUE"),
            vec!["a", "b", "c", "e", "f"]
        );
    }

    /// Flag filters answer like the row filter they stand for, whether the files are counted,
    /// classified on the flag's statistics or scanned: counts, sums and extremes under `quiet`
    /// and `NOT quiet`, the NULL-keeping `IS NOT TRUE` / `IS NOT FALSE`, and `OR` of two flags,
    /// over an all-false file, a mixed one and an all-true one holding a NULL.
    #[test]
    fn flag_filters_answer_like_row_filters() {
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("quiet", DataType::Boolean, true),
            Field::new("loud", DataType::Boolean, true),
            Field::new("n", DataType::Int64, false),
        ]));
        let table = conn
            .create_table("flags", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        for (quiet, loud, n) in [
            (
                [Some(false), Some(false), Some(false)],
                [Some(true), Some(false), Some(false)],
                [1_i64, 2, 3],
            ),
            (
                [Some(true), None, Some(false)],
                [Some(false), Some(false), Some(true)],
                [10, 20, 30],
            ),
            (
                [Some(true), Some(true), None],
                [Some(false), Some(false), Some(false)],
                [100, 200, 300],
            ),
        ] {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(BooleanArray::from(quiet.to_vec())),
                    Arc::new(BooleanArray::from(loud.to_vec())),
                    Arc::new(Int64Array::from(n.to_vec())),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let value = |sql: &str| {
            conn.query_sql(sql).expect(sql)[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 result")
                .value(0)
        };
        for (sql, want) in [
            ("SELECT count(*) FROM flags WHERE quiet", 3),
            ("SELECT count(*) FROM flags WHERE NOT quiet", 4),
            ("SELECT count(*) FROM flags WHERE quiet IS NOT TRUE", 6),
            ("SELECT count(*) FROM flags WHERE quiet IS NOT FALSE", 5),
            ("SELECT sum(n) FROM flags WHERE quiet", 310),
            ("SELECT max(n) FROM flags WHERE quiet", 200),
            ("SELECT min(n) FROM flags WHERE quiet", 10),
            ("SELECT sum(n) FROM flags WHERE NOT quiet", 36),
            ("SELECT max(n) FROM flags WHERE NOT quiet", 30),
            ("SELECT min(n) FROM flags WHERE NOT quiet", 1),
            ("SELECT count(*) FROM flags WHERE quiet OR loud", 5),
            ("SELECT count(*) FROM flags WHERE NOT quiet OR loud", 4),
            ("SELECT sum(n) FROM flags WHERE quiet OR loud", 341),
            ("SELECT count(*) FROM flags WHERE quiet AND NOT loud", 3),
        ] {
            assert_eq!(value(sql), want, "{sql}");
        }
    }

    /// A file whose rows all hold `false` in a flag column keeps the column, listed in its
    /// physical schema like any other, and records the flag's statistics on its manifest entry by
    /// id. Filters and counts over the flag are right on a fresh connection that reads the
    /// entries back, and the counts the statistics answer are answered without a scan.
    #[test]
    fn an_all_false_flag_is_recorded_constant_and_still_answers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("quiet", DataType::Boolean, true),
        ]));
        let rows = |titles: &[&str], quiet: Vec<Option<bool>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(BooleanArray::from(quiet)),
                ],
            )
            .expect("batch")
        };
        {
            let conn = connect(&uri).expect("connect");
            let table = conn
                .create_table("flags", Arc::clone(&schema), IndexSpec::new())
                .expect("create");
            table
                .append(&rows(&["a", "b", "c"], vec![Some(false); 3]), None)
                .expect("append all false");
            table
                .append(&rows(&["d", "e"], vec![Some(true), None]), None)
                .expect("append mixed");
            let reader = table.local_handle().reader().expect("reader");
            let quiet = reader.manifest().field_id("quiet").expect("quiet");
            let entries = reader.manifest().get_all_superfiles().to_vec();
            let entry = |n_docs: u64| {
                entries
                    .iter()
                    .find(|e| e.n_docs == n_docs)
                    .expect("one entry per append")
            };
            for e in [entry(3), entry(2)] {
                let physical = e.physical_schema.as_ref().expect("stamped");
                assert!(
                    physical.column_by_id(quiet).is_some(),
                    "the file keeps the column"
                );
            }
            assert!(
                entry(3)
                    .constant_columns
                    .as_ref()
                    .is_some_and(|all| all.contains(quiet))
            );
            assert!(entry(2).constant_columns.is_none());
        }
        let conn = connect(&uri).expect("reconnect");
        for (sql, want) in [
            ("SELECT count(*) FROM flags WHERE quiet = true", 1),
            ("SELECT count(*) FROM flags WHERE quiet = false", 3),
            ("SELECT count(*) FROM flags WHERE NOT quiet", 3),
            ("SELECT count(*) FROM flags WHERE quiet IS NULL", 1),
            ("SELECT count(*) FROM flags WHERE quiet IS NOT NULL", 4),
            ("SELECT count(quiet) FROM flags", 4),
            (
                "SELECT count(*) FROM flags WHERE quiet = false AND title = 'b'",
                1,
            ),
        ] {
            let n = conn.query_sql(sql).expect(sql)[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 count")
                .value(0);
            assert_eq!(n, want, "{sql}");
        }
        for sql in [
            "SELECT count(quiet) FROM flags",
            "SELECT min(quiet), max(quiet) FROM flags",
        ] {
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            assert!(!scans(&plan), "{sql} answered from statistics");
        }
    }

    /// What a flag column holds across the table, counted from its scanned rows: the truth the
    /// answers read from statistics are held to.
    #[derive(Debug, PartialEq)]
    struct FlagTruth {
        true_rows: i64,
        false_rows: i64,
        null_rows: i64,
        min: String,
        max: String,
    }

    /// [`FlagTruth`] of `flag` in `table`, from its rows, and the same five figures asked the
    /// ways the statistics answer them, which must agree.
    fn assert_flag_answers_match_rows(conn: &Connection, table: &str, flag: &str, step: &str) {
        let scanned = conn
            .query_sql(&format!("SELECT title, {flag} FROM {table}"))
            .expect("scan");
        let (mut true_rows, mut false_rows, mut null_rows) = (0, 0, 0);
        for batch in &scanned {
            let values = batch.column(1).as_boolean();
            for i in 0..values.len() {
                match values.is_valid(i).then(|| values.value(i)) {
                    Some(true) => true_rows += 1,
                    Some(false) => false_rows += 1,
                    None => null_rows += 1,
                }
            }
        }
        let bound = |want: bool| match (true_rows > 0, false_rows > 0) {
            (false, false) => "".to_owned(),
            (t, f) => (if want { t } else { !f }).to_string(),
        };
        let truth = FlagTruth {
            true_rows,
            false_rows,
            null_rows,
            min: bound(false),
            max: bound(true),
        };
        let one = |sql: String| {
            let batches = conn.query_sql(&sql).expect(&sql);
            array_value_to_string(batches[0].column(0), 0).expect("value as text")
        };
        let count = |sql: String| one(sql).parse::<i64>().expect("a count");
        let answered = FlagTruth {
            true_rows: count(format!("SELECT count(*) FROM {table} WHERE {flag}")),
            false_rows: count(format!("SELECT count(*) FROM {table} WHERE NOT {flag}")),
            null_rows: count(format!("SELECT count(*) FROM {table} WHERE {flag} IS NULL")),
            min: one(format!("SELECT min({flag}) FROM {table}")),
            max: one(format!("SELECT max({flag}) FROM {table}")),
        };
        assert_eq!(answered, truth, "{flag} {step}");
        for (sql, want) in [
            (
                format!("SELECT count(*) FROM {table} WHERE {flag} = false"),
                false_rows,
            ),
            (
                format!("SELECT count(*) FROM {table} WHERE {flag} IS NOT TRUE"),
                false_rows + null_rows,
            ),
            (
                format!("SELECT count({flag}) FROM {table}"),
                true_rows + false_rows,
            ),
        ] {
            assert_eq!(count(sql.clone()), want, "{sql} {step}");
        }
    }

    /// Every column of every file of `table` whose statistics are those of one value throughout
    /// is recorded on its entry as constant, whichever path wrote the file: so a writer that
    /// stopped recording them shows here, not only as a slower query.
    fn assert_constant_columns_recorded(conn: &Connection, table: &str, step: &str) {
        let handle = conn.open_table(table).expect("open");
        let reader = handle.local_handle().reader().expect("reader");
        for entry in reader.manifest().get_all_superfiles() {
            for (column, found) in entry.scalar_stats.columns() {
                let stats = found.stats();
                let rebuilt = stats
                    .constant_value(entry.n_docs)
                    .and_then(|value| ScalarStatsAgg::constant(&value, entry.n_docs));
                if column == FieldId::ID_COLUMN
                    || stats.min.data_type().is_floating()
                    || rebuilt.as_ref() != Some(&stats)
                {
                    continue;
                }
                assert!(
                    entry
                        .constant_columns
                        .as_ref()
                        .is_some_and(|constant| constant.contains(column)),
                    "{table}: column {column:?} of a {}-row file is constant but not recorded {step}",
                    entry.n_docs
                );
            }
        }
    }

    /// Answers about flag columns read from statistics equal what the rows hold, through every
    /// change a table goes through: files that are all false, false with nulls, false with a
    /// true, and all null; an update that turns an all-false file's row true; a delete; a rename;
    /// a compaction that merges the files; and a fresh connection that reads it all back.
    #[test]
    fn flag_answers_from_statistics_match_the_rows_through_every_change() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("quiet", DataType::Boolean, true),
            Field::new("loud", DataType::Boolean, true),
        ]));
        let rows = |titles: &[&str], quiet: Vec<Option<bool>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(BooleanArray::from(quiet)),
                    Arc::new(BooleanArray::from(vec![Some(false); titles.len()])),
                ],
            )
            .expect("batch")
        };
        let check = |conn: &Connection, flags: [&str; 2], step: &str| {
            for flag in flags {
                assert_flag_answers_match_rows(conn, "flags", flag, step);
            }
            assert_constant_columns_recorded(conn, "flags", step);
        };
        {
            let conn = connect(&uri).expect("connect");
            let table = conn
                .create_table("flags", Arc::clone(&schema), IndexSpec::new())
                .expect("create");
            for (titles, quiet) in [
                (&["a", "b", "c"][..], vec![Some(false); 3]),
                (&["d", "e"][..], vec![Some(false), None]),
                (&["f", "g"][..], vec![Some(false), Some(true)]),
                (&["h", "i"][..], vec![None, None]),
            ] {
                table.append(&rows(titles, quiet), None).expect("append");
            }
            check(&conn, ["quiet", "loud"], "after the appends");
            for flag in ["quiet", "loud"] {
                for sql in [
                    format!("SELECT count({flag}) FROM flags"),
                    format!("SELECT min({flag}), max({flag}) FROM flags"),
                ] {
                    let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
                    assert!(!scans(&plan), "{sql} answered from statistics");
                }
            }

            table
                .update(col("title").eq(lit("b")), &rows(&["b"], vec![Some(true)]))
                .expect("update");
            check(&conn, ["quiet", "loud"], "after an update");

            table.delete(col("title").eq(lit("g"))).expect("delete");
            check(&conn, ["quiet", "loud"], "after a delete");

            let quiet = conn
                .schema("flags")
                .expect("schema")
                .fields()
                .iter()
                .find(|f| f.name == "quiet")
                .expect("quiet")
                .id;
            conn.apply_schema(
                "flags",
                &SchemaPatch::new(vec![FieldPatch::named("hushed").with_id(quiet)]),
                None,
            )
            .expect("rename");
            check(&conn, ["hushed", "loud"], "after a rename");

            conn.open_table("flags")
                .expect("open")
                .optimize(&OptimizeOptions::compact(CompactionSettings {
                    min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                    ..CompactionSettings::default()
                }))
                .expect("optimize");
            check(&conn, ["hushed", "loud"], "after a compaction");
        }
        let conn = connect(&uri).expect("reconnect");
        check(&conn, ["hushed", "loud"], "on a fresh connection");

        // A flag converted to another type reads as the converted values, and its statistics,
        // recorded as constant or not, still answer as the rows do.
        conn.apply_schema(
            "flags",
            &SchemaPatch::new(vec![FieldPatch::named("loud").with_type(DataType::Int64)]),
            None,
        )
        .expect("convert");
        let scanned: Vec<Option<i64>> = conn
            .query_sql("SELECT loud FROM flags")
            .expect("scan")
            .iter()
            .flat_map(|batch| {
                let values = batch.column(0).as_primitive::<Int64Type>();
                (0..values.len())
                    .map(|i| values.is_valid(i).then(|| values.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        let present: Vec<i64> = scanned.iter().flatten().copied().collect();
        let one = |sql: &str| {
            let batches = conn.query_sql(sql).expect(sql);
            array_value_to_string(batches[0].column(0), 0).expect("value as text")
        };
        assert_eq!(
            one("SELECT count(loud) FROM flags"),
            present.len().to_string()
        );
        assert_eq!(
            one("SELECT count(*) FROM flags WHERE loud = 0"),
            present.iter().filter(|v| **v == 0).count().to_string()
        );
        let bound = |v: Option<&i64>| v.map(i64::to_string).unwrap_or_default();
        assert_eq!(
            one("SELECT min(loud) FROM flags"),
            bound(present.iter().min())
        );
        assert_eq!(
            one("SELECT max(loud) FROM flags"),
            bound(present.iter().max())
        );
        assert_constant_columns_recorded(&conn, "flags", "after a conversion");
    }

    /// Columns of other types that hold one value throughout a file (a string, an integer) are
    /// recorded as constant too, and every answer their statistics give is the rows' answer,
    /// before and after a reconnect, with counts and bounds answered without a scan. A column
    /// null throughout the file is not stored in it at all, as before.
    #[test]
    fn constant_columns_of_any_type_answer_as_their_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("region", DataType::Utf8, true),
            Field::new("n", DataType::Int64, true),
            Field::new("empty", DataType::Int64, true),
        ]));
        let rows = |titles: &[&str], region: Vec<Option<&str>>, n: Vec<Option<i64>>, empty| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(StringArray::from(region)),
                    Arc::new(Int64Array::from(n)),
                    Arc::new(Int64Array::from(empty)),
                ],
            )
            .expect("batch")
        };
        // (sql, answer): a file constant in every column, then one constant in none.
        let answers: &[(&str, &str)] = &[
            ("SELECT count(region) FROM t", "4"),
            ("SELECT count(*) FROM t WHERE region = 'eu'", "4"),
            ("SELECT count(*) FROM t WHERE region IS NULL", "1"),
            ("SELECT min(region) FROM t", "eu"),
            ("SELECT max(region) FROM t", "eu"),
            ("SELECT count(n) FROM t", "4"),
            ("SELECT count(*) FROM t WHERE n = 5", "3"),
            ("SELECT min(n) FROM t", "5"),
            ("SELECT max(n) FROM t", "9"),
            ("SELECT sum(n) FROM t", "24"),
            ("SELECT count(empty) FROM t", "1"),
            ("SELECT count(*) FROM t WHERE empty IS NULL", "4"),
            ("SELECT max(empty) FROM t", "2"),
        ];
        let check = |conn: &Connection, step: &str| {
            for (sql, want) in answers {
                let batches = conn.query_sql(sql).expect(sql);
                let got = array_value_to_string(batches[0].column(0), 0).expect("text");
                assert_eq!(got, *want, "{sql} {step}");
            }
            assert_constant_columns_recorded(conn, "t", step);
        };
        {
            let conn = connect(&uri).expect("connect");
            let table = conn
                .create_table("t", Arc::clone(&schema), IndexSpec::new())
                .expect("create");
            table
                .append(
                    &rows(
                        &["a", "b", "c"],
                        vec![Some("eu"); 3],
                        vec![Some(5); 3],
                        vec![None; 3],
                    ),
                    None,
                )
                .expect("append constant");
            table
                .append(
                    &rows(
                        &["d", "e"],
                        vec![Some("eu"), None],
                        vec![Some(9), None],
                        vec![Some(2), None],
                    ),
                    None,
                )
                .expect("append mixed");
            let reader = table.local_handle().reader().expect("reader");
            let entries = reader.manifest().get_all_superfiles().to_vec();
            let constant = entries
                .iter()
                .find(|e| e.n_docs == 3)
                .and_then(|e| e.constant_columns.clone())
                .expect("the constant file records its columns");
            for name in ["region", "n"] {
                let id = reader.manifest().field_id(name).expect(name);
                assert!(constant.contains(id), "{name} is recorded");
            }
            // A column no row of the file sets is left out of the file, as before, and so has
            // no statistics to record: it reads back as null like any column a file lacks.
            let empty = reader.manifest().field_id("empty").expect("empty");
            assert!(!constant.contains(empty));
            check(&conn, "after the appends");
            for sql in [
                "SELECT count(region) FROM t",
                "SELECT min(n), max(n) FROM t",
                "SELECT count(empty) FROM t",
            ] {
                let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
                assert!(!scans(&plan), "{sql} answered from statistics");
            }
        }
        check(&connect(&uri).expect("reconnect"), "on a fresh connection");
    }

    /// The titles `sql` selects from `conn`, sorted.
    fn titles_of(conn: &Connection, sql: &str) -> Vec<String> {
        let mut out: Vec<String> = conn
            .query_sql(sql)
            .expect(sql)
            .iter()
            .flat_map(|b| {
                let titles = b.column(0).as_string::<i64>();
                (0..b.num_rows())
                    .map(|i| titles.value(i).to_string())
                    .collect::<Vec<_>>()
            })
            .collect();
        out.sort();
        out
    }

    /// The plan `EXPLAIN` gives for `sql` on `conn`, as text.
    fn plan_of(conn: &Connection, sql: &str) -> String {
        let explain = format!("EXPLAIN {sql}");
        pretty_format_batches(&conn.query_sql(&explain).expect(&explain))
            .expect("format plan")
            .to_string()
    }

    /// A filter of boolean columns tested true (`a`, `a = true`, `a IS TRUE`, and `AND` / `OR`
    /// of them) is answered from the flag index, the rows where each column is true kept as
    /// the postings of its id: the scan applies it whole, so no row filter is left above it, and
    /// it gives the rows the row filter would, NULLs included. A `NOT` (or `IS FALSE`) of a flag
    /// beside a positive conjunct is answered there too: exactly in a file whose statistics count
    /// no NULL in the flag (the first), and in one that holds a NULL in it (the second, and the
    /// compacted file) by checking the positive rows the flag is not true in, so a row where it
    /// is NULL is not kept. A `NOT` alone stays a row filter. A compaction carries the index.
    #[test]
    fn flag_filters_are_answered_from_the_flag_index() {
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("a", DataType::Boolean, true),
            Field::new("b", DataType::Boolean, true),
        ]));
        let table = conn
            .create_table("flags", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let rows = |titles: &[&str], a: Vec<Option<bool>>, b: Vec<Option<bool>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(BooleanArray::from(a)),
                    Arc::new(BooleanArray::from(b)),
                ],
            )
            .expect("batch")
        };
        table
            .append(
                &rows(
                    &["p", "q", "r"],
                    vec![Some(true), Some(true), Some(false)],
                    vec![Some(true), Some(false), Some(true)],
                ),
                None,
            )
            .expect("append");
        table
            .append(
                &rows(
                    &["s", "t", "u"],
                    vec![Some(false), Some(true), None],
                    vec![Some(false), None, Some(false)],
                ),
                None,
            )
            .expect("append");
        let indexed: &[(&str, &[&str])] = &[
            ("a", &["p", "q", "t"]),
            ("a = true", &["p", "q", "t"]),
            ("a IS TRUE", &["p", "q", "t"]),
            ("a AND b", &["p"]),
            ("a OR b", &["p", "q", "r", "t"]),
            ("(a OR b) AND b", &["p", "r"]),
            ("a AND NOT b", &["q"]),
            ("a AND b IS FALSE", &["q"]),
            ("(a OR b) AND NOT a", &["r"]),
            ("b AND NOT a", &["r"]),
        ];
        // Answered right however the planner rewrites it: `b = false` may become `NOT b`.
        let either: &[(&str, &[&str])] = &[("a AND b = false", &["q"])];
        let filtered: &[(&str, &[&str])] = &[
            ("a IS NOT TRUE", &["r", "s", "u"]),
            ("NOT a", &["r", "s"]),
            ("a IS FALSE", &["r", "s"]),
            ("a AND title = 'q'", &["q"]),
        ];
        let check = |stage: &str| {
            for &(filter, want) in indexed.iter().chain(filtered).chain(either) {
                let sql = format!("SELECT title FROM flags WHERE {filter}");
                assert_eq!(titles_of(&conn, &sql), want, "{stage}: {sql}");
                let count = format!("SELECT count(*) FROM flags WHERE {filter}");
                let n = conn.query_sql(&count).expect(&count)[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("Int64 count")
                    .value(0);
                assert_eq!(n as usize, want.len(), "{stage}: {count}");
            }
            for &(filter, _) in indexed {
                let sql = format!("EXPLAIN SELECT title FROM flags WHERE {filter}");
                let plan = pretty_format_batches(&conn.query_sql(&sql).expect(&sql))
                    .expect("format plan")
                    .to_string();
                assert!(
                    !plan.contains("Filter: "),
                    "{stage}: the flag index answers {filter} whole:\n{plan}"
                );
            }
            for &(filter, _) in filtered {
                let plan = plan_of(&conn, &format!("SELECT title FROM flags WHERE {filter}"));
                assert!(
                    plan.contains("Filter: "),
                    "{stage}: {filter} stays a row filter:\n{plan}"
                );
            }
        };
        check("appended");
        let flagged = || {
            let reader = table.local_handle().reader().expect("reader");
            let entries = reader.manifest().get_all_superfiles().to_vec();
            entries
                .iter()
                .all(|e| e.fts_summary.contains_key(&FieldId::FLAGS))
        };
        assert!(flagged(), "every superfile holds the flag index");
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: 2,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        assert_eq!(
            table
                .local_handle()
                .reader()
                .expect("reader")
                .n_superfiles(),
            1,
            "the compaction merged both files"
        );
        assert!(flagged(), "the merged superfile holds the flag index");
        check("compacted");
    }

    /// A table's first boolean columns, added after files without one were written, give the
    /// files written since a flag index the earlier ones lack: their merge derives it for every
    /// row from the rows themselves, and filters on the flags read it. The table is wider than a
    /// merge writes at once, so the merge writes each row group a range of columns at a time and
    /// collects each row's flags across the ranges: flags in the first, a middle and the last
    /// range all answer, alone and together.
    #[test]
    fn a_wide_merge_derives_the_flag_index_a_file_lacks() {
        // Two whole ranges of columns and part of a third.
        const FLAGS: usize = PASS_FIELDS * 2 + 22;
        const ROWS: usize = 40;
        // Row `r` holds flag `f` true when `(r + f) % TRUE_EVERY == 0`, NULL when
        // `(r + f) % NULL_EVERY == 0`, and false otherwise. Flags `TRUE_EVERY` apart are
        // therefore true in the same rows.
        const TRUE_EVERY: usize = 7;
        const NULL_EVERY: usize = 11;
        // A flag in the second range, a little past its first column.
        const MIDDLE: usize = PASS_FIELDS + 3;
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let plain = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let table = conn
            .create_table("late", Arc::clone(&plain), IndexSpec::new())
            .expect("create");
        let early = RecordBatch::try_new(
            Arc::clone(&plain),
            vec![Arc::new(LargeStringArray::from(vec!["early0", "early1"]))],
        )
        .expect("batch");
        table.append(&early, None).expect("append without a flag");
        let name = |f: usize| format!("f{f:03}");
        table
            .apply_schema(
                &SchemaPatch::new(
                    (0..FLAGS)
                        .map(|f| FieldPatch::named(name(f)).with_type(DataType::Boolean))
                        .collect(),
                ),
                None,
            )
            .expect("add the flags");
        let value = |r: usize, f: usize| match ((r + f) % TRUE_EVERY, (r + f) % NULL_EVERY) {
            (0, _) => Some(true),
            (_, 0) => None,
            _ => Some(false),
        };
        let mut fields = vec![Field::new("title", DataType::LargeUtf8, false)];
        fields.extend((0..FLAGS).map(|f| Field::new(name(f), DataType::Boolean, true)));
        let mut columns: Vec<ArrayRef> = vec![Arc::new(LargeStringArray::from(
            (0..ROWS).map(|r| format!("row{r:02}")).collect::<Vec<_>>(),
        ))];
        columns.extend((0..FLAGS).map(|f| {
            Arc::new(BooleanArray::from(
                (0..ROWS).map(|r| value(r, f)).collect::<Vec<_>>(),
            )) as ArrayRef
        }));
        let wide = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).expect("batch");
        table.append(&wide, None).expect("append with the flags");
        let rows_where = |keep: &dyn Fn(usize) -> bool| -> Vec<String> {
            (0..ROWS)
                .filter(|&r| keep(r))
                .map(|r| format!("row{r:02}"))
                .collect()
        };
        let (first, middle, last) = (0, MIDDLE, FLAGS - 1);
        let check = |stage: &str| {
            for f in [first, middle, last] {
                let sql = format!("SELECT title FROM late WHERE {}", name(f));
                let want = rows_where(&|r| value(r, f) == Some(true));
                assert_eq!(titles_of(&conn, &sql), want, "{stage}: {sql}");
            }
            let sql = format!(
                "SELECT title FROM late WHERE {} OR {}",
                name(first),
                name(last)
            );
            let want =
                rows_where(&|r| value(r, first) == Some(true) || value(r, last) == Some(true));
            assert_eq!(titles_of(&conn, &sql), want, "{stage}: {sql}");
            // True in the same rows, so their AND is either's rows.
            let sql = format!(
                "SELECT title FROM late WHERE {} AND {}",
                name(middle),
                name(middle + TRUE_EVERY)
            );
            let want = rows_where(&|r| value(r, middle) == Some(true));
            assert_eq!(titles_of(&conn, &sql), want, "{stage}: {sql}");
            let sql = format!("SELECT title FROM late WHERE {} IS NOT TRUE", name(last));
            let mut want = vec!["early0".to_string(), "early1".to_string()];
            want.extend(rows_where(&|r| value(r, last) != Some(true)));
            want.sort();
            assert_eq!(titles_of(&conn, &sql), want, "{stage}: {sql}");
            // A NULL in the negated flag keeps the row out, as the row filter would.
            let sql = format!(
                "SELECT title FROM late WHERE {} AND NOT {}",
                name(first),
                name(last)
            );
            let want =
                rows_where(&|r| value(r, first) == Some(true) && value(r, last) == Some(false));
            assert_eq!(titles_of(&conn, &sql), want, "{stage}: {sql}");
        };
        check("appended");
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: 2,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let reader = table.local_handle().reader().expect("reader");
        assert_eq!(reader.n_superfiles(), 1, "the compaction merged both files");
        assert!(
            reader
                .manifest()
                .get_all_superfiles()
                .iter()
                .all(|e| e.fts_summary.contains_key(&FieldId::FLAGS)),
            "the merged superfile holds the flag index"
        );
        check("compacted");
    }

    /// The flag columns of the flag property tables.
    const FLAG_NAMES: [&str; 3] = ["a", "b", "c"];

    /// Rows in each file of [`a_flag_count_counts_a_file_written_without_the_flag_index`].
    const FLAG_COUNT_ROWS_PER_FILE: usize = 12;

    /// A flag property table: a unique `title`, a `tag` with a text index, and the nullable
    /// flags [`FLAG_NAMES`].
    fn flag_table_schema() -> SchemaRef {
        let mut fields = vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
        ];
        fields.extend(
            FLAG_NAMES
                .iter()
                .map(|name| Field::new(*name, DataType::Boolean, true)),
        );
        Arc::new(Schema::new(fields))
    }

    /// One row of a flag property table: its title, whether its tag is `red` (else `blue`), and
    /// each flag's value.
    #[derive(Clone, Debug)]
    struct FlagRow {
        title: String,
        red: bool,
        flags: [Option<bool>; 3],
    }

    /// `rows` as a batch of [`flag_table_schema`].
    fn flag_batch(rows: &[FlagRow]) -> RecordBatch {
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(LargeStringArray::from(
                rows.iter().map(|r| r.title.clone()).collect::<Vec<_>>(),
            )),
            Arc::new(LargeStringArray::from(
                rows.iter()
                    .map(|r| if r.red { "red" } else { "blue" })
                    .collect::<Vec<_>>(),
            )),
        ];
        columns.extend((0..FLAG_NAMES.len()).map(|f| {
            Arc::new(BooleanArray::from(
                rows.iter().map(|r| r.flags[f]).collect::<Vec<_>>(),
            )) as ArrayRef
        }));
        RecordBatch::try_new(flag_table_schema(), columns).expect("flag batch")
    }

    /// A boolean expression over the flags of a [`FlagRow`], in SQL's three-valued logic.
    #[derive(Clone, Debug)]
    enum FlagExpr {
        /// `c`
        Bare(usize),
        /// `c = true`
        EqTrue(usize),
        /// `c IS TRUE`
        IsTrue(usize),
        /// `c IS FALSE`
        IsFalse(usize),
        /// `c IS NOT TRUE`
        IsNotTrue(usize),
        /// `text_match(tag, 'red')`
        Red,
        Not(Box<FlagExpr>),
        And(Box<FlagExpr>, Box<FlagExpr>),
        Or(Box<FlagExpr>, Box<FlagExpr>),
    }

    impl FlagExpr {
        fn sql(&self) -> String {
            match self {
                Self::Bare(f) => FLAG_NAMES[*f].to_string(),
                Self::EqTrue(f) => format!("{} = true", FLAG_NAMES[*f]),
                Self::IsTrue(f) => format!("{} IS TRUE", FLAG_NAMES[*f]),
                Self::IsFalse(f) => format!("{} IS FALSE", FLAG_NAMES[*f]),
                Self::IsNotTrue(f) => format!("{} IS NOT TRUE", FLAG_NAMES[*f]),
                Self::Red => "text_match(tag, 'red')".to_string(),
                Self::Not(e) => format!("NOT ({})", e.sql()),
                Self::And(a, b) => format!("({}) AND ({})", a.sql(), b.sql()),
                Self::Or(a, b) => format!("({}) OR ({})", a.sql(), b.sql()),
            }
        }

        /// The expression's value on `row`: `None` is SQL's NULL.
        fn eval(&self, row: &FlagRow) -> Option<bool> {
            match self {
                Self::Bare(f) | Self::EqTrue(f) => row.flags[*f],
                Self::IsTrue(f) => Some(row.flags[*f] == Some(true)),
                Self::IsFalse(f) => Some(row.flags[*f] == Some(false)),
                Self::IsNotTrue(f) => Some(row.flags[*f] != Some(true)),
                Self::Red => Some(row.red),
                Self::Not(e) => e.eval(row).map(|v| !v),
                Self::And(a, b) => match (a.eval(row), b.eval(row)) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                },
                Self::Or(a, b) => match (a.eval(row), b.eval(row)) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                },
            }
        }
    }

    fn flag_expr() -> impl Strategy<Value = FlagExpr> {
        let flag = 0..FLAG_NAMES.len();
        let leaf = prop_oneof![
            flag.clone().prop_map(FlagExpr::Bare),
            flag.clone().prop_map(FlagExpr::EqTrue),
            flag.clone().prop_map(FlagExpr::IsTrue),
            flag.clone().prop_map(FlagExpr::IsFalse),
            flag.prop_map(FlagExpr::IsNotTrue),
            Just(FlagExpr::Red),
        ];
        leaf.prop_recursive(3, 12, 2, |inner| {
            prop_oneof![
                inner.clone().prop_map(|e| FlagExpr::Not(Box::new(e))),
                (inner.clone(), inner.clone())
                    .prop_map(|(a, b)| FlagExpr::And(Box::new(a), Box::new(b))),
                (inner.clone(), inner).prop_map(|(a, b)| FlagExpr::Or(Box::new(a), Box::new(b))),
            ]
        })
    }

    /// Appends of [`FlagRow`]s, each with whether it is written without the flag index, and
    /// which rows are deleted afterwards. Titles are unique across all of them.
    fn flag_appends() -> impl Strategy<Value = (Vec<(Vec<FlagRow>, bool)>, Vec<bool>)> {
        let cell = prop_oneof![Just(Some(true)), Just(Some(false)), Just(None)];
        let row = (any::<bool>(), [cell.clone(), cell.clone(), cell]);
        let append = (prop::collection::vec(row, 1..10), any::<bool>());
        prop::collection::vec(append, 2..5).prop_flat_map(|appends| {
            let n: usize = appends.iter().map(|(rows, _)| rows.len()).sum();
            let mut next = 0;
            let appends: Vec<(Vec<FlagRow>, bool)> = appends
                .into_iter()
                .map(|(rows, without)| {
                    let rows = rows
                        .into_iter()
                        .map(|(red, flags)| {
                            next += 1;
                            FlagRow {
                                title: format!("r{next:03}"),
                                red,
                                flags,
                            }
                        })
                        .collect();
                    (rows, without)
                })
                .collect();
            (Just(appends), prop::collection::vec(any::<bool>(), n))
        })
    }

    /// The titles of the rows of `rows` that `expr` keeps, sorted.
    fn titles_kept(rows: &[FlagRow], expr: &FlagExpr) -> Vec<String> {
        let mut out: Vec<String> = rows
            .iter()
            .filter(|r| expr.eval(r) == Some(true))
            .map(|r| r.title.clone())
            .collect();
        out.sort();
        out
    }

    /// Have `table` write its next superfiles without the flag index, as an engine without one
    /// does, or with it.
    fn write_without_flag_index(table: &Supertable, without: bool) {
        table
            .local_handle()
            .options()
            .writes_without_flag_index
            .store(without, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether every superfile of `table` holds the flag index.
    fn every_file_flagged(table: &Supertable) -> bool {
        let reader = table.local_handle().reader().expect("reader");
        reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .all(|e| e.fts_summary.contains_key(&FieldId::FLAGS))
    }

    /// Check each of `exprs` on `table`, and its count, against the rows the same expression
    /// keeps of `rows` in SQL's own logic.
    fn check_flag_exprs(conn: &Connection, rows: &[FlagRow], exprs: &[FlagExpr], stage: &str) {
        for expr in exprs {
            let filter = expr.sql();
            let want = titles_kept(rows, expr);
            let sql = format!("SELECT title FROM flagprop WHERE {filter}");
            assert_eq!(titles_of(conn, &sql), want, "{stage}: {sql}");
            let count = format!("SELECT count(*) FROM flagprop WHERE {filter}");
            let n = conn.query_sql(&count).expect(&count)[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 count")
                .value(0);
            assert_eq!(n as usize, want.len(), "{stage}: {count}");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        /// Flag filters give the rows SQL's own logic gives, on a table with a text index,
        /// whichever files hold the flag index: after appends some of which are written without
        /// it (as an engine without one writes them), after deletes, after a compaction that
        /// merges the files with and without it, and after a reindex.
        #[test]
        fn flag_filters_match_sql_logic_through_every_change(
            (appends, deleted) in flag_appends(),
            exprs in prop::collection::vec(flag_expr(), 1..12),
        ) {
            let dir = tempfile::tempdir().expect("tempdir");
            let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
            let table = conn
                .create_table("flagprop", flag_table_schema(), IndexSpec::new().fts("tag"))
                .expect("create");
            let mut rows: Vec<FlagRow> = Vec::new();
            for (batch, without) in &appends {
                write_without_flag_index(&table, *without);
                table.append(&flag_batch(batch), None).expect("append");
                rows.extend(batch.iter().cloned());
            }
            write_without_flag_index(&table, false);
            check_flag_exprs(&conn, &rows, &exprs, "appended");

            let gone: Vec<Expr> = rows
                .iter()
                .zip(&deleted)
                .filter(|(_, d)| **d)
                .map(|(r, _)| lit(r.title.clone()))
                .collect();
            if !gone.is_empty() {
                table.delete(col("title").in_list(gone, false)).expect("delete");
                rows = rows
                    .into_iter()
                    .zip(&deleted)
                    .filter(|(_, d)| !**d)
                    .map(|(r, _)| r)
                    .collect();
            }
            check_flag_exprs(&conn, &rows, &exprs, "deleted");

            table
                .optimize(&OptimizeOptions::compact(CompactionSettings {
                    min_superfiles_for_merge: 2,
                    ..CompactionSettings::default()
                }))
                .expect("optimize");
            prop_assert!(every_file_flagged(&table), "the compaction derives the flag index");
            check_flag_exprs(&conn, &rows, &exprs, "compacted");
        }
    }

    /// A count of one flag over a file written without the flag index counts that file's rows:
    /// the term index lists the file with no flag terms, which says nothing of its flags.
    #[test]
    fn a_flag_count_counts_a_file_written_without_the_flag_index() {
        // Two files, the first written without the flag index, every row with `a` set; each
        // single-flag count is every row's, the first file's included. This test pins that a
        // count read from the term index's frequencies declines a file whose summary records no
        // flag index, which the index lists with a count of 0 for every flag.
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let table = conn
            .create_table("flagprop", flag_table_schema(), IndexSpec::new().fts("tag"))
            .expect("create");
        let mut rows: Vec<FlagRow> = Vec::new();
        for (file, without) in [true, false].into_iter().enumerate() {
            let batch: Vec<FlagRow> = (0..FLAG_COUNT_ROWS_PER_FILE)
                .map(|i| FlagRow {
                    title: format!("f{file}r{i:03}"),
                    red: i % 2 == 0,
                    flags: [Some(true), Some(i % 3 == 0), None],
                })
                .collect();
            write_without_flag_index(&table, without);
            table.append(&flag_batch(&batch), None).expect("append");
            rows.extend(batch);
        }
        write_without_flag_index(&table, false);
        assert!(!every_file_flagged(&table), "one file lacks the flag index");
        check_flag_exprs(
            &conn,
            &rows,
            &[
                FlagExpr::Bare(0),
                FlagExpr::EqTrue(0),
                FlagExpr::IsTrue(0),
                FlagExpr::Bare(1),
                FlagExpr::Red,
            ],
            "one file without the flag index",
        );
    }

    /// A reindex finds the files written without the flag index, derives it for them from
    /// their rows, and leaves the text index as it was: the filters read the same rows before
    /// and after, and a second run finds nothing to do. Before it, the file without the index
    /// leaves a flag a row filter, read from its column; after it, the index answers the flag.
    /// On a table with a text index the repair carries the text; on one without, the old file
    /// has no full-text blob at all, and the repair writes one that holds just the flag index.
    #[test]
    fn reindex_derives_the_flag_index_a_file_lacks() {
        let with_text = [
            FlagExpr::Bare(0),
            FlagExpr::And(Box::new(FlagExpr::Red), Box::new(FlagExpr::Bare(1))),
            FlagExpr::And(
                Box::new(FlagExpr::Red),
                Box::new(FlagExpr::Not(Box::new(FlagExpr::Bare(2)))),
            ),
            FlagExpr::Or(Box::new(FlagExpr::Bare(1)), Box::new(FlagExpr::IsFalse(2))),
        ];
        let flags_only = [
            FlagExpr::Bare(0),
            FlagExpr::And(Box::new(FlagExpr::Bare(0)), Box::new(FlagExpr::Bare(1))),
            FlagExpr::And(
                Box::new(FlagExpr::Bare(1)),
                Box::new(FlagExpr::Not(Box::new(FlagExpr::Bare(2)))),
            ),
            FlagExpr::Or(Box::new(FlagExpr::Bare(1)), Box::new(FlagExpr::IsFalse(2))),
        ];
        reindex_derives_flags(IndexSpec::new().fts("tag"), &with_text, "text index");
        reindex_derives_flags(IndexSpec::new(), &flags_only, "no text index");
    }

    /// One table of [`reindex_derives_the_flag_index_a_file_lacks`]: an old file without the
    /// flag index and a new one with it, reindexed twice.
    fn reindex_derives_flags(spec: IndexSpec, exprs: &[FlagExpr], shape: &str) {
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let table = conn
            .create_table("flagprop", flag_table_schema(), spec)
            .expect("create");
        let row = |n: usize, red: bool, flags: [Option<bool>; 3]| FlagRow {
            title: format!("r{n:03}"),
            red,
            flags,
        };
        let old = vec![
            row(1, true, [Some(true), Some(true), None]),
            row(2, false, [Some(true), None, Some(false)]),
            row(3, true, [Some(false), Some(true), Some(true)]),
        ];
        let new = vec![
            row(4, true, [Some(true), Some(false), Some(true)]),
            row(5, false, [None, Some(true), Some(true)]),
        ];
        write_without_flag_index(&table, true);
        table.append(&flag_batch(&old), None).expect("append old");
        write_without_flag_index(&table, false);
        table.append(&flag_batch(&new), None).expect("append new");
        assert!(
            !every_file_flagged(&table),
            "{shape}: the first file holds no flag index"
        );
        let rows: Vec<FlagRow> = old.into_iter().chain(new).collect();
        check_flag_exprs(&conn, &rows, exprs, &format!("{shape}, before the reindex"));
        let bare = format!("SELECT title FROM flagprop WHERE {}", FLAG_NAMES[0]);
        let plan = plan_of(&conn, &bare);
        assert!(
            plan.contains("Filter: "),
            "{shape}: a file without the flag index leaves the flag a row filter:\n{plan}"
        );
        let report = table
            .reindex(&ReindexOptions::default())
            .unwrap_or_else(|e| panic!("{shape}: reindex: {e}"));
        assert_eq!(
            report.rewritten, 1,
            "{shape}: the file without the flag index is rewritten"
        );
        assert!(
            every_file_flagged(&table),
            "{shape}: the reindex derives the flag index"
        );
        check_flag_exprs(&conn, &rows, exprs, &format!("{shape}, after the reindex"));
        let plan = plan_of(&conn, &bare);
        assert!(
            !plan.contains("Filter: "),
            "{shape}: with the flag index in every file, it answers the flag whole:\n{plan}"
        );
        let again = table.reindex(&ReindexOptions::default()).expect("reindex");
        assert_eq!(again.rewritten, 0, "{shape}: nothing is left to repair");
    }

    /// A reader made before a rename knows a column by the name it had then: the later name is an
    /// error to every call, never a column of nulls.
    #[test]
    fn a_reader_does_not_know_a_name_given_after_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![Field::new("old", DataType::Int64, false)]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let twos: ArrayRef = Arc::new(Int64Array::from(vec![2, 2, 2]));
        let batch = RecordBatch::try_new(schema, vec![twos]).expect("batch");
        table.append(&batch, None).expect("append");
        let reader = table.local_handle().reader().expect("reader");
        let known = table
            .apply_schema(&SchemaPatch::new(vec![]), None)
            .expect("schema");
        table
            .apply_schema(
                &SchemaPatch::new(vec![FieldPatch::named("new").with_id(known.fields()[0].id)]),
                None,
            )
            .expect("rename");

        let is_two = |name: &str| col(name).eq(lit(2_i64));
        assert!(reader.count_where(&[is_two("new")]).is_err());
        assert!(reader.may_match(&is_two("new")).is_err());
        assert!(reader.value_counts("new").is_err());
        assert!(
            reader
                .query_sql("SELECT COUNT(new) FROM supertable")
                .is_err()
        );
        assert_eq!(reader.count_where(&[is_two("old")]).expect("count"), [3]);
        assert!(reader.may_match(&is_two("old")).expect("may_match"));
        assert_eq!(reader.value_counts("old").expect("counts").num_rows(), 1);

        let newest = table.local_handle().reader().expect("reader");
        assert_eq!(newest.count_where(&[is_two("new")]).expect("count"), [3]);
    }

    /// A reader made before a change of schema plans with the columns it sees, though the table's
    /// handle has moved on.
    #[test]
    fn a_reader_plans_with_the_columns_it_sees() {
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ];
        let batch = RecordBatch::try_new(schema, columns).expect("batch");
        table.append(&batch, None).expect("append");
        // One reader for each statement: a reader keeps its first statement's context.
        let statements = [
            ("SELECT b FROM supertable ORDER BY b LIMIT 1", 10),
            ("SELECT a FROM supertable WHERE b = 20", 2),
            ("SELECT SUM(b) FROM supertable WHERE a > 1", 50),
            ("SELECT MAX(a) FROM supertable", 3),
        ]
        .map(|(sql, want)| (sql, want, table.local_handle().reader().expect("reader")));
        table
            .apply_schema(
                &SchemaPatch::new(vec![FieldPatch::named("a").dropped()]),
                None,
            )
            .expect("drop a");
        for (sql, want, reader) in statements {
            let rows = reader.query_sql(sql).expect(sql);
            let got: Vec<i64> = rows
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
                .collect();
            assert_eq!(got, [want], "{sql}");
        }
    }

    /// A repair derives a file's flag index by column id, not name: after a rename the flag
    /// keeps the rows the file holds under its old name, and a column re-added under a dropped
    /// one's name holds none of the old file's rows. Checked for a reindex and for a merge, with
    /// the rename alone (the old file is carried, its columns under their old names) and with a
    /// drop and re-add beside it.
    #[test]
    fn derived_flags_follow_the_column_id() {
        for (merge, drop_b) in [(false, false), (true, false), (false, true), (true, true)] {
            let dir = tempfile::tempdir().expect("tempdir");
            let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
            let flags = |names: [&str; 2]| {
                let mut fields = vec![Field::new("title", DataType::LargeUtf8, false)];
                fields.extend(names.map(|n| Field::new(n, DataType::Boolean, true)));
                Arc::new(Schema::new(fields))
            };
            let batch = |schema: &SchemaRef, titles: Vec<&str>, x: Vec<bool>, y: Vec<bool>| {
                let columns: Vec<ArrayRef> = vec![
                    Arc::new(LargeStringArray::from(titles)),
                    Arc::new(BooleanArray::from(x)),
                    Arc::new(BooleanArray::from(y)),
                ];
                RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
            };
            let old = flags(["a", "b"]);
            let table = conn
                .create_table("ids", Arc::clone(&old), IndexSpec::new())
                .expect("create");
            write_without_flag_index(&table, true);
            let old_rows = batch(
                &old,
                vec!["o1", "o2", "o3"],
                vec![true, true, false],
                vec![true; 3],
            );
            table.append(&old_rows, None).expect("append old");
            write_without_flag_index(&table, false);
            // A patch that changes nothing reads the schema back.
            let schema = table
                .apply_schema(&SchemaPatch::new(Vec::new()), None)
                .expect("schema");
            let a = schema.id_of("a").expect("a has an id");
            table
                .apply_schema(
                    &SchemaPatch::new(vec![FieldPatch::named("renamed").with_id(a)]),
                    None,
                )
                .expect("rename a");
            if drop_b {
                table
                    .apply_schema(
                        &SchemaPatch::new(vec![FieldPatch::named("b").dropped()]),
                        None,
                    )
                    .expect("drop b");
                table
                    .apply_schema(
                        &SchemaPatch::new(vec![
                            FieldPatch::named("b").with_type(DataType::Boolean),
                        ]),
                        None,
                    )
                    .expect("re-add b");
            }
            let new = flags(["renamed", "b"]);
            let new_rows = batch(&new, vec!["n1", "n2"], vec![true, false], vec![false, true]);
            table.append(&new_rows, None).expect("append new");
            match merge {
                true => {
                    table
                        .optimize(&OptimizeOptions::compact(CompactionSettings {
                            min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                            ..CompactionSettings::default()
                        }))
                        .expect("optimize");
                }
                false => {
                    table.reindex(&ReindexOptions::default()).expect("reindex");
                }
            }
            assert!(
                every_file_flagged(&table),
                "merge {merge}, drop {drop_b}: the repair derives the flag index"
            );
            let plan = plan_of(&conn, "SELECT title FROM ids WHERE renamed");
            assert!(
                !plan.contains("Filter: "),
                "merge {merge}, drop {drop_b}: the index answers:\n{plan}"
            );
            // A re-added `b` is null in the old file's rows; a kept one is true in all three.
            let b_rows = if drop_b { 1 } else { 4 };
            for (filter, want) in [("renamed", 3), ("b", b_rows), ("NOT b", 1)] {
                let sql = format!("SELECT title FROM ids WHERE {filter}");
                let rows: usize = conn
                    .query_sql(&sql)
                    .expect("query")
                    .iter()
                    .map(RecordBatch::num_rows)
                    .sum();
                assert_eq!(
                    rows, want,
                    "merge {merge}, drop {drop_b}: rows where {filter}"
                );
            }
        }
    }

    /// The flag index's terms enter the table's term index beside the text's and leave it
    /// readable: through appends and a merge, the text ranks exactly as on a table written
    /// without the flag index, and the flags filter as their columns do.
    #[test]
    fn flag_terms_leave_text_ranking_and_the_term_index_intact() {
        const APPENDS: usize = 4;
        const ROWS_PER_APPEND: usize = 10;
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let rows: Vec<FlagRow> = (0..APPENDS * ROWS_PER_APPEND)
            .map(|n| FlagRow {
                title: format!("r{n:03}"),
                red: n % 3 != 0,
                flags: [
                    Some(n % 2 == 0),
                    (n % 5 != 0).then_some(n % 4 == 0),
                    Some(n % 7 == 0),
                ],
            })
            .collect();
        let ranked = |name: &str, flagged: bool| {
            let table = conn
                .create_table(name, flag_table_schema(), IndexSpec::new().fts("tag"))
                .expect("create");
            write_without_flag_index(&table, !flagged);
            for chunk in rows.chunks(ROWS_PER_APPEND) {
                table.append(&flag_batch(chunk), None).expect("append");
            }
            table
                .optimize(&OptimizeOptions::compact(CompactionSettings {
                    min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                    ..CompactionSettings::default()
                }))
                .expect("optimize");
            let hits = table
                .bm25_search(
                    "tag",
                    "red",
                    rows.len(),
                    Bm25SearchOptions::new(),
                    Some(&["title", "score"]),
                )
                .expect("bm25_search");
            let mut ranked: Vec<(String, u32)> = Vec::new();
            for batch in &hits {
                let titles = batch.column(0).as_any().downcast_ref::<LargeStringArray>();
                let scores = batch.column(1).as_any().downcast_ref::<Float32Array>();
                let (Some(titles), Some(scores)) = (titles, scores) else {
                    panic!("title and score columns: {:?}", batch.schema());
                };
                ranked.extend(
                    (0..batch.num_rows())
                        .map(|i| (titles.value(i).to_owned(), scores.value(i).to_bits())),
                );
            }
            ranked.sort();
            (table, ranked)
        };
        let (flagged, with_flags) = ranked("flagprop", true);
        let (_, without_flags) = ranked("plain", false);
        assert!(
            every_file_flagged(&flagged),
            "the merged file holds the flag index"
        );
        assert_eq!(
            with_flags.len(),
            rows.iter().filter(|r| r.red).count(),
            "every red row ranks"
        );
        assert_eq!(
            with_flags, without_flags,
            "the flag index leaves the text's ranking alone"
        );
        let exprs = [
            FlagExpr::Bare(0),
            FlagExpr::And(Box::new(FlagExpr::Red), Box::new(FlagExpr::Bare(2))),
            FlagExpr::Or(Box::new(FlagExpr::Bare(1)), Box::new(FlagExpr::IsFalse(2))),
            FlagExpr::And(
                Box::new(FlagExpr::Red),
                Box::new(FlagExpr::Not(Box::new(FlagExpr::Bare(1)))),
            ),
        ];
        check_flag_exprs(&conn, &rows, &exprs, "after the merge");
    }

    /// Hydrate loads a table with boolean columns, and the files it writes hold the flag index,
    /// derived from their rows, so flag filters read it.
    #[test]
    fn hydrate_writes_the_flag_index() {
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("a", DataType::Boolean, true),
            Field::new("b", DataType::Boolean, true),
        ]));
        let table = conn
            .create_table("flagprop", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(vec!["p", "q", "r", "s"])),
                Arc::new(BooleanArray::from(vec![
                    Some(true),
                    Some(true),
                    None,
                    Some(false),
                ])),
                Arc::new(BooleanArray::from(vec![
                    Some(true),
                    Some(false),
                    Some(true),
                    None,
                ])),
            ],
        )
        .expect("batch");
        let loaded = table
            .hydrate(
                RecordBatchIterator::new(vec![Ok(batch)], Arc::clone(&schema)),
                1_000,
            )
            .expect("hydrate a table with flags");
        assert_eq!(loaded, 4);
        assert!(every_file_flagged(&table), "hydrate writes the flag index");
        for (filter, want) in [
            ("a", vec!["p", "q"]),
            ("a AND b", vec!["p"]),
            ("a AND NOT b", vec!["q"]),
            ("a OR b", vec!["p", "q", "r"]),
        ] {
            let sql = format!("SELECT title FROM flagprop WHERE {filter}");
            assert_eq!(titles_of(&conn, &sql), want, "{sql}");
        }
    }

    /// No column, scalar or dynamic, can take the flag index's name.
    #[test]
    fn the_flag_index_name_is_reserved() {
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let reserved = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(FLAGS_COLUMN, DataType::Boolean, true),
        ]));
        assert!(
            conn.create_table("reserved", reserved, IndexSpec::new())
                .is_err(),
            "a declared column named {FLAGS_COLUMN} is refused"
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("a", DataType::Boolean, true),
        ]));
        let table = conn
            .create_table("open", schema, IndexSpec::new())
            .expect("create");
        let extra = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("a", DataType::Boolean, true),
                Field::new(FLAGS_COLUMN, DataType::Boolean, true),
            ])),
            vec![
                Arc::new(LargeStringArray::from(vec!["p"])),
                Arc::new(BooleanArray::from(vec![Some(true)])),
                Arc::new(BooleanArray::from(vec![Some(true)])),
            ],
        )
        .expect("batch");
        assert!(
            table.append(&extra, None).is_err(),
            "a batch column named {FLAGS_COLUMN} is refused"
        );
    }

    /// Distinct values one append of the past-the-limits fixture holds: a table past what a
    /// superfile keeps, since each entry takes at least its 8-byte count.
    const PAST_THE_FILE_BUDGET: usize = VALUE_TABLES_BUDGET_BYTES / size_of::<u64>() + 1;
    /// Distinct values in each of two appends of the past-the-limits fixture: fewer than the
    /// table-wide limit, more than it between them, and each file's table well within its
    /// budget.
    const UNDER_THE_TABLE_LIMIT: usize = MAX_TABLE_VALUE_COUNTS * 3 / 4;

    /// Statements that read a table and none of its statistics.
    const READS_WITHOUT_STATISTICS: &[&str] = &[
        "SELECT count(*) FROM t",
        "SELECT COUNT(1) FROM t",
        "SELECT Count( * ) AS n FROM t",
        "SELECT * FROM t",
        "SELECT t.* FROM t",
        "SELECT title, _id AS id FROM t",
        "SELECT title FROM t LIMIT 3",
    ];

    /// Statements that may read the statistics: one for each reader of them (superfile pruning,
    /// value counts, bounds, null counts, top-k, join filters), and a shape of each kind the
    /// check does not look into, which must count as reading them.
    const READS_WITH_STATISTICS: &[&str] = &[
        "SELECT count(*) FROM t WHERE title = 'a'",
        "SELECT count(*) FROM t JOIN u ON t.title = u.title",
        "SELECT count(*) FROM (SELECT * FROM t WHERE title = 'a')",
        "SELECT title, count(*) FROM t GROUP BY title",
        "SELECT min(title), max(title) FROM t",
        "SELECT count(title) FROM t",
        "SELECT title FROM t ORDER BY title LIMIT 3",
        "SELECT * FROM t JOIN u ON t.title = u.title",
        "SELECT DISTINCT title FROM t",
        "SELECT count(DISTINCT title) FROM t",
        "SELECT count(*) FILTER (WHERE title = 'a') FROM t",
        "SELECT count(*) FROM t HAVING count(*) > 1",
        "SELECT title = 'a' FROM t",
        "SELECT * FROM (SELECT * FROM t)",
        "WITH s AS (SELECT * FROM t) SELECT * FROM s",
        "SELECT * FROM t UNION ALL SELECT * FROM t",
        "SELECT * FROM t, u",
        "SELECT * FROM bm25_search('t', 'title', 'a', 10)",
        "SELECT * FROM t LIMIT (SELECT count(*) FROM t WHERE title = 'a')",
        "SELECT * REPLACE ((SELECT count(*) FROM u WHERE title = 'a') AS title) FROM t",
        "EXPLAIN SELECT count(*) FROM t",
    ];

    /// Only a plain read of one table is opened without statistics; anything else, or anything
    /// the check does not look into, reads them.
    #[test]
    fn only_plain_reads_skip_statistics() {
        let state = SessionContext::new().state();
        let uses = |sql: &str| uses_statistics(&read_only_statement(&state, sql).expect(sql));
        for sql in READS_WITHOUT_STATISTICS {
            assert!(!uses(sql), "{sql}");
        }
        for sql in READS_WITH_STATISTICS {
            assert!(uses(sql), "{sql}");
        }
    }

    /// Rows of the cab fixture ([`create_cab_types`]).
    const CABS: i64 = 5;
    /// Rows of the cab fixture whose title is `yellow`.
    const YELLOW_CABS: i64 = 3;
    /// A filtered count of the cab fixture: it reads the per-column statistics.
    const YELLOW_COUNT: &str = "SELECT count(*) FROM cabs WHERE title = 'yellow'";
    /// A plain count of the cab fixture: it reads none.
    const PLAIN_COUNT: &str = "SELECT count(*) FROM cabs";
    /// Filtered statements sent at once to a table opened without statistics.
    const STATEMENTS_TOGETHER: usize = 2;
    /// The id of the delete log a crashed writer left in the cab fixture.
    const CRASHED_WAL_ID: i128 = 0x1234_5678;
    /// The handle a delete still in flight in the cab fixture belongs to.
    const DELETING_HANDLE: i128 = 0x5150;

    /// The single count `sql` answers on `conn`.
    fn count_on(conn: &Connection, sql: &str) -> i64 {
        conn.query_sql(sql).expect(sql)[0]
            .column(0)
            .as_primitive::<Int64Type>()
            .value(0)
    }

    /// GETs of the trace started on `conn`, by what they read: summaries sections, rollups and
    /// parts.
    fn manifest_gets(conn: &Connection) -> (usize, usize, usize) {
        let trace = conn.usage_meter().take_trace();
        let of = |dir: &str| trace.iter().filter(|get| get.uri.contains(dir)).count();
        (
            of(MANIFEST_SUMMARIES_DIR),
            of(MANIFEST_ROLLUPS_DIR),
            of(MANIFEST_PARTS_DIR),
        )
    }

    /// Whether the handle `conn` holds for `name` has its per-column statistics; `None` when it
    /// holds none.
    fn cached_statistics(conn: &Connection, name: &str) -> Option<bool> {
        let CatalogStore::Storage { handles, .. } = &conn.inner.store else {
            panic!("a storage catalog");
        };
        Some(handles.get(name)?.statistics_loaded())
    }

    /// The cab fixture in a fresh directory, and the manifest GETs a cold filtered count makes.
    fn cabs_and_a_cold_filter() -> (tempfile::TempDir, String, (usize, usize, usize)) {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_owned();
        create_cab_types(&connect(&uri).expect("connect"), "cabs");
        let cold = connect(&uri).expect("reconnect");
        cold.usage_meter().start_trace();
        assert_eq!(count_on(&cold, YELLOW_COUNT), YELLOW_CABS);
        (dir, uri, manifest_gets(&cold))
    }

    /// A cold plain `COUNT(*)` opens its table without statistics and downloads none: only the
    /// parts a cold filter reads too.
    #[test]
    fn a_plain_count_opens_its_table_without_statistics() {
        let (_dir, uri, (_, _, parts)) = cabs_and_a_cold_filter();
        let conn = connect(&uri).expect("reconnect");
        conn.usage_meter().start_trace();
        assert_eq!(count_on(&conn, PLAIN_COUNT), CABS);
        assert_eq!(manifest_gets(&conn), (0, 0, parts));
        assert_eq!(cached_statistics(&conn, "cabs"), Some(false));
    }

    /// Leaves a delete of the cab fixture's first row in its log at `state`, held by `lease`
    /// when it is `Some`.
    fn seed_a_delete(uri: &str, state: WalState, lease: Option<Lease>) {
        let table = connect(uri)
            .expect("connect")
            .open_table_handle_for("cabs", true)
            .expect("open");
        let first_row = table
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()[0]
            .id_min;
        let storage = Arc::clone(table.options().storage.as_ref().expect("storage"));
        let wal = WalStateDoc {
            state,
            lease,
            ..seed_intent_delete_wal(first_row, CRASHED_WAL_ID)
        };
        block_on(WalStore::new(storage).create(&wal)).expect("seed the delete");
    }

    /// A delete a crashed writer left unfinished is finished by the open a plain `COUNT(*)` makes
    /// without statistics, so the count does not see the deleted row.
    #[test]
    fn a_plain_count_does_not_see_a_crashed_delete() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_owned();
        create_cab_types(&connect(&uri).expect("connect"), "cabs");
        seed_a_delete(&uri, WalState::Intent, None);
        let cold = connect(&uri).expect("reconnect");
        assert_eq!(count_on(&cold, PLAIN_COUNT), CABS - 1);
    }

    /// A delete another writer still holds is its own to finish, so an open without statistics
    /// beside it reads none, and the count sees the row the delete has not reached yet.
    #[test]
    fn a_plain_count_beside_a_delete_in_flight_reads_no_statistics() {
        let (_dir, uri, (_, _, parts)) = cabs_and_a_cold_filter();
        let now = Utc::now();
        seed_a_delete(
            &uri,
            WalState::Intent,
            Some(Lease {
                owner: SupertableHandleId(DELETING_HANDLE),
                acquired_at: now,
                expires_at: now
                    + ChronoDuration::from_std(DEFAULT_LEASE_DURATION).expect("lease span"),
            }),
        );
        let conn = connect(&uri).expect("reconnect");
        conn.usage_meter().start_trace();
        assert_eq!(count_on(&conn, PLAIN_COUNT), CABS);
        assert_eq!(manifest_gets(&conn), (0, 0, parts));
    }

    /// A finished delete's log, left for GC to reap, gives an open without statistics nothing to
    /// recover, so it reads none.
    #[test]
    fn a_plain_count_beside_a_finished_delete_reads_no_statistics() {
        let (_dir, uri, (_, _, parts)) = cabs_and_a_cold_filter();
        seed_a_delete(&uri, WalState::Complete, None);
        let conn = connect(&uri).expect("reconnect");
        conn.usage_meter().start_trace();
        assert_eq!(count_on(&conn, PLAIN_COUNT), CABS);
        assert_eq!(manifest_gets(&conn), (0, 0, parts));
    }

    /// Filtered statements arriving together at a table opened without statistics read them into
    /// that same handle once: the sections and rollups a cold open reads, and no part again.
    #[test]
    fn statements_arriving_together_read_statistics_into_the_handle_once() {
        let (_dir, uri, (sections, rollups, _)) = cabs_and_a_cold_filter();
        let conn = connect(&uri).expect("reconnect");
        assert_eq!(count_on(&conn, PLAIN_COUNT), CABS);
        let opened = conn.open_table_handle_for("cabs", false).expect("cached");
        conn.usage_meter().start_trace();
        thread::scope(|scope| {
            for _ in 0..STATEMENTS_TOGETHER {
                scope.spawn(|| assert_eq!(count_on(&conn, YELLOW_COUNT), YELLOW_CABS));
            }
        });
        assert_eq!(manifest_gets(&conn), (sections, rollups, 0));
        assert_eq!(cached_statistics(&conn, "cabs"), Some(true));
        let upgraded = conn.open_table_handle_for("cabs", false).expect("cached");
        assert!(
            Arc::ptr_eq(opened.options(), upgraded.options()),
            "the same handle"
        );
    }

    /// A `Strong` connection, which checks the pointer before every statement.
    fn connect_strong(uri: &str) -> Connection {
        connect_with(
            uri,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect")
    }

    /// A filtered statement at a table opened without statistics refreshes it before reading
    /// them: after a peer's commit it reads the sections of the table as it now is, as a cold
    /// filter does, and none of the snapshot the refresh replaces.
    #[test]
    fn reading_statistics_refreshes_the_table_first() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_owned();
        create_cab_types(&connect(&uri).expect("connect"), "cabs");
        let conn = connect_strong(&uri);
        assert_eq!(count_on(&conn, PLAIN_COUNT), CABS);
        connect(&uri)
            .expect("peer")
            .open_table("cabs")
            .expect("open for writing")
            .append(&build_title_batch(&["yellow"]), None)
            .expect("append");
        let cold = connect_strong(&uri);
        cold.usage_meter().start_trace();
        assert_eq!(count_on(&cold, YELLOW_COUNT), YELLOW_CABS + 1);
        let (sections, _, _) = manifest_gets(&cold);
        conn.usage_meter().start_trace();
        assert_eq!(count_on(&conn, YELLOW_COUNT), YELLOW_CABS + 1);
        assert_eq!(manifest_gets(&conn).0, sections);
    }

    /// An open for writing reads the statistics into a table opened without them, and what it
    /// commits keeps them.
    #[test]
    fn an_open_for_writing_reads_statistics_and_its_commits_keep_them() {
        let (_dir, uri, _) = cabs_and_a_cold_filter();
        let conn = connect(&uri).expect("reconnect");
        assert_eq!(count_on(&conn, PLAIN_COUNT), CABS);
        let table = conn.open_table("cabs").expect("open for writing");
        assert!(table.local_handle().statistics_loaded());
        table
            .append(&build_title_batch(&["yellow"]), None)
            .expect("append");
        assert!(table.local_handle().statistics_loaded());
        assert_eq!(count_on(&conn, YELLOW_COUNT), YELLOW_CABS + 1);
    }

    /// Superfiles that trigger a merge in the value-count fixture's compaction, whatever
    /// their size: as few as merging takes.
    const MERGE_AT_SUPERFILES: u64 = 2;

    /// Rows in each append of [`a_ranked_search_with_ties_across_files_orders_them_as_the_table_api_does`].
    const TIES_ROWS_PER_APPEND: usize = 30;
    /// Its appends merged into one file, and those appended after the merge.
    const TIES_MERGED_APPENDS: usize = 3;
    const TIES_LATER_APPENDS: usize = 2;
    /// A cut inside its tied hits, and one past every hit.
    const TIES_CUT_HITS: usize = 7;
    const TIES_PAST_HITS: usize = 100;

    /// `(value, count)` pairs of a grouped count, the value as text (`None` for the null
    /// group), sorted.
    fn value_count_rows(batches: &[RecordBatch]) -> Vec<(Option<String>, i64)> {
        let mut rows = Vec::new();
        for batch in batches {
            let counts = batch.column(1).as_primitive::<Int64Type>();
            for i in 0..batch.num_rows() {
                let value = batch
                    .column(0)
                    .is_valid(i)
                    .then(|| array_value_to_string(batch.column(0), i).expect("value as text"));
                rows.push((value, counts.value(i)));
            }
        }
        rows.sort();
        rows
    }

    /// Where `value_counts` must find its answer.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Answered {
        /// From the statistics alone, with no query planned.
        FromStats,
        /// By running the grouped count.
        ByGroupBy,
    }

    /// `table.value_counts(column)` against the `GROUP BY` it stands for: the same rows under
    /// the same names and types, found where `how` says.
    fn assert_value_counts(conn: &Connection, table: &str, column: &str, how: Answered) {
        let handle = conn.open_table(table).expect("open");
        let direct = handle.value_counts(column).expect("value counts");
        let grouped = conn
            .query_sql(&format!(
                "SELECT \"{column}\", count(*) FROM {table} GROUP BY \"{column}\""
            ))
            .expect("grouped");
        assert_eq!(
            value_count_rows(std::slice::from_ref(&direct)),
            value_count_rows(&grouped),
            "{table}.{column}"
        );
        if let Some(first) = grouped.first() {
            assert_eq!(
                direct.schema().fields(),
                first.schema().fields(),
                "{table}.{column}"
            );
        }
        let schema = value_count_schema(direct.schema().field(0)).expect("schema");
        let from_stats = handle
            .local_handle()
            .reader()
            .expect("reader")
            .value_counts_from_stats(column, &schema)
            .expect("from stats");
        assert_eq!(
            from_stats.is_some(),
            how == Answered::FromStats,
            "{table}.{column}"
        );
    }

    /// A one-column table of `field`, holding `values`.
    fn one_column_table(
        conn: &Connection,
        name: &str,
        field: Field,
        values: ArrayRef,
    ) -> Supertable {
        let schema = Arc::new(Schema::new(vec![field]));
        let table = conn
            .create_table(name, Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        table
            .append(
                &RecordBatch::try_new(schema, vec![values]).expect("batch"),
                None,
            )
            .expect("append");
        table
    }

    /// `n` distinct strings, `prefix` before each.
    fn distinct_strings(prefix: &str, n: usize) -> ArrayRef {
        Arc::new(LargeStringArray::from(
            (0..n).map(|i| format!("{prefix}{i}")).collect::<Vec<_>>(),
        ))
    }

    /// Statements share the connection's session template but never each
    /// other's catalog: a statement sees the rows committed before it, and a
    /// table dropped after one statement read it is gone for the next, not
    /// left registered from the earlier one.
    #[test]
    fn each_statement_plans_in_a_catalog_of_its_own() {
        let conn = connect("memory://").expect("connect");
        let field = Field::new("tag", DataType::LargeUtf8, true);
        let table = one_column_table(&conn, "tags", field.clone(), distinct_strings("a", 3));
        one_column_table(&conn, "other", field, distinct_strings("b", 2));
        let count = |sql: &str| -> i64 {
            let batches = conn.query_sql(sql).expect("sql");
            batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count")
                .value(0)
        };
        assert_eq!(count("SELECT COUNT(*) FROM tags"), 3);
        table
            .append(
                &RecordBatch::try_new(table.schema(), vec![distinct_strings("c", 4)])
                    .expect("batch"),
                None,
            )
            .expect("append");
        assert_eq!(
            count("SELECT COUNT(*) FROM tags"),
            7,
            "rows committed since"
        );
        assert_eq!(count("SELECT COUNT(*) FROM other"), 2);
        conn.drop_table("tags", false).expect("drop");
        assert!(
            conn.query_sql("SELECT COUNT(*) FROM tags").is_err(),
            "a dropped table is not left registered by an earlier statement"
        );
        assert_eq!(count("SELECT COUNT(*) FROM other"), 2);
    }

    /// A statement's scans register their object stores in the runtime every
    /// statement shares; each is gone once its statement is, whether it
    /// returned rows or failed. A store left registered would keep its
    /// superfiles' bytes and its statement's collector alive for as long as
    /// the connection.
    #[test]
    fn a_finished_statement_releases_its_object_stores() {
        let conn = connect("memory://").expect("connect");
        let field = Field::new("tag", DataType::LargeUtf8, true);
        one_column_table(&conn, "tags", field, distinct_strings("a", 3));
        let collector_of = |run: &dyn Fn()| {
            let (collector, _) = with_op_stats(|| {
                run();
                Arc::downgrade(&op_stats::current().expect("a work stats scope"))
            });
            collector
        };
        let returned = collector_of(&|| {
            conn.query_sql("SELECT tag FROM tags").expect("sql");
        });
        let failed = collector_of(&|| {
            assert!(conn.query_sql("SELECT CAST(tag AS INT) FROM tags").is_err());
        });
        for (outcome, collector) in [("returned", returned), ("failed", failed)] {
            assert!(
                collector.upgrade().is_none(),
                "a statement that {outcome} left its scan's store registered"
            );
        }
    }

    /// A connection builds its SQL session for its first statement, and the
    /// statements after it plan in copies of that one build. A copy shares the
    /// build's runtime, where a build makes a runtime of its own, and plans
    /// with the same rules a build has; each copy has a catalog of its own.
    #[test]
    fn a_connection_builds_its_session_once_and_copies_it_per_statement() {
        let conn = connect("memory://").expect("connect");
        let field = Field::new("tag", DataType::LargeUtf8, true);
        one_column_table(&conn, "tags", field, distinct_strings("a", 3));
        let template = &conn.inner.sql_session_template;
        assert!(
            template.built().is_none(),
            "no session is built before the first statement"
        );
        conn.query_sql("SELECT COUNT(*) FROM tags")
            .expect("first statement");
        let runtime = Arc::clone(
            template
                .built()
                .expect("the first statement builds the connection's session")
                .runtime_env(),
        );

        let budget = &conn.inner.connection_memory_budget;
        let spill = conn.inner.sql_spill.as_deref();
        let statement = || template.context(budget, spill).expect("context").state();
        let (first, second) = (statement(), statement());
        let built = sql_session_context(budget, spill).expect("build").state();
        assert!(
            !Arc::ptr_eq(built.runtime_env(), &runtime),
            "a build makes a runtime of its own"
        );
        let rules = |state: &SessionState| {
            let logical: Vec<String> = state
                .optimizer()
                .rules
                .iter()
                .map(|rule| rule.name().to_owned())
                .collect();
            let physical: Vec<String> = state
                .physical_optimizers()
                .iter()
                .map(|rule| rule.name().to_owned())
                .collect();
            (logical, physical)
        };
        for copy in [&first, &second] {
            assert!(
                Arc::ptr_eq(copy.runtime_env(), &runtime),
                "a statement plans in a copy of the connection's session, not a build of its own"
            );
            assert_eq!(
                rules(copy),
                rules(&built),
                "a copy plans with a build's rules"
            );
        }
        assert!(
            !Arc::ptr_eq(first.catalog_list(), second.catalog_list()),
            "each statement has a catalog of its own"
        );
    }

    /// One `Int64` cell, the first column of the first row `sql` returns.
    fn one_count(conn: &Connection, sql: &str) -> i64 {
        let batches = conn.query_sql(sql).expect("sql");
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count")
            .value(0)
    }

    /// A statement run again plans from its kept parse, and answers as a
    /// fresh parse would: on the rows committed since, through a subquery's
    /// table too, with a column added since (`*` read again against the new
    /// schema), and with an error once its table is dropped.
    #[test]
    fn a_statement_run_again_answers_as_parsed_afresh() {
        let conn = connect("memory://").expect("connect");
        let field = Field::new("tag", DataType::LargeUtf8, true);
        let tags = one_column_table(&conn, "tags", field.clone(), distinct_strings("a", 3));
        let picks = one_column_table(&conn, "picks", field, distinct_strings("a", 1));
        let count = "SELECT COUNT(*) FROM tags";
        let picked = "SELECT COUNT(*) FROM tags WHERE tag IN (SELECT tag FROM picks)";
        assert_eq!(one_count(&conn, count), 3);
        assert_eq!(one_count(&conn, picked), 1);
        tags.append(
            &RecordBatch::try_new(tags.schema(), vec![distinct_strings("c", 4)]).expect("batch"),
            None,
        )
        .expect("append");
        picks
            .append(
                &RecordBatch::try_new(picks.schema(), vec![distinct_strings("c", 2)])
                    .expect("batch"),
                None,
            )
            .expect("append");
        assert_eq!(one_count(&conn, count), 7, "rows committed since");
        assert_eq!(
            one_count(&conn, picked),
            3,
            "the subquery's rows committed since"
        );

        let every = "SELECT * FROM tags";
        let columns = conn.query_sql(every).expect("sql")[0].num_columns();
        conn.apply_schema(
            "tags",
            &SchemaPatch::new(vec![
                FieldPatch::named("note").with_type(DataType::LargeUtf8),
            ]),
            None,
        )
        .expect("add a column");
        assert_eq!(
            conn.query_sql(every).expect("sql")[0].num_columns(),
            columns + 1,
            "a column added since"
        );

        conn.drop_table("tags", false).expect("drop");
        assert!(conn.query_sql(count).is_err(), "a dropped table");
        assert_eq!(one_count(&conn, "SELECT COUNT(*) FROM picks"), 3);
    }

    /// The plan `conn` keeps for `sql`, bound by [`StatementPlans::bind`] in a
    /// fresh session holding the catalog tables `tables`, with that session.
    fn bind_kept(
        conn: &Connection,
        sql: &str,
        tables: &[&str],
    ) -> (SessionContext, Option<LogicalPlan>) {
        let ctx = sql_session_context(
            &conn.inner.connection_memory_budget,
            conn.inner.sql_spill.as_deref(),
        )
        .expect("session");
        for name in tables {
            register_table(conn, &ctx, name);
        }
        let (_, plan) = conn.inner.statement_plans.get(sql).expect("kept");
        let bound = bridge_on_runtime(StatementPlans::bind(plan, &ctx), &shared_io_runtime())
            .expect("bind");
        (ctx, bound)
    }

    /// A statement over catalog tables is kept, and its plan binds to the
    /// tables a later run registers and reads their rows committed since. A
    /// table not registered, or whose schema has changed since, sends the
    /// statement back to parsing; a search function's statement is not kept.
    #[test]
    fn a_kept_statement_binds_only_to_its_unchanged_tables() {
        let conn = connect("memory://").expect("connect");
        let field = Field::new("tag", DataType::LargeUtf8, true);
        let tags = one_column_table(&conn, "tags", field, distinct_strings("a", 3));
        let every = "SELECT tag FROM tags";
        assert_eq!(n_rows(&conn.query_sql(every).expect("sql")), 3);
        let (tables, _) = conn.inner.statement_plans.get(every).expect("kept");
        assert_eq!(tables.names, ["tags"]);
        assert!(tables.reads_data, "a query reads its table's rows");

        tags.append(
            &RecordBatch::try_new(tags.schema(), vec![distinct_strings("c", 4)]).expect("batch"),
            None,
        )
        .expect("append");
        let (ctx, bound) = bind_kept(&conn, every, &["tags"]);
        let bound = bound.expect("an unchanged table binds");
        let rows = bridge_on_runtime(
            async { ctx.execute_logical_plan(bound).await?.collect().await },
            &shared_io_runtime(),
        )
        .expect("execute");
        assert_eq!(n_rows(&rows), 7, "the rows committed since");

        assert!(
            bind_kept(&conn, every, &[]).1.is_none(),
            "a table not registered"
        );
        conn.apply_schema(
            "tags",
            &SchemaPatch::new(vec![
                FieldPatch::named("note").with_type(DataType::LargeUtf8),
            ]),
            None,
        )
        .expect("add a column");
        assert!(
            bind_kept(&conn, every, &["tags"]).1.is_none(),
            "a schema changed since"
        );

        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs")
            .append(
                &build_title_batch(&["the quick brown fox", "a lazy dog"]),
                None,
            )
            .expect("append");
        let search = "SELECT _id FROM bm25_search('docs', 'title', 'fox', 10)";
        assert_eq!(n_rows(&conn.query_sql(search).expect("search")), 1);
        assert!(
            conn.inner.statement_plans.get(search).is_none(),
            "a search function's statement"
        );
    }

    /// Runs `sql` on `conn`: its rows, and the columns of the one table its
    /// kept plan scans.
    fn rows_and_scanned_columns(conn: &Connection, sql: &str) -> (String, Vec<String>) {
        let rows = pretty_format_batches(&conn.query_sql(sql).expect(sql))
            .expect("format")
            .to_string();
        // The first two asks hold back the plan of a statement that may be read without one.
        let mut asks = (0..3).filter_map(|_| conn.inner.statement_plans.get(sql));
        let (_, plan) = asks.next().expect("kept");
        let mut scans = Vec::new();
        plan.apply_with_subqueries(|node| {
            if let LogicalPlan::TableScan(scan) = node {
                scans.push(
                    scan.source
                        .schema()
                        .fields()
                        .iter()
                        .map(|field| field.name().clone())
                        .collect::<Vec<_>>(),
                );
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .expect("walk the plan");
        let [scanned] = <[_; 1]>::try_from(scans).expect("one scan");
        (rows, scanned)
    }

    /// A statement that names a few of a table's columns plans over only
    /// those and the id column, and answers as a statement over every column
    /// does. Run again after a column its text names is added, a kept
    /// statement plans over that column too.
    #[test]
    fn a_statement_plans_over_only_the_columns_it_names() {
        /// Columns past the named ones, so the statements leave most out.
        const UNNAMED: i64 = 20;
        let conn = connect("memory://").expect("connect");
        let mut fields = vec![
            Field::new("k", DataType::LargeUtf8, false),
            Field::new("Mixed", DataType::Int64, true),
        ];
        fields.extend((0..UNNAMED).map(|i| Field::new(format!("c{i}"), DataType::Int64, true)));
        let schema = Arc::new(Schema::new(fields));
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(LargeStringArray::from(vec!["a", "b", "c"])),
            Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])),
        ];
        columns.extend(
            (0..UNNAMED).map(|i| Arc::new(Int64Array::from(vec![i, i + 1, i + 2])) as ArrayRef),
        );
        conn.create_table("wide", Arc::clone(&schema), IndexSpec::new())
            .expect("create")
            .append(&RecordBatch::try_new(schema, columns).expect("batch"), None)
            .expect("append");

        let id_column = default_id_column();
        // The columns of `every` that `names` holds, and the id column.
        let kept = |every: &[String], names: &[&str]| -> Vec<String> {
            every
                .iter()
                .filter(|name| **name == id_column || names.contains(&name.as_str()))
                .cloned()
                .collect()
        };

        let (_, every) = rows_and_scanned_columns(&conn, "SELECT * FROM wide");
        let narrow = r#"SELECT k, "Mixed" FROM wide WHERE c3 > 3 ORDER BY k"#;
        let whole = r#"SELECT k, "Mixed" FROM (SELECT * FROM wide) s WHERE c3 > 3 ORDER BY k"#;
        let (rows, scanned) = rows_and_scanned_columns(&conn, narrow);
        assert_eq!(scanned, kept(&every, &["k", "Mixed", "c3"]));
        assert!(scanned.len() < every.len(), "narrowed: {scanned:?}");
        assert_eq!(rows, rows_and_scanned_columns(&conn, whole).0);

        // `note` names no column of `wide` yet, only the subquery's alias.
        let narrow = "SELECT note FROM (SELECT k AS note FROM wide) s ORDER BY note";
        let whole = "SELECT note FROM (SELECT k AS note FROM (SELECT * FROM wide) w) s \
                     ORDER BY note";
        let (rows, scanned) = rows_and_scanned_columns(&conn, narrow);
        assert_eq!(scanned, kept(&every, &["k"]));
        assert_eq!(rows, rows_and_scanned_columns(&conn, whole).0);
        conn.apply_schema(
            "wide",
            &SchemaPatch::new(vec![
                FieldPatch::named("note").with_type(DataType::LargeUtf8),
            ]),
            None,
        )
        .expect("add a column");
        let (_, every) = rows_and_scanned_columns(&conn, "SELECT * FROM wide");
        assert!(every.iter().any(|name| name == "note"), "{every:?}");
        let (rows, scanned) = rows_and_scanned_columns(&conn, narrow);
        assert_eq!(
            scanned,
            kept(&every, &["k", "note"]),
            "a column added since"
        );
        assert_eq!(rows, rows_and_scanned_columns(&conn, whole).0);
    }

    /// A statement naming a column the table does not hold is planned again
    /// over every column, so its error still suggests the column it meant,
    /// though its narrowed table holds only the id column.
    #[test]
    fn a_misspelt_column_is_suggested_from_every_column() {
        /// Columns besides the one meant.
        const OTHERS: i64 = 20;
        let conn = connect("memory://").expect("connect");
        let mut fields = vec![Field::new("title", DataType::LargeUtf8, false)];
        fields.extend((0..OTHERS).map(|i| Field::new(format!("c{i}"), DataType::Int64, false)));
        let schema = Arc::new(Schema::new(fields));
        let mut columns: Vec<ArrayRef> = vec![Arc::new(LargeStringArray::from(vec!["a", "b"]))];
        columns.extend((0..OTHERS).map(|i| Arc::new(Int64Array::from(vec![i, i + 1])) as ArrayRef));
        conn.create_table("docs", Arc::clone(&schema), IndexSpec::new())
            .expect("create")
            .append(&RecordBatch::try_new(schema, columns).expect("batch"), None)
            .expect("append");

        let err = conn
            .query_sql("SELECT titles FROM docs")
            .expect_err("no such column");
        assert!(err.to_string().contains("Did you mean 'title'"), "{err}");
        // Any other planning error is the statement's own, not planned again.
        let err = conn
            .query_sql("SELECT no_such_function(title) FROM docs")
            .expect_err("no such function");
        assert!(err.to_string().contains("no_such_function"), "{err}");
    }

    /// A column named like a keyword the parser reads as a call with no
    /// parentheses (`user`) is one the statement names: the table plans
    /// over it, and the statement answers as one over every column does.
    #[test]
    fn a_column_named_user_is_one_the_statement_names() {
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("user", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(LargeStringArray::from(vec!["a", "b", "a"])),
            Arc::new(Int64Array::from(vec![1, 2, 3])),
        ];
        conn.create_table("events", Arc::clone(&schema), IndexSpec::new())
            .expect("create")
            .append(&RecordBatch::try_new(schema, columns).expect("batch"), None)
            .expect("append");

        for (narrow, whole) in [
            (
                "SELECT user, COUNT(*) FROM events GROUP BY user ORDER BY user",
                "SELECT user, COUNT(*) FROM (SELECT * FROM events) s GROUP BY user ORDER BY user",
            ),
            (
                r#"SELECT 1 AS "user", COUNT(*) FROM events GROUP BY user ORDER BY 2"#,
                r#"SELECT 1 AS "user", COUNT(*) FROM (SELECT * FROM events) s GROUP BY user ORDER BY 2"#,
            ),
        ] {
            let (rows, scanned) = rows_and_scanned_columns(&conn, narrow);
            assert!(scanned.iter().any(|name| name == "user"), "{scanned:?}");
            assert!(!scanned.iter().any(|name| name == "n"), "{scanned:?}");
            assert_eq!(rows, rows_and_scanned_columns(&conn, whole).0, "{narrow}");
        }
    }

    /// A kept statement whose column has changed type since is parsed again:
    /// its kept plan does not bind, and the statement answers in the new type.
    #[test]
    fn a_statement_over_a_retyped_column_is_parsed_again() {
        let (conn, _dir) = storage_conn();
        let digits = LargeStringArray::from(vec![Some("1"), Some("2"), Some("3")]);
        one_column_table(
            &conn,
            "codes",
            Field::new("code", DataType::LargeUtf8, true),
            Arc::new(digits),
        );
        let every = "SELECT code FROM codes";
        let before = conn.query_sql(every).expect("sql");
        assert_eq!(
            before[0].schema().field(0).data_type(),
            &DataType::LargeUtf8
        );
        assert!(conn.inner.statement_plans.get(every).is_some(), "kept");

        conn.apply_schema(
            "codes",
            &SchemaPatch::new(vec![FieldPatch::named("code").with_type(DataType::Int64)]),
            None,
        )
        .expect("retype");
        assert!(
            bind_kept(&conn, every, &["codes"]).1.is_none(),
            "a column retyped since"
        );
        let after = conn.query_sql(every).expect("sql");
        assert_eq!(
            after[0].schema().field(0).data_type(),
            &DataType::Int64,
            "the column's new type"
        );
        assert_eq!(n_rows(&after), 3);
    }

    /// The plan `sql` parses to over the catalog tables `tables`, before any
    /// optimization, as `query_sql` parses it before keeping it.
    fn parsed(conn: &Connection, sql: &str, tables: &[&str]) -> LogicalPlan {
        let ctx = sql_session_context(
            &conn.inner.connection_memory_budget,
            conn.inner.sql_spill.as_deref(),
        )
        .expect("session");
        for name in tables {
            register_table(conn, &ctx, name);
        }
        bridge_on_runtime(
            async { ctx.state().create_logical_plan(sql).await },
            &shared_io_runtime(),
        )
        .expect("parse")
    }

    /// Kept statements are bounded by bytes. Past the bound the least
    /// recently run one goes; each one's bytes are held against the
    /// connection's budget and given back when it goes; a budget that needs
    /// the room takes every one back; none is kept past the budget's share;
    /// and a statement past the most one may hold is not kept.
    #[test]
    fn kept_statements_are_bounded_by_bytes_and_held_against_the_budget() {
        let conn = connect("memory://").expect("connect");
        one_column_table(
            &conn,
            "tags",
            Field::new("tag", DataType::LargeUtf8, true),
            distinct_strings("a", 3),
        );
        let sqls: Vec<String> = (0..3)
            .map(|i| format!("SELECT tag FROM tags WHERE tag = 'a{i}'"))
            .collect();
        let plans: Vec<LogicalPlan> = sqls
            .iter()
            .map(|sql| parsed(&conn, sql, &["tags"]))
            .collect();
        let tables = KeptTables {
            names: vec!["tags".to_string()],
            reads_data: true,
            statistics: true,
            declared_types: false,
            describes_catalog: false,
            columns: None,
            page: false,
        };
        let bytes: Vec<usize> = sqls
            .iter()
            .zip(&plans)
            .map(|(sql, plan)| statement_bytes(sql, &tables, plan))
            .collect();
        assert!(
            bytes.iter().all(|b| *b == bytes[0]),
            "statements of one shape hold the same bytes: {bytes:?}"
        );
        let one = bytes[0];

        // Room for two: the third pushes out the least recently run.
        let budget = ConnectionMemoryBudget::measured();
        let kept = StatementPlans::with_max_bytes(&budget, 2 * one + one / 2);
        kept.keep(&sqls[0], tables.clone(), &plans[0]);
        kept.keep(&sqls[1], tables.clone(), &plans[1]);
        assert_eq!(budget.used(), 2 * one, "each kept statement's bytes held");
        assert!(
            kept.get(&sqls[0]).is_some(),
            "run again, so the most recent"
        );
        kept.keep(&sqls[2], tables.clone(), &plans[2]);
        assert!(kept.get(&sqls[0]).is_some(), "the recently run one stays");
        assert!(kept.get(&sqls[1]).is_none(), "the least recently run goes");
        assert!(kept.get(&sqls[2]).is_some(), "the new one is kept");
        assert_eq!(budget.used(), 2 * one, "the dropped one's bytes given back");

        // A reservation the budget has no room for takes the kept ones back.
        let budget = ConnectionMemoryBudget::with_limit(u64::try_from(100 * one).expect("u64"));
        let limit = budget.remaining().expect("bounded");
        let kept = StatementPlans::with_max_bytes(&budget, usize::MAX);
        kept.keep(&sqls[0], tables.clone(), &plans[0]);
        assert_eq!(kept.len(), 1);
        let _query = budget
            .try_reserve(limit - one / 2)
            .expect("the kept statement gives its room back");
        assert_eq!(kept.len(), 0, "every kept statement given back");

        // A tenth of this budget is less than one statement: none is kept.
        let budget = ConnectionMemoryBudget::with_limit(u64::try_from(5 * one).expect("u64"));
        let kept = StatementPlans::with_max_bytes(&budget, usize::MAX);
        kept.keep(&sqls[0], tables.clone(), &plans[0]);
        assert_eq!(kept.len(), 0, "past the budget's share");
        assert_eq!(budget.used(), 0);

        // A long `IN` list is parsed each time it runs.
        let values: Vec<String> = (0..20_000).map(|i| format!("'v{i}'")).collect();
        let long = format!("SELECT tag FROM tags WHERE tag IN ({})", values.join(", "));
        assert!(
            statement_bytes(&long, &tables, &parsed(&conn, &long, &["tags"]))
                > STATEMENT_PLAN_MAX_BYTES
        );
        assert_eq!(n_rows(&conn.query_sql(&long).expect("sql")), 0);
        assert!(
            conn.inner.statement_plans.get(&long).is_none(),
            "past the most one statement may hold"
        );
    }

    /// A kept statement's bytes count the columns it names: each name's text
    /// and its slot in the set, held against the budget with the plan.
    #[test]
    fn a_kept_statements_bytes_count_the_columns_it_names() {
        /// Columns the statement names, enough that their bytes stand out.
        const NAMED: usize = 1_000;
        let conn = connect("memory://").expect("connect");
        one_column_table(
            &conn,
            "tags",
            Field::new("tag", DataType::LargeUtf8, true),
            distinct_strings("a", 3),
        );
        let sql = "SELECT tag FROM tags";
        let plan = parsed(&conn, sql, &["tags"]);
        let unnamed = KeptTables {
            names: vec!["tags".to_string()],
            reads_data: true,
            statistics: true,
            declared_types: false,
            describes_catalog: false,
            columns: None,
            page: false,
        };
        let names: HashSet<String> = (0..NAMED).map(|i| format!("column_{i}")).collect();
        let text: usize = names.iter().map(String::len).sum();
        let named = KeptTables {
            columns: Some(Arc::new(NamedColumns::new(names))),
            ..unnamed.clone()
        };
        assert!(
            statement_bytes(sql, &named, &plan)
                >= statement_bytes(sql, &unnamed, &plan) + NAMED * size_of::<String>() + text
        );
    }

    /// A table's value counts are its `GROUP BY` counts, merged across superfiles.
    #[test]
    fn value_counts_match_the_grouped_count() {
        let conn = connect("memory://").expect("connect");
        create_cab_types(&conn, "cabs");
        assert_value_counts(&conn, "cabs", "title", Answered::FromStats);
    }

    /// A table fed by many small commits keeps each commit's exact value tables, a column
    /// whose values all differ within a commit included (one reading per sensor per commit,
    /// a unique id): a superfile of a few columns is well within its budget for them. The
    /// sensor's value counts come from the statistics, and a point lookup on an id reads one
    /// superfile of the many, by the bounds each commit's ids keep.
    #[test]
    fn small_commits_keep_their_exact_tables_and_a_point_lookup_reads_one() {
        const COMMITS: usize = 30;
        const SENSORS: usize = 100;
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::LargeUtf8, false),
            Field::new("sensor", DataType::Int64, false),
        ]));
        let table = conn
            .create_table("readings", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        for commit in 0..COMMITS {
            let ids: Vec<String> = (0..SENSORS)
                .map(|sensor| format!("{commit:04}-{sensor:03}"))
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(ids)),
                    Arc::new(Int64Array::from_iter_values(0..SENSORS as i64)),
                ],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        let reader = table.local_handle().reader().expect("reader");
        let superfiles = reader.manifest().get_all_superfiles();
        assert_eq!(superfiles.len(), COMMITS, "one superfile a commit");
        let id = reader.manifest().field_id("id").expect("id column");
        for entry in superfiles {
            assert!(
                entry
                    .scalar_stats
                    .get(id)
                    .is_some_and(|stats| stats.value_counts.is_some()),
                "a commit of {SENSORS} distinct ids keeps their table"
            );
        }
        assert_value_counts(&conn, "readings", "sensor", Answered::FromStats);

        let (found, stats) = with_op_stats(|| {
            conn.query_sql("SELECT sensor FROM readings WHERE id = '0017-042'")
                .expect("point lookup")
        });
        assert_eq!(found.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        // One superfile's rows are read, of the table's `COMMITS` superfiles. The prune weighs all
        // of them on the planning task, and still counts them into this query's stats.
        assert_eq!(stats.superfiles_considered, COMMITS as u64, "{stats:?}");
        assert_eq!(stats.planned_read_ranges, 1, "{stats:?}");
        assert_eq!(
            stats.rows_materialized, SENSORS as u64,
            "the lookup reads the one superfile whose ids hold the value: {stats:?}"
        );
    }

    /// Commits of the id table [`id_table`] builds, one superfile each.
    const ID_COMMITS: usize = 12;
    /// Bytes of one [`uuid_like`] id.
    const UUID_BYTES: usize = 36;
    /// Ids per commit of [`id_table`]: more than a superfile's exact value
    /// tables can hold (a table stores at least each value's bytes), so the
    /// ids' superfiles keep only min/max, as a large table's superfiles do.
    const IDS_PER_COMMIT: usize = VALUE_TABLES_BUDGET_BYTES / UUID_BYTES + 1;
    /// Distinct values of each middle group of [`id_table`]'s ids: few, so every
    /// superfile holds every middle piece, as a uuid's version group spreads
    /// over a large table.
    const SHARED_PIECES: usize = 3;
    /// Odd multiplier that scatters [`uuid_like`]'s heads over the whole `u32`
    /// range (a bijection), so every superfile's min/max spans the ids, as
    /// random uuids do.
    const HEAD_SCATTER: u32 = 0x9E37_79B1;

    /// A uuid-shaped id: a unique scattered head and a unique tail around
    /// middle groups drawn from [`SHARED_PIECES`] values, so it indexes as five
    /// terms and three of them are in every superfile.
    fn uuid_like(n: usize) -> String {
        let piece = n % SHARED_PIECES;
        let head = (n as u32).wrapping_mul(HEAD_SCATTER);
        format!("{head:08x}-{piece:04x}-4{piece:03x}-a{piece:03x}-{n:012x}")
    }

    /// A storage-backed table of [`ID_COMMITS`] superfiles of [`uuid_like`] ids
    /// in an FTS-indexed `osid` column, and the ids, commit by commit.
    fn id_table() -> (tempfile::TempDir, Connection, Vec<Vec<String>>) {
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "osid",
            DataType::LargeUtf8,
            false,
        )]));
        let table = conn
            .create_table("ids", Arc::clone(&schema), IndexSpec::new().fts("osid"))
            .expect("create");
        let mut commits = Vec::with_capacity(ID_COMMITS);
        for commit in 0..ID_COMMITS {
            let ids: Vec<String> = (0..IDS_PER_COMMIT)
                .map(|i| uuid_like(commit * IDS_PER_COMMIT + i))
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(LargeStringArray::from(ids.clone()))],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
            commits.push(ids);
        }
        (dir, conn, commits)
    }

    /// The `osid` values a statement returns, sorted.
    fn osids_of(conn: &Connection, sql: &str) -> Vec<String> {
        let mut out: Vec<String> = conn
            .query_sql(sql)
            .expect("query")
            .iter()
            .flat_map(|batch| {
                let col = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("osid is LargeUtf8");
                (0..col.len())
                    .map(|i| col.value(i).to_owned())
                    .collect::<Vec<_>>()
            })
            .collect();
        out.sort();
        out
    }

    /// An `IN` list of ids that each split into several terms skips every
    /// superfile that holds no whole id, though each holds some of the ids'
    /// pieces: ids the table lacks open no superfile, and ids it holds open
    /// only the superfiles that hold them. The rows equal those of the same
    /// list over an expression no index can prune by.
    #[test]
    fn an_in_list_of_split_ids_opens_only_the_superfiles_holding_a_whole_id() {
        let (_dir, conn, commits) = id_table();
        let in_list = |ids: &[String]| {
            ids.iter()
                .map(|id| format!("'{id}'"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let total = ID_COMMITS * IDS_PER_COMMIT;
        let table = conn.open_table("ids").expect("open");
        let reader = table.local_handle().reader().expect("reader");
        let osid = reader.manifest().field_id("osid").expect("osid column");
        for entry in reader.manifest().get_all_superfiles() {
            assert!(
                entry
                    .scalar_stats
                    .get(osid)
                    .is_none_or(|stats| stats.value_counts.is_none()),
                "the ids are past the value-table budget: only the term index can skip"
            );
        }

        // New ids: the same shared middle pieces, a head and tail no row has.
        let new: Vec<String> = (total..total + IDS_PER_COMMIT).map(uuid_like).collect();
        let (rows, stats) = with_op_stats(|| {
            osids_of(
                &conn,
                &format!("SELECT osid FROM ids WHERE osid IN ({})", in_list(&new)),
            )
        });
        assert!(rows.is_empty(), "no new id is stored: {rows:?}");
        assert_eq!(stats.superfiles_considered, ID_COMMITS as u64, "{stats:?}");
        assert_eq!(
            stats.presence_pruning_survived, 0,
            "no superfile holds a whole new id: {stats:?}"
        );

        // Stored ids from two commits, mixed with new ones.
        let mut asked: Vec<String> = new.clone();
        asked.extend(commits[2].iter().take(3).cloned());
        asked.extend(commits[9].iter().take(2).cloned());
        let sql = format!("SELECT osid FROM ids WHERE osid IN ({})", in_list(&asked));
        let (rows, stats) = with_op_stats(|| osids_of(&conn, &sql));
        assert_eq!(
            stats.presence_pruning_survived, 2,
            "only the two superfiles holding a stored id: {stats:?}"
        );
        // The oracle: `concat` hides the column from every prune.
        let unpruned = osids_of(
            &conn,
            &format!(
                "SELECT osid FROM ids WHERE concat(osid, '') IN ({})",
                in_list(&asked)
            ),
        );
        let mut expected: Vec<String> = commits[2].iter().take(3).cloned().collect();
        expected.extend(commits[9].iter().take(2).cloned());
        expected.sort();
        assert_eq!(rows, expected);
        assert_eq!(rows, unpruned);
    }

    /// Rows without a value count under a null key, as `GROUP BY` puts them in a null group.
    #[test]
    fn value_counts_count_missing_values_under_a_null_key() {
        let conn = connect("memory://").expect("connect");
        let tags = LargeStringArray::from(vec![Some("a"), None, Some("a"), None, Some("b")]);
        one_column_table(
            &conn,
            "tags",
            Field::new("tag", DataType::LargeUtf8, true),
            Arc::new(tags),
        );
        assert_value_counts(&conn, "tags", "tag", Answered::FromStats);
    }

    /// A file whose column holds only nulls counts as its nulls, so a column filled in later
    /// is still answered from the statistics.
    #[test]
    fn value_counts_count_an_all_null_file_as_its_nulls() {
        let conn = connect("memory://").expect("connect");
        let table = one_column_table(
            &conn,
            "tags",
            Field::new("tag", DataType::LargeUtf8, true),
            Arc::new(LargeStringArray::from(vec![None::<&str>, None])),
        );
        assert_value_counts(&conn, "tags", "tag", Answered::FromStats);
        let schema = table.schema();
        table
            .append(
                &RecordBatch::try_new(
                    schema,
                    vec![Arc::new(LargeStringArray::from(vec!["x", "y"]))],
                )
                .expect("batch"),
                None,
            )
            .expect("append");
        assert_value_counts(&conn, "tags", "tag", Answered::FromStats);
    }

    /// Integer, boolean and decimal columns are counted from the statistics too, each value
    /// under its own type.
    #[test]
    fn value_counts_answer_non_string_columns() {
        let conn = connect("memory://").expect("connect");
        one_column_table(
            &conn,
            "ints",
            Field::new("n", DataType::Int64, true),
            Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(1), None])),
        );
        one_column_table(
            &conn,
            "flags",
            Field::new("on", DataType::Boolean, true),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                Some(true),
            ])),
        );
        one_column_table(
            &conn,
            "prices",
            Field::new("price", DataType::Decimal128(10, 2), true),
            Arc::new(
                Decimal128Array::from(vec![Some(150), Some(150), Some(299)])
                    .with_precision_and_scale(10, 2)
                    .expect("decimal"),
            ),
        );
        assert_value_counts(&conn, "ints", "n", Answered::FromStats);
        assert_value_counts(&conn, "flags", "on", Answered::FromStats);
        assert_value_counts(&conn, "prices", "price", Answered::FromStats);
    }

    /// Past what one superfile keeps, or past the table-wide limit of distinct values across
    /// two, the statistics hold no exact answer and the grouped count runs.
    #[test]
    fn value_counts_past_the_limits_run_the_grouped_count() {
        let conn = connect("memory://").expect("connect");
        let field = Field::new("tag", DataType::LargeUtf8, true);
        one_column_table(
            &conn,
            "wide",
            field.clone(),
            distinct_strings("w", PAST_THE_FILE_BUDGET),
        );
        assert_value_counts(&conn, "wide", "tag", Answered::ByGroupBy);

        let table = one_column_table(
            &conn,
            "split",
            field,
            distinct_strings("a", UNDER_THE_TABLE_LIMIT),
        );
        assert_value_counts(&conn, "split", "tag", Answered::FromStats);
        table
            .append(
                &RecordBatch::try_new(
                    table.schema(),
                    vec![distinct_strings("b", UNDER_THE_TABLE_LIMIT)],
                )
                .expect("batch"),
                None,
            )
            .expect("append");
        assert_value_counts(&conn, "split", "tag", Answered::ByGroupBy);
    }

    /// A column in the middle of a type change has files counted in its old type, so the
    /// grouped count answers, reading every value as the new type.
    #[test]
    fn value_counts_of_a_column_mid_type_change_run_the_grouped_count() {
        let (conn, _dir) = storage_conn();
        let digits = LargeStringArray::from(vec![Some("1"), Some("x"), Some("1")]);
        one_column_table(
            &conn,
            "codes",
            Field::new("code", DataType::LargeUtf8, true),
            Arc::new(digits),
        );
        conn.apply_schema(
            "codes",
            &SchemaPatch::new(vec![FieldPatch::named("code").with_type(DataType::Int64)]),
            None,
        )
        .expect("retype");
        assert_value_counts(&conn, "codes", "code", Answered::ByGroupBy);
    }

    /// The counts follow the table: an append adds its file's counts, and a compaction that
    /// swaps the files for one leaves the same counts, all from the statistics.
    #[test]
    fn value_counts_follow_appends_and_compaction() {
        let (conn, _dir) = storage_conn();
        create_cab_types(&conn, "cabs");
        assert_value_counts(&conn, "cabs", "title", Answered::FromStats);
        let table = conn.open_table("cabs").expect("open");
        table
            .append(&build_title_batch(&["green", "taxi"]), None)
            .expect("append");
        assert_value_counts(&conn, "cabs", "title", Answered::FromStats);

        let files = |table: &Supertable| {
            table
                .local_handle()
                .reader()
                .expect("reader")
                .n_superfiles()
        };
        let before = files(&table);
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                min_superfiles_for_merge: MERGE_AT_SUPERFILES,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
        let table = conn.open_table("cabs").expect("reopen");
        let after = files(&table);
        assert!(
            after < before,
            "the compaction merged the files: {before} -> {after}"
        );
        assert_value_counts(&conn, "cabs", "title", Answered::FromStats);
    }

    /// A table with no rows has no value and no null: no rows, from the statistics.
    #[test]
    fn value_counts_of_an_empty_table_are_empty() {
        let conn = connect("memory://").expect("connect");
        conn.create_table("empty", schema_id_title(), IndexSpec::new())
            .expect("create");
        assert_value_counts(&conn, "empty", "title", Answered::FromStats);
        let direct = conn
            .open_table("empty")
            .expect("open")
            .value_counts("title")
            .expect("value counts");
        assert_eq!(direct.num_rows(), 0);
    }

    /// A column named `count` is counted like any other, its counts beside it under
    /// `count(*)`; a column named `count(*)` itself is refused, since its counts would take its
    /// name.
    #[test]
    fn value_counts_keep_a_column_named_count_apart_from_its_counts() {
        let conn = connect("memory://").expect("connect");
        one_column_table(
            &conn,
            "tallies",
            Field::new("count", DataType::Int64, true),
            Arc::new(Int64Array::from(vec![7, 7, 9])),
        );
        assert_value_counts(&conn, "tallies", "count", Answered::FromStats);
        let counts = conn
            .open_table("tallies")
            .expect("open")
            .value_counts("count")
            .expect("value counts");
        let names: Vec<&str> = counts
            .schema_ref()
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        assert_eq!(names, vec!["count", "count(*)"]);

        one_column_table(
            &conn,
            "odd",
            Field::new("count(*)", DataType::Int64, true),
            Arc::new(Int64Array::from(vec![1])),
        );
        assert!(
            conn.open_table("odd")
                .expect("open")
                .value_counts("count(*)")
                .is_err()
        );
    }

    /// After a delete the per-file counts still hold the deleted row: the first count runs the
    /// grouped count, which reads the deleted row's statistics, and from then on the statistics
    /// answer, corrected for it. An unknown column is an error.
    #[test]
    fn value_counts_correct_for_deletes_and_refuse_unknown_columns() {
        let (conn, _dir) = storage_conn();
        create_cab_types(&conn, "cabs");
        let table = conn.open_table("cabs").expect("open");
        table.delete(col("title").eq(lit("green"))).expect("delete");
        assert_value_counts(&conn, "cabs", "title", Answered::FromStats);
        assert!(table.value_counts("no_such_column").is_err());
    }

    /// The catalog and a table's reader plan the same aggregate the same way: same rows, and
    /// neither scans. The two build their SQL context separately, and once drifted apart.
    #[test]
    fn query_sql_plans_aggregates_like_the_table_reader() {
        let conn = connect("memory://").expect("connect");
        create_cab_types(&conn, "cabs");
        let reader = conn
            .open_table_handle("cabs")
            .expect("handle")
            .reader()
            .expect("reader");

        let sql = "SELECT title, count(*) FROM {} GROUP BY title";
        let through_catalog = conn.query_sql(&sql.replace("{}", "cabs")).expect("catalog");
        let through_reader = reader
            .query_sql(&sql.replace("{}", TABLE_NAME))
            .expect("reader");
        assert_eq!(
            grouped_counts(&through_catalog),
            grouped_counts(&through_reader)
        );

        let catalog_plan = conn
            .query_sql(&format!("EXPLAIN {}", sql.replace("{}", "cabs")))
            .expect("catalog explain");
        let reader_plan = reader
            .query_sql(&format!("EXPLAIN {}", sql.replace("{}", TABLE_NAME)))
            .expect("reader explain");
        assert!(!scans(&catalog_plan), "catalog plan scans");
        assert!(!scans(&reader_plan), "reader plan scans");
    }

    /// Deleted rows never reach a covered aggregate: a superfile with tombstones is not clean, so
    /// the rewrite scans it and the scan drops the deleted rows.
    #[test]
    fn query_sql_covered_aggregates_see_deletes() {
        // Deletes need durable storage; `memory://` refuses them.
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        create_cab_types(&conn, "cabs");
        conn.open_table("cabs")
            .expect("open")
            .delete(col("title").eq(lit("green")))
            .expect("delete");

        assert_eq!(
            grouped_counts(
                &conn
                    .query_sql("SELECT title, count(*) FROM cabs GROUP BY title")
                    .expect("grouped")
            ),
            vec![("fhv".to_string(), 1), ("yellow".to_string(), 3)],
            "the deleted group is gone"
        );
        let n = conn
            .query_sql("SELECT count(*) FROM cabs WHERE title = 'green'")
            .expect("filtered")[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64 count")
            .value(0);
        assert_eq!(n, 0, "deleted rows are not counted");
    }

    /// A fresh connection to a durable table, as a cold worker opens it: a clean table is
    /// answered from stats, and once rows are deleted the counts still leave them out.
    #[test]
    fn query_sql_covered_aggregates_after_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        create_cab_types(&connect(&uri).expect("connect"), "cabs");
        let grouped = "SELECT title, count(*) FROM cabs GROUP BY title";

        let reopened = connect(&uri).expect("reopen");
        let plan = reopened
            .query_sql(&format!("EXPLAIN {grouped}"))
            .expect("explain");
        assert!(
            !scans(&plan),
            "a clean reopened table is answered from stats"
        );

        reopened
            .open_table("cabs")
            .expect("open")
            .delete(col("title").eq(lit("green")))
            .expect("delete");
        let after_delete = connect(&uri).expect("reopen after delete");
        assert_eq!(
            grouped_counts(&after_delete.query_sql(grouped).expect("grouped")),
            vec![("fhv".to_string(), 1), ("yellow".to_string(), 3)]
        );
    }

    /// A nullable `title` and a nullable `fare` over two superfiles: four non-null fares summing
    /// to 20, and the non-null titles yellow twice, green once and fhv once.
    fn create_fares(conn: &Connection, name: &str) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("fare", DataType::Float64, true),
        ]));
        let table = conn
            .create_table(name, Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let batch = |titles: Vec<Option<&str>>, fares: Vec<Option<f64>>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles)),
                    Arc::new(Float64Array::from(fares)),
                ],
            )
            .expect("batch")
        };
        table
            .append(
                &batch(
                    vec![Some("yellow"), None, Some("green")],
                    vec![Some(10.0), Some(2.5), None],
                ),
                None,
            )
            .expect("append 1");
        table
            .append(
                &batch(
                    vec![Some("yellow"), Some("fhv"), None],
                    vec![None, Some(7.0), Some(0.5)],
                ),
                None,
            )
            .expect("append 2");
    }

    /// The single value in column `column` of a one-row result.
    fn single<A: Array + Clone + 'static>(batches: &[RecordBatch], column: usize) -> A {
        batches[0]
            .column(column)
            .as_any()
            .downcast_ref::<A>()
            .expect("column type")
            .clone()
    }

    /// `COUNT(column)` counts the column's non-null rows from the manifest's null counts, alone
    /// and beside `SUM` (the pair an average is assembled from), with no scan; under a range on
    /// the same column it still counts only non-null rows.
    #[test]
    fn query_sql_answers_column_counts_from_manifest_stats() {
        let conn = connect("memory://").expect("connect");
        create_fares(&conn, "fares");

        let count_only = "SELECT count(fare) AS n FROM fares";
        let counted = conn.query_sql(count_only).expect("count");
        assert_eq!(single::<Int64Array>(&counted, 0).value(0), 4);

        let pair = "SELECT sum(fare) AS s, count(fare) AS n FROM fares";
        let summed = conn.query_sql(pair).expect("sum and count");
        assert_eq!(single::<Float64Array>(&summed, 0).value(0), 20.0);
        assert_eq!(single::<Int64Array>(&summed, 1).value(0), 4);

        for sql in [count_only, pair] {
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            assert!(
                !scans(&plan),
                "answered from manifest stats, no scan: {sql}"
            );
        }

        let ranged = conn
            .query_sql("SELECT count(fare) AS n FROM fares WHERE fare >= 0")
            .expect("ranged count");
        assert_eq!(single::<Int64Array>(&ranged, 0).value(0), 4);
    }

    /// A grouped count is answered from the value counts even though the column holds nulls:
    /// filtered to the non-null values, from the counts alone; unfiltered, with the null group
    /// counted from the null counts.
    #[test]
    fn query_sql_answers_not_null_grouped_counts_from_value_counts() {
        let conn = connect("memory://").expect("connect");
        create_fares(&conn, "fares");

        let not_null = "SELECT title, count(*) FROM fares WHERE title IS NOT NULL GROUP BY title";
        assert_eq!(
            grouped_counts(&conn.query_sql(not_null).expect("grouped")),
            vec![
                ("fhv".to_string(), 1),
                ("green".to_string(), 1),
                ("yellow".to_string(), 2)
            ]
        );
        let plan = conn
            .query_sql(&format!("EXPLAIN {not_null}"))
            .expect("explain");
        assert!(!scans(&plan), "answered from value counts, no scan");

        let whole = "SELECT title, count(*) FROM fares GROUP BY title";
        assert_eq!(
            nullable_grouped_counts(&conn.query_sql(whole).expect("grouped")),
            vec![
                (None, 2),
                (Some("fhv".to_string()), 1),
                (Some("green".to_string()), 1),
                (Some("yellow".to_string()), 2)
            ]
        );
        let plan = conn
            .query_sql(&format!("EXPLAIN {whole}"))
            .expect("explain");
        assert!(!scans(&plan), "the null group comes from the null counts");
    }

    /// `(group, count)` rows of a grouped count whose group column may be null, sorted.
    fn nullable_grouped_counts(batches: &[RecordBatch]) -> Vec<(Option<String>, i64)> {
        let mut rows = Vec::new();
        for batch in batches {
            let groups = batch
                .column(0)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("LargeUtf8 group");
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 count");
            for i in 0..batch.num_rows() {
                let group = (!groups.is_null(i)).then(|| groups.value(i).to_string());
                rows.push((group, counts.value(i)));
            }
        }
        rows.sort();
        rows
    }

    /// Only `IS NOT NULL` on the grouping column itself, alone, is answered from its value
    /// counts. A filter on another column keeps the null group the value counts lack, and a
    /// conjunction narrows the rows below them; both are scanned.
    #[test]
    fn query_sql_scans_grouped_counts_under_any_other_filter() {
        let conn = connect("memory://").expect("connect");
        create_fares(&conn, "fares");

        let other_column =
            "SELECT title, count(*) FROM fares WHERE fare IS NOT NULL GROUP BY title";
        assert_eq!(
            nullable_grouped_counts(&conn.query_sql(other_column).expect("grouped")),
            vec![
                (None, 2),
                (Some("fhv".to_string()), 1),
                (Some("yellow".to_string()), 1)
            ]
        );
        let conjunction = "SELECT title, count(*) FROM fares \
                           WHERE title IS NOT NULL AND fare IS NOT NULL GROUP BY title";
        assert_eq!(
            grouped_counts(&conn.query_sql(conjunction).expect("grouped")),
            vec![("fhv".to_string(), 1), ("yellow".to_string(), 1)]
        );
        for sql in [other_column, conjunction] {
            let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
            assert!(scans(&plan), "must scan: {sql}");
        }
    }

    /// The rewrite only answers an aggregate over one table's scan; an aggregate over a join of
    /// two tables still scans both and counts the joined rows.
    #[test]
    fn query_sql_does_not_rewrite_an_aggregate_over_a_join() {
        let conn = connect("memory://").expect("connect");
        create_cab_types(&conn, "cabs");
        create_cab_types(&conn, "fares");

        let sql = "SELECT a.title, count(*) FROM cabs a JOIN fares b ON a.title = b.title \
                   GROUP BY a.title";
        assert_eq!(
            grouped_counts(&conn.query_sql(sql).expect("join")),
            vec![
                ("fhv".to_string(), 1),
                ("green".to_string(), 1),
                ("yellow".to_string(), 9)
            ]
        );
        let plan = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
        assert!(scans(&plan), "a join is planned as scans");
    }

    // Many distinct group keys force DataFusion's aggregate to build a real
    // hash table, so its memory pool (the connection budget) is exercised.
    fn many_distinct_titles() -> Vec<String> {
        (0..4000)
            .map(|i| format!("distinct title number {i} with some filler text"))
            .collect()
    }

    fn append_titles(conn: &Connection) -> usize {
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        let titles = many_distinct_titles();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        docs.append(&build_title_batch(&refs), None)
            .expect("append");
        titles.len()
    }

    /// Ingest the fixture on a measured connection, then return a 0-byte-gate
    /// connection over the same durable store plus the row count. Ingest is
    /// gated by the budget too, so setup runs on a measured connection and only
    /// the query connection carries the gate. Hold the `TempDir`: dropping it
    /// deletes the store.
    fn tiny_budget_conn_after_ingest() -> (tempfile::TempDir, Connection, usize) {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let n = append_titles(&connect(&uri).expect("writer connect"));
        let conn = connect_with(
            &uri,
            ConnectOptions::new().with_connection_memory_budget_bytes(1),
        )
        .expect("query connect");
        (dir, conn, n)
    }

    const HEAVY_GROUP_BY: &str = "SELECT title, COUNT(*) AS n FROM docs GROUP BY title";

    #[test]
    fn query_sql_under_measure_only_default_is_never_refused() {
        // Default budget only measures, so even a heavy aggregate runs.
        let conn = connect("memory://").expect("connect");
        let n = append_titles(&conn);
        let out = conn
            .query_sql(HEAVY_GROUP_BY)
            .expect("measure-only never refuses");
        assert_eq!(n_rows(&out), n);
    }

    #[test]
    fn query_sql_under_a_generous_budget_succeeds() {
        // 1 GiB is far more than the query needs, so the gate never trips.
        let conn = connect_with(
            "memory://",
            ConnectOptions::new().with_connection_memory_budget_bytes(1 << 30),
        )
        .expect("connect");
        let n = append_titles(&conn);
        let out = conn.query_sql(HEAVY_GROUP_BY).expect("well under 1 GiB");
        assert_eq!(n_rows(&out), n);
    }

    /// A connection budget roomy enough for the scan below, which a merge's charge then passes.
    const PAST_LIMIT_BUDGET_BYTES: u64 = 64 << 20;

    /// A merge charged past the limit leaves queries working: a scan answers, an aggregate is
    /// refused as `OverBudget`, and neither panics.
    #[test]
    fn a_merge_charged_past_the_limit_leaves_queries_working() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let n = append_titles(&connect(&uri).expect("writer connect"));
        let conn = connect_with(
            &uri,
            ConnectOptions::new().with_connection_memory_budget_bytes(PAST_LIMIT_BUDGET_BYTES),
        )
        .expect("query connect");
        let budget = &conn.inner.connection_memory_budget;
        let merge = budget.charge(budget.limit().expect("bounded") + 1);

        let rows = conn
            .query_sql("SELECT title FROM docs")
            .expect("a scan answers");
        assert_eq!(n_rows(&rows), n);
        let err = conn
            .query_sql(HEAVY_GROUP_BY)
            .expect_err("no room for the aggregate");
        assert!(
            matches!(err, InfinoError::OverBudget(_)),
            "expected OverBudget, got {err:?}"
        );
        drop(merge);
        assert_eq!(
            n_rows(&conn.query_sql(HEAVY_GROUP_BY).expect("room again")),
            n
        );
    }

    #[test]
    fn query_sql_over_a_tiny_budget_is_refused_as_over_budget() {
        // 0-byte gate: the aggregate can't reserve its first byte, and spilling
        // needs memory it doesn't have, so it's refused as OverBudget.
        let (_dir, conn, _n) = tiny_budget_conn_after_ingest();
        let err = conn
            .query_sql(HEAVY_GROUP_BY)
            .expect_err("a 0-byte gate refuses the aggregate");
        assert!(
            matches!(err, InfinoError::OverBudget(_)),
            "expected OverBudget, got {err:?}"
        );
    }

    #[test]
    fn query_sql_exact_ilike_over_a_tiny_budget_is_refused_as_over_budget() {
        // `title` is `standard`-analyzed, so `%filler%` is answered from the
        // dictionary, which charges what it holds to the connection budget
        // while the plan is built. A 0-byte gate refuses it as OverBudget.
        let (_dir, conn, _n) = tiny_budget_conn_after_ingest();
        let err = conn
            .query_sql("SELECT title FROM docs WHERE title ILIKE '%filler%'")
            .expect_err("a 0-byte gate refuses the exact path");
        assert!(
            matches!(&err, InfinoError::OverBudget(msg) if msg.contains("exact ILIKE")),
            "expected OverBudget, got {err:?}"
        );
    }

    #[test]
    fn query_sql_streaming_scan_is_not_refused_under_a_tiny_budget() {
        // A projection streams (no buffering), so it reserves nothing and runs
        // even at a 0-byte gate: the budget bounds sort/aggregate/join, not scans.
        let (_dir, conn, n) = tiny_budget_conn_after_ingest();
        let out = conn
            .query_sql("SELECT title FROM docs")
            .expect("a streaming scan is not gated");
        assert_eq!(n_rows(&out), n);
    }

    #[test]
    fn query_sql_sort_over_a_tiny_budget_is_refused_as_over_budget() {
        // The sort wraps the pool's refusal in context of its own ("Not enough
        // memory to continue external sort"); the wrapped refusal is still a
        // budget refusal, not a generic query error.
        let (_dir, conn, _n) = tiny_budget_conn_after_ingest();
        let err = conn
            .query_sql("SELECT title FROM docs ORDER BY title")
            .expect_err("a 0-byte gate refuses the sort");
        assert!(
            matches!(err, InfinoError::OverBudget(_)),
            "expected OverBudget, got {err:?}"
        );
    }

    #[test]
    fn a_wrapped_refusal_is_classified_by_its_root() {
        let wrapped = DataFusionError::ResourcesExhausted("over".into()).context("sorting");
        assert!(matches!(
            datafusion_error(&wrapped),
            InfinoError::OverBudget(msg) if msg == "over"
        ));
        // DataFusion's own `Execution` counts as ours until shown otherwise:
        // see `datafusion_error`.
        assert!(matches!(
            datafusion_error(&DataFusionError::Execution("boom".into())),
            InfinoError::Backend(_)
        ));
    }

    #[test]
    fn query_sql_zero_row_filter_preserves_projected_schema() {
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(&build_title_batch(&["alpha", "beta"]), None)
            .expect("append");

        // Same projection with rows gives the ground-truth schema to compare against.
        let with_rows = conn
            .query_sql("SELECT _id, title FROM docs")
            .expect("query with rows");
        let expected_schema = with_rows[0].schema();

        let batches = conn
            .query_sql("SELECT _id, title FROM docs WHERE title = 'no_match'")
            .expect("zero-row query must not error");
        assert!(
            !batches.is_empty(),
            "must contain at least one (empty) batch"
        );
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 0, "no rows should match");
        assert_eq!(
            batches[0].schema(),
            expected_schema,
            "zero-row schema must match the with-rows schema"
        );
    }

    #[test]
    fn query_sql_zero_row_group_by_preserves_projected_schema() {
        // GROUP BY is a different DataFusion operator path from a filtered scan;
        // zero matching groups must still produce a schema-bearing empty batch.
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(&build_title_batch(&["alpha", "beta"]), None)
            .expect("append");

        // The same aggregate over matching rows gives the ground-truth schema:
        // an aggregate's output schema (group keys + aggregate exprs) must be
        // identical whether or not any group forms.
        let with_groups = conn
            .query_sql("SELECT title, COUNT(*) AS n FROM docs GROUP BY title")
            .expect("GROUP BY with rows");
        let expected_schema = with_groups[0].schema();

        let batches = conn
            .query_sql(
                "SELECT title, COUNT(*) AS n FROM docs WHERE title = 'no_match' GROUP BY title",
            )
            .expect("zero-row GROUP BY must not error");
        assert!(
            !batches.is_empty(),
            "must contain at least one (empty) batch"
        );
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 0, "no groups should form");
        assert_eq!(
            batches[0].schema(),
            expected_schema,
            "zero-group schema must match the with-groups schema"
        );
    }

    /// A zero-row result must expose the caller-facing `LargeUtf8`, never the
    /// scan's `Utf8View`.
    ///
    /// The two zero-row tests above miss this. One uses an FTS column (never
    /// viewed), the other a `GROUP BY` (still emits an empty batch to take the
    /// schema from). A view only escapes when the plan emits no batch at all
    /// and the schema has to come from somewhere else, so this covers the
    /// shapes that emit nothing: an unmatched filter, an empty table, `LIMIT
    /// 0`, and an unmatched join.
    #[test]
    fn query_sql_zero_row_string_schema_is_large_utf8_not_view() {
        let conn = connect("memory://").expect("connect");
        // No FTS on `title`, so it is a plain scalar string and gets viewed.
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new())
            .expect("create docs");
        docs.append(&build_title_batch(&["alpha", "beta"]), None)
            .expect("append");
        conn.create_table("blank", schema_id_title(), IndexSpec::new())
            .expect("create blank");

        // Ground truth: the same projection over rows that exist.
        let matched = conn
            .query_sql("SELECT title FROM docs WHERE title = 'alpha'")
            .expect("matching query");
        assert_eq!(n_rows(&matched), 1, "exactly one row matches");

        // Collected rather than asserted per shape, so a regression names every
        // shape it broke instead of stopping at the first.
        let mut leaked: Vec<(&str, DataType)> = Vec::new();
        for sql in [
            "SELECT title FROM docs WHERE title = 'no_such_title'",
            "SELECT title FROM docs LIMIT 0",
            "SELECT title FROM blank",
            "SELECT a.title FROM docs a JOIN docs b ON a.title = b.title \
             WHERE a.title = 'no_such_title'",
        ] {
            let empty = conn.query_sql(sql).expect("zero-row query must not error");
            assert!(
                !empty.is_empty(),
                "{sql}: needs one empty batch to carry the schema"
            );
            assert_eq!(n_rows(&empty), 0, "{sql}: must return no rows");
            let ty = empty[0].schema().field(0).data_type().clone();
            if ty != DataType::LargeUtf8 {
                leaked.push((sql, ty));
            }
        }
        assert!(
            leaked.is_empty(),
            "zero-row shapes not LargeUtf8: {leaked:?}"
        );

        // The plain filter shape also matches the with-rows schema exactly,
        // names and nullability included.
        let empty = conn
            .query_sql("SELECT title FROM docs WHERE title = 'no_such_title'")
            .expect("zero-row query");
        assert_eq!(
            empty[0].schema(),
            matched[0].schema(),
            "zero-row and matching results must carry the same schema"
        );
    }

    /// Public path: a non-FTS `LargeUtf8` column is scanned as `Utf8View`, but
    /// `Connection::query_sql` returns it as `LargeUtf8` (the scan view is
    /// coerced at the plan output), so no `Utf8View` leaks to a caller.
    #[test]
    fn query_sql_public_string_result_is_large_utf8_not_view() {
        let conn = connect("memory://").expect("connect");
        // No FTS on `title`, so it is a plain scalar string and gets viewed
        // (the case the view targets).
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new())
            .expect("create docs");
        docs.append(&build_title_batch(&["alpha", "beta", "alpha"]), None)
            .expect("append");

        let batches = conn
            .query_sql("SELECT title FROM docs GROUP BY title ORDER BY title")
            .expect("group-by");
        let col = batches[0].column(0);
        assert_eq!(
            col.data_type(),
            &DataType::LargeUtf8,
            "public result must be LargeUtf8, not Utf8View"
        );
        let titles = col
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title downcasts to LargeStringArray");
        let got: Vec<&str> = (0..titles.len()).map(|i| titles.value(i)).collect();
        assert_eq!(got, vec!["alpha", "beta"], "distinct titles, ordered");
        assert!(
            col.as_any().downcast_ref::<StringViewArray>().is_none(),
            "Utf8View must not leak to the caller"
        );
    }

    /// Ungrouped `MIN`/`MAX` over a viewed string column through the public
    /// path (the shape that regressed before `expand_views_at_output`): must
    /// not error and returns `LargeUtf8`.
    #[test]
    fn query_sql_public_ungrouped_min_max_string() {
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new())
            .expect("create docs");
        docs.append(&build_title_batch(&["beta", "alpha", "gamma"]), None)
            .expect("append");

        let batches = conn
            .query_sql("SELECT MIN(title) lo, MAX(title) hi, COUNT(*) n FROM docs")
            .expect("ungrouped min/max over a viewed column");
        let lo = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("MIN(title) is LargeUtf8");
        assert_eq!(lo.value(0), "alpha");
    }

    #[test]
    fn update_storage_credentials_is_false_without_a_gcs_backend() {
        let conn = connect("memory://").expect("connect");
        assert!(
            !conn.update_storage_credentials(&[(
                "google_bearer_token".to_string(),
                "t1".to_string()
            )])
        );
    }

    /// Cross-table join whose key is a viewed string column: the join key comes
    /// back `LargeUtf8`, not a view.
    #[test]
    fn query_sql_join_across_tables_on_string_column() {
        let conn = connect("memory://").expect("connect");
        // No FTS, so `title` is a plain scalar string (viewed) in both tables.
        let a = conn
            .create_table("a", schema_id_title(), IndexSpec::new())
            .expect("create a");
        let b = conn
            .create_table("b", schema_id_title(), IndexSpec::new())
            .expect("create b");
        a.append(&build_title_batch(&["rust", "go"]), None)
            .expect("append a");
        b.append(&build_title_batch(&["rust", "go"]), None)
            .expect("append b");

        let batches = conn
            .query_sql("SELECT a.title FROM a JOIN b ON a.title = b.title ORDER BY a.title")
            .expect("cross-table join on a string key");
        let col = batches[0].column(0);
        assert_eq!(
            col.data_type(),
            &DataType::LargeUtf8,
            "joined string key must be LargeUtf8, not a view"
        );
        let t = col
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title is LargeUtf8");
        let got: Vec<&str> = (0..t.len()).map(|i| t.value(i)).collect();
        assert_eq!(got, vec!["go", "rust"]);
    }

    /// Two tables holding `ts` and `v` under different field ids: `a`
    /// declares `ts, v`, `b` declares `v, extra, ts`. Returns the
    /// connection with `a = {(1,x), (2,y), (3,z)}` and
    /// `b = {(4,y), (5,w)}` appended.
    fn tables_with_differing_field_ids() -> Connection {
        let conn = connect("memory://").expect("connect");
        let a_schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("v", DataType::LargeUtf8, true),
        ]));
        let b_schema = Arc::new(Schema::new(vec![
            Field::new("v", DataType::LargeUtf8, true),
            Field::new("extra", DataType::Int64, true),
            Field::new("ts", DataType::Int64, false),
        ]));
        let a = conn
            .create_table("a", Arc::clone(&a_schema), IndexSpec::new())
            .expect("create a");
        let b = conn
            .create_table("b", Arc::clone(&b_schema), IndexSpec::new())
            .expect("create b");
        a.append(
            &RecordBatch::try_new(
                a_schema,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2, 3])),
                    Arc::new(LargeStringArray::from(vec!["x", "y", "z"])),
                ],
            )
            .expect("a batch"),
            None,
        )
        .expect("append a");
        b.append(
            &RecordBatch::try_new(
                b_schema,
                vec![
                    Arc::new(LargeStringArray::from(vec!["y", "w"])),
                    Arc::new(Int64Array::from(vec![Some(0), None])),
                    Arc::new(Int64Array::from(vec![4, 5])),
                ],
            )
            .expect("b batch"),
            None,
        )
        .expect("append b");

        let id = |table: &str, column: &str| {
            conn.schema(table)
                .expect("schema")
                .fields()
                .iter()
                .find(|f| f.name == column)
                .expect("column")
                .id
        };
        assert_ne!(id("a", "v"), id("b", "v"), "fixture needs differing ids");
        assert_ne!(id("a", "ts"), id("b", "ts"), "fixture needs differing ids");
        conn
    }

    /// Every row of `batches` rendered as strings, one `Vec` per row.
    fn rows_of(batches: &[RecordBatch]) -> Vec<Vec<String>> {
        batches
            .iter()
            .flat_map(|b| {
                (0..b.num_rows()).map(move |r| {
                    b.columns()
                        .iter()
                        .map(|c| array_value_to_string(c, r).expect("render"))
                        .collect()
                })
            })
            .collect()
    }

    /// A query's output columns carry no field ids, whichever tables fed it.
    fn assert_no_field_ids(batches: &[RecordBatch]) {
        for batch in batches {
            for field in batch.schema().fields() {
                assert!(
                    !field
                        .metadata()
                        .contains_key(crate::supertable::schema::FIELD_ID_META_KEY),
                    "field `{}` leaks a field id",
                    field.name()
                );
            }
        }
    }

    /// A `UNION ALL` of two tables whose same-named columns carry different
    /// field ids feeds an aggregate: the plan's schema above the union must
    /// match what the logical plan derived, or planning fails.
    #[test]
    fn query_sql_union_of_tables_with_differing_field_ids_counts_distinct() {
        let conn = tables_with_differing_field_ids();
        let batches = conn
            .query_sql(
                "WITH u AS (SELECT ts, v AS w FROM a UNION ALL SELECT ts, v FROM b) \
                 SELECT count(*) AS n, count(DISTINCT w) AS d FROM u",
            )
            .expect("union feeding count(DISTINCT)");
        assert_eq!(rows_of(&batches), vec![vec!["5", "4"]]);
        assert_no_field_ids(&batches);
    }

    #[test]
    fn query_sql_union_of_tables_with_differing_field_ids_groups() {
        let conn = tables_with_differing_field_ids();
        let batches = conn
            .query_sql(
                "WITH u AS (SELECT ts, v AS w FROM a UNION ALL SELECT ts, v FROM b) \
                 SELECT w, count(*) AS n, max(ts) AS latest FROM u GROUP BY w ORDER BY w",
            )
            .expect("union feeding GROUP BY");
        assert_eq!(
            rows_of(&batches),
            vec![
                vec!["w", "1", "5"],
                vec!["x", "1", "1"],
                vec!["y", "2", "4"],
                vec!["z", "1", "3"],
            ]
        );
        assert_no_field_ids(&batches);
    }

    #[test]
    fn query_sql_union_of_tables_with_differing_field_ids_windows() {
        let conn = tables_with_differing_field_ids();
        let batches = conn
            .query_sql(
                "WITH u AS (SELECT ts, v AS w FROM a UNION ALL SELECT ts, v FROM b) \
                 SELECT w, ts, row_number() OVER (PARTITION BY w ORDER BY ts) AS rn \
                 FROM u ORDER BY w, ts",
            )
            .expect("union feeding a window");
        assert_eq!(
            rows_of(&batches),
            vec![
                vec!["w", "5", "1"],
                vec!["x", "1", "1"],
                vec!["y", "2", "1"],
                vec!["y", "4", "2"],
                vec!["z", "3", "1"],
            ]
        );
        assert_no_field_ids(&batches);
    }

    #[test]
    fn query_sql_join_of_tables_with_differing_field_ids() {
        let conn = tables_with_differing_field_ids();
        let batches = conn
            .query_sql(
                "SELECT a.v, count(*) AS n, max(a.ts) AS a_ts, max(b.ts) AS b_ts \
                 FROM a JOIN b ON a.v = b.v GROUP BY a.v",
            )
            .expect("join feeding an aggregate");
        assert_eq!(rows_of(&batches), vec![vec!["y", "1", "2", "4"]]);
        assert_no_field_ids(&batches);
    }

    /// Field ids still resolve the files' columns: after `a` renames `v`,
    /// its files (written under the old name) answer for the new name, on
    /// their own and in a union with `b`.
    #[test]
    fn query_sql_resolves_renamed_column_by_field_id_alone_and_in_a_union() {
        let conn = tables_with_differing_field_ids();
        let v_id = conn
            .schema("a")
            .expect("schema")
            .fields()
            .iter()
            .find(|f| f.name == "v")
            .expect("v")
            .id;
        conn.apply_schema(
            "a",
            &SchemaPatch::new(vec![FieldPatch::named("visitor").with_id(v_id)]),
            None,
        )
        .expect("rename v");

        let single = conn
            .query_sql("SELECT visitor, count(*) AS n FROM a GROUP BY visitor ORDER BY visitor")
            .expect("single-table query on the renamed column");
        assert_eq!(
            rows_of(&single),
            vec![vec!["x", "1"], vec!["y", "1"], vec!["z", "1"]]
        );
        assert_no_field_ids(&single);

        let union = conn
            .query_sql(
                "WITH u AS (SELECT ts, visitor AS v FROM a UNION ALL SELECT ts, v FROM b) \
                 SELECT count(*) AS n, count(DISTINCT v) AS d FROM u",
            )
            .expect("union over the renamed column");
        assert_eq!(rows_of(&union), vec![vec!["5", "4"]]);
    }

    /// The search functions bind to the same column set as the scan, so a
    /// union of two tables' search results feeds an aggregate too.
    #[test]
    fn query_sql_union_of_search_results_with_differing_field_ids_counts_distinct() {
        let conn = connect("memory://").expect("connect");
        let a = conn
            .create_table("a", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create a");
        let b_schema = Arc::new(Schema::new(vec![
            Field::new("extra", DataType::Int64, true),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let b = conn
            .create_table("b", Arc::clone(&b_schema), IndexSpec::new().fts("title"))
            .expect("create b");
        a.append(&build_title_batch(&["red fox", "lazy dog"]), None)
            .expect("append a");
        b.append(
            &RecordBatch::try_new(
                b_schema,
                vec![
                    Arc::new(Int64Array::from(vec![Some(1), None])),
                    Arc::new(LargeStringArray::from(vec!["red fox", "grey fox"])),
                ],
            )
            .expect("b batch"),
            None,
        )
        .expect("append b");
        let title_id = |table: &str| {
            conn.schema(table)
                .expect("schema")
                .fields()
                .iter()
                .find(|f| f.name == "title")
                .expect("title")
                .id
        };
        assert_ne!(title_id("a"), title_id("b"), "fixture needs differing ids");

        let batches = conn
            .query_sql(
                "WITH u AS (SELECT _id, title AS t FROM bm25_search('a', 'title', 'fox', 10) \
                 UNION ALL SELECT _id, title FROM bm25_search('b', 'title', 'fox', 10)) \
                 SELECT count(*) AS n, count(DISTINCT t) AS d FROM u",
            )
            .expect("union of search results feeding count(DISTINCT)");
        assert_eq!(rows_of(&batches), vec![vec!["3", "2"]]);
        assert_no_field_ids(&batches);
    }

    #[test]
    fn query_sql_bm25_search_tvf_resolves_table() {
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(
            &build_title_batch(&["the quick brown fox", "a lazy dog"]),
            None,
        )
        .expect("append");

        // Leading table-name argument selects the catalog table.
        let rows: usize = conn
            .query_sql("SELECT _id, score FROM bm25_search('docs', 'title', 'fox', 10)")
            .expect("bm25_search tvf")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 1, "one doc matches 'fox'");

        // An unknown table in the TVF is a clean planning error.
        assert!(
            conn.query_sql("SELECT _id FROM bm25_search('nope', 'title', 'fox', 10)")
                .is_err()
        );
    }

    /// The catalog form names its table first, and returns what the
    /// table's own `bm25_search_fields` returns.
    #[test]
    fn query_sql_bm25_search_fields_tvf_resolves_table() {
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let docs = conn
            .create_table(
                "docs",
                schema.clone(),
                IndexSpec::new().fts("title").fts("body"),
            )
            .expect("create docs");
        let batch = |titles: &[&str], bodies: &[&str]| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(LargeStringArray::from(bodies.to_vec())),
                ],
            )
            .expect("batch")
        };
        docs.append(
            &batch(
                &["the quick brown fox", "a lazy dog", "fox news"],
                &[
                    "jumps over the dog",
                    "sleeps all day",
                    "the fox and the hound",
                ],
            ),
            None,
        )
        .expect("append");
        docs.append(&batch(&["dog days"], &["a fox at dusk"]), None)
            .expect("append");

        let clauses = [
            FieldClause::new("fox", ["title", "body"]),
            FieldClause::new("dog", ["title", "body"]),
        ];
        let opts = Bm25FieldsOptions::new().with_weight("title", 2.0);
        let want = rows_of(
            &docs
                .bm25_search_fields(&clauses, 10, &opts, None)
                .expect("table api"),
        );
        let got = rows_of(
            &conn
                .query_sql(
                    r#"SELECT _id, score FROM bm25_search_fields('docs', '[{"query": "fox", "fields": ["title", "body"]}, {"query": "dog", "fields": ["title", "body"]}]', 10, 'or', '{"title": 2.0}') ORDER BY score DESC, _id ASC"#,
                )
                .expect("bm25_search_fields tvf"),
        );
        assert_eq!(got, want);
        assert_eq!(got.len(), 4, "every row matches fox or dog somewhere");

        // A table with no full-text column named, or none at all, is a
        // clean planning error.
        assert!(
            conn.query_sql(
                r#"SELECT _id FROM bm25_search_fields('nope', '[{"query": "fox", "fields": ["title"]}]', 10)"#
            )
            .is_err()
        );
    }

    #[test]
    fn query_sql_search_tvf_over_storage_does_not_panic() {
        // Regression: a search TVF takes the table-free runtime fallback (it
        // names its table in an argument, not a `FROM` relation). Over a
        // storage backend it fans out object-store reads that need a
        // multi-thread runtime; this panicked before the fix. `memory://`
        // has no such reads, so the bug only showed on localfs.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(
            &build_title_batch(&["the quick brown fox", "a lazy dog"]),
            None,
        )
        .expect("append");

        let rows: usize = conn
            .query_sql("SELECT _id, score FROM bm25_search('docs', 'title', 'fox', 10)")
            .expect("bm25_search tvf over storage")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 1, "one doc matches 'fox'");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn connection_drops_cleanly_inside_async_runtime() {
        // The sync API supports being called from inside the caller's
        // runtime (the bridge uses `block_in_place`), and `query_sql` builds
        // the connection runtime eagerly. Dropping the last `Connection`
        // here must not trip tokio's drop-runtime-in-async-context panic.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        // Table-free TVF → builds the connection runtime on this thread.
        conn.query_sql("SELECT _id FROM bm25_search('docs', 'title', 'fox', 10)")
            .expect("query");

        drop(docs);
        drop(conn); // must not panic
    }

    #[test]
    fn query_sql_match_tvfs_resolve_table() {
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(
            &build_title_batch(&["the quick brown fox", "a lazy dog", "quick thinking"]),
            None,
        )
        .expect("append");

        // Unranked token match: rows containing the token, any order.
        let rows: usize = conn
            .query_sql("SELECT _id FROM token_match('docs', 'title', 'quick')")
            .expect("token_match tvf")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 2, "two docs contain 'quick'");

        // Set algebra over index-bounded candidate sets.
        let rows: usize = conn
            .query_sql(
                "SELECT _id FROM token_match('docs', 'title', 'quick') \
                 EXCEPT \
                 SELECT _id FROM token_match('docs', 'title', 'fox')",
            )
            .expect("EXCEPT over token_match")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 1, "'quick thinking' has quick but not fox");

        // Exact raw-string match.
        let rows: usize = conn
            .query_sql("SELECT _id FROM exact_match('docs', 'title', 'a lazy dog')")
            .expect("exact_match tvf")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 1, "one doc equals the raw string exactly");
    }

    /// Embedding dimension of the [`conn_with_vector_table`] fixture.
    const VEC_DIM: usize = 16;
    /// Titles of the [`conn_with_vector_table`] fixture, one row each.
    const VEC_TITLES: [&str; 4] = ["rust async", "python data", "rust systems", "go rust"];

    /// A `memory://` connection holding table `vecs`: one row per
    /// [`VEC_TITLES`] entry, row `i` one-hot at dim `i` (so a one-hot query
    /// at dim 0 is the exact nearest neighbour of row 0), with a full-text
    /// index on `title` and an L2 vector index on `emb`.
    fn conn_with_vector_table() -> Connection {
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(Arc::clone(&item), VEC_DIM as i32),
                false,
            ),
        ]));
        let mut flat = Vec::<f32>::with_capacity(VEC_TITLES.len() * VEC_DIM);
        for i in 0..VEC_TITLES.len() {
            for d in 0..VEC_DIM {
                flat.push(if d == i { 1.0 } else { 0.0 });
            }
        }
        let list = FixedSizeListArray::new(
            item,
            VEC_DIM as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(LargeStringArray::from(VEC_TITLES.to_vec())),
                Arc::new(list),
            ],
        )
        .expect("vector batch");

        let conn = connect("memory://").expect("connect");
        conn.create_table(
            "vecs",
            schema,
            IndexSpec::new()
                .fts("title")
                .vector("emb", VEC_DIM, Metric::L2Sq),
        )
        .expect("create table")
        .append(&batch, None)
        .expect("append");
        conn
    }

    /// The [`VEC_DIM`]-wide one-hot vector at `dim`, as the comma-separated
    /// literal the vector TVFs take.
    fn one_hot_csv(dim: usize) -> String {
        (0..VEC_DIM)
            .map(|d| if d == dim { "1" } else { "0" })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Two calls of one search table function in a statement are two
    /// searches. DataFusion names every table-function scan after the
    /// function alone and compares scans without their provider, where
    /// the arguments live, so the optimizer used to merge calls that
    /// differed only in arguments: each pair below answered the first
    /// call's count in both columns — across tables as well as terms,
    /// and for every search function.
    #[test]
    fn search_tvf_calls_differing_in_arguments_stay_distinct() {
        let conn = conn_with_vector_table();
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs")
            .append(&build_title_batch(&["rust", "zig"]), None)
            .expect("append");
        let v = one_hot_csv(0);
        // (what, first call, second call, first count, second count)
        let cases: Vec<(&str, String, String, i64, i64)> = vec![
            (
                "token_match, different terms",
                "token_match('vecs', 'title', 'rust')".into(),
                "token_match('vecs', 'title', 'python')".into(),
                3,
                1,
            ),
            (
                "token_match, different tables",
                "token_match('vecs', 'title', 'rust')".into(),
                "token_match('docs', 'title', 'rust')".into(),
                3,
                1,
            ),
            (
                "exact_match",
                "exact_match('vecs', 'title', 'rust async')".into(),
                "exact_match('vecs', 'title', 'no such title')".into(),
                1,
                0,
            ),
            (
                "bm25_search, different terms",
                "bm25_search('vecs', 'title', 'rust', 10)".into(),
                "bm25_search('vecs', 'title', 'python', 10)".into(),
                3,
                1,
            ),
            (
                "bm25_search, different k",
                "bm25_search('vecs', 'title', 'rust', 1)".into(),
                "bm25_search('vecs', 'title', 'rust', 10)".into(),
                1,
                3,
            ),
            (
                "bm25_search_prefix",
                "bm25_search_prefix('vecs', 'title', 'rus', 10)".into(),
                "bm25_search_prefix('vecs', 'title', 'pyt', 10)".into(),
                3,
                1,
            ),
            (
                "vector_search, different k",
                format!("vector_search('vecs', 'emb', '{v}', 1)"),
                format!("vector_search('vecs', 'emb', '{v}', 3)"),
                1,
                3,
            ),
            (
                "hybrid_search, different k",
                format!("hybrid_search('vecs', 'title', 'rust', 'emb', '{v}', 1)"),
                format!("hybrid_search('vecs', 'title', 'rust', 'emb', '{v}', 3)"),
                1,
                3,
            ),
        ];
        for (what, first, second, want_first, want_second) in cases {
            let batches = conn
                .query_sql(&format!(
                    "SELECT (SELECT count(*) FROM {first}) AS a, \
                            (SELECT count(*) FROM {second}) AS b"
                ))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let count = |i: usize| {
                batches[0]
                    .column(i)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("count(*) is Int64")
                    .value(0)
            };
            assert_eq!(
                (count(0), count(1)),
                (want_first, want_second),
                "{what}: each call answers its own count"
            );
        }
    }

    /// A catalog search call with the wrong number of arguments is refused
    /// in the form it was written, the leading table counted, with the
    /// table's indexed columns of the kind the function takes named. Left to
    /// the single-table function, a `hybrid_search` that left out its vector
    /// column was told "expects 5 arguments (text_col, ...), got 4", which
    /// reads as if the table were the mistake and names nothing to fix it
    /// with.
    #[test]
    fn a_catalog_search_with_the_wrong_count_names_the_table_form_and_its_columns() {
        let conn = conn_with_vector_table();
        let v = one_hot_csv(0);
        let cases = [
            (
                format!("SELECT * FROM hybrid_search('vecs', 'title', 'rust', '{v}', 3)"),
                "hybrid_search expects 6 arguments (table, text_col, q_text, vec_col, q_vec, k), got 5",
                "table \"vecs\" has full-text columns: title; vector columns: emb",
            ),
            (
                "SELECT * FROM vector_search('vecs', 'emb', 3)".to_string(),
                "vector_search expects 4 arguments (table, column, query_vector, k), got 3",
                "table \"vecs\" has vector columns: emb",
            ),
            (
                "SELECT * FROM bm25_search('vecs', 'title')".to_string(),
                "bm25_search expects 4 or 5 arguments (table, column, query, k[, mode]), got 2",
                "table \"vecs\" has full-text columns: title",
            ),
            (
                "SELECT * FROM bm25_search_fields('vecs')".to_string(),
                "bm25_search_fields expects 3 to 5 arguments (table, clauses, k[, mode[, weights]]), got 1",
                "table \"vecs\" has full-text columns: title",
            ),
            (
                "SELECT * FROM bm25_search_prefix('vecs', 'title', 'rus')".to_string(),
                "bm25_search_prefix expects 4 arguments (table, column, prefix, k), got 3",
                "table \"vecs\" has full-text columns: title",
            ),
            (
                "SELECT * FROM token_match('vecs', 'title')".to_string(),
                "token_match expects 3 or 4 arguments (table, column, query[, mode]), got 2",
                "table \"vecs\" has full-text columns: title",
            ),
            (
                "SELECT * FROM exact_match('vecs', 'title', 'rust', 'extra')".to_string(),
                "exact_match expects 3 arguments (table, column, value), got 4",
                "table \"vecs\" has full-text columns: title",
            ),
        ];
        for (sql, want_count, want_columns) in cases {
            let msg = conn
                .query_sql(&sql)
                .expect_err("a wrong argument count must be refused")
                .to_string();
            assert!(msg.contains(want_count), "{sql}: got {msg}");
            assert!(
                msg.ends_with(want_columns),
                "{sql}: the refusal names only the indexed columns the function takes, got {msg}"
            );
        }
    }

    /// A table without the kind of index a function takes is told so: a
    /// `vector_search` with the wrong count on a table holding only a
    /// full-text index is refused with "vector columns: none", not with the
    /// full-text column it could not have meant.
    #[test]
    fn a_wrong_count_on_a_table_without_the_index_names_none() {
        let conn = connect("memory://").expect("connect");
        conn.create_table("notes", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create notes")
            .append(&build_title_batch(&["rust async"]), None)
            .expect("append notes");
        let cases = [
            (
                "SELECT * FROM vector_search('notes', 'title', 3)",
                "table \"notes\" has vector columns: none",
            ),
            (
                "SELECT * FROM bm25_search('notes', 'title')",
                "table \"notes\" has full-text columns: title",
            ),
        ];
        for (sql, want) in cases {
            let msg = conn
                .query_sql(sql)
                .expect_err("a wrong argument count must be refused")
                .to_string();
            assert!(msg.ends_with(want), "{sql}: got {msg}");
        }
    }

    /// The single-table form, the search functions a table reader's own SQL
    /// registers, keeps its column-first refusal word for word: no table
    /// counted and no column list.
    #[test]
    fn a_single_table_search_with_the_wrong_count_keeps_its_message() {
        let conn = conn_with_vector_table();
        let reader = conn
            .open_table_handle("vecs")
            .expect("handle")
            .reader()
            .expect("reader");
        let v = one_hot_csv(0);
        let cases = [
            (
                format!("SELECT * FROM hybrid_search('title', 'rust', '{v}', 3)"),
                "hybrid_search expects 5 arguments (text_col, q_text, vec_col, q_vec, k), got 4",
            ),
            (
                "SELECT * FROM vector_search('emb', 3)".to_string(),
                "vector_search expects 3 arguments (column, query_vector, k), got 2",
            ),
            (
                "SELECT * FROM bm25_search('title')".to_string(),
                "bm25_search expects 3 or 4 arguments (column, query, k[, mode]), got 1",
            ),
            (
                "SELECT * FROM exact_match('title')".to_string(),
                "exact_match expects 2 arguments (column, value), got 1",
            ),
        ];
        for (sql, want) in cases {
            let msg = reader
                .query_sql(&sql)
                .expect_err("a wrong argument count must be refused")
                .to_string();
            assert!(msg.contains(want), "{sql}: got {msg}");
            assert!(
                !msg.contains("columns:"),
                "{sql}: the single-table refusal names no columns, got {msg}"
            );
        }
    }

    /// The remaining catalog-level search TVFs — `bm25_search_prefix`,
    /// `vector_search`, and `hybrid_search` — resolve their leading
    /// table-name argument and forward the rest to the table's search
    /// kernels. Exercises each `*CatalogFunc::call` over a table that
    /// carries both an FTS index and a vector index.
    #[test]
    fn query_sql_prefix_vector_and_hybrid_tvfs_resolve_table() {
        /// Top-k requested by the vector / hybrid queries.
        const TOP_K: usize = 4;

        let conn = conn_with_vector_table();
        let one_hot_0 = one_hot_csv(0);

        // bm25_search_prefix: 'rus' expands to 'rust'.
        let prefix_rows: usize = conn
            .query_sql(&format!(
                "SELECT _id FROM bm25_search_prefix('vecs', 'title', 'rus', {TOP_K})"
            ))
            .expect("bm25_search_prefix tvf")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert!(prefix_rows >= 1, "'rus' prefix should match 'rust' docs");

        // vector_search over the catalog table.
        let vec_rows: usize = conn
            .query_sql(&format!(
                "SELECT _id FROM vector_search('vecs', 'emb', '{one_hot_0}', {TOP_K})"
            ))
            .expect("vector_search tvf")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert!(vec_rows >= 1, "vector_search should return neighbours");

        // hybrid_search fuses the FTS + vector retrievers.
        let hybrid_rows: usize = conn
            .query_sql(&format!(
                "SELECT _id FROM hybrid_search('vecs', 'title', 'rust', 'emb', '{one_hot_0}', {TOP_K})"
            ))
            .expect("hybrid_search tvf")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert!(
            hybrid_rows >= 1,
            "hybrid_search should fuse and return hits"
        );
    }

    /// A connection with a cache directory and no budget gives each table's
    /// disk cache [`DEFAULT_CACHE_DISK_SHARE_PERCENT`] of the disk holding
    /// the directory; a budget the connection sets is used as given.
    #[test]
    fn a_cache_with_no_budget_takes_its_share_of_the_disk() {
        const EXPLICIT_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
        let budget_of = |options: ConnectOptions| {
            let root = tempfile::tempdir().expect("tempdir");
            let conn = connect_with(root.path().to_str().expect("utf8"), options).expect("connect");
            conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
                .expect("create");
            let table = conn.open_table_handle("docs").expect("open");
            let cache = table.options().disk_cache.clone().expect("disk cache");
            cache.disk_budget_bytes()
        };

        let cache = tempfile::tempdir().expect("cache tempdir");
        let (_, disk_bytes) = disk_space(cache.path()).expect("cache disk size");
        assert_eq!(
            budget_of(ConnectOptions::new().with_cache_dir(cache.path())),
            disk_bytes / 100 * DEFAULT_CACHE_DISK_SHARE_PERCENT
        );

        let cache = tempfile::tempdir().expect("cache tempdir");
        assert_eq!(
            budget_of(
                ConnectOptions::new()
                    .with_cache_dir(cache.path())
                    .with_cache_budget_bytes(EXPLICIT_BUDGET_BYTES)
            ),
            EXPLICIT_BUDGET_BYTES
        );
    }

    #[test]
    fn localfs_with_disk_cache() {
        let root = tempfile::tempdir().expect("tempdir");
        let cache = tempfile::tempdir().expect("cache tempdir");
        let opts = ConnectOptions::new()
            .with_cache_dir(cache.path())
            .with_cold_fetch_mode(ColdFetchMode::HybridWithPrefetch)
            .with_cache_budget_bytes(64 * 1024 * 1024);
        let conn = connect_with(root.path().to_str().expect("utf8"), opts).expect("connect");
        let table = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        table
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        let hits = table
            .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
            .expect("search");
        assert_eq!(n_rows(&hits), 1);
        // The disk cache got a per-table subdirectory.
        assert!(cache.path().join("docs").exists());
    }

    #[test]
    fn connect_with_default_options_yields_empty_memory_catalog() {
        let db = connect_with("memory://", ConnectOptions::new()).expect("connect_with");
        assert!(db.list_tables().expect("list").is_empty());
    }

    #[test]
    fn connection_read_consistency_flows_to_table_handles() {
        let dir = std::env::temp_dir().join(format!("infino-consistency-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let uri = format!("file://{}", dir.display());

        // Default connection → BoundedStaleness(1s), applied to both a created
        // handle and a freshly opened one.
        let db = connect_with(&uri, ConnectOptions::new()).expect("connect default");
        let created = db
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        assert_eq!(
            created.local_handle().options().read_consistency,
            Consistency::BoundedStaleness(Duration::from_secs(1)),
            "an unset connection defaults to BoundedStaleness(1s)"
        );
        assert_eq!(
            db.open_table("docs")
                .expect("open")
                .local_handle()
                .options()
                .read_consistency,
            Consistency::BoundedStaleness(Duration::from_secs(1)),
            "open_table applies the same policy as create_table"
        );

        // An explicit policy on the connection flows through unchanged.
        let dir2 = std::env::temp_dir().join(format!(
            "infino-consistency-strong-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir2).expect("mkdir");
        let uri2 = format!("file://{}", dir2.display());
        let strong = connect_with(
            &uri2,
            ConnectOptions::new().with_read_consistency(Consistency::Strong),
        )
        .expect("connect strong");
        let created = strong
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        assert_eq!(
            created.local_handle().options().read_consistency,
            Consistency::Strong,
            "with_read_consistency(Strong) reaches the table handle"
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn a_lazy_manifest_connection_opens_tables_lazily_and_reads_them_whole() {
        // A lazy connection loads no manifest part at open, and its reads
        // still see every row: the parts load when a read needs them.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let writer = connect(&uri).expect("connect writer");
        let table = writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        for titles in [&["fox", "hen"][..], &["fox"], &["owl"]] {
            table
                .append(&build_title_batch(titles), None)
                .expect("append");
        }
        assert_eq!(
            table.local_handle().options().eager_load_threshold_parts,
            u32::MAX,
            "a default connection loads every part at open"
        );

        let lazy = connect_with(&uri, ConnectOptions::new().with_lazy_manifest(true))
            .expect("connect lazy");
        let opened = lazy.open_table("docs").expect("open");
        let handle = opened.local_handle();
        assert_eq!(handle.options().eager_load_threshold_parts, 0);
        assert!(
            handle
                .reader()
                .expect("reader")
                .manifest()
                .resident_superfiles()
                .is_none(),
            "no part is loaded at open"
        );
        assert_eq!(
            n_rows(
                &opened
                    .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
                    .expect("search")
            ),
            2,
            "search sees every matching row"
        );
        assert_eq!(
            n_rows(&lazy.query_sql("SELECT * FROM docs").expect("scan")),
            4,
            "a scan sees every row"
        );
        let counted = lazy
            .query_sql("SELECT COUNT(*) AS n FROM docs")
            .expect("count");
        let n = counted[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("an Int64 count")
            .value(0);
        assert_eq!(n, 4, "count(*) sees every row");

        let created = lazy
            .create_table("more", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create on the lazy connection");
        assert_eq!(
            created.local_handle().options().eager_load_threshold_parts,
            0,
            "create_table applies the same loading as open_table"
        );
    }

    #[test]
    fn bounded_staleness_default_is_stale_within_window_then_converges() {
        // The default connection is BoundedStaleness(1s): a peer connection's
        // commit is not visible within the staleness window, and becomes visible
        // once it elapses. (Strong would show it immediately; that path is
        // covered by `storage_memoized_handle_sees_another_connections_commit`.)
        let dir = std::env::temp_dir().join(format!("infino-bs-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let uri = format!("file://{}", dir.display());

        let writer = connect(&uri).expect("connect writer");
        writer
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create")
            .append(&build_title_batch(&["fox"]), None)
            .expect("append v1");

        // A separate default (BoundedStaleness) connection. Its first read sees
        // the first commit and stamps the per-window pointer check.
        let reader = connect(&uri).expect("connect reader");
        let hits = |r: &Connection| {
            n_rows(
                &r.open_table("docs")
                    .expect("open")
                    .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
                    .expect("search"),
            )
        };
        assert_eq!(hits(&reader), 1, "reader sees the first commit");

        // The writer commits a second matching doc.
        writer
            .open_table("docs")
            .expect("open")
            .append(&build_title_batch(&["fox"]), None)
            .expect("append v2");

        // Within the 1s window the reader still serves its pinned snapshot.
        assert_eq!(
            hits(&reader),
            1,
            "within the bounded-staleness window the peer's commit is not yet visible"
        );

        // After the window elapses, the next read re-probes and converges.
        thread::sleep(Duration::from_millis(1_100));
        assert_eq!(
            hits(&reader),
            2,
            "after the 1s window the reader picks up the peer's commit"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn connect_does_not_probe_by_default() {
        // Default (validate off): a bogus bucket builds a provider but the
        // backend is never touched, so connect succeeds without network.
        connect("s3://no-such-bucket-xyzzy/prefix").expect("offline connect by default");
    }

    #[test]
    fn connect_gcs_uri_builds_offline() {
        // Provider construction must not dial GCS — connect is offline until
        // the first table op, exactly like the S3 case.
        connect("gs://no-such-bucket-xyzzy/prefix").expect("offline gcs connect by default");
    }

    #[test]
    fn connection_clone_shares_one_catalog() {
        let conn = connect("memory://").expect("connect");
        let clone = conn.clone();
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create on original");
        // The clone shares the same Arc<ConnectionInner>, so the table
        // is visible through it.
        assert_eq!(clone.list_tables().expect("list"), vec!["docs".to_string()]);
    }

    #[test]
    fn query_sql_table_free_select_uses_shared_bridge() {
        // A query naming no catalog relation falls through to the shared
        // sync->async bridge (the `handles.first()` None arm).
        let conn = connect("memory://").expect("connect");
        let batches = conn
            .query_sql("SELECT 1 AS one")
            .expect("table-free select");
        assert_eq!(n_rows(&batches), 1);
    }

    #[test]
    fn query_sql_invalid_sql_is_query_error() {
        let conn = connect("memory://").expect("connect");
        let err = conn.query_sql("NOT VALID SQL @@@");
        assert!(matches!(err, Err(InfinoError::Query(_))), "got {err:?}");
    }

    /// A connection with one populated table, `docs` (`_id`, `title`). Writes in the gate tests
    /// target a real table so the refusal comes from the gate, not from name resolution.
    fn conn_with_docs() -> Connection {
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new())
            .expect("create docs");
        docs.append(&build_title_batch(&["one row"]), None)
            .expect("append docs");
        conn
    }

    /// `docs` is still the only table and still has its one row: the refused writes changed nothing.
    fn assert_docs_intact(conn: &Connection) {
        assert_eq!(conn.list_tables().expect("list"), vec!["docs".to_owned()]);
        let rows = conn
            .query_sql("SELECT title FROM docs")
            .expect("docs intact");
        assert_eq!(n_rows(&rows), 1);
    }

    /// `sql` was refused by the read-only gate itself, not by a later planning or execution error.
    fn assert_refused_as_write(conn: &Connection, sql: &str) {
        let err = conn.query_sql(sql);
        assert!(
            matches!(&err, Err(InfinoError::Query(msg)) if msg.contains("read-only")),
            "expected read-only refusal for {sql:?}, got {err:?}",
        );
    }

    #[test]
    fn query_sql_refuses_every_plannable_write() {
        // Every write the planner can plan, against a live table.
        //  - DDL, DML, COPY and session statements each plan to a side-effecting node.
        //  - `SELECT INTO` plans to CREATE TABLE; a comment or an EXPLAIN in front of an INSERT
        //    leaves the same DML node underneath.
        //  - all are refused before they run: by the statement check, or for `SELECT INTO`,
        //    which reads like a query, by the plan check after planning.
        // Afterwards the catalog and the table are exactly as created.
        let conn = conn_with_docs();
        for sql in [
            "CREATE TABLE evil (x int)",
            "CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION 'x'",
            "CREATE VIEW v AS SELECT title FROM docs",
            "DROP TABLE docs",
            "SELECT * INTO newt FROM docs",
            "COPY docs TO 'x.csv'",
            "INSERT INTO docs VALUES (1, 'x')",
            "UPDATE docs SET title = 'x'",
            "DELETE FROM docs",
            "SET datafusion.execution.batch_size = 1",
            "RESET datafusion.execution.batch_size",
            "START TRANSACTION",
            "/* c */ INSERT INTO docs VALUES (1, 'x')",
            "INSERT/**/INTO docs VALUES (1, 'x')",
            "-- c\nINSERT INTO docs VALUES (1, 'x')",
            "EXPLAIN INSERT INTO docs VALUES (1, 'x')",
            "EXPLAIN SELECT * INTO newt FROM docs",
        ] {
            assert_refused_as_write(&conn, sql);
        }
        assert_docs_intact(&conn);
        assert!(
            conn.query_sql("SELECT * FROM evil").is_err(),
            "CREATE TABLE must not have run"
        );
        assert!(
            conn.query_sql("SELECT * FROM newt").is_err(),
            "SELECT INTO must not have run"
        );
    }

    /// A filter that fails on the table's own values is the caller's mistake.
    /// The filter runs in the `FilterExec` above the scan, so the failure is
    /// Arrow's cast error itself; the message check pins that, so a DataFusion
    /// upgrade that rewords it fails here instead of the error silently turning
    /// into an engine fault.
    #[test]
    fn query_sql_reports_a_filter_that_fails_on_the_data_as_the_callers() {
        let conn = conn_with_docs();
        let err = conn.query_sql("SELECT title FROM docs WHERE CAST(title AS BIGINT) = 1");
        assert!(
            matches!(&err, Err(InfinoError::Query(msg)) if msg.contains("Cannot cast string")),
            "got {err:?}"
        );
        // A regex the caller wrote that does not parse: DataFusion returns the
        // regex crate's error, and it is still the caller's.
        let err = conn.query_sql("SELECT title FROM docs WHERE title ~ '('");
        assert!(matches!(err, Err(InfinoError::Query(_))), "got {err:?}");
    }

    /// A valid read the engine does not implement is neither the caller's
    /// mistake nor an engine fault: `Unsupported`, so a client can tell "rewrite
    /// this" from "this query is wrong". A write is never this: it is refused as
    /// one before planning, whether or not DataFusion could plan it.
    #[test]
    fn query_sql_reports_an_unimplemented_read_as_unsupported() {
        let conn = conn_with_docs();
        for sql in [
            "SELECT title FROM docs ORDER BY title FETCH FIRST 1 ROWS WITH TIES",
            // `SHOW` forms DataFusion does not plan: reads, so unsupported, not refused.
            "SHOW SCHEMAS",
            "SHOW DATABASES",
            "SHOW VIEWS",
        ] {
            let err = conn.query_sql(sql);
            assert!(
                matches!(&err, Err(InfinoError::Unsupported(msg)) if msg.contains("not implemented")),
                "{sql:?}: got {err:?}"
            );
        }
    }

    #[test]
    fn query_sql_reports_a_function_argument_rejected_at_planning_as_the_callers() {
        // DataFusion rejects a bad function argument with an `Execution` error
        // while it plans, before anything is read: the caller's mistake.
        let conn = conn_with_docs();
        let err = conn.query_sql("SELECT arrow_cast(title, 'NotAType') FROM docs");
        assert!(matches!(err, Err(InfinoError::Query(_))), "got {err:?}");
    }

    #[test]
    fn query_sql_refuses_a_write_from_its_statement_before_planning() {
        // Writes DataFusion cannot plan, or plans only to refuse: the statement
        // check refuses each before planning, with the same answer as a
        // plannable write, so none reads as SQL a later version might run.
        let conn = conn_with_docs();
        for sql in [
            "ALTER TABLE docs ADD COLUMN y int",
            "TRUNCATE TABLE docs",
            "WITH t AS (SELECT 'x' AS title) INSERT INTO docs (title) SELECT title FROM t",
            "(INSERT INTO docs VALUES (1, 'x'))",
            "WITH t AS (INSERT INTO docs VALUES (1, 'x') RETURNING title) SELECT * FROM t",
            "EXPLAIN WITH t AS (SELECT 'x' AS title) INSERT INTO docs (title) SELECT title FROM t",
        ] {
            assert_refused_as_write(&conn, sql);
        }
        assert_docs_intact(&conn);
    }

    #[test]
    fn query_sql_runs_exactly_one_statement() {
        // A second statement, or none, is the caller's mistake, however
        // harmless each one is; a trailing semicolon is still one statement.
        let conn = conn_with_docs();
        for sql in ["SELECT 1; DROP TABLE docs", "SELECT 1; SELECT 2", ""] {
            let err = conn.query_sql(sql);
            assert!(
                matches!(&err, Err(InfinoError::Query(msg)) if msg.contains("exactly one SQL statement")),
                "{sql:?}: got {err:?}"
            );
        }
        conn.query_sql("SELECT 1;")
            .expect("one statement with a trailing semicolon");
        assert_docs_intact(&conn);
    }

    #[test]
    fn query_sql_allows_read_only_shapes() {
        // Reads in every position the gate inspects: table and table-free reads, CTEs, set
        // operations, subqueries, EXPLAIN. None is refused.
        let conn = conn_with_docs();
        for sql in [
            "SELECT title FROM docs",
            "SELECT COUNT(*) FROM docs",
            "SELECT 1 AS one",
            "VALUES (1), (2)",
            "(SELECT 1)",
            "WITH t AS (SELECT title FROM docs) SELECT title FROM t",
            "SELECT title FROM docs UNION ALL SELECT title FROM docs",
            "SELECT 1 INTERSECT SELECT 1",
            "SELECT 1 EXCEPT SELECT 2",
            "SELECT (SELECT COUNT(*) FROM docs) AS scalar",
            "SELECT * FROM (SELECT title FROM docs) AS sub",
            "EXPLAIN SELECT title FROM docs",
            "WITH ranked AS (SELECT title, ROW_NUMBER() OVER (ORDER BY title) AS rn, COUNT(*) OVER () AS total FROM docs), top AS (SELECT title, rn FROM ranked WHERE rn <= 10 OR total < 100) SELECT title FROM top WHERE rn > 0 AND title <> '' ORDER BY rn",
            "SELECT title, SUM(CHAR_LENGTH(title)) OVER (ORDER BY title ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS w FROM docs ORDER BY title LIMIT 5",
            "DESCRIBE docs",
            // Parsed as sqlparser's own `EXPLAIN`, not DataFusion's.
            "DESCRIBE SELECT title FROM docs",
            "EXPLAIN ANALYZE SELECT title FROM docs",
        ] {
            conn.query_sql(sql)
                .unwrap_or_else(|e| panic!("{sql:?} should be allowed: {e}"));
        }
        // `SHOW` reads too, and `information_schema` is enabled, so they plan
        // and run rather than erroring.
        for sql in [
            "SHOW TABLES",
            "SHOW COLUMNS FROM docs",
            "SHOW CREATE TABLE docs",
            "SHOW FUNCTIONS",
            "SHOW datafusion.execution.batch_size",
        ] {
            conn.query_sql(sql)
                .unwrap_or_else(|e| panic!("{sql:?} should be allowed: {e}"));
        }
    }

    /// `information_schema` reflects the catalog's tables and their columns:
    /// the engine registers every catalog table for a query that reads it, so
    /// `SHOW TABLES`, `SHOW COLUMNS` and `information_schema.columns` describe
    /// the real schema rather than coming back empty.
    #[test]
    fn query_sql_information_schema_describes_the_catalog() {
        let conn = connect("memory://").expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        conn.create_table("notes", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create notes");

        // Both user tables are listed, even though neither is a `FROM`
        // relation of the introspection query.
        let listed: usize = conn
            .query_sql(
                "SELECT table_name FROM information_schema.tables \
                 WHERE table_name IN ('docs', 'notes')",
            )
            .expect("information_schema.tables")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(listed, 2, "both catalog tables are listed");

        // `docs` exposes its SQL-visible columns: the auto `_id` and `title`.
        let columns: usize = conn
            .query_sql(
                "SELECT column_name FROM information_schema.columns \
                 WHERE table_name = 'docs'",
            )
            .expect("information_schema.columns")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(columns, 2, "docs has _id and title");

        // `SHOW COLUMNS` rewrites to the same view and sees the same columns.
        let shown: usize = conn
            .query_sql("SHOW COLUMNS FROM docs")
            .expect("SHOW COLUMNS")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(shown, 2, "SHOW COLUMNS lists _id and title");

        // The column the query actually names is visible by value.
        let named: usize = conn
            .query_sql(
                "SELECT 1 FROM information_schema.columns \
                 WHERE table_name = 'docs' AND column_name = 'title'",
            )
            .expect("named column")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(named, 1, "the title column is reflected");

        // A table created after a run is listed by the next: the statement is
        // planned afresh, not from a kept plan.
        conn.create_table("later", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create later");
        let relisted: usize = conn
            .query_sql(
                "SELECT table_name FROM information_schema.tables \
                 WHERE table_name IN ('docs', 'notes', 'later')",
            )
            .expect("information_schema.tables again")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(relisted, 3, "the table created since is listed");
    }

    /// A query that reads `information_schema` describes every
    /// table from its schema document and opens none: no handle is left
    /// behind and no table claims a cache directory. A table the statement
    /// also reads by name is opened, and its rows come back.
    #[test]
    fn query_sql_information_schema_opens_no_table() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = format!("file://{}", dir.path().join("data").display());
        {
            let writer = connect(&uri).expect("connect");
            for name in ["docs", "notes"] {
                let table = writer
                    .create_table(name, schema_id_title(), IndexSpec::new().fts("title"))
                    .expect("create_table");
                // Two commits, so the manifest has parts to not read.
                table
                    .append(&build_title_batch(&["the quick brown fox"]), None)
                    .expect("append");
                table
                    .append(&build_title_batch(&["jumps over the lazy dog"]), None)
                    .expect("append");
            }
            let patch =
                SchemaPatch::new(vec![FieldPatch::named("views").with_type(DataType::Int64)]);
            writer
                .apply_schema("docs", &patch, None)
                .expect("apply_schema");
        }

        let cache_dir = dir.path().join("cache");
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let conn = connect_with(
            &uri,
            ConnectOptions::new()
                .with_cache_dir(&cache_dir)
                .with_storage_wrapper(move |inner| wrapping.wrap(inner)),
        )
        .expect("connect");
        let (built, catalog_reads) = (stores.built(), stores.reads_of(CATALOG_PATH));
        let metered = conn.usage_snapshot();
        let columns = rows_of(
            &conn
                .query_sql(
                    "SELECT table_name, column_name FROM information_schema.columns \
                     ORDER BY table_name, column_name",
                )
                .expect("information_schema.columns"),
        );
        assert_eq!(
            stores.reads_of(CATALOG_PATH) - catalog_reads,
            1,
            "the statement reads the catalog once, not once per table"
        );
        assert_eq!(
            stores.built(),
            built,
            "describes build no storage per table"
        );
        // The catalog, then each table's pointer and list.
        let described_reads = 1 + 2 * 2;
        assert!(
            conn.usage_snapshot().since(&metered).get_count >= described_reads,
            "describe reads are metered on the connection"
        );
        assert!(
            columns.contains(&vec!["docs".to_string(), "views".to_string()]),
            "the committed schema change is described, got {columns:?}"
        );
        assert!(
            columns.contains(&vec!["notes".to_string(), "title".to_string()]),
            "every table is described, got {columns:?}"
        );
        let CatalogStore::Storage { handles, .. } = &conn.inner.store else {
            panic!("a file catalog is a storage catalog");
        };
        assert!(handles.is_empty(), "describing the catalog opens no table");
        assert!(
            !cache_dir.join("docs").exists() && !cache_dir.join("notes").exists(),
            "describing the catalog claims no cache directory"
        );

        // A table the statement names is read, not just described.
        let rows: usize = conn
            .query_sql(
                "SELECT title FROM docs WHERE 'title' IN \
                 (SELECT column_name FROM information_schema.columns WHERE table_name = 'notes')",
            )
            .expect("a named table alongside the views")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 2, "docs' rows come back");
    }

    /// `information_schema` describes the catalog's tables several at a time;
    /// a catalog with more tables than describes in flight still lists every
    /// one of them.
    #[test]
    fn query_sql_information_schema_lists_more_tables_than_workers() {
        let conn = connect("memory://").expect("connect");
        let count = TABLE_READ_CONCURRENCY * 2 + 3;
        for i in 0..count {
            conn.create_table(
                &format!("open_check_{i}"),
                schema_id_title(),
                IndexSpec::new().fts("title"),
            )
            .expect("create table");
        }
        let listed: usize = conn
            .query_sql(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'open_check_%'",
            )
            .expect("information_schema.tables")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(listed, count, "every catalog table is listed");
    }

    /// A mixed-case table is registered under the name an unquoted reference
    /// folds to, so its unquoted name shows it and, beside
    /// `information_schema`, reads it; its quoted name reads it too. Beside a
    /// table whose name folds the same, each keeps its exact name.
    #[test]
    fn query_sql_reads_a_mixed_case_table_by_its_folded_or_quoted_name() {
        let conn = connect("memory://").expect("connect");
        conn.create_table("Docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the quick brown fox"]), None)
            .expect("append");
        let read = |sql: &str| -> Vec<Vec<String>> {
            rows_of(&conn.query_sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}")))
        };
        let count = |sql: &str| -> usize {
            conn.query_sql(sql)
                .unwrap_or_else(|e| panic!("{sql}: {e}"))
                .iter()
                .map(|b| b.num_rows())
                .sum()
        };
        let fox = vec![vec!["the quick brown fox".to_string()]];

        assert_eq!(
            count("SHOW COLUMNS FROM Docs"),
            2,
            "_id and title, unquoted"
        );
        assert_eq!(
            count("SHOW COLUMNS FROM \"Docs\""),
            2,
            "_id and title, quoted"
        );
        assert_eq!(
            read("SELECT title FROM \"Docs\""),
            fox,
            "a quoted name reads it"
        );
        // Planned again over every column under that same exact name, so a
        // misspelt column is still suggested.
        let misspelt = conn
            .query_sql("SELECT titles FROM \"Docs\"")
            .expect_err("no such column");
        assert!(
            misspelt.to_string().contains("Did you mean 'title'"),
            "{misspelt}"
        );
        let unquoted = conn
            .query_sql("SELECT title FROM Docs")
            .expect_err("an unquoted name folds to `docs`, which no table has");
        assert!(unquoted.to_string().contains("not found"), "{unquoted}");

        assert_eq!(
            read("SELECT table_name FROM information_schema.tables WHERE table_name ILIKE 'docs'"),
            vec![vec!["docs".to_string()]],
            "listed under the name an unquoted reference folds to"
        );
        assert_eq!(
            count("SELECT column_name FROM information_schema.columns WHERE table_name = 'docs'"),
            2
        );
        // Named unquoted beside `information_schema`, it is opened under that
        // folded name, so its rows read.
        assert_eq!(
            read("SELECT title FROM Docs WHERE EXISTS (SELECT 1 FROM information_schema.tables)"),
            fox
        );
        assert_eq!(
            read(
                "SELECT title FROM \"Docs\" WHERE EXISTS (SELECT 1 FROM information_schema.tables)"
            ),
            fox
        );

        // Beside a table named `docs`, each keeps its exact name: the unquoted
        // name reads `docs` and the quoted one `Docs`, alone or beside
        // `information_schema`, and the views list both.
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create_table")
            .append(&build_title_batch(&["the lazy dog"]), None)
            .expect("append");
        let dog = vec![vec!["the lazy dog".to_string()]];
        assert_eq!(read("SELECT title FROM docs"), dog);
        assert_eq!(read("SELECT title FROM Docs"), dog);
        assert_eq!(read("SELECT title FROM \"Docs\""), fox);
        assert_eq!(
            read("SELECT title FROM Docs WHERE EXISTS (SELECT 1 FROM information_schema.tables)"),
            dog
        );
        assert_eq!(
            read(
                "SELECT title FROM \"Docs\" WHERE EXISTS (SELECT 1 FROM information_schema.tables)"
            ),
            fox
        );
        assert_eq!(
            read(
                "SELECT table_name FROM information_schema.tables \
                 WHERE table_schema = 'public' ORDER BY table_name"
            ),
            vec![vec!["Docs".to_string()], vec!["docs".to_string()]]
        );
        assert_eq!(count("SHOW COLUMNS FROM \"Docs\""), 2);
    }

    /// A table dropped while an `information_schema` statement describes the
    /// catalog is left out: the statement read the catalog once, so it still
    /// lists the table, but its pointer (or its list) is gone by the time its
    /// describe reads it.
    #[test]
    fn query_sql_information_schema_leaves_out_a_table_dropped_mid_describe() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("data");
        let uri = format!("file://{}", root.display());
        {
            let writer = connect(&uri).expect("connect");
            for name in ["keep", "gone", "half"] {
                writer
                    .create_table(name, schema_id_title(), IndexSpec::new().fts("title"))
                    .expect("create_table")
                    .append(&build_title_batch(&["the quick brown fox"]), None)
                    .expect("append");
            }
        }
        let location = |name: &str| {
            fs::read_dir(&root)
                .expect("read catalog root")
                .flatten()
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .find(|dir| dir.starts_with(&format!("{name}-")))
                .expect("the table's location")
        };
        let faults = Arc::new(Mutex::new(Vec::<Arc<FaultStorage>>::new()));
        let wrapping = Arc::clone(&faults);
        let conn = connect_with(
            &uri,
            ConnectOptions::new().with_storage_wrapper(move |inner| {
                let faulty = FaultStorage::wrap(inner);
                wrapping
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(Arc::clone(&faulty));
                faulty
            }),
        )
        .expect("connect");

        // Right before each describe reads the pointer: `gone` loses its
        // pointer, `half` keeps the pointer but loses the list it names.
        let dropped = Arc::new(AtomicU64::new(0));
        for storage in faults.lock().unwrap_or_else(PoisonError::into_inner).iter() {
            let (gone, half) = (location("gone"), location("half"));
            let pointer = root.join(&gone).join(POINTER_PATH);
            let fired = Arc::clone(&dropped);
            storage.before(FaultOp::Get, &format!("{gone}/{POINTER_PATH}"), move || {
                fs::remove_file(&pointer).expect("drop gone's pointer");
                fired.fetch_add(1, Ordering::SeqCst);
            });
            let (table, keep) = (root.join(&half), root.join(&half).join(POINTER_PATH));
            let fired = Arc::clone(&dropped);
            storage.before(FaultOp::Get, &format!("{half}/{POINTER_PATH}"), move || {
                remove_files_but(&table, &keep);
                fired.fetch_add(1, Ordering::SeqCst);
            });
        }

        let listed = rows_of(
            &conn
                .query_sql(
                    "SELECT table_name FROM information_schema.tables \
                     WHERE table_name IN ('keep', 'gone', 'half')",
                )
                .expect("a table dropped mid-describe does not fail the statement"),
        );
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            2,
            "both tables were dropped mid-describe"
        );
        assert_eq!(
            listed,
            vec![vec!["keep".to_string()]],
            "only the table still there"
        );
    }

    /// Remove every file under `dir` except `keep`.
    fn remove_files_but(dir: &Path, keep: &Path) {
        for entry in fs::read_dir(dir).expect("read dir").flatten() {
            let path = entry.path();
            if path.is_dir() {
                remove_files_but(&path, keep);
            } else if path != keep {
                fs::remove_file(&path).expect("remove file");
            }
        }
    }

    /// Rows in the first append of the ordering test: under one default
    /// DataFusion batch (8192), so the superfile is smaller than the next.
    const ORDER_FIRST_APPEND_ROWS: usize = 3_000;
    /// Rows in the second append: past one batch, so the two superfiles
    /// together carry enough rows that the planner repartitions above the sort.
    const ORDER_SECOND_APPEND_ROWS: usize = 9_000;
    /// Times the ordered query runs: the bad order depends on which output
    /// partition finishes first, so one run can come back sorted by chance.
    const ORDER_QUERY_RUNS: usize = 8;

    /// Every `_id` in `batches`' single string column, parsed back to its number.
    fn ids_from_strings(batches: &[RecordBatch]) -> Vec<u128> {
        let mut ids = Vec::new();
        for batch in batches {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("SQL strings come back as LargeUtf8");
            for i in 0..col.len() {
                ids.push(col.value(i).parse().expect("_id renders as an integer"));
            }
        }
        ids
    }

    #[test]
    fn query_sql_order_by_holds_across_superfiles() {
        // Two appends, two superfiles; the second holds the larger ids. The final
        // cast to `LargeUtf8` makes the planner split the sorted stream across
        // partitions above the sort, and collecting those partitions must not
        // undo the order. Every run must return all ids ascending.
        let conn = connect("memory://").expect("connect");
        let t = conn
            .create_table("t", schema_id_title(), IndexSpec::new())
            .expect("create t");
        for rows in [ORDER_FIRST_APPEND_ROWS, ORDER_SECOND_APPEND_ROWS] {
            let titles: Vec<String> = (0..rows).map(|i| format!("row {i}")).collect();
            let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
            t.append(&build_title_batch(&refs), None).expect("append");
        }
        let sql = "SELECT CAST(_id AS VARCHAR) AS v FROM t ORDER BY _id";

        // The plan shape, which does not depend on timing: no repartition may
        // sit between the root and the merge that produces the sorted stream.
        let explain = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
        let text = pretty_format_batches(&explain)
            .expect("format explain")
            .to_string();
        let physical = &text[text.find("physical_plan").expect("physical plan row")..];
        let merge_at = physical
            .find("SortPreservingMergeExec")
            .expect("the sorted result comes from a merge");
        assert!(
            !physical[..merge_at].contains("RepartitionExec"),
            "a repartition splits the sorted result:\n{text}"
        );

        let total = ORDER_FIRST_APPEND_ROWS + ORDER_SECOND_APPEND_ROWS;
        for run in 0..ORDER_QUERY_RUNS {
            let batches = conn.query_sql(sql).expect("ordered select");
            let ids = ids_from_strings(&batches);
            assert_eq!(ids.len(), total, "run {run}: row count");
            if let Some(at) = ids.windows(2).position(|w| w[0] >= w[1]) {
                panic!(
                    "run {run}: ids not ascending at row {}: {} then {}",
                    at + 1,
                    ids[at],
                    ids[at + 1]
                );
            }
        }
    }

    /// Rows in the small table of the partition tests: well under one partition's.
    const SMALL_TABLE_ROWS: usize = 100;
    /// Distinct titles in the partition tests' table: the groups the aggregate returns.
    const PARTITION_TEST_TITLES: usize = 10;

    #[test]
    fn partitions_for_rows_gives_each_partition_its_rows() {
        let configured = 16;
        // An empty table, or one of a partition's rows or fewer, plans on one.
        assert_eq!(partitions_for_rows(0, configured), 1);
        assert_eq!(partitions_for_rows(42, configured), 1);
        assert_eq!(partitions_for_rows(100_000, configured), 1);
        assert_eq!(partitions_for_rows(ROWS_PER_PARTITION, configured), 1);
        // One row more is a second partition.
        assert_eq!(partitions_for_rows(ROWS_PER_PARTITION + 1, configured), 2);
        assert_eq!(partitions_for_rows(1_000_000, configured), 8);
        // Never more than the session's own count.
        assert_eq!(partitions_for_rows(4_000_000, configured), configured);
        assert_eq!(partitions_for_rows(u64::MAX, configured), configured);
        // A session of one partition, or none, still plans on one.
        assert_eq!(partitions_for_rows(1_000_000, 1), 1);
        assert_eq!(partitions_for_rows(1_000_000, 0), 1);
    }

    /// The physical half of a statement's `EXPLAIN` output, where a plan's
    /// partition count shows.
    fn physical_plan(conn: &Connection, sql: &str) -> String {
        let explain = conn.query_sql(&format!("EXPLAIN {sql}")).expect("explain");
        let text = pretty_format_batches(&explain)
            .expect("format explain")
            .to_string();
        text[text.find("physical_plan").expect("physical plan row")..].to_owned()
    }

    /// The target partition count the connection's own session was built with.
    /// An `EXPLAIN` must have built that session first.
    fn connection_target_partitions(conn: &Connection) -> usize {
        conn.inner
            .sql_session_template
            .built()
            .expect("the EXPLAIN built the connection's session")
            .config()
            .target_partitions()
    }

    #[test]
    fn a_statement_over_a_small_table_plans_on_one_partition_until_it_grows() {
        let conn = connect("memory://").expect("connect");
        let t = conn
            .create_table("t", schema_id_title(), IndexSpec::new())
            .expect("create t");
        let titles: Vec<String> = (0..SMALL_TABLE_ROWS)
            .map(|i| format!("title {}", i % PARTITION_TEST_TITLES))
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        t.append(&build_title_batch(&refs), None).expect("append");

        // An ordinary aggregate, so the plan shows the session's partition count:
        // the covered-aggregate rewrite answers COUNT(*) from manifest
        // statistics on a one-partition synthetic scan, which never splits.
        let sql = "SELECT title, COUNT(DISTINCT title) AS n FROM t GROUP BY title ORDER BY title";
        let counts = |conn: &Connection| -> usize {
            conn.query_sql(sql)
                .expect("aggregate")
                .iter()
                .map(RecordBatch::num_rows)
                .sum()
        };

        // Twice: the second run plans from the statement's kept plan.
        for run in 0..2 {
            let plan = physical_plan(&conn, sql);
            assert!(
                !plan.contains("RepartitionExec"),
                "run {run}: a {SMALL_TABLE_ROWS}-row table is split across partitions:\n{plan}"
            );
            assert_eq!(
                counts(&conn),
                PARTITION_TEST_TITLES,
                "run {run}: one group per title"
            );
        }

        // Grown past a partition's rows, the same statement is split again.
        // This assertion needs a connection whose session starts with more
        // than one target partition, as on a multi-core host. On a one-core
        // host it starts with one, so there is nothing to split and only the
        // row-count assertion below applies.
        let configured = connection_target_partitions(&conn);
        let grown_rows = usize::try_from(ROWS_PER_PARTITION).expect("fits") + 1;
        let grown: Vec<String> = (0..grown_rows)
            .map(|i| format!("title {}", i % PARTITION_TEST_TITLES))
            .collect();
        let refs: Vec<&str> = grown.iter().map(String::as_str).collect();
        t.append(&build_title_batch(&refs), None).expect("append");
        if configured > 1 {
            let plan = physical_plan(&conn, sql);
            assert!(
                plan.contains("RepartitionExec"),
                "a table past {ROWS_PER_PARTITION} rows is not split:\n{plan}"
            );
        }
        assert_eq!(
            counts(&conn),
            PARTITION_TEST_TITLES,
            "one group per title after the append"
        );
    }

    /// A lazily loaded manifest does not list every file, so its rows are not
    /// known to be few.
    #[test]
    fn a_large_table_on_a_lazy_connection_is_split() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let writer = connect(&uri).expect("connect writer");
        let t = writer
            .create_table("t", schema_id_title(), IndexSpec::new())
            .expect("create t");
        let rows = usize::try_from(ROWS_PER_PARTITION).expect("fits") + 1;
        let titles: Vec<String> = (0..rows)
            .map(|i| format!("title {}", i % PARTITION_TEST_TITLES))
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        t.append(&build_title_batch(&refs), None).expect("append");
        let lazy = connect_with(&uri, ConnectOptions::new().with_lazy_manifest(true))
            .expect("connect lazy");
        let sql = "SELECT title, COUNT(DISTINCT title) AS n FROM t GROUP BY title";
        let plan = physical_plan(&lazy, sql);
        if connection_target_partitions(&lazy) > 1 {
            assert!(plan.contains("RepartitionExec"), "{plan}");
        }
    }

    /// Few rows can hold many bytes, and a scan is split by its bytes.
    #[test]
    fn a_scan_of_few_wide_rows_is_split() {
        const WIDE_ROWS: usize = 100;
        const HEX_WORDS_PER_ROW: u64 = 20_000;
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let t = conn
            .create_table("t", schema_id_title(), IndexSpec::new())
            .expect("create t");
        let mut state = 1_u64;
        let titles: Vec<String> = (0..WIDE_ROWS)
            .map(|_| {
                (0..HEX_WORDS_PER_ROW)
                    .map(|_| {
                        state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(11);
                        format!("{:016x}", state ^ (state >> 29))
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        t.append(&build_title_batch(&refs), None).expect("append");
        let plan = physical_plan(&conn, "SELECT count(*) FROM t WHERE title LIKE '%zz%'");
        if connection_target_partitions(&conn) > 1 {
            assert!(!plan.contains("file_groups={1 group"), "{plan}");
        }
    }

    /// A join compares pairs of rows, far more than either side holds.
    #[test]
    fn a_join_without_an_equality_is_split() {
        const JOIN_ROWS: usize = 60_000;
        let conn = connect("memory://").expect("connect");
        for name in ["a", "b"] {
            let titles: Vec<String> = (0..JOIN_ROWS).map(|i| format!("title {i}")).collect();
            let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
            conn.create_table(name, schema_id_title(), IndexSpec::new())
                .expect("create")
                .append(&build_title_batch(&refs), None)
                .expect("append");
        }
        let plan = physical_plan(&conn, "SELECT count(*) FROM a JOIN b ON a.title < b.title");
        if connection_target_partitions(&conn) > 1 {
            assert!(plan.contains("RepartitionExec"), "{plan}");
        }
    }

    #[test]
    fn a_statement_calling_a_table_function_keeps_the_sessions_partitions() {
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        let small = conn
            .create_table("small", schema_id_title(), IndexSpec::new())
            .expect("create small");
        let titles: Vec<String> = (0..SMALL_TABLE_ROWS)
            .map(|i| format!("title {}", i % PARTITION_TEST_TITLES))
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        for table in [&docs, &small] {
            table
                .append(&build_title_batch(&refs), None)
                .expect("append");
        }

        // A search function finds its table when it is called. The one table
        // named here is never read, so its rows say nothing of the search's.
        let searched = "WITH unread AS (SELECT title FROM small) \
                        SELECT title, COUNT(DISTINCT title) AS n \
                        FROM bm25_search('docs', 'title', 'title 1', 10) GROUP BY title";
        let plan = physical_plan(&conn, searched);
        if connection_target_partitions(&conn) > 1 {
            assert!(
                plan.contains("RepartitionExec"),
                "a search is planned on the partitions of a table it does not \
                 read:\n{plan}"
            );
        }
    }

    /// Exhaustive over `LogicalPlan`, so a DataFusion upgrade that adds a variant fails to compile
    /// here. On that failure:
    ///  - classify the new variant below;
    ///  - if it acts on data, schema or session state, confirm `SQLOptions::verify_plan` refuses it;
    ///  - if upstream does not, `read_only_sql_options` needs its own check for that node.
    fn plan_has_side_effect(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Ddl(_)
            | LogicalPlan::Dml(_)
            | LogicalPlan::Copy(_)
            | LogicalPlan::Statement(_) => true,
            LogicalPlan::Projection(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::Window(_)
            | LogicalPlan::Aggregate(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Join(_)
            | LogicalPlan::Repartition(_)
            | LogicalPlan::Union(_)
            | LogicalPlan::TableScan(_)
            | LogicalPlan::EmptyRelation(_)
            | LogicalPlan::Subquery(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::Values(_)
            | LogicalPlan::Explain(_)
            | LogicalPlan::Analyze(_)
            | LogicalPlan::Extension(_)
            | LogicalPlan::Distinct(_)
            | LogicalPlan::Unnest(_)
            | LogicalPlan::RecursiveQuery(_)
            | LogicalPlan::AsOfJoin(_)
            | LogicalPlan::MaterializedCte(_)
            // `SHOW` and `DESCRIBE` read the catalog and session settings.
            | LogicalPlan::Show(_) => false,
        }
    }

    #[test]
    fn read_only_gate_matches_the_side_effecting_plan_nodes() {
        // One plan per class on a bare DataFusion context; the policy is about plan shape, not the
        // provider under the scan.
        //  - a read and an EXPLAIN pass;
        //  - a DDL, a DML, a COPY and a session statement are refused;
        //  - `plan_has_side_effect` agrees with `verify_plan` on every one.
        let options = read_only_sql_options();
        let ctx = SessionContext::new();
        ctx.register_batch("docs", build_title_batch(&["one row"]))
            .expect("register docs");
        for (sql, side_effect) in [
            ("SELECT title FROM docs", false),
            ("EXPLAIN SELECT title FROM docs", false),
            ("CREATE TABLE t (x int)", true),
            ("INSERT INTO docs VALUES ('x')", true),
            ("COPY docs TO 'x.csv'", true),
            ("SET datafusion.execution.batch_size = 1", true),
        ] {
            let plan = bridge_sync_to_async(ctx.state().create_logical_plan(sql)).expect("plans");
            assert_eq!(plan_has_side_effect(&plan), side_effect, "{sql}");
            assert_eq!(options.verify_plan(&plan).is_err(), side_effect, "{sql}");
        }
    }

    /// `SELECT ... WHERE _id=0 OR _id=1 OR ...`: `terms` equality terms, `terms - 1` connectives.
    fn or_chain(terms: usize) -> String {
        let clause: Vec<String> = (0..terms).map(|i| format!("_id={i}")).collect();
        format!("SELECT title FROM docs WHERE {}", clause.join(" OR "))
    }

    #[test]
    fn query_sql_refuses_a_boolean_chain_over_the_connective_cap() {
        // Twice the cap; without the cap this aborts the test binary, not the assertion.
        let conn = conn_with_docs();
        let err = conn.query_sql(&or_chain(2 * MAX_PREDICATE_CONNECTIVES));
        assert!(
            matches!(&err, Err(InfinoError::Query(msg)) if msg.contains("connectives")),
            "got {err:?}"
        );
    }

    #[test]
    fn query_sql_allows_a_boolean_chain_at_the_connective_cap() {
        // Exactly the cap plans and runs.
        let conn = conn_with_docs();
        conn.query_sql(&or_chain(MAX_PREDICATE_CONNECTIVES + 1))
            .expect("at-cap chain plans");
    }

    #[test]
    fn query_sql_in_list_is_not_capped() {
        // IN is one node however long; ten times the cap plans fine.
        let conn = conn_with_docs();
        let values: Vec<String> = (0..10 * MAX_PREDICATE_CONNECTIVES)
            .map(|i| i.to_string())
            .collect();
        let sql = format!(
            "SELECT title FROM docs WHERE _id IN ({})",
            values.join(", ")
        );
        conn.query_sql(&sql).expect("long IN list plans");
    }

    #[test]
    fn query_sql_connectives_inside_a_string_literal_do_not_count() {
        // Past the length pre-filter, but every OR is inside one literal: none count.
        let conn = conn_with_docs();
        let literal = "x OR ".repeat(MAX_PREDICATE_CONNECTIVES);
        let sql = format!("SELECT title FROM docs WHERE title = '{literal}'");
        conn.query_sql(&sql)
            .expect("literal ORs are not connectives");
    }

    #[test]
    fn query_sql_compares_a_full_width_id_literal_exactly() {
        // A row's `_id` is wider than 64 bits, so DataFusion would read it unquoted as a float and
        // fail the comparison on a Decimal128 overflow. Equality and IN both find the row.
        let conn = conn_with_docs();
        let ids = conn.query_sql("SELECT _id FROM docs").expect("read _id");
        let id = ids[0]
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("_id is Decimal128")
            .value(0)
            .to_string();
        assert!(
            id.parse::<u64>().is_err(),
            "_id {id} must be past u64 to exercise the fix"
        );
        for sql in [
            format!("SELECT title FROM docs WHERE _id = {id}"),
            format!("SELECT title FROM docs WHERE _id IN ({id}, 1)"),
        ] {
            let rows = conn
                .query_sql(&sql)
                .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            assert_eq!(n_rows(&rows), 1, "{sql}");
        }
    }

    #[test]
    fn delete_allows_a_predicate_at_the_connective_cap() {
        // Exactly the cap resolves (zero rows match). Storage-backed table: mutations refuse
        // memory:// before the predicate matters.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new())
            .expect("create docs");
        docs.append(&build_title_batch(&["one row"]), None)
            .expect("append docs");
        let predicate = (0..MAX_PREDICATE_CONNECTIVES + 1)
            .map(|i| col("title").eq(lit(format!("t{i}"))))
            .reduce(|acc, term| acc.or(term))
            .expect("nonempty chain");
        docs.delete(predicate).expect("at-cap predicate resolves");
    }

    proptest! {
        // Stage two skips the lexer on this inequality: the byte-scan bound never undercounts
        // the true keyword count, on any input.
        #[test]
        fn connective_upper_bound_never_undercounts(sql in ".{0,4096}") {
            if let Some(exact) = connective_count(&sql) {
                prop_assert!(connective_upper_bound(&sql) >= exact);
            }
        }
    }

    #[test]
    fn prefilter_floor_holds_for_the_densest_chain() {
        // Densest lexable chain, `(1)OR(1)...`, spends 5 bytes per connective, so text under the
        // pre-filter length tops out near 614 connectives: under the cap, stage one is sound.
        let limit = MIN_BYTES_PER_CONNECTIVE * MAX_PREDICATE_CONNECTIVES;
        let mut sql = String::from("(1");
        while sql.len() + 6 < limit {
            sql.push_str(")OR(1");
        }
        sql.push(')');
        assert!(sql.len() < limit);
        let count = connective_count(&sql).expect("chain tokenizes");
        assert!(
            count <= MAX_PREDICATE_CONNECTIVES,
            "{count} connectives fit under the pre-filter length"
        );
    }

    #[test]
    fn update_refuses_a_predicate_over_the_connective_cap() {
        // Same gate as delete; refusal comes before storage or batch shape is looked at.
        let conn = conn_with_docs();
        let docs = conn.open_table("docs").expect("open docs");
        let predicate = (0..MAX_PREDICATE_CONNECTIVES + 2)
            .map(|i| col("title").eq(lit(format!("t{i}"))))
            .reduce(|acc, term| acc.or(term))
            .expect("nonempty chain");
        let err = docs.update(predicate, &build_title_batch(&["replacement"]));
        assert!(
            matches!(&err, Err(InfinoError::Query(msg)) if msg.contains("connectives")),
            "got {err:?}"
        );
    }

    #[test]
    fn delete_refuses_a_predicate_over_the_connective_cap() {
        // One connective past the cap, refused before any id capture.
        let conn = conn_with_docs();
        let docs = conn.open_table("docs").expect("open docs");
        let predicate = (0..MAX_PREDICATE_CONNECTIVES + 2)
            .map(|i| col("title").eq(lit(format!("t{i}"))))
            .reduce(|acc, term| acc.or(term))
            .expect("nonempty chain");
        let err = docs.delete(predicate);
        assert!(
            matches!(&err, Err(InfinoError::Query(msg)) if msg.contains("connectives")),
            "got {err:?}"
        );
    }

    #[test]
    fn drop_missing_is_idempotent_no_op() {
        // Dropping a table that was never registered is a no-op success, not an
        // error: drop is idempotent so a retried drop is retry-safe (matches the
        // object store's delete semantics).
        let conn = connect("memory://").expect("connect");
        conn.drop_table("nope", false)
            .expect("dropping an absent table is a no-op success");
        conn.drop_table("nope", true)
            .expect("dropping an absent table with purge is also a no-op success");
    }

    #[test]
    fn empty_table_name_rejected() {
        let conn = connect("memory://").expect("connect");
        assert!(
            conn.create_table("", schema_id_title(), IndexSpec::new())
                .is_err()
        );
    }

    #[test]
    fn vector_index_round_trips_metric_through_storage_catalog() {
        use crate::Metric;

        // Exercises metric_to_str (create) + metric_from_str (open) plus
        // the VectorEntry catalog encoding across a reconnect. A
        // storage-backed catalog records the index spec and rebuilds it
        // on open, so the table's options-hash check must pass.
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "embedding",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 16),
                false,
            ),
        ]));

        // A FixedSizeList<Float32, 16> column of one all-zero vector,
        // committed so the physical table writes its pointer file (open
        // requires committed state).
        let one_vector = || -> RecordBatch {
            use arrow_array::{FixedSizeListArray, Float32Array, LargeStringArray};
            let values = Float32Array::from(vec![0.0_f32; 16]);
            let field = Arc::new(Field::new("item", DataType::Float32, true));
            let list = FixedSizeListArray::new(field, 16, Arc::new(values), None);
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(LargeStringArray::from(vec!["hello"])),
                    Arc::new(list),
                ],
            )
            .expect("vector batch")
        };

        {
            let conn = connect(&uri).expect("connect");
            let table = conn
                .create_table(
                    "vecs",
                    schema.clone(),
                    IndexSpec::new()
                        .fts("title")
                        .vector("embedding", 16, Metric::L2Sq),
                )
                .expect("create vector table");
            table
                .append(&one_vector(), None)
                .expect("append vector row");
        }

        // Reopen: open_table rebuilds the spec via metric_from_str and
        // validates the options hash — a mismatch would error here.
        let conn = connect(&uri).expect("reconnect");
        assert_eq!(conn.list_tables().expect("list"), vec!["vecs".to_string()]);
        conn.open_table("vecs").expect("open vector table");
    }

    /// `metric_to_str` / `metric_from_str` round-trip every `Metric`
    /// variant, and the inverse rejects an unknown name with a typed
    /// `Backend` error (the catalog's on-disk metric encoding).
    #[test]
    fn metric_str_round_trips_all_variants_and_rejects_unknown() {
        for m in [Metric::Cosine, Metric::L2Sq, Metric::NegDot] {
            let s = metric_to_str(m);
            let back = metric_from_str(s).expect("known metric round-trips");
            assert_eq!(back, m, "{m:?} did not survive the string round-trip");
        }
        assert_eq!(metric_to_str(Metric::Cosine), "cosine");
        assert_eq!(metric_to_str(Metric::L2Sq), "l2sq");
        assert_eq!(metric_to_str(Metric::NegDot), "negdot");
        assert!(matches!(
            metric_from_str("euclidean"),
            Err(InfinoError::Backend(_))
        ));
    }

    /// A duplicate `create_table` on a storage-backed (localfs) catalog
    /// hits the OCC closure's `AlreadyExists` guard, distinct from the
    /// in-memory duplicate path.
    #[test]
    fn storage_duplicate_create_is_already_exists() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();
        let conn = connect(&uri).expect("connect");
        conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("first create");
        let again = conn.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"));
        assert!(matches!(again, Err(InfinoError::AlreadyExists(_))));
    }

    /// A `query_sql` statement that names the same table twice resolves
    /// it once: the dedup `continue` in the reference loop fires, and the
    /// self-join still returns the joined rows.
    #[test]
    fn query_sql_dedups_repeated_table_reference() {
        let conn = connect("memory://").expect("connect");
        let docs = conn
            .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create docs");
        docs.append(&build_title_batch(&["alpha", "beta"]), None)
            .expect("append");
        let rows: usize = conn
            .query_sql("SELECT a.title FROM docs a JOIN docs b ON a._id = b._id")
            .expect("self-join resolves the repeated reference once")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 2, "self-join on _id pairs each row with itself");
    }

    #[test]
    fn localfs_persists_across_reconnect() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path").to_string();

        {
            let conn = connect(&uri).expect("connect");
            let table = conn
                .create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
                .expect("create_table");
            table
                .append(&build_title_batch(&["a lazy sleeping fox"]), None)
                .expect("append");
        }

        // A fresh connection to the same root sees the catalog + data.
        let conn = connect(&uri).expect("reconnect");
        assert_eq!(conn.list_tables().expect("list"), vec!["docs".to_string()]);
        let table = conn.open_table("docs").expect("open_table");
        let hits = table
            .bm25_search("title", "fox", TOP_K, Bm25SearchOptions::new(), None)
            .expect("bm25_search");
        assert_eq!(
            n_rows(&hits),
            1,
            "expected the persisted doc to be searchable"
        );
    }

    /// Finding #3: public API boundaries prefix operation (+ table when
    /// known) into the InfinoError message so Display carries context.
    #[test]
    fn public_api_errors_carry_operation_and_table_context() {
        use datafusion::prelude::{col, lit};

        // --- Catalog methods know the table name ---
        let conn = connect("memory://").expect("connect");
        let err = conn.open_table("posts").expect_err("missing table");
        assert!(matches!(err, InfinoError::NotFound(_)));
        assert!(err.to_string().contains("open_table(posts):"), "got: {err}");

        conn.create_table("posts", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create posts");
        let err = conn
            .create_table("posts", schema_id_title(), IndexSpec::new().fts("title"))
            .expect_err("duplicate create");
        assert!(matches!(err, InfinoError::AlreadyExists(_)));
        assert!(
            err.to_string().contains("create_table(posts):"),
            "got: {err}"
        );

        // --- Supertable methods: operation only (no catalog name on handle) ---
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path");
        let conn = connect(uri).expect("connect");
        conn.create_table("posts", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create posts");
        let posts = conn.open_table("posts").expect("open");
        posts
            .append(&build_title_batch(&["hello world"]), None)
            .expect("append one row");

        let err = posts
            .update(
                col("title").eq(lit("hello world")),
                &build_title_batch(&["a", "b"]),
            )
            .expect_err("cardinality mismatch");
        assert!(matches!(err, InfinoError::Cardinality(_)));
        assert!(err.to_string().contains("update:"), "got: {err}");

        let err = posts
            .bm25_search("title", "-onlyneg", TOP_K, Bm25SearchOptions::new(), None)
            .expect_err("negation-only query");
        assert!(matches!(err, InfinoError::Query(_)));
        assert!(err.to_string().contains("bm25_search:"), "got: {err}");

        let err = conn.query_sql("NOT VALID SQL @@@").expect_err("bad sql");
        assert!(matches!(err, InfinoError::Query(_)));
        assert!(err.to_string().contains("query_sql:"), "got: {err}");
    }

    #[test]
    fn usage_meters_are_isolated_across_connections() {
        let a_dir = tempfile::tempdir().expect("a");
        let b_dir = tempfile::tempdir().expect("b");
        let a = connect(a_dir.path().to_str().expect("utf8")).expect("connect a");
        let b = connect(b_dir.path().to_str().expect("utf8")).expect("connect b");
        let before_a = a.usage_snapshot();
        let before_b = b.usage_snapshot();
        a.create_table("docs", schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create a")
            .append(&build_title_batch(&["alpha"]), None)
            .expect("append a");
        let delta_a = a.usage_snapshot().since(&before_a);
        let delta_b = b.usage_snapshot().since(&before_b);
        assert!(
            delta_a.put_count > 0 || delta_a.get_count > 0 || delta_a.list_count > 0,
            "connection A must record I/O: {delta_a:?}"
        );
        assert!(
            delta_b.is_zero(),
            "connection B must stay quiet while A writes: {delta_b:?}"
        );
    }

    // ---- cancelling a query ----

    /// Superfiles in the cancel fixture: one per append, so a query over it
    /// reads this many files, each with its own reads.
    const CANCEL_FIXTURE_FILES: usize = 48;
    /// How long each read of the slowed store takes.
    const SLOW_READ: Duration = Duration::from_millis(40);
    /// How soon a cancelled query must return. The call does not wait for
    /// the work it drops, so this is generous even for a slow runner.
    const CANCEL_RETURN_BOUND: Duration = Duration::from_secs(2);
    /// How long a test waits for something it expects to happen: a query to
    /// start reading, an uncancelled one to finish, the cache to go quiet.
    /// Generous, since a slow runner pays every read's delay in turn.
    const QUERY_DEADLINE: Duration = Duration::from_secs(30);
    /// How long the test watches for reads once the query has returned:
    /// many slow reads' worth, so work still running would show up.
    const AFTER_CANCEL_WINDOW: Duration = Duration::from_millis(600);
    /// A read only planning makes here: a superfile's tombstone sidecar.
    const SIDECAR: &str = ".tombstones";
    /// A read only execution makes here: a superfile's data. Planning opens
    /// the files from the bytes the manifest carries.
    const SUPERFILE: &str = ".sf.parquet";
    /// Poll cadence while a test waits on a count.
    const CANCEL_POLL: Duration = Duration::from_millis(5);
    /// Files and rows per file in the execution-phase fixture: enough rows
    /// that each file's data lies past what the manifest carries, so the
    /// query reads it, and sorts it, while it executes.
    const LARGE_FILES: usize = 8;
    const ROWS_PER_LARGE_FILE: usize = 5_000;
    /// An odd multiplier that scatters consecutive row numbers across the
    /// 128-bit range, so the titles' hex compresses poorly.
    const SCATTER: u128 = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835;
    /// A query that reads every file: no statistic answers it.
    const READ_EVERY_FILE: &str = "SELECT count(title) FROM docs WHERE title LIKE '%fox%'";
    /// The same rows sorted, so execution holds memory while it reads.
    const SORT_EVERY_FILE: &str = "SELECT title FROM docs WHERE title LIKE '%fox%' ORDER BY title";

    /// The slowed stores a connection built, one per provider in the order it
    /// built them: the catalog root, then each table as it was opened.
    #[derive(Default)]
    struct SlowStores {
        stores: Mutex<Vec<Arc<SlowStorage>>>,
        /// Reads that stores built from now on start holding: those of an object whose path
        /// contains this fragment, every read for `""`; none for `None`.
        hold_new: Mutex<Option<String>>,
    }

    impl SlowStores {
        fn wrap(&self, inner: Arc<dyn StorageProvider>) -> Arc<dyn StorageProvider> {
            let slow = SlowStorage::wrap(inner, SLOW_READ);
            if let Some(fragment) = self.held_on_new().as_deref() {
                slow.hold_reads_of(fragment);
            }
            self.lock().push(Arc::clone(&slow));
            slow
        }

        fn held_on_new(&self) -> MutexGuard<'_, Option<String>> {
            self.hold_new.lock().unwrap_or_else(PoisonError::into_inner)
        }

        fn lock(&self) -> MutexGuard<'_, Vec<Arc<SlowStorage>>> {
            self.stores.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// Hold the reads of every store built from now on, until
        /// [`Self::release_reads`].
        fn hold_new_stores(&self) {
            *self.held_on_new() = Some(String::new());
        }

        /// Hold the reads of objects whose path contains `fragment`, on every store built so far
        /// and from now on, until [`Self::release_reads`].
        fn hold_reads_of(&self, fragment: &str) {
            *self.held_on_new() = Some(fragment.to_owned());
            self.lock().iter().for_each(|s| s.hold_reads_of(fragment));
        }

        /// Hold the reads of every store built so far, until
        /// [`Self::release_reads`].
        fn hold_reads(&self) {
            self.lock().iter().for_each(|s| s.hold_reads());
        }

        /// Hold the reads of the tables' stores built so far (every store but
        /// the catalog root's), until [`Self::release_reads`].
        fn hold_table_reads(&self) {
            self.lock().iter().skip(1).for_each(|s| s.hold_reads());
        }

        fn release_reads(&self) {
            *self.held_on_new() = None;
            self.lock().iter().for_each(|s| s.release_reads());
        }

        /// Providers built so far.
        fn built(&self) -> usize {
            self.lock().len()
        }

        fn reads(&self) -> usize {
            self.lock().iter().map(|s| s.reads()).sum()
        }

        fn query_reads(&self) -> usize {
            self.lock().iter().map(|s| s.query_reads()).sum()
        }

        fn reads_of(&self, fragment: &str) -> usize {
            self.lock().iter().map(|s| s.reads_of(fragment)).sum()
        }

        /// Reads started on the `index`th provider built.
        fn reads_on(&self, index: usize) -> usize {
            self.lock().get(index).map_or(0, |s| s.reads())
        }
    }

    /// Poll until `done` holds, or fail naming `what`.
    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + QUERY_DEADLINE;
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting until {what}");
            thread::sleep(CANCEL_POLL);
        }
    }

    /// A table named `name` at `conn` holding `files` superfiles, each with
    /// `rows` live titles with "fox" in them and one deleted row. The deletes
    /// give every superfile a tombstone sidecar, which planning fetches from
    /// storage. Each title ends in a hex string that compresses poorly, so
    /// enough rows put a file's data past what the manifest carries for it.
    fn write_fox_table(conn: &Connection, name: &str, files: usize, rows: usize) {
        let table = conn
            .create_table(name, schema_id_title(), IndexSpec::new().fts("title"))
            .expect("create");
        for i in 0..files {
            let mut titles: Vec<String> = (0..rows)
                .map(|j| {
                    let n = (i * rows + j) as u128;
                    format!("fox {i} {:032x}", n.wrapping_mul(SCATTER))
                })
                .collect();
            titles.push(format!("gone {i}"));
            let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
            table
                .append(&build_title_batch(&titles), None)
                .expect("append");
        }
        let deleted = table
            .delete(col("title").like(lit("gone%")))
            .expect("delete");
        assert_eq!(deleted.n_tombstoned(), files);
    }

    /// A catalog at a fresh directory holding the `docs` fox table.
    fn many_file_table() -> tempfile::TempDir {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", CANCEL_FIXTURE_FILES, 1);
        dir
    }

    /// A connection to `dir` with an empty disk cache (so every file is cold)
    /// whose reads are slowed, and the slowed stores.
    fn slow_cold_conn(dir: &Path, cache: &Path) -> (Connection, Arc<SlowStores>) {
        slow_cold_conn_with(dir, cache, ConnectOptions::new())
    }

    /// [`slow_cold_conn`] with `options` for everything but the cache and the
    /// slowed stores.
    fn slow_cold_conn_with(
        dir: &Path,
        cache: &Path,
        options: ConnectOptions,
    ) -> (Connection, Arc<SlowStores>) {
        let stores = Arc::new(SlowStores::default());
        let wrapping = Arc::clone(&stores);
        let options = options
            .with_cache_dir(cache)
            .with_storage_wrapper(move |inner| wrapping.wrap(inner));
        let conn = connect_with(dir.to_str().expect("utf8 path"), options).expect("connect");
        (conn, stores)
    }

    /// Run `sql` on its own thread under `cancel`, and hand back the result
    /// with the time the call returned.
    fn query_in_background(
        conn: &Connection,
        sql: &str,
        cancel: &QueryCancel,
    ) -> mpsc::Receiver<(Result<Vec<RecordBatch>, InfinoError>, Instant)> {
        let (sent, received) = mpsc::channel();
        let conn = conn.clone();
        let cancel = cancel.clone();
        let sql = sql.to_owned();
        thread::spawn(move || {
            let result = conn.query_sql_cancellable(&sql, &cancel);
            let _ = sent.send((result, Instant::now()));
        });
        received
    }

    /// Cancel the query `running` and check that the call returned
    /// `Cancelled` within [`CANCEL_RETURN_BOUND`].
    fn cancel_and_expect_cancelled(
        cancel: &QueryCancel,
        running: &mpsc::Receiver<(Result<Vec<RecordBatch>, InfinoError>, Instant)>,
    ) {
        let cancelled_at = Instant::now();
        cancel.cancel();
        let (result, returned_at) = running
            .recv_timeout(CANCEL_RETURN_BOUND)
            .expect("the cancelled query returns");
        assert!(
            matches!(result, Err(InfinoError::Cancelled(_))),
            "got {result:?}"
        );
        assert!(returned_at - cancelled_at < CANCEL_RETURN_BOUND);
    }

    /// No foreground read lands for [`AFTER_CANCEL_WINDOW`]: what the
    /// cancelled query dropped stopped, rather than reading on detached.
    fn assert_no_foreground_read_follows(conn: &Connection) {
        let at_return = conn.usage_snapshot().get_count;
        thread::sleep(AFTER_CANCEL_WINDOW);
        assert_eq!(
            conn.usage_snapshot().get_count,
            at_return,
            "a foreground read landed after the cancelled query returned"
        );
    }

    /// Wait until no read starts for [`AFTER_CANCEL_WINDOW`].
    fn wait_until_quiet(stores: &SlowStores) {
        let deadline = Instant::now() + QUERY_DEADLINE;
        let mut reads = stores.reads();
        loop {
            thread::sleep(AFTER_CANCEL_WINDOW);
            let now = stores.reads();
            if now == reads {
                return;
            }
            assert!(Instant::now() < deadline, "reads never went quiet");
            reads = now;
        }
    }

    /// The disk cache's ledger once nothing is reading any more: every charged
    /// byte is held by something the cache holds.
    fn assert_cache_ledger_settles(conn: &Connection, stores: &SlowStores) {
        wait_until_quiet(stores);
        let table = conn.open_table_handle("docs").expect("open");
        let cache = table.options().disk_cache.clone().expect("disk cache");
        table.block_on_query(cache.block_jobs_settled());
        cache.assert_budget_consistent();
    }

    fn fox_count(batches: &[RecordBatch]) -> i64 {
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count yields Int64")
            .value(0)
    }

    /// A query cancelled while planning reads a large table's files stops
    /// reading them: it returns `Cancelled` at once, and no foreground read
    /// lands after it returned. What it reserved in the disk cache comes
    /// back, and the same query then answers in full.
    #[test]
    fn a_query_cancelled_while_planning_stops_reading() {
        let dir = many_file_table();
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        let cancel = QueryCancel::new();

        let running = query_in_background(&conn, READ_EVERY_FILE, &cancel);
        wait_until("planning reads a sidecar", || stores.reads_of(SIDECAR) > 0);
        cancel_and_expect_cancelled(&cancel, &running);
        assert_no_foreground_read_follows(&conn);

        assert_cache_ledger_settles(&conn, &stores);
        let rows = conn
            .query_sql(READ_EVERY_FILE)
            .expect("query after the cancel");
        assert_eq!(fox_count(&rows), CANCEL_FIXTURE_FILES as i64);
        assert_cache_ledger_settles(&conn, &stores);
    }

    /// A query cancelled while it executes, reading the files' data and
    /// holding sort memory, returns at once and gives the memory back.
    ///
    /// Whether the reads stop is the planning test's to show: here every
    /// file's reads start together (one partition each, with read-ahead), so
    /// they are all in flight before the cancel. Execution's partition tasks,
    /// and the read-ahead downloads they own, are DataFusion tasks that are
    /// aborted when the query is dropped.
    #[test]
    fn a_query_cancelled_while_executing_returns_and_frees_its_memory() {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", LARGE_FILES, ROWS_PER_LARGE_FILE);
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        let budget = Arc::clone(&conn.inner.connection_memory_budget);
        let cancel = QueryCancel::new();

        // The statement's parsed plan, kept by the connection, holds bytes
        // of the budget too; the query's own memory is what is past them.
        let kept = || conn.inner.statement_plans.bytes();

        let running = query_in_background(&conn, SORT_EVERY_FILE, &cancel);
        wait_until("execution reads data and holds sort memory", || {
            stores.reads_of(SUPERFILE) > 0 && budget.used() > kept()
        });
        cancel_and_expect_cancelled(&cancel, &running);
        wait_until("the sort memory comes back", || budget.used() == kept());
        assert_cache_ledger_settles(&conn, &stores);
    }

    /// A query cancelled while its scan opens the files returns at once, and
    /// the opens stop with it. Each open runs on a task of its own; one left
    /// running would read on after the call returned.
    #[test]
    fn a_query_cancelled_while_opening_files_stops_reading() {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", LARGE_FILES, ROWS_PER_LARGE_FILE);
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        let cancel = QueryCancel::new();

        let running = query_in_background(&conn, READ_EVERY_FILE, &cancel);
        wait_until("the scan opens a file", || stores.reads_of(SUPERFILE) > 0);
        cancel_and_expect_cancelled(&cancel, &running);
        assert_no_foreground_read_follows(&conn);
        assert_cache_ledger_settles(&conn, &stores);
    }

    /// A page read without planning its statement returns at once when it is
    /// cancelled during a read, and the same page then answers.
    #[test]
    fn a_page_cancelled_while_it_reads_returns() {
        const PAGE: &str = "SELECT title FROM docs WHERE title LIKE '%fox%' LIMIT 5";
        let dir = many_file_table();
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        stores.hold_reads_of(SIDECAR);
        let cancel = QueryCancel::new();

        let running = query_in_background(&conn, PAGE, &cancel);
        wait_until("the page reads a sidecar", || stores.reads_of(SIDECAR) > 0);
        cancel_and_expect_cancelled(&cancel, &running);
        assert_no_foreground_read_follows(&conn);

        stores.release_reads();
        let walked = sql_page::pages_walked();
        let rows = conn.query_sql(PAGE).expect("page after the cancel");
        assert_eq!(rows[0].num_rows(), 5);
        assert_eq!(sql_page::pages_walked(), walked + 1, "not planned");
    }

    /// A count of a common keyword value among deleted rows is its statement's
    /// and reads no more of storage, though the value is in few of the files.
    /// A background download may start before the query returns, so those are
    /// checked apart: each file at most once.
    #[test]
    fn a_cold_count_among_deleted_rows_reads_no_more_than_its_statement() {
        const FILES: i64 = 12;
        const ROWS: i64 = 400;
        /// Far above what the downloads take, on a busy machine too.
        const DOWNLOADS_END: Duration = Duration::from_secs(60);
        // `big` fills three files; `mid` is in eight rows of each of the others.
        const COUNTS: [(&str, i64); 4] = [
            (
                "SELECT COUNT(*) AS c FROM t WHERE k = 'big'",
                3 * (ROWS - 4),
            ),
            (
                "SELECT COUNT(*) AS c FROM (SELECT 1 AS one FROM t WHERE k = 'mid' LIMIT 5) x",
                5,
            ),
            (
                "SELECT COUNT(*) AS c FROM (SELECT 1 AS one FROM t WHERE k = 'mid' LIMIT 30) x",
                30,
            ),
            (
                "SELECT COUNT(*) AS c FROM (SELECT 1 AS one FROM t WHERE k = 'mid' LIMIT 0) x",
                0,
            ),
        ];
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("k", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table(
                "t",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("k").analyzer("keyword")),
            )
            .expect("create");
        for file in 0..FILES {
            let ns = file * ROWS..(file + 1) * ROWS;
            let key = |n: i64| match file < 3 {
                true => "big".to_string(),
                false if n % 50 == 7 => "mid".to_string(),
                false => format!("s{file}-{}", n % 50),
            };
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(ns.clone())),
                Arc::new(LargeStringArray::from_iter_values(ns.map(key))),
            ];
            let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            table.append(&rows, None).expect("append");
        }
        table
            .delete((col("n") % lit(100_i64)).eq(lit(3_i64)))
            .expect("delete");

        let cold = |sql: &str, plan: bool| {
            let cache = tempfile::tempdir().expect("cache dir");
            let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
            let run = || conn.query_sql(sql).expect("count");
            let rows = match plan {
                true => sql_page::statement_only(run),
                false => run(),
            };
            let count = rows[0].column(0).as_primitive::<Int64Type>().value(0);
            let query_reads = stores.query_reads();
            conn.open_table_handle("t")
                .expect("handle")
                .wait_until_warm(DOWNLOADS_END)
                .expect("downloads end");
            let most_downloads = stores
                .lock()
                .iter()
                .map(|s| s.most_background_reads_of_an_object())
                .max();
            assert!(
                most_downloads <= Some(1),
                "{sql}: {most_downloads:?} downloads of one file"
            );
            (count, query_reads)
        };
        for (sql, want) in COUNTS {
            let (planned, planned_reads) = cold(sql, true);
            let (counted, counted_reads) = cold(sql, false);
            assert_eq!((planned, counted), (want, want), "{sql}");
            assert!(
                counted_reads <= planned_reads,
                "{sql}: {counted_reads} reads, {planned_reads} by the statement"
            );
        }
    }

    /// A total or a grouping of a cold table of few rows reads no more of storage
    /// than its statement, which the manifest may answer alone.
    #[test]
    fn a_cold_total_of_few_rows_reads_no_more_than_its_statement() {
        const FILES: i64 = 8;
        const ROWS: i64 = 500;
        /// Numbers in each text, which hold a file past the 64 KiB of its end the manifest carries.
        const NUMBERS: u128 = 32;
        let (conn, dir) = storage_conn();
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("k", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        for file in 0..FILES {
            let ns = file * ROWS..(file + 1) * ROWS;
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(ns.clone())),
                Arc::new(LargeStringArray::from_iter_values(
                    ns.clone().map(|n| format!("k{}", n % 7)),
                )),
                Arc::new(LargeStringArray::from_iter_values(ns.map(|n| {
                    let number = |i: u128| (n as u128 * NUMBERS + i + 1).wrapping_mul(SCATTER);
                    (0..NUMBERS)
                        .map(|i| format!("{:032x}", number(i)))
                        .collect::<String>()
                }))),
            ];
            let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            table.append(&rows, None).expect("append");
        }
        let cold = |sql: &str, plan: bool| {
            let cache = tempfile::tempdir().expect("cache dir");
            let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
            let run = || conn.query_sql(sql).expect("answer");
            let rows = match plan {
                true => sql_page::statement_only(run),
                false => run(),
            };
            let reads = (
                stores.query_reads(),
                stores.reads_of(SUPERFILE_PATH_FRAGMENT),
            );
            (reads, rows.iter().map(RecordBatch::num_rows).sum::<usize>())
        };
        for sql in [
            "SELECT MIN(n) AS a, MAX(n) AS b FROM t",
            "SELECT SUM(n) AS s, COUNT(*) AS c FROM t",
            "SELECT k, COUNT(*) AS c FROM t GROUP BY k",
            "SELECT n % 7 AS k, COUNT(*) AS c FROM t GROUP BY 1",
        ] {
            let (planned, _) = cold(sql, true);
            let (answered, _) = cold(sql, false);
            assert!(
                answered.0 <= planned.0,
                "{sql}: {answered:?} reads, {planned:?} planned"
            );
        }
    }

    /// Cancelling the query that started reading the files does not disturb
    /// another that joined it on the same files: the other answers in full,
    /// and the cache's ledger balances once both are done.
    #[test]
    fn cancelling_one_query_leaves_a_concurrent_one_whole() {
        let dir = many_file_table();
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        let cancel = QueryCancel::new();

        // A sidecar is cached once read, so the first query's sidecar reads stay held until the
        // second query has started its own: otherwise a busy runner can let the first finish them
        // all before the second plans, and the second then reads none.
        stores.hold_reads_of(SIDECAR);
        let cancelled = query_in_background(&conn, READ_EVERY_FILE, &cancel);
        wait_until("the first query reads a sidecar", || {
            stores.reads_of(SIDECAR) > 0
        });
        let sidecar_reads = stores.reads_of(SIDECAR);
        let whole = query_in_background(&conn, READ_EVERY_FILE, &QueryCancel::new());
        wait_until("the second query reads too", || {
            stores.reads_of(SIDECAR) > sidecar_reads
        });
        cancel_and_expect_cancelled(&cancel, &cancelled);
        stores.release_reads();

        let (result, _) = whole
            .recv_timeout(QUERY_DEADLINE)
            .expect("the other query returns");
        assert_eq!(
            fox_count(&result.expect("the other query")),
            CANCEL_FIXTURE_FILES as i64
        );
        assert_cache_ledger_settles(&conn, &stores);
    }

    /// A handle that has already fired stops the query before it reads
    /// anything, not even the catalog.
    #[test]
    fn a_cancelled_handle_reads_nothing() {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", 1, 1);
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        let cancel = QueryCancel::new();
        cancel.cancel();

        let result = conn.query_sql_cancellable(READ_EVERY_FILE, &cancel);
        assert!(
            matches!(result, Err(InfinoError::Cancelled(_))),
            "got {result:?}"
        );
        assert_eq!(stores.reads(), 0, "the cancelled query read nothing");
    }

    /// A cancel that fires while the query opens the first table it names
    /// returns at once, with that table's manifest still loading. The open
    /// finishes on its own, so the next query finds the table built, and the
    /// second table is never opened.
    #[test]
    fn a_query_cancelled_while_opening_a_table_returns_and_opens_no_more() {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", 1, 1);
        write_fox_table(&conn, "more", 1, 1);
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        let cancel = QueryCancel::new();

        // Providers are built in order: the catalog root, then `docs` when
        // the query opens it. The open of `docs` is held until the cancelled
        // query has returned.
        stores.hold_new_stores();
        let running = query_in_background(&conn, "SELECT count(*) FROM docs, more", &cancel);
        wait_until("the query opens docs", || stores.reads_on(1) > 0);
        cancel_and_expect_cancelled(&cancel, &running);

        stores.release_reads();
        wait_until_quiet(&stores);
        assert_eq!(stores.built(), 2, "more was never opened");
        let rows = conn
            .query_sql("SELECT count(*) FROM docs")
            .expect("query after the cancel");
        assert_eq!(fox_count(&rows), 1);
        assert_eq!(stores.built(), 2, "the cancelled open built docs");
    }

    /// Run `sql` on its own thread under `cancel` and its own work-stats scope,
    /// and hand back the result with a weak handle on the scope's collector. A
    /// statement's scans register stores that hold its collector, so the
    /// collector is freed only once those stores are removed.
    fn query_in_background_with_collector(
        conn: &Connection,
        sql: &str,
        cancel: &QueryCancel,
    ) -> mpsc::Receiver<(
        Result<Vec<RecordBatch>, InfinoError>,
        Weak<OpStatsCollector>,
    )> {
        let (sent, received) = mpsc::channel();
        let conn = conn.clone();
        let cancel = cancel.clone();
        let sql = sql.to_owned();
        thread::spawn(move || {
            let (sent_back, _) = with_op_stats(|| {
                let collector = Arc::downgrade(&op_stats::current().expect("a work stats scope"));
                (conn.query_sql_cancellable(&sql, &cancel), collector)
            });
            let _ = sent.send(sent_back);
        });
        received
    }

    /// Two statements on one connection at once, each reading its own table,
    /// share the connection's session template: both answer in full, and
    /// each one's object stores are gone once it is.
    ///
    /// Setup: both tables are open and their stores' reads are held, so each
    /// statement stops at its first read of its table; the reads are let go
    /// only once both have started one, so both are in flight together.
    #[test]
    fn two_statements_at_once_each_answer_and_release_their_stores() {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", 3, 1);
        write_fox_table(&conn, "more", 5, 1);
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        conn.open_table_handle("docs").expect("open docs");
        conn.open_table_handle("more").expect("open more");
        // Providers are built in order: the catalog root, `docs`, `more`.
        assert_eq!(stores.built(), 3);
        let (docs_reads, more_reads) = (stores.reads_on(1), stores.reads_on(2));

        stores.hold_table_reads();
        let docs = query_in_background_with_collector(
            &conn,
            "SELECT count(title) FROM docs WHERE title LIKE '%fox%'",
            &QueryCancel::new(),
        );
        let more = query_in_background_with_collector(
            &conn,
            "SELECT count(title) FROM more WHERE title LIKE '%fox%'",
            &QueryCancel::new(),
        );
        wait_until("both statements read their table", || {
            stores.reads_on(1) > docs_reads && stores.reads_on(2) > more_reads
        });
        stores.release_reads();

        for (name, running, files) in [("docs", docs, 3), ("more", more, 5)] {
            let (result, collector) = running
                .recv_timeout(QUERY_DEADLINE)
                .expect("the statement returns");
            assert_eq!(fox_count(&result.expect(name)), files, "{name}");
            wait_until(&format!("{name}'s stores are removed"), || {
                collector.upgrade().is_none()
            });
        }
    }

    /// A statement cancelled while it plans, with its planning reads still
    /// under way, leaves no object store registered once it and its planning
    /// have stopped.
    #[test]
    fn a_statement_cancelled_while_planning_releases_its_object_stores() {
        let dir = many_file_table();
        let cache = tempfile::tempdir().expect("cache dir");
        let (conn, stores) = slow_cold_conn(dir.path(), cache.path());
        let cancel = QueryCancel::new();

        let running = query_in_background_with_collector(&conn, READ_EVERY_FILE, &cancel);
        wait_until("planning reads a sidecar", || stores.reads_of(SIDECAR) > 0);
        cancel.cancel();
        let (result, collector) = running
            .recv_timeout(CANCEL_RETURN_BOUND)
            .expect("the cancelled statement returns");
        assert!(
            matches!(result, Err(InfinoError::Cancelled(_))),
            "got {result:?}"
        );
        wait_until("the cancelled statement's stores are removed", || {
            collector.upgrade().is_none()
        });
    }

    /// An open table's freshness check moves to another thread only for a
    /// query its caller can cancel; either way it sees another connection's
    /// commit.
    #[test]
    fn only_a_cancellable_query_checks_its_table_on_another_thread() {
        let (writer, dir) = storage_conn();
        write_fox_table(&writer, "docs", 1, 1);
        let options = ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let conn = connect_with(dir.path().to_str().expect("utf8 path"), options).expect("connect");
        let rows = |cancel: Option<&QueryCancel>| {
            let sql = "SELECT title FROM docs";
            let before = OPENS_ON_POOL.get();
            let got = match cancel {
                Some(cancel) => conn.query_sql_cancellable(sql, cancel),
                None => conn.query_sql(sql),
            };
            let rows: usize = got.expect("query").iter().map(RecordBatch::num_rows).sum();
            (rows, OPENS_ON_POOL.get() - before)
        };
        let (first, opened) = rows(None);
        assert_eq!(opened, 1);
        assert_eq!(rows(None), (first, 0));
        assert_eq!(rows(Some(&QueryCancel::new())), (first, 1));

        writer
            .open_table("docs")
            .expect("open")
            .append(&build_title_batch(&["fox new"]), None)
            .expect("append");
        assert_eq!(rows(None), (first + 1, 0));
    }

    /// The open tables of one statement are checked for a newer commit side
    /// by side on an object store, with one read each: as many at once as one
    /// query may, and then the rest.
    #[test]
    fn a_statement_checks_its_tables_side_by_side() {
        const TABLES: usize = TABLE_READ_CONCURRENCY + 3;
        let (conn, dir) = storage_conn();
        let mut tables: Vec<String> = (0..TABLES).map(|t| format!("t{t}")).collect();
        for table in &tables {
            write_fox_table(&conn, table, 1, 2);
        }
        let cache = tempfile::tempdir().expect("cache dir");
        let options = ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let (conn, stores) = slow_cold_conn_with(dir.path(), cache.path(), options);
        let union = |tables: &[String]| {
            let reads: Vec<String> = tables
                .iter()
                .map(|t| format!("SELECT _id FROM {t}"))
                .collect();
            reads.join(" UNION ALL ")
        };
        let sql = format!("SELECT count(*) FROM ({})", union(&tables));
        let all = conn.query_sql(&sql).expect("warm");
        let rows = all[0].column(0).as_primitive::<Int64Type>().value(0);
        assert_eq!(rows, 2 * TABLES as i64);

        let before = stores.reads_of(POINTER_PATH);
        stores.hold_reads_of(POINTER_PATH);
        let running = query_in_background(&conn, &sql, &QueryCancel::new());
        wait_until("tables are being checked", || {
            stores.reads_of(POINTER_PATH) == before + TABLE_READ_CONCURRENCY
        });
        stores.release_reads();
        let (checked, _) = running.recv_timeout(CANCEL_RETURN_BOUND).expect("returns");
        assert_eq!(checked.expect("query"), all);
        assert_eq!(stores.reads_of(POINTER_PATH), before + TABLES);

        // A table that is not there is the same error as when it is alone.
        tables.insert(2, "missing".to_string());
        let error = conn.query_sql(&union(&tables)).expect_err("no such table");
        let alone = conn
            .query_sql("SELECT _id FROM missing")
            .expect_err("alone");
        assert_eq!(error.to_string(), alone.to_string());
    }

    /// The bounded-staleness window the freshness tests run under: short, so
    /// a test can wait it out.
    const STALENESS_WINDOW: Duration = Duration::from_millis(50);

    /// A count over two tables, whose freshness checks run side by side.
    const TWO_TABLES: &str =
        "SELECT count(*) FROM (SELECT _id FROM docs UNION ALL SELECT _id FROM more)";

    /// Under `consistency`, a cancel that fires while a query checks one open
    /// table, or two, for a newer manifest returns at once, with that pointer
    /// read still under way, and the table answers in full afterwards.
    fn cancel_while_checking_for_a_newer_manifest(consistency: Consistency) {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", 1, 1);
        write_fox_table(&conn, "more", 1, 1);
        let cache = tempfile::tempdir().expect("cache dir");
        let options = ConnectOptions::new().with_read_consistency(consistency);
        let (conn, stores) = slow_cold_conn_with(dir.path(), cache.path(), options);
        for (sql, count) in [("SELECT count(*) FROM docs", 1), (TWO_TABLES, 2)] {
            conn.query_sql(sql).expect("opens the tables");
            let cancel = QueryCancel::new();

            stores.hold_reads();
            // Past the window, the next query is due its freshness check.
            thread::sleep(STALENESS_WINDOW);
            let pointer_reads = stores.reads_of(POINTER_PATH);
            let running = query_in_background(&conn, sql, &cancel);
            wait_until("the query reads the pointer", || {
                stores.reads_of(POINTER_PATH) > pointer_reads
            });
            cancel_and_expect_cancelled(&cancel, &running);

            stores.release_reads();
            let rows = conn.query_sql(sql).expect("query after the cancel");
            assert_eq!(fox_count(&rows), count);
        }
    }

    /// Strong reads the pointer before every query.
    #[test]
    fn a_strong_query_cancelled_while_checking_for_a_newer_manifest_returns() {
        cancel_while_checking_for_a_newer_manifest(Consistency::Strong);
    }

    /// Bounded staleness reads it once the window has passed.
    #[test]
    fn a_bounded_query_cancelled_while_checking_for_a_newer_manifest_returns() {
        cancel_while_checking_for_a_newer_manifest(Consistency::BoundedStaleness(STALENESS_WINDOW));
    }

    /// A pointer read that fails while a Strong query checks for a newer
    /// manifest fails the query with that storage error, rather than serving
    /// the snapshot it has or reporting the table as missing.
    #[test]
    fn a_failed_freshness_check_fails_a_strong_query() {
        let (conn, dir) = storage_conn();
        write_fox_table(&conn, "docs", 1, 1);
        write_fox_table(&conn, "more", 1, 1);
        let faults = Arc::new(Mutex::new(Vec::<Arc<FaultStorage>>::new()));
        let wrapping = Arc::clone(&faults);
        let options = ConnectOptions::new()
            .with_read_consistency(Consistency::Strong)
            .with_storage_wrapper(move |inner| {
                let faulty = FaultStorage::wrap(inner);
                wrapping
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(Arc::clone(&faulty));
                faulty
            });
        let conn = connect_with(dir.path().to_str().expect("utf8 path"), options).expect("connect");
        conn.query_sql(TWO_TABLES).expect("opens the tables");

        faults
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .for_each(|f| f.fail(FaultOp::Get, POINTER_PATH, usize::MAX));
        for sql in ["SELECT count(*) FROM docs", TWO_TABLES] {
            let failed = conn.query_sql(sql).expect_err("the pointer read fails");
            assert!(matches!(failed, InfinoError::Io(_)), "got {failed:?}");
        }
    }

    /// Rows the CPU-bound cancel test counts: many seconds of work in a debug
    /// build if left alone, and still finite if a regression lets it run.
    const COUNTED_ROWS: u64 = 10_000_000_000;
    /// How long that query runs before the test cancels it.
    const EXECUTE_BEFORE_CANCEL: Duration = Duration::from_millis(200);

    /// A query with no read to wait on returns promptly when cancelled too: a
    /// count over generated rows returns `Cancelled` soon after the cancel
    /// instead of counting on. The call returns whichever phase the cancel
    /// lands in, planning on a slow runner or, usually, execution.
    #[test]
    fn a_query_cancelled_while_computing_stops() {
        let conn = connect("memory://").expect("connect");
        let cancel = QueryCancel::new();
        let sql = format!("SELECT count(*) FROM range({COUNTED_ROWS})");
        let running = query_in_background(&conn, &sql, &cancel);
        thread::sleep(EXECUTE_BEFORE_CANCEL);
        cancel_and_expect_cancelled(&cancel, &running);
    }

    // ---- whole-file downloads on a SQL scan ----

    /// Files in the download fixture, and rows in each: enough rows that a
    /// scan reads each file's data from storage, not from what the manifest
    /// carries for its open.
    const DOWNLOAD_FIXTURE_FILES: usize = 6;
    const ROWS_PER_DOWNLOAD_FILE: usize = 20_000;
    /// Bytes of random text in each row's `body`. The scan never reads
    /// `body`; it makes a whole file many times what the scan reads of it,
    /// as on a production table, where a query reads a few of many columns.
    const BODY_BYTES: usize = 256;
    /// Letters the bodies are drawn from.
    const BODY_ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
    /// Seed for the fixture's rows.
    const DOWNLOAD_FIXTURE_SEED: u64 = 7;
    /// A scan that reads `n` from every file; the filter keeps statistics
    /// from answering it.
    const SCAN_N: &str = "SELECT sum(n) FROM wide WHERE n % 7 = 3";
    /// Times the scan runs, each on a provider of its own as a query builds:
    /// the first reads what the scan needs, the rest find it in the cache,
    /// unless downloads have evicted it.
    const SCANS: usize = 4;
    /// How long the downloads the scans started may take to finish.
    const FILL_TIMEOUT: Duration = Duration::from_secs(30);
    /// The most of the table a scan by ranges may read, in percent. Each file
    /// costs about one smallest read (512 KiB) for `n` and later scans hit
    /// the cache: under a fifth of the table. Downloading costs the table at
    /// least once.
    const RANGE_READ_CEILING_PERCENT: u64 = 25;

    /// Write the `wide` table, one file per append, and return its size in
    /// superfile bytes.
    fn write_wide_table(dir: &Path) -> u64 {
        let conn = connect(dir.to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table("wide", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let mut next = xorshift(DOWNLOAD_FIXTURE_SEED);
        for _ in 0..DOWNLOAD_FIXTURE_FILES {
            // 32-bit values, so their sum cannot overflow.
            let n: Vec<i64> = (0..ROWS_PER_DOWNLOAD_FILE)
                .map(|_| (next() >> u32::BITS) as i64)
                .collect();
            // A letter from each byte of a random word: the bodies of one
            // file as one string, sliced into rows.
            let letters: String = (0..ROWS_PER_DOWNLOAD_FILE * BODY_BYTES / size_of::<u64>())
                .flat_map(|_| next().to_le_bytes())
                .map(|byte| char::from(BODY_ALPHABET[usize::from(byte) % BODY_ALPHABET.len()]))
                .collect();
            let body = LargeStringArray::from_iter_values(
                (0..ROWS_PER_DOWNLOAD_FILE)
                    .map(|row| &letters[row * BODY_BYTES..(row + 1) * BODY_BYTES]),
            );
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(n)), Arc::new(body)],
            )
            .expect("batch");
            table.append(&batch, None).expect("append");
        }
        table.local_handle().storage_bytes().expect("table size")
    }

    /// Connect to `dir` with an empty disk cache of `budget` bytes, run
    /// [`SCAN_N`] [`SCANS`] times, and give the downloads the scans started
    /// [`FILL_TIMEOUT`] to finish. Returns the bytes read from storage,
    /// downloads included.
    fn bytes_read_by_scans(dir: &Path, budget: u64) -> u64 {
        let cache = tempfile::tempdir().expect("cache dir");
        let conn = connect_with(
            dir.to_str().expect("utf8 path"),
            ConnectOptions::new()
                .with_cache_dir(cache.path())
                .with_cache_budget_bytes(budget),
        )
        .expect("connect");
        let table = conn.open_table("wide").expect("open");
        let opened = conn.usage_snapshot();
        for _ in 0..SCANS {
            conn.query_sql(SCAN_N).expect("scan");
        }
        // Not unwrapped: downloads on a cache too small for the table evict
        // one another and never settle, and the bytes read by the deadline
        // are what the caller checks.
        let _ = table.local_handle().wait_until_warm(FILL_TIMEOUT);
        let read = conn.usage_snapshot().since(&opened);
        read.get_bytes + read.bg_get_bytes
    }

    /// A scan downloads whole files into the disk cache only when the cache
    /// can hold the table. On a smaller cache the downloads would evict one
    /// another, each query downloading files again for the next to evict,
    /// so the scan reads only the ranges it needs and the cache keeps them.
    #[test]
    fn a_sql_scan_downloads_whole_files_only_when_the_cache_holds_the_table() {
        let dir = tempfile::tempdir().expect("tempdir");
        let table_bytes = write_wide_table(dir.path());

        let ranges_only = bytes_read_by_scans(dir.path(), table_bytes / 2);
        let downloaded = bytes_read_by_scans(dir.path(), table_bytes * 2);
        assert!(
            ranges_only * 100 < table_bytes * RANGE_READ_CEILING_PERCENT,
            "a cache smaller than its table keeps a scan to the ranges it reads: \
             {ranges_only} bytes read of a {table_bytes}-byte table"
        );
        assert!(
            downloaded >= table_bytes,
            "a cache that holds the table downloads every file the scan opened: \
             {downloaded} bytes read of a {table_bytes}-byte table"
        );
    }

    #[test]
    fn catalog_tables_apply_the_supertable_config() {
        // The `supertable` section of the layered config (`./infino.yaml` and
        // friends) reaches a table built through the catalog: without this the
        // documented keys were silently ignored on that path.
        let yaml = r#"
supertable:
  superfile_buffer_split_mb: 1024
  commit_threshold_size_mb: 7
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let budget = ConnectionMemoryBudget::from_budget_bytes(0);
        let opts = build_options(schema, vec![], vec![], None, budget, &cfg).expect("options");
        assert_eq!(opts.superfile_buffer_split_mb, 1024);
        assert_eq!(opts.commit_threshold_size_mb, 7);
        // The embedded defaults leave them at the shipped values.
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let budget = ConnectionMemoryBudget::from_budget_bytes(0);
        let default_cfg = Config::from_figment(Figment::new()).expect("defaults");
        let opts =
            build_options(schema, vec![], vec![], None, budget, &default_cfg).expect("options");
        assert_eq!(opts.superfile_buffer_split_mb, 64);
    }

    #[test]
    fn catalog_tables_do_not_take_storage_from_the_config() {
        // A host config can name a storage backend; the connection, not the
        // config, decides a catalog table's storage. A `memory://` table must
        // come out storage-less and cache-less, with the table knobs applied.
        let yaml = r#"
supertable:
  superfile_buffer_split_mb: 512
storage:
  backend: local_fs
  local_root: /nonexistent/infino-config-root
  disk_cache_root: /nonexistent/infino-config-cache
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let budget = ConnectionMemoryBudget::from_budget_bytes(0);
        let opts = build_options(schema, vec![], vec![], None, budget, &cfg).expect("options");
        assert!(
            opts.storage.is_none(),
            "memory table took the config's storage"
        );
        assert!(
            opts.disk_cache.is_none(),
            "memory table took the config's disk cache"
        );
        assert!(opts.metadata_disk_cache.is_none());
        assert_eq!(opts.superfile_buffer_split_mb, 512);
    }

    /// `sql` parsed as `query_sql` parses it.
    fn parsed_statement(sql: &str) -> DFStatement {
        read_only_statement(&SessionContext::new().state(), sql).expect("parses")
    }

    /// Which of a table's columns `sql` may name, or `None` when it may read
    /// them all.
    fn named(sql: &str) -> Option<Vec<&'static str>> {
        let columns = named_columns(&parsed_statement(sql), true)?;
        Some(
            [
                "a",
                "b",
                "k",
                "x",
                "y",
                "Mixed",
                "mixed",
                "x.y",
                "tags[]",
                "count",
                "select",
                "user",
                "current_user",
                "localtime",
                "now",
            ]
            .into_iter()
            .filter(|column| columns.iter().any(|name| name == *column))
            .collect(),
        )
    }

    #[test]
    fn a_statement_that_names_its_columns_reads_only_those() {
        assert_eq!(named("SELECT a FROM t WHERE b = 1"), Some(vec!["a", "b"]));
        assert_eq!(named("SELECT COUNT(*) FROM t"), Some(vec![]));
        // Quoted names keep their case; unquoted ones fold to lower case, as
        // the planner resolves them.
        assert_eq!(named(r#"SELECT "Mixed" FROM t"#), Some(vec!["Mixed"]));
        assert_eq!(named("SELECT MIXED FROM t"), Some(vec!["mixed"]));
        assert_eq!(
            named(r#"SELECT "x.y", "tags[]" FROM t"#),
            Some(vec!["x.y", "tags[]"])
        );
        // Each part of a dotted name may be a column, but not the whole.
        assert_eq!(named("SELECT x.y FROM t AS x"), Some(vec!["x", "y"]));
        // Columns named like keywords, and a function named like a column.
        assert_eq!(
            named(r#"SELECT "count" FROM t WHERE "select" > 1"#),
            Some(vec!["count", "select"])
        );
        assert_eq!(named("SELECT COUNT(a) FROM t"), Some(vec!["a"]));
        // A string names no column.
        assert_eq!(named("SELECT f('b') FROM t"), Some(vec![]));
        // A `USING` column.
        assert_eq!(
            named("SELECT a FROM t JOIN u USING (k)"),
            Some(vec!["a", "k"])
        );
        assert_eq!(
            named("SELECT a FROM t JOIN (u JOIN v USING (k)) ON t.a = u.b"),
            Some(vec!["a", "b", "k"])
        );
        // A `*` over a subquery selects what the subquery names.
        assert_eq!(named("SELECT * FROM (SELECT a FROM t) s"), Some(vec!["a"]));
        assert_eq!(
            named("WITH s AS (SELECT a, b FROM t) SELECT a FROM s"),
            Some(vec!["a", "b"])
        );
        assert_eq!(
            named("SELECT a FROM t WHERE EXISTS (SELECT b FROM u WHERE u.k = t.k)"),
            Some(vec!["a", "b", "k"])
        );
        assert_eq!(named("EXPLAIN SELECT a FROM t"), Some(vec!["a"]));
    }

    /// The parser reads a keyword such as `user` or `localtime` as a call
    /// with no parentheses, and the planner reads it as a column when no
    /// function goes by its name, so it names that column. A call with
    /// parentheses names no column.
    #[test]
    fn a_keyword_called_without_parentheses_names_a_column() {
        assert_eq!(
            named("SELECT a FROM t WHERE user = 'a'"),
            Some(vec!["a", "user"])
        );
        assert_eq!(
            named("SELECT user, COUNT(*) FROM t GROUP BY user"),
            Some(vec!["user"])
        );
        assert_eq!(named("SELECT localtime FROM t"), Some(vec!["localtime"]));
        assert_eq!(
            named("SELECT current_user FROM t"),
            Some(vec!["current_user"])
        );
        assert_eq!(named("SELECT now() FROM t"), Some(vec![]));
    }

    /// A statement that names a few columns answers as one that reads them all, over files older
    /// than the table's columns: names that differ only in case, a renamed column, a column added
    /// since, and a name written twice. A name the table lacks is an error.
    #[test]
    fn a_statement_over_a_few_columns_reads_what_one_over_all_does() {
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("rank", DataType::Int64, false),
            Field::new("Rank", DataType::Int64, false),
            Field::new("before", DataType::Int64, false),
        ]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let columns: Vec<ArrayRef> = [[1, 2, 3], [30, 20, 10], [7, 8, 9]]
            .map(|values| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef)
            .to_vec();
        let batch = RecordBatch::try_new(schema, columns).expect("batch");
        table.append(&batch, None).expect("append");
        let known = table
            .apply_schema(&SchemaPatch::new(vec![]), None)
            .expect("schema");
        table
            .apply_schema(
                &SchemaPatch::new(vec![
                    FieldPatch::named("after").with_id(known.fields()[2].id),
                    FieldPatch::named("added").with_type(DataType::Int64),
                ]),
                None,
            )
            .expect("rename and add");

        let text = |sql: &str| {
            let rows = conn.query_sql(sql).expect("rows");
            pretty_format_batches(&rows).expect("format").to_string()
        };
        for columns in [
            "rank",
            "\"Rank\"",
            "\"Rank\", rank",
            "after, added",
            "added, rank, after, \"Rank\"",
            "rank AS r, rank",
        ] {
            assert_eq!(
                text(&format!(
                    "SELECT {columns} FROM t WHERE rank > 1 ORDER BY rank"
                )),
                text(&format!(
                    "SELECT {columns} FROM (SELECT * FROM t) WHERE rank > 1 ORDER BY rank"
                )),
                "{columns}"
            );
        }
        for missing in ["before", "RANK_", "\"After\""] {
            assert!(
                conn.query_sql(&format!("SELECT {missing} FROM t")).is_err(),
                "{missing}"
            );
        }
    }

    #[test]
    fn a_statement_that_may_read_every_column_narrows_nothing() {
        for sql in [
            "SELECT * FROM t",
            "SELECT t.* FROM t",
            "SELECT * EXCLUDE (a) FROM t",
            "SELECT * FROM t JOIN (SELECT a FROM u) s ON t.a = s.a",
            "SELECT a FROM t UNION ALL SELECT * FROM u",
            "SELECT a FROM (SELECT * FROM t) s",
            "WITH s AS (SELECT * FROM t) SELECT a FROM s",
            "SELECT a FROM t WHERE EXISTS (SELECT * FROM u WHERE u.k = t.k)",
            "SELECT a FROM t NATURAL JOIN u",
            "SELECT a FROM t AS x(a, b)",
            "FROM t",
            "SELECT a FROM t |> WHERE a > 1",
            "EXPLAIN SELECT * FROM t",
            "SHOW TABLES",
        ] {
            assert_eq!(named(sql), None, "{sql}");
        }
    }

    /// The task a statement plans on carries the statement's stop, so the scan opens planning
    /// starts end with the statement when it is refused or cancelled.
    #[tokio::test]
    async fn planning_carries_the_statements_stop() {
        let stop = CancellationToken::new();
        let seen = stopping(Some(stop.clone()), async {
            spawn_for_statement(None, async { current_stop() })
                .await
                .expect("planned")
        })
        .await
        .expect("the planning task carries the statement's stop");
        assert!(!seen.is_cancelled(), "running, not stopped");
        stop.cancel();
        assert!(seen.is_cancelled(), "the statement's own stop");
    }

    /// Every scan footer a statement derives runs with the statement's stop: a query through a
    /// connection or through a table's own reader, and the predicate resolve of a DELETE, alone
    /// and inside the delete (an UPDATE resolves the same way). A task between the statement and
    /// its scan opens that did not carry the stop would leave those derives running on after a
    /// refusal.
    #[test]
    fn every_scan_footer_a_statement_derives_carries_its_stop() {
        // On disk: a delete needs durable storage.
        let dir = tempfile::tempdir().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        for name in ["by_connection", "by_reader", "by_resolve", "by_delete"] {
            create_fares(&conn, name);
            let table = conn.open_table(name).expect("open");
            let reader = table.local_handle().reader().expect("reader");
            let superfiles: Vec<_> = reader
                .manifest()
                .get_all_superfiles()
                .iter()
                .map(|entry| entry.superfile_id)
                .collect();
            derive_stops::watch(superfiles.iter().copied());
            match name {
                "by_reader" => {
                    reader
                        .query_sql("SELECT title FROM supertable WHERE fare > 1.0")
                        .expect("reader sql");
                }
                "by_resolve" => {
                    reader
                        .scan_ids_matching(col("fare").gt(lit(1.0)))
                        .expect("resolve");
                }
                "by_delete" => {
                    table.delete(col("fare").gt(lit(1.0))).expect("delete");
                }
                _ => {
                    conn.query_sql(&format!("SELECT title FROM {name} WHERE fare > 1.0"))
                        .expect("sql");
                }
            }
            let (with_stop, without) = derive_stops::of(&superfiles);
            assert!(
                with_stop + without > 0,
                "{name}: the statement derives its files' scan footers"
            );
            assert_eq!(
                without, 0,
                "{name}: every derive carries the statement's stop"
            );
        }
    }
}
