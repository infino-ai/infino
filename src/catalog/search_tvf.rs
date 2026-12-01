// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Catalog-level search table-valued functions.
//!
//! The single-table search TVFs (`bm25_search` / `bm25_search_prefix` /
//! `bm25_search_fields` / `vector_search` / `hybrid_search` / `token_match` / `exact_match`)
//! capture one supertable reader and take column-first arguments — they
//! bind to the lone `FROM supertable` provider. Under the catalog,
//! several tables share one session, so the TVF can't know which table
//! it targets from a bare column.
//!
//! These adapters add a **leading table-name argument**
//! (`bm25_search('users', 'body', 'q', 10)`): each resolves that table's
//! reader through the [`Connection`] at call time, then delegates the
//! remaining (column-first) arguments to the existing single-table
//! function. The table name is a catalog table (a string literal), not a
//! `FROM` alias — the TVF is a relation source, so joins / self-joins
//! compose on its output.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::{Arc, Mutex, PoisonError},
};

use arrow_schema::SchemaRef;
use datafusion::{
    catalog::{TableFunctionArgs, TableFunctionImpl, TableProvider},
    error::{DataFusionError, Result as DfResult},
    execution::context::SessionContext,
    logical_expr::Expr,
};

use super::Connection;
#[cfg(feature = "graph-index")]
use crate::supertable::query::exec::graph_exec::{GraphFunc, Traversal};
use crate::{
    InfinoError,
    error::capped_column_list,
    runtime_metrics::op_stats::{self, OpStatsCollector},
    superfile::fts::analysis::Analyzer,
    supertable::{
        error::QueryError,
        handle::SupertableReader,
        query::{
            exec::{
                common::{Arity, arg_to_string},
                fields_exec::{BM25_FIELDS_ARITY, BM25_FIELDS_UDTF, Bm25FieldsFunc},
                fts_exec::{
                    BM25_PREFIX_SEARCH_ARITY, BM25_PREFIX_UDTF, BM25_SEARCH_ARITY,
                    BM25_SEARCH_UDTF, Bm25PrefixFunc, Bm25SearchFunc,
                },
                hybrid_exec::{HYBRID_SEARCH_ARITY, HYBRID_SEARCH_UDTF, HybridSearchFunc},
                match_exec::{
                    EXACT_MATCH_ARITY, EXACT_MATCH_UDTF, ExactMatchFunc, TOKEN_MATCH_ARITY,
                    TOKEN_MATCH_UDTF, TokenMatchFunc,
                },
                vector_exec::{VECTOR_SEARCH_ARITY, VECTOR_SEARCH_UDTF, VectorSearchFunc},
            },
            text_match::{column_analyzers, register_text_match},
        },
        schema::sql_schema,
    },
};

/// Why the table a search names could not be opened, as a DataFusion error that
/// keeps its cause: a name that resolves to nothing is the caller's mistake (a
/// plan error); a storage or credential failure while opening it is not, and
/// crosses the plan typed.
fn open_table_error(name: &str, e: InfinoError) -> DataFusionError {
    let opening = |detail: &str| format!("opening table {name:?} for a search: {detail}");
    match e {
        InfinoError::NotFound(detail) => {
            DataFusionError::Plan(format!("search over unknown table {name:?}: {detail}"))
        }
        InfinoError::Io(detail) => QueryError::Store(opening(&detail)).into(),
        InfinoError::PermissionDenied(detail) => {
            QueryError::PermissionDenied(opening(&detail)).into()
        }
        other => QueryError::Internal(opening(&other.to_string())).into(),
    }
}

/// A resolved table's pinned snapshot: the reader the search kernels run
/// against plus its scalar schema (the TVF's output columns).
#[derive(Clone)]
struct ResolvedTable {
    reader: Arc<SupertableReader>,
    scalar_schema: SchemaRef,
}

/// The catalog tables one SQL statement reads, each counted once into its
/// op's `tables_read`. One set serves the statement's relations and every
/// search and graph function in it, so a table named in both places counts
/// once. A table is keyed by its connection as well as its name, because an
/// attached graph's edge table lives in another catalog and may share a name
/// with a table of this one.
pub(crate) struct TableReads {
    stats: Arc<OpStatsCollector>,
    seen: Mutex<HashSet<(usize, String)>>,
}

impl TableReads {
    pub(crate) fn new(stats: Arc<OpStatsCollector>) -> Self {
        Self {
            stats,
            seen: Mutex::new(HashSet::new()),
        }
    }

    /// Record that the statement read `name` of `conn`.
    pub(crate) fn record(&self, conn: &Connection, name: &str) {
        // The connection's shared state identifies its catalog: clones of
        // one connection share it, and it outlives the statement.
        let key = (Arc::as_ptr(&conn.inner) as usize, name.to_string());
        let first = self
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key);
        if first {
            self.stats.add_table_read();
        }
    }
}

/// Opens catalog tables by name (once per query) for the search TVFs.
/// Shared across the four TVF adapters registered for one query.
struct TableResolver {
    conn: Connection,
    cache: Mutex<HashMap<String, ResolvedTable>>,
    /// Per-query work collector, captured when the TVFs are registered —
    /// registration happens per query on the caller's thread inside
    /// `query_sql`, while resolution runs later on runtime threads where
    /// the scope's thread-local is invisible.
    op_stats: Option<Arc<OpStatsCollector>>,
    /// Where the statement counts the tables it reads; `None` when it
    /// counts none (no scope, or a statement that only describes tables).
    reads: Option<Arc<TableReads>>,
}

impl fmt::Debug for TableResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TableResolver").finish_non_exhaustive()
    }
}

impl TableResolver {
    fn new(conn: Connection, reads: Option<Arc<TableReads>>) -> Self {
        Self {
            conn,
            cache: Mutex::new(HashMap::new()),
            op_stats: op_stats::current(),
            reads,
        }
    }

    /// The names of the tables resolved so far in this query.
    fn resolved_names(&self) -> Vec<String> {
        self.cache
            .lock()
            .expect("resolver cache poisoned")
            .keys()
            .cloned()
            .collect()
    }

    /// Each FTS column of table `name` and its analyzer, or `None` when the
    /// catalog holds no such table.
    fn fts_analyzers(&self, name: &str) -> Option<HashMap<String, Analyzer>> {
        let table = self.resolve(name).ok()?;
        Some(
            table
                .reader
                .manifest()
                .fts_configs()
                .into_iter()
                .map(|config| (config.column, config.analyzer))
                .collect(),
        )
    }

    /// Resolve `name` to its pinned snapshot, opening + caching it on
    /// first use within this query.
    fn resolve(&self, name: &str) -> DfResult<ResolvedTable> {
        if let Some(t) = self
            .cache
            .lock()
            .expect("resolver cache poisoned")
            .get(name)
        {
            return Ok(t.clone());
        }
        let table = self
            .conn
            .open_table_handle(name)
            .map_err(|e| open_table_error(name, e))?;
        // `reader()` applies the read-consistency freshness check itself (and,
        // under Strong, fails rather than serving a stale snapshot), so there
        // is no separate `ensure_fresh` call here. A failure is classified
        // like the open's, so a table purged in between is an unknown table
        // here too, not a separate `NotFound`.
        let mut reader = table
            .reader()
            .map_err(|e| open_table_error(name, InfinoError::from(e)))?;
        // The mint ran on a runtime thread where the scope's thread-local
        // is invisible; hand it the collector captured at registration.
        reader.op_stats = self.op_stats.clone();
        let resolved = ResolvedTable {
            // Stored shape: search TVF output columns resolve against
            // what Parquet actually holds (index-only FTS columns are
            // not projectable). Built from this reader's own snapshot, so a
            // schema change landing after `reader()` cannot name columns the
            // reader lacks, and with field ids kept out of the plan.
            scalar_schema: sql_schema(reader.manifest().stored_schema()),
            reader: Arc::new(reader),
        };
        self.cache
            .lock()
            .expect("resolver cache poisoned")
            .insert(name.to_string(), resolved.clone());
        // Count each table once per query.
        if let Some(reads) = &self.reads {
            reads.record(&self.conn, name);
        }
        Ok(resolved)
    }

    /// Pop the leading table-name argument and resolve it, returning the
    /// snapshot, the name as written, and the remaining (column-first) args
    /// for the inner TVF.
    fn split_leading<'a>(
        &self,
        args: &'a [Expr],
        fn_name: &str,
    ) -> DfResult<(ResolvedTable, String, &'a [Expr])> {
        let first = args.first().ok_or_else(|| {
            DataFusionError::Plan(format!(
                "{fn_name} expects a leading table-name argument: \
                 {fn_name}('table', ...)"
            ))
        })?;
        let name = arg_to_string(first, &format!("{fn_name} table"))?;
        let resolved = self.resolve(&name)?;
        Ok((resolved, name, &args[1..]))
    }

    /// [`split_leading`](Self::split_leading), then the remaining arguments
    /// checked against `arity` in the form the caller wrote: with the table
    /// counted. Left to the single-table function, the count would leave the
    /// table out ("expects 5 arguments (text_col, ...), got 4" for a call
    /// that passed five), which reads as if the leading table were the
    /// mistake. The refusal names the table's indexed columns of the kind
    /// the function takes, the arguments a wrong count most often left out.
    fn split_checked<'a>(
        &self,
        args: &'a [Expr],
        fn_name: &str,
        arity: Arity,
        takes: IndexedColumns,
    ) -> DfResult<(ResolvedTable, &'a [Expr])> {
        let (table, table_name, rest) = self.split_leading(args, fn_name)?;
        if arity.takes(rest.len()) {
            return Ok((table, rest));
        }
        // The first column argument, when it reads as a name, ranks a list
        // past the cap closest first.
        let written = rest
            .first()
            .and_then(|e| arg_to_string(e, fn_name).ok())
            .unwrap_or_default();
        let listed = |kind: &str, columns: Vec<String>| {
            let names: Vec<&str> = columns.iter().map(String::as_str).collect();
            let list = if names.is_empty() {
                "none".to_string()
            } else {
                // A wide table's list would otherwise run past the cap on
                // an error message and be cut mid-list.
                capped_column_list(&names, &written)
            };
            format!("{kind} columns: {list}")
        };
        let manifest = table.reader.manifest();
        let full_text = || {
            listed(
                "full-text",
                manifest
                    .fts_configs()
                    .into_iter()
                    .map(|c| c.column)
                    .collect(),
            )
        };
        let vector = || {
            listed(
                "vector",
                manifest
                    .vector_configs()
                    .into_iter()
                    .map(|c| c.column)
                    .collect(),
            )
        };
        let columns = match takes {
            IndexedColumns::FullText => full_text(),
            IndexedColumns::Vector => vector(),
            IndexedColumns::Both => format!("{}; {}", full_text(), vector()),
        };
        Err(DataFusionError::Plan(format!(
            "{}; table {table_name:?} has {columns}",
            arity.expects(fn_name, rest.len(), &["table"]),
        )))
    }
}

/// The indexed columns a search function takes, so a refusal names only the
/// columns the call could have meant: a `vector_search` has no use for the
/// full-text ones.
#[derive(Debug, Clone, Copy)]
enum IndexedColumns {
    /// `bm25_search`, `bm25_search_prefix`, `bm25_search_fields`,
    /// `token_match`, `exact_match`.
    FullText,
    /// `vector_search`.
    Vector,
    /// `hybrid_search`.
    Both,
}

/// Register the catalog search TVFs (table-name-first form) on `ctx`,
/// resolving tables through `conn` and counting each into `reads`.
/// `tables` are the tables the statement names as relations.
pub(crate) fn register_search_tvfs(
    ctx: &SessionContext,
    conn: Connection,
    reads: Option<Arc<TableReads>>,
    tables: Vec<String>,
) {
    let resolver = Arc::new(TableResolver::new(conn, reads));
    // `text_match`, the token match as a WHERE predicate, beside the
    // table functions it stands in for. A call is bound to its column's
    // analyzer through the statement's relations and the tables its search
    // functions read, which are resolved before the plan is simplified.
    let analyzers = Arc::clone(&resolver);
    register_text_match(
        ctx,
        Some(column_analyzers(move || {
            let mut names = tables.clone();
            for name in analyzers.resolved_names() {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            names
                .into_iter()
                .filter_map(|name| {
                    let columns = analyzers.fts_analyzers(&name)?;
                    Some((name, columns))
                })
                .collect()
        })),
    );
    ctx.register_udtf(
        BM25_SEARCH_UDTF,
        Arc::new(Bm25SearchCatalogFunc {
            resolver: Arc::clone(&resolver),
        }),
    );
    ctx.register_udtf(
        BM25_FIELDS_UDTF,
        Arc::new(Bm25FieldsCatalogFunc {
            resolver: Arc::clone(&resolver),
        }),
    );
    ctx.register_udtf(
        BM25_PREFIX_UDTF,
        Arc::new(Bm25PrefixCatalogFunc {
            resolver: Arc::clone(&resolver),
        }),
    );
    ctx.register_udtf(
        VECTOR_SEARCH_UDTF,
        Arc::new(VectorSearchCatalogFunc {
            resolver: Arc::clone(&resolver),
        }),
    );
    ctx.register_udtf(
        TOKEN_MATCH_UDTF,
        Arc::new(TokenMatchCatalogFunc {
            resolver: Arc::clone(&resolver),
        }),
    );
    ctx.register_udtf(
        EXACT_MATCH_UDTF,
        Arc::new(ExactMatchCatalogFunc {
            resolver: Arc::clone(&resolver),
        }),
    );
    ctx.register_udtf(
        HYBRID_SEARCH_UDTF,
        Arc::new(HybridSearchCatalogFunc { resolver }),
    );
}

/// Register `graph_walk` / `graph_rank` on `ctx`: the rows of a table of
/// `tables` within some hops of seed rows, walked over the edge table of
/// `graph`. Without `edge_table` the functions take the edge table's name
/// first (`graph_walk('edges', table, seed_table, seed_ids, hops, k)`),
/// like every search function names its table; with it they take
/// `(table, seed_table, seed_ids, hops, k)` over that one edge table — the
/// form a graph attached from another catalog is served in
/// (`Connection::attach_graph`), where the edge table is not one the
/// statement could name. Under one catalog `graph` and `tables` are the
/// same connection. Each table a walk opens is counted into `reads`.
#[cfg(feature = "graph-index")]
pub(crate) fn register_graph_tvfs(
    ctx: &SessionContext,
    graph: Connection,
    tables: Connection,
    edge_table: Option<String>,
    reads: Option<Arc<TableReads>>,
) {
    let graph = Arc::new(TableResolver::new(graph, reads.clone()));
    let tables = Arc::new(TableResolver::new(tables, reads));
    for traversal in [Traversal::Walk, Traversal::Rank] {
        ctx.register_udtf(
            traversal.name(),
            Arc::new(GraphCatalogFunc {
                graph: Arc::clone(&graph),
                tables: Arc::clone(&tables),
                edge_table: edge_table.clone(),
                traversal,
            }),
        );
    }
}

#[cfg(feature = "graph-index")]
#[derive(Debug)]
struct GraphCatalogFunc {
    /// Resolves the edge table.
    graph: Arc<TableResolver>,
    /// Resolves the table whose rows a walk returns.
    tables: Arc<TableResolver>,
    /// The edge table, when fixed at registration; else the leading argument.
    edge_table: Option<String>,
    traversal: Traversal,
}

#[cfg(feature = "graph-index")]
impl TableFunctionImpl for GraphCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let name = self.traversal.name();
        let (edges, rest) = match &self.edge_table {
            Some(edge_table) => (self.graph.resolve(edge_table)?, args.exprs()),
            None => {
                let (edges, _, rest) = self.graph.split_leading(args.exprs(), name)?;
                (edges, rest)
            }
        };
        let first = rest.first().ok_or_else(|| {
            DataFusionError::Plan(format!(
                "{name} expects the table whose rows to return: {name}('table', ...)"
            ))
        })?;
        let target_name = arg_to_string(first, &format!("{name} table"))?;
        let target = self.tables.resolve(&target_name)?;

        GraphFunc::new(
            edges.reader,
            target.reader,
            target_name,
            target.scalar_schema,
            self.traversal,
        )
        .call_with_args(TableFunctionArgs::new(&rest[1..], args.session()))
    }
}

#[derive(Debug)]
struct Bm25SearchCatalogFunc {
    resolver: Arc<TableResolver>,
}
impl TableFunctionImpl for Bm25SearchCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (t, rest) = self.resolver.split_checked(
            args.exprs(),
            BM25_SEARCH_UDTF,
            BM25_SEARCH_ARITY,
            IndexedColumns::FullText,
        )?;

        Bm25SearchFunc::new(t.reader, t.scalar_schema)
            .call_with_args(TableFunctionArgs::new(rest, args.session()))
    }
}

#[derive(Debug)]
struct Bm25FieldsCatalogFunc {
    resolver: Arc<TableResolver>,
}
impl TableFunctionImpl for Bm25FieldsCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (t, rest) = self.resolver.split_checked(
            args.exprs(),
            BM25_FIELDS_UDTF,
            BM25_FIELDS_ARITY,
            IndexedColumns::FullText,
        )?;

        Bm25FieldsFunc::new(t.reader, t.scalar_schema)
            .call_with_args(TableFunctionArgs::new(rest, args.session()))
    }
}

#[derive(Debug)]
struct Bm25PrefixCatalogFunc {
    resolver: Arc<TableResolver>,
}
impl TableFunctionImpl for Bm25PrefixCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (t, rest) = self.resolver.split_checked(
            args.exprs(),
            BM25_PREFIX_UDTF,
            BM25_PREFIX_SEARCH_ARITY,
            IndexedColumns::FullText,
        )?;

        Bm25PrefixFunc::new(t.reader, t.scalar_schema)
            .call_with_args(TableFunctionArgs::new(rest, args.session()))
    }
}

#[derive(Debug)]
struct VectorSearchCatalogFunc {
    resolver: Arc<TableResolver>,
}
impl TableFunctionImpl for VectorSearchCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (t, rest) = self.resolver.split_checked(
            args.exprs(),
            VECTOR_SEARCH_UDTF,
            VECTOR_SEARCH_ARITY,
            IndexedColumns::Vector,
        )?;

        VectorSearchFunc::new(t.reader, t.scalar_schema)
            .call_with_args(TableFunctionArgs::new(rest, args.session()))
    }
}

#[derive(Debug)]
struct HybridSearchCatalogFunc {
    resolver: Arc<TableResolver>,
}
impl TableFunctionImpl for HybridSearchCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (t, rest) = self.resolver.split_checked(
            args.exprs(),
            HYBRID_SEARCH_UDTF,
            HYBRID_SEARCH_ARITY,
            IndexedColumns::Both,
        )?;

        HybridSearchFunc::new(t.reader, t.scalar_schema)
            .call_with_args(TableFunctionArgs::new(rest, args.session()))
    }
}

#[derive(Debug)]
struct TokenMatchCatalogFunc {
    resolver: Arc<TableResolver>,
}
impl TableFunctionImpl for TokenMatchCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (t, rest) = self.resolver.split_checked(
            args.exprs(),
            TOKEN_MATCH_UDTF,
            TOKEN_MATCH_ARITY,
            IndexedColumns::FullText,
        )?;

        TokenMatchFunc::new(t.reader, t.scalar_schema)
            .call_with_args(TableFunctionArgs::new(rest, args.session()))
    }
}

#[derive(Debug)]
struct ExactMatchCatalogFunc {
    resolver: Arc<TableResolver>,
}
impl TableFunctionImpl for ExactMatchCatalogFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let (t, rest) = self.resolver.split_checked(
            args.exprs(),
            EXACT_MATCH_UDTF,
            EXACT_MATCH_ARITY,
            IndexedColumns::FullText,
        )?;

        ExactMatchFunc::new(t.reader, t.scalar_schema)
            .call_with_args(TableFunctionArgs::new(rest, args.session()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::datafusion_error;

    /// Only a table name that resolves to nothing is the caller's mistake. A
    /// table that exists but failed to open is ours, and keeps its cause.
    #[test]
    fn a_search_over_a_table_that_failed_to_open_keeps_its_cause() {
        let public = |e| datafusion_error(&open_table_error("docs", e));
        assert!(matches!(
            public(InfinoError::NotFound("docs".into())),
            InfinoError::Query(_)
        ));
        assert!(matches!(
            public(InfinoError::Io("bucket timed out".into())),
            InfinoError::Io(_)
        ));
        assert!(matches!(
            public(InfinoError::PermissionDenied("refused".into())),
            InfinoError::PermissionDenied(_)
        ));
        assert!(matches!(
            public(InfinoError::Backend("manifest list unreadable".into())),
            InfinoError::Backend(_)
        ));
    }
}
