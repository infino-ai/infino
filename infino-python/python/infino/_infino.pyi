from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeAlias, TypedDict

from pyarrow import RecordBatch, Schema, Table as ArrowTable

Metric: TypeAlias = Literal["cosine", "l2sq", "l2", "negdot", "dot"]
BoolMode: TypeAlias = Literal["or", "and"]

class FieldClause(TypedDict):
    query: str
    fields: Sequence[str]

FieldClauseSpec: TypeAlias = FieldClause | tuple[str, Sequence[str]]
# How much a reindex repairs: "auto" gives each superfile the cheapest repair
# that makes it current; "rewrite" brings layouts current and leaves superfiles
# whose terms are stale (reported); "reanalyze" re-tokenizes every stale
# superfile from its stored text.
ReindexMode: TypeAlias = Literal["auto", "rewrite", "reanalyze"]
ColdFetchMode: TypeAlias = Literal[
    "hybrid_with_prefetch",
    "range_only",
    "lazy_foreground_with_background_fill",
]

# Inputs `append` / `update` coerce to Arrow under the table's declared
# schema. A pandas `DataFrame` is also accepted at runtime but is omitted
# here deliberately: typing it would couple these stubs to pandas' optional
# type information. For a statically-typed path, convert with
# `pyarrow.Table.from_pandas(df)`.
RowData: TypeAlias = RecordBatch | ArrowTable | Sequence[Mapping[str, Any]]
# A `str` key, or a `(scope, seq)` tuple for the `seq`th commit of writer `scope`.
IdempotencyToken: TypeAlias = str | tuple[str, int]

def connect(
    uri: str,
    *,
    storage_options: Mapping[str, str] | None = ...,
    cache_dir: str | None = ...,
    cache_budget_bytes: int | None = ...,
    connection_memory_budget_bytes: int | None = ...,
    cold_fetch_mode: ColdFetchMode | None = ...,
    validate: bool | None = ...,
    api_key: str | None = ...,
    request_timeout: float | None = ...,
    allow_http: bool | None = ...,
) -> Connection: ...

def bench_serve_tcp(
    data_path: str,
    table: str,
    col: str,
    addr: str,
    cache_bytes: int,
    id_col: str = ...,
) -> None:
    """EXPERIMENTAL benchmark serve mode (raw-TCP). Blocks forever serving the
    given table. Not a production server (no auth/TLS/durability). When
    ``id_col`` is non-empty, that scalar int64 column is projected and returned
    as the result id (dataset id, 8-byte LE); otherwise the engine ``_id``
    (16-byte)."""

def bench_serve_build_tcp(
    data_path: str,
    table: str,
    col: str,
    id_col: str,
    addr: str,
    cache_bytes: int,
) -> None:
    """EXPERIMENTAL build+serve mode (raw-TCP, opcode-tagged wire). Blocks
    forever while a client drives create/append/optimize/search over TCP, so
    build and serve can run on a machine separate from the driving client. Not a
    production server (no auth/TLS/durability). Search returns the dataset id
    (8-byte LE), mapped from the engine ``_id`` by an in-memory table built at
    optimize; ``id_col`` names the dataset id column to store."""

class InfinoError(Exception):
    """Base class for infino's errors. Catch it to handle any infino failure."""

class ConnectionMemoryBudgetError(InfinoError):
    """Raised when an ingest or query would exceed the connection's memory budget
    (set via ``connect(connection_memory_budget_bytes=...)``). Recoverable: catch
    it and back off, e.g. narrow the query, split the ingest, or raise the budget."""

class ConflictError(InfinoError):
    """Raised when a concurrent writer won the commit race and the engine's own
    retries were exhausted. Recoverable: nothing partial is visible, so catch it,
    back off, and reissue the append / update / delete."""

class UnavailableError(InfinoError):
    """Raised when the hosted service could not be reached or did not answer in
    time: a connection that failed or broke, a request past its
    ``request_timeout``, or a 502, 503 or 504. Recoverable: the same request may
    succeed later. A write that timed out may still have been committed, so
    check before reissuing it."""

class SchemaError(ValueError):
    """Raised when the schema refuses a write: a batch whose types disagree with
    the table, a row document the mapper cannot map, or a schema change the table
    will not take. ``kind`` names the cause (``TypeMismatch``,
    ``FieldCapExceeded``, ``SchemaConflict``, …) for code that has to tell one
    from another; ``str(e)`` is the message, which names the column, cap or
    version at fault and is written to be read rather than matched on.

    Based on ``ValueError``, which is what every schema refusal raised before it
    had a class of its own, so existing ``except ValueError`` keeps working."""

    kind: str

class AlreadyRunningError(InfinoError):
    """Raised by ``reindex`` when an ``optimize`` or another reindex already holds
    the table. Recoverable: nothing was changed, so catch it and try again once
    the other run has finished."""

class Connection:
    def create_database(self) -> None: ...
    def create_table(self, name: str, schema: Schema, indexes: IndexSpec) -> Table: ...
    def open_table(self, name: str) -> Table: ...
    # The schema document (fields with ids, types, nullability, indexes; the
    # field cap; `schema_id`). With `patch`, a dict in the same shape, merge it
    # into the schema — creating the table when there is none — and return
    # the document afterwards; `expected_schema_id` is a compare-and-set.
    def schema(
        self,
        name: str,
        patch: dict[str, Any] | None = None,
        expected_schema_id: int | None = None,
    ) -> dict[str, Any]: ...
    def drop_table(self, name: str, purge: bool = True) -> None: ...
    def list_tables(self) -> list[str]: ...
    def query_sql(self, sql: str) -> ArrowTable: ...
    # --- Preview operations of Infino Cloud ---
    # Experimental: the signatures may change. Each is available on an Infino
    # Cloud connection only and raises `NotImplementedError` on a local one.
    #
    # Each returns the parsed JSON body of the service's answer for that
    # route, unchanged: a field the service left out is absent (not None),
    # and since the routes are in preview an answer may carry fields that
    # are not described here. The fields known today are those of the
    # matching response type in the Rust crate's `infino::hosted` module.
    #
    # The agent operations (`find` to `graph_facts`) need the agent APIs
    # enabled on the account; until then the service answers 403, raised as
    # `RuntimeError` with `server returned 403` in the message.
    #
    # The lines of a full-text-indexed column that hold `literal`. `rerank`
    # is `{"question": ..., "k": ...}`.
    def find(
        self,
        table: str,
        field: str,
        literal: str,
        *,
        projection: list[str] | None = None,
        group_by: str | None = None,
        line_base: str | None = None,
        ignore_case: bool | None = None,
        limit: int | None = None,
        rerank: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    # Whether `rows`, which `statement` returned, answer `question`.
    def validate(
        self,
        table: str,
        field: str,
        statement: str,
        rows: list[dict[str, Any]],
        question: str | None = None,
    ) -> dict[str, Any]: ...
    # Every join among two to eight tables, each as a predicate for `ON`.
    def join_keys(self, tables: list[str]) -> dict[str, Any]: ...
    # One table's card: schema with index roles, statistics, sample rows.
    # A table with no card yet raises `KeyError`.
    def table_card(
        self,
        table: str,
        *,
        tier: str | None = None,
        question: str | None = None,
        whole: int | None = None,
        families: int | None = None,
        pattern: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]: ...
    # Several tables' cards rendered as one text for a prompt.
    def prompt_cards(
        self,
        tables: list[str],
        *,
        tier: str | None = None,
        question: str | None = None,
        overview: bool | None = None,
    ) -> dict[str, Any]: ...
    # The service's retrieval sub-agent: the facts that answer `question`.
    # Each call runs a model loop billed to the account.
    def sub_agent(
        self,
        question: str,
        *,
        table: str | None = None,
        tables: list[str] | None = None,
        projection: list[str] | None = None,
        k: int | None = None,
        answer: bool | None = None,
        context: str | None = None,
        facts: list[dict[str, Any]] | None = None,
        include_transcript: bool | None = None,
        max_turns: int | None = None,
        max_wall_secs: int | None = None,
        playbook: str | None = None,
    ) -> dict[str, Any]: ...
    # The rows of other tables that `rows` of `table` point at. Returns
    # results only where the service has a graph for the database.
    def graph_expand(
        self,
        table: str,
        rows: list[dict[str, Any]],
        query: str | None = None,
        statement: str | None = None,
    ) -> dict[str, Any]: ...
    # One SQL statement over `facts`. Returns rows only where the service
    # has a graph for the database.
    def graph_facts(self, sql: str) -> dict[str, Any]: ...
    # Start a load of the files at `request["source"]` into a table.
    # `request` is in the service's shape; only `source` is required.
    def load(self, request: dict[str, Any]) -> dict[str, Any]: ...
    def load_status(self, table: str) -> dict[str, Any]: ...
    def load_plan_status(self, plan: str) -> dict[str, Any]: ...
    # Cancels a running load (returns the service's answer) or clears one
    # that ended (the service answers with no body: None).
    def cancel_load(self, table: str) -> dict[str, Any] | None: ...
    # Run a sync pass now on a table loaded with `sync`.
    def sync(self, table: str, dry_run: bool = False) -> dict[str, Any]: ...

class IndexSpec:
    def __init__(self) -> None: ...
    # `stopwords="english"` drops the very common words from both the index
    # and queries; `stemmer="english"` folds inflections onto one term, so a
    # search for one finds the others. Both are off by default and recorded
    # with the table — they decide what is in the index, and there is no
    # migration: changing either means re-ingesting from the source text.
    # With `stored=False` that text is never kept, so the combination is
    # permanent.
    # `positions=True` records token positions, which exact phrase queries
    # ('"climate policy"') need; off by default because positions roughly
    # double the column's index footprint.
    # `stored=False` declares an index-only column: searchable, but the raw
    # text is never kept, so it cannot be selected, projected, or filtered on.
    # `k1` / `b` are the column's BM25 similarity parameters (defaults 1.2 and
    # 0.75); pass both or neither. The stored score bounds are built with them.
    # `analyzer` names the base tokenizer: `"standard"` (the default) splits
    # the text into lowercased words; `"keyword"` keeps each value as one
    # whole term, case and all; `"pattern"` splits at every run of
    # characters outside [A-Za-z0-9_] and lowercases, as Lucene's pattern
    # tokenizer with its default `\W+` does, so `www.Example.com` is `www`,
    # `example`, `com`; `"split_by_non_alpha"`, for log text, splits at every
    # ASCII character outside [A-Za-z0-9], underscore included, and
    # lowercases ASCII letters, as ClickHouse's `splitByNonAlpha` does, so
    # `send_email` holds `email`; `"json_path"`, for a column of JSON
    # documents, indexes every node under its path so that `json_contains`,
    # `json_get_str(...) = / IN / LIKE 'prefix%'` and
    # `text_match(json_get_str(...), ...)` read only the rows it names, and
    # also holds the `standard` words of the whole text. `keyword`,
    # `pattern`, `split_by_non_alpha` and `json_path` take no stopwords or
    # stemmer.
    # The three analysis options are keyword-only and come after `b`, so
    # existing positional calls keep their meaning.
    def fts(
        self,
        column: str,
        analyzer: str | None = None,
        stored: bool = True,
        k1: float | None = None,
        b: float | None = None,
        *,
        stopwords: str | None = None,
        stemmer: str | None = None,
        positions: bool = False,
    ) -> IndexSpec: ...
    # `dim` must be in [16, 4096]; out-of-range raises at `create_table`.
    def vector(self, column: str, dim: int, metric: Metric) -> IndexSpec: ...
    # Stores the paths of a text column of JSON documents as typed columns in
    # every superfile, for SQL ranges and aggregates over `json_get_*`. With a
    # `json_path` full-text index on the same column, a field of it is also
    # searchable by name (`doc.answer.comment`) in `bm25_search`. `cap`
    # (default 1,024) is the most paths each superfile types; `create_table`
    # refuses 0 and anything over 16,384.
    def json_paths(self, column: str, cap: int | None = None) -> IndexSpec: ...

class Table:
    # With `idempotency_token`, an append the table already holds returns
    # without appending again.
    def append(
        self, data: RowData, *, idempotency_token: IdempotencyToken | None = None
    ) -> None: ...
    # `append`, naming the source the rows came from; the name becomes part of
    # the superfile's object key. Not available on a hosted table.
    def append_named(
        self,
        data: RowData,
        source_name: str,
        *,
        idempotency_token: IdempotencyToken | None = None,
    ) -> None: ...
    # `{"status": "committed", "manifest_id", "committed_ms", "seq"}`,
    # `{"status": "absent"}`, or `{"status": "expired"}`.
    def idempotency_token_status(
        self, token: IdempotencyToken, since_ms: int
    ) -> dict[str, Any]: ...
    # `k1` / `b` override the columns' declared parameters for this search
    # only; pass both or neither. Results stay exact — only pruning power is
    # traded — and nothing is rebuilt. Not yet applied over a hosted
    # (https://) connection, which scores with the column's declared values.
    def bm25_search(
        self,
        column: str,
        query: str,
        k: int,
        mode: BoolMode | None = ...,
        projection: Sequence[str] | None = ...,
        *,
        k1: float | None = ...,
        b: float | None = ...,
    ) -> ArrowTable: ...
    # BM25 over several FTS columns, scored best fields: each clause scores a
    # row by its best column (largest weight * BM25 among its fields), and the
    # row's score is the sum over the clauses it matches. `clauses` holds
    # {"query": str, "fields": [str]} dicts or (query, fields) pairs; `mode`
    # decides whether a row must match any clause ("or") or every clause
    # ("and"); `weights` multiplies each named column's scores.
    def bm25_search_fields(
        self,
        clauses: Sequence[FieldClauseSpec],
        k: int,
        mode: BoolMode | None = ...,
        weights: Mapping[str, float] | None = ...,
        projection: Sequence[str] | None = ...,
    ) -> ArrowTable: ...
    def vector_search(
        self,
        column: str,
        query: Sequence[float],
        k: int,
        filter_column: str | None = ...,
        filter_query: str | None = ...,
        filter_mode: BoolMode | None = ...,
        projection: Sequence[str] | None = ...,
    ) -> ArrowTable: ...
    def vector_search_ids(
        self,
        column: str,
        query: Sequence[float],
        k: int,
    ) -> Any:
        """Top-k engine ``_id`` keys as a numpy ``uint8`` array of shape
        ``[k, 16]`` (big-endian). Lean marshalling for concurrent search: the
        only GIL-held step is the array creation. Use ``vector_search`` for
        Arrow rows or projections."""
    def token_match(
        self,
        column: str,
        query: str,
        mode: BoolMode | None = ...,
        projection: Sequence[str] | None = ...,
    ) -> ArrowTable: ...
    def exact_match(
        self,
        column: str,
        value: str,
        projection: Sequence[str] | None = ...,
    ) -> ArrowTable: ...
    def sorted_search(
        self,
        column: str,
        k: int,
        projection: Sequence[str] | None = ...,
        *,
        descending: bool = ...,
    ) -> ArrowTable: ...
    def count(
        self,
        column: str,
        query: str,
        mode: BoolMode | None = ...,
    ) -> int: ...
    def count_where(self, predicates: Sequence[str]) -> list[int]: ...
    def value_counts(self, column: str) -> ArrowTable: ...
    def hybrid_search(
        self,
        text_column: str,
        text_query: str,
        vector_column: str,
        vector_query: Sequence[float],
        k: int,
        mode: BoolMode | None = ...,
        projection: Sequence[str] | None = ...,
    ) -> ArrowTable: ...
    def delete(self, predicate: str) -> MutationStats: ...
    def update(self, predicate: str, new_rows: RowData) -> MutationStats: ...
    def optimize(self, settings: OptimizeOptions | None = ...) -> None: ...
    def gc(self, grace_secs: float) -> GcReport: ...
    # Repairs every superfile whose full-text index is behind what this engine
    # writes; rows, their order and their `_id`s are unchanged. All three
    # reindex calls raise `ValueError` on a `memory://` or hosted table, which
    # has no storage of its own to repair; `reindex` raises `AlreadyRunningError`
    # while an `optimize` or another reindex holds the table.
    def reindex(self, options: ReindexOptions | None = ...) -> ReindexReport: ...
    def reindex_plan(self, options: ReindexOptions | None = ...) -> list[PlannedRepair]: ...
    def index_staleness(self, options: ReindexOptions | None = ...) -> StalenessReport: ...
    def schema(self) -> Schema: ...

class MutationStats:
    @property
    def matched(self) -> int: ...
    @property
    def n_tombstoned(self) -> int: ...
    @property
    def n_not_found(self) -> int: ...
    def __repr__(self) -> str: ...

class GcReport:
    @property
    def bytes_freed(self) -> int: ...
    @property
    def objects_deleted(self) -> int: ...
    @property
    def objects_skipped_live(self) -> int: ...
    @property
    def objects_skipped_too_new(self) -> int: ...
    @property
    def delete_errors(self) -> int: ...
    def __repr__(self) -> str: ...

class OptimizeOptions:
    def __init__(
        self,
        *,
        max_merge_input_mb: int | None = ...,
        min_fill_percent: int | None = ...,
        target_superfile_size_mb: int | None = ...,
        stale_seal_timeout_ms: int | None = ...,
        recalibrate: Literal["auto", "force", "skip"] | None = ...,
        # Deprecated: old name of `max_merge_input_mb`; honoured when that is absent.
        max_memory_mb: int | None = ...,
    ) -> None: ...

class ReindexOptions:
    def __init__(
        self,
        *,
        mode: ReindexMode | None = ...,
        stale_seal_timeout_ms: int | None = ...,
    ) -> None: ...

class ReindexReport:
    @property
    def rewritten(self) -> int: ...
    @property
    def already_current(self) -> int: ...
    @property
    def awaiting_reanalysis(self) -> int: ...
    @property
    def held_by_another_run(self) -> int: ...
    @property
    def unrepairable_columns(self) -> list[str]: ...
    @property
    def inconsistent_footers(self) -> list[str]: ...
    def __repr__(self) -> str: ...

class StalenessReport:
    @property
    def superfiles(self) -> int: ...
    @property
    def needing_rewrite(self) -> int: ...
    @property
    def awaiting_reanalysis(self) -> int: ...
    @property
    def bytes_to_rewrite(self) -> int: ...
    @property
    def unrepairable_columns(self) -> list[str]: ...
    @property
    def inconsistent_footers(self) -> list[str]: ...
    @property
    def is_current(self) -> bool: ...
    def __repr__(self) -> str: ...

class PlannedRepair:
    @property
    def superfile_id(self) -> str: ...
    # Never "auto": the plan has already resolved it per superfile.
    @property
    def mode(self) -> Literal["rewrite", "reanalyze"]: ...
    @property
    def live_bytes(self) -> int: ...
    def __repr__(self) -> str: ...
