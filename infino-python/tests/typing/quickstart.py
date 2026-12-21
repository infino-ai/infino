"""Type-check sample for the infino stubs (checked under `mypy --strict`).

Not executed — its job is to fail the type-check gate if the published
stubs drift from the surface or lose their `Literal` constraints. The
`type: ignore` lines double as assertions: `warn_unused_ignores` (part of
`--strict`) fails the run if mypy stops flagging the rejected values, i.e.
if a `Literal` silently widens to plain `str`.
"""

from typing import Any

import pyarrow as pa

import infino


def quickstart() -> None:
    db: infino.Connection = infino.connect("memory://")

    schema = pa.schema(
        [
            pa.field("title", pa.large_utf8(), nullable=False),
            pa.field("body", pa.large_utf8(), nullable=False),
        ]
    )
    # Every per-column FTS option the runtime accepts must type-check.
    spec = infino.IndexSpec().fts("title").fts("body", stored=False)
    docs: infino.Table = db.create_table("docs", schema, spec)

    docs.append(
        [
            {"title": "the quick brown fox", "body": "jumps over the fence"},
            {"title": "a lazy dog", "body": "sleeps in the sun"},
        ]
    )

    docs.append_named([{"title": "a named batch", "body": "from one source"}], "crawler")

    hits = docs.bm25_search("title", "fox", k=10, mode="and")
    names: list[str] = hits.column_names

    # The BM25 pair: declared per column, and overridable per search.
    tuned = db.create_table(
        "tuned",
        schema,
        infino.IndexSpec().fts("title", k1=1.4, b=0.6),
    )
    retuned = tuned.bm25_search("title", "fox", k=10, k1=1.2, b=0.75)
    _ = retuned.column_names

    counts = db.query_sql("SELECT COUNT(*) AS n FROM docs")
    tables: list[str] = db.list_tables()
    _ = (names, counts, tables)


def vectors() -> None:
    db = infino.connect("memory://")
    schema = pa.schema([pa.field("emb", pa.list_(pa.float32(), 16), nullable=False)])
    spec = infino.IndexSpec().vector("emb", 16, "cosine")
    vecs: infino.Table = db.create_table("vecs", schema, spec)
    vecs.vector_search("emb", [0.0] * 16, k=5)
    vecs.vector_search(
        "emb",
        [0.0] * 16,
        k=5,
        filter_column="title",
        filter_query="fox",
        filter_mode="and",
    )


def mutations() -> None:
    db = infino.connect("./data")
    docs = db.open_table("docs")
    stats: infino.MutationStats = docs.delete("title = 'spam'")
    matched: int = stats.matched
    docs.update("title = 'draft'", [{"title": "published"}])
    docs.optimize(infino.OptimizeOptions(min_fill_percent=50))
    _ = matched


def repairs() -> None:
    docs = infino.connect("./data").open_table("docs")
    staleness: infino.StalenessReport = docs.index_staleness()
    current: bool = staleness.is_current
    plan: list[infino.PlannedRepair] = docs.reindex_plan(
        infino.ReindexOptions(mode="rewrite", stale_seal_timeout_ms=60_000)
    )
    report: infino.ReindexReport = docs.reindex(infino.ReindexOptions(mode="reanalyze"))
    unrepairable: list[str] = report.unrepairable_columns
    _ = (current, [p.superfile_id for p in plan], unrepairable)


def hosted_preview() -> None:
    db = infino.connect("https://api.example.com/mydb", api_key="ik_example")
    found: dict[str, Any] = db.find("code", "content", "x1", projection=["path"], limit=2)
    verdict: dict[str, Any] = db.validate("code", "content", "SELECT 1", [{"path": "a"}], "q")
    keys: dict[str, Any] = db.join_keys(["logs", "issues"])
    card: dict[str, Any] = db.table_card("issues", tier="enriched", limit=5)
    cards: dict[str, Any] = db.prompt_cards(["issues", "logs"], overview=True)
    answer: dict[str, Any] = db.sub_agent("why?", table="logs", k=2)
    reached: dict[str, Any] = db.graph_expand("issues", [{"_id": "1"}], query="q")
    facts: dict[str, Any] = db.graph_facts("SELECT subject FROM facts")
    load: dict[str, Any] = db.load({"source": {"kind": "prefix", "prefix": "staged/"}})
    status: dict[str, Any] = db.load_status("t")
    plan: dict[str, Any] = db.load_plan_status("plan-1")
    cancelled: dict[str, Any] | None = db.cancel_load("t")
    synced: dict[str, Any] = db.sync("t", dry_run=True)
    db.find("code", "content", "x1", limit="2")  # type: ignore[arg-type]
    _ = (found, verdict, keys, card, cards, answer, reached, facts, load, status, plan)
    _ = (cancelled, synced)


def rejects_invalid_literals() -> None:
    db = infino.connect("memory://")
    schema = pa.schema([pa.field("emb", pa.list_(pa.float32(), 16), nullable=False)])
    db.create_table(
        "vecs",
        schema,
        infino.IndexSpec().vector("emb", 16, "euclidean"),  # type: ignore[arg-type]
    )
    db.create_table("docs", schema, infino.IndexSpec()).bm25_search(
        "emb", "q", k=1, mode="xor"  # type: ignore[arg-type]
    )
    db.create_table(
        "vecs2", schema, infino.IndexSpec().vector("emb", 16, "cosine")
    ).vector_search(
        "emb",
        [0.0] * 16,
        k=1,
        filter_column="title",
        filter_query="fox",
        filter_mode="nand",  # type: ignore[arg-type]
    )
    infino.connect("memory://", cold_fetch_mode="warp_speed")  # type: ignore[arg-type]
    infino.ReindexOptions(mode="rebuild")  # type: ignore[arg-type]
