<p align="center">
  <a href="https://infino.ai"><img src="docs/assets/readme/logo.png" alt="Infino" width="200"></a>
</p>

<h3 align="center">Full-text, vector, hybrid and SQL search over one copy of your data.</h3>

<p align="center">
  No servers. The index is plain Parquet, on object storage or your own disk.<br>
  <a href="#benchmarks"><b>2× faster than Lucene.</b></a>
</p>

<p align="center">
  <code>pip install infino</code> · <code>npm i @infino-ai/infino</code> · <code>cargo add infino</code> · <a href="https://github.com/infino-ai/infino-mcp">MCP server for agents</a>
</p>

<p align="center">
  <a href="https://github.com/infino-ai/infino/stargazers"><img src="https://img.shields.io/github/stars/infino-ai/infino?style=flat" alt="GitHub stars"></a>
  <a href="https://crates.io/crates/infino"><img src="https://img.shields.io/crates/v/infino.svg" alt="Crates.io"></a>
  <a href="https://pypi.org/project/infino/"><img src="https://img.shields.io/pypi/v/infino.svg" alt="PyPI"></a>
  <a href="https://www.npmjs.com/package/@infino-ai/infino"><img src="https://img.shields.io/npm/v/@infino-ai/infino.svg" alt="npm"></a>
  <a href="https://github.com/infino-ai/infino/actions/workflows/ci.yml"><img src="https://github.com/infino-ai/infino/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/infino-ai/infino/commits/main"><img src="https://img.shields.io/github/commit-activity/w/infino-ai/infino" alt="Commit activity"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://infino.ai/parquet/#try"><b>Try it live</b></a> ·
  <a href="https://infino.ai/docs">Docs</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://github.com/infino-ai/infino/discussions">Discussions</a>
</p>

---

[![Keyword, vector and hybrid search over one Parquet table in the Infino playground](docs/assets/readme/playground.gif)](https://infino.ai/parquet/#try)

<p align="center"><sub>Keyword, vector and hybrid search over 45,012 arXiv abstracts in one Parquet table. <a href="https://infino.ai/parquet/#try">Try it in your browser</a>, no install and no account.</sub></p>

> ⭐ **If Infino looks useful, star the repo.** It is how other developers find it, and how you hear about new releases.

## Why Infino

- **Faster than Lucene.** Each query picks its own BM25 algorithm (WAND, Block-Max WAND,
  MaxScore, stored counts or bitsets), and every one is tested against brute-force BM25.
- **One copy of your data.** The full-text and vector indexes live *inside* ordinary Parquet
  files. DuckDB, pyarrow and DataFusion open the same files as normal tables.
- **Runs on object storage.** Tables live on local disk, S3, GCS or Azure and can be far larger
  than RAM: a query reads byte ranges, and a local cache answers repeats in 125 µs.
- **Search is SQL.** `bm25_search`, `vector_search` and `hybrid_search` are SQL tables, so
  you can filter, join and aggregate search results in a single statement.
- **No servers.** It is a library: no daemon, no cluster, no lock service. Readers never block
  writers.
- **Vectors without a RAM bill.** 1-bit IVF codes paged from object storage, recall@10 of 0.992
  at 1M rows. HNSW and flat modes are there when you want them.

## Quickstart

```sh
pip install infino              # or: npm install @infino-ai/infino, cargo add infino
```

```python
import infino
import pyarrow as pa

def embed(text):
    # Stand-in for a real model such as all-MiniLM-L6-v2.
    v = [0.0] * 16
    v[len(text) % 16] = 1.0
    return v

db = infino.connect("memory://")  # or a local path, s3://, gs://

docs = db.create_table(
    "docs",
    pa.schema([
        pa.field("body", pa.large_utf8(), nullable=False),
        pa.field("embedding", pa.list_(pa.float32(), 16), nullable=False),
    ]),
    infino.IndexSpec().fts("body").vector("embedding", 16, "cosine"),
)
texts = ["disk full on the build server", "rotate the logs to free disk space", "the login page times out"]
docs.append([{"body": t, "embedding": embed(t)} for t in texts])

# Keyword + vector in one call, one fused ranking.
hits = docs.hybrid_search("body", "disk full", "embedding", embed("disk full"), k=3,
                          projection=["body", "score"])
for hit in hits.to_pylist():
    print(f"{hit['score']:.4f}  {hit['body']}")

# Every search is also a SQL table: filter it, join it, aggregate it.
rows = db.query_sql("""
    SELECT body, score FROM bm25_search('docs', 'body', 'disk', 10)
    WHERE  body LIKE '%server%'
""")
print(rows.to_pylist())
```

It prints:

```text
0.0328  disk full on the build server
0.0320  rotate the logs to free disk space
0.0161  the login page times out
[{'body': 'disk full on the build server', 'score': 0.21363800764083862}]
```

Swap `memory://` for an `s3://` bucket and the same code runs against object storage.
Rust and Node.js examples are in [examples/](examples/) and
[infino-node/examples/](infino-node/examples/).

## Search is a SQL table

Take the question *"how many errors last night mention 'disk full' or look like a capacity
incident, which service had them, and which team owns it?"* It needs a keyword search, a
semantic search, two filters, a join, a count and a group. Search engines, vector databases
and warehouses split that into several calls that your code stitches together. In Infino, it
is one statement:

```sql
SELECT   o.team, h.service, count(*) AS hits    -- how many, which team, which service
FROM     hybrid_search(                         -- keyword + vector, fused by RRF
           'logs', 'body', 'disk full',         --   mentions "disk full"
           'embedding', :q, 1000                --   or looks like a capacity incident
         ) AS h
JOIN     owners o ON o.service = h.service      -- who owns it
WHERE    h.level = 'error'                      -- errors
  AND    h.ts > now() - interval '24 hours'     -- last night
GROUP BY o.team, h.service
ORDER BY hits DESC;
```

- The search functions are `bm25_search`, `bm25_search_fields`, `vector_search`,
  `hybrid_search`, `token_match` and `exact_match`. Each returns a ranked relation with a
  `score` column. `:q` above is the question's embedding.
- The whole statement reads one pinned snapshot, so concurrent writes never tear a result.
- SQL runs on [Apache DataFusion](https://datafusion.apache.org/). Infino adds its own index
  lookups underneath: when a `WHERE` clause hits an indexed column, only the matching rows
  are decoded (21.9 ms → 1.44 ms on an unsorted key at 1M rows).
- Graph search joins the same statement: with the Rust `graph-index` feature (off by default),
  `graph_walk` and `graph_rank` return the rows within some hops of seed rows over an edge
  table.

Run it with `db.query_sql(...)` in Python, `conn.query_sql(...)` in Rust, or from the
[CLI](https://github.com/infino-ai/infino-cli). The [SQL reference](https://infino.ai/docs/sql-reference)
lists every function and argument.

## Built for agents

One SQL statement in place of a chain of tool calls means fewer round trips and fewer tokens.
Keep an agent's memory, its corpora and its transcripts in one table, and recall them by
keyword, meaning or SQL, in memory or on object storage.

- [**infino-mcp**](https://github.com/infino-ai/infino-mcp): keyword, semantic, hybrid and SQL
  retrieval for any MCP client (Claude Code, Claude Desktop, Cursor, VS Code). Local embedding
  model, read-only by default. `npm i @infino-ai/mcp-server`, or from the MCP Registry.
- [**code-context**](https://github.com/infino-ai/code-context): index a repository and search
  it from your coding agent.
- [**infino-cli**](https://github.com/infino-ai/infino-cli): the same tables from your shell.
- [**infino-analytics**](https://github.com/infino-ai/infino-analytics): a reference kit for
  analytics products and a conversational agent over Infino tables.

## Benchmarks

Full-text top-k latency relative to Lucene, on [Search Benchmark, the Game](https://infino-ai.github.io/search-benchmark-game/full/)
([reproduce](https://github.com/infino-ai/search-benchmark-game)):

![Full-text latency relative to Lucene, Search Benchmark the Game](docs/assets/readme/compare-fts.svg)

Vector search against vector databases and Lucene-based services, on [VectorDBBench](https://vdbbench-viewer-q6unoyyhua-uc.a.run.app/results)
([reproduce](https://github.com/infino-ai/retrievalbench)):

![Vector search p99 vs vector databases, VectorDBBench Cohere 1M](docs/assets/readme/compare-vdb.svg)

SQL against search engines, Elasticsearch included, on [ClickBench](https://benchmark.clickhouse.com/#system=-&type=+sac&machine=+c6a.4xlarge&cluster_size=-&opensource=-&hardware=+c&tuned=+n&metric=hot&queries=-)
([reproduce](https://github.com/infino-ai/retrievalbench)):

![SQL vs search engines, ClickBench vCPU-seconds per query](docs/assets/readme/compare-sql-search.svg)

Infino on its own, warm p50 with the tables on object storage:

| | 1M docs | 10M docs |
|---|---|---|
| BM25 top-10, including row fetch | 125 µs | 2 ms |
| Vector top-10 (recall@10 0.992 at 1M) | 591 µs | 5 ms |
| SQL, metadata → crosstab shapes | 186 µs – 7.6 ms | 260 µs – 75 ms |

[docs/performance.md](docs/performance.md) has every chart, cold numbers, the vector index
modes, analytic engines, embedded vector libraries and the command that reproduces each one.

## Infino and Lucene

Lucene is the engine inside Elasticsearch, OpenSearch and Solr. Infino does the same job, an
in-process library you index into and search, with a different storage design:

| | Lucene | Infino |
|---|---|---|
| Index format | Segment files only Lucene reads | Parquet with the indexes inside; any Parquet reader opens it |
| Storage | Local disk, replicated per shard | Local disk or S3, GCS, Azure, with a byte-range cache |
| Full-text | BM25 with Block-Max WAND | BM25; WAND, Block-Max WAND, MaxScore, counts or bitsets per query |
| Vectors | HNSW per segment, in memory | 1-bit IVF paged from object storage; HNSW and flat optional |
| SQL | None (Elasticsearch translates a dialect to its DSL) | Full SQL on DataFusion, search as table functions |
| Runtime | Java | Rust, with Python and Node.js bindings |

Lucene still has features Infino lacks: fuzzy matching, highlighting, geo queries and a wider
set of language analyzers. [Open a feature request](https://github.com/infino-ai/infino/issues/new)
for the one you need.

**Already on OpenSearch?** [opensearch-infino](https://github.com/infino-ai/opensearch-infino)
is an Apache-2.0 plugin that replaces Lucene in each shard with an Infino table. Index, bulk,
search, aggregations and Dashboards work unchanged, the data lives on local disk or object
storage, and the same indices answer SQL. It installs into released OpenSearch versions, with
no fork.

## How it works

![Your app queries Infino, which caches in RAM and on disk over Parquet on object storage](docs/assets/readme/one-parquet-copy.svg)

- Each write produces one Parquet file with the BM25 and vector indexes inside it.
- A query turns into a short list of byte ranges. On object storage that is a few HTTP range
  requests, cached locally for the next query.
- A commit writes new immutable files and swaps a manifest atomically. Readers keep the
  version they opened, so they never wait on a writer or see half a commit.
- `optimize()` compacts the table and sizes the vector index to one setting,
  `target_recall: 0.99`.

[How Infino works](docs/architecture/how-it-works.md) covers the query-time scorer choice, the
vector funnel and commits in detail.

## Limitations

Each one is a deliberate trade; [Tradeoffs](https://infino.ai/docs/tradeoffs) has the
workarounds.

- **Append-only, not an OLTP store.** Updates are delete plus insert, and there are no
  cross-table transactions. Keep high-rate mutations in your OLTP database.
- **One writer per table**, like Lucene's one `IndexWriter` per index. Readers are unlimited.
  For many writers, use one table per tenant or source.
- **Write through Infino.** Any Parquet reader can read the files, but a tool that rewrites
  them drops the indexes.
- **Linux and macOS.** No Windows builds yet; use WSL2 or Infino Cloud.
- **A library, not a server.** No daemon or REST endpoint.
  [Infino Cloud](https://infino.ai/docs/cloud) runs the same engine as a managed service with
  the same API: change the `connect` target to move.

The crate is 0.x: breaking changes ship only in a new minor release, checked against
`public-api.txt` before every release ([versioning](docs/versioning.md)).

## Documentation

- [infino.ai/docs](https://infino.ai/docs): [quickstart](https://infino.ai/docs/quickstart),
  [core concepts](https://infino.ai/docs/core-concepts), [search](https://infino.ai/docs/guides/search),
  [SQL reference](https://infino.ai/docs/sql-reference), [agent memory](https://infino.ai/docs/use-cases/agent-memory),
  [storage](https://infino.ai/docs/guides/storage) and [Parquet interop](https://infino.ai/docs/guides/parquet-interop).
  The source is in [infino-ai/docs](https://github.com/infino-ai/docs).
- API references: [docs.rs/infino](https://docs.rs/infino), [Python](infino-python/),
  [Node.js](infino-node/).
- In this repo: [FAQ](docs/faq.md), [how Infino compares](docs/comparisons.md),
  [performance](docs/performance.md), [how it works](docs/architecture/how-it-works.md) and the
  [architecture overview](docs/architecture/overview.md), [superfile format](docs/architecture/superfile.md)
  and [supertable layer](docs/architecture/supertable.md).

## Community

Questions, ideas and things you've built go in [Discussions](https://github.com/infino-ai/infino/discussions);
bugs and feature requests in [issues](https://github.com/infino-ai/infino/issues). Contributions are
welcome: start with [CONTRIBUTING.md](CONTRIBUTING.md).

<a href="https://github.com/infino-ai/infino/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=infino-ai/infino" alt="Contributors" />
</a>

## Development

```sh
git clone git@github.com:infino-ai/infino.git && cd infino
cargo build
cargo run --example demo
make ci                # gates before a PR
make readme-charts     # regenerate the charts
```

Infino installs the [mimalloc](https://github.com/microsoft/mimalloc) global allocator by
default. If your process already sets one, turn it off:
`infino = { version = "0.13", default-features = false }`.

MSRV 1.95. Python and Node.js version on their own SemVer lines ([docs/versioning.md](docs/versioning.md)).
Licensed [Apache-2.0](LICENSE).
