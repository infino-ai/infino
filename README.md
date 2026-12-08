<p align="center">
  <a href="https://infino.ai"><img src="docs/assets/readme/logo.png" alt="Infino" width="200"></a>
</p>

<h3 align="center">Full-text, vector, hybrid and SQL search over one copy of your data.</h3>

<p align="center">
  No servers. The index is plain Parquet, on object storage or your own disk.<br>
  <a href="#benchmarks"><b>2× faster than Lucene.</b></a> Tested at a trillion rows.
</p>

<p align="center">
  <code>pip install infino</code> · <code>npm i @infino-ai/infino</code> · <code>cargo add infino</code> · <a href="https://github.com/infino-ai/infino-mcp">MCP server for agents</a>
</p>

<p align="center">
  <a href="https://pepy.tech/projects/infino"><img src="https://img.shields.io/pepy/dt/infino?label=pypi%20downloads" alt="PyPI downloads"></a>
  <a href="https://www.npmjs.com/package/@infino-ai/infino"><img src="https://img.shields.io/npm/dt/@infino-ai/infino?label=npm%20downloads" alt="npm downloads"></a>
  <a href="https://www.npmjs.com/package/@infino-ai/mcp-server"><img src="https://img.shields.io/npm/dt/@infino-ai/mcp-server?label=mcp%20downloads" alt="MCP server downloads"></a>
  <a href="https://github.com/infino-ai/infino/actions/workflows/ci.yml"><img src="https://github.com/infino-ai/infino/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/infino-ai/infino/commits/main"><img src="https://img.shields.io/github/commit-activity/w/infino-ai/infino" alt="Commit activity"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="#try-it"><b>Try it live</b></a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#search-is-a-sql-table">Search in SQL</a> ·
  <a href="#built-for-agents">For agents</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#infino-vs-lucene">vs Lucene</a> ·
  <a href="https://infino.ai/docs">Docs</a> ·
  <a href="#community">Community</a>
</p>

---

<p align="center" id="try-it">
  <a name="try-it"></a>
  <a href="https://infino.ai/parquet/#try"><img src="https://img.shields.io/badge/Try%20it%20online-E36D2C?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Try it online" height="36"></a>
  &nbsp;&nbsp;
  <a href="https://colab.research.google.com/github/infino-ai/infino/blob/main/infino-python/examples/quickstart/01_quickstart.ipynb"><img src="https://img.shields.io/badge/Open%20in%20Colab-E36D2C?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" height="36"></a>
</p>

<p align="center"><sub>Keyword, vector and hybrid search over 45,012 arXiv abstracts in one Parquet table, live in your browser. Or run the quickstart in Colab and change the code yourself.</sub></p>

<p align="center">
  <a href="https://infino.ai/parquet/#try"><img src="docs/assets/readme/playground.gif" alt="Keyword, vector and hybrid search over one Parquet table in the Infino playground" width="800"></a>
</p>

> ⭐ **Star Infino to follow along: 3 releases a week since launch, and every star helps other developers find it.**

## Why Infino

- **2× faster than Lucene.** Each query picks the fastest exact BM25 algorithm for its shape
  (WAND, Block-Max WAND, MaxScore or bitsets), and every one is checked against brute-force BM25.
- **Vector search faster than Milvus and Pinecone.** 1.1 ms p99 on VectorDBBench, against 2.0 ms
  for Zilliz Cloud (managed Milvus) and 13.7 ms for Pinecone.
- **Tested at a trillion rows.** Full-text and SQL search over 1 trillion Wikipedia pageviews,
  straight from object storage.
- **Search is just SQL, and lean.** `bm25_search`, `vector_search` and `hybrid_search` are tables:
  filter, join and aggregate results in one statement. On ClickBench it uses 13× less compute per
  query than Elasticsearch.
- **One copy of your data.** The indexes live inside ordinary Parquet files, so DuckDB, pyarrow
  and DataFusion read the same files you search.
- **Bigger than RAM, straight from S3.** Tables live on S3, GCS, Azure or local disk. Queries
  fetch only the byte ranges they need, and repeats answer from cache in 125 µs.
- **Nothing to operate.** A library, not a cluster: no daemon, no lock service, and readers never
  wait on writers.

## Quickstart

Run it in your browser, nothing to install:

<a href="https://colab.research.google.com/github/infino-ai/infino/blob/main/infino-python/examples/quickstart/01_quickstart.ipynb"><img src="https://img.shields.io/badge/Open%20in%20Colab-E36D2C?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" height="36"></a>

Or install it locally:

```sh
pip install infino sentence-transformers   # or: npm install @infino-ai/infino, cargo add infino
```

```python
import infino, pyarrow as pa
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")  # small: 384 dims, runs on CPU
embed = lambda text: model.encode(text, normalize_embeddings=True).tolist()

db = infino.connect("memory://")  # or a local path, s3://, gs://
movies = db.create_table(
    "movies",
    pa.schema([("title", pa.large_string()), ("year", pa.int64()), ("genre", pa.large_string()),
               ("plot", pa.large_string()), ("embedding", pa.list_(pa.float32(), 384))]),
    infino.IndexSpec().fts("plot").vector("embedding", 384, "cosine"),
)
rows = [
    ("Alien", 1979, "horror", "a crew in deep space is hunted by a deadly creature"),
    ("Interstellar", 2014, "sci-fi", "astronauts cross a wormhole in space to save humanity"),
    ("Gravity", 2013, "sci-fi", "an astronaut is stranded in space after debris hits her shuttle"),
    ("The Martian", 2015, "sci-fi", "an astronaut stranded on mars must survive alone"),
    ("Jaws", 1975, "horror", "a giant shark hunts swimmers off a beach town"),
    ("Finding Nemo", 2003, "animation", "a clownfish crosses the ocean to find his son"),
]
movies.append([dict(title=t, year=y, genre=g, plot=p, embedding=embed(p)) for t, y, g, p in rows])

# Keyword search matches words; vector search matches meaning.
for q in ["lost at sea", "monster on a spaceship"]:
    kw = movies.bm25_search("plot", q, k=2, projection=["title"]).to_pylist()
    vec = movies.vector_search("embedding", embed(q), k=2, projection=["title"]).to_pylist()
    print(q, "| keyword:", [r["title"] for r in kw], "| meaning:", [r["title"] for r in vec])

# Keyword + vector in one call, one fused ranking.
q = "stranded astronaut"
hits = movies.hybrid_search("plot", q, "embedding", embed(q), k=3, projection=["title", "year"])
for hit in hits.to_pylist(): print(hit)

# Search results are a SQL table: filter, group and aggregate them in one statement.
print(db.query_sql("""
    SELECT genre, count(*) AS movies, min(year) AS earliest
    FROM bm25_search('movies', 'plot', 'space hunted stranded', 10)
    GROUP BY genre ORDER BY movies DESC
""").to_pylist())
```

It prints:

```text
lost at sea | keyword: [] | meaning: ['Finding Nemo', 'Jaws']
monster on a spaceship | keyword: ['The Martian', 'Jaws'] | meaning: ['Alien', 'Interstellar']
{'title': 'The Martian', 'year': 2015}
{'title': 'Gravity', 'year': 2013}
{'title': 'Interstellar', 'year': 2014}
[{'genre': 'sci-fi', 'movies': 3, 'earliest': 2013}, {'genre': 'horror', 'movies': 1, 'earliest': 1979}]
```

Swap `memory://` for an `s3://` bucket and the same code runs against object storage.
Rust and Node.js examples are in [examples/](examples/) and
[infino-node/examples/](infino-node/examples/).

## Search is a SQL table

Every search in Infino is a table you can filter, join and aggregate. One SQL statement replaces
the search engine, the vector database, the warehouse and the glue code between them.

| The question needs | The usual stack | Infino |
|---|---|---|
| Keyword search | A search engine | `bm25_search` |
| Search by meaning | A vector database | `vector_search` |
| Both, in one ranking | Merge code in your app | `hybrid_search`, fused by RRF |
| Filters, joins, counts | A warehouse, fed by a pipeline | The same SQL statement |
| One consistent answer | Three systems, three refresh lags | One pinned snapshot |

Take *"how many errors last night mention 'disk full' or look like a capacity incident, which
service had them, and which team owns it?"* That is a keyword search, a semantic search, two
filters, a join, a count and a group. In Infino, it is one statement:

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

`:q` is the question's embedding. And it is fast, not just convenient:

- **The indexes work under the SQL.** SQL runs on [Apache DataFusion](https://datafusion.apache.org/),
  and Infino answers indexed `WHERE` clauses from its own indexes, so only matching rows are
  decoded: 21.9 ms → 1.44 ms on an unsorted key at 1M rows.
- **13× less compute than Elasticsearch** per query on ClickBench, the standard analytics benchmark.
- **Six search functions:** `bm25_search`, `bm25_search_fields` (one query over several text
  columns), `vector_search`, `hybrid_search`, `token_match` and `exact_match`. Each returns
  rows with a `score` column.
- **Graph search joins in too.** With the Rust `graph-index` feature (off by default),
  `graph_walk` and `graph_rank` return the rows within some hops of seed rows over an edge table.

Run it with `db.query_sql(...)` in Python, `conn.query_sql(...)` in Rust, or from the
[CLI](https://github.com/infino-ai/infino-cli). The [SQL reference](https://infino.ai/docs/sql-reference)
lists every function and argument.

## Built for agents

Agents ask compound questions. With Infino, one SQL tool call answers a question that would
otherwise be a chain of search, filter and join calls: fewer round trips, fewer tokens. Keep an
agent's memory, corpora and transcripts in one table, and recall them by keyword, meaning or SQL,
in memory or on object storage.

- [**infino-mcp**](https://github.com/infino-ai/infino-mcp): keyword, semantic, hybrid and SQL
  retrieval for any MCP client (Claude Code, Claude Desktop, Cursor, VS Code). Local embedding
  model, read-only by default. `npm i @infino-ai/mcp-server`, or from the MCP Registry.
- [**supergrep**](https://github.com/infino-ai/supergrep): code search for coding agents such as
  Claude Code. `find`, ranked `search` and SQL over an Infino index of your repositories, so
  agents find answers faster and at lower cost.
- [**hermes-infino**](https://github.com/infino-ai/hermes-infino): a
  [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that keeps memory,
  conversations, traces and skills in Infino tables and gives each turn the context it needs,
  shared across a team of agents.
- [**infino-cli**](https://github.com/infino-ai/infino-cli): the same tables from your shell, with
  SQL, full-text and vector search against a path or a bucket.
- [**infino-analytics**](https://github.com/infino-ai/infino-analytics): a reference kit for
  analytics products and a conversational agent over Infino tables.

## Benchmarks

Three public benchmarks, one per kind of search, each with the steps to reproduce it.

**Full-text: 2× faster than Lucene.** Top-k latency relative to Lucene on
[Search Benchmark, the Game](https://infino-ai.github.io/search-benchmark-game/full/)
([reproduce](https://github.com/infino-ai/search-benchmark-game)):

![Full-text latency relative to Lucene, Search Benchmark the Game](docs/assets/readme/compare-fts.svg)

**Vector: faster than Milvus and Pinecone.** p99 latency against vector databases and
Lucene-based services on [VectorDBBench](https://vdbbench-viewer-q6unoyyhua-uc.a.run.app/results)
([reproduce](https://github.com/infino-ai/retrievalbench)):

![Vector search p99 vs vector databases, VectorDBBench Cohere 1M](docs/assets/readme/compare-vdb.svg)

**SQL: 13× less compute than Elasticsearch.** vCPU-seconds per query against search engines on
[ClickBench](https://benchmark.clickhouse.com/#system=-&type=+sac&machine=+c6a.4xlarge&cluster_size=-&opensource=-&hardware=+c&tuned=+n&metric=hot&queries=-)
([reproduce](https://github.com/infino-ai/retrievalbench)):

![SQL vs search engines, ClickBench vCPU-seconds per query](docs/assets/readme/compare-sql-search.svg)

**On its own: sub-millisecond at 1M rows.** Warm p50, with the tables on object storage:

| | 1M docs | 10M docs |
|---|---|---|
| BM25 top-10, including row fetch | 125 µs | 2 ms |
| Vector top-10 (recall@10 0.992 at 1M) | 591 µs | 5 ms |
| SQL, metadata → crosstab shapes | 186 µs – 7.6 ms | 260 µs – 75 ms |

<details>
<summary><b>Latency, cold numbers and ingest at 1M and 10M rows, with the command behind each chart</b></summary>

![Vector search latency, log scale, 1M and 10M documents](docs/assets/readme/vector.svg)

<details>
<summary>Reproduce</summary>

```sh
cargo bench -- supertable vector warm cold
```

Bare `cargo bench` runs the 10M tier; the 1M rows (what CI runs) are
`INFINO_BENCH_SUPERTABLE_DOCS=1000000` prefixed to the same command.
</details>

![BM25 full-text search latency, log scale, 1M and 10M documents](docs/assets/readme/fts.svg)

<details>
<summary>Reproduce</summary>

```sh
cargo bench -- supertable fts warm cold
```

Bare `cargo bench` runs the 10M tier; the 1M rows (what CI runs) are
`INFINO_BENCH_SUPERTABLE_DOCS=1000000` prefixed to the same command.
</details>

![SQL query shape latency, log scale, 1M and 10M rows](docs/assets/readme/sql.svg)

<details>
<summary>Reproduce</summary>

```sh
cargo bench -- supertable sql warm
```

Bare `cargo bench` runs the 10M tier; the 1M rows (what CI runs) are
`INFINO_BENCH_SUPERTABLE_DOCS=1000000` prefixed to the same command.
</details>

![Ingest throughput, 1M docs](docs/assets/readme/ingest.svg)

<details>
<summary>Reproduce</summary>

```sh
INFINO_BENCH_SUPERTABLE_DOCS=1000000 cargo bench -- supertable build
```

One command, all three modalities' ingest cells.
</details>

- Cold first query = file opens + cache fill: 114 ms (1M) and 314 ms (10M) for vector,
  16 ms and 275 ms for BM25. Warm and cold sit ~200× apart; the charts use a log scale.
- 1M: CI — Azure Blob, 4 pinned cores, commit `3aaffb64`
  ([run 33245831329](https://github.com/infino-ai/infino/actions/runs/33245831329)).
- 10M: same harness at its default scale — 8-vCPU AMD EPYC 9V74 (AVX-512, 62 GiB),
  Azure Blob, commit `339e621`. Compare each scale against its own baseline.

</details>

<details>
<summary><b>Vector index modes: trade memory for latency</b></summary>

You can trade memory for latency, depending on your workload.

A million 1536-dimension vectors are 5.7 GiB of RAM as float32. `flat_ivf` serves them from
841 MiB, all-in.

![RAM to serve vector search, 100K and 1M vectors, versus the float32 baseline](docs/assets/readme/vector-modes-memory.svg)

<details>
<summary>Reproduce</summary>

```sh
printf 'vector:\n  search_mode: flat_ivf\n' > infino.yaml   # or hnsw_ivf; rm for ivf
INFINO_BENCH_SUPERTABLE_DOCS=1000000 \
  cargo bench -- supertable vector build warm \
  corpus=hf:KShivendu/dbpedia-entities-openai-1M corpus-dir=./corpora
```

One run per mode: the config line selects it, `optimize()` builds it, the battery reports serving RSS and latency.
</details>

![Vector mode warm p50 at the recall each serves, 100K and 1M vectors](docs/assets/readme/vector-modes-latency.svg)

![flat_ivf vs ivf warm p50 across table sizes](docs/assets/readme/vector-crossover.svg)

Measured serving figures, each row on its own corpus:

| Mode | Corpus | RAM to serve | recall@10 | warm p50 |
|---|---|---|---|---|
| `flat_ivf` | dbpedia 1M × 1536d | 841 MiB, pinned | 0.938 | 20 ms |
| `ivf` (default) | dbpedia 1M × 1536d | 3.16 GiB working set, 109 MiB pinned | 0.988 | 6.2 ms |
| `hnsw_ivf` | Cohere 1M × 768d | 2.5 GiB, pinned | 0.995 | 0.59 ms |

- `flat_ivf` — exhaustive scan over a 4-bit plane; no clusters, no graph, no rerank plane.
  Fetches nothing to serve, so cold equals warm and the quoted latency is a worst case.
  Linear in rows: 1.6 ms at 100K, 20 ms at 1M. Recall is codec-set (~0.94) and does not
  move with scale. Faster than the routed path below ~130K rows (chart above). Cosine only.
- `ivf` (default) — the only mode that scales past RAM. The index lives on object storage
  and pages through the reclaimable cache; pinned memory stays near 100 MiB at any scale.
- `hnsw_ivf` — graph walk on an int8 plane, exact re-rank on the final beam. Needs the graph
  resident, which bounds it to ~10M rows.
- Every mode falls back to the routed scan when it cannot serve a query; changing the mode
  can cost recall or latency, never correctness.

</details>

<details>
<summary><b>SQL: the index lookup underneath DataFusion, on and off</b></summary>

SQL planning and execution is Apache DataFusion. Infino leverages the indexes it maintains for FTS
to accelerate SQL queries by pruning bytes it does not need to touch. For example, DataFusion
prunes ordered, numeric columns via min/max limits, but Infino uses Bloom filters, FSTs, bitmaps,
and other data structures not usually available in DataFusion. For example, when a `WHERE` clause 
hits a column that has a full-text index, Infino looks the value up in that index first and hands DataFusion
the matching row numbers, so the scan decodes only those rows instead of the whole column.

The chart is that lookup switched on and off — same query, same files:

![SQL latency with and without the index lookup, same query, same files](docs/assets/readme/sql-pushdown.svg)

<details>
<summary>Reproduce</summary>

```sh
INFINO_BENCH_SUPERTABLE_DOCS=1000000 cargo bench -- supertable sql warm
```

The battery emits both arms — the same query through the index lookup and through the plain scan.
</details>

- Equality on an unsorted column, where Parquet min/max stats can't skip anything:
  21.9 ms without the index lookup, 1.44 ms with it. COUNT and AVG over the same
  predicate: ~22.5 ms → ~1.8 ms.
- Before any of that, per-file min/max, Bloom, and term summaries drop whole files, and an
  aggregate fully answered by the table's statistics never scans at all.

</details>

<details>
<summary><b>Against analytic engines and embedded vector libraries</b></summary>

![SQL vs analytic engines, ClickBench vCPU-seconds per query](docs/assets/readme/compare-sql.svg)

[ClickBench](https://benchmark.clickhouse.com/#system=+ClickHouse%7CDuckDB%7CInfino%7CDataFusion%20%28Parquet%2C%20single%29&machine=+c6a.4xlarge&cluster_size=-&type=-&metric=hot)
([Repro](https://github.com/infino-ai/retrievalbench))

![Quantized vector indexes vs embedded libraries, dbpedia-1536 100K, same queries and ground truth](docs/assets/readme/compare-embedded.svg)

[RetrievalBench](https://github.com/infino-ai/retrievalbench)
([Repro](https://github.com/infino-ai/retrievalbench))

</details>

<details>
<summary><b>Methodology: config, real corpora, matching CI</b></summary>

Engine behavior is configured in YAML only; environment variables never override it. The
shipped defaults are what the charts measure:

```sh
cp src/config/config.yaml infino.yaml    # or $XDG_CONFIG_HOME/infino/config.yaml
```

The `vector:` block holds probe depth, rerank codec, and cell counts. The `supertable:`
block holds commit and cache behavior. Leave both alone to reproduce the published charts.

Corpus size is the one bench knob that reads an environment variable, and it takes a plain
integer (`1000000`, not `1M`); each chart's own Reproduce fold carries its exact command.

To run against a real dataset instead of the synthetic corpus, pass a `corpus=` spec.
It applies to one selected cell, so name a single tier and modality:

```sh
# Hugging Face parquet dataset — downloaded once into corpus-dir, reused after
INFINO_BENCH_SUPERTABLE_DOCS=1000000 \
  cargo bench -- supertable vector \
  corpus=hf:KShivendu/dbpedia-entities-openai-1M corpus-dir=./corpora

# Any local parquet shards (e.g. Cohere embeddings you already hold)
cargo bench -- supertable vector corpus=parquet:/path/to/shards
```

`INFINO_BENCH_SUPERTABLE_DOCS` caps how many rows are ingested from the dataset. Recall is
graded against brute-force exact ground truth on held-out queries, real corpus or synthetic.

That runs against a local RustFS daemon, an HTTPS S3 stand-in, by default. To match CI:

```sh
INFINO_BENCH_SUPERTABLE_DOCS=1000000 \
INFINO_BENCH_STORE=azure \
INFINO_REAL_AZURE_CONTAINER=$CONTAINER \
AZURE_STORAGE_ACCOUNT_NAME=$ACCOUNT \
AZURE_STORAGE_ACCOUNT_KEY=$KEY \
  cargo bench -- supertable vector warm cold
```

Reading the output: vector is the post-drain `default` row; BM25 is `single_rare` under
Supertable FTS; the SQL shapes are `agg_max_title` (metadata), `WHERE key = ?` (lookup),
`AVG(rating) GROUP BY category` (scan), and `COUNT(*) GROUP BY bucket, category`
(crosstab). Structured results land in `target/infino-bench/*.json`. Methodology is in
[benches/README.md](benches/README.md).

</details>

## Infino vs Lucene

Lucene is the engine inside Elasticsearch, OpenSearch and Solr. Infino does the same job, an
in-process library you index into and search, but its index is Parquet, it lives on object
storage, and it answers SQL:

| | Lucene | Infino |
|---|---|---|
| Index format | Segment files only Lucene reads | Parquet with the indexes inside; any Parquet reader opens it |
| Storage | Local disk, replicated per shard | Local disk or S3, GCS, Azure, with a byte-range cache |
| Full-text | BM25 with Block-Max WAND | BM25; WAND, Block-Max WAND, MaxScore, counts or bitsets per query |
| Vectors | HNSW per segment, in memory | 1-bit IVF paged from object storage; HNSW and flat optional |
| SQL | None (Elasticsearch translates a dialect to its DSL) | Full SQL on DataFusion, search as table functions |
| Runtime | Java | Rust, with Python and Node.js bindings |

Lucene still has features Infino lacks: fuzzy matching, highlighting, geo queries and a wider
set of language analyzers. Need one? [Open a feature request](https://github.com/infino-ai/infino/issues/new).

**Already on OpenSearch?** [opensearch-infino](https://github.com/infino-ai/opensearch-infino)
is an Apache-2.0 plugin that replaces Lucene in each shard with an Infino table. Index, bulk,
search, aggregations and Dashboards work unchanged, the data lives on local disk or object
storage, and the same indices answer SQL. It installs into released OpenSearch versions, with
no fork.

## How it works

One Parquet copy serves every kind of search, from write to query.

![Your app queries Infino, which caches in RAM and on disk over Parquet on object storage](docs/assets/readme/one-parquet-copy.svg)

- Each write produces one Parquet file with the BM25 and vector indexes inside it.
- A query turns into a short list of byte ranges. On object storage that is a few HTTP range
  requests, cached locally for the next query.
- A commit writes new immutable files and swaps a manifest atomically. Readers keep the
  version they opened, so they never wait on a writer or see half a commit.
- `optimize()` compacts the table and sizes the vector index to one setting,
  `target_recall: 0.99`.

<details>
<summary><b>How each part works: indexes inside Parquet, byte-range reads, the per-query text scorer, the vector funnel, manifest commits, and <code>optimize()</code></b></summary>

### The indexes live inside the Parquet file

- Each write produces one Parquet file with the BM25 and vector indexes embedded in it.
- Any Parquet reader — DuckDB, pyarrow, DataFusion — opens that file and sees a normal
  table. Infino opens the same file and also finds its indexes.
- There is no separate index artifact to build, ship, or keep in sync, and nothing to load
  at startup. A Lucene index is its own copy of the data; teams that also want it in a data
  lake run a pipeline to keep the two in step.

### A query reads byte ranges, not files

- The indexes are sorted by term and by vector cluster, so a top-10 turns into a short list
  of byte offsets. On object storage, that is a few HTTP range requests, not a download.
- One object-store request takes 20–100 ms.
- Fetched ranges are kept in a local disk cache and memory-mapped. A repeated query makes
  zero network requests and answers in 125 µs.
- The cache shrinks under memory pressure and empties on an idle table. Queries refill it.

### The text scorer is picked per query

Posting lists store, for each term, how many documents contain it and the best possible
score in each block. With that on hand, the engine picks the cheapest correct algorithm for
each query:

- A query mixing a rare word and a common word skips through the common word's list instead
  of reading it (WAND / Block-Max WAND).
- A query of comparably common words scores documents in fixed-size windows, dropping words
  that can no longer reach the top 10 as the threshold rises (MaxScore).
- Counting matches for a query dominated by one very common word reads a stored count
  instead of walking the posting list.
- Very dense queries switch to bitsets. Very sparse ANDs walk the shortest list and probe
  the others.
- The switch points were set by benchmark, and every algorithm is tested against a
  brute-force BM25 implementation. The choice changes speed, never results.

### Vector search is a three-stage funnel

- Vectors are grouped into clusters. A query is compared to the cluster centers first, and
  only the nearest clusters are read — 62 of 255, for a top-10 on a 1M-row table.
- Rows in those clusters are scored with 1-bit-per-dimension codes: 192 bytes per
  1536-dimension vector, instead of 6 KiB as float32.
- The best candidates — 155 rows for that same top-10 — are re-scored with
  2-byte-per-dimension codes to get the exact order.
- How many clusters to read and how many rows to re-score are measured per table when the
  index is built, and measured again when the data changes shape.
- Measured recall@10 at 1M rows: 0.992, tested against exact brute-force nearest neighbors.
- Distance kernels are runtime-dispatched: AVX-512, AVX2, a portable 256-bit path, and an
  int8 VNNI kernel for graph navigation.

### Commits swap a manifest

- A table is a set of immutable files plus a manifest that lists them. A commit writes new
  files, then replaces the manifest in one atomic step: all of its rows appear, or none.
- A reader keeps the manifest it opened and finishes on that version. It never waits on a
  writer and never sees half a commit.
- No lock service, no leader election.

### `optimize()` fits the index to the data

- You set one number — `target_recall: 0.99`. `optimize()` measures the table and sizes
  everything else: how many clusters, how many a query reads, how many rows get re-scored.
- If you select the graph or flat index mode, it is built and its recall is measured. It
  serves only if it reaches the bar on this data; otherwise the default index keeps serving
  and nothing changes for the caller.
- The measurements are redone whenever compaction or a cluster split changes the data.

```yaml
# infino.yaml
vector:
  target_recall: 0.99
  search_mode: ivf         # ivf (default) | hnsw_ivf | flat_ivf
```

```python
table.optimize()    # drain, compact, recalibrate, sweep
```

Every knob, and the measurement behind each default, is documented inline in
[`src/config/config.yaml`](src/config/config.yaml).

</details>

## Limitations

Each one is a deliberate trade, and [Tradeoffs](https://infino.ai/docs/tradeoffs) has the
workaround for each.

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
- In this repo: [FAQ](docs/faq.md), [how Infino compares](docs/comparisons.md), the
  [architecture overview](docs/architecture/overview.md), [superfile format](docs/architecture/superfile.md)
  and [supertable layer](docs/architecture/supertable.md).

## Community

Questions, bugs and feature requests go in [issues](https://github.com/infino-ai/infino/issues). Contributions are
welcome: start with [CONTRIBUTING.md](CONTRIBUTING.md).

⭐ **Made it this far? [Star Infino](https://github.com/infino-ai/infino/stargazers)** so other developers find it too.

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
