# Keyword, vector and SQL search over plain Parquet, in 10 lines of Python

One table answers all three, with no servers to run. This walkthrough
builds a small movie search with [Infino](https://github.com/infino-ai/infino) in ten lines, then
shows what else the same table can do.

<a href="https://colab.research.google.com/github/infino-ai/infino/blob/main/infino-python/examples/ten_lines/01_search_in_ten_lines.ipynb"><img src="https://img.shields.io/badge/Open%20in%20Colab-E36D2C?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" height="36"></a>

Every snippet below runs as-is in the notebook. To run it locally instead:

```sh
pip install infino sentence-transformers duckdb
```

Prefer to give your coding agent the same search? Add Infino as an MCP server for Claude Code
(Cursor and VS Code take the same `npx` command in their config):

```sh
claude mcp add infino -- npx -y @infino-ai/mcp-server
```

## The data

Six movies, each with a title, a year and a one-line plot:

```python
movies_data = [
    ("Alien", 1979, "a crew in deep space is hunted by a deadly creature"),
    ("Interstellar", 2014, "astronauts cross a wormhole in space to save humanity"),
    ("Gravity", 2013, "an astronaut is stranded in space after debris hits her shuttle"),
    ("The Martian", 2015, "an astronaut stranded on mars must survive alone"),
    ("Jaws", 1975, "a giant shark hunts swimmers off a beach town"),
    ("Finding Nemo", 2003, "a clownfish crosses the ocean to find his son"),
]
```

## The 10 lines

Ten lines of code, plus the six movies above:

```python
import infino, pyarrow as pa
from sentence_transformers import SentenceTransformer

embed = SentenceTransformer("all-MiniLM-L6-v2").encode
db = infino.connect("memory://")
schema = pa.schema({"plot": pa.large_string(), "vec": pa.list_(pa.float32(), 384)})
movies = db.create_table("movies", schema, infino.IndexSpec().fts("plot").vector("vec", 384, "cosine"))
movies.append([{"title": t, "year": y, "plot": p, "vec": embed(p).tolist()} for t, y, p in movies_data])

q = "lost at sea"
print(movies.hybrid_search("plot", q, "vec", embed(q), k=2, projection=["title"]).to_pylist())
print(db.query_sql("SELECT title FROM bm25_search('movies', 'plot', 'space', 9) WHERE year > 2000").to_pylist())
```

```text
[{'title': 'Finding Nemo'}, {'title': 'Jaws'}]
[{'title': 'Interstellar'}, {'title': 'Gravity'}]
```

No plot contains the words "lost at sea", yet *Finding Nemo* comes first.

### What each line does

| Line | What it does |
|---|---|
| `embed = SentenceTransformer(...).encode` | A small embedding model (384 dimensions, about 90 MB) that turns text into vectors on your CPU. |
| `infino.connect("memory://")` | Opens a database in memory. A folder path, `s3://` or `gs://` works the same way. |
| `pa.schema(...)` | The two indexed columns: the plot and its embedding. |
| `db.create_table(..., IndexSpec().fts("plot").vector("vec", ...))` | Creates the table with a full-text (BM25) index on `plot` and a vector index on `vec`. |
| `movies.append(...)` | Writes the rows. `title` and `year` join the table as new columns, and the indexes are built as part of the write; there is nothing else to run. |
| `q = ...`, `movies.hybrid_search(...)` | Runs keyword and vector search together and fuses them into one ranking. |
| `db.query_sql(...)` | Plain SQL, with `bm25_search` as a table in the `FROM` clause, filtered by `year`. |

## Try it: keyword search vs search by meaning

BM25 matches words, so it finds nothing for "lost at sea" and the wrong movies for "monster on a
spaceship". Vector search matches meaning:

```python
for q in ["lost at sea", "monster on a spaceship"]:
    kw = movies.bm25_search("plot", q, k=2, projection=["title"]).to_pylist()
    vec = movies.vector_search("vec", embed(q), k=2, projection=["title"]).to_pylist()
    print(f"{q!r:26} keyword: {[r['title'] for r in kw]}   meaning: {[r['title'] for r in vec]}")
```

```text
'lost at sea'              keyword: []   meaning: ['Finding Nemo', 'Jaws']
'monster on a spaceship'   keyword: ['The Martian', 'Jaws']   meaning: ['Alien', 'Interstellar']
```

Hybrid search gives you both: exact words when they are there, meaning when they are not.

## Try it: ask SQL questions about search results

A search function returns a table, so you can group, count and join its rows like any other.
Which decades have movies about space?

```python
db.query_sql("""
    SELECT (year / 10) * 10 AS decade, count(*) AS movies, string_agg(title, ', ') AS titles
    FROM bm25_search('movies', 'plot', 'space', 10)
    GROUP BY decade ORDER BY decade
""").to_pylist()
```

```text
[{'decade': 1970, 'movies': 1, 'titles': 'Alien'},
 {'decade': 2010, 'movies': 2, 'titles': 'Interstellar, Gravity'}]
```

With a search engine, a vector database and a warehouse, that is three systems and the code that
stitches them together. Here it is one statement. The search functions are `bm25_search`,
`bm25_search_fields`, `vector_search`, `hybrid_search`, `token_match` and `exact_match`.

## Try it: the index is plain Parquet

Point `connect` at a folder instead of memory. The table is written as Parquet files with the
indexes inside them, so DuckDB, pyarrow or any other Parquet reader opens the same files as a
normal table:

```python
import duckdb, tempfile

folder = tempfile.mkdtemp()  # any folder; or "s3://bucket/path", "gs://bucket/path"
disk = infino.connect(folder)
on_disk = disk.create_table("movies", schema, infino.IndexSpec().fts("plot").vector("vec", 384, "cosine"))
on_disk.append([{"title": t, "year": y, "plot": p, "vec": embed(p).tolist()} for t, y, p in movies_data])

duckdb.sql(f"SELECT title, year FROM '{folder}/movies-*/data/*.parquet' ORDER BY year").show()
```

```text
┌──────────────┬───────┐
│    title     │ year  │
│   varchar    │ int64 │
├──────────────┼───────┤
│ Jaws         │  1975 │
│ Alien        │  1979 │
│ Finding Nemo │  2003 │
│ Gravity      │  2013 │
│ Interstellar │  2014 │
│ The Martian  │  2015 │
└──────────────┴───────┘
```

There is no second copy of the data for search. Swap the folder for an `s3://`, `gs://` or Azure
path and the same code runs against object storage: queries read only the byte ranges they need,
and a local cache answers repeats.

## Is it fast?

Six movies prove the API, not the engine. Here is the engine on public benchmarks, each with the
steps to reproduce it.

**Full-text: 2× faster than Lucene** on top-k queries, on
[Search Benchmark, the Game](https://infino-ai.github.io/search-benchmark-game/full/)
([reproduce](https://github.com/infino-ai/search-benchmark-game)):

![Full-text latency relative to Lucene, Search Benchmark the Game](../../../docs/assets/readme/compare-fts.svg)

**Vector: faster than Milvus and Pinecone.** 1.1 ms p99 on
[VectorDBBench](https://vdbbench-viewer-q6unoyyhua-uc.a.run.app/results), against 2.0 ms for
Zilliz Cloud (managed Milvus) and 13.7 ms for Pinecone
([reproduce](https://github.com/infino-ai/retrievalbench)):

![Vector search p99 vs vector databases, VectorDBBench Cohere 1M](../../../docs/assets/readme/compare-vdb.svg)

**SQL: 13× less compute than Elasticsearch** per query on
[ClickBench](https://benchmark.clickhouse.com/#system=-&type=+sac&machine=+c6a.4xlarge&cluster_size=-&opensource=-&hardware=+c&tuned=+n&metric=hot&queries=-)
([reproduce](https://github.com/infino-ai/retrievalbench)):

![SQL vs search engines, ClickBench vCPU-seconds per query](../../../docs/assets/readme/compare-sql-search.svg)

And the same ten lines scale: Infino has been tested at a trillion rows, with full-text and SQL
search over 1 trillion Wikipedia pageviews, straight from object storage.

## Next steps

- [The Infino README](https://github.com/infino-ai/infino): how it works, the comparison with
  Lucene, and the integrations for AI agents.
- [Docs](https://infino.ai/docs) and the [SQL reference](https://infino.ai/docs/sql-reference).
- Questions or ideas? [Open an issue](https://github.com/infino-ai/infino/issues).

⭐ **If Infino looks useful, [star it on GitHub](https://github.com/infino-ai/infino).** It is how
other developers find it.
