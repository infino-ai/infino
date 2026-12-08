# Performance

Every number Infino publishes, with the command that reproduces it. The
headline charts are in the [README](../README.md#benchmarks).

## Infino on its own

Warm p50, tables on object storage:

| | 1M docs | 10M docs |
|---|---|---|
| Vector top-10 (recall@10 0.992 at 1M) | 591 µs | 5 ms |
| BM25 top-10, including row fetch | 125 µs | 2 ms |
| SQL, metadata → crosstab shapes | 186 µs – 7.6 ms | 260 µs – 75 ms |

Every battery's full recorded tables — per-shape rows, RSS, cold GET counts, the 1M
run these summaries quote — live in [benches/README.md](../benches/README.md).

![Vector search latency, log scale, 1M and 10M documents](assets/readme/vector.svg)

<details>
<summary>Reproduce</summary>

```sh
cargo bench -- supertable vector warm cold
```

Bare `cargo bench` runs the 10M tier; the 1M rows (what CI runs) are
`INFINO_BENCH_SUPERTABLE_DOCS=1000000` prefixed to the same command.
</details>

![BM25 full-text search latency, log scale, 1M and 10M documents](assets/readme/fts.svg)

<details>
<summary>Reproduce</summary>

```sh
cargo bench -- supertable fts warm cold
```

Bare `cargo bench` runs the 10M tier; the 1M rows (what CI runs) are
`INFINO_BENCH_SUPERTABLE_DOCS=1000000` prefixed to the same command.
</details>

![SQL query shape latency, log scale, 1M and 10M rows](assets/readme/sql.svg)

<details>
<summary>Reproduce</summary>

```sh
cargo bench -- supertable sql warm
```

Bare `cargo bench` runs the 10M tier; the 1M rows (what CI runs) are
`INFINO_BENCH_SUPERTABLE_DOCS=1000000` prefixed to the same command.
</details>

![Ingest throughput, 1M docs](assets/readme/ingest.svg)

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
[benches/README.md](../benches/README.md).

</details>

## Against other engines

Full-text against Lucene is in the [README](../README.md#benchmarks). Vector search against the Lucene-based
services and vector databases:

![Vector search p99 vs vector databases, VectorDBBench Cohere 1M](assets/readme/compare-vdb.svg)

[VectorDBBench](https://vdbbench-viewer-q6unoyyhua-uc.a.run.app/results)
([Repro](https://github.com/infino-ai/retrievalbench))

SQL against search engines, Elasticsearch included:

![SQL vs search engines, ClickBench vCPU-seconds per query](assets/readme/compare-sql-search.svg)

[ClickBench](https://benchmark.clickhouse.com/#system=-&type=+sac&machine=+c6a.4xlarge&cluster_size=-&opensource=-&hardware=+c&tuned=+n&metric=hot&queries=-)
([Repro](https://github.com/infino-ai/retrievalbench))

<details>
<summary>Against analytic engines and embedded vector libraries</summary>

![SQL vs analytic engines, ClickBench vCPU-seconds per query](assets/readme/compare-sql.svg)

[ClickBench](https://benchmark.clickhouse.com/#system=+ClickHouse%7CDuckDB%7CInfino%7CDataFusion%20%28Parquet%2C%20single%29&machine=+c6a.4xlarge&cluster_size=-&type=-&metric=hot)
([Repro](https://github.com/infino-ai/retrievalbench))

![Quantized vector indexes vs embedded libraries, dbpedia-1536 100K, same queries and ground truth](assets/readme/compare-embedded.svg)

[RetrievalBench](https://github.com/infino-ai/retrievalbench)
([Repro](https://github.com/infino-ai/retrievalbench))

</details>

## Vector index modes

You can trade memory for latency, depending on your workload.

A million 1536-dimension vectors are 5.7 GiB of RAM as float32. `flat_ivf` serves them from
841 MiB, all-in.

<details>
<summary><b>Memory and latency per mode (<code>flat_ivf</code>, <code>ivf</code>, <code>hnsw_ivf</code>), with charts, measured figures, and how to reproduce them</b></summary>

![RAM to serve vector search, 100K and 1M vectors, versus the float32 baseline](assets/readme/vector-modes-memory.svg)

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

![Vector mode warm p50 at the recall each serves, 100K and 1M vectors](assets/readme/vector-modes-latency.svg)

![flat_ivf vs ivf warm p50 across table sizes](assets/readme/vector-crossover.svg)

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

## SQL index pushdown

SQL planning and execution is Apache DataFusion. Infino leverages the indexes it maintains for FTS
to accelerate SQL queries by pruning bytes it does not need to touch. For example, DataFusion
prunes ordered, numeric columns via min/max limits, but Infino uses Bloom filters, FSTs, bitmaps,
and other data structures not usually available in DataFusion. For example, when a `WHERE` clause 
hits a column that has a full-text index, Infino looks the value up in that index first and hands DataFusion
the matching row numbers, so the scan decodes only those rows instead of the whole column.

<details>
<summary><b>The index lookup on and off: chart, measured numbers, and how to reproduce them</b></summary>

The chart is that lookup switched on and off — same query, same files:

![SQL latency with and without the index lookup, same query, same files](assets/readme/sql-pushdown.svg)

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
