# Benchmarks

Infino benchmark measurements from the in-tree harness (`cargo bench`). One binary
builds the corpus, times ingest and queries, samples RSS, and prints the tables.

## Latest (CI)

Azure Blob, 1M-doc supertables, warm cache —
[`bd7caa3`](https://github.com/infino-ai/infino/commit/bd7caa3b42981a31657c88d1d984dda07a53da9f)
([run 32825375037](https://github.com/infino-ai/infino/actions/runs/32825375037)),
Intel Xeon 6973P-C (4C/7T pinned, 31 GiB).

| | Shape | Result |
|---|---|---:|
| FTS | single_rare top-10, warm+fetch | **166 µs** p50 |
| Vector | default top-10 cosine, post-drain, 1024-d | **663 µs** p50 · **0.992** recall@10 |
| Hybrid | hybrid_search via SQL, 10 rows | **3.47 ms** p50 |
| Ingest | FTS / vector / SQL | **62.1 / 7.8 / 17.0** K docs/s |

Raw logs: Actions artifacts on that run.

## Run

```sh
cargo bench                              # all cells
cargo bench -- supertable fts            # one cell
cargo bench -- supertable fts quality    # BM25 top-k parity vs oracle (10M, 16 commits)
cargo bench -- superfile fts quality     # the same on one 1M-doc superfile
cargo bench -- superfile sql cold        # phases: build | warm | cold
INFINO_BENCH_SUPERFILE_DOCS=100000 \
  cargo bench -- superfile fts warm      # plain ints only (no 100K suffix)

cargo bench -- diagnostic                # optional diagnostics
cargo bench -- tombstone
cargo bench -- wide-sparse               # compaction of a wide, sparse table (by name only)
cargo bench -- hybrid-optimize           # optimize after a small hybrid build (by name only)
```

Positional args after `--`: `[tier] [modality] [phase...] [corpus=…]`.
Tier: `superfile` | `supertable`. Modality: `fts` | `vector` | `sql`.
Omitted tokens mean "all".

## Knobs

| Env | Default | Meaning |
|---|---|---|
| `INFINO_BENCH_SUPERFILE_DOCS` | `1000000` | superfile corpus size |
| `INFINO_BENCH_SUPERTABLE_DOCS` | `10000000` | supertable corpus size |
| `INFINO_BENCH_STORE` | `rustfs` | `rustfs`, `s3`, `azure`, or `gcs` |
| `INFINO_BENCH_KEEP_TABLE` | unset | keep object-store prefix after the run |
| `INFINO_BENCH_UPDATE_README` | unset | rewrite the marked sections below |

Logging is quiet by default (warnings and errors only — engine declines still
surface; the measured tables are unaffected). Pass `--debug` for the full
engine diagnostics (`info,infino=debug`); an explicit `RUST_LOG` overrides
both.

Generated text corpus, seed `1`, in two flavours. The FTS cells default to
`realistic`: a generator calibrated to English Wikipedia — log-normal doc
lengths (median 89 tokens, 13% under 16, a 1% tail past 3000), an open Zipf
vocabulary over 1M ranks (rank 1 in ~84% of docs), ~56% within-doc repeated
tokens, and mixed-case / punctuation / digit surface forms. `corpus=synthetic`
selects the uniform historical flavour (200 Zipfian tokens/doc, 10K vocab),
which the SQL and combined shapes still use by default. Same seed, same
`term{rank}` names, so the batteries apply to both. The FTS quality tables
and, from the switch on, the FTS speed tables are measured on the realistic
flavour; tables recorded earlier name the uniform corpus in their titles.
Synthetic vectors: cosine, **1024-d**, seed `1` (archived tables below used 384-d).

### Object store

```sh
# Local HTTPS S3 stand-in (default)
cargo bench -- superfile fts cold

INFINO_BENCH_STORE=s3 INFINO_REAL_S3_BUCKET=… \
  cargo bench -- supertable fts

INFINO_BENCH_STORE=azure INFINO_REAL_AZURE_CONTAINER=… \
  AZURE_STORAGE_ACCOUNT_NAME=… AZURE_STORAGE_ACCOUNT_KEY=… \
  cargo bench -- supertable sql cold
```

| Store | Extra env |
|---|---|
| `rustfs` | optional `INFINO_RUSTFS_*`, `RUSTFS_ACCESS_KEY`, `RUSTFS_SECRET_KEY` |
| `s3` | `INFINO_REAL_S3_BUCKET`, `AWS_*` |
| `azure` | `INFINO_REAL_AZURE_CONTAINER`, `AZURE_STORAGE_ACCOUNT_NAME`, `AZURE_STORAGE_ACCOUNT_KEY` |
| `gcs` | `INFINO_REAL_GCS_BUCKET`; `GOOGLE_APPLICATION_CREDENTIALS` (optional on GCE, where the VM service account is used) |

### Prepared datasets

Ingest once, re-bench reads without regenerating:

```sh
INFINO_BENCH_STORE=azure INFINO_REAL_AZURE_CONTAINER=… \
  cargo bench -- dataset prepare datasets/bench-10m

cargo bench -- dataset bench datasets/bench-10m vector warm
cargo bench -- dataset run datasets/bench-10m fts
```

`INFINO_BENCH_SUPERTABLE_DOCS` must match the prepare-time count.

## Matrix

| Selector | Tier | Modality |
|---|---|---|
| `superfile fts` | single artifact, in-memory warm | FTS |
| `superfile vector` | | vector |
| `superfile sql` | | SQL |
| `supertable fts` | multi-artifact on object storage | FTS |
| `supertable vector` | | vector |
| `supertable sql` | | SQL |

Each cell: `build`, `warm`, `cold`. Multi-cell runs isolate each cell in its own process (RSS).
`supertable fts` also runs `quality` (part of `all`): the engine's BM25 top-k at
k = 10 / 100 / 1000 graded against a streaming textbook oracle over the whole
corpus, gated at recall ≥ 0.99 vs the engine's own length-quantized formula.

Vector cells report a `default` config row; probe/rerank are not env-tunable.
Recall is checked against brute-force ground truth.

## Layout

```text
corpus.rs, executors.rs, harness/, report.rs, markdown.rs, rss.rs
tiers.rs, rustfs_server.rs
superfile.rs, supertable.rs, ingest/, fixture/
scale.rs, sql_diag.rs, tombstone_overhead.rs, …
```

JSON metrics land in `target/infino-bench/<bench>.json` (local only).

### Superfile FTS

<!-- BEGIN: bench/fts/superfile/ingest -->
**Superfile FTS — ingest, single-superfile / in-memory (1M docs, Zipfian, 200 tokens/doc, 10K vocab)**

| Build | Time | Throughput | Bandwidth | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- | --- |
| 1 writer | 17.04 s | 58.7 K/s | 118.0 MB/s | 5.79 GiB | 3.78 GiB | 4.81 GiB |
| 16 writers | 2.11 s | 473.7 K/s | 952.2 MB/s | 8.01 GiB | 7.21 GiB | 7.64 GiB |
<!-- END: bench/fts/superfile/ingest -->

<!-- BEGIN: bench/fts/superfile/search -->
**Superfile FTS — search, single-superfile / in-memory (1M docs)**

**OR queries**

| Query | warm | warm +fetch | Peak RSS | Median RSS | P90 RSS | cold open | cold search |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_rare | 6.28 µs | 10.64 ms | 3.67 GiB | 3.67 GiB | 3.67 GiB | 164.60 ms | 28.27 ms |
| single_df1 | 623 ns | 17.26 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 189.65 ms | 11.13 µs |
| single_common | 2.00 ms | 42.85 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 171.75 ms | 58.68 ms |
| two_term_or | 226.83 µs | 40.82 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 218.66 ms | 57.07 ms |
| three_wide_or | 2.44 ms | 48.86 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 190.61 ms | 58.79 ms |
| three_similar_or | 10.36 ms | 55.02 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 218.08 ms | 52.64 ms |
| five_term_or | 17.77 ms | 64.40 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 200.83 ms | 59.16 ms |
| ten_term_or | 52.39 ms | 98.39 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 204.48 ms | 112.53 ms |

**AND queries**

| Query | warm | warm +fetch | Peak RSS | Median RSS | P90 RSS | cold open | cold search |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two_term_and | 523.26 µs | 41.28 ms | 3.69 GiB | 3.69 GiB | 3.69 GiB | 222.91 ms | 56.13 ms |
| three_wide_and | 4.28 ms | 50.67 ms | 3.69 GiB | 3.69 GiB | 3.69 GiB | 191.48 ms | 59.73 ms |
| three_similar_and | 6.09 ms | 50.77 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 171.49 ms | 55.71 ms |
| five_term_and | 7.49 ms | 54.07 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 201.46 ms | 71.01 ms |
| ten_term_and | 8.65 ms | 53.39 ms | 3.68 GiB | 3.68 GiB | 3.68 GiB | 256.80 ms | 93.38 ms |

**Per-algorithm probes (WAND+BMW vs MaxScore+BMM)**

| Shape | WAND+BMW | MaxScore+BMM |
| --- | --- | --- |
| wide_3_or | 9.23 ms | 2.47 ms |
| similar_3_or | 15.04 ms | 10.30 ms |
| similar_5_or | 44.07 ms | 17.80 ms |
| similar_10_or | 302.85 ms | 52.55 ms |
<!-- END: bench/fts/superfile/search -->

<!-- BEGIN: bench/fts/superfile/negation -->
**Superfile FTS — negation (`-term`), warm (1M docs)**

**Negation queries**

| Query | warm |
| --- | --- |
| mid_pos_common_neg | 1.63 ms |
| mid_pos_rare_neg | 27.96 µs |
| two_mid_or_common_neg | 4.55 ms |
| two_mid_and_common_neg | 5.15 ms |
<!-- END: bench/fts/superfile/negation -->

<!-- BEGIN: bench/fts/superfile/quality -->
### Superfile FTS — BM25 top-k parity vs textbook oracle (1M docs, realistic corpus)

_Host: unknown CPU · 16C/16T · macos/aarch64_

Engine top-k graded against a streaming BM25 oracle over the whole corpus, tie-aware (a hit is any returned doc scoring at least the oracle's k-th score). `recall vs BM25` = textbook BM25 with exact doc lengths and the corpus-wide average length — the user-facing quality, which pays for the one-byte length quantization and for each file normalizing with the average it declares; a tripwire floor of 0.80 applies from k = 100. `recall vs engine BM25` = BM25 with the engine's stored (quantized) lengths and the file's own declared average, both read back from the file and verified against the oracle's own tokenization — gated at 1.0: a miss is a document the kernels' own formula would not have returned. `max score Δ` = largest relative gap between an engine score and that reference for the same doc — gated at 0.10%, f32 arithmetic noise. `count` = the unranked count kernels against the oracle's match count (`=` agrees, `–` not expressible on this tier). `order` = descending engine scores whose adjacent pairs agree with the reference's order.

**k = 1**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ | count | order |
| --- | --- | --- | --- | --- | --- | --- |
| stopword | 836.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword2 | 722.9K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common | 214.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common2 | 210.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| upper_mid | 89.6K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| mid_dense | 35.5K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| mid_dense2 | 50.0K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| mid | 5.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| low | 2.4K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| few_block | 640 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge | 298 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| rare | 65 | 0.0000 | 1.0000 | 0.0000% | = | ok |
| singleton | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| year | 20.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common_common2_or | 322.0K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common_mid_or | 216.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_common_or | 841.2K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_or | 836.8K | 0.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_two_mid_or | 836.9K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| dense_three_or | 890.0K | 0.0000 | 1.0000 | 0.0000% | = | ok |
| three_stopword_or | 908.4K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| three_mid_or | 17.0K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| ten_rare_or | 616 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| ten_common_or | 619.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| five_tier_or | 841.3K | 0.0000 | 1.0000 | 0.0000% | = | ok |
| two_stopword_and | 672.1K | 0.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_and | 64 | 0.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_mid_dense_and | 35.1K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| two_mid_dense_and | 8.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common_mid_and | 3.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| three_mid_and | 44 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| five_tier_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge_stopword_and | 289 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| singleton_stopword_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| disjoint_rare_and | 0 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| must_rare_should_common | 65 | 0.0000 | 1.0000 | 0.0000% | – | ok |
| must_two_should_two | 102.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_common_should_rare | 214.3K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_mid_should_two_rare | 5.8K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_phrase_should_common | 275.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_stopword | 4.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| stopword_not_common | 627.0K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| rare_not_stopword | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_rare | 214.2K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_phrase | 89.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| and_two_negatives | 206.0K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_should_negative | 11.7K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_stopwords | 275.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_common_mid | 22 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_rare_stopword | 5 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_three_stopwords | 43.8K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_repeated_stopword | 420.8K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_two_mids | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_and_term | 1.3K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| two_phrases_or | 275.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_cased | 214.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| mid_comma | 5.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |

**k = 10**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ | count | order |
| --- | --- | --- | --- | --- | --- | --- |
| stopword | 836.8K | 0.8000 | 1.0000 | 0.0000% | = | ok |
| stopword2 | 722.9K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common | 214.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common2 | 210.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| upper_mid | 89.6K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| mid_dense | 35.5K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| mid_dense2 | 50.0K | 0.9000 | 1.0000 | 0.0000% | = | ok |
| mid | 5.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| low | 2.4K | 0.9000 | 1.0000 | 0.0000% | = | ok |
| few_block | 640 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge | 298 | 0.9000 | 1.0000 | 0.0000% | = | ok |
| rare | 65 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| singleton | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| year | 20.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common_common2_or | 322.0K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common_mid_or | 216.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_common_or | 841.2K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_or | 836.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_two_mid_or | 836.9K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| dense_three_or | 890.0K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| three_stopword_or | 908.4K | 0.9000 | 1.0000 | 0.0000% | = | ok |
| three_mid_or | 17.0K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| ten_rare_or | 616 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| ten_common_or | 619.3K | 0.8000 | 1.0000 | 0.0000% | = | ok |
| five_tier_or | 841.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| two_stopword_and | 672.1K | 0.8000 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_and | 64 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_mid_dense_and | 35.1K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| two_mid_dense_and | 8.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common_mid_and | 3.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| three_mid_and | 44 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| five_tier_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge_stopword_and | 289 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| singleton_stopword_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| disjoint_rare_and | 0 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| must_rare_should_common | 65 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_two_should_two | 102.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_common_should_rare | 214.3K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_mid_should_two_rare | 5.8K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_phrase_should_common | 275.5K | 0.9000 | 1.0000 | 0.0000% | – | ok |
| common_not_stopword | 4.5K | 0.9000 | 1.0000 | 0.0000% | – | ok |
| stopword_not_common | 627.0K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| rare_not_stopword | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_rare | 214.2K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_phrase | 89.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| and_two_negatives | 206.0K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_should_negative | 11.7K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_stopwords | 275.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_common_mid | 22 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_rare_stopword | 5 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_three_stopwords | 43.8K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_repeated_stopword | 420.8K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_two_mids | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_and_term | 1.3K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| two_phrases_or | 275.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_cased | 214.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| mid_comma | 5.8K | 1.0000 | 1.0000 | 0.0000% | = | ok |

**k = 100**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ | count | order |
| --- | --- | --- | --- | --- | --- | --- |
| stopword | 836.8K | 0.9000 | 1.0000 | 0.0000% | = | ok |
| stopword2 | 722.9K | 0.9500 | 1.0000 | 0.0000% | = | ok |
| common | 214.3K | 0.9700 | 1.0000 | 0.0000% | = | ok |
| common2 | 210.3K | 0.9700 | 1.0000 | 0.0000% | = | ok |
| upper_mid | 89.6K | 0.9900 | 1.0000 | 0.0000% | = | ok |
| mid_dense | 35.5K | 0.9900 | 1.0000 | 0.0000% | = | ok |
| mid_dense2 | 50.0K | 0.9700 | 1.0000 | 0.0000% | = | ok |
| mid | 5.8K | 0.9800 | 1.0000 | 0.0000% | = | ok |
| low | 2.4K | 0.9900 | 1.0000 | 0.0000% | = | ok |
| few_block | 640 | 0.9900 | 1.0000 | 0.0000% | = | ok |
| edge | 298 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| rare | 65 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| singleton | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| year | 20.8K | 0.9500 | 1.0000 | 0.0000% | = | ok |
| common_common2_or | 322.0K | 0.9500 | 1.0000 | 0.0000% | = | ok |
| common_mid_or | 216.3K | 0.9700 | 1.0000 | 0.0000% | = | ok |
| stopword_common_or | 841.2K | 0.9500 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_or | 836.8K | 0.9800 | 1.0000 | 0.0000% | = | ok |
| stopword_two_mid_or | 836.9K | 0.9900 | 1.0000 | 0.0000% | = | ok |
| dense_three_or | 890.0K | 0.9400 | 1.0000 | 0.0000% | = | ok |
| three_stopword_or | 908.4K | 0.8800 | 1.0000 | 0.0000% | = | ok |
| three_mid_or | 17.0K | 0.9600 | 1.0000 | 0.0000% | = | ok |
| ten_rare_or | 616 | 0.9800 | 1.0000 | 0.0000% | = | ok |
| ten_common_or | 619.3K | 0.9200 | 1.0000 | 0.0000% | = | ok |
| five_tier_or | 841.3K | 0.9500 | 1.0000 | 0.0000% | = | ok |
| two_stopword_and | 672.1K | 0.9300 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_and | 64 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_mid_dense_and | 35.1K | 0.9700 | 1.0000 | 0.0000% | = | ok |
| two_mid_dense_and | 8.3K | 1.0000 | 1.0000 | 0.0000% | = | ok |
| common_mid_and | 3.8K | 0.9700 | 1.0000 | 0.0000% | = | ok |
| three_mid_and | 44 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| five_tier_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge_stopword_and | 289 | 0.9900 | 1.0000 | 0.0000% | = | ok |
| singleton_stopword_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| disjoint_rare_and | 0 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| must_rare_should_common | 65 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_two_should_two | 102.5K | 0.9800 | 1.0000 | 0.0000% | – | ok |
| must_common_should_rare | 214.3K | 0.9900 | 1.0000 | 0.0000% | – | ok |
| must_mid_should_two_rare | 5.8K | 0.9900 | 1.0000 | 0.0000% | – | ok |
| must_phrase_should_common | 275.5K | 0.9600 | 1.0000 | 0.0000% | – | ok |
| common_not_stopword | 4.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| stopword_not_common | 627.0K | 0.9100 | 1.0000 | 0.0000% | – | ok |
| rare_not_stopword | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_rare | 214.2K | 0.9700 | 1.0000 | 0.0000% | – | ok |
| common_not_phrase | 89.5K | 0.9700 | 1.0000 | 0.0000% | – | ok |
| and_two_negatives | 206.0K | 0.9500 | 1.0000 | 0.0000% | – | ok |
| must_should_negative | 11.7K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_stopwords | 275.5K | 0.9600 | 1.0000 | 0.0000% | – | ok |
| phrase_common_mid | 22 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_rare_stopword | 5 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_three_stopwords | 43.8K | 0.9900 | 1.0000 | 0.0000% | – | ok |
| phrase_repeated_stopword | 420.8K | 0.9900 | 1.0000 | 0.0000% | – | ok |
| phrase_two_mids | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_and_term | 1.3K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| two_phrases_or | 275.5K | 0.9600 | 1.0000 | 0.0000% | – | ok |
| common_cased | 214.3K | 0.9700 | 1.0000 | 0.0000% | = | ok |
| mid_comma | 5.8K | 0.9800 | 1.0000 | 0.0000% | = | ok |

**k = 128**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ | count | order |
| --- | --- | --- | --- | --- | --- | --- |
| stopword | 836.8K | 0.8984 | 1.0000 | 0.0000% | = | ok |
| stopword2 | 722.9K | 0.9453 | 1.0000 | 0.0000% | = | ok |
| common | 214.3K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| common2 | 210.3K | 0.9609 | 1.0000 | 0.0000% | = | ok |
| upper_mid | 89.6K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| mid_dense | 35.5K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| mid_dense2 | 50.0K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| mid | 5.8K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| low | 2.4K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| few_block | 640 | 0.9844 | 1.0000 | 0.0000% | = | ok |
| edge | 298 | 0.9844 | 1.0000 | 0.0000% | = | ok |
| rare | 65 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| singleton | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| year | 20.8K | 0.9922 | 1.0000 | 0.0000% | = | ok |
| common_common2_or | 322.0K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| common_mid_or | 216.3K | 0.9688 | 1.0000 | 0.0000% | = | ok |
| stopword_common_or | 841.2K | 0.9609 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_or | 836.8K | 0.9766 | 1.0000 | 0.0000% | = | ok |
| stopword_two_mid_or | 836.9K | 0.9766 | 1.0000 | 0.0000% | = | ok |
| dense_three_or | 890.0K | 0.9531 | 1.0000 | 0.0000% | = | ok |
| three_stopword_or | 908.4K | 0.8906 | 1.0000 | 0.0000% | = | ok |
| three_mid_or | 17.0K | 0.9609 | 1.0000 | 0.0000% | = | ok |
| ten_rare_or | 616 | 0.9922 | 1.0000 | 0.0000% | = | ok |
| ten_common_or | 619.3K | 0.9141 | 1.0000 | 0.0000% | = | ok |
| five_tier_or | 841.3K | 0.9688 | 1.0000 | 0.0000% | = | ok |
| two_stopword_and | 672.1K | 0.8828 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_and | 64 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_mid_dense_and | 35.1K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| two_mid_dense_and | 8.3K | 0.9922 | 1.0000 | 0.0000% | = | ok |
| common_mid_and | 3.8K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| three_mid_and | 44 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| five_tier_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge_stopword_and | 289 | 0.9844 | 1.0000 | 0.0000% | = | ok |
| singleton_stopword_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| disjoint_rare_and | 0 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| must_rare_should_common | 65 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_two_should_two | 102.5K | 0.9766 | 1.0000 | 0.0000% | – | ok |
| must_common_should_rare | 214.3K | 0.9844 | 1.0000 | 0.0000% | – | ok |
| must_mid_should_two_rare | 5.8K | 0.9922 | 1.0000 | 0.0000% | – | ok |
| must_phrase_should_common | 275.5K | 0.9609 | 1.0000 | 0.0000% | – | ok |
| common_not_stopword | 4.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| stopword_not_common | 627.0K | 0.8984 | 1.0000 | 0.0000% | – | ok |
| rare_not_stopword | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_rare | 214.2K | 0.9844 | 1.0000 | 0.0000% | – | ok |
| common_not_phrase | 89.5K | 0.9453 | 1.0000 | 0.0000% | – | ok |
| and_two_negatives | 206.0K | 0.9609 | 1.0000 | 0.0000% | – | ok |
| must_should_negative | 11.7K | 0.9844 | 1.0000 | 0.0000% | – | ok |
| phrase_stopwords | 275.5K | 0.9375 | 1.0000 | 0.0000% | – | ok |
| phrase_common_mid | 22 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_rare_stopword | 5 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_three_stopwords | 43.8K | 0.9922 | 1.0000 | 0.0000% | – | ok |
| phrase_repeated_stopword | 420.8K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_two_mids | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_and_term | 1.3K | 0.9844 | 1.0000 | 0.0000% | – | ok |
| two_phrases_or | 275.5K | 0.9844 | 1.0000 | 0.0000% | – | ok |
| common_cased | 214.3K | 0.9844 | 1.0000 | 0.0000% | = | ok |
| mid_comma | 5.8K | 0.9844 | 1.0000 | 0.0000% | = | ok |

**k = 1000**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ | count | order |
| --- | --- | --- | --- | --- | --- | --- |
| stopword | 836.8K | 0.9510 | 1.0000 | 0.0000% | = | ok |
| stopword2 | 722.9K | 0.9540 | 1.0000 | 0.0000% | = | ok |
| common | 214.3K | 0.9830 | 1.0000 | 0.0000% | = | ok |
| common2 | 210.3K | 0.9800 | 1.0000 | 0.0000% | = | ok |
| upper_mid | 89.6K | 0.9840 | 1.0000 | 0.0000% | = | ok |
| mid_dense | 35.5K | 0.9840 | 1.0000 | 0.0000% | = | ok |
| mid_dense2 | 50.0K | 0.9900 | 1.0000 | 0.0000% | = | ok |
| mid | 5.8K | 0.9920 | 1.0000 | 0.0000% | = | ok |
| low | 2.4K | 0.9930 | 1.0000 | 0.0000% | = | ok |
| few_block | 640 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge | 298 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| rare | 65 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| singleton | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| year | 20.8K | 0.9680 | 1.0000 | 0.0000% | = | ok |
| common_common2_or | 322.0K | 0.9670 | 1.0000 | 0.0000% | = | ok |
| common_mid_or | 216.3K | 0.9810 | 1.0000 | 0.0000% | = | ok |
| stopword_common_or | 841.2K | 0.9790 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_or | 836.8K | 0.9370 | 1.0000 | 0.0000% | = | ok |
| stopword_two_mid_or | 836.9K | 0.9890 | 1.0000 | 0.0000% | = | ok |
| dense_three_or | 890.0K | 0.9740 | 1.0000 | 0.0000% | = | ok |
| three_stopword_or | 908.4K | 0.9000 | 1.0000 | 0.0000% | = | ok |
| three_mid_or | 17.0K | 0.9890 | 1.0000 | 0.0000% | = | ok |
| ten_rare_or | 616 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| ten_common_or | 619.3K | 0.9120 | 1.0000 | 0.0000% | = | ok |
| five_tier_or | 841.3K | 0.9810 | 1.0000 | 0.0000% | = | ok |
| two_stopword_and | 672.1K | 0.9210 | 1.0000 | 0.0000% | = | ok |
| stopword_rare_and | 64 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| stopword_mid_dense_and | 35.1K | 0.9840 | 1.0000 | 0.0000% | = | ok |
| two_mid_dense_and | 8.3K | 0.9780 | 1.0000 | 0.0000% | = | ok |
| common_mid_and | 3.8K | 0.9850 | 1.0000 | 0.0000% | = | ok |
| three_mid_and | 44 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| five_tier_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| edge_stopword_and | 289 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| singleton_stopword_and | 1 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| disjoint_rare_and | 0 | 1.0000 | 1.0000 | 0.0000% | = | ok |
| must_rare_should_common | 65 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| must_two_should_two | 102.5K | 0.9570 | 1.0000 | 0.0000% | – | ok |
| must_common_should_rare | 214.3K | 0.9900 | 1.0000 | 0.0000% | – | ok |
| must_mid_should_two_rare | 5.8K | 0.9900 | 1.0000 | 0.0000% | – | ok |
| must_phrase_should_common | 275.5K | 0.9650 | 1.0000 | 0.0000% | – | ok |
| common_not_stopword | 4.5K | 1.0000 | 1.0000 | 0.0000% | – | ok |
| stopword_not_common | 627.0K | 0.9420 | 1.0000 | 0.0000% | – | ok |
| rare_not_stopword | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| common_not_rare | 214.2K | 0.9830 | 1.0000 | 0.0000% | – | ok |
| common_not_phrase | 89.5K | 0.9890 | 1.0000 | 0.0000% | – | ok |
| and_two_negatives | 206.0K | 0.9800 | 1.0000 | 0.0000% | – | ok |
| must_should_negative | 11.7K | 0.9970 | 1.0000 | 0.0000% | – | ok |
| phrase_stopwords | 275.5K | 0.9810 | 1.0000 | 0.0000% | – | ok |
| phrase_common_mid | 22 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_rare_stopword | 5 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_three_stopwords | 43.8K | 0.9840 | 1.0000 | 0.0000% | – | ok |
| phrase_repeated_stopword | 420.8K | 0.9770 | 1.0000 | 0.0000% | – | ok |
| phrase_two_mids | 1 | 1.0000 | 1.0000 | 0.0000% | – | ok |
| phrase_and_term | 1.3K | 0.9970 | 1.0000 | 0.0000% | – | ok |
| two_phrases_or | 275.5K | 0.9810 | 1.0000 | 0.0000% | – | ok |
| common_cased | 214.3K | 0.9830 | 1.0000 | 0.0000% | = | ok |
| mid_comma | 5.8K | 0.9920 | 1.0000 | 0.0000% | = | ok |
<!-- END: bench/fts/superfile/quality -->

### Supertable FTS

<!-- BEGIN: bench/fts/supertable/ingest -->
**Supertable FTS — ingest, multi-superfile / object-store (1M docs, 16 commits)**

| Shape | Time | Throughput | Superfiles | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- | --- |
| FTS-only | 25.87 s | 38.7 K/s | 256 | 1.31 GiB | 1.10 GiB | 1.23 GiB |
<!-- END: bench/fts/supertable/ingest -->

<!-- BEGIN: bench/fts/supertable/search -->
**Supertable FTS — search, multi-superfile / object-store (1M docs)**

**OR queries**

| Query | warm | warm +fetch | Peak RSS | Median RSS | P90 RSS | cold open | cold search |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_rare | 1.14 ms | 8.93 ms | 942.10 MiB | 932.93 MiB | 942.10 MiB | 556.11 ms | 272.69 ms |
| single_df1 | 55.22 µs | 2.65 ms | 906.39 MiB | 904.30 MiB | 906.39 MiB | 436.74 ms | 16.64 ms |
| single_common | 1.31 ms | 10.55 ms | 1.15 GiB | 1.07 GiB | 1.15 GiB | 444.48 ms | 360.95 ms |
| two_term_or | 1.16 ms | 10.54 ms | 1.22 GiB | 1.11 GiB | 1.22 GiB | 440.47 ms | 264.00 ms |
| three_wide_or | 1.29 ms | 11.90 ms | 1.20 GiB | 1.09 GiB | 1.20 GiB | 423.31 ms | 361.95 ms |
| three_similar_or | 2.23 ms | 10.79 ms | 1.11 GiB | 1013.32 MiB | 1.11 GiB | 505.38 ms | 397.19 ms |
| five_term_or | 3.39 ms | 12.49 ms | 1.14 GiB | 1.06 GiB | 1.14 GiB | 474.28 ms | 302.61 ms |
| ten_term_or | 7.93 ms | 16.80 ms | 1.18 GiB | 1.07 GiB | 1.18 GiB | 417.63 ms | 608.07 ms |

**AND queries**

| Query | warm | warm +fetch | Peak RSS | Median RSS | P90 RSS | cold open | cold search |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two_term_and | 1.14 ms | 10.09 ms | 1.10 GiB | 1.05 GiB | 1.10 GiB | 488.90 ms | 239.08 ms |
| three_wide_and | 1.40 ms | 11.72 ms | 1.16 GiB | 1.03 GiB | 1.16 GiB | 454.35 ms | 205.77 ms |
| three_similar_and | 1.88 ms | 10.90 ms | 1.18 GiB | 1.04 GiB | 1.18 GiB | 441.45 ms | 203.19 ms |
| five_term_and | 2.13 ms | 11.33 ms | 1.17 GiB | 1.07 GiB | 1.17 GiB | 453.28 ms | 343.62 ms |
| ten_term_and | 2.43 ms | 11.29 ms | 1.14 GiB | 1.06 GiB | 1.14 GiB | 392.86 ms | 304.12 ms |
<!-- END: bench/fts/supertable/search -->

<!-- BEGIN: bench/fts/supertable/quality -->
### Supertable FTS — BM25 top-k parity vs textbook oracle (10M docs, realistic corpus)

_Host: unknown CPU · 16C/16T · macos/aarch64_

Engine top-k graded against a streaming BM25 oracle over the whole corpus, tie-aware (a hit is any returned doc scoring at least the oracle's k-th score). `recall vs BM25` = textbook BM25 with exact doc lengths — the user-facing quality, which pays for the one-byte length quantization and per-superfile avgdl. `recall vs engine BM25` = BM25 with the engine's stored (quantized) lengths, a hit allowed to fall short of the k-th score by the avgdl residual (5.0% at this scale: the oracle normalizes with the corpus-wide average length, the engine with each superfile's own) — gated at 0.99: below it the kernels disagree with their own formula. `max score Δ` = largest relative gap between an engine score and that reference for the same doc — gated at the same 5.0%.

**k = 10**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ |
| --- | --- | --- | --- | --- |
| stopword | 8.4M | 0.9000 | 1.0000 | 0.02% |
| common | 2.1M | 1.0000 | 1.0000 | 0.04% |
| mid | 59.3K | 1.0000 | 1.0000 | 0.05% |
| rare | 628 | 1.0000 | 1.0000 | 0.23% |
| singleton | 1 | 1.0000 | 1.0000 | 1.10% |
| stopword_common_or | 8.4M | 0.9000 | 1.0000 | 0.03% |
| stopword_rare_or | 8.4M | 0.9000 | 1.0000 | 0.23% |
| three_stopword_or | 9.1M | 0.8000 | 1.0000 | 0.05% |
| three_mid_or | 169.8K | 1.0000 | 1.0000 | 0.35% |
| ten_common_or | 6.2M | 0.9000 | 1.0000 | 1.10% |
| stopword_rare_and | 613 | 1.0000 | 1.0000 | 0.23% |
| common_mid_and | 38.7K | 1.0000 | 1.0000 | 0.12% |
| three_mid_and | 360 | 1.0000 | 1.0000 | 2.42% |
| must_rare_should_common | 628 | 1.0000 | 1.0000 | 0.06% |
| must_two_should_two | 1.0M | 1.0000 | 1.0000 | 0.18% |
| common_not_stopword | 45.8K | 1.0000 | 1.0000 | 0.02% |
| phrase_stopwords | 2.8M | 0.8000 | 1.0000 | 0.05% |
| phrase_common_mid | 223 | 1.0000 | 1.0000 | 0.31% |

**k = 100**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ |
| --- | --- | --- | --- | --- |
| stopword | 8.4M | 0.8800 | 1.0000 | 0.03% |
| common | 2.1M | 0.9500 | 1.0000 | 0.05% |
| mid | 59.3K | 0.9800 | 1.0000 | 0.09% |
| rare | 628 | 0.9900 | 1.0000 | 0.79% |
| singleton | 1 | 1.0000 | 1.0000 | 1.10% |
| stopword_common_or | 8.4M | 0.9300 | 1.0000 | 0.07% |
| stopword_rare_or | 8.4M | 0.9900 | 1.0000 | 0.77% |
| three_stopword_or | 9.1M | 0.8700 | 1.0000 | 0.11% |
| three_mid_or | 169.8K | 0.9700 | 1.0000 | 0.98% |
| ten_common_or | 6.2M | 0.8500 | 1.0000 | 1.38% |
| stopword_rare_and | 613 | 0.9800 | 1.0000 | 0.77% |
| common_mid_and | 38.7K | 0.9800 | 1.0000 | 0.28% |
| three_mid_and | 360 | 0.9900 | 1.0000 | 3.45% |
| must_rare_should_common | 628 | 0.9900 | 1.0000 | 0.84% |
| must_two_should_two | 1.0M | 0.9700 | 1.0000 | 0.85% |
| common_not_stopword | 45.8K | 0.9800 | 1.0000 | 0.05% |
| phrase_stopwords | 2.8M | 0.9700 | 1.0000 | 0.12% |
| phrase_common_mid | 223 | 1.0000 | 1.0000 | 1.65% |

**k = 1000**

| Query | matches | recall vs BM25 | recall vs engine BM25 | max score Δ |
| --- | --- | --- | --- | --- |
| stopword | 8.4M | 0.9160 | 1.0000 | 0.05% |
| common | 2.1M | 0.9750 | 1.0000 | 0.10% |
| mid | 59.3K | 0.9870 | 1.0000 | 0.50% |
| rare | 628 | 1.0000 | 1.0000 | 3.28% |
| singleton | 1 | 1.0000 | 1.0000 | 1.10% |
| stopword_common_or | 8.4M | 0.9550 | 1.0000 | 0.13% |
| stopword_rare_or | 8.4M | 0.9760 | 1.0000 | 2.79% |
| three_stopword_or | 9.1M | 0.8700 | 1.0000 | 0.17% |
| three_mid_or | 169.8K | 0.9750 | 1.0000 | 1.50% |
| ten_common_or | 6.2M | 0.8780 | 1.0000 | 1.75% |
| stopword_rare_and | 613 | 1.0000 | 1.0000 | 2.79% |
| common_mid_and | 38.7K | 0.9750 | 1.0000 | 1.11% |
| three_mid_and | 360 | 1.0000 | 1.0000 | 4.06% |
| must_rare_should_common | 628 | 1.0000 | 1.0000 | 2.91% |
| must_two_should_two | 1.0M | 0.9670 | 1.0000 | 1.33% |
| common_not_stopword | 45.8K | 0.9960 | 1.0000 | 0.08% |
| phrase_stopwords | 2.8M | 0.9470 | 1.0000 | 0.27% |
| phrase_common_mid | 223 | 1.0000 | 1.0000 | 3.61% |
<!-- END: bench/fts/supertable/quality -->

### Superfile vector

<!-- BEGIN: bench/vector/superfile/ingest -->
**Superfile vector — ingest, single-superfile / in-memory (1M docs × dim=384)**

| Build | Time | Throughput | Bandwidth | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- | --- |
| 1 writer | 20.61 s | 48.5 K/s | 74.5 MB/s | 3.87 GiB | 1.74 GiB | 2.79 GiB |
| 16 writers | 2.66 s | 376.6 K/s | 578.5 MB/s | 6.93 GiB | 6.85 GiB | 6.93 GiB |
<!-- END: bench/vector/superfile/ingest -->

<!-- BEGIN: bench/vector/superfile/search -->
**Superfile vector — search, single-superfile / in-memory (1M docs × dim=384)**

| Recall target | (p, r) | recall | warm | Peak RSS | Median RSS | P90 RSS | cold open | cold search |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.90 | p=1, r=256 | 0.962 | 1.04 ms | 4.11 GiB | 4.11 GiB | 4.11 GiB | 218.78 ms | 354.58 ms |
| 0.95 | p=1, r=256 | 0.962 | 1.01 ms | 4.12 GiB | 4.12 GiB | 4.12 GiB | 179.32 ms | 215.49 ms |
| 0.99 | p=5, r=256 | 0.998 | 1.55 ms | 4.13 GiB | 4.12 GiB | 4.13 GiB | 384.58 ms | 508.34 ms |
| default | p=8, r=20 | — | 947.29 µs | 4.13 GiB | 4.13 GiB | 4.13 GiB | 353.10 ms | 372.97 ms |
<!-- END: bench/vector/superfile/search -->

### Supertable vector

<!-- BEGIN: bench/vector/supertable/ingest -->
**Supertable vector — ingest, multi-superfile / object-store (1M docs × dim=384, 16 commits)**

| Shape | Time | Throughput | Superfiles | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- | --- |
| vector-only | 24.66 s | 40.6 K/s | 256 | 2.62 GiB | 1.91 GiB | 2.50 GiB |
<!-- END: bench/vector/supertable/ingest -->

<!-- BEGIN: bench/vector/supertable/search -->
**Supertable vector — search, multi-superfile / object-store (1M docs × dim=384)**

| Recall target | (p, r) | recall | warm | Peak RSS | Median RSS | P90 RSS | cold open | cold search |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.90 | p=5, r=1 | 0.988 | 5.13 ms | 2.64 GiB | 2.64 GiB | 2.64 GiB | 2.19 s | 604.99 ms |
| 0.95 | p=5, r=1 | 0.988 | 4.35 ms | 3.75 GiB | 3.75 GiB | 3.75 GiB | 2.00 s | 429.61 ms |
| 0.99 | p=10, r=1 | 0.996 | 5.29 ms | 3.17 GiB | 3.16 GiB | 3.17 GiB | 1.89 s | 466.60 ms |
| default | p=8, r=20 | — | 6.82 ms | 3.46 GiB | 3.45 GiB | 3.46 GiB | 1.96 s | 585.76 ms |
<!-- END: bench/vector/supertable/search -->

### Supertable ingest summary

<!-- BEGIN: bench/supertable/ingest -->
**Supertable — ingest, multi-superfile / object-store (1M docs, 16 commits)**

| Shape | Time | Throughput | Superfiles | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- | --- |
| FTS-only | 53.83 s | 18.6 K/s | 256 | 9.61 GiB | 8.62 GiB | 8.80 GiB |
| vector-only | 28.50 s | 35.1 K/s | 256 | 10.36 GiB | 9.01 GiB | 10.30 GiB |
| SQL | 75.02 s | 13.3 K/s | 256 | 11.42 GiB | 9.44 GiB | 11.02 GiB |
<!-- END: bench/supertable/ingest -->

### Supertable compaction — wide, sparse table (300K rows, 2,500 columns)

_Host: 11-core arm64 laptop · release build · `cargo bench -- wide-sparse`, optimize measured alone (`INFINO_BENCH_WIDE_SPARSE_DIR`) with `/usr/bin/time -l`_

The table's schema grows to 2,500 nullable string, integer and list columns over 30 commits of 10,000 rows; each row fills two of twenty common columns and four of its commit's sixty-column family. Default `optimize`, one merge:

| | stored | columns / superfile | footer / superfile | optimize | peak RSS | peak footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full-width superfiles, previous merge | 248.5 MiB | 1,703 | 413.7 KiB | 14.2 s | 16.9 GB | 19.1 GB |
| full-width superfiles, current merge | 248.5 MiB | 1,703 | 413.7 KiB | 6.0 s | 1.01 GB | 0.92 GB |
| superfiles storing the columns they fill | 147.8 MiB | 81 | 23.1 KiB | 3.5 s | 0.65 GB | 0.52 GB |

The merge holds one null array per type for a batch's empty columns, folds its column statistics as they arrive, and bounds what its body encoder and decoders hold by bytes; a write stores only the nullable columns its rows set.

### Supertable FTS — compaction reorder leaf (5M-doc corpora, 1 GiB superfiles)

_Host: 8-vCPU x86_64 cloud VM · release build · two optimize runs per arm_

The document reorder stops splitting a partition at one posting block (256 documents, `MIN_PARTITION` in `fts/reorder.rs`), up from 32. Measured on two 5M-document tables compacted at a 1 GiB target, each optimize run twice:

| corpus | optimize wall, leaf 32 | leaf 256 | index bytes |
| --- | ---: | ---: | ---: |
| encyclopedia prose, 18 → 3 superfiles | 49.5 s | 48.2 s | −0.07% |
| web crawl, 36 → 6 superfiles | 96 s | 88–95 s | −0.05% |

The splits below a block took 2–4% of the compaction's time and left the index slightly larger; `fts/reorder.rs` says why a leaf-sized round stops paying.

### Superfile SQL

<!-- BEGIN: bench/sql/build -->
**Superfile SQL — ingest, single superfile / in-memory (1M rows: title + category + score)**

| Build | Time | Throughput | Bandwidth | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- | --- |
| 1 writer | 10.10 s | 99.0 K/s | 199.0 MB/s | 4.88 GiB | 3.85 GiB | 4.61 GiB |
| 16 writers | 5.30 s | 188.6 K/s | 379.1 MB/s | 14.08 GiB | 10.77 GiB | 13.42 GiB |
<!-- END: bench/sql/build -->

<!-- BEGIN: bench/sql/query -->
**Superfile SQL — query, single superfile / in-memory (1M rows)**

**Aggregations & count-filters (read + compute, return few rows — not the index A/B)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| agg_max_title | 180.15 ms | 1 | 5.63 GiB | 5.51 GiB | 5.57 GiB |
| filter_category_count | 10.08 ms | 1 | 4.92 GiB | 4.92 GiB | 4.92 GiB |
| filter_rating_count | 7.50 ms | 1 | 4.79 GiB | 4.79 GiB | 4.79 GiB |
| count_star | 6.39 ms | 1 | 4.79 GiB | 4.78 GiB | 4.79 GiB |
| group_by_category | 7.62 ms | 4 | 4.79 GiB | 4.78 GiB | 4.79 GiB |

**Plain Scan (DataFusion only) — selective equality, 1 row (sorted vs unsorted col)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| WHERE title = ?  (sorted col, min/max prunes) | 7.76 ms | 1 | 5.02 GiB | 5.01 GiB | 5.02 GiB |
| WHERE key   = ?  (unsorted col, min/max defeated) | 9.76 ms | 1 | 5.05 GiB | 5.05 GiB | 5.05 GiB |

**FTS-pushdown (DataFusion + Infino) — SAME equality, 1 row (sorted vs unsorted col)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| WHERE title = ?  (sorted col, min/max prunes) | 3.98 ms | 1 | 4.97 GiB | 4.97 GiB | 4.97 GiB |
| WHERE key   = ?  (unsorted col, min/max defeated) | 1.70 ms | 1 | 4.97 GiB | 4.96 GiB | 4.97 GiB |

**Aggregate over FTS candidates — Full Scan (DataFusion only)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| COUNT(*)            key=? (1 row) | 9.89 ms | 1 | 4.97 GiB | 4.97 GiB | 4.97 GiB |
| SUM(rating)         key=? (1 row) | 10.63 ms | 1 | 4.97 GiB | 4.97 GiB | 4.97 GiB |
| MAX(rating)         key=? (1 row) | 11.12 ms | 1 | 4.97 GiB | 4.97 GiB | 4.97 GiB |
| AVG(rating)         key=? (1 row) | 10.05 ms | 1 | 4.97 GiB | 4.97 GiB | 4.97 GiB |
| SUM(rating) bucket IN all (1M rows) | 14.58 ms | 1 | 4.97 GiB | 4.97 GiB | 4.97 GiB |

**Aggregate over FTS candidates — FTS-pushdown (DataFusion + Infino token_match)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| COUNT(*)            key=? (1 row) | 1.95 ms | 1 | 4.93 GiB | 4.93 GiB | 4.93 GiB |
| SUM(rating)         key=? (1 row) | 2.17 ms | 1 | 4.94 GiB | 4.93 GiB | 4.94 GiB |
| MAX(rating)         key=? (1 row) | 2.09 ms | 1 | 4.94 GiB | 4.94 GiB | 4.94 GiB |
| AVG(rating)         key=? (1 row) | 1.87 ms | 1 | 4.94 GiB | 4.94 GiB | 4.94 GiB |
| SUM(rating) bucket IN all (1M rows) | 12.06 ms | 1 | 4.94 GiB | 4.94 GiB | 4.94 GiB |

**Search table functions (bm25 / vector / hybrid / token / exact)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| bm25_search | 913.73 µs | 10 | 4.79 GiB | 4.79 GiB | 4.79 GiB |
| vector_search | 1.31 ms | 10 | 4.79 GiB | 4.79 GiB | 4.79 GiB |
| hybrid_search | 1.26 ms | 10 | 4.79 GiB | 4.79 GiB | 4.79 GiB |
| token_match (all rows) | 67.83 ms | 1000.0K | 5.12 GiB | 5.09 GiB | 5.12 GiB |
| token_match (selective) | 256.05 µs | 1 | 5.00 GiB | 5.00 GiB | 5.00 GiB |
| exact_match | 2.84 ms | 1 | 5.01 GiB | 5.00 GiB | 5.01 GiB |
<!-- END: bench/sql/query -->

<!-- BEGIN: bench/sql/superfile/cold -->
**Superfile SQL — cold query, object-store (1M rows)**

| Query | cold open | cold search |
| --- | --- | --- |
| agg_max_title | 277.21 ms | 1.93 s |
| filter_category_count | 273.12 ms | 268.43 ms |
| filter_rating_count | 251.27 ms | 394.90 ms |
| count_star | 495.55 ms | 69.88 ms |
| group_by_category | 245.43 ms | 174.96 ms |
<!-- END: bench/sql/superfile/cold -->

### Supertable SQL

<!-- BEGIN: bench/sql/supertable/ingest -->
**Supertable SQL — ingest, multi-superfile / object-store (1M rows, 16 commits)**

| Shape | Time | Throughput | Superfiles | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- | --- |
| SQL | 41.30 s | 24.2 K/s | 256 | 2.08 GiB | 1.57 GiB | 1.95 GiB |
<!-- END: bench/sql/supertable/ingest -->

<!-- BEGIN: bench/sql/supertable/warm -->
**Supertable SQL — warm queries, warm cache / object-store (1M rows)**

**Aggregations & count-filters (read + compute, return few rows — not the index A/B)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| agg_max_title | 176.28 ms | 1 | 2.91 GiB | 2.83 GiB | 2.91 GiB |
| filter_category_count | 22.67 ms | 1 | 2.44 GiB | 2.44 GiB | 2.44 GiB |
| filter_rating_count | 20.08 ms | 1 | 2.30 GiB | 2.30 GiB | 2.30 GiB |
| count_star | 19.58 ms | 1 | 2.30 GiB | 2.30 GiB | 2.30 GiB |
| group_by_category | 21.23 ms | 4 | 2.30 GiB | 2.30 GiB | 2.30 GiB |

**Plain Scan (DataFusion only) — selective equality, 1 row (sorted vs unsorted col)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| WHERE title = ?  (sorted col, min/max prunes) | 7.52 ms | 1 | 2.84 GiB | 2.83 GiB | 2.84 GiB |
| WHERE key   = ?  (unsorted col, min/max defeated) | 21.90 ms | 1 | 2.84 GiB | 2.84 GiB | 2.84 GiB |

**FTS-pushdown (DataFusion + Infino) — SAME equality, 1 row (sorted vs unsorted col)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| WHERE title = ?  (sorted col, min/max prunes) | 4.23 ms | 1 | 2.77 GiB | 2.76 GiB | 2.77 GiB |
| WHERE key   = ?  (unsorted col, min/max defeated) | 1.44 ms | 1 | 2.76 GiB | 2.76 GiB | 2.76 GiB |

**Aggregate over FTS candidates — Full Scan (DataFusion only)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| COUNT(*)            key=? (1 row) | 22.55 ms | 1 | 2.77 GiB | 2.76 GiB | 2.77 GiB |
| SUM(rating)         key=? (1 row) | 22.95 ms | 1 | 2.77 GiB | 2.76 GiB | 2.77 GiB |
| MAX(rating)         key=? (1 row) | 23.81 ms | 1 | 2.77 GiB | 2.77 GiB | 2.77 GiB |
| AVG(rating)         key=? (1 row) | 22.56 ms | 1 | 2.77 GiB | 2.76 GiB | 2.77 GiB |
| SUM(rating) bucket IN all (1M rows) | 30.54 ms | 1 | 2.77 GiB | 2.77 GiB | 2.77 GiB |

**Aggregate over FTS candidates — FTS-pushdown (DataFusion + Infino token_match)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| COUNT(*)            key=? (1 row) | 1.69 ms | 1 | 2.76 GiB | 2.76 GiB | 2.76 GiB |
| SUM(rating)         key=? (1 row) | 1.94 ms | 1 | 2.76 GiB | 2.76 GiB | 2.76 GiB |
| MAX(rating)         key=? (1 row) | 1.85 ms | 1 | 2.76 GiB | 2.76 GiB | 2.76 GiB |
| AVG(rating)         key=? (1 row) | 1.84 ms | 1 | 2.76 GiB | 2.76 GiB | 2.76 GiB |
| SUM(rating) bucket IN all (1M rows) | 66.05 ms | 1 | 2.76 GiB | 2.76 GiB | 2.76 GiB |

**Search table functions (bm25 / vector / hybrid / token / exact)**

| Query | p50 | Rows | Peak RSS | Median RSS | P90 RSS |
| --- | --- | --- | --- | --- | --- |
| bm25_search | 2.42 ms | 10 | 2.34 GiB | 2.30 GiB | 2.34 GiB |
| vector_search | 3.75 ms | 10 | 2.37 GiB | 2.34 GiB | 2.37 GiB |
| hybrid_search | 3.66 ms | 10 | 2.37 GiB | 2.36 GiB | 2.37 GiB |
| token_match (all rows) | 109.86 ms | 1000.0K | 2.93 GiB | 2.92 GiB | 2.93 GiB |
| token_match (selective) | 563.35 µs | 1 | 2.83 GiB | 2.83 GiB | 2.83 GiB |
| exact_match | 2.87 ms | 1 | 2.84 GiB | 2.83 GiB | 2.84 GiB |
<!-- END: bench/sql/supertable/warm -->

<!-- BEGIN: bench/sql/supertable/cold -->
**Supertable SQL — cold queries, fresh cache / object-store (1M rows)**

| Query | cold open | cold search |
| --- | --- | --- |
| agg_max_title | 1.77 s | 1.63 s |
| filter_category_count | 1.09 s | 1.71 s |
| filter_rating_count | 1.05 s | 1.53 s |
| count_star | 961.16 ms | 122.19 ms |
| group_by_category | 1.04 s | 876.90 ms |
<!-- END: bench/sql/supertable/cold -->

<!-- BEGIN: bench/fts/superfile/quality-coverage -->
### Superfile FTS — posting form of every quality-battery term (1M docs, realistic corpus)

_Host: unknown CPU · 16C/16T · macos/aarch64_

Every term the quality battery names, with the posting form it took in the graded file(s): `files` holding it, its document frequency summed over them, long-form blocks by encoding (packed / patched / bitset, summed), and the files where it took the short form (`df <= 128`, one bodiless block), the inline df=1 form, or carries a coarse block-max table. The battery is built so every form appears here at the reference scale; a term that moved off its intended form is a corpus, format or threshold change to look at.

**battery terms**

| Term | files | df | packed | patched | bitset | short | inline | coarse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1999 | 1 | 20.8K | 163 | 0 | 0 | 0 | 0 | 1 |
| doc0000001 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| term00001 | 1 | 836.8K | 0 | 0 | 6538 | 0 | 0 | 1 |
| term00002 | 1 | 722.9K | 0 | 0 | 5648 | 0 | 0 | 1 |
| term00003 | 1 | 645.4K | 0 | 0 | 5043 | 0 | 0 | 1 |
| term00030 | 1 | 214.3K | 618 | 0 | 1057 | 0 | 0 | 1 |
| term00031 | 1 | 210.3K | 714 | 0 | 929 | 0 | 0 | 1 |
| term00032 | 1 | 205.9K | 817 | 0 | 792 | 0 | 0 | 1 |
| term00033 | 1 | 201.1K | 953 | 0 | 618 | 0 | 0 | 1 |
| term00034 | 1 | 197.3K | 1008 | 0 | 534 | 0 | 0 | 1 |
| term00035 | 1 | 193.6K | 1049 | 0 | 464 | 0 | 0 | 1 |
| term00036 | 1 | 190.0K | 1130 | 0 | 355 | 0 | 0 | 1 |
| term00037 | 1 | 186.0K | 1126 | 0 | 328 | 0 | 0 | 1 |
| term00038 | 1 | 182.9K | 1138 | 0 | 291 | 0 | 0 | 1 |
| term00039 | 1 | 179.6K | 1163 | 0 | 241 | 0 | 0 | 1 |
| term00100 | 1 | 89.6K | 700 | 0 | 1 | 0 | 0 | 1 |
| term00200 | 1 | 50.0K | 391 | 0 | 0 | 0 | 0 | 1 |
| term00300 | 1 | 35.5K | 278 | 0 | 0 | 0 | 0 | 1 |
| term02000 | 1 | 5.8K | 1 | 45 | 0 | 0 | 0 | 1 |
| term02001 | 1 | 6.0K | 1 | 46 | 0 | 0 | 0 | 1 |
| term02002 | 1 | 5.9K | 2 | 44 | 0 | 0 | 0 | 1 |
| term05000 | 1 | 2.4K | 1 | 18 | 0 | 0 | 0 | 1 |
| term20000 | 1 | 640 | 0 | 5 | 0 | 0 | 0 | 1 |
| term200000 | 1 | 65 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200001 | 1 | 63 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200002 | 1 | 64 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200003 | 1 | 61 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200004 | 1 | 51 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200005 | 1 | 72 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200006 | 1 | 59 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200007 | 1 | 72 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200008 | 1 | 55 | 0 | 0 | 0 | 1 | 0 | 0 |
| term200009 | 1 | 55 | 0 | 0 | 0 | 1 | 0 | 0 |
| term40000 | 1 | 298 | 0 | 3 | 0 | 0 | 0 | 1 |
<!-- END: bench/fts/superfile/quality-coverage -->

### Superfile FTS — posting block length (5M-doc public corpus, 962 + 900 queries)

_Host: 16-vCPU x86_64 cloud VM · fat-LTO build · best of 3 reps per query_

A posting block is one or two sub-blocks of 128 lanes (`SUB_BLOCK_LEN`); the writer picks the length per term by density (`WIDE_BLOCK_MIN_DENSITY` in `builder.rs`). The second sub-block halves the per-block work a reader pays per document (header, skip entry, position group, tf array) and coarsens the block maxima a ranked walk prunes by. Measured against the previous format, every term in one-sub-block blocks, in the same run over the 962-query set (mean of per-query latency ratios):

| shape | every term wide vs one sub-block |
| --- | ---: |
| TOP_10 | 0.94 |
| TOP_100 | 0.94 |
| TOP_1000 | 0.96 |
| COUNT | 0.93 |
| TOP_100_COUNT | 0.94 |

On the 900 held-out queries the same build reads 0.98 / 0.98 / 0.95 / 0.95 (TOP_10 / TOP_100 / TOP_1000 / COUNT). Results were identical to the previous format on every query and shape.

Which terms get the second sub-block, each policy its own build and run, latency relative to every term wide (search = the three top-k shapes, count = the two count shapes) and the superfile data bytes relative to the previous format:

| wide when `df / n_docs` is in | search | count | data bytes |
| --- | ---: | ---: | ---: |
| [0, 1] (every term) | — | — | +0.24% |
| [0.001, 1] (**default**) | +0.3% | +0.5% | +0.07% |
| [0.01, 1] | +2.8% | +1.5% | −0.02% |
| [0.0005, 0.05] | +4.0% | +5.8% | +0.21% |
| [0, 0.01] | +6.1% | +7.7% | +0.26% |
| previous format (none) | +5.3% | +8.3% | — |

The order is the same on the held-out set and on every shape: the gain lives in the common terms, the ones a walk meets in every block it visits; keeping the rare and mid terms narrow costs nothing measurable (a run's noise is ±1–2%) and keeps their pruning at the finer grain. The default is one document in a thousand: the same speed as every term wide, the second-smallest data growth, and a density rather than a count so it carries across corpus sizes. The halved skip entries and block headers pay for most of the one-width-per-256-lanes cost of the doc-id and tf streams.

<!-- BEGIN: bench/diagnostic/hybrid-optimize -->
### Optimize after building a small hybrid table

_Host: Intel(R) Xeon(R) CPU @ 2.80GHz · 8C/16T · 31 GiB RAM · linux/x86_64_

One append of N rows (a 12-word BM25 column and a cosine vector column clustered around 32 centres), then one default `optimize()`, which drains the rows into the hidden vector-cell index and recalibrates its probe laws. Median of 3 fresh tables per shape, local filesystem.

| Rows | Dim | Optimize p50 |
| --- | --- | --- |
| 600 | 64 | 1.32 s |
| 2.4K | 64 | 1.82 s |
| 6K | 64 | 1.95 s |
| 6K | 384 | 2.27 s |
<!-- END: bench/diagnostic/hybrid-optimize -->

<!-- BEGIN: bench/diagnostic/fts-fields -->
### Multi-field BM25 against single-column searches merged in the client

_Host: unknown CPU · 11C/11T · macos/aarch64_

500000 rows in 10 commits; full-text columns title (8 terms), body (60) and tags (3) over a 20000-term Zipfian vocabulary, and labels (one of 8 words, so a label's every match ties); every clause searches the three Zipfian columns, a label clause labels alone. Warm median and p95 of 20 runs. `client, every match` fetches each (clause, column) pair's every match and is exact; `client, top k` fetches each pair's top k, and `overlap` is the share of the exact top k it returns.

| Query | k | fields p50 | fields p95 | client, every match p50 | client, every match p95 | client, top k p50 | client, top k p95 | overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one rare term | 10 | 159.58 µs | 199.21 µs | 221.25 µs | 249.96 µs | 158.08 µs | 173.88 µs | 1.000 |
| one rare term | 100 | 183.96 µs | 197.21 µs | 225.33 µs | 235.46 µs | 151.46 µs | 165.00 µs | 1.000 |
| two mid terms | 10 | 215.50 µs | 237.75 µs | 3.13 ms | 3.32 ms | 221.08 µs | 263.62 µs | 1.000 |
| two mid terms | 100 | 417.83 µs | 476.88 µs | 3.08 ms | 3.19 ms | 348.12 µs | 404.04 µs | 1.000 |
| one common term | 10 | 620.04 µs | 717.46 µs | 86.39 ms | 90.12 ms | 409.42 µs | 448.67 µs | 1.000 |
| one common term | 100 | 1.04 ms | 1.21 ms | 86.54 ms | 89.71 ms | 630.88 µs | 706.08 µs | 1.000 |
| two clauses, mid + rare | 10 | 5.01 ms | 5.27 ms | 1.95 ms | 2.06 ms | 305.83 µs | 345.46 µs | 0.000 |
| two clauses, mid + rare | 100 | 3.25 ms | 3.47 ms | 1.99 ms | 2.12 ms | 501.21 µs | 618.42 µs | 0.780 |
| one label (tied) | 10 | 101.75 µs | 113.58 µs | 10.15 ms | 10.40 ms | 99.46 µs | 122.58 µs | 1.000 |
| one label (tied) | 100 | 165.46 µs | 176.62 µs | 10.05 ms | 10.21 ms | 161.50 µs | 174.88 µs | 1.000 |
| two clauses, label + mid | 10 | 4.70 ms | 5.17 ms | 11.92 ms | 12.33 ms | 264.62 µs | 310.42 µs | 0.100 |
| two clauses, label + mid | 100 | 4.48 ms | 4.76 ms | 11.94 ms | 12.14 ms | 426.46 µs | 509.12 µs | 0.190 |
<!-- END: bench/diagnostic/fts-fields -->

### Analyzer cost — `standard` and `pattern` on host names, URIs and paths

_Host: AMD EPYC 9V45 96-Core Processor · 8C/16T · 63 GiB RAM · linux/x86_64_

`cargo bench -- analyzers`: 1M generated host names, URIs and paths (27.9 MB, fixed seed). Tokenize is the best of 5 single-threaded passes through each tokenizer's inline scan, the path the FTS build takes. Build is one positionless superfile through `SuperfileBuilder`.

| Analyzer | Tokenize | MB/s | M tokens/s | Tokens | Build (positionless) | Stored size |
| --- | --: | --: | --: | --: | --: | --: |
| `standard` | 121.13 ms | 230 | 32.0 | 3.9M | 340.76 ms | 19.2 MB |
| `pattern` | 63.71 ms | 438 | 92.3 | 5.9M | 206.19 ms | 18.6 MB |

`pattern` splits at every character outside `[A-Za-z0-9_]` with a table lookup per byte, so it emits more, shorter tokens (each host label is one) and runs about twice as fast as `standard`'s word-break scan on this text.
