# How Infino works

![Your app queries Infino, which caches in RAM and on disk over Parquet on object storage](../assets/readme/one-parquet-copy.svg)

## The indexes live inside the Parquet file

- Each write produces one Parquet file with the BM25 and vector indexes embedded in it.
- Any Parquet reader — DuckDB, pyarrow, DataFusion — opens that file and sees a normal
  table. Infino opens the same file and also finds its indexes.
- There is no separate index artifact to build, ship, or keep in sync, and nothing to load
  at startup. A Lucene index is its own copy of the data; teams that also want it in a data
  lake run a pipeline to keep the two in step.

## A query reads byte ranges, not files

- The indexes are sorted by term and by vector cluster, so a top-10 turns into a short list
  of byte offsets. On object storage, that is a few HTTP range requests, not a download.
- One object-store request takes 20–100 ms.
- Fetched ranges are kept in a local disk cache and memory-mapped. A repeated query makes
  zero network requests and answers in 125 µs.
- The cache shrinks under memory pressure and empties on an idle table. Queries refill it.

## The text scorer is picked per query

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

## Vector search is a three-stage funnel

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

## Commits swap a manifest

- A table is a set of immutable files plus a manifest that lists them. A commit writes new
  files, then replaces the manifest in one atomic step: all of its rows appear, or none.
- A reader keeps the manifest it opened and finishes on that version. It never waits on a
  writer and never sees half a commit.
- No lock service, no leader election.

## `optimize()` fits the index to the data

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
[`src/config/config.yaml`](../../src/config/config.yaml).
