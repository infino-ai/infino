# Superfile

A superfile is infino's superfile format. Each superfile is a single,
self-contained file that is also a valid
[Apache Parquet](https://parquet.apache.org/docs/) file. Standard
Parquet tools read it as an ordinary columnar table; infino reads the
same file as a search superfile, with full-text and vector indexes
available alongside the columnar data.

This document describes the format and its guarantees. The table layer
that composes many superfiles into one queryable table is described in
[supertable](./supertable.md).

## Design

- **Single file.** One superfile is one superfile: the columnar data and
  its search indexes live in the same file, with no per-file sidecars to
  keep in sync. (The *table* keeps a derived term index over its
  superfiles, but it is recomputable from the superfiles and never needed
  to read one.)
- **Parquet-compatible.** A superfile is a standards-compliant Parquet
  file. Any Parquet reader can open it and read the columnar data with
  no infino-specific support.
- **Immutable.** A superfile is written once and never modified in
  place. Changes are expressed by writing new superfiles.
- **Search-native.** Full-text and vector search indexes are part of
  the superfile, not a separate system layered on top of it.

## Layout

A superfile is a Parquet file with index regions placed between the
Parquet row groups and the Parquet footer:

```text
[ Parquet row groups          ]   columnar data
[ Full-text index  (optional) ]
[ Vector index     (optional) ]
[ Stable-id sidecar (optional)]
[ Range index      (optional) ]
[ Parquet footer              ]
```

The footer is a standard Parquet footer. infino records the location
and configuration of its index regions in the footer's key-value
metadata, under a reserved namespace. Parquet readers ignore metadata
keys they do not recognize, so the presence of the indexes does not
affect Parquet compatibility.

## Parquet compatibility

Compatibility is a property of the bytes, not a conversion step:

- The file begins with Parquet data and ends with a standard Parquet
  footer and trailer.
- The schema, row groups, and column data are written by a standard
  Parquet writer.
- The index regions are opaque to Parquet readers and lie outside the
  row-group ranges described by the footer.
- Index metadata is namespaced in the footer's key-value metadata and
  is ignored by readers that do not use it.

As a result, tools such as
[DataFusion](https://datafusion.apache.org/),
[DuckDB](https://duckdb.org/), and
[pyarrow](https://arrow.apache.org/docs/python/) can read a superfile
as a normal table — projecting columns, filtering rows, and running
SQL over the columnar data — without any infino-specific support.
infino uses the same footer to locate the embedded indexes when
full-text or vector search is requested.

```mermaid
flowchart TD
    bytes["Superfile bytes<br/>(one valid Parquet file)"]
    bytes --> pq["Standard Parquet tools<br/>(DataFusion / DuckDB / pyarrow)"]
    bytes --> inf["infino reader"]
    pq --> pqout["Columnar table:<br/>project, filter, SQL"]
    inf --> infout["Columnar data + embedded<br/>full-text and vector search"]
```

## Column encoding

Row groups hold 64Ki rows, and every column chunk is compressed with
zstd. Whether a column is dictionary-encoded is decided per superfile,
per column, by measuring:

- A **dictionary** stores each distinct value once and each row as a
  small index into it. It pays off on a column that repeats values
  (a status, a country, a URL): a row costs a few bits.
- On a column of mostly distinct values (keys, prices, timestamps) the
  dictionary holds nearly every value once more, zstd compresses the
  plain values about as well, and the column grows. Every read that
  touches a row group also decodes its dictionary page first, so a
  point read pays for the whole page to return one row.

The Parquet writer's default is a dictionary on every column, which
falls back to plain values only once a chunk's dictionary page fills.
Instead, the builder encodes the first row group of each superfile both
ways and keeps the dictionary only for the columns where it is smaller.
Nested columns keep the default.

The choice is made wherever rows are encoded: a fresh build, a
compaction merge (from the merged rows, so a compacted superfile is
decided on its own data), and a bulk load. A reindex that rebuilds
only the search indexes carries the column data over unchanged. Each
column chunk records its own encoding, so superfiles written either way
read the same, in infino and in any Parquet reader.

The trial costs two extra encodes of each measured column per
superfile, which on long values (a stored JSON document, page text) can
be most of a build. A column whose data you know sets the choice in its
Arrow field metadata instead, under `infino:dictionary`: `off` writes
plain values, `on` keeps the dictionary, and `auto` (the same as no
key) measures. The value is checked when the table is created or a
batch adds the column, and the column keeps it, so every superfile
written after is encoded that way without a trial:

```python
pa.field("body", pa.large_utf8(), metadata={"infino:dictionary": "off"})
```

## Full-text index

The full-text index is an inverted index supporting
[BM25](https://en.wikipedia.org/wiki/Okapi_BM25) ranking over one or
more text columns. It is built in the following stages:

- **Tokenization.** Each indexed text value is tokenized into terms,
  and the per-document term frequencies and document lengths that BM25
  needs are accumulated as documents are added.
- **Term dictionary.** Indexed terms are stored sorted in small
  front-coded blocks (each term recorded as the suffix it does not
  share with the one before), behind an index of one full key per
  block. The dictionary maps each term to its postings and supports
  exact and prefix lookups by locating one block and decoding it
  sequentially. For a `split_by_non_alpha` column a small **side
  dictionary** follows it, holding the terms a word-start prefix cannot
  find: those with a non-ASCII character, and the pieces of a word
  longer than the tokenizer's cut. A regular expression bounded to
  start a word (`(^|[^a-z0-9])charg`) is then answered from the
  prefix's blocks and the side dictionary instead of every term. A
  file whose side terms pass a megabyte, as on text of mostly non-ASCII
  words, is written without one, and such a pattern walks every term.
- **Posting lists.** For each term, the documents that contain it are
  stored as a delta- and bit-packed posting list together with the
  per-document term frequencies, kept in document order.
- **Block metadata.** Posting lists are divided into fixed-size blocks,
  and each block carries the maximum BM25 contribution any document in
  it can produce. This upper bound lets search skip whole blocks that
  cannot enter the top results.
- **Token positions (opt-in).** A column configured with positions
  additionally stores, for every (term, document) pair, the ordinals at
  which the term occurs — delta-encoded variable-length runs in a
  dedicated region, addressed from the term dictionary so a query
  fetches only the runs it needs. Positions roughly double the column's
  full-text footprint, so they are a per-column choice; they are what
  make exact phrase queries answerable.

A query runs in two stages:

1. Resolve each query term through the term dictionary to its posting
   list.
2. Walk the posting lists in document order, using the per-block upper
   bounds to skip blocks that cannot improve the current top results,
   and rank the surviving documents with BM25.

A **phrase query** (a double-quoted run of words) adds a third step on
a positions-indexed column: the member terms' posting lists are
intersected, and each candidate document is verified by checking the
members' position runs for an adjacent, in-order occurrence. The number
of verified occurrences is the phrase's term frequency, and the phrase
then ranks as a single BM25 atom. Ranked search skips verification for
candidates whose score bound cannot reach the current top results;
counting verifies every candidate, so phrase counts are exact. On a
column built without positions, a phrase query is a typed error, never
a silent bag-of-words approximation.

The same inverted index also answers **unranked token matching**:
resolve the query tokens to their posting lists and intersect them (all
tokens present) or union them (any token present) to get the matching
document set, with no BM25 scoring. This is the boolean retrieval the
table layer's SQL `WHERE` pushdown builds on; ranking and matching share
one set of posting lists. The ordered term dictionary adds **term
expansion**: a walk over one column's keys widens a prefix, suffix, or
substring to every indexed term it covers, which is how a SQL `LIKE`
fragment becomes a union of posting lists instead of a column scan.

Document identifiers in the index are local to the superfile.

## Vector index

The vector index supports approximate nearest-neighbor search over one
or more vector columns, under L2, cosine, or inner-product metrics. It
is built in the following stages:

- **Rotation.** A deterministic random rotation is applied to every
  vector, spreading information evenly across dimensions so that the
  binary codes below are uniformly informative.
- **Clustering (IVF).** Rotated vectors are partitioned into clusters
  with k-means, forming an inverted-file index. A query scans only the
  clusters nearest the query rather than the entire column.
- **Binary codes.** Each vector is encoded as a compact binary
  (one bit per dimension) code derived from its rotated form, using
  [RaBitQ](https://arxiv.org/abs/2405.12497). These codes drive a fast,
  approximate first-pass scan.
- **Rerank payload.** Each vector also carries a rerank representation
  used to order candidates precisely. It is configurable per column:
  full-precision floats, a compact quantized code with a residual
  correction, or none (binary codes only). For cosine columns the
  default is `Sq8FixedResidual`: the same two-byte row layout as
  `Sq8Residual` on a fixed absolute grid (`offset = −1`,
  `scale = 2/255`, residual divisor 256). Codec ID `3` and v2
  cell-directory metadata distinguish it from the locally fitted
  divisor-16 `Sq8Residual` codec, so maintenance can move rerank
  bytes between clusters without requantization. Non-cosine metrics
  still default to locally fitted `Sq8Residual`.
- **Cluster-contiguous storage.** A cluster's centroid metadata, binary
  codes, document identifiers, and rerank payloads are laid out
  together, so evaluating a cluster is a contiguous read.

A query runs in two stages:

1. Score the query against the cluster centroids and select the nearest
   clusters to probe.
2. Scan the binary codes of the probed clusters to build a candidate
   shortlist, then rerank the shortlist with the per-column rerank
   representation and return the top results.

Document identifiers in the index are local to the superfile.

## Range index

The range index answers range and equality predicates over integer,
float, date and timestamp columns that are declared range indexed. The
Parquet statistics already skip the row groups and pages a range cannot
reach, but only when the data is ordered on the column; a column whose
values are spread over every row group (a price, a score, a duration)
skips nothing, and a range over it scans the column. The range index is
the sorted order such a column lacks:

- **Keys.** Each non-null value becomes a 64-bit key that sorts as the
  value does: a signed integer, date or timestamp with its sign bit
  flipped, an unsigned integer as itself, a float through its IEEE total
  order (the order the engine compares floats in).
- **Blocks.** Every column's `(key, row)` pairs are sorted by key and cut
  into blocks of 1024. A block stores its keys as offsets from its first
  key and its rows as row indexes, each bit-packed at the width the block
  or the file needs.
- **Directory.** One entry per column names it by its field id, so a
  renamed column keeps its index and a reused name does not take the old
  column's. One entry per block gives its first and last key, where it
  lies and its checksum. The footer records the directory's length, so a
  reader fetches it whole in one read.

A range finds its blocks by binary search on the directory and reads them
as one contiguous span; the rows of the blocks wholly inside the range
need no key comparison. A count reads only the blocks the range cuts, at
most two, and takes the rest from the directory.

The index is built from the rows as the Parquet body stores them, so a
fresh build, a compaction merge and a rewrite that carries the body all
derive it the same way. A superfile without the region, or one whose
region does not cover a column, answers a range over that column with a
scan.

## Integrity

Index regions are checksummed. The default read path verifies the
checksums when a superfile is opened, so corruption is detected before
any query runs against it.

## Reading from a byte source

A superfile can be opened against a *byte source* instead of a fully
materialized buffer. Because the footer records the exact location of
every region, a reader can address the Parquet row groups and each
index region by range rather than needing the whole file in hand.

A byte source abstracts where those bytes come from — an in-memory
buffer, a memory-mapped local file, or an object store served by
ranged reads. It offers a zero-copy fast path for ranges already
resident in memory and an asynchronous fetch for ranges that are not,
can present a sub-region of a larger object as its own source, and can
overlay a handful of pre-fetched ranges so that the several small
reads issued while opening a superfile are satisfied from one fetch
rather than many round-trips.

Opening this way reads only the metadata ranges the reader needs, not
the whole superfile: the Parquet footer, then the full-text and vector
section headers and directories. The reader does not retain the full
superfile bytes — a source-opened reader cannot hand back the original
Parquet file for a pass-through tool, and a caller that needs that uses
the eager open path instead.

Queries then fetch only the regions they touch. A full-text query
resolves its terms through the dictionary and fetches each term's
posting list on demand; the postings region is never read in full. A
vector query fetches the centroids and then only the blocks of the
clusters it probes. So a superfile on object storage answers a query by
pulling a bounded set of ranges rather than downloading the file
first.

## Scope

- A superfile is a single superfile. Querying across many superfiles is the
  table layer's responsibility (see [supertable](./supertable.md)).
- A superfile is immutable and is queryable only once it is fully
  written.
- Full-text search is bag-of-words by default: BM25 ranking and
  unranked token matching (AND/OR) both run over the same posting
  lists, and token positions are stored only for columns that opt in.
  On a positions-indexed column, quoted phrases are first-class query
  atoms (see the full-text index section); on any column,
  exact-string matching of a whole value is a two-pass operation — a
  token-AND prune on the index to gather candidate rows, then a
  raw-value verification against the stored column.
