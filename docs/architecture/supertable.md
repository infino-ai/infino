# Supertable

A supertable is infino's table layer over [superfile](./superfile.md)
superfiles. It presents many immutable superfiles as a single table that
supports SQL, full-text, and vector search, while keeping readers
consistent under concurrent writes.

This document describes the table model and its guarantees. The superfile
format is described in [superfile](./superfile.md); the physical files this
layer writes and the pointer chain between them are in
[on-disk layout](./on-disk-layout.md).

## Design

- **Table over superfiles.** A supertable is a set of immutable superfile
superfiles plus a manifest that defines the current contents of the
table.
- **Snapshot reads.** A reader observes a single, consistent snapshot
of the table for its entire lifetime, regardless of writes that land
afterward.
- **Append by commit.** Writes are staged and published as a commit. A
commit produces new superfiles and a new manifest; it never mutates
existing superfiles.
- **Pluggable storage.** Superfile bytes live behind a storage backend,
and the table layer behaves the same way over in-memory, local-disk,
and object storage.

## Public API

A supertable is the table handle an application holds. It is obtained
from a **`Connection`** — the catalog of tables opened with
`connect(uri)`, which creates / opens / lists / drops tables and runs
SQL across them. The handle's public operations are **synchronous
methods on the supertable itself**: `append`, `update`, `delete`, the
search methods (`bm25_search` / `vector_search` / `hybrid_search`,
returning Arrow rows; the unranked `token_match` / `exact_match`), and
`schema`. Alongside them sit the maintenance operations, which an
operator drives rather than an application: `optimize`, `gc`, and the
index repair described below.

Internally those methods drive a **reader** (a pinned, consistent
snapshot) for queries and a single **writer** (staged changes published
by commit) for mutations, with a **stats** view for introspection. The
reader / writer / stats accessors, the manifest, and the superfile
internals behind them are implementation details, never part of the
public surface.

Operations fall into two groups: **Read** and **Write**.

### Read

Reads run through a **reader** — a snapshot pinned at the moment it is
taken, so a sequence of queries observes one consistent view of the
table regardless of concurrent writes.

Every read returns the same shape internally: a list of hits. A hit
references a single row by its superfile and the row's offset within that
superfile, plus a score when the query ranks results. BM25 fills the score
with relevance (higher is better); vector search fills it with distance
under the column's metric (smaller is closer); a SQL filter leaves it
unset.

Those superfile-local hits are the reader's internal representation. The
public `Supertable` search methods resolve each hit to the table's
stable `_id` and return Arrow `RecordBatch` rows. All five (`bm25_search`,
`vector_search`, `hybrid_search`, and the unranked `token_match` /
`exact_match`) take a
column `projection`: `None` returns the engine-native `_id` + `score`
(no scalar decode), and naming columns decodes only those — so
materializing row data is an explicit opt-in (the cheap default is the
right shape for a retrieval step feeding a follow-up fetch).

- **Vector search.** k-nearest-neighbor over a vector column for a
query vector, returning the `k` closest rows ordered by ascending
distance. Per-query recall/latency knobs (number of clusters probed,
rerank breadth) are passed as search options. An optional text predicate
(an FTS-indexed column, a query string, and a boolean mode) restricts the
search to matching rows — pushed into the ranking, not applied as a
post-filter, so the `k` returned are the nearest rows that satisfy the
predicate rather than a thinned-out slice of the global top-`k`.
- **Full-text search.** BM25 over a text column for a query string,
returning the `k` highest-scoring rows ordered by descending score.
Search options carry the boolean combination mode (match any term or
all terms) and default to matching any term.
- **Full-text prefix search.** BM25 over a text column where the query
is expanded as a term prefix, returning the `k` highest-scoring rows.
- **Token match.** The *unranked* counterpart of full-text search:
given a token list and a combination mode, return every row whose
text contains all the tokens (`And`) or any of them (`Or`). No
scoring and no top-k — the score is left unset. This is a set
membership question ("which rows match"), not a ranking.
- **Exact match.** Given a raw string, return every row whose stored
value equals that string exactly. It runs in two passes — a token
match prunes candidate rows from the index, then the candidates' text
is verified against the raw string — so it never scans the whole
column. Tokenization is used only to prune; the match itself is a
raw-string comparison. Also unranked.
- **SQL.** A SQL query over the table's scalar and full-text columns,
returning the matching rows. A `WHERE` clause on a full-text column is
answered from the inverted index wherever the index can bound it
soundly — equality and `IN` through the literal's terms, `LIKE` through
the term dictionary (each literal fragment of the pattern is tokenized;
a token the fragment closes on both sides is required as itself, and a
token bordering a wildcard is widened to the indexed terms it heads,
tails, or sits inside) — with the exact predicate re-checked over the
candidate rows. A plain `standard` column supports prefix, suffix, and
substring patterns; a column with a stopword set or stemmer leaves
`LIKE` to the scan, since its terms are not substrings of the text. A suffix or substring token needs a walk
of the column's whole dictionary, taken only where the superfile's
stored text is large against its vocabulary; otherwise that token is
left to the scan. `ILIKE` is bounded the same way for ASCII tokens,
comparing dictionary terms with the two non-ASCII characters Unicode
case folding places in an ASCII letter's class (the long s `ſ` with
`s`, the Kelvin sign U+212A with `k`) folded to that letter; non-ASCII
tokens under `ILIKE`, and `NOT LIKE`, scan. On a plain `standard`
column, `=`, `IN`, `LIKE` and `ILIKE` on `lower(column)` are bounded like
the same filter on the column, by their ASCII tokens. On any text column,
`=` and `IN` on `lower(column)` also skip a superfile whose stored list of
distinct values, when it has one, holds none of them. `hybrid_search`
ranks within the rows such a filter admits, so it changes the fused
scores. The index bounds the filter by its ASCII words alone, and rows it
cannot rule out are checked against their text, so the rows ranked, and
with them the scores, can differ with how tight that bound is and with
which path answered. Search is
also reachable from SQL through table-valued functions, so a query can
filter, project, join, and order search results alongside scalar
columns:
  - `vector_search(column, query, k)` — vector kNN as a relation.
  - `bm25_search(column, query, k)` and
  `bm25_search_prefix(column, prefix, k)` — full-text / prefix BM25.
  - `token_match(column, query, mode)` and `exact_match(column, value)`
  — the unranked token / exact-match relations. Negation is then a
  SQL composition over them (e.g. `token_match(..,'rust') EXCEPT token_match(..,'compiler')`), keeping it index-bounded rather than a
  dedicated `NOT` engine feature.
  - `hybrid_search(text_col, q_text, vec_col, q_vec, k)` — BM25 and
  vector results fused with reciprocal-rank fusion into one `score`.
  Because each retriever is a relation, hybrid ranking is ordinary SQL
  composition: join or union `vector_search` and `bm25_search` and rank
  by a fusion score. `hybrid_search` packages the most common fusion as
  a single function.
  Each function runs against the reader's pinned snapshot and yields
  the table's `_id`, the projected scalar columns, and a `score`. Vector
  columns are never scanned as SQL columns — they live in the superfile's
  embedded blob — so they are reached only through `vector_search` (or
  `hybrid_search`, which calls it).

The reader also answers cheap snapshot questions — superfile count,
document count, manifest identity — without touching superfile bytes. A
separate **stats** view adds process-level observability (cache
residency, resident memory) for the whole table.

### Write

Writes run through a **writer**: changes are staged on it and made
durable by a single commit; nothing is persisted until commit
succeeds. A commit applies all staged work atomically from the
caller's perspective.

- **Append.** Stage a batch of rows for insertion.
- **Delete.** Stage the removal of every row matching a predicate. The
predicate is resolved against the current snapshot at call time.
- **Update.** Stage a 1:1 replacement of every row matching a
predicate with a supplied batch of equal cardinality.
- **Commit.** Flush all staged appends, updates, and deletes,
publishing a new snapshot of the table.

### Lifecycle

A table is created or opened from a set of options (schema, indexed
columns, tokenizer, storage backend, consistency policy). The options
used to construct the table are readable back from the handle. Read
freshness under concurrent writers is governed by the configured
consistency policy and applied by the engine on every read; callers
never refresh by hand.

## Manifest

The manifest is the source of truth for which superfiles make up the
table at a point in time. It holds table-level configuration (schema,
indexed columns, tokenizer) and an ordered list of superfile entries.

```mermaid
flowchart TD
    reader["Reader<br/>(pinned snapshot)"] --> manifest["Manifest<br/>(immutable snapshot)"]
    manifest --> e1["Superfile entry (summary)"]
    manifest --> e2["Superfile entry (summary)"]
    manifest --> e3["Superfile entry (summary)"]
    e1 --> s1["Superfile bytes"]
    e2 --> s2["Superfile bytes"]
    e3 --> s3["Superfile bytes"]
    s1 --> store["Storage backend"]
    s2 --> store
    s3 --> store
```



The manifest is immutable. Each commit builds a successor manifest and
publishes it atomically; a reader pins the manifest current at the time
it was created and never observes a partially applied commit.
Successor manifests share the superfile entries they carry forward, so
publishing a commit allocates only the new entries rather than copying
the whole list.

Each superfile entry is a summary of one superfile, holding the
information the table layer needs to route and prune queries without
reading the superfile bytes:

- **Location.** A storage-backend identifier for the superfile's bytes.
- **Row range.** The superfile's document count and the range of primary
identifiers it covers.
- **Scalar statistics.** Per-column minimum and maximum values, null
count, exact sum, and either an exact table of the column's values (at
most a few hundred distinct) or a distinct-count sketch, used to skip
superfiles for predicate queries and to feed the SQL planner. On a
persisted table these do not sit in the entry: each manifest part has a
summaries section beside it (one content-addressed object holding every
superfile's statistics, one Arrow batch per column type, with a
directory from column to its rows), and an entry holds its row of that
section. A column that holds one value in every row of a superfile
(null throughout, or one value and no nulls) has no row there: the
entry records the column's id under that value, and the column's
statistics are rebuilt from the value and the superfile's row count. A
writer records a column this way only when the rebuilt statistics equal
the ones it computed from the column, so they always read the same as
the row would have; a column they cannot match keeps its row. A float
column always keeps its row: a float has no exact value table to show
it holds one value, and the scan reads float bounds from the section.
A nullable column no row of a superfile sets is not stored in it at
all, and had no row before either; on a wide table the saving is the
columns false, true or one value throughout, most of a sparse table's
flags. The column itself stays in
the superfile with its values like any other, so any Parquet reader
reads the file as before. A part also writes each distinct physical
schema once, and its entries point at theirs, so a part of many
superfiles of one wide schema holds and decodes that schema once.

Every part is written at part major 4, whether or not it records a
constant column: an engine of an older major would find no statistics
for those columns and answer a count over one from the other
superfiles alone, so it refuses the part instead. A deployment that has
committed with this format cannot be rolled back to an engine of part
major 3; such an engine reads nothing of a table it has committed to.
Upgrade every reader before any writer: a reader still on part major 3
cannot load a table once one writer on major 4 has committed to it.

The loader writes each section into the table's metadata disk
cache, and a handle keeps only the section's header (the part id, the
superfile ids, the directory and the group table): a query decodes the
columns it asks about, reading the type group a column sits in back
from the cache file on first use, every same-typed column's rows with
it, once per handle for as long as the part is cached. The pruner and
the scan read and decode the groups of the columns they test or project
as blocking tasks before they read them, and so do the plan rewrites
that answer from value and null counts, so a query's runtime threads do
not wait on the file. The cache file is verified against the section's
hash when a handle opens it (a file a crash left torn is fetched from
storage again), each group is checked against the hash it had then when
it is read, and the file is pinned in the cache while the handle lives,
so no other object in the cache's budget evicts it. So an open table
costs each section's header, not its bytes, and a handle's statistics
cost grows with the column types its queries touch. A table of
thousands of columns costs a handle no more per superfile than a table
of ten. Only a handle with no cache to read back from (an in-memory
table, storage attached without a cache directory) keeps a section's
bytes. A section that cannot be read, or that is not its part's, leaves
the part's superfiles without statistics for that handle: every prune
keeps them, which is correct, and the load goes on; a group whose cache
file is gone, or no longer holds what was verified, reads the same way,
with a warning, and is read again on the next use, so the handle
recovers once a later load puts the file back. Such a handle never writes those statistics anew from the
nothing it sees: a commit that would rewrite the part first reads every
group of its section and, when one cannot be read, appends to a part of
its own instead, and a commit or a repair that would carry the
unreadable entries is refused, so the statistics wait in the section
for a handle that reads it. The section's size counts with the part's
toward the split cap, since a commit to the part rewrites both; the
rewrite carries the old section's rows over as they are.

The list's major version moves whenever a part's statistics move out
of the list (the summaries section, major 3; the rollups object, major
4). The first commit by an engine of a newer major on any table,
including a maintenance publish that adds no data and the hidden vector
index's sibling, writes the list at that major, and an engine of an
older one refuses it rather than fold a part's rollups from its own
appends alone. So a deployment that has committed cannot be rolled back
past the major it wrote; an older engine reads nothing of that table.

A list that records an idempotency token is written at major 5. A
write may carry a token, an opaque key or a writer's scope with a
rising sequence number; the commit records it in the list it publishes,
so the pointer swap publishes the rows and the token together, and a
write whose token the list already records publishes nothing and
succeeds. Every later commit carries the tokens forward until they
expire (seven days by default, and at most ten thousand keys), and
keeps the time of the newest one dropped, so a caller asking about a
token from before that time is told the answer is unknown rather than
that the token was never there. A table whose writes carry no token
never records one: its list stays at major 4, byte for byte, and older
engines keep reading it. Once retention has dropped every token, the
list returns to major 4.

A third kind of token, a fence, names a writer: a scope, an epoch, and a
sequence number. A writer that commits a fence of a higher epoch than
the one the table holds for its scope takes the scope over. From that
commit on, every commit under the earlier epoch is refused, so a writer
that was replaced but is still running (a paused process, a partitioned
node) can no longer land rows. The takeover also settles that writer's
updates and deletes still in flight: an update whose new rows already
landed has its old rows retired, and any other plan of the earlier
epoch is dropped rather than replayed. A delete checks its fence before
and after each round of tombstone writes; one cut off between the two
settles the bits it wrote and fails as fenced.

An update under any token (a key, a sequence or a fence) publishes its
replacement rows before it lands the tombstone bits that retire its old
rows; an update with no token lands those bits first, unstamped, and its
append publishes the rows and the stamps together. The tokened order is
needed because such an update's append can still be refused after its
WAL is written: fenced by a takeover, or superseded by another attempt
that recorded the token. Its WAL is then dropped, and tombstone bits,
written straight into each superfile's sidecar, cannot be taken back or
told apart from a later writer's. Publishing first means a dropped update
has landed nothing. The cost is a short window, between the append and
the stamp, in which a read can see an old row beside its replacement.

A list that holds a fence is written at major 6, which an engine that
knows only major 5 refuses: such an engine would rewrite the list
without the fences and let the replaced writer commit again. A fence at
epoch zero expires like any token, but a fence above epoch zero never
expires, since dropping it would let the writer it replaced back in. So
once a fence above epoch zero commits, the table stays at major 6 for
good. The same holds once an update or delete is planned under any
token: its WAL carries the token, and an engine that does not know WAL
tokens would replay an update plan that a retry had superseded, landing
its rows twice. The first such plan on a table first commits a mark in
the list, which keeps it at major 6. A table whose writers pass no fence
and whose updates and deletes carry no token stays at major 5 or 4.
- **Full-text summary.** Per text column, the lexicographic range of
its terms and the length statistics BM25 scores with. Which superfiles
hold a given term is not recorded here: that is the table-level term
index's job (below). A table with no storage attached has no term
index and records a term presence filter (a bloom filter over the
superfile's terms) in its place.
- **Vector summary.** Per vector column, a representative centroid and
radius, used to order and route vector queries.

The superfile bytes themselves are held by the storage backend, not the
manifest, so a manifest stays small and cheap to share across many
concurrent readers.

### Partitioned, hierarchical manifest

At scale the entry list is not a single flat array. Superfiles are
assigned to partitions by a partition strategy that is chosen when the
table is created and is immutable thereafter. Within a partition,
entries are grouped into manifest *parts*; a new commit's superfiles
append to a partition's current part until that part crosses a soft
cap on either entry count or compressed size, at which point the next
commit starts a fresh part rather than rewriting the existing one. A
top-level manifest list names the parts and their per-part aggregate
summaries used for pruning, so a query can discard whole parts before
touching any per-superfile entry.

A part's rollups (each column's bounds and null count over the part, and
each full-text column's term range and token totals) grow with the
table's columns, and the list is rewritten whole at
every commit and read whole again by a writer that lost a commit race.
So rollups past a small inline cap live in an object of their own beside
the part, content-addressed and written once with it, and the list
names it. A handle reads each part's rollups once and keeps them; a
refresh reads only those of parts it has not seen, and a commit writes
only the rollups of the part it rebuilds. On a narrow table the rollups
stay inline, where they cost less than a request of their own. A
rollups object that cannot be read leaves its part kept by every prune,
and a commit never rewrites that part, since the rollups it would fold
from what it sees would leave out the part's earlier superfiles. A
full-text query then takes the token totals it scores with from the part
itself, so its scores do not change. An engine that knows only the earlier
object layout, which held the bounds alone, treats the newer object the
same way, so it can still open and write the table.

Parts load on one of two paths, selected by a threshold on part count:

- **Eager.** For a small number of parts, opening the table
parallel-fetches every part up front and exposes the flat union of
their entries. This is the path the flat-iteration query APIs use.
- **Lazy.** Above the threshold, parts are left unloaded and fetched
on first access, so opening a large table does not pull every part
into memory. Coalesced loading ensures concurrent readers of a cold
part share a single fetch.

### The term index

Which superfiles contain a term is answered by one table-level
structure rather than by anything carried per superfile. For every
`(column, term)` the term index records the superfiles that hold it and,
for each, the term's document frequency there, the key of its best
document there (the length-normalized term frequency a score multiplies
the idf by, from which a score ceiling is computed at the query's idf),
and where the term's postings sit in that superfile's bytes. One artifact therefore answers three
questions: where a term lives, how often it occurs table-wide, and where
its postings are. Per-superfile bloom filters would saturate on a large
table and then prune nothing, and inlining every superfile's term
dictionary into its manifest entry would make it most of a decoded
manifest's bytes; the term index keeps both out of the manifest.

The index is looked into, not loaded. A small *root* stays resident: the
superfiles it covers, each with its smallest document id, and per
*layer* the key range and content hash of every *slice*. A slice is a
few megabytes covering one contiguous range of `column`-and-term keys —
a front-coded block dictionary over a postings region — so a lookup
binary-searches the root for the one slice that can hold the key and
reads only what it needs of it: the slice's header and block index in
one request, kept in memory, then the key's block, then its run, each
checked by a crc32c of its own. A slice of an older layout, or a
checked one of 256 KiB or less, is read whole in one request and
checked by its content hash; a prefix scan reads one slice or a few
adjacent ones whole. A slice already on local disk is read from there,
by range or whole by the same rule. Lookups racing for a slice share
one read of its block index. A piece that fails its check is never
read as absent: the lookup reads the slice whole instead.

After a slice is read by range, it is read whole in the background
when the resident budget has free room for it, and kept in memory in
that room; a whole copy never pushes anything else out. With a disk
cache any slice read by range qualifies: it is read from local disk
when it is there, otherwise downloaded and also written to local disk.
Without a disk cache only a slice read by range a second time, while
its block index is still in memory, qualifies. Once memory holds only
block indexes, no slice is read whole in the background any more, so
a hot slice stays ranged, and off local disk if it was not there.
Root and slices are content-addressed and immutable. Slices are cached
on local disk like manifest parts, and both are kept live by garbage
collection for as long as a manifest names them.

Every commit publishes its superfiles' postings in the same atomic
step as their entries: the writer already holds each new superfile's
terms in memory when it finishes building it, spills them, merges the
batch into a *delta* layer, writes the slices and a new root, and
stamps the root's reference on the manifest before the pointer swap.
So a visible superfile always has postings, a crash between the writes
and the swap leaves only orphans for garbage collection, and a lost
race is retried against the winner with re-puts of already-written
slices as no-ops. A commit folds runs of small layers as they pile up;
a maintenance pass folds the larger runs commits leave, one run per
publish, as many layers as the host's free memory and open-file limit
hold and no more bytes than half the free space it downloads into (a
compaction merge's input at least). It folds layers of like size
together, so a byte is rewritten a logarithmic number of times, and drops
a layer of replaced superfiles unread. A fold of every layer, made while
some superfile is dead, numbers the live superfiles afresh once per pass,
which is the only way the list shortens; once at least half of the list
is dead, the pass folds every layer into one when the budget holds them
all.
A fold that loses its publish to commits is applied to the root they
published, so its retry writes one root: the layers it replaced give way
to its output wherever they now sit. A fold that renumbered has the
commits' layers added after it instead, padded so their ordinals hold; a
later renumbering drops the padding. Commits fold only layers up to an
eighth of a slice, and once one folds a layer an optimize fold read, later
optimize folds leave commits the newest run of those layers, until an
optimize finds no commit since the last one. A posting is followed only if
its superfile is still live in the reader's manifest, so a removal never
invalidates the index.

Queries use it at every tier. Superfile selection for a term or prefix
is exact for every superfile the index lists. The choice of which
manifest parts to load goes through it too: routed superfiles' smallest
ids are matched against each part's recorded id range, so a term in one
part loads one part and a term in no part loads none. A ranked query
takes each candidate superfile's score ceiling from the index, opens
superfiles in descending ceiling order through a window the width of the
reader pool, and never opens one whose ceiling is below the running
k-th score — the in-superfile block-max reasoning lifted one level. And
its cursors are built from the index's recorded postings locations, so
the superfile's own dictionary is not read on that path.

A ceiling is a bound on a superfile's best document for one term, and
on a large table nearly every superfile's ceiling for a common term
clears the running k-th score, so a query over common terms opened most
of the table. The index therefore also keeps, per term and per
superfile, a *head*: the term's best documents in that superfile, each
as `(local document id, term frequency, length bucket)` — the facts a
score is computed from, not a score, so a reader computes a candidate's
contribution exactly as the superfile's kernel would (the table's idf
times `tf / (tf + norm)` at the same quantized length) and a one- or
two-term query knows its candidates' scores bit for bit before any open.
A head is ordered by the length-normalized term frequency at the
superfile's own average length and cut into blocks of 64; the blocks
are laid out in *regions*, region `r` holding block `r` of every
superfile deep enough, so one ranged fetch reads the first block of
every superfile and a later fetch deepens one superfile alone. Each
block's directory entry carries the superfile, the block's largest key
and its *tail* — the key of the first document past the block, or past
the head the key of the best document the head left out — which bounds
what the superfile can still hold beyond what was read; a reader scales
a key to the table's average as it scales any stored ceiling. A head
keeps a superfile's whole list when the list is short and its best
documents to a fixed depth otherwise; a per-term cap, when a table sets
one, lowers that depth for every superfile alike. A posting records the
key of its superfile's best document as the term's bound there, so a
ceiling needs no per-superfile statistics to compute. A build writes each slice and tier object to scratch as it
cuts it and uploads from there, so a rebuild of the whole index needs
memory for the uploads in flight, not for the index. The
blocks of every term in a slice sit back to back in that slice's tier
object, named by offset from the run, so a query reads a block with a
ranged fetch (each block carries a checksum) and a term's tier costs the
index a few bytes more in the slice. A tier of no more than a few entries
is written in the run itself instead: on a table of short texts most
terms have a posting or two, and a block's fixed header would outweigh
them.

A ranked query of plain terms merges its terms' tiers before it opens
anything, when the table has learned that this pays: per class of query
(conjunction, disjunction or a mix; a bucket of `k`; of the term count;
of the rarest term's idf) it keeps a running wall of the search with the
merge and without it, alternates until both are measured, takes the
cheaper way and tries the other one query in sixteen. Per superfile it reads the terms' heads a block at a time and
joins them by document, so a document read under several terms is
known with its contributions from each and bounded through the other
terms' tails; from the documents carrying every required term it takes
a lower bound on the k-th score, and from the tails an upper bound on
anything it has not seen. Superfiles whose
upper bound cannot reach the k-th lower bound are not opened, a
conjunction's superfiles that a complete term has shown hold no joint
document are not opened, a conjunction of one or two bare terms whose
required heads are whole is answered from the index without an open,
and the k-th lower bound seeds the floor every kernel prunes against
from its first block. Nothing in the answer
changes — the superfiles that do open run the same kernels against the
same floor semantics — only which superfiles open. Impacts are stored at
the superfile's own statistics and rescaled to the table's as ceilings
are, upward for an upper bound and downward for a lower one.

Heads are gathered where the postings already are: the builder that
writes a superfile hands each term's best documents to a sink as it
writes the term's postings, and the sink spills them as the superfile's
contribution; a superfile built without the sink has its heads read
from its own index with the single-term kernel instead, which gives the
same bytes. The delta layer pools the contributions into tiers, and a
fold re-pools the tiers of the layers it merges. A superfile's bytes are
not changed by any of this. An index written by the layout before tiers
is still read: its bounds, scores at each superfile's own idf, serve
ceilings as they did until a fold rewrites them in the current layout.

A table whose term index is absent or incomplete routes by its entries'
blooms, and its next commit publishes an index that covers only the new
superfiles — the manifest marks it incomplete, and part loading keeps
the summary-based choice until maintenance has indexed every superfile.
Maintenance indexes the superfiles the index does not list a batch at a
time, each batch published as a commit publishes its own postings, so
its cost is bounded by the batch and a stopped pass keeps what it
published. Nothing requires old code to read a new manifest.

A table can keep no term index at all (`SupertableOptions::term_index`
off): its commits publish nothing, its maintenance indexes nothing, and
no index object is written beside its superfiles. Nothing takes the
index's place: a table on storage records no per-superfile term filter,
so a query probes every superfile. That is worth it only where the
index has nothing to route between, as on a table kept at one
superfile, which then saves the index's bytes.

A query that needs a term index the manifest names, and cannot use it,
fails: with `Unsupported` when the root or a slice is in a layout this
engine no longer reads (the message says to run `optimize()` or
`reindex()`, which rebuild it), `Io` when the read failed and may
succeed next time, and `Backend` when the object is gone or corrupt.
Maintenance repairs the first and last kinds by rebuilding from the
superfiles, and a commit on top of them restarts the index from its own
superfiles, marked incomplete. A read that failed for now fails the
optimize too. A failure that every retry would repeat is remembered per
root, so a broken root is fetched once.

## Commit pipeline

A commit turns staged record batches into new superfiles and a new
manifest. It runs in the following stages:

- **Stage.** Appended record batches accumulate in a write buffer. A
commit consumes the current buffer; a size threshold can also trigger
a commit automatically to bound the buffer's footprint.
- **Shard.** The buffered rows are partitioned into balanced shards so
that superfile builds run in parallel, independent of how the caller
batched its appends.
- **Build.** Each shard is built into one superfile, including its
full-text and vector indexes, on a worker pool.
- **Summarize.** Each new superfile's manifest entry is derived — row
range, scalar statistics, and the full-text and vector summaries.
- **Publish.** The superfile bytes are written to the storage backend and
a successor manifest containing the existing and new entries is
published atomically. A commit sealed from rows indexed as they were
appended starts each superfile's upload as soon as that superfile is
built, and publishes the manifest only after every upload has landed.

## Index repair

A superfile's indexes can fall behind what the engine writes today on two
independent axes, and they need different repairs:

- **The layout** — the index blob's version, or a footer that stores a
region key more than once. A blob below the current version, or with a
duplicated key, is rewritten by copying its postings into a current blob;
the terms themselves are fine. Every blob version the engine reads is
current, so a stale version arises only once the current version moves
past one the engine still reads. A blob older than the oldest version the
engine reads is not repaired: it fails to open, with an error that names
the release to reindex it with.
- **The analysis** — which revision of a named analysis chain produced the
terms. Copying postings cannot fix this, so only re-analyzing the stored
text does, and a column whose text was never stored cannot be repaired at
all.

A repair is planned from the files rather than from a journal, so an
interrupted run resumes by re-planning: the superfiles already repaired
are no longer behind and drop out. Each superfile is repaired on its own
and published on its own, so a reader sees either the old file or its
replacement, never a half-repaired table.

The invariants a repair holds to:

- **One in, one out.** A repair never merges or splits, so it leaves the
table's layout exactly as it found it. Reshaping is compaction's job.
- **Rows and ids are unchanged**, tombstoned rows included. Dropping dead
rows would renumber the survivors, so every doc id in the vector blob and
the id sidecar would have to be rewritten.
- **Only the index is rebuilt.** The Parquet body and the vector blob are
copied as raw byte ranges, so a repair never re-encodes a row or decodes
a vector.
- **Deletions survive.** The input's tombstones are carried onto the
output and registered in the same manifest that publishes it — either
step later would leave the file live with its deletions invisible.

Because a repair is planned off one manifest snapshot, a concurrent
compaction can merge a superfile the plan named; that job then finds its
input gone and does nothing, and the merged output is picked up by the
next run rather than this one.

## Storage

Superfile files are stored as ordinary Parquet files. The manifest is a
catalog over those files; it does not change the superfile format. Any
Parquet reader can open an individual superfile file and read its
columnar data directly, ignoring the embedded indexes.

For persistent tables, the storage backend holds three things: the
superfile files, the manifest, and a pointer to the current manifest.
Publishing a commit writes the new superfiles and manifest first, then
swings the pointer in a single atomic step, so a reader resolving the
pointer always lands on a complete manifest. When multiple processes
write the same table, the pointer update is guarded so that a writer
working from a stale manifest cannot silently overwrite another
writer's commit: a conflicting publish is retried with backoff,
refreshing from the current manifest and rebuilding on top, up to a
bounded number of attempts before the commit surfaces a contention
error.

Superfile uploads adapt to size. Below a configurable threshold a
superfile is written in a single put; at or above it the upload is split
into fixed-size chunks driven in parallel, which lowers peak memory
during the write and limits the cost of a transient backend failure
mid-upload.

Range reads are exact-or-error. A read for a byte range yields exactly
that many bytes or a typed error — a reader never sees a silently short
buffer. Recovering from transient backend truncation or connection
flakiness sits beneath this contract, in the storage layer.

Readers may verify the superfile's embedded checksums when opening it.
This is on by default and can be turned off when the underlying
storage already guarantees integrity (a content-addressed object
store, a checksumming filesystem), trading that guarantee for faster
cold opens.

## Disk cache

When a table is backed by remote storage, an optional disk cache keeps
hot superfiles local. A cold query is served from remote byte ranges
while the full superfile is fetched in the background; once a superfile is
resident it is served from a local memory-mapped file. The cache tracks
residency per superfile and is bounded by a configurable budget, evicting
cold superfiles when the budget is reached.

Between those two states, the ranges a cold query reads are kept in a sparse local block file, in 64 KiB blocks, so reading them again is local. The query gets its bytes as soon as they are fetched; writing them to the block file happens afterwards, off the query's thread, so a query doesn't wait on a disk busy with background downloads. The block file's index lists only blocks already safely on disk, so after a restart the cache reuses them and fetches only what was not written yet. The index also names the block file it was written for, so it is never trusted for a newer file created at the same path.

The cache distinguishes on-disk residency from memory residency. An
optional memory budget bounds the mapped working set rather than the
on-disk set: when the resident pages exceed the budget, the oldest
entries are advised out of memory while their backing files stay on
disk, so pages re-fault on next access without a re-download. Eviction
is safe during use because an open reader keeps its mapping alive even
after the on-disk file is unlinked, so in-flight queries finish
correctly and eviction is only ever a reclaim-and-refetch cost.

## Queries

SQL, full-text, and vector search share the same fan-out shape:

1. Start from the reader's pinned manifest.
2. Use the manifest summaries to skip superfiles that cannot match the
  query.
3. Run the per-superfile query against each remaining superfile in
  parallel.
4. Merge the per-superfile results into a single ranked result for the
  table.

Skip pruning reads only the manifest summaries, never the superfile
bytes, and is always conservative: when the manifest cannot prove a
superfile is irrelevant, the superfile is kept. The pruning inputs are:

- **Term queries** use the table-level term index, which names the
  superfiles holding each term exactly (a superfile the index does not
  list — on an incomplete index, or on a table with no storage —
  is tested against its own term presence filter instead).
- **Prefix queries** scan the term index's slices for the prefix; a
  superfile the index does not list is tested against its lexicographic
  term range.
- **Predicate (SQL) queries** use the per-column scalar statistics
  (min/max and null count). `=` / `IN` / same-column `OR` prune on
  min/max; `IS NULL` / `IS NOT NULL` prune on the null count — an
  all-null column records a null-valued min/max plus its null count so
  the all-null case is detectable.
- **Vector queries** use the per-column vector summary to order and
route work.

Pruning can remove work but never a correct result; a kept superfile that
turns out not to match only costs a per-superfile query, while a superfile
is never wrongly dropped.

Full-text and vector search delegate to each superfile's index (the same
search the single-superfile reader runs) and merge globally. SQL is
executed over the columnar (Parquet) data and does not require the
search indexes — but it can still reach them through the search
table-valued functions (`vector_search`, `bm25_search`,
`bm25_search_prefix`, `token_match`, `exact_match`), which run the same
per-superfile index fan-out and hand their results back into the SQL plan
as a relation.

A SQL `WHERE` predicate on a full-text column also uses the index
directly, as the **row-level** companion to the superfile-level term
skip: an equality (and its `AND`/`OR`/`IN` combinations) is resolved
through the term postings to a candidate set of rows, so only those
rows are decoded and the engine re-checks the exact predicate over
them — instead of decoding the whole column and filtering. A predicate
the index cannot bound (negation, range, a non-indexed column) falls
back to a column scan. So a selective filter on an indexed text column
reads work proportional to the matches, not the column size. A hybrid
ranking is then expressed *in SQL* — fuse the `vector_search` and
`bm25_search` relations with a join/union and a fusion score. The
`hybrid_search` table function is a convenience that packages the
common case: it runs the BM25 and vector kernels concurrently and fuses
the two rankings with reciprocal-rank fusion, so a row surfaced by both
retrievers ranks above one surfaced by a single retriever. It is a
SQL-level fusion, not a separate engine kernel.

A `WHERE` over a search table function means *the top k among rows
satisfying the predicate* — never the predicate applied to a global
top-k, which for a selective predicate returns a fraction of k or
nothing. The functions report their filters as inexact, so the
planner both hands them the predicate and re-checks it above them,
and each function narrows its search in three tiers. The manifest
statistics prune superfiles first, with the same leaves a plain scan
uses (scalar min/max, value sets, term-index routing, null counts), so
`WHERE path = 'x'` on a column with no full-text index still opens
only the superfiles whose `path` range can hold `x`. Where the
predicate is on an FTS-indexed column, the candidate plan resolves it
per superfile to the rows that can match, and the kernel admits only
those rows into its top-k heap — `hybrid_search` hands one such scope
to both of its retrievers, so they rank within the same rows before
fusion. `bm25_search` and `bm25_search_fields` first leave out a `LIKE`
that takes a walk of whole dictionaries: they check it against the text
of their best hits, and walk only when those come back short and the
query matches more rows than are cheap to read. Whatever the index could not bound (a scalar column, a
negation, a token superset that the exact predicate trims), the
function makes up by applying the exact predicate to its own resolved
rows and widening the search — doubling k each round — until k rows
survive or a bounded ceiling is reached. `bm25_search`,
`vector_search` and `hybrid_search` go one step further when that
widening ends short at a ceiling below the table's size: they evaluate
the predicate over the rows they can return (`bm25_search` the rows the
query's terms match, `vector_search` and `hybrid_search` the scope's
rows), keep exactly the rows it holds on, and rank once more within
those (`vector_search` through its filtered kernel, over those rows'
allow-sets; `hybrid_search` runs both of its retrievers that way and
fuses them). For `bm25_search` the answer is
then the top k among matching rows however far below the unfiltered
top-k they rank. `vector_search`'s stays approximate: the filtered
kernel probes a bounded number of clusters, so a matching row in a
cluster it never reaches is missed, but rows the predicate rejects no
longer use up the probes; `hybrid_search`'s vector retriever is the
same filtered kernel. The cost of that pass is a decode of the
predicate's columns over those rows, read in bounded chunks against the
connection's memory budget, and paid only by a predicate the widening
could not fill. With no index to narrow the rows, that is a read of the
predicate's columns over every row the statistics keep.
Prefix search stops at the widening and takes only that tier: its term
set is known per superfile, not per query.

### Direct reads

Planning a statement can cost more than reading its rows. Three shapes over
one table are therefore tried without a plan: a page
(`SELECT columns [WHERE …] [ORDER BY columns] LIMIT k`), a `COUNT(*)`, and
groups or totals
(`SELECT keys, aggregates [WHERE …] [GROUP BY keys] [ORDER BY outputs] [LIMIT k]`).
Groups with no order and no limit of their own may also be a named derived
table, as in `SELECT * FROM (groups) d [ORDER BY values] [LIMIT k]`.
A key may be any expression over one row's columns, and the aggregates are
`COUNT`, `SUM`, `MIN`, `MAX` and `AVG`, with `DISTINCT` or `FILTER`.
The superfiles are pruned as for any statement, and the rows come from:

- the live rows of a small table, at most 4,096 after pruning;
- the rows the term index finds for a `keyword` equality or `IN`, when it
  counts few of them.

A count under such a `keyword` condition comes from the term index alone,
less the deleted rows.

The direct read declines, and the statement is planned as usual, when:

- the condition holds a subquery, a `text_match`, or anything else only a
  planned statement runs;
- the condition nests more than 64 expressions one inside another, as a
  chain of 64 comparisons under `OR` does;
- more rows than these would be read;
- an ordered page meets a superfile that is not open here or on local
  disk, so on object storage a page never reads more than its plan would;
- an ordered page has more than 32,768 found rows to sort;
- the columns to check or sort by hold over 4 MiB, or the connection's
  memory budget has no room for them. A page with no order whose files are
  not open here is not held to the 4 MiB;
- the condition may fix a sort column to one value, which a plan then
  leaves out of its sort;
- groups or totals keep more than 4,096 rows, or an index finds more for them,
  meet a superfile that is not open here, or read columns of more than 4 MiB;
- groups are filtered by `HAVING`, or a key names no column;
- groups are ordered by anything but an output's name or place, or, of a derived
  table, by anything but values of its outputs;
- a total has no condition, as the statistics answer it, or names no column
  in its aggregates;
- a `DISTINCT` aggregate reads a float, alone or inside a list or struct;
- the table has more than 64 superfiles and no filter reads an index, for a
  count, and for an ordered page or groups of more than 4,096 rows in all;
- a count has to check rows, and the superfiles left after pruning are more
  than 64, or hold over 256 KiB of the condition's columns when the count
  reads all their rows.

A total read directly is marked as nullable in the answer's schema. A planned
one may not be, when statistics answer it.

A page with no order stops at its last row. It may therefore return rows
where a statement that reads on meets a value its condition cannot cast and
fails.

Rows with equal sort values have no order of their own, in a planned page
or a direct one, so the next page may list them in another. Add a column
with distinct values, such as `_id`, to page through them.

## Concurrency

- **Reader/writer isolation.** Reads and writes do not block each
other. A reader holds an immutable manifest snapshot; a writer builds
new superfiles and a new manifest independently.
- **Atomic publication.** A reader sees either the manifest before a
commit or the manifest after it, never an intermediate state.
- **Writers.** Appends, updates and deletes run side by side, from any
number of threads and processes. Within one process, appends build in
parallel, beside at most one update or delete at a time per table handle,
and publish one at a time; across processes, the compare-and-swap on the
manifest pointer orders commits, and one that loses re-stacks its
superfiles on the winner's manifest and swaps again without rebuilding
them. Every lost race backs off before the next attempt; one lost to a
writer that published since costs no retry budget.
- **Schema and grid.** An append that adds a column runs beside other
appends: one that adds no column lands on a schema that only gained
nullable columns since it was built, reading those columns as null; one
that adds columns rebuilds if another added columns first, since both
minted ids from the same schema. A vector table's first appends each
train a cell grid, and all but the first to publish rebuild against that
one. Schema writes that rename, drop or retype a column take the table's
writer exclusively and wait for the writes in flight.
- **Separate pools.** Query fan-out and superfile builds use separate
worker pools, so background writes do not starve foreground reads.

## Scope

- Superfiles are immutable; updates are expressed by publishing a new
manifest over different superfiles.
- Within one process, commits to a table publish one at a time, and the
handle's in-memory manifest only ever moves forward; writes build in
parallel before publishing.
- Full-text and vector search are distinct query paths; combined
relevance scoring is left to the caller.
