# On-disk layout

The files infino writes under a database root, and how a read walks from the root down to the [superfile](./superfile.md) that holds the data. The single-file superfile format is described in [superfile](./superfile.md); the table model and commit protocol in [supertable](./supertable.md). This document is the physical view: what is on disk, and which file points to which.

Everything on disk is immutable except the two `current` pointer files. A commit writes new immutable files first, then atomically renames one pointer to publish them, so a reader sees either the state before a commit or the state after it, never a partial one.

## Directory tree

Legend: `dir/` is a directory, a bare name is a file. `stores` is its main contents, `used` is what reads it.

```text
mydb/                                     database root (the connect() path)
│
├── _catalog/
│   └── current                           JSON · the catalog
│       ├ stores : catalog_id; tables{ name -> { location, schema_ipc,
│       │          fts[], vectors[], created_at_unix } }
│       └ used   : read on connect() to resolve a table name to its subtree
│
├── table1-18bf675d94bf6360-0/            one table (name "table1")
│   │                                     dir = {name}-{nanos:x}-{seq:x}; a re-created
│   │                                     table lands on a fresh subtree (drop-safe)
│   │
│   ├── _supertable/
│   │   └── current                       text KV · the live-version pointer
│   │       ├ stores : manifest_id, manifest_uri, content_hash=blake3:...
│   │       └ used   : the only file ever atomically renamed = the commit barrier
│   │
│   ├── manifest/
│   │   └── manifest-000004.json          JSON · immutable manifest version
│   │       ├ stores : parts[] (each: uri + content_hash, the summaries
│   │       │          section's uri + hash + size, and the part's rollups:
│   │       │          inline when small, else the rollups object's uri + hash
│   │       │          + size), schema, fts/vector column specs, partition
│   │       │          strategy, the idempotency tokens commits recorded;
│   │       │          format 4.0, or 5.0 while it records a token (majors
│   │       │          1 to 3 still read)
│   │       └ used   : one written per commit (NNNNNN bumps); names the live parts.
│   │                  The first commit by an engine of a newer major, a no-data
│   │                  maintenance publish or the hidden index's sibling
│   │                  included, writes that major, which an engine of an older
│   │                  one refuses: a deployment that has committed cannot roll
│   │                  back past it
│   │
│   ├── manifest-parts/
│   │   └── part-<blake3>.avro.zst        Avro+zstd · immutable, content-addressed
│   │       ├ stores : superfiles[] entries, each with uri, n_docs, id_min/max,
│   │       │          the file's physical schema (each distinct schema once per
│   │       │          part, entries pointing at theirs), its columns that
│   │       │          hold one value in every row (null throughout, or one
│   │       │          value and no nulls), grouped by value with the ids
│   │       │          of each, as one Arrow IPC batch (those columns get no row in the
│   │       │          summaries section); format 4.0 (majors 1 to 3 still read),
│   │       │          term range + BM25 length statistics (a term bloom only
│   │       │          on a table with no storage attached); per-column
│   │       │          statistics inline only in parts written before the
│   │       │          summaries section, and in the hidden vector index's
│   │       └ used   : the superfiles a version holds; what a handle keeps resident
│   │
│   ├── manifest-summaries/
│   │   └── summ-<blake3>.bin             binary · magic "ISUM", immutable, content-addressed;
│   │                                     one per part, named by the part's list entry
│   │       ├ stores : every superfile's per-column scalar statistics (min/max,
│   │       │          null count, sum, sketch, value table) as Arrow IPC batches,
│   │       │          one per column type, with a directory from column to its rows
│   │       └ used   : skip-pruning and planner statistics; a column is decoded
│   │                  on request, so a handle's cost does not grow with the column count
│   │
│   ├── manifest-rollups/
│   │   └── roll-<blake3>.bin             binary · magic "IROL", immutable, content-addressed;
│   │                                     one per part whose rollups pass the inline cap,
│   │                                     named by the part's list entry
│   │       ├ stores : the part's per-column bounds and null counts, folded over its
│   │       │          superfiles, as one Arrow IPC batch, and per full-text column its
│   │       │          term range and token totals as JSON, after a header with the
│   │       │          part's id (version 1, bounds alone, still read)
│   │       └ used   : the list-level pruner, full-text scoring, the commit's fold of the latest part;
│   │                  a handle reads each once, so the list a commit rewrites stays
│   │                  small however wide the table
│   │
│   ├── term-index/                       written by every commit that adds a superfile
│   │   ├── root-<blake3>.bin             binary · magic "INFTIDX1", immutable,
│   │   │                                 content-addressed; the manifest names one
│   │   │       ├ stores : the covered superfiles (uuid + smallest doc id) and,
│   │   │       │          per layer, every slice's key range, hash and the
│   │   │       │          hash of its tier object
│   │   │       └ used   : resident; binary-searched to find the slice for a term
│   │   ├── slice-<blake3>.bin            binary · magic "INFTSLC1", immutable,
│   │   │                                 content-addressed, a few MB each
│   │   │       ├ stores : one contiguous range of (column, term) keys: a front-coded
│   │   │       │          block dictionary over runs of postings (superfile ordinal,
│   │   │       │          df, the key of the term's best document there, the key
│   │   │       │          past its head, postings location) and the term's tier
│   │   │       │          reference — a few entries inline, else its chunks in
│   │   │       │          the slice's tier object
│   │   │       └ used   : exact term routing, part selection, ceiling-ordered
│   │   │                  opening, and cursor build without the superfile dictionary
│   │   └── tier-<blake3>.bin             binary, immutable, content-addressed, one
│   │                                     per slice; read by ranged fetches
│   │           ├ stores : per term, its heads — each superfile's best documents as
│   │           │          (row, term frequency, length bucket) — in blocks of 64
│   │           │          laid out region-major (region r holds block r of every
│   │           │          superfile), each chunk a CRC'd directory of (superfile,
│   │           │          best key, tail) entries and CRC'd block bodies
│   │           └ used   : the pre-open merge of a ranked query: per-superfile
│   │                      score bounds, the k-th-score threshold, superfiles
│   │                      answered from the index
│   │
│   ├── data/
│   │   └── <superfile>.sf.parquet        the superfiles: seg-<uuid>, or <stem>-<uuid> when appended with a source name
│   │       ├ stores : valid Parquet columns + embedded BM25 + vector index,
│   │       │          all in one file
│   │       └ used   : the actual data + search; immutable, never rewritten
│   │
│   ├── superfiles/                       not superfiles: tombstone sidecars only
│   │   └── <superfile_id>.tombstones     binary · magic "INFTOMB\0"
│   │       ├ stores : a RoaringBitmap of deleted row positions in the
│   │       │          superfile of that id (+ optional compaction seal record)
│   │       └ used   : update/delete tombstones rows instead of rewriting a superfile
│   │
│   └── wal/
│       └── mutations/                    write-ahead log for update/delete
│           ├── <walid>.json              state-doc: the pending mutation + its state
│           └── <walid>.arrow             IPC sidecar with the new rows (UPDATE only)
│               ├ stores : one entry per in-flight mutation (walid is a time-ordered id)
│               └ used   : crash recovery; drained after commit, so empty at rest
│
└── table2-18bf9efdf7479d90-0/           second table, identical shape
    └── ...                               (a table with no vector column has vectors[]
                                          empty in the catalog and no vector index)
```

## Logical view

Who points to whom, and how many. The catalog lists many tables; each table pins exactly one live manifest; that manifest lists many parts; each part carries many superfile entries; each entry names exactly one superfile. table2 has the same shape and is collapsed here to save room.

```text
                        ┌─────────────────────┐
                        │  _catalog/current   │
                        └──────────┬──────────┘
                                   │ tables[name].location
               ┌───────────────────┴───────────────────┐
               ▼                                       ▼
      ┌──────────────────┐                    ┌──────────────────┐
      │ table1/          │                    │ table2/          │
      │  _supertable/    │                    │  _supertable/    │
      │  current         │                    │  current         │
      └────────┬─────────┘                    └────────┬─────────┘
               |                                       |
               │ manifest_uri                          │ manifest_uri
               ▼                                       ▼
   ┌───────────────────────┐                ┌───────────────────────┐
   │ manifest-000004.json  │                │ manifest-000001.json  │
   └───────────┬───────────┘                └───────────────────────┘
               │ parts[].uri                    (same shape below)
               │
               |
               ├──▶ ┌──────────────────┐  superfiles[].uri
               │    │ manifest part 1  │─ entry ━━━━━▶ seg-A.sf.parquet ╌╌╌╌╌▶ A.tombstones
               │    │  (avro.zst)      │─ entry ━━━━━▶ seg-B.sf.parquet ╌╌╌╌╌▶ B.tombstones
               │    └──────────────────┘
               │
               └──▶ ┌──────────────────┐
                    │ manifest part 2  │─ entry ━━━━━▶ seg-C.sf.parquet ╌╌╌╌╌▶ C.tombstones
                    │  (avro.zst)      │─ entry ━━━━━▶ seg-D.sf.parquet ╌╌╌╌╌▶ (none yet, as nothing deleted/updated)
                    └──────────────────┘

   Legend
     seg-X            = data/seg-<id>.sf.parquet   (the superfile: Parquet + BM25 + vector;
                        data/<stem>-<id>.sf.parquet when the rows were appended with a
                        source name — the stem is a label, the id keeps the key unique)
     X.tombstones     = superfiles/<id>.tombstones (shares the superfile's id)

     ━━━━━▶   stored pointer: the labelled field names the next file
     ╌╌╌╌╌▶   NOT a stored pointer: derived from the superfile id; the
              tombstone file appears only after a row in it is deleted
```

Every hop below the two pointer files is content-addressed with a blake3 hash, so identical bytes always resolve to the same uri. A commit that does not touch a part reuses its existing entries by uri, so successive manifests can point at the same superfile bytes.

## Notes

- `data/` holds the superfiles; `superfiles/` holds only their tombstones. The directory name is misleading.
- The live set is whatever the current manifest names. An update writes a new superfile and tombstones the old one, so `data/` accumulates more `.sf.parquet` files than the table's live row count until GC removes the dead ones.
- `wal/mutations/` is normally empty. A `<walid>.json` (and, for UPDATE, its `.arrow` sidecar) exists only while a mutation is in flight or was interrupted; the next recovery sweep drains it.
- `term-index/` is derived, not source data: every posting can be recomputed from its superfile's own dictionary, and a reader that cannot load the root or a slice routes by the manifest summaries instead. Every commit that adds a superfile appends a delta layer and a new root; a maintenance pass (`optimize`) folds the deltas into one base, keeping any deltas committed while it ran after that base (or re-indexing their superfiles on top of it), for the next pass to fold. A removal never invalidates it: a posting is followed only if its superfile is still listed by the reader's manifest, so a stale index is incomplete, never wrong. Superseded roots and slices age out through GC like every other derived artifact.

## Source references

Anchored by symbol so they survive line moves:

| On disk | Defined by | File |
| --- | --- | --- |
| table subtree name `{name}-{nanos:x}-{seq:x}` | `unique_location` | [src/catalog/mod.rs](../../src/catalog/mod.rs) |
| `_supertable/current` pointer text format + atomic-rename commit | `PointerFile`, `POINTER_PATH`, `commit_manifest` | [src/supertable/manifest/commit.rs](../../src/supertable/manifest/commit.rs) |
| `manifest/manifest-NNNNNN.json` and `manifest-parts/part-<hash>.avro.zst` names | `MANIFEST_DIR`, `MANIFEST_PARTS_DIR`, `manifest_uri` | [src/supertable/manifest/commit.rs](../../src/supertable/manifest/commit.rs) |
| `data/seg-<uuid>.sf.parquet` name | `SuperfileUri::storage_path` | [src/supertable/manifest/mod.rs](../../src/supertable/manifest/mod.rs) |
| `data/<stem>-<uuid>.sf.parquet` name (source-named) | `SuperfileEntry::storage_path`, `superfile_stem` | [src/supertable/manifest/mod.rs](../../src/supertable/manifest/mod.rs) |
| manifest-part Avro schema (`superfiles[].uri`, summaries) | `SuperfileEntry` schema | [src/supertable/manifest/part.rs](../../src/supertable/manifest/part.rs) |
| `manifest-summaries/summ-<hash>.bin` name and layout: header with the part's id, superfile ids, directory, one IPC batch per column type | `MANIFEST_SUMMARIES_DIR`, `summaries_uri`, `SummariesSection` | [src/supertable/manifest/summaries.rs](../../src/supertable/manifest/summaries.rs) |
| `manifest-rollups/roll-<hash>.bin` name and layout: header with the part's id, the bounds as one IPC batch, the full-text facts as JSON; the inline cap | `MANIFEST_ROLLUPS_DIR`, `rollups_uri`, `INLINE_ROLLUPS_MAX_BYTES`, `encode`, `parse` | [src/supertable/manifest/rollups.rs](../../src/supertable/manifest/rollups.rs) |
| `wal/mutations/` state-doc + `.arrow` sidecar | `WAL_DIR`, `WalStore` | [src/supertable/wal/persistence.rs](../../src/supertable/wal/persistence.rs) |
| `superfiles/<id>.tombstones` sidecar paths | `SUPERFILES_DIR`, `tombstones_path` | [src/supertable/wal/persistence.rs](../../src/supertable/wal/persistence.rs) |
| tombstone binary format (`INFTOMB\0` + RoaringBitmap) | `MAGIC`, layout doc | [src/supertable/wal/tombstones_codec.rs](../../src/supertable/wal/tombstones_codec.rs) |
| `term-index/root-<hash>.bin`, `slice-<hash>.bin` and `tier-<hash>.bin` names, root and slice binary layouts, posting and run encoding, the layout before tiers still read | `STORAGE_PREFIX`, `ROOT_MAGIC`, `SLICE_MAGIC`, `Root`, `Slice`, `Posting`, `Run` | [src/supertable/manifest/term_index/format.rs](../../src/supertable/manifest/term_index/format.rs) |
| tier object layout: chunks of a directory and blocks of 64 entries, region-major, a CRC per directory and per block | `TierChunk`, `TierDirectory`, `BLOCK_ENTRIES`, `encode_tier` | [src/supertable/manifest/term_index/tier.rs](../../src/supertable/manifest/term_index/tier.rs) |
| term-index build: per-superfile contributions, k-way merge into slices, delta layers | `ContributionWriter`, `build_layer`, `append_delta` | [src/supertable/manifest/term_index/build.rs](../../src/supertable/manifest/term_index/build.rs), [mod.rs](../../src/supertable/manifest/term_index/mod.rs) |
