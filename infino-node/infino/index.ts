// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//
// Public Node.js API for infino. Pass arrays of objects (or apache-arrow
// Tables) in; get plain records out. `{ arrow: true }` on a search or
// query returns an apache-arrow `Table` instead of records.

import * as arrow from "apache-arrow";
import { connect as nativeConnect, IndexSpec, builderId } from "./native.js";

export { IndexSpec };
export type { FtsOptions } from "./native.js";

/** Infino's build identifier (version + build hash). */
export const BUILDER_ID: string = builderId();

const STREAM = "stream";

// Options the engine no longer takes, with what replaces each. The addon
// drops unknown keys, so these throw rather than be silently ignored.
const REMOVED_SEARCH_OPTIONS: Record<string, string> = {
  stats: "term search scores with table-wide statistics; prefix search and lazily loaded tables score each segment with its own",
};
const REMOVED_REINDEX_OPTIONS: Record<string, string> = {
  trustWriterAnalysis: "every superfile records its analysis revision",
};

/** Throws a `TypeError` naming the first removed option `opts` carries. */
function rejectRemovedOptions(call: string, opts: object | null | undefined, removed: Record<string, string>): void {
  if (opts == null) return;
  for (const key of Object.keys(opts)) {
    if (Object.hasOwn(removed, key)) {
      throw new TypeError(`${call}: option \`${key}\` is not supported: ${removed[key]}`);
    }
  }
}

// --- public types ---

/** Vector distance metric. `l2` and `dot` are accepted spellings of `l2sq`
 * and `negdot`, matching the Python binding and the hosted API. */
export type Metric = "cosine" | "l2sq" | "l2" | "negdot" | "dot";
/** Boolean mode for multi-term FTS queries. */
export type BoolMode = "or" | "and";
/** A row from a query/search when not materializing to Arrow. */
export type RowRecord = Record<string, unknown>;
/** A plain `{ column: type }` schema descriptor for `createTable`. */
export type SchemaDescriptor = Record<string, string | { vector: number }>;
/** Accepted shapes for `Table.append`. */
export type AppendData = RowRecord[] | arrow.Table | arrow.RecordBatch | Buffer | Uint8Array;

/** A column's index in the schema document: full-text, vector, or range. */
export type ColumnIndex =
  | { kind: "fts"; analyzer: string; stopwords?: string; stemmer?: string; positions: boolean; stored: boolean; k1: number; b: number }
  | { kind: "vector"; metric: Metric; rot_seed: string; rerank_codec: string }
  | { kind: "range" };
/** One field of the schema document. `type` is the document's type vocabulary (`"i64"`, `"large_utf8"`, …); a vector column carries `dim`. */
export interface SchemaField {
  id: number;
  name: string;
  type: string;
  dim?: number;
  nullable: boolean;
  index?: ColumnIndex;
  converting_from?: { type: string; dim?: number };
}
/** The schema document `Connection.schema` returns. */
export interface TableSchema {
  schema_id: number;
  last_field_id: number;
  max_fields: number;
  max_depth: number;
  fields: SchemaField[];
  tombstoned: number[];
}
/** One field of a schema patch: a new column (`type` required), or a change to a live one addressed by `id` or `name`. */
export interface SchemaFieldPatch {
  id?: number;
  name: string;
  type?: string;
  dim?: number;
  nullable?: boolean;
  index?: ColumnIndex;
  dropped?: boolean;
}
/** What `Connection.schema(name, patch)` accepts: the document's own shape, every key optional. */
export interface SchemaPatch {
  fields?: SchemaFieldPatch[];
  max_fields?: number;
  max_depth?: number;
}

/**
 * What a preview operation of Infino Cloud answers with: the parsed JSON body
 * of the service's answer for that route, unchanged, under the field names
 * the service uses. A field the service left out is absent (not `null`), and
 * since the routes are in preview an answer may carry fields that are not
 * described anywhere in this package. The fields known today are those of
 * the matching response type in the Rust crate's `infino::hosted` module.
 *
 * Numbers are JavaScript numbers: the answer is read with `JSON.parse`, so an
 * integer above `Number.MAX_SAFE_INTEGER` (2^53 - 1) is rounded. The service
 * sends 64-bit integers in the millisecond timestamps (`*_ms`), the byte,
 * row, vector and token counts (`storage_bytes`, `logical_bytes`,
 * `bytes_read`, `rows`, `rows_committed`, `rows_total`, `vectors`,
 * `write_millitokens`, `inference_tokens`, `model_tokens`, a sync file's
 * `size`), which stay exact at any realistic size, and in the `hashes` of a
 * table card's `sketches`, which use the full 64 bits and are rounded. Use
 * the Python binding, which reads integers exactly, when those values matter.
 */
export type HostedAnswer = Record<string, any>;

/** Options of {@link Connection.find}, under the service's field names. */
export interface FindOptions {
  projection?: string[];
  group_by?: string;
  line_base?: string;
  ignore_case?: boolean;
  limit?: number;
  rerank?: { question: string; k?: number };
}

/** Options of {@link Connection.tableCard}. */
export interface TableCardOptions {
  tier?: string;
  question?: string;
  whole?: number;
  families?: number;
  pattern?: string;
  limit?: number;
}

/** Options of {@link Connection.promptCards}. */
export interface PromptCardsOptions {
  tier?: string;
  question?: string;
  overview?: boolean;
}

/** Options of {@link Connection.subAgent}, under the service's field names. */
export interface SubAgentOptions {
  table?: string;
  tables?: string[];
  projection?: string[];
  k?: number;
  answer?: boolean;
  context?: string;
  facts?: { row: RowRecord; table?: string }[];
  include_transcript?: boolean;
  max_turns?: number;
  max_wall_secs?: number;
  playbook?: string;
}

/**
 * What {@link Connection.load} takes: a load in the service's shape. Only
 * `source` is required; the other fields are passed through as given.
 */
export interface LoadRequest {
  source: { kind: string; bucket?: string; prefix?: string; region?: string; [field: string]: unknown };
  table?: string;
  format?: string;
  [field: string]: unknown;
}

/**
 * Storage and cache config the `connect` URI can't carry. All optional.
 *
 * Which options apply depends on the backend: `apiKey`, `requestTimeoutMs` and
 * `allowHttp` are for a hosted (Infino Cloud) connection, while the
 * storage/cache options — `storageOptions`, `cacheDir`, `cacheBudgetBytes`,
 * `coldFetchMode`, `validate` — apply to **local connections only**; Infino
 * Cloud manages storage, so it ignores them.
 * `connectionMemoryBudgetBytes` applies to both.
 */
export interface ConnectOptions {
  /**
   * Credentials/tuning for the URI-selected backend, keyed by `object_store`
   * config strings (`aws_*` / `azure_*` / `google_*`). An unknown key is
   * rejected at `connect`.
   */
  storageOptions?: Record<string, string>;
  /** Local disk-cache directory for remote-backed tables. */
  cacheDir?: string;
  /** Disk-cache budget in bytes. */
  cacheBudgetBytes?: number;
  /**
   * Per-connection heap budget in bytes: the working memory ingesting and
   * querying use. Crossing it throws an Error whose message starts with
   * `ConnectionMemoryBudgetError:`, instead of risking an out-of-memory crash.
   * `0` or omitted measures without enforcing. Separate from `cacheBudgetBytes`
   * (the disk cache). See
   * https://infino.ai/docs/guides/storage#connection-memory-budget
   */
  connectionMemoryBudgetBytes?: number;
  /** How cold misses are serviced. */
  coldFetchMode?: "hybrid_with_prefetch" | "range_only" | "lazy_foreground_with_background_fill";
  /**
   * Probe the object store at `connect` (default `false`). `true` fails fast
   * on bad credentials instead of on the first table operation.
   */
  validate?: boolean;
  /**
   * API key for a hosted (`https://<host>/<database>`) connection, sent as a
   * bearer credential. Ignored by local backends. Falls back to the
   * `INFINO_API_KEY` environment variable when omitted.
   */
  apiKey?: string;
  /**
   * Deadline for each request on a hosted connection, in milliseconds, from
   * connecting to the last byte of the answer. Past it the call throws an
   * Error whose message starts with `Unavailable:`. Default 620000, a little
   * past the longest a hosted request can run (600 s). A write that times out
   * may still commit, so check before reissuing it. Ignored by local backends.
   */
  requestTimeoutMs?: number;
  /**
   * Allow a hosted target over plaintext `http://` to any host, such as
   * `http://search.internal:8080/<db>` on a private network. Default
   * `false`: `http://` is only accepted for loopback (`localhost`, `127.x`,
   * `[::1]`). When set, the API key and data are sent unencrypted, so only
   * use it on a network you trust.
   */
  allowHttp?: boolean;
}

/**
 * Makes a retried write commit once: a string key, or `{ scope, seq }` for
 * the `seq`th commit of the writer `scope` (a non-negative integer).
 */
export type IdempotencyToken = string | { scope: string; seq: number };

/** Options for `append` / `appendNamed`. */
export interface AppendOptions {
  /**
   * When the table already holds this token, the call returns without
   * appending again. Empty input records nothing. Refused for a table with
   * no storage (`memory://`).
   */
  idempotencyToken?: IdempotencyToken;
}

/** Whether the write that carried a token committed. */
export type IdempotencyTokenStatus =
  | {
      status: "committed";
      /** The manifest the token was recorded in. */
      manifestId: number;
      /** When it committed, in milliseconds since the Unix epoch. */
      committedMs: number;
      /** For a `{ scope, seq }` token, the scope's latest committed number, at or past the one asked about. */
      seq?: number;
    }
  /** The table never held the token, held it before `sinceMs`, or holds the scope at an earlier number. */
  | { status: "absent" }
  /** Retention may have dropped it after `sinceMs`: whether it committed is unknown. */
  | { status: "expired" };

function nativeToken(token: IdempotencyToken): { key?: string; scope?: string; seq?: number } {
  if (typeof token === "string") return { key: token };
  if (!Number.isSafeInteger(token.seq) || token.seq < 0) {
    throw new RangeError(`idempotencyToken: seq must be a non-negative integer up to 2^53 - 1, got ${token.seq}`);
  }
  return { scope: token.scope, seq: token.seq };
}

/** Row counts returned by `update` / `delete`. */
export interface MutationStats {
  /** Rows the predicate matched. */
  matched: number;
  /** Rows tombstoned (removed from the live set). */
  nTombstoned: number;
  /** Matched rows not found in any live segment. */
  nNotFound: number;
}

/** Counts from a `gc` sweep. */
export interface GcReport {
  /** Bytes reclaimed by deleting orphaned objects. */
  bytesFreed: number;
  /** Orphaned objects deleted. */
  objectsDeleted: number;
  /** Objects kept because they are still referenced by the live set. */
  objectsSkippedLive: number;
  /** Objects kept because they are younger than the grace period. */
  objectsSkippedTooNew: number;
  /** Objects that failed to delete (left for the next sweep). */
  deleteErrors: number;
}

/** Tuning for `optimize`; all fields optional (omitted ⇒ engine default). */
export interface OptimizeOptions {
  /** Cap on the raw input bytes one merge packs, in MB. */
  maxMergeInputMb?: number;
  /** @deprecated Old name of `maxMergeInputMb`; honoured when that is absent. */
  maxMemoryMb?: number;
  /** Only compact superfiles below this fill percent (0–100). */
  minFillPercent?: number;
  /** Target merged-superfile size, in MB. */
  targetSuperfileSizeMb?: number;
  /** How old a sealed tombstone sidecar has to be, in milliseconds,
   * before compaction treats its owner as dead and takes over. */
  staleSealTimeoutMs?: number;
  /** When to recalibrate the vector probe laws (the O(N) query-serving
   * calibration): `"auto"` (default — only when membership changed or the
   * rerank pool lags), `"force"` (always), or `"skip"` (never; storage
   * compaction still runs). Omit for `"auto"`. */
  recalibrate?: "auto" | "force" | "skip";
}

/** How much a reindex repairs. `"auto"` gives each superfile the cheapest
 * repair that makes it current; `"rewrite"` brings layouts current and leaves
 * superfiles whose terms are stale (reported); `"reanalyze"` re-tokenizes every
 * stale superfile from its stored text. */
export type ReindexMode = "auto" | "rewrite" | "reanalyze";

/** Options for `reindex`, `reindexPlan` and `indexStaleness`; all fields
 * optional (omitted ⇒ engine default). Repairs the full-text index. */
export interface ReindexOptions {
  /** How much to repair; omit for `"auto"`. */
  mode?: ReindexMode;
  /** How old a sealed tombstone sidecar has to be, in milliseconds, before a
   * rewrite takes it over. Omit to use the table's compaction setting. */
  staleSealTimeoutMs?: number;
}

/** What a `reindex` did. */
export interface ReindexReport {
  /** Superfiles rewritten into the current format. */
  rewritten: number;
  /** Superfiles already current when the run planned. */
  alreadyCurrent: number;
  /** Superfiles holding terms from an older analysis that this run's mode
   * cannot repair (non-zero only under `"rewrite"`). */
  awaitingReanalysis: number;
  /** Stale superfiles another run held; run again to finish them. */
  heldByAnotherRun: number;
  /** Columns whose text was never stored, so no repair can fix their terms;
   * only re-ingesting them from source can. */
  unrepairableColumns: string[];
  /** Superfiles left untouched because their footer places a blob where
   * the file or its manifest entry contradicts; they need inspection. */
  inconsistentFooters: string[];
}

/** What a `reindex` would do, and what it would cost. */
export interface StalenessReport {
  /** Superfiles in the table, stale or not. */
  superfiles: number;
  /** Superfiles whose layout is behind — what `"rewrite"` would rewrite. */
  needingRewrite: number;
  /** Superfiles holding terms from an older analysis, which only
   * re-analysis repairs. */
  awaitingReanalysis: number;
  /** Live bytes a `"rewrite"` would read and write again. */
  bytesToRewrite: number;
  /** Columns no repair can fix, because their text was never stored. */
  unrepairableColumns: string[];
  /** Superfiles whose footer places a blob where the file or its manifest
   * entry contradicts. A reindex reports these and never rewrites them. */
  inconsistentFooters: string[];
  /** Whether a reindex would do nothing at all. */
  isCurrent: boolean;
}

/** One superfile a `reindex` would repair, and how. */
export interface PlannedRepair {
  /** The superfile the run reads and replaces. */
  superfileId: string;
  /** The repair it gets — never `"auto"`, which the plan has resolved. */
  mode: Exclude<ReindexMode, "auto">;
  /** Live bytes in the superfile. */
  liveBytes: number;
}

export interface Bm25SearchOptions {
  mode?: BoolMode;
  /** Columns to return, e.g. `["_id", "body"]`; omit for `_id` + `score` only. */
  projection?: string[];
  /** BM25 `k1` for this search only, overriding the column's declared value.
   * Pass `k1` and `b` together or neither. Results stay exact; only pruning
   * power is traded. A pair you mean to keep belongs on the column
   * (`IndexSpec.fts`). Not yet applied over a hosted (https://)
   * connection, which scores with the column's declared values. */
  k1?: number;
  /** BM25 `b` for this search only; see {@link Bm25SearchOptions.k1}. */
  b?: number;
  arrow?: boolean;
}
/** One clause of `bm25SearchFields`: a query text and the full-text columns
 * it searches. The text is read as `bm25Search` reads a query, tokenized by
 * each column's own analyzer. */
export interface FieldClause {
  query: string;
  fields: string[];
}
/** Options for `bm25SearchFields`. */
export interface Bm25FieldsOptions {
  /** `"or"` (default): a row matching any clause is a hit; `"and"`: it must
   * match every clause. Also the mode of each clause's bare terms. */
  mode?: BoolMode;
  /** What each named column's scores are multiplied by before a clause takes
   * its best column; 1 for a column not named. Each must be finite and > 0;
   * a weight on a column no clause searches has no effect. */
  weights?: Record<string, number>;
  /** Columns to return, e.g. `["_id", "body"]`; omit for `_id` + `score` only. */
  projection?: string[];
  arrow?: boolean;
}
/** Text-predicate filter for `vectorSearch` (a pushdown pre-filter, not a
 * post-filter): kNN ranks only among rows whose FTS-indexed `column` matches
 * `query`. */
export interface VectorFilter {
  /** FTS-indexed column the predicate applies to. */
  column: string;
  /** Query terms, tokenized by the index tokenizer. */
  query: string;
  /** `"or"` (default) or `"and"`. */
  mode?: BoolMode;
}
export interface VectorSearchOptions {
  projection?: string[];
  arrow?: boolean;
  /** Restrict the kNN to rows matching a text predicate (pushdown pre-filter). */
  filter?: VectorFilter;
}
/** Options for `hybridSearch`. `mode` applies to the BM25 side; vector
 * probe width and rerank budget are engine-decided. */
export interface HybridSearchOptions {
  /** BM25 boolean mode: `"or"` (default) or `"and"`. */
  mode?: BoolMode;
  projection?: string[];
  arrow?: boolean;
}
export interface TokenMatchOptions {
  mode?: BoolMode;
  projection?: string[];
  arrow?: boolean;
}
export interface MatchOptions {
  projection?: string[];
  arrow?: boolean;
}
export interface SortedSearchOptions extends MatchOptions {
  /** Highest first; lowest first when omitted. */
  descending?: boolean;
}
export interface CountOptions {
  mode?: BoolMode;
}
export interface QueryOptions {
  arrow?: boolean;
}

// --- Arrow <-> IPC helpers (the boundary this layer hides) ---

// Rebuild an arrow type in our instance from the consumer's type. When
// apache-arrow is loaded as two module instances, our `makeData` can't
// dispatch on the consumer's type object, but its numeric `typeId` reads
// across instances.
function nativeTypeFromForeign(t: any): arrow.DataType {
  switch (t.typeId) {
    case arrow.Type.Utf8: return new arrow.Utf8();
    case arrow.Type.LargeUtf8: return new arrow.LargeUtf8();
    case arrow.Type.Bool: return new arrow.Bool();
    case arrow.Type.Int: return new arrow.Int(t.isSigned, t.bitWidth);
    case arrow.Type.Float: return new arrow.Float(t.precision);
    case arrow.Type.FixedSizeList:
      return new arrow.FixedSizeList(
        t.listSize,
        new arrow.Field("item", nativeTypeFromForeign(t.children[0].type), true),
      );
    default:
      throw new TypeError(`createTable: unsupported column type (typeId ${t.typeId})`);
  }
}

// Build an arrow type from a descriptor value: a type-name string, or
// `{ vector: dim }` for a FixedSizeList<Float32, dim> column.
function nativeTypeFromSpec(spec: string | { vector: number }): arrow.DataType {
  if (spec && typeof spec === "object" && typeof spec.vector === "number") {
    return new arrow.FixedSizeList(spec.vector, new arrow.Field("item", new arrow.Float32(), true));
  }
  switch (String(spec).toLowerCase()) {
    case "utf8": case "string": return new arrow.Utf8();
    case "large_utf8": case "largeutf8": return new arrow.LargeUtf8();
    case "bool": case "boolean": return new arrow.Bool();
    case "int32": return new arrow.Int32();
    case "int64": return new arrow.Int64();
    case "float32": return new arrow.Float32();
    case "float64": case "double": return new arrow.Float64();
    default:
      throw new TypeError(`createTable: unknown column type ${JSON.stringify(spec)}`);
  }
}

// An apache-arrow `Schema`, a plain `{ column: type }` descriptor, or raw
// IPC bytes -> the IPC the addon's createTable wants (an empty table that
// carries just the schema). Types are rebuilt in OUR arrow instance.
function schemaToIpc(schema: any): Buffer {
  if (Buffer.isBuffer(schema)) return schema;
  if (schema instanceof Uint8Array) return Buffer.from(schema);
  let fields: arrow.Field[];
  if (schema && Array.isArray(schema.fields)) {
    fields = schema.fields.map(
      (f: any) =>
        new arrow.Field(f.name, nativeTypeFromForeign(f.type), f.nullable, new Map(f.metadata)),
    );
  } else if (schema && typeof schema === "object") {
    fields = Object.entries(schema as SchemaDescriptor).map(
      ([name, spec]) => new arrow.Field(name, nativeTypeFromSpec(spec), false),
    );
  } else {
    throw new TypeError(
      "createTable: schema must be an apache-arrow Schema or a { column: type } descriptor",
    );
  }
  const nativeSchema = new arrow.Schema(fields);
  const children = fields.map((f) => arrow.makeData({ type: f.type, length: 0 }));
  const structData = arrow.makeData({
    type: new arrow.Struct(fields),
    length: 0,
    nullCount: 0,
    children,
  });
  const empty = new arrow.Table(new arrow.RecordBatch(nativeSchema, structData));
  return Buffer.from(arrow.tableToIPC(empty, STREAM));
}

// Build one typed Arrow column from row objects. `vectorFromArray` handles
// scalars; FixedSizeList<Float32> (vector columns) need the nested Data
// built by hand. The schema here is ours (from the addon), so its types
// are same-instance.
function buildColumn(field: arrow.Field, rows: RowRecord[]): arrow.Vector {
  // An omitted key reads as `undefined`, which `vectorFromArray` would
  // coerce to the type's zero value (0, "", NaN, false) rather than null —
  // its null set is `[null]` only. Normalize so omitted == explicit null.
  const values = rows.map((r) => r[field.name] ?? null);
  const t = field.type as any;
  if (t && typeof t.listSize === "number") {
    const flat = Float32Array.from((values as number[][]).flat());
    const child = arrow.makeData({ type: t.children[0].type, length: flat.length, data: flat });
    const data = arrow.makeData({ type: t, length: rows.length, nullCount: 0, child });
    return arrow.makeVector(data);
  }
  return arrow.vectorFromArray(values, field.type);
}

// Append / update input, sorted by how it reaches the engine: Arrow-typed
// data (an apache-arrow Table / RecordBatch, or IPC bytes) as a batch, and
// records as JSON text, which the engine maps to columns itself (nested
// objects flatten to dot paths, arrays become list columns, a new key adds
// a column typed from its values). `JSON.stringify` is what keeps a JS `5`
// an integer literal and a `5.5` a float literal on the way in.
//
// A consumer's Table may come from another apache-arrow module instance,
// which our `tableToIPC` does not recognize, so it is rebuilt here under
// its own schema (types translated into our instance) from its rows.
type WriteInput = { ipc: Buffer } | { rows: string };

// A `bigint` has no JSON form, so it travels as a one-key object the
// replacer alone can produce and is then spliced back to the integer
// literal it is — exact, and an integer rather than a float or a string.
// A string in the data cannot be mistaken for one: `JSON.stringify`
// escapes the quotes of a user's string, and the pattern below matches
// only unescaped ones.
const BIGINT_KEY = "$infino$bigint";
function rowsToJson(rows: RowRecord[]): string {
  const text = JSON.stringify(rows, (_key, value) =>
    typeof value === "bigint" ? { [BIGINT_KEY]: value.toString() } : value,
  );
  return text.replace(/\{"\$infino\$bigint":"(-?\d+)"\}/g, "$1");
}

// Values JSON has no faithful spelling for. A `Buffer` stringifies to
// `{"type":"Buffer","data":[...]}` and a `Date` to a string, so neither
// throws on the document path and neither arrives as what it was. Rows
// carrying them are refused with the route that does carry them, rather
// than written as the object or the string JSON turned them into.
function unspellableValue(rows: RowRecord[]): string | undefined {
  for (const row of rows) {
    for (const value of Object.values(row as Record<string, unknown>)) {
      if (typeof Buffer !== "undefined" && Buffer.isBuffer(value)) return "a Buffer";
      if (value instanceof Uint8Array) return "a Uint8Array";
      if (value instanceof Date) return "a Date";
    }
  }
  return undefined;
}

function writeInput(data: AppendData): WriteInput {
  if (Buffer.isBuffer(data)) return { ipc: data };
  if (data instanceof Uint8Array) return { ipc: Buffer.from(data) };
  if (Array.isArray(data)) {
    const unspellable = unspellableValue(data);
    if (unspellable) {
      throw new TypeError(
        `append: ${unspellable} has no document form and would be written as what JSON ` +
          "turned it into; pass an apache-arrow Table or RecordBatch to keep its type",
      );
    }
    return { rows: rowsToJson(data) };
  }
  const d = data as any;
  if (d && (Array.isArray(d.batches) || (d.schema && typeof d.numRows === "number"))) {
    const rows = Array.from(d).map((r: any) => r.toJSON() as RowRecord);
    const fields: arrow.Field[] = d.schema.fields.map(
      (f: any) =>
        new arrow.Field(f.name, nativeTypeFromForeign(f.type), f.nullable, new Map(f.metadata)),
    );
    const cols: Record<string, arrow.Vector> = {};
    for (const field of fields) cols[field.name] = buildColumn(field, rows);
    const built = new arrow.Table(cols);
    // Field metadata (such as `infino:dictionary`) rides on the schema the
    // table is written with, so a column the batch adds keeps it.
    const schema = new arrow.Schema(
      built.schema.fields.map(
        (f, i) => new arrow.Field(f.name, f.type, f.nullable, fields[i].metadata),
      ),
    );
    const table = new arrow.Table(built.batches.map((b) => new arrow.RecordBatch(schema, b.data)));
    return { ipc: Buffer.from(arrow.tableToIPC(table, STREAM)) };
  }
  throw new TypeError(
    "append: expected an array of objects, an apache-arrow Table / RecordBatch, or an Arrow IPC Buffer",
  );
}

// A Decimal128 value renders as a 4×u32 little-endian array in records.
// Convert (scale-0 -> integer) to a `bigint`, matching token/exact match.
function decimalToBigInt(words: Uint32Array): bigint {
  let v = 0n;
  for (let i = words.length - 1; i >= 0; i--) v = (v << 32n) | BigInt(words[i] >>> 0);
  const bits = BigInt(words.length * 32);
  if (v >= 1n << (bits - 1n)) v -= 1n << bits; // two's-complement sign
  return v;
}

// IPC result bytes -> records (default) or an apache-arrow Table. In record
// form, scale-0 Decimal columns (notably `_id`) become `bigint`.
function decode(buf: Buffer, asArrow?: boolean): RowRecord[] | arrow.Table {
  const table = arrow.tableFromIPC(buf);
  if (asArrow) return table;
  const intCols = table.schema.fields
    .filter((f) => (f.type as any).typeId === arrow.Type.Decimal && (f.type as any).scale === 0)
    .map((f) => f.name);
  return table.toArray().map((row: any) => {
    const obj = row.toJSON() as RowRecord;
    for (const name of intCols) {
      const cell = obj[name];
      if (cell != null && typeof cell !== "bigint") obj[name] = decimalToBigInt(cell as Uint32Array);
    }
    return obj;
  });
}

// --- hosted-API error status ---

// The hosted transport types a few statuses before the number itself is
// lost (the message keeps a stable prefix); every other HTTP failure it
// reports as "<op>: server returned NNN: <body>". Both let the status be
// recovered here. This table goes away once the transport carries the
// status structurally.
const PREFIX_STATUS: [string, number][] = [
  ["NotFound: ", 404],
  ["AlreadyExists: ", 409],
  ["ConflictError: ", 412],
];
const SERVER_STATUS = /\bserver returned (\d{3}): /;

/**
 * Run a native call. On a hosted (Infino Cloud) connection, a failure is
 * rethrown as-is but tagged with `status` — the HTTP status the API
 * actually returned — so callers can branch (e.g. `409` = already exists,
 * `503` = transient, retry) without parsing message text. Local
 * connections rethrow untouched.
 */
function guard<T>(remote: boolean, fn: () => T): T {
  if (!remote) return fn();
  try {
    return fn();
  } catch (e) {
    if (e instanceof Error && (e as any).status === undefined) {
      const prefixed = PREFIX_STATUS.find(([prefix]) => e.message.startsWith(prefix));
      const status = prefixed ? prefixed[1] : Number(SERVER_STATUS.exec(e.message)?.[1]);
      if (Number.isFinite(status)) (e as any).status = status;
    }
    throw e;
  }
}

// --- friendly handles ---

/** A table handle. Obtain one from {@link Connection.createTable} or {@link Connection.openTable}. */
export class Table {
  private inner: any;
  private remote: boolean;
  /** @hidden */
  constructor(inner: any, remote = false) {
    this.inner = inner;
    this.remote = remote;
  }

  /** The table's Arrow schema. */
  schema(): arrow.Schema {
    return arrow.tableFromIPC(guard(this.remote, () => this.inner.schema())).schema;
  }

  /**
   * Append rows. Accepts an array of objects, an apache-arrow
   * Table/RecordBatch, or raw Arrow IPC bytes. Durable on return; one
   * append == one commit. With `opts.idempotencyToken`, an append the table
   * already holds returns without appending again.
   */
  append(data: AppendData, opts: AppendOptions = {}): void {
    const input = writeInput(data);
    const token = opts.idempotencyToken === undefined ? undefined : nativeToken(opts.idempotencyToken);
    guard(this.remote, () =>
      "rows" in input ? this.inner.appendRows(input.rows, token) : this.inner.append(input.ipc, token),
    );
  }

  /**
   * {@link append}, naming the source the rows came from. The superfiles
   * this commit writes are keyed `data/<stem>-<uuid>.sf.parquet`, with the
   * stem the key-safe form of `sourceName` (lowercase `[a-z0-9_]`), so a
   * bucket listing shows where each came from. The table behaves exactly as
   * after `append`, `opts` included; the name is a label on the object key.
   * Not available on a hosted table.
   */
  appendNamed(data: AppendData, sourceName: string, opts: AppendOptions = {}): void {
    const input = writeInput(data);
    const token = opts.idempotencyToken === undefined ? undefined : nativeToken(opts.idempotencyToken);
    guard(this.remote, () =>
      "rows" in input
        ? this.inner.appendRowsNamed(input.rows, sourceName, token)
        : this.inner.appendNamed(input.ipc, sourceName, token),
    );
  }

  /**
   * Whether the write that carried `token` committed, as the table holds it
   * now. Pass as `sinceMs` a time, in milliseconds since the Unix epoch,
   * before the write was first tried.
   */
  idempotencyTokenStatus(token: IdempotencyToken, sinceMs: number): IdempotencyTokenStatus {
    const out = guard(this.remote, () => this.inner.idempotencyTokenStatus(nativeToken(token), sinceMs));
    switch (out.status) {
      case "committed":
        return {
          status: "committed",
          manifestId: out.manifestId as number,
          committedMs: out.committedMs as number,
          ...(out.seq == null ? {} : { seq: out.seq }),
        };
      case "absent":
        return { status: "absent" };
      default:
        return { status: "expired" };
    }
  }

  /** Ranked BM25 search; rows as records (or an Arrow `Table`). `score` is a
   * similarity (higher is better) — opposite direction from `vectorSearch`'s
   * distance. Fuse with `hybridSearch`. */
  bm25Search(column: string, query: string, k: number, opts: Bm25SearchOptions & { arrow: true }): arrow.Table;
  bm25Search(column: string, query: string, k: number, opts?: Bm25SearchOptions): RowRecord[];
  bm25Search(column: string, query: string, k: number, opts: Bm25SearchOptions = {}): RowRecord[] | arrow.Table {
    rejectRemovedOptions("bm25Search", opts, REMOVED_SEARCH_OPTIONS);
    const buf = guard(this.remote, () =>
      this.inner.bm25Search(column, query, k, opts.mode, opts.projection, opts.k1, opts.b),
    );
    return decode(buf, opts.arrow);
  }

  /** Ranked BM25 over several full-text columns, scored *best fields*: each
   * clause scores a row by its best column (the largest `weight × BM25` among
   * its `fields`), and a row's score is the sum over the clauses it matches,
   * as a multi-field `query_string` or `multi_match` of type `best_fields`
   * ranks. Rows best first, ties by ascending `_id`. */
  bm25SearchFields(clauses: FieldClause[], k: number, opts: Bm25FieldsOptions & { arrow: true }): arrow.Table;
  bm25SearchFields(clauses: FieldClause[], k: number, opts?: Bm25FieldsOptions): RowRecord[];
  bm25SearchFields(clauses: FieldClause[], k: number, opts: Bm25FieldsOptions = {}): RowRecord[] | arrow.Table {
    const buf = guard(this.remote, () =>
      this.inner.bm25SearchFields(clauses, k, opts.mode, opts.weights, opts.projection),
    );
    return decode(buf, opts.arrow);
  }

  /** Vector kNN; rows as records (or an Arrow `Table`). `score` is a distance
   * (`0.0` = perfect match) — opposite direction from `bm25Search`'s
   * similarity. Fuse with `hybridSearch`. */
  vectorSearch(column: string, query: number[] | Float32Array, k: number, opts: VectorSearchOptions & { arrow: true }): arrow.Table;
  vectorSearch(column: string, query: number[] | Float32Array, k: number, opts?: VectorSearchOptions): RowRecord[];
  vectorSearch(column: string, query: number[] | Float32Array, k: number, opts: VectorSearchOptions = {}): RowRecord[] | arrow.Table {
    const q = query instanceof Float32Array ? query : Float32Array.from(query);
    const buf = guard(this.remote, () => this.inner.vectorSearch(column, q, k, opts.projection, opts.filter));
    return decode(buf, opts.arrow);
  }

  /** Hybrid BM25 + vector search, fused with reciprocal-rank fusion; rows as
   * records (or an Arrow `Table`). `score` is the fused RRF score (higher is
   * better). */
  hybridSearch(textColumn: string, textQuery: string, vectorColumn: string, vectorQuery: number[] | Float32Array, k: number, opts: HybridSearchOptions & { arrow: true }): arrow.Table;
  hybridSearch(textColumn: string, textQuery: string, vectorColumn: string, vectorQuery: number[] | Float32Array, k: number, opts?: HybridSearchOptions): RowRecord[];
  hybridSearch(textColumn: string, textQuery: string, vectorColumn: string, vectorQuery: number[] | Float32Array, k: number, opts: HybridSearchOptions = {}): RowRecord[] | arrow.Table {
    const q = vectorQuery instanceof Float32Array ? vectorQuery : Float32Array.from(vectorQuery);
    const buf = guard(this.remote, () => this.inner.hybridSearch(textColumn, textQuery, vectorColumn, q, k, opts.mode, opts.projection));
    return decode(buf, opts.arrow);
  }

  /** Unranked token match; matching rows as records (or an Arrow `Table`). */
  tokenMatch(column: string, query: string, opts: TokenMatchOptions & { arrow: true }): arrow.Table;
  tokenMatch(column: string, query: string, opts?: TokenMatchOptions): RowRecord[];
  tokenMatch(column: string, query: string, opts: TokenMatchOptions = {}): RowRecord[] | arrow.Table {
    const buf = guard(this.remote, () => this.inner.tokenMatch(column, query, opts.mode, opts.projection));
    return decode(buf, opts.arrow);
  }

  /** Unranked exact match; matching rows as records (or an Arrow `Table`). */
  exactMatch(column: string, value: string, opts: MatchOptions & { arrow: true }): arrow.Table;
  exactMatch(column: string, value: string, opts?: MatchOptions): RowRecord[];
  exactMatch(column: string, value: string, opts: MatchOptions = {}): RowRecord[] | arrow.Table {
    const buf = guard(this.remote, () => this.inner.exactMatch(column, value, opts.projection));
    return decode(buf, opts.arrow);
  }

  /** The first `k` rows by one range-indexed `column`, highest first with
   * `descending`; rows sharing a value come in `_id` order and rows without
   * one last. Rows as records (or an Arrow `Table`), in that order. */
  sortedSearch(column: string, k: number, opts: SortedSearchOptions & { arrow: true }): arrow.Table;
  sortedSearch(column: string, k: number, opts?: SortedSearchOptions): RowRecord[];
  sortedSearch(column: string, k: number, opts: SortedSearchOptions = {}): RowRecord[] | arrow.Table {
    const buf = guard(this.remote, () => this.inner.sortedSearch(column, k, opts.descending, opts.projection));
    return decode(buf, opts.arrow);
  }

  /** Count rows matching a BM25 keyword `query` over `column`, without
   * fetching them. `mode` is `"or"` (default) or `"and"`. */
  count(column: string, query: string, opts: CountOptions = {}): number {
    return guard(this.remote, () => this.inner.count(column, query, opts.mode));
  }

  /** The rows each SQL predicate (e.g. `"price > 500"`) holds, one count per
   * predicate in order; `"true"` counts every row. Counted from the range
   * index without running a query when each predicate is one range on one
   * range-indexed column; one aggregate runs otherwise. */
  countWhere(predicates: string[]): number[] {
    return guard(this.remote, () => this.inner.countWhere(predicates));
  }

  /** `column`'s rows counted per value, as `SELECT column, COUNT(*) ...
   * GROUP BY column` gives them: one record per value with its `count(*)`, a
   * null value for the rows that hold none (or an Arrow `Table`). Read from
   * the table's statistics when they count every row exactly, without
   * running a query; the grouped count runs otherwise. */
  valueCounts(column: string, opts: { arrow: true }): arrow.Table;
  valueCounts(column: string, opts?: { arrow?: boolean }): RowRecord[];
  valueCounts(column: string, opts: { arrow?: boolean } = {}): RowRecord[] | arrow.Table {
    return decode(guard(this.remote, () => this.inner.valueCounts(column)), opts.arrow);
  }

  /** Replace rows matching a SQL predicate (e.g. `"status = 'spam'"`) with
   * `data` (same shapes as `append`), 1:1 — the matched count must equal the
   * replacement-row count. Requires durable storage (not `memory://`). */
  update(predicate: string, data: AppendData): MutationStats {
    const input = writeInput(data);
    return guard(this.remote, () =>
      "rows" in input ? this.inner.updateRows(predicate, input.rows) : this.inner.update(predicate, input.ipc),
    );
  }

  /** Delete rows matching a SQL predicate (e.g. `"status = 'spam'"`).
   * Requires durable storage (not `memory://`). */
  delete(predicate: string): MutationStats {
    return guard(this.remote, () => this.inner.delete(predicate));
  }

  /**
   * Merge small / underfilled superfiles into larger ones (omit `settings`
   * for engine defaults).
   *
   * **Local connections only.** On Infino Cloud, compaction is managed for you,
   * so calling this on a hosted (`https://…`) connection throws.
   */
  optimize(settings?: OptimizeOptions): void {
    guard(this.remote, () => this.inner.optimize(settings));
  }

  /**
   * Delete orphaned storage objects left by compaction or interrupted writes.
   * Only objects older than `graceSecs` (a safety window against racing
   * readers/writers) are removed. Requires durable storage (not `memory://`).
   *
   * **Local connections only.** On Infino Cloud, cleanup is managed for you, so
   * calling this on a hosted connection throws.
   */
  gc(graceSecs: number): GcReport {
    return guard(this.remote, () => this.inner.gc(graceSecs));
  }

  /**
   * Repair every superfile whose full-text index is behind what this engine
   * writes. Rows, their order and their `_id`s are unchanged.
   *
   * Throws an Error whose message starts with `AlreadyRunningError:` while an
   * `optimize` or another reindex holds the table — retry later.
   *
   * **Local durable connections only.** A `memory://` table has nothing to
   * repair and a hosted table's storage is the service's, so on either this —
   * and `reindexPlan` / `indexStaleness` — throws with `code` `"InvalidArg"`.
   */
  reindex(options?: ReindexOptions): ReindexReport {
    rejectRemovedOptions("reindex", options, REMOVED_REINDEX_OPTIONS);
    return guard(this.remote, () => this.inner.reindex(options));
  }

  /** The superfiles {@link Table.reindex} would repair under `options`, and
   * the repair each gets — without repairing anything. Writes nothing. */
  reindexPlan(options?: ReindexOptions): PlannedRepair[] {
    rejectRemovedOptions("reindexPlan", options, REMOVED_REINDEX_OPTIONS);
    return guard(this.remote, () => this.inner.reindexPlan(options));
  }

  /** What is behind and what repairing it would cost. Writes nothing, so it is
   * safe against a live table. */
  indexStaleness(options?: ReindexOptions): StalenessReport {
    rejectRemovedOptions("indexStaleness", options, REMOVED_REINDEX_OPTIONS);
    return guard(this.remote, () => this.inner.indexStaleness(options));
  }
}

/** A catalog connection. Create one with {@link connect}. */
export class Connection {
  private inner: any;
  private remote: boolean;
  /** @hidden */
  constructor(inner: any, remote = false) {
    this.inner = inner;
    this.remote = remote;
  }

  /**
   * Provision the database this connection targets. On the hosted service this
   * registers the database (throws if it already exists); on a local backend the
   * catalog root is the database, so it is a no-op success.
   */
  createDatabase(): void {
    guard(this.remote, () => this.inner.createDatabase());
  }

  /** Create a table from an apache-arrow `Schema` or `{ column: type }`. */
  createTable(name: string, schema: arrow.Schema | SchemaDescriptor | Buffer, indexes: IndexSpec): Table {
    const ipc = schemaToIpc(schema);
    return new Table(guard(this.remote, () => this.inner.createTable(name, ipc, indexes)), this.remote);
  }

  openTable(name: string): Table {
    return new Table(guard(this.remote, () => this.inner.openTable(name)), this.remote);
  }

  /**
   * The schema document of `name`: its fields with ids, types, nullability
   * and indexes, the field cap and the `schema_id`. With `patch` (the same
   * shape), merge it into the schema — or create the table from it when
   * there is none — and return the document afterwards. A field is matched
   * by `id` when it carries one and by `name` otherwise; an unmatched field
   * is added, a different type changes the column, `dropped: true` retires
   * it, and a field not mentioned is untouched. `expectedSchemaId` is a
   * compare-and-set against the current `schema_id`.
   */
  schema(name: string, patch?: SchemaPatch, expectedSchemaId?: number): TableSchema {
    const text = guard(this.remote, () =>
      this.inner.schema(name, patch === undefined ? undefined : JSON.stringify(patch), expectedSchemaId),
    );
    return JSON.parse(text) as TableSchema;
  }

  /** Drop a table. `purge` defaults to `true`, which also deletes the table's storage; pass `false` to only unregister it and keep the bytes. */
  dropTable(name: string, purge?: boolean): void {
    guard(this.remote, () => this.inner.dropTable(name, purge));
  }

  listTables(): string[] {
    return guard(this.remote, () => this.inner.listTables());
  }

  /** SQL across the catalog; rows as records (or an Arrow `Table`). */
  querySql(sql: string, opts: QueryOptions & { arrow: true }): arrow.Table;
  querySql(sql: string, opts?: QueryOptions): RowRecord[];
  querySql(sql: string, opts: QueryOptions = {}): RowRecord[] | arrow.Table {
    return decode(guard(this.remote, () => this.inner.querySql(sql)), opts.arrow);
  }

  // --- Preview operations of Infino Cloud ---
  //
  // Experimental: the signatures may change. Each is available on an Infino
  // Cloud connection only and throws `Unsupported` on a local one. The agent
  // operations (`find` to `graphFacts`) need the agent APIs enabled on the
  // account; until then the service answers 403 and the error carries
  // `status: 403`. Each returns the service's answer as it was sent (see
  // `HostedAnswer`): unknown fields kept, absent fields absent.

  /**
   * Find every line of a full-text-indexed column that holds `literal`, with
   * the columns that place it. **Experimental:** the signature may change.
   * Infino Cloud only; needs the agent APIs enabled (403 otherwise).
   */
  find(table: string, field: string, literal: string, options: FindOptions = {}): HostedAnswer {
    return this.hosted(() => this.inner.find(table, field, literal, JSON.stringify(options)));
  }

  /**
   * Ask whether `rows`, which `statement` returned, answer `question`.
   * **Experimental:** the signature may change. Infino Cloud only; needs the
   * agent APIs enabled (403 otherwise).
   */
  validate(table: string, field: string, statement: string, rows: RowRecord[], question?: string): HostedAnswer {
    return this.hosted(() => this.inner.validate(table, field, statement, JSON.stringify(rows), question));
  }

  /**
   * Every join among `tables` (two to eight), each as a predicate ready for
   * `ON`. **Experimental:** the signature may change. Infino Cloud only;
   * needs the agent APIs enabled (403 otherwise).
   */
  joinKeys(tables: string[]): HostedAnswer {
    return this.hosted(() => this.inner.joinKeys(tables));
  }

  /**
   * One table's card: its schema with index roles, per-column statistics and
   * sample rows. A table with no card yet throws with `status: 404`.
   * **Experimental:** the signature may change. Infino Cloud only; needs the
   * agent APIs enabled (403 otherwise).
   */
  tableCard(table: string, options: TableCardOptions = {}): HostedAnswer {
    return this.hosted(() => this.inner.tableCard(table, JSON.stringify(options)));
  }

  /**
   * Several tables' cards rendered as one text, ready to place in a prompt.
   * **Experimental:** the signature may change. Infino Cloud only; needs the
   * agent APIs enabled (403 otherwise).
   */
  promptCards(tables: string[], options: PromptCardsOptions = {}): HostedAnswer {
    return this.hosted(() => this.inner.promptCards(tables, JSON.stringify(options)));
  }

  /**
   * Hand `question` to the service's retrieval sub-agent and get the facts
   * back. Each call runs a model loop billed to the account. The call is
   * synchronous: it blocks the thread until the service answers, which can
   * take as long as the connection's request timeout.
   * **Experimental:** the signature may change. Infino Cloud only; needs the
   * agent APIs enabled (403 otherwise).
   */
  subAgent(question: string, options: SubAgentOptions = {}): HostedAnswer {
    return this.hosted(() => this.inner.subAgent(question, JSON.stringify(options)));
  }

  /**
   * Expand `rows` of `table` to the rows of every other table they point at.
   * Returns results only where the service has a graph for the database.
   * **Experimental:** the signature may change. Infino Cloud only; needs the
   * agent APIs enabled (403 otherwise).
   */
  graphExpand(table: string, rows: RowRecord[], query?: string, statement?: string): HostedAnswer {
    return this.hosted(() => this.inner.graphExpand(table, JSON.stringify(rows), query, statement));
  }

  /**
   * Run one SQL statement over `facts`, the facts the service's knowledge
   * graph holds. Returns rows only where the service has a graph for the
   * database. **Experimental:** the signature may change. Infino Cloud only;
   * needs the agent APIs enabled (403 otherwise).
   */
  graphFacts(sql: string): HostedAnswer {
    return this.hosted(() => this.inner.graphFacts(sql));
  }

  /**
   * Start a load: the service reads the files at `request.source` and writes
   * their rows into a table. Follow it with {@link Connection.loadStatus}.
   * The call is synchronous: it blocks the thread until the service has
   * accepted or refused the load, which can take as long as the connection's
   * request timeout.
   * **Experimental:** the signature may change. Infino Cloud only.
   */
  load(request: LoadRequest): HostedAnswer {
    return this.hosted(() => this.inner.load(JSON.stringify(request)));
  }

  /** Where `table`'s load stands. **Experimental:** the signature may change. Infino Cloud only. */
  loadStatus(table: string): HostedAnswer {
    return this.hosted(() => this.inner.loadStatus(table));
  }

  /** Where the plan of a load that named no table stands. **Experimental:** the signature may change. Infino Cloud only. */
  loadPlanStatus(plan: string): HostedAnswer {
    return this.hosted(() => this.inner.loadPlanStatus(plan));
  }

  /**
   * Cancel `table`'s load when it is running (returns the service's answer),
   * or clear its record when it has ended (the service answers with no body:
   * returns `null`). **Experimental:** the
   * signature may change. Infino Cloud only.
   */
  cancelLoad(table: string): HostedAnswer | null {
    return this.hosted(() => this.inner.cancelLoad(table));
  }

  /**
   * Bring a table loaded with `sync` back in line with its source now. With
   * `dryRun`, report the files that changed and apply nothing. The call is
   * synchronous: it blocks the thread until the service answers, which can
   * take as long as the connection's request timeout.
   * **Experimental:** the signature may change. Infino Cloud only.
   */
  sync(table: string, dryRun = false): HostedAnswer {
    return this.hosted(() => this.inner.sync(table, dryRun));
  }

  /** Run a native preview call and parse the JSON text it answers with. */
  private hosted(call: () => string): any {
    return JSON.parse(guard(this.remote, call));
  }
}

/**
 * Open a connection to Infino. The `uri` selects the backend:
 *
 * - a local path (`"./data"`) or `"memory://"` — embedded, in-process;
 * - an object-store URI (`"s3://…"`, `"gs://…"`, `"az://…"`) — embedded over
 *   your own bucket;
 * - `"https://<host>/<database>"` — Infino Cloud, the hosted service.
 *
 * For a hosted (`https://`) target, authenticate with an API key: pass
 * {@link ConnectOptions.apiKey}, or set the `INFINO_API_KEY` environment
 * variable. Storage and cache tuning the URI can't carry also goes in
 * `options` (see {@link ConnectOptions}). An operation failure the hosted
 * API reported carries the HTTP status it returned as `status` on the
 * thrown Error (`409` create conflict, `404` missing, `503` transient —
 * retry with backoff); errors on local connections have no `status`.
 *
 * ```ts
 * // local
 * const db = connect("./data");
 * // Infino Cloud
 * const cloud = connect("https://api.platform.infino.ws/my-app", { apiKey: "inf_…" });
 * ```
 */
export function connect(uri: string, options?: ConnectOptions): Connection {
  const remote = /^https?:\/\//.test(uri);
  return new Connection(guard(remote, () => nativeConnect(uri, options as any)), remote);
}
