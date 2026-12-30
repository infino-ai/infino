// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `ManifestPart` — one node of the two-tier manifest.
//!
//! A part is a bounded collection of `SuperfileEntry` records,
//! serialized as Avro inside a zstd frame and addressed by
//! the blake3 hash of the compressed bytes. The blake3 hash
//! is the part's URI (modulo backend prefix); content
//! addressing means commits that don't change a part's
//! superfile set reuse it across manifest versions without a
//! re-PUT.

use std::{
    collections::HashMap,
    fmt,
    io::Cursor,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use apache_avro::{
    Schema as AvroSchema, from_avro_datum, to_avro_datum, types::Value as AvroValue,
};
use thiserror::Error;
use uuid::Uuid;
use zstd::stream;

use crate::{
    superfile::vector::layout::VectorLayout,
    supertable::{
        manifest::{
            ConstantColumns, ScalarStats, SubsectionOffsets, SuperfileEntry, SuperfileUri,
            encoding::{
                DecodeError, SummaryWireMode, decode_fts_summary_map, decode_scalar_stats,
                decode_vector_summary_map, encode_fts_summary_map, encode_scalar_stats,
                encode_vector_summary_map,
            },
            superfile_stem,
        },
        schema::{LegacyNames, PhysicalSchema},
    },
};

/// The format version stamped into a part none of whose superfiles carries
/// a source stem — every part written before stems existed, and every part
/// since whose entries all have the unnamed key shape.
///
/// Major-version-incompatible readers must reject; minor-
/// version-newer readers must ignore unknown minor fields
/// (see [`PartParseError::IncompatibleMajorVersion`]). This reader accepts
/// the majors in [`SUPPORTED_MAJORS`]. A new entry field is a MAJOR bump
/// with its own schema, never a minor one: datum bytes carry no schema, so
/// changing them under an unchanged major leaves a reader nothing to go on.
pub const FORMAT_VERSION: &str = "1.0";

/// The format version stamped into a part in which at least one superfile
/// carries a source stem, so its object key is `data/<stem>-<uuid>` rather
/// than `data/seg-<uuid>`.
///
/// A MAJOR bump on purpose, though the only wire change is one nullable
/// field with a default: a reader that predates the field would
/// ignore the stem, derive the unnamed key for every entry, and
/// its GC would then delete the live stem-named objects as orphans. Making
/// such a reader refuse the part (`IncompatibleMajorVersion`) is the only
/// thing that turns that data loss into a clean error. Parts without stems
/// keep [`FORMAT_VERSION`], so a table that never calls `append_named`
/// stays readable by every older binary.
pub const FORMAT_VERSION_NAMED: &str = "2.0";

/// Format version of a part whose summary keys are stable field ids rather
/// than names, whose entries each carry the physical schema of their
/// superfile, and whose `stem` is always on the wire. A part at this major
/// is refused by every engine from before field ids existed, which is the
/// intended effect of the bump: such an engine would read an id key as a
/// column name.
pub const FORMAT_VERSION_IDS: &str = "3.0";

/// Format version of every part this engine writes: the id-keyed shape,
/// with each distinct physical schema written once per part and pointed at
/// by index from its entries, and each entry's constant columns recorded by
/// value and id ([`SuperfileEntry::constant_columns`]), with no statistics
/// row in the summaries section.
///
/// A MAJOR bump for the second: an engine from before it would find no
/// statistics for those columns and no record of them either, and answer a
/// count or an extreme of such a column from the other files' statistics
/// alone; and its commit would write the part back without the ids. Making
/// it refuse the part turns both into a clean error.
pub const FORMAT_VERSION_SHARED_SCHEMAS: &str = "4.0";

/// The format majors this reader decodes. Anything else is a part from a
/// newer engine.
const SUPPORTED_MAJORS: [&str; 4] = ["1", "2", "3", "4"];

/// Blake3 digest width in bytes. Blake3 emits a 256-bit (32-byte)
/// digest; this is the length of a [`ContentHash`]'s payload and the
/// buffer size when decoding one from hex.
pub(crate) const BLAKE3_DIGEST_BYTES: usize = 32;

/// Length of a Blake3 digest in lowercase hex — two characters per
/// digest byte. Used to pre-size and validate `blake3:<hex>` strings.
pub(crate) const BLAKE3_HEX_LEN: usize = BLAKE3_DIGEST_BYTES * 2;

/// Number of leading hex characters of a content hash shown in
/// `Debug` output, trading full identification for readable logs.
const CONTENT_HASH_DEBUG_HEX_PREFIX_LEN: usize = 8;

/// Width of a little-endian `u32` field in the packed
/// subsection-offsets blob.
const U32_BYTES: usize = 4;
/// Width of a little-endian `u64` field in the packed
/// subsection-offsets blob.
const U64_BYTES: usize = 8;

/// Current `subsection_offsets` encoding version. Version 3 appends
/// the inline open-batch blob; version 2 (still accepted on read)
/// has none.
const SUBSECTION_OFFSETS_VERSION_CURRENT: u8 = 3;
/// Oldest `subsection_offsets` encoding version still accepted on
/// read (no open-batch blob).
const SUBSECTION_OFFSETS_VERSION_LEGACY: u8 = 2;

/// Presence flag byte: the optional subsection (vec or fts) is
/// present and its `(offset, length)` pair follows.
const SUBSECTION_FLAG_PRESENT: u8 = 1;
/// Presence flag byte: the optional subsection is absent.
const SUBSECTION_FLAG_ABSENT: u8 = 0;

/// Width of the Avro `fixed` id columns (`id_min` / `id_max`): a
/// 128-bit id stored big-endian as 16 bytes. Must match the `size`
/// in the Avro schema string.
const ID_COLUMN_FIXED_BYTES: usize = 16;

/// Avro optional-field union arm index for the `null` branch.
const AVRO_UNION_NULL_INDEX: u32 = 0;
/// Avro optional-field union arm index for the present-value branch.
const AVRO_UNION_VALUE_INDEX: u32 = 1;

/// Content hash of a manifest part — blake3 of the
/// compressed (zstd) Avro bytes. The hex form is the URI
/// suffix used in the storage layer.
///
/// Two parts with identical byte content always have
/// identical `ContentHash` — that's the property the
/// "reuse-by-uri across manifest versions" optimization
/// rides on.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct ContentHash(pub [u8; BLAKE3_DIGEST_BYTES]);

impl ContentHash {
    /// Hash a byte slice.
    pub fn of(bytes: &[u8]) -> Self {
        let hash = blake3::hash(bytes);
        Self(*hash.as_bytes())
    }

    /// Hex representation, lower-case, 64 chars.
    #[allow(clippy::wrong_self_convention)]
    pub fn to_hex(&self) -> String {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut out = [0u8; BLAKE3_HEX_LEN];
        for (pair, byte) in out.chunks_exact_mut(2).zip(self.0) {
            pair[0] = DIGITS[usize::from(byte >> 4)];
            pair[1] = DIGITS[usize::from(byte & 0x0f)];
        }
        // Every byte written is an ASCII hex digit.
        String::from_utf8(out.to_vec()).expect("hex digits are ASCII")
    }

    /// Parse a lower/upper-case hex string back into a `ContentHash`.
    /// Returns `None` unless `hex` is exactly [`BLAKE3_HEX_LEN`]
    /// hex characters. Inverse of [`Self::to_hex`]; used to recover a
    /// hash from a content-addressed cache file name.
    pub fn from_hex(hex: &str) -> Option<Self> {
        if hex.len() != BLAKE3_HEX_LEN {
            return None;
        }
        let mut out = [0u8; BLAKE3_DIGEST_BYTES];
        for (i, slot) in out.iter_mut().enumerate() {
            let byte = hex.get(i * 2..i * 2 + 2)?;
            *slot = u8::from_str_radix(byte, 16).ok()?;
        }
        Some(Self(out))
    }
}

/// A running [`ContentHash`]: what a section's header has hashed so far,
/// so the rest can be checked without keeping the header's bytes.
#[derive(Clone)]
pub(crate) struct ContentHasher(blake3::Hasher);

impl ContentHasher {
    pub(crate) fn new() -> Self {
        Self(blake3::Hasher::new())
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    pub(crate) fn finalize(self) -> ContentHash {
        ContentHash(*self.0.finalize().as_bytes())
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Show only the first 8 hex chars in Debug to keep
        // logs readable. Use `to_hex()` for the full form.
        write!(
            f,
            "blake3:{}…",
            &self.to_hex()[..CONTENT_HASH_DEBUG_HEX_PREFIX_LEN]
        )
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "blake3:{}", self.to_hex())
    }
}

/// Identifier for a manifest part. UUID v4 (random); not
/// derived from content hash so part-id stays stable while
/// the bytes evolve under it. (Content addressing operates
/// at the URI level, not the part-id level.)
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct PartId(pub Uuid);

impl PartId {
    pub fn new_v4() -> Self {
        Self(Uuid::new_v4())
    }
}

impl fmt::Display for PartId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// One node of the hierarchical manifest. Holds a bounded
/// set of `SuperfileEntry`s (default cap: 10K per part).
///
/// `ManifestPart` is the in-memory shape. The wire shape is
/// the Avro DTO emitted by [`encode`] and consumed by
/// [`decode`]. Reader-pinning semantics: parts are immutable
/// once written — content-addressing makes that invariant
/// load-bearing.
#[derive(Debug, Clone)]
pub struct ManifestPart {
    /// Format version of the part. Set to [`FORMAT_VERSION`]
    /// at encode time; verified at decode time.
    pub format_version: String,
    /// Identifier for this part — UUID v4, **not** derived
    /// from content.
    pub part_id: PartId,
    /// The superfiles this part references. Order is
    /// preserved across encode/decode for determinism
    /// (content addressing requires bit-stable output).
    pub superfiles: Vec<Arc<SuperfileEntry>>,
}

/// Errors from the Avro+zstd decode path.
#[derive(Debug, Error)]
pub enum PartParseError {
    #[error("zstd decompress failed: {0}")]
    Zstd(String),
    #[error("avro decode failed: {0}")]
    Avro(String),
    #[error("schema mismatch: {0}")]
    SchemaMismatch(String),
    #[error("per-summary decode failed: {0}")]
    SummaryDecode(#[from] DecodeError),
    #[error("malformed superfile_id uuid: {0}")]
    BadSuperfileId(String),
    #[error("incompatible major version: got {got}, supported {supported}")]
    IncompatibleMajorVersion { got: String, supported: String },
    #[error("missing field: {0}")]
    MissingField(&'static str),
    #[error("wrong avro field type for {0}")]
    WrongFieldType(&'static str),
    #[error("stem is not a normalized storage-safe label: {0:?}")]
    UnnormalizedStem(String),
}

/// The Avro schema for a `ManifestPart`.
///
/// Kept in one place so encoder + decoder stay in sync. The
/// schema is parsed once on first use and cached via
/// `std::sync::OnceLock`.
fn schema() -> &'static AvroSchema {
    static SCHEMA: OnceLock<AvroSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let schema_str = r#"
        {
          "type": "record",
          "name": "ManifestPart",
          "fields": [
            {"name": "format_version", "type": "string"},
            {"name": "part_id", "type": "string"},
            {"name": "superfiles", "type": {"type": "array", "items": {
              "type": "record",
              "name": "SuperfileEntry",
              "fields": [
                {"name": "superfile_id", "type": "string"},
                {"name": "uri", "type": "string"},
                {"name": "n_docs", "type": "long"},
                {"name": "id_min", "type": {"type": "fixed", "name": "IdMin", "size": 16}},
                {"name": "id_max", "type": {"type": "fixed", "name": "IdMax", "size": 16}},
                {"name": "partition_key", "type": "bytes"},
                {"name": "partition_hint", "type": ["null", "int"], "default": null},
                {"name": "scalar_stats", "type": "bytes"},
                {"name": "fts_summary", "type": "bytes"},
                {"name": "vector_summary", "type": "bytes"},
                {"name": "subsection_offsets", "type": ["null", "bytes"], "default": null},
                {"name": "vector_layout", "type": ["null", "string"], "default": null},
                {"name": "birth_version", "type": "long", "default": 0},
                {"name": "stem", "type": ["null", "string"], "default": null}
              ]
            }}}
          ]
        }
        "#;
        AvroSchema::parse_str(schema_str).expect("ManifestPart Avro schema parses")
    })
}

/// The record a [`FORMAT_VERSION_IDS`] part is written with: the named
/// shape plus each entry's physical schema (Arrow IPC bytes of its stored
/// schema, field ids in the metadata).
fn schema_ids() -> &'static AvroSchema {
    static SCHEMA: OnceLock<AvroSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let schema_str = r#"
        {
          "type": "record",
          "name": "ManifestPart",
          "fields": [
            {"name": "format_version", "type": "string"},
            {"name": "part_id", "type": "string"},
            {"name": "superfiles", "type": {"type": "array", "items": {
              "type": "record",
              "name": "SuperfileEntry",
              "fields": [
                {"name": "superfile_id", "type": "string"},
                {"name": "uri", "type": "string"},
                {"name": "n_docs", "type": "long"},
                {"name": "id_min", "type": {"type": "fixed", "name": "IdMin", "size": 16}},
                {"name": "id_max", "type": {"type": "fixed", "name": "IdMax", "size": 16}},
                {"name": "partition_key", "type": "bytes"},
                {"name": "partition_hint", "type": ["null", "int"], "default": null},
                {"name": "scalar_stats", "type": "bytes"},
                {"name": "fts_summary", "type": "bytes"},
                {"name": "vector_summary", "type": "bytes"},
                {"name": "subsection_offsets", "type": ["null", "bytes"], "default": null},
                {"name": "vector_layout", "type": ["null", "string"], "default": null},
                {"name": "birth_version", "type": "long", "default": 0},
                {"name": "stem", "type": ["null", "string"], "default": null},
                {"name": "physical_schema", "type": ["null", "bytes"], "default": null}
              ]
            }}}
          ]
        }
        "#;
        AvroSchema::parse_str(schema_str).expect("ManifestPart Avro schema with ids parses")
    })
}

/// The record a [`FORMAT_VERSION_SHARED_SCHEMAS`] part is written with: the
/// part's distinct physical schemas once each, entries pointing at theirs
/// by index, and each entry's constant columns.
fn schema_shared() -> &'static AvroSchema {
    static SCHEMA: OnceLock<AvroSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let schema_str = r#"
        {
          "type": "record",
          "name": "ManifestPart",
          "fields": [
            {"name": "format_version", "type": "string"},
            {"name": "part_id", "type": "string"},
            {"name": "physical_schemas", "type": {"type": "array", "items": "bytes"}},
            {"name": "superfiles", "type": {"type": "array", "items": {
              "type": "record",
              "name": "SuperfileEntry",
              "fields": [
                {"name": "superfile_id", "type": "string"},
                {"name": "uri", "type": "string"},
                {"name": "n_docs", "type": "long"},
                {"name": "id_min", "type": {"type": "fixed", "name": "IdMin", "size": 16}},
                {"name": "id_max", "type": {"type": "fixed", "name": "IdMax", "size": 16}},
                {"name": "partition_key", "type": "bytes"},
                {"name": "partition_hint", "type": ["null", "int"], "default": null},
                {"name": "scalar_stats", "type": "bytes"},
                {"name": "fts_summary", "type": "bytes"},
                {"name": "vector_summary", "type": "bytes"},
                {"name": "subsection_offsets", "type": ["null", "bytes"], "default": null},
                {"name": "vector_layout", "type": ["null", "string"], "default": null},
                {"name": "birth_version", "type": "long", "default": 0},
                {"name": "stem", "type": ["null", "string"], "default": null},
                {"name": "physical_schema_index", "type": ["null", "int"], "default": null},
                {"name": "constant_columns", "type": ["null", "bytes"], "default": null}
              ]
            }}}
          ]
        }
        "#;
        AvroSchema::parse_str(schema_str)
            .expect("ManifestPart Avro schema with shared schemas parses")
    })
}

/// The wire shape a part is encoded at: what every part is written at
/// now, or, for tests of the reader, the id-keyed shape before it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WireFormat {
    /// [`FORMAT_VERSION_IDS`].
    #[cfg_attr(not(test), allow(dead_code))]
    Ids,
    /// [`FORMAT_VERSION_SHARED_SCHEMAS`].
    SharedSchemas,
}

/// A part's distinct physical schemas in first-seen order, as the
/// [`FORMAT_VERSION_SHARED_SCHEMAS`] wire carries them. Entries that share
/// one `Arc` cost one lookup; equal schemas in separate `Arc`s are found by
/// their encoded bytes, so each is encoded once and written once.
#[derive(Default)]
struct SchemaTable {
    encoded: Vec<Vec<u8>>,
    by_pointer: HashMap<*const PhysicalSchema, i32>,
    by_bytes: HashMap<Vec<u8>, i32>,
}

impl SchemaTable {
    /// The index of `schema` in the table, adding it when new.
    fn index(&mut self, schema: &Arc<PhysicalSchema>) -> i32 {
        let pointer = Arc::as_ptr(schema);
        if let Some(index) = self.by_pointer.get(&pointer) {
            return *index;
        }
        let bytes = schema.to_ipc();
        let index = match self.by_bytes.get(&bytes) {
            Some(index) => *index,
            None => {
                let index = self.encoded.len() as i32;
                self.encoded.push(bytes.clone());
                self.by_bytes.insert(bytes, index);
                index
            }
        };
        self.by_pointer.insert(pointer, index);
        index
    }
}

/// An Avro `["null", T]` union of `value`.
fn optional(value: Option<AvroValue>) -> AvroValue {
    match value {
        Some(value) => AvroValue::Union(AVRO_UNION_VALUE_INDEX, Box::new(value)),
        None => AvroValue::Union(AVRO_UNION_NULL_INDEX, Box::new(AvroValue::Null)),
    }
}

/// The same schema as it stood before `stem` was added.
///
/// Datum bytes carry no schema, so a part written without `stem` can only
/// be read back with the schema that wrote it — reading it with the schema
/// above takes the array's next byte for the stem union. Kept for as long
/// as pre-stem parts exist.
fn schema_pre_stem() -> &'static AvroSchema {
    static SCHEMA: OnceLock<AvroSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let schema_str = r#"
        {
          "type": "record",
          "name": "ManifestPart",
          "fields": [
            {"name": "format_version", "type": "string"},
            {"name": "part_id", "type": "string"},
            {"name": "superfiles", "type": {"type": "array", "items": {
              "type": "record",
              "name": "SuperfileEntry",
              "fields": [
                {"name": "superfile_id", "type": "string"},
                {"name": "uri", "type": "string"},
                {"name": "n_docs", "type": "long"},
                {"name": "id_min", "type": {"type": "fixed", "name": "IdMin", "size": 16}},
                {"name": "id_max", "type": {"type": "fixed", "name": "IdMax", "size": 16}},
                {"name": "partition_key", "type": "bytes"},
                {"name": "partition_hint", "type": ["null", "int"], "default": null},
                {"name": "scalar_stats", "type": "bytes"},
                {"name": "fts_summary", "type": "bytes"},
                {"name": "vector_summary", "type": "bytes"},
                {"name": "subsection_offsets", "type": ["null", "bytes"], "default": null},
                {"name": "vector_layout", "type": ["null", "string"], "default": null},
                {"name": "birth_version", "type": "long", "default": 0}
              ]
            }}}
          ]
        }
        "#;
        AvroSchema::parse_str(schema_str).expect("pre-stem ManifestPart Avro schema parses")
    })
}

/// Encode a [`ManifestPart`] to raw Avro datum bytes.
///
/// Deliberately uncompressed: part payloads are dominated by fp32
/// centroid summaries and open-blob bytes that compress poorly, byte
/// volume is not the priced dimension (requests are), and the zstd
/// decode used to serialize the cold-open path (measured: 18 parts /
/// 507 MiB decoded one-at-a-time ≈ 27 s of open latency at 10M docs).
/// [`decode`] still reads legacy zstd-framed parts by magic-byte sniff.
///
/// Content addressing hashes the stored bytes — a re-encode of
/// bit-identical logical content produces the same URI (the
/// load-bearing property for cross-version part sharing).
pub fn encode(part: &ManifestPart) -> Vec<u8> {
    encode_with_mode(part, SummaryWireMode::Full)
}

/// [`encode`] with an explicit summary wire mode. `RoutingOnly` writes
/// each vector summary's cluster blocks as counts + 1-bit admit slab
/// (no fp32) — the sibling encoding consumer opens fetch. Everything
/// else (ids, stats, FTS blooms, offsets) is byte-identical to the full
/// form.
pub(crate) fn encode_with_mode(part: &ManifestPart, mode: SummaryWireMode) -> Vec<u8> {
    encode_at(part, mode, WireFormat::SharedSchemas)
}

/// [`encode_with_mode`] at the wire shape `format`.
fn encode_at(part: &ManifestPart, mode: SummaryWireMode, format: WireFormat) -> Vec<u8> {
    // Use schemaless Avro datum encoding (no OCF container).
    // The OCF wrapper carries a random 16-byte sync marker, which
    // would break content-addressing: encoding the same logical
    // part twice would produce different bytes → different
    // blake3 → different URI. Iceberg manifest files take the
    // same approach for the same reason.
    //
    // Every part this engine writes is a `FORMAT_VERSION_SHARED_SCHEMAS`
    // part: summary keys are field ids, `stem` is always present, and so are
    // the schema table and each entry's index into it, so the stamp names
    // exactly the schema that wrote the bytes, which is all a schemaless
    // datum decode has to go on.
    let mut schemas = SchemaTable::default();
    let schema_indexes: Vec<Option<i32>> = part
        .superfiles
        .iter()
        .map(|seg| match format {
            WireFormat::SharedSchemas => seg.physical_schema.as_ref().map(|ps| schemas.index(ps)),
            WireFormat::Ids => None,
        })
        .collect();
    let superfile_records: Vec<AvroValue> = part
        .superfiles
        .iter()
        .zip(&schema_indexes)
        .map(|(seg, schema_index)| {
            // Statistics that live in the part's summaries section are not
            // written into the part as well: a reader of the part alone
            // finds none and keeps every superfile, which is correct. (An
            // entry whose section this handle could not read never reaches
            // a part write: `section_entries` refuses it.)
            let scalar_bytes = match &seg.scalar_stats {
                ScalarStats::Inline(map) => encode_scalar_stats(map),
                ScalarStats::Section { .. } | ScalarStats::Unavailable => Vec::new(),
            };
            let fts_bytes = encode_fts_summary_map(&seg.fts_summary);
            let vector_bytes = encode_vector_summary_map(&seg.vector_summary, mode);

            let mut fields = vec![
                (
                    "superfile_id".into(),
                    AvroValue::String(seg.superfile_id.to_string()),
                ),
                ("uri".into(), AvroValue::String(seg.uri.0.to_string())),
                ("n_docs".into(), AvroValue::Long(seg.n_docs as i64)),
                (
                    "id_min".into(),
                    AvroValue::Fixed(ID_COLUMN_FIXED_BYTES, seg.id_min.to_be_bytes().to_vec()),
                ),
                (
                    "id_max".into(),
                    AvroValue::Fixed(ID_COLUMN_FIXED_BYTES, seg.id_max.to_be_bytes().to_vec()),
                ),
                (
                    "partition_key".into(),
                    AvroValue::Bytes(seg.partition_key.clone()),
                ),
                (
                    "partition_hint".into(),
                    match seg.partition_hint {
                        Some(b) => AvroValue::Union(
                            AVRO_UNION_VALUE_INDEX,
                            Box::new(AvroValue::Int(b as i32)),
                        ),
                        None => AvroValue::Union(AVRO_UNION_NULL_INDEX, Box::new(AvroValue::Null)),
                    },
                ),
                ("scalar_stats".into(), AvroValue::Bytes(scalar_bytes)),
                ("fts_summary".into(), AvroValue::Bytes(fts_bytes)),
                ("vector_summary".into(), AvroValue::Bytes(vector_bytes)),
                (
                    "subsection_offsets".into(),
                    match &seg.subsection_offsets {
                        Some(off) => AvroValue::Union(
                            AVRO_UNION_VALUE_INDEX,
                            Box::new(AvroValue::Bytes(encode_subsection_offsets(off))),
                        ),
                        None => AvroValue::Union(AVRO_UNION_NULL_INDEX, Box::new(AvroValue::Null)),
                    },
                ),
                (
                    "vector_layout".into(),
                    AvroValue::Union(
                        AVRO_UNION_VALUE_INDEX,
                        Box::new(AvroValue::String(seg.vector_layout.as_kv_value().into())),
                    ),
                ),
                (
                    "birth_version".into(),
                    AvroValue::Long(seg.birth_version as i64),
                ),
            ];
            fields.push((
                "stem".into(),
                match &seg.stem {
                    Some(stem) => AvroValue::Union(
                        AVRO_UNION_VALUE_INDEX,
                        Box::new(AvroValue::String(stem.clone())),
                    ),
                    None => AvroValue::Union(AVRO_UNION_NULL_INDEX, Box::new(AvroValue::Null)),
                },
            ));
            match format {
                WireFormat::SharedSchemas => {
                    fields.push((
                        "physical_schema_index".into(),
                        optional(schema_index.map(AvroValue::Int)),
                    ));
                    fields.push((
                        "constant_columns".into(),
                        optional(
                            seg.constant_columns
                                .as_ref()
                                .map(|all| AvroValue::Bytes(all.to_bytes().to_vec())),
                        ),
                    ));
                }
                WireFormat::Ids => fields.push((
                    "physical_schema".into(),
                    optional(
                        seg.physical_schema
                            .as_ref()
                            .map(|ps| AvroValue::Bytes(ps.to_ipc())),
                    ),
                )),
            }
            AvroValue::Record(fields)
        })
        .collect();

    // Stamped at the one wire exit, whatever the caller set, so no
    // construction site can write a part under an older major.
    let mut record = vec![(
        "format_version".into(),
        AvroValue::String(
            match format {
                WireFormat::SharedSchemas => FORMAT_VERSION_SHARED_SCHEMAS,
                WireFormat::Ids => FORMAT_VERSION_IDS,
            }
            .to_owned(),
        ),
    )];
    record.push((
        "part_id".into(),
        AvroValue::String(part.part_id.0.to_string()),
    ));
    if format == WireFormat::SharedSchemas {
        record.push((
            "physical_schemas".into(),
            AvroValue::Array(schemas.encoded.into_iter().map(AvroValue::Bytes).collect()),
        ));
    }
    record.push(("superfiles".into(), AvroValue::Array(superfile_records)));
    let writer_schema = match format {
        WireFormat::SharedSchemas => schema_shared(),
        WireFormat::Ids => schema_ids(),
    };
    to_avro_datum(writer_schema, AvroValue::Record(record)).expect("avro datum encode")
}

/// Leading magic of a zstd frame (little-endian `0xFD2FB528`). Parts
/// written before compression was dropped start with it; raw Avro datum
/// bytes cannot (the first byte is a record field's string length, and the
/// full four-byte sequence never prefixes our schema's encoding).
const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// Decode a manifest-part byte buffer back into a [`ManifestPart`].
///
/// Accepts both encodings: raw Avro datum bytes (current writers) and
/// legacy zstd-framed Avro (sniffed by the frame magic).
///
/// Verifies format-version compatibility (major must match
/// the constant [`FORMAT_VERSION`]; minor differences are
/// accepted).
/// Shared ceiling on the `open_blob` bytes one manifest load keeps resident.
///
/// A blob inlines a superfile's open-time ranges — the parquet footer tail,
/// and the FTS term dictionary and doc-lengths tail when each is small enough
/// to be worth copying — so a cold open costs no GET against the superfile
/// object. That is worth a few MiB on a table of a few hundred superfiles. It
/// is not worth it unbounded: a table of small, not-yet-compacted superfiles
/// inlines both FTS ranges into every entry, and the decoded blobs are then
/// held for the life of every process that opens the manifest. At 19,980
/// entries that reached 86 GB and could not be opened at all.
///
/// Past the ceiling an entry keeps its ranges and drops the inline bytes. Its
/// first open then fetches those ranges over the wire in one parallel wave —
/// the path a large superfile already takes, because its ranges exceed the
/// writer's inline cap and were never in the blob to begin with.
#[derive(Debug)]
pub struct OpenBlobBudget(AtomicU64);

impl OpenBlobBudget {
    /// A budget of `bytes`, shared across every part of one load.
    pub fn new(bytes: u64) -> Self {
        Self(AtomicU64::new(bytes))
    }

    /// No ceiling — every blob is kept. The shape of [`decode`].
    pub fn unlimited() -> Self {
        Self(AtomicU64::new(u64::MAX))
    }

    /// Claim `bytes`, or report that the budget is spent. Never partially
    /// claims: a blob is kept whole or not at all, because a partial blob
    /// would leave the open path fetching the remainder anyway.
    fn claim(&self, bytes: u64) -> bool {
        self.0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                (left >= bytes).then(|| left - bytes)
            })
            .is_ok()
    }

    /// Bytes still claimable. Observability and tests.
    pub fn remaining(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

/// [`decode`] with no ceiling on retained `open_blob` bytes.
pub fn decode(bytes: &[u8], legacy: &LegacyNames) -> Result<ManifestPart, PartParseError> {
    decode_with_blob_budget(bytes, &OpenBlobBudget::unlimited(), legacy)
}

/// Decode a part, keeping inline open blobs only while `budget` allows.
///
/// A [`FORMAT_VERSION_IDS`] or [`FORMAT_VERSION_SHARED_SCHEMAS`] part
/// stores summary keys as field ids and needs nothing else. An older part stores column names, which `legacy`
/// resolves: they were the current names when the part was written and
/// could not have changed since, because no engine before field ids could
/// rename a column.
pub fn decode_with_blob_budget(
    bytes: &[u8],
    budget: &OpenBlobBudget,
    legacy: &LegacyNames,
) -> Result<ManifestPart, PartParseError> {
    let legacy_decompressed;
    let avro_bytes: &[u8] = if bytes.starts_with(&ZSTD_FRAME_MAGIC) {
        legacy_decompressed =
            stream::decode_all(bytes).map_err(|e| PartParseError::Zstd(e.to_string()))?;
        &legacy_decompressed
    } else {
        bytes
    };
    // Schemaless datum decode — mirrors `to_avro_datum` in
    // `encode`. The schema is in-source (compiled in), so the
    // reader doesn't need a wire-side schema — but it does have to
    // pick the one that wrote these bytes, and `format_version`
    // names it: `1.0` is the record as it stood before `stem`.
    let format_version = peek_format_version(avro_bytes)?;
    check_major(&format_version)?;
    let (writer_schema, legacy) = match major_of(&format_version) {
        m if m == major_of(FORMAT_VERSION) => (schema_pre_stem(), Some(legacy)),
        m if m == major_of(FORMAT_VERSION_NAMED) => (schema(), Some(legacy)),
        m if m == major_of(FORMAT_VERSION_IDS) => (schema_ids(), None),
        _ => (schema_shared(), None),
    };
    let mut cursor = Cursor::new(avro_bytes);
    let value = from_avro_datum(writer_schema, &mut cursor, None)
        .map_err(|e| PartParseError::Avro(e.to_string()))?;

    let fields = match value {
        AvroValue::Record(r) => r,
        _ => {
            return Err(PartParseError::SchemaMismatch(
                "top-level not a record".into(),
            ));
        }
    };
    let mut map: HashMap<String, AvroValue> = fields.into_iter().collect();

    // Already read off the bytes above, to pick the schema.
    take_string(&mut map, "format_version")?;

    let part_id_str = take_string(&mut map, "part_id")?;
    let part_id = PartId(
        Uuid::parse_str(&part_id_str).map_err(|e| PartParseError::BadSuperfileId(e.to_string()))?,
    );

    // A part at the shared-schema format names each distinct schema once;
    // its entries point at them, so they share one copy each by decoding.
    let shared_schemas: Option<Vec<Arc<PhysicalSchema>>> = match map.remove("physical_schemas") {
        Some(AvroValue::Array(encoded)) => Some(
            encoded
                .into_iter()
                .map(|value| match value {
                    AvroValue::Bytes(b) => PhysicalSchema::from_ipc(&b)
                        .map(Arc::new)
                        .map_err(PartParseError::SchemaMismatch),
                    _ => Err(PartParseError::WrongFieldType("physical_schemas")),
                })
                .collect::<Result<_, _>>()?,
        ),
        Some(_) => return Err(PartParseError::WrongFieldType("physical_schemas")),
        None => None,
    };

    let superfiles_val = map
        .remove("superfiles")
        .ok_or(PartParseError::MissingField("superfiles"))?;
    let segs = match superfiles_val {
        AvroValue::Array(a) => a,
        _ => return Err(PartParseError::WrongFieldType("superfiles")),
    };
    let mut superfiles = Vec::with_capacity(segs.len());
    for seg_val in segs {
        superfiles.push(Arc::new(decode_superfile(
            seg_val,
            budget,
            legacy,
            shared_schemas.as_deref(),
        )?));
    }
    if shared_schemas.is_none() {
        share_physical_schemas(&mut superfiles);
    }

    Ok(ManifestPart {
        format_version,
        part_id,
        superfiles,
    })
}

/// Entries that declare the same physical schema share one copy of it.
/// Every file of a commit is built against the table's schema of the
/// day, so a part's entries mostly agree, and a schema of thousands of
/// columns costs more resident than the entry it describes.
pub(crate) fn share_physical_schemas(entries: &mut [Arc<SuperfileEntry>]) {
    let mut distinct: Vec<Arc<PhysicalSchema>> = Vec::new();
    for entry in entries.iter_mut() {
        let Some(schema) = entry.physical_schema.as_ref() else {
            continue;
        };
        // The pointer first: entries decoded from one part, or shared once
        // already, are the same `Arc`, and comparing thousands of columns
        // for each of them is what this would otherwise cost.
        match distinct
            .iter()
            .find(|seen| Arc::ptr_eq(seen, schema) || **seen == *schema)
        {
            Some(seen) if Arc::ptr_eq(seen, schema) => {}
            Some(seen) => {
                let shared = Some(Arc::clone(seen));
                match Arc::get_mut(entry) {
                    Some(entry) => entry.physical_schema = shared,
                    None => {
                        *entry = Arc::new(SuperfileEntry {
                            physical_schema: shared,
                            ..(**entry).clone()
                        })
                    }
                }
            }
            None => distinct.push(Arc::clone(schema)),
        }
    }
}

/// Read `format_version` straight off the datum bytes. It is the record's
/// first field in either shape, so a bare `string` schema reads it without
/// the rest — which is what lets the reader pick a schema before decoding.
fn peek_format_version(bytes: &[u8]) -> Result<String, PartParseError> {
    let mut cursor = Cursor::new(bytes);
    match from_avro_datum(&AvroSchema::String, &mut cursor, None)
        .map_err(|e| PartParseError::Avro(e.to_string()))?
    {
        AvroValue::String(s) => Ok(s),
        _ => Err(PartParseError::SchemaMismatch(
            "format_version is not a string".into(),
        )),
    }
}

/// Decode one entry. `shared_schemas` is the part's schema table when the
/// part is at [`FORMAT_VERSION_SHARED_SCHEMAS`]; an older part carries each
/// entry's schema on the entry.
fn decode_superfile(
    v: AvroValue,
    budget: &OpenBlobBudget,
    legacy: Option<&LegacyNames>,
    shared_schemas: Option<&[Arc<PhysicalSchema>]>,
) -> Result<SuperfileEntry, PartParseError> {
    let fields = match v {
        AvroValue::Record(r) => r,
        _ => {
            return Err(PartParseError::SchemaMismatch(
                "superfile not a record".into(),
            ));
        }
    };
    let mut map: HashMap<String, AvroValue> = fields.into_iter().collect();

    let superfile_id = Uuid::parse_str(&take_string(&mut map, "superfile_id")?)
        .map_err(|e| PartParseError::BadSuperfileId(e.to_string()))?;
    let uri = Uuid::parse_str(&take_string(&mut map, "uri")?)
        .map_err(|e| PartParseError::BadSuperfileId(e.to_string()))?;
    let n_docs = take_long(&mut map, "n_docs")? as u64;
    let id_min = take_i128_be(&mut map, "id_min")?;
    let id_max = take_i128_be(&mut map, "id_max")?;
    let partition_key = take_bytes(&mut map, "partition_key")?;
    let partition_hint = take_optional_int(&mut map, "partition_hint")?.map(|i| i as u32);
    let scalar_bytes = take_bytes(&mut map, "scalar_stats")?;
    let fts_bytes = take_bytes(&mut map, "fts_summary")?;
    let vector_bytes = take_bytes(&mut map, "vector_summary")?;

    // `subsection_offsets` lands as a separate
    // optional bytes field below. Parsed if present; defaulted to
    // None for older manifests so old parts decode losslessly
    // (the cold-open path falls back to the 2-RTT shape).
    let subsection_offsets = take_optional_bytes(&mut map, "subsection_offsets")?
        .map(|b| decode_subsection_offsets(&b, budget))
        .transpose()?;
    let vector_layout = take_optional_string(&mut map, "vector_layout")?
        .and_then(|s| VectorLayout::from_kv_value(&s))
        .unwrap_or(VectorLayout::Ivf);
    // Tolerant of absence (0 = genesis) so parts written before the field
    // decode losslessly.
    let birth_version = match map.remove("birth_version") {
        Some(AvroValue::Long(n)) => n as u64,
        _ => 0,
    };
    // Absent on every part written before source-named superfiles existed,
    // and on every entry without a single source since: `None` is the
    // unnamed key shape those superfiles actually have.
    //
    // Validated rather than trusted, because this string is concatenated into
    // an object key by `SuperfileEntry::storage_path()` and that key is what
    // every read, every write and gc's keep-set use. A part is written by our
    // own writer, but it is written into a bucket the customer owns under BYOB
    // and can be edited there - so a stem carrying a `/` or a `..` would let a
    // manifest point the engine at a different key namespace, or at somebody
    // else's prefix. `superfile_stem` is idempotent on its own output, so
    // "normalizes to itself" is exactly the check for "this came out of the
    // writer".
    let stem = take_optional_string(&mut map, "stem")?;
    if let Some(value) = stem.as_deref()
        && superfile_stem(value).as_deref() != Some(value)
    {
        return Err(PartParseError::UnnormalizedStem(value.to_string()));
    }
    let (physical_schema, constant_columns) = match shared_schemas {
        Some(schemas) => {
            let physical_schema = match take_optional_int(&mut map, "physical_schema_index")? {
                Some(index) => Some(Arc::clone(
                    usize::try_from(index)
                        .ok()
                        .and_then(|index| schemas.get(index))
                        .ok_or_else(|| {
                            PartParseError::SchemaMismatch(format!(
                                "physical schema index {index} past the part's {} schemas",
                                schemas.len()
                            ))
                        })?,
                )),
                None => None,
            };
            let constant_columns = take_optional_bytes(&mut map, "constant_columns")?
                .map(|bytes| Arc::new(ConstantColumns::from_bytes(bytes, n_docs)));
            (physical_schema, constant_columns)
        }
        // Absent on every part written before the field existed.
        None => {
            let physical_schema = match map.remove("physical_schema") {
                Some(AvroValue::Union(_, inner)) => match *inner {
                    AvroValue::Bytes(b) => Some(Arc::new(
                        PhysicalSchema::from_ipc(&b).map_err(PartParseError::SchemaMismatch)?,
                    )),
                    _ => None,
                },
                _ => None,
            };
            (physical_schema, None)
        }
    };

    Ok(SuperfileEntry {
        superfile_id,
        uri: SuperfileUri(uri),
        stem,
        physical_schema,
        constant_columns,
        n_docs,
        id_min,
        id_max,
        scalar_stats: decode_scalar_stats(&scalar_bytes, legacy)?.into(),
        fts_summary: decode_fts_summary_map(&fts_bytes, legacy)?,
        vector_summary: decode_vector_summary_map(&vector_bytes, legacy)?,
        partition_key,
        partition_hint,
        subsection_offsets,
        vector_layout,
        birth_version,
    })
}

/// The MAJOR of a `MAJOR.MINOR` format version.
fn major_of(fv: &str) -> &str {
    fv.split('.').next().unwrap_or("")
}

fn check_major(fv: &str) -> Result<(), PartParseError> {
    let got_major = major_of(fv);
    if !SUPPORTED_MAJORS.contains(&got_major) {
        return Err(PartParseError::IncompatibleMajorVersion {
            got: fv.to_string(),
            supported: FORMAT_VERSION_SHARED_SCHEMAS.to_string(),
        });
    }
    Ok(())
}

fn take_string(
    map: &mut HashMap<String, AvroValue>,
    name: &'static str,
) -> Result<String, PartParseError> {
    match map.remove(name).ok_or(PartParseError::MissingField(name))? {
        AvroValue::String(s) => Ok(s),
        _ => Err(PartParseError::WrongFieldType(name)),
    }
}

fn take_long(
    map: &mut HashMap<String, AvroValue>,
    name: &'static str,
) -> Result<i64, PartParseError> {
    match map.remove(name).ok_or(PartParseError::MissingField(name))? {
        AvroValue::Long(v) => Ok(v),
        _ => Err(PartParseError::WrongFieldType(name)),
    }
}

fn take_bytes(
    map: &mut HashMap<String, AvroValue>,
    name: &'static str,
) -> Result<Vec<u8>, PartParseError> {
    match map.remove(name).ok_or(PartParseError::MissingField(name))? {
        AvroValue::Bytes(b) => Ok(b),
        _ => Err(PartParseError::WrongFieldType(name)),
    }
}

fn take_i128_be(
    map: &mut HashMap<String, AvroValue>,
    name: &'static str,
) -> Result<i128, PartParseError> {
    let bytes = match map.remove(name).ok_or(PartParseError::MissingField(name))? {
        AvroValue::Fixed(ID_COLUMN_FIXED_BYTES, b) => b,
        _ => return Err(PartParseError::WrongFieldType(name)),
    };
    let arr: [u8; ID_COLUMN_FIXED_BYTES] = bytes
        .as_slice()
        .try_into()
        .map_err(|_| PartParseError::WrongFieldType(name))?;
    Ok(i128::from_be_bytes(arr))
}

fn take_optional_int(
    map: &mut HashMap<String, AvroValue>,
    name: &'static str,
) -> Result<Option<i32>, PartParseError> {
    match map.remove(name).ok_or(PartParseError::MissingField(name))? {
        AvroValue::Union(_, boxed) => match *boxed {
            AvroValue::Null => Ok(None),
            AvroValue::Int(v) => Ok(Some(v)),
            _ => Err(PartParseError::WrongFieldType(name)),
        },
        AvroValue::Null => Ok(None),
        AvroValue::Int(v) => Ok(Some(v)),
        _ => Err(PartParseError::WrongFieldType(name)),
    }
}

/// Pull an optional string field. Missing-key returns `Ok(None)` so
/// new schema fields stay backward-compatible with parts emitted
/// before they were added.
fn take_optional_string(
    map: &mut HashMap<String, AvroValue>,
    name: &'static str,
) -> Result<Option<String>, PartParseError> {
    match map.remove(name) {
        None => Ok(None),
        Some(AvroValue::Union(_, boxed)) => match *boxed {
            AvroValue::Null => Ok(None),
            AvroValue::String(s) => Ok(Some(s)),
            _ => Err(PartParseError::WrongFieldType(name)),
        },
        Some(AvroValue::Null) => Ok(None),
        Some(AvroValue::String(s)) => Ok(Some(s)),
        Some(_) => Err(PartParseError::WrongFieldType(name)),
    }
}

/// Pull an optional bytes field. Missing-key returns `Ok(None)` so
/// new schema fields stay backward-compatible with parts emitted
/// before they were added (e.g. `subsection_offsets`).
fn take_optional_bytes(
    map: &mut HashMap<String, AvroValue>,
    name: &'static str,
) -> Result<Option<Vec<u8>>, PartParseError> {
    match map.remove(name) {
        None => Ok(None),
        Some(AvroValue::Union(_, boxed)) => match *boxed {
            AvroValue::Null => Ok(None),
            AvroValue::Bytes(b) => Ok(Some(b)),
            _ => Err(PartParseError::WrongFieldType(name)),
        },
        Some(AvroValue::Null) => Ok(None),
        Some(AvroValue::Bytes(b)) => Ok(Some(b)),
        Some(_) => Err(PartParseError::WrongFieldType(name)),
    }
}

/// Encode [`SubsectionOffsets`] as a flat byte string: a 1-byte
/// version tag, then `total_size`, optional `(vec_off, vec_len)`,
/// optional `(fts_off, fts_len)`, and exact open-time range lists.
///
/// Stays in lock-step with [`decode_subsection_offsets`].
fn encode_subsection_offsets(off: &SubsectionOffsets) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        1 + 8
            + 1
            + 16
            + 1
            + 16
            + 4
            + off.vec_open_ranges.len() * 16
            + 4
            + off.fts_open_ranges.len() * 16,
    );
    out.push(SUBSECTION_OFFSETS_VERSION_CURRENT);
    out.extend_from_slice(&off.total_size.to_le_bytes());
    match off.vec {
        Some((o, l)) => {
            out.push(SUBSECTION_FLAG_PRESENT);
            out.extend_from_slice(&o.to_le_bytes());
            out.extend_from_slice(&l.to_le_bytes());
        }
        None => out.push(SUBSECTION_FLAG_ABSENT),
    }
    match off.fts {
        Some((o, l)) => {
            out.push(SUBSECTION_FLAG_PRESENT);
            out.extend_from_slice(&o.to_le_bytes());
            out.extend_from_slice(&l.to_le_bytes());
        }
        None => out.push(SUBSECTION_FLAG_ABSENT),
    }
    encode_range_list(&mut out, &off.vec_open_ranges);
    encode_range_list(&mut out, &off.fts_open_ranges);
    encode_open_blob(&mut out, &off.open_blob);
    out
}

/// Encode the inline open-batch blob: a u32 count, then each
/// entry as `(u64 absolute_offset, u32 byte_len, bytes)`. Stays
/// in lock-step with [`decode_open_blob`].
fn encode_open_blob(out: &mut Vec<u8>, blob: &[(u64, Vec<u8>)]) {
    out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    for (off, bytes) in blob {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }
}

fn encode_range_list(out: &mut Vec<u8>, ranges: &[(u64, u64)]) {
    out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
    for &(off, len) in ranges {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
    }
}

fn decode_subsection_offsets(
    bytes: &[u8],
    budget: &OpenBlobBudget,
) -> Result<SubsectionOffsets, PartParseError> {
    let mut cur = bytes;
    let take = |cur: &mut &[u8], n: usize| -> Result<Vec<u8>, PartParseError> {
        if cur.len() < n {
            return Err(PartParseError::SchemaMismatch(
                "subsection_offsets truncated".into(),
            ));
        }
        let (head, tail) = cur.split_at(n);
        let out = head.to_vec();
        *cur = tail;
        Ok(out)
    };
    let read_u64 = |cur: &mut &[u8]| -> Result<u64, PartParseError> {
        let b = take(cur, U64_BYTES)?;
        let arr: [u8; U64_BYTES] = b
            .as_slice()
            .try_into()
            .map_err(|_| PartParseError::SchemaMismatch("subsection_offsets u64 read".into()))?;
        Ok(u64::from_le_bytes(arr))
    };
    let ver = take(&mut cur, 1)?[0];
    if ver != SUBSECTION_OFFSETS_VERSION_LEGACY && ver != SUBSECTION_OFFSETS_VERSION_CURRENT {
        return Err(PartParseError::SchemaMismatch(format!(
            "subsection_offsets unknown version {ver}"
        )));
    }
    let total_size = read_u64(&mut cur)?;
    let vec_flag = take(&mut cur, 1)?[0];
    let vec = if vec_flag == SUBSECTION_FLAG_PRESENT {
        let o = read_u64(&mut cur)?;
        let l = read_u64(&mut cur)?;
        Some((o, l))
    } else {
        None
    };
    let fts_flag = take(&mut cur, 1)?[0];
    let fts = if fts_flag == SUBSECTION_FLAG_PRESENT {
        let o = read_u64(&mut cur)?;
        let l = read_u64(&mut cur)?;
        Some((o, l))
    } else {
        None
    };
    let vec_open_ranges = decode_range_list(&mut cur, &read_u64, &take)?;
    let fts_open_ranges = decode_range_list(&mut cur, &read_u64, &take)?;
    // Version 3 appends the inline open-batch blob; version 2 has
    // none (and leaves `cur` empty here).
    let open_blob = if ver >= SUBSECTION_OFFSETS_VERSION_CURRENT {
        decode_open_blob(&mut cur, &read_u64, &take, budget)?
    } else {
        Vec::new()
    };
    if !cur.is_empty() {
        return Err(PartParseError::SchemaMismatch(
            "subsection_offsets has trailing bytes".into(),
        ));
    }
    Ok(SubsectionOffsets {
        total_size,
        vec,
        fts,
        vec_open_ranges,
        fts_open_ranges,
        open_blob,
    })
}

fn decode_open_blob(
    cur: &mut &[u8],
    read_u64: &impl Fn(&mut &[u8]) -> Result<u64, PartParseError>,
    take: &impl Fn(&mut &[u8], usize) -> Result<Vec<u8>, PartParseError>,
    budget: &OpenBlobBudget,
) -> Result<Vec<(u64, Vec<u8>)>, PartParseError> {
    let count_bytes = take(cur, U32_BYTES)?;
    let count = u32::from_le_bytes(
        count_bytes
            .as_slice()
            .try_into()
            .map_err(|_| PartParseError::SchemaMismatch("open_blob count read".into()))?,
    ) as usize;
    let mut blob = Vec::with_capacity(count);
    for _ in 0..count {
        let off = read_u64(cur)?;
        let len_bytes = take(cur, U32_BYTES)?;
        let len = u32::from_le_bytes(
            len_bytes
                .as_slice()
                .try_into()
                .map_err(|_| PartParseError::SchemaMismatch("open_blob len read".into()))?,
        ) as usize;
        // Over budget: step past the payload without materializing it. The
        // entry keeps its ranges, so the open path fetches them over the
        // wire — `uncovered_ranges` already computes exactly that for a
        // blob the writer left incomplete.
        if !budget.claim(len as u64) {
            if cur.len() < len {
                return Err(PartParseError::SchemaMismatch(
                    "open_blob payload runs past the buffer".into(),
                ));
            }
            *cur = &cur[len..];
            continue;
        }
        let bytes = take(cur, len)?;
        blob.push((off, bytes));
    }
    Ok(blob)
}

fn decode_range_list(
    cur: &mut &[u8],
    read_u64: &impl Fn(&mut &[u8]) -> Result<u64, PartParseError>,
    take: &impl Fn(&mut &[u8], usize) -> Result<Vec<u8>, PartParseError>,
) -> Result<Vec<(u64, u64)>, PartParseError> {
    let count_bytes = take(cur, U32_BYTES)?;
    let count = u32::from_le_bytes(count_bytes.as_slice().try_into().map_err(|_| {
        PartParseError::SchemaMismatch("subsection_offsets range count read".into())
    })?) as usize;
    let mut ranges = Vec::with_capacity(count);
    for _ in 0..count {
        ranges.push((read_u64(cur)?, read_u64(cur)?));
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    //! Avro+zstd round-trip tests for `ManifestPart`.
    //!
    //! Covers: empty / single / multi-superfile round-trip;
    //! every per-superfile summary type (scalar stats, fts
    //! summary, vector summary) survives bit-exactly through
    //! encode → decode; centroid f32 values are bit-identical
    //! (no decimal-string round-trip); content_hash covers
    //! the entire compressed byte buffer; same logical
    //! content → same bytes + same content_hash (the
    //! property cross-version part-reuse rides on);
    //! format_version major/minor compat; corrupt zstd
    //! surfaces a typed error.
    use std::{collections::HashMap, sync::Arc};

    use arrow_schema::{DataType, Field, Schema};

    use crate::{
        superfile::fts::reader::ColumnLengthStats,
        supertable::schema::{FieldId, LegacyNames},
        test_helpers::fid,
    };

    /// `from_hex` is the exact inverse of `to_hex` — the recovery path a
    /// content-addressed cache file name round-trips through — and
    /// rejects wrong lengths and non-hex input. Debug elides to the
    /// short prefix for log readability; Display carries the full
    /// digest; a `PartId` displays as its bare uuid.
    #[test]
    fn content_hash_hex_round_trip_and_formats() {
        let hash = ContentHash::of(b"the quick brown fox");
        let hex = hash.to_hex();
        assert_eq!(hex.len(), BLAKE3_HEX_LEN);
        assert_eq!(ContentHash::from_hex(&hex), Some(hash));
        assert_eq!(
            ContentHash::from_hex(&hex.to_uppercase()),
            Some(hash),
            "upper-case hex parses too"
        );
        assert_eq!(ContentHash::from_hex("abc123"), None, "wrong length");
        assert_eq!(
            ContentHash::from_hex(&"zz".repeat(BLAKE3_DIGEST_BYTES)),
            None,
            "non-hex bytes"
        );
        assert_eq!(format!("{hash}"), format!("blake3:{hex}"));
        let debug = format!("{hash:?}");
        assert!(
            debug.starts_with("blake3:") && debug.ends_with('…'),
            "Debug is the elided form: {debug}"
        );
        assert!(debug.contains(&hex[..CONTENT_HASH_DEBUG_HEX_PREFIX_LEN]));
        let part_id = PartId::new_v4();
        assert_eq!(format!("{part_id}"), part_id.0.to_string());
    }

    use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
    use bytes::Bytes;
    use uuid::Uuid;

    use super::*;
    use crate::supertable::{
        SuperfileEntry, SuperfileUri,
        manifest::{FtsSummaryAgg, ScalarStatsAgg, VectorSummary, bloom::BloomBuilder},
        schema::{PhysicalSchema, TableSchema},
    };

    fn fresh_superfile(n_docs: u64) -> Arc<SuperfileEntry> {
        let id = Uuid::new_v4();
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs,
            id_min: 0,
            id_max: n_docs.saturating_sub(1) as i128,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    fn fresh_part(superfiles: Vec<Arc<SuperfileEntry>>) -> ManifestPart {
        ManifestPart {
            format_version: FORMAT_VERSION.into(),
            part_id: PartId::new_v4(),
            superfiles,
        }
    }

    fn make_fts_summary(seed: u8, n_terms: u32, range: (Vec<u8>, Vec<u8>)) -> FtsSummaryAgg {
        let mut builder = BloomBuilder::with_n_blocks(16);
        for i in 0..n_terms {
            let key = format!("term_{}_{i}", seed);
            builder.insert(key.as_bytes());
        }
        FtsSummaryAgg::new_with_params(
            Some(builder.finish()),
            n_terms,
            range,
            ColumnLengthStats::default(),
            None,
        )
    }

    fn make_vector_summary(dim: usize, seed: f32) -> VectorSummary {
        let centroid: Vec<f32> = (0..dim).map(|i| seed + i as f32 * 0.001).collect();
        VectorSummary {
            centroid,
            cells: Vec::new(),
        }
    }

    fn make_scalar_stats() -> HashMap<FieldId, ScalarStatsAgg> {
        // Cover Int64, Float64, Boolean, Utf8 — the four
        // shapes the existing skip path supports.
        let mut cols: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        cols.insert(
            fid("ts"),
            ScalarStatsAgg::from_min_max(
                Arc::new(Int64Array::from(vec![1_715_000_000_i64])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1_715_086_400_i64])) as ArrayRef,
            ),
        );
        cols.insert(
            fid("score"),
            ScalarStatsAgg::from_min_max(
                Arc::new(Float64Array::from(vec![0.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.999_999])) as ArrayRef,
            ),
        );
        cols.insert(
            fid("active"),
            ScalarStatsAgg::from_min_max(
                Arc::new(BooleanArray::from(vec![false])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![true])) as ArrayRef,
            ),
        );
        cols.insert(
            fid("category"),
            ScalarStatsAgg::from_min_max(
                Arc::new(StringArray::from(vec!["alpha"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["zulu"])) as ArrayRef,
            ),
        );
        cols
    }

    fn make_rich_superfile() -> Arc<SuperfileEntry> {
        let id = Uuid::new_v4();
        let mut fts = HashMap::new();
        fts.insert(
            fid("title"),
            make_fts_summary(1, 50, (b"alpha".to_vec(), b"zulu".to_vec())),
        );
        fts.insert(
            fid("body"),
            make_fts_summary(2, 30, (b"".to_vec(), b"\xff\xff".to_vec())),
        );

        let mut vec_summary = HashMap::new();
        vec_summary.insert(fid("emb"), make_vector_summary(8, 0.5));
        vec_summary.insert(fid("img"), make_vector_summary(16, 1.25));

        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 12_345,
            id_min: 1_000,
            id_max: 13_344,
            scalar_stats: make_scalar_stats().into(),
            fts_summary: fts,
            vector_summary: vec_summary,
            partition_key: vec![0x42, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
            partition_hint: Some(13),
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: Some(SubsectionOffsets {
                total_size: 12_345_678,
                vec: Some((123_456, 78_910)),
                fts: Some((11_111, 22_222)),
                vec_open_ranges: vec![(123_456, 96), (200_000, 4096)],
                fts_open_ranges: vec![(11_111, 1024), (30_000, 2048)],
                open_blob: vec![(12_345_614, vec![0xAB; 64]), (123_456, vec![0xCD; 96])],
            }),
        })
    }

    /// The blob budget is a ceiling on retained inline bytes, not on decoding:
    /// entries past it keep every other field — including the ranges the open
    /// path needs to fetch for itself — and only the inline payload is dropped.
    #[test]
    fn open_blob_budget_drops_inline_bytes_past_the_ceiling_and_keeps_the_ranges() {
        let entries: Vec<_> = (0..3).map(|_| make_rich_superfile()).collect();
        let blob_bytes: u64 = entries[0]
            .subsection_offsets
            .as_ref()
            .expect("offsets")
            .open_blob
            .iter()
            .map(|(_, b)| b.len() as u64)
            .sum();
        assert!(blob_bytes > 0, "the fixture must carry an inline blob");
        let encoded = encode(&fresh_part(entries));

        // Room for the first entry's blob and nothing after it.
        let budget = OpenBlobBudget::new(blob_bytes);
        let decoded =
            decode_with_blob_budget(&encoded, &budget, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.superfiles.len(), 3);

        let first = decoded.superfiles[0]
            .subsection_offsets
            .as_ref()
            .expect("first offsets");
        assert!(
            !first.open_blob.is_empty(),
            "the first entry fits the budget and keeps its blob"
        );
        assert_eq!(budget.remaining(), 0, "the first entry spends the budget");

        for (i, entry) in decoded.superfiles.iter().enumerate().skip(1) {
            let off = entry.subsection_offsets.as_ref().expect("offsets");
            assert!(
                off.open_blob.is_empty(),
                "entry {i} is past the ceiling and must drop its inline bytes"
            );
            // What the open path falls back on must survive.
            assert_eq!(off.total_size, first.total_size, "entry {i} total_size");
            assert_eq!(
                off.fts_open_ranges, first.fts_open_ranges,
                "entry {i} fts ranges"
            );
            assert_eq!(
                off.vec_open_ranges, first.vec_open_ranges,
                "entry {i} vec ranges"
            );
            assert_eq!(off.vec, first.vec, "entry {i} vec subsection");
            assert_eq!(off.fts, first.fts, "entry {i} fts subsection");
        }

        // Skipping a payload must leave the cursor where the next field starts,
        // so a skipped entry decodes identically to the unbudgeted decode of the
        // same bytes apart from the inline blob itself.
        let whole = decode(&encoded, &LegacyNames::none()).expect("unbudgeted decode");
        for i in 1..decoded.superfiles.len() {
            assert_superfiles_equal(&decoded.superfiles[i], &whole.superfiles[i]);
            assert!(
                !whole.superfiles[i]
                    .subsection_offsets
                    .as_ref()
                    .expect("offsets")
                    .open_blob
                    .is_empty(),
                "the unbudgeted decode is the control and must keep entry {i}'s blob"
            );
        }
    }

    /// The default path keeps every blob — the budget is opt-in.
    #[test]
    fn unlimited_open_blob_budget_keeps_every_inline_blob() {
        let entries: Vec<_> = (0..3).map(|_| make_rich_superfile()).collect();
        let expected = entries[0]
            .subsection_offsets
            .as_ref()
            .expect("offsets")
            .open_blob
            .clone();
        let decoded = decode(&encode(&fresh_part(entries)), &LegacyNames::none()).expect("decode");
        for (i, entry) in decoded.superfiles.iter().enumerate() {
            assert_eq!(
                entry
                    .subsection_offsets
                    .as_ref()
                    .expect("offsets")
                    .open_blob,
                expected,
                "entry {i} must keep its blob when no ceiling is set"
            );
        }
    }

    fn assert_superfiles_equal(a: &SuperfileEntry, b: &SuperfileEntry) {
        assert_eq!(a.superfile_id, b.superfile_id, "superfile_id");
        assert_eq!(a.uri, b.uri, "uri");
        assert_eq!(a.n_docs, b.n_docs, "n_docs");
        assert_eq!(a.id_min, b.id_min, "id_min");
        assert_eq!(a.id_max, b.id_max, "id_max");
        assert_eq!(a.partition_key, b.partition_key, "partition_key");
        assert_eq!(a.partition_hint, b.partition_hint, "partition_hint");

        assert_eq!(
            a.scalar_stats.len(),
            b.scalar_stats.len(),
            "scalar_stats column count"
        );
        for (k, a_agg) in a.scalar_stats.map().iter() {
            let (a_min, a_max) = (&a_agg.min, &a_agg.max);
            let b_agg = b
                .scalar_stats
                .get(*k)
                .unwrap_or_else(|| panic!("missing scalar col {k}"));
            let (b_min, b_max) = (&b_agg.min, &b_agg.max);
            assert_eq!(a_min.data_type(), b_min.data_type(), "scalar {k} min type");
            assert_eq!(a_max.data_type(), b_max.data_type(), "scalar {k} max type");
            assert_eq!(a_min.to_data(), b_min.to_data(), "scalar {k} min data");
            assert_eq!(a_max.to_data(), b_max.to_data(), "scalar {k} max data");
        }

        assert_eq!(a.fts_summary.len(), b.fts_summary.len(), "fts col count");
        for (k, av) in &a.fts_summary {
            let bv = b
                .fts_summary
                .get(k)
                .unwrap_or_else(|| panic!("missing fts col {k}"));
            assert_eq!(
                av.n_terms_distinct, bv.n_terms_distinct,
                "fts {k} n_terms_distinct"
            );
            assert_eq!(av.term_range, bv.term_range, "fts {k} term_range");
            assert_eq!(
                av.term_bloom.as_ref().map(|b| b.to_bytes()),
                bv.term_bloom.as_ref().map(|b| b.to_bytes()),
                "fts {k} bloom bytes"
            );
        }

        // Bit-exact float compare via to_bits() — catches
        // any decimal-string round-trip.
        assert_eq!(a.vector_summary.len(), b.vector_summary.len(), "vec count");
        for (k, av) in &a.vector_summary {
            let bv = b
                .vector_summary
                .get(k)
                .unwrap_or_else(|| panic!("missing vec col {k}"));
            assert_eq!(av.centroid.len(), bv.centroid.len(), "vec {k} dim");
            for (i, (af, bf)) in av.centroid.iter().zip(bv.centroid.iter()).enumerate() {
                assert_eq!(
                    af.to_bits(),
                    bf.to_bits(),
                    "vec {k} centroid[{i}] bits ({af} vs {bf})"
                );
            }
        }
    }

    #[test]
    fn empty_part_roundtrip() {
        let part = fresh_part(vec![]);
        let bytes = encode(&part);
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode empty");
        assert_eq!(decoded.format_version, FORMAT_VERSION_SHARED_SCHEMAS);
        assert_eq!(decoded.part_id, part.part_id);
        assert_eq!(decoded.superfiles.len(), 0);
    }

    #[test]
    fn single_minimal_superfile_roundtrip() {
        let part = fresh_part(vec![fresh_superfile(100)]);
        let bytes = encode(&part);
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode minimal");
        assert_eq!(decoded.superfiles.len(), 1);
        assert_superfiles_equal(&decoded.superfiles[0], &part.superfiles[0]);
    }

    #[test]
    fn multi_superfile_with_full_summaries_roundtrip() {
        let superfiles: Vec<Arc<SuperfileEntry>> = (0..5).map(|_| make_rich_superfile()).collect();
        let part = fresh_part(superfiles);
        let bytes = encode(&part);
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode rich");
        assert_eq!(decoded.superfiles.len(), 5);
        for (a, b) in decoded.superfiles.iter().zip(part.superfiles.iter()) {
            assert_superfiles_equal(a, b);
        }
    }

    #[test]
    fn content_hash_covers_all_bytes() {
        let part = fresh_part(vec![make_rich_superfile()]);
        let bytes = encode(&part);
        let hash = ContentHash::of(&bytes);

        let mut tampered = bytes.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xff;
        let tampered_hash = ContentHash::of(&tampered);
        assert_ne!(
            hash, tampered_hash,
            "blake3 must change when any byte changes"
        );
    }

    #[test]
    fn same_logical_content_produces_same_bytes_and_hash() {
        // Same superfiles + same part_id ⇒ bit-identical Avro
        // output, bit-identical zstd output, same blake3 —
        // the property cross-version part-reuse rides on.
        let superfiles = vec![make_rich_superfile(), make_rich_superfile()];
        let part_a = ManifestPart {
            format_version: FORMAT_VERSION.into(),
            part_id: PartId(Uuid::nil()),
            superfiles: superfiles.clone(),
        };
        let part_b = ManifestPart {
            format_version: FORMAT_VERSION.into(),
            part_id: PartId(Uuid::nil()),
            superfiles,
        };

        let bytes_a = encode(&part_a);
        let bytes_b = encode(&part_b);
        assert_eq!(bytes_a, bytes_b, "same logical content → same bytes");
        assert_eq!(
            ContentHash::of(&bytes_a),
            ContentHash::of(&bytes_b),
            "same logical content → same content_hash"
        );
    }

    #[test]
    fn partition_hint_some_and_none_both_roundtrip() {
        let id = Uuid::new_v4();
        let seg_with = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: vec![0xab, 0xcd],
            partition_hint: Some(0xdead_beef),
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        });
        let id2 = Uuid::new_v4();
        let seg_without = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id2,
            uri: SuperfileUri(id2),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        });
        let part = fresh_part(vec![seg_with.clone(), seg_without.clone()]);
        let bytes = encode(&part);
        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode mixed-hint");
        assert_eq!(decoded.superfiles.len(), 2);
        assert_eq!(decoded.superfiles[0].partition_hint, Some(0xdead_beef));
        assert_eq!(decoded.superfiles[0].partition_key, vec![0xab, 0xcd]);
        assert_eq!(decoded.superfiles[1].partition_hint, None);
        assert_eq!(decoded.superfiles[1].partition_key, Vec::<u8>::new());
    }

    #[test]
    fn incompatible_major_version_rejected() {
        let part = fresh_part(vec![fresh_superfile(1)]);
        // The encoder always stamps the current major, so a newer part is
        // simulated by patching the stamp on the wire: the datum opens with
        // the length-prefixed `format_version` string.
        let mut bytes = encode(&part);
        assert_eq!(&bytes[1..4], FORMAT_VERSION_SHARED_SCHEMAS.as_bytes());
        bytes[1..4].copy_from_slice(b"5.0");
        let err = decode(&bytes, &LegacyNames::none()).expect_err("major 5 must reject");
        assert!(
            matches!(err, PartParseError::IncompatibleMajorVersion { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn minor_version_compatible() {
        // A newer minor of the current major decodes: patch the stamp on the
        // wire, since the encoder always writes the current minor.
        let part = fresh_part(vec![fresh_superfile(1)]);
        let mut bytes = encode(&part);
        bytes[1..4].copy_from_slice(b"4.9");
        let decoded = decode(&bytes, &LegacyNames::none()).expect("minor bump decodes");
        assert_eq!(decoded.format_version, "4.9");
        assert_eq!(decoded.superfiles.len(), 1);
    }

    #[test]
    fn zstd_corruption_surfaces_typed_error() {
        let part = fresh_part(vec![fresh_superfile(1)]);
        let mut bytes = encode(&part);
        bytes[0] ^= 0xff;
        bytes[1] ^= 0xff;
        let err = decode(&bytes, &LegacyNames::none()).expect_err("corrupt zstd must fail");
        assert!(
            matches!(err, PartParseError::Zstd(_) | PartParseError::Avro(_)),
            "expected Zstd or Avro error, got {err:?}"
        );
    }

    /// Parts written before compression was dropped are zstd-framed;
    /// `decode` must keep reading them by magic-byte sniff, and a framed
    /// part with a corrupt body must surface the typed zstd error.
    #[test]
    fn legacy_zstd_framed_part_round_trips() {
        let part = fresh_part(vec![make_rich_superfile()]);
        let raw = encode(&part);
        let legacy = stream::encode_all(raw.as_slice(), 3).expect("zstd encode");
        assert!(
            legacy.starts_with(&ZSTD_FRAME_MAGIC),
            "legacy frame must carry the zstd magic"
        );
        let decoded = decode(&legacy, &LegacyNames::none()).expect("legacy zstd part must decode");
        assert_eq!(decoded.part_id, part.part_id);
        assert_eq!(decoded.superfiles.len(), part.superfiles.len());

        let mut corrupt = legacy.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        let err =
            decode(&corrupt, &LegacyNames::none()).expect_err("corrupt legacy frame must fail");
        assert!(
            matches!(err, PartParseError::Zstd(_)),
            "expected Zstd error for corrupt legacy frame, got {err:?}"
        );
    }

    #[test]
    fn bytes_payload_is_well_formed_use_via_bytes_type() {
        // Sanity: wire shape is acceptable to bytes::Bytes
        // for the storage layer downstream.
        let part = fresh_part(vec![make_rich_superfile()]);
        let raw = encode(&part);
        let wrapped = Bytes::from(raw.clone());
        let decoded = decode(&wrapped, &LegacyNames::none()).expect("decode from Bytes");
        assert_eq!(decoded.superfiles.len(), 1);
    }

    #[test]
    fn content_hash_of_is_deterministic_and_to_hex_is_64_chars() {
        let h = ContentHash::of(b"the quick brown fox");
        let h2 = ContentHash::of(b"the quick brown fox");
        assert_eq!(h, h2, "blake3 is deterministic");
        let hex = h.to_hex();
        assert_eq!(hex.len(), BLAKE3_HEX_LEN);
        assert!(
            hex.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_uppercase()),
            "to_hex emits lowercase hex"
        );
        // Different input ⇒ different hash.
        assert_ne!(h, ContentHash::of(b"the quick brown foy"));
    }

    #[test]
    fn content_hash_debug_is_truncated_display_is_full() {
        let h = ContentHash::of(b"payload");
        let dbg = format!("{h:?}");
        let disp = format!("{h}");
        // Debug shows a `blake3:<8hex>…` prefix.
        assert!(dbg.starts_with("blake3:"), "got {dbg}");
        assert!(dbg.ends_with('…'), "got {dbg}");
        // 8 hex chars between prefix and ellipsis.
        let body = dbg.trim_start_matches("blake3:").trim_end_matches('…');
        assert_eq!(body.len(), CONTENT_HASH_DEBUG_HEX_PREFIX_LEN);
        // Display shows the full hash.
        assert_eq!(disp, format!("blake3:{}", h.to_hex()));
        assert!(disp.starts_with(&dbg[..dbg.len() - '…'.len_utf8()]));
    }

    #[test]
    fn part_id_new_v4_is_unique_and_display_matches_uuid() {
        let a = PartId::new_v4();
        let b = PartId::new_v4();
        assert_ne!(a, b);
        // Display delegates to the inner UUID.
        assert_eq!(format!("{a}"), a.0.to_string());
    }

    #[test]
    fn subsection_offsets_present_roundtrip_through_part() {
        // Drive encode/decode of a SuperfileEntry carrying fully-
        // populated subsection_offsets (version 3 / open_blob path).
        let id = Uuid::new_v4();
        let off = SubsectionOffsets {
            total_size: 9_000,
            vec: Some((100, 200)),
            fts: Some((400, 500)),
            vec_open_ranges: vec![(100, 64), (1000, 128)],
            fts_open_ranges: vec![(400, 32)],
            open_blob: vec![(50, vec![1, 2, 3, 4]), (9000, vec![9, 9])],
        };
        let seg = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 3,
            id_min: -5,
            id_max: 7,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: Some(off.clone()),
        });
        let part = fresh_part(vec![seg]);
        let decoded = decode(&encode(&part), &LegacyNames::none()).expect("decode");
        let got = decoded.superfiles[0]
            .subsection_offsets
            .as_ref()
            .expect("offsets present");
        assert_eq!(*got, off);
        // Signed id range survives big-endian fixed encoding.
        assert_eq!(decoded.superfiles[0].id_min, -5);
        assert_eq!(decoded.superfiles[0].id_max, 7);
    }

    #[test]
    fn vector_layout_cell_posting_roundtrip_through_part() {
        let id = Uuid::new_v4();
        let seg = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::CellPosting,
            subsection_offsets: None,
        });
        let part = fresh_part(vec![seg]);
        let decoded = decode(&encode(&part), &LegacyNames::none()).expect("decode");
        assert_eq!(
            decoded.superfiles[0].vector_layout,
            VectorLayout::CellPosting
        );
    }

    #[test]
    fn subsection_offsets_absent_subsections_roundtrip() {
        // vec / fts None, empty range lists, empty open_blob — hits
        // the SUBSECTION_FLAG_ABSENT branches and empty-list decode.
        let id = Uuid::new_v4();
        let off = SubsectionOffsets {
            total_size: 1,
            vec: None,
            fts: None,
            vec_open_ranges: vec![],
            fts_open_ranges: vec![],
            open_blob: vec![],
        };
        let seg = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 0,
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: Some(off.clone()),
        });
        let part = fresh_part(vec![seg]);
        let decoded = decode(&encode(&part), &LegacyNames::none()).expect("decode");
        assert_eq!(
            *decoded.superfiles[0]
                .subsection_offsets
                .as_ref()
                .expect("offsets"),
            off
        );
    }

    #[test]
    fn encode_decode_subsection_offsets_helpers_directly() {
        // Exercise the free encode/decode helpers without going
        // through the whole part, covering the current-version path.
        let off = SubsectionOffsets {
            total_size: 123,
            vec: Some((1, 2)),
            fts: None,
            vec_open_ranges: vec![(1, 2), (3, 4)],
            fts_open_ranges: vec![],
            open_blob: vec![(7, vec![0xde, 0xad])],
        };
        let bytes = encode_subsection_offsets(&off);
        // First byte is the current version tag.
        assert_eq!(bytes[0], SUBSECTION_OFFSETS_VERSION_CURRENT);
        let decoded =
            decode_subsection_offsets(&bytes, &OpenBlobBudget::unlimited()).expect("decode helper");
        assert_eq!(decoded, off);
    }

    #[test]
    fn decode_subsection_offsets_rejects_unknown_version() {
        let mut bytes = encode_subsection_offsets(&SubsectionOffsets {
            total_size: 0,
            vec: None,
            fts: None,
            vec_open_ranges: vec![],
            fts_open_ranges: vec![],
            open_blob: vec![],
        });
        bytes[0] = 99; // not LEGACY (2) nor CURRENT (3)
        let err = decode_subsection_offsets(&bytes, &OpenBlobBudget::unlimited())
            .expect_err("unknown version");
        assert!(matches!(err, PartParseError::SchemaMismatch(_)));
    }

    #[test]
    fn decode_subsection_offsets_rejects_truncated_buffer() {
        let bytes = encode_subsection_offsets(&SubsectionOffsets {
            total_size: 42,
            vec: Some((1, 2)),
            fts: None,
            vec_open_ranges: vec![],
            fts_open_ranges: vec![],
            open_blob: vec![],
        });
        // Lop off the tail so a length-prefixed read runs past the end.
        let err = decode_subsection_offsets(&bytes[..3], &OpenBlobBudget::unlimited())
            .expect_err("truncated");
        assert!(matches!(err, PartParseError::SchemaMismatch(_)));
    }

    #[test]
    fn decode_subsection_offsets_rejects_trailing_bytes() {
        let mut bytes = encode_subsection_offsets(&SubsectionOffsets {
            total_size: 5,
            vec: None,
            fts: None,
            vec_open_ranges: vec![],
            fts_open_ranges: vec![],
            open_blob: vec![],
        });
        bytes.push(0xaa); // extra byte after a complete encoding
        let err =
            decode_subsection_offsets(&bytes, &OpenBlobBudget::unlimited()).expect_err("trailing");
        assert!(matches!(err, PartParseError::SchemaMismatch(_)));
    }

    #[test]
    fn legacy_version_two_offsets_decode_without_open_blob() {
        // Hand-build a version-2 blob (no open-batch blob suffix):
        // ver, total_size(u64), vec absent, fts absent, two empty
        // range lists. The decoder must accept it and default
        // open_blob to empty.
        let mut bytes = Vec::new();
        bytes.push(SUBSECTION_OFFSETS_VERSION_LEGACY);
        bytes.extend_from_slice(&777u64.to_le_bytes());
        bytes.push(SUBSECTION_FLAG_ABSENT);
        bytes.push(SUBSECTION_FLAG_ABSENT);
        bytes.extend_from_slice(&0u32.to_le_bytes()); // vec_open_ranges count
        bytes.extend_from_slice(&0u32.to_le_bytes()); // fts_open_ranges count
        let decoded =
            decode_subsection_offsets(&bytes, &OpenBlobBudget::unlimited()).expect("legacy decode");
        assert_eq!(decoded.total_size, 777);
        assert!(decoded.open_blob.is_empty());
        assert!(decoded.vec.is_none());
        assert!(decoded.fts.is_none());
    }

    #[test]
    fn check_major_accepts_one_and_rejects_other_majors() {
        assert!(check_major("1.0").is_ok());
        assert!(check_major("1.42").is_ok());
        assert!(check_major("2.0").is_ok());
        assert!(check_major("3.0").is_ok());
        assert!(check_major("4.0").is_ok());
        assert!(matches!(
            check_major("5.0"),
            Err(PartParseError::IncompatibleMajorVersion { .. })
        ));
        assert!(matches!(
            check_major("0.9"),
            Err(PartParseError::IncompatibleMajorVersion { .. })
        ));
    }

    #[test]
    fn take_optional_int_handles_raw_and_union_and_null() {
        // Raw Int (non-union) → Some.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("x".into(), AvroValue::Int(5));
        assert_eq!(take_optional_int(&mut m, "x").expect("ok"), Some(5));
        // Raw Null → None.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("x".into(), AvroValue::Null);
        assert_eq!(take_optional_int(&mut m, "x").expect("ok"), None);
        // Union(value) → Some.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert(
            "x".into(),
            AvroValue::Union(AVRO_UNION_VALUE_INDEX, Box::new(AvroValue::Int(9))),
        );
        assert_eq!(take_optional_int(&mut m, "x").expect("ok"), Some(9));
        // Union(null) → None.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert(
            "x".into(),
            AvroValue::Union(AVRO_UNION_NULL_INDEX, Box::new(AvroValue::Null)),
        );
        assert_eq!(take_optional_int(&mut m, "x").expect("ok"), None);
        // Wrong type → error.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("x".into(), AvroValue::String("nope".into()));
        assert!(matches!(
            take_optional_int(&mut m, "x"),
            Err(PartParseError::WrongFieldType(_))
        ));
        // Missing key → error.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        assert!(matches!(
            take_optional_int(&mut m, "x"),
            Err(PartParseError::MissingField(_))
        ));
    }

    #[test]
    fn take_optional_bytes_missing_key_defaults_to_none() {
        // Missing key is backward-compatible None (not an error).
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        assert_eq!(take_optional_bytes(&mut m, "x").expect("ok"), None);
        // Raw bytes → Some.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("x".into(), AvroValue::Bytes(vec![1, 2, 3]));
        assert_eq!(
            take_optional_bytes(&mut m, "x").expect("ok"),
            Some(vec![1, 2, 3])
        );
        // Wrong inner type → error.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("x".into(), AvroValue::Int(1));
        assert!(matches!(
            take_optional_bytes(&mut m, "x"),
            Err(PartParseError::WrongFieldType(_))
        ));
    }

    #[test]
    fn take_helpers_surface_typed_errors_on_wrong_or_missing_fields() {
        // take_string: wrong type + missing.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("s".into(), AvroValue::Long(1));
        assert!(matches!(
            take_string(&mut m, "s"),
            Err(PartParseError::WrongFieldType(_))
        ));
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        assert!(matches!(
            take_string(&mut m, "s"),
            Err(PartParseError::MissingField(_))
        ));
        // take_long: wrong type.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("n".into(), AvroValue::String("x".into()));
        assert!(matches!(
            take_long(&mut m, "n"),
            Err(PartParseError::WrongFieldType(_))
        ));
        // take_bytes: wrong type.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("b".into(), AvroValue::Long(1));
        assert!(matches!(
            take_bytes(&mut m, "b"),
            Err(PartParseError::WrongFieldType(_))
        ));
        // take_i128_be: wrong type + wrong fixed width.
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("id".into(), AvroValue::Long(1));
        assert!(matches!(
            take_i128_be(&mut m, "id"),
            Err(PartParseError::WrongFieldType(_))
        ));
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert("id".into(), AvroValue::Fixed(8, vec![0u8; 8]));
        assert!(matches!(
            take_i128_be(&mut m, "id"),
            Err(PartParseError::WrongFieldType(_))
        ));
    }

    #[test]
    fn decode_superfile_rejects_non_record_value() {
        // A non-record Avro value where a SuperfileEntry record is
        // expected → SchemaMismatch.
        let err = decode_superfile(AvroValue::Long(7), &OpenBlobBudget::unlimited(), None, None)
            .expect_err("non-record");
        assert!(
            matches!(err, PartParseError::SchemaMismatch(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn decode_superfile_rejects_malformed_superfile_id_uuid() {
        // A record whose superfile_id isn't a valid UUID → BadSuperfileId
        // from the first Uuid::parse_str in decode_superfile.
        let rec = AvroValue::Record(vec![(
            "superfile_id".into(),
            AvroValue::String("not-a-uuid".into()),
        )]);
        let err =
            decode_superfile(rec, &OpenBlobBudget::unlimited(), None, None).expect_err("bad uuid");
        assert!(
            matches!(err, PartParseError::BadSuperfileId(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn decode_open_blob_rejects_truncated_entry() {
        // A version-3 blob whose open_blob entry claims a length longer
        // than the remaining bytes → SchemaMismatch (truncated) from the
        // final `take` inside decode_open_blob.
        let mut bytes = encode_subsection_offsets(&SubsectionOffsets {
            total_size: 1,
            vec: None,
            fts: None,
            vec_open_ranges: vec![],
            fts_open_ranges: vec![],
            open_blob: vec![(10, vec![0xAA, 0xBB, 0xCC])],
        });
        // Drop the trailing payload bytes so the declared length runs
        // past the end of the buffer.
        bytes.truncate(bytes.len() - 2);
        let err = decode_subsection_offsets(&bytes, &OpenBlobBudget::unlimited())
            .expect_err("truncated open_blob");
        assert!(
            matches!(err, PartParseError::SchemaMismatch(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn take_i128_be_roundtrips_a_full_width_value() {
        // 16-byte big-endian fixed → i128, including a negative.
        let v: i128 = -123_456_789_012_345;
        let mut m: HashMap<String, AvroValue> = HashMap::new();
        m.insert(
            "id".into(),
            AvroValue::Fixed(ID_COLUMN_FIXED_BYTES, v.to_be_bytes().to_vec()),
        );
        assert_eq!(take_i128_be(&mut m, "id").expect("ok"), v);
    }

    #[test]
    fn part_parse_error_display_covers_each_arm() {
        // Each `#[error(...)]` arm's `Display` formatting.
        let zstd = PartParseError::Zstd("frame corrupt".into());
        assert!(format!("{zstd}").contains("zstd decompress failed"));

        let avro = PartParseError::Avro("bad datum".into());
        assert!(format!("{avro}").contains("avro decode failed"));

        let mismatch = PartParseError::SchemaMismatch("top-level not a record".into());
        assert!(format!("{mismatch}").contains("schema mismatch"));

        let bad_id = PartParseError::BadSuperfileId("not-a-uuid".into());
        assert!(format!("{bad_id}").contains("malformed superfile_id uuid"));

        let incompat = PartParseError::IncompatibleMajorVersion {
            got: "2.0".into(),
            supported: FORMAT_VERSION.into(),
        };
        let s = format!("{incompat}");
        assert!(s.contains("incompatible major version") && s.contains("2.0"));

        let missing = PartParseError::MissingField("superfiles");
        assert!(format!("{missing}").contains("missing field: superfiles"));

        let wrong = PartParseError::WrongFieldType("n_docs");
        assert!(format!("{wrong}").contains("wrong avro field type for n_docs"));

        // Debug is derived; just ensure it renders without panicking.
        assert!(!format!("{wrong:?}").is_empty());
    }

    #[test]
    fn summary_decode_error_converts_via_from() {
        // The `#[from] DecodeError` arm: a `DecodeError` lifts into
        // `PartParseError::SummaryDecode` through `?`/`From`.
        let de = DecodeError::Truncated {
            needed: 8,
            had: 2,
            what: "scalar stats",
        };
        let lifted: PartParseError = de.into();
        assert!(
            matches!(lifted, PartParseError::SummaryDecode(_)),
            "expected SummaryDecode, got {lifted:?}"
        );
        assert!(format!("{lifted}").contains("per-summary decode failed"));
    }

    /// A part holding a source-named superfile round-trips the stem and is
    /// stamped `FORMAT_VERSION_NAMED` on the wire whatever the caller set,
    /// so a reader from before stems refuses it instead of mis-deriving the
    /// key; a part with no stems keeps the version the caller set, so a
    /// table that never names a source is readable by every older binary.
    /// Every part this engine writes is stamped with the shared-schema
    /// format, whatever the caller set and whether or not any superfile is
    /// named, and a stem round-trips when present.
    #[test]
    fn every_part_is_written_at_the_current_format_and_stems_round_trip() {
        let mut named = (*fresh_superfile(3)).clone();
        named.stem = Some("customers".into());
        let named_key = named.storage_path();
        let part = fresh_part(vec![Arc::new(named), fresh_superfile(2)]);
        assert_eq!(
            part.format_version, FORMAT_VERSION,
            "the caller stamped the oldest version"
        );

        let decoded = decode(&encode(&part), &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.format_version, FORMAT_VERSION_SHARED_SCHEMAS);
        assert_eq!(decoded.superfiles[0].stem.as_deref(), Some("customers"));
        assert_eq!(decoded.superfiles[0].storage_path(), named_key);
        assert_eq!(decoded.superfiles[1].stem, None);

        let unnamed = fresh_part(vec![fresh_superfile(3)]);
        let decoded = decode(&encode(&unnamed), &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.format_version, FORMAT_VERSION_SHARED_SCHEMAS);

        let bytes = encode(&unnamed);
        let mut cursor = Cursor::new(bytes.as_slice());
        from_avro_datum(schema_shared(), &mut cursor, None).expect("current reader parses");
        assert_eq!(
            peek_format_version(&bytes).expect("stamp"),
            FORMAT_VERSION_SHARED_SCHEMAS
        );
    }

    /// Summary keys and the physical schema survive the wire: the keys are
    /// field ids on disk and come back as the same ids, with no name
    /// resolution involved for a part written at the current format.
    #[test]
    fn id_keyed_summaries_and_the_physical_schema_round_trip() {
        use crate::supertable::schema::{FieldId, PhysicalSchema, TableSchema};
        let mut entry = (*fresh_superfile(7)).clone();
        let user = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("score", DataType::Int64, true),
        ]);
        let ts = TableSchema::from_user_schema(&user);
        let stored = ts.stamp_field_ids(
            &Schema::new(vec![
                Field::new("_id", DataType::Decimal128(38, 0), false),
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("score", DataType::Int64, true),
            ]),
            "_id",
        );
        entry.physical_schema = Some(Arc::new(PhysicalSchema::of_stored_schema(&stored)));
        entry.scalar_stats = make_scalar_stats().into();
        let keys: Vec<FieldId> = entry.scalar_stats.keys();
        assert!(!keys.is_empty(), "the fixture entry carries scalar stats");

        let part = fresh_part(vec![Arc::new(entry.clone())]);
        // A resolver that knows nothing: an id-keyed part never consults it.
        let decoded = decode(&encode(&part), &LegacyNames::none()).expect("decode");
        let back = &decoded.superfiles[0];
        let mut back_keys: Vec<FieldId> = back.scalar_stats.keys();
        let mut want = keys.clone();
        back_keys.sort();
        want.sort();
        assert_eq!(back_keys, want);
        assert_eq!(back.fts_summary.len(), entry.fts_summary.len());
        assert_eq!(back.vector_summary.len(), entry.vector_summary.len());
        let ps = back
            .physical_schema
            .as_ref()
            .expect("physical schema carried");
        assert_eq!(ps.columns().len(), 3);
        assert_eq!(ps.columns()[0].id, Some(FieldId::ID_COLUMN));
        assert_eq!(ps.columns()[1].name, "title");
        assert_eq!(ps.columns()[1].id, Some(FieldId(1)));
        assert_eq!(ps.columns()[2].id, Some(FieldId(2)));
    }

    /// The current format writes each distinct physical schema once: entries
    /// whose schemas agree, even in separate copies, decode sharing one; an
    /// entry with another schema keeps its own; one with none stays without.
    /// Each entry's constant columns come back as they went, every kind
    /// (a flag false throughout, a column null throughout, a string with
    /// one value) with its value and type. A part at the format before,
    /// which carries a schema per entry and no constant columns, still
    /// reads back with its schemas shared.
    #[test]
    fn schemas_are_written_once_and_constant_columns_round_trip() {
        const ROWS: u64 = 7;
        let stored_schema = |columns: Vec<Field>| {
            let ts = TableSchema::from_user_schema(&Schema::new(columns.clone()));
            let mut stored = vec![Field::new("_id", DataType::Decimal128(38, 0), false)];
            stored.extend(columns);
            PhysicalSchema::of_stored_schema(&ts.stamp_field_ids(&Schema::new(stored), "_id"))
        };
        let wide = || {
            stored_schema(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("flag", DataType::Boolean, true),
            ])
        };
        let narrow = stored_schema(vec![Field::new("title", DataType::LargeUtf8, false)]);
        let (flag, empty, region, n) = (FieldId(2), FieldId(3), FieldId(4), FieldId(5));
        let stats = |column: ArrayRef| ScalarStatsAgg::from_column(&column).expect("stats");
        let rows = ROWS as usize;
        let constant = ConstantColumns::of_stats(
            &HashMap::from([
                (flag, stats(Arc::new(BooleanArray::from(vec![false; rows])))),
                (
                    empty,
                    stats(Arc::new(Int64Array::from(vec![None::<i64>; rows]))),
                ),
                (region, stats(Arc::new(StringArray::from(vec!["eu"; rows])))),
                (
                    n,
                    stats(Arc::new(Int64Array::from_iter_values(0..ROWS as i64))),
                ),
            ]),
            ROWS,
        );
        assert!(constant.as_ref().is_some_and(|constant| {
            constant.contains(flag)
                && constant.contains(empty)
                && constant.contains(region)
                && !constant.contains(n)
        }));
        let entry = |schema: Option<PhysicalSchema>, constant_columns| {
            Arc::new(SuperfileEntry {
                physical_schema: schema.map(Arc::new),
                constant_columns,
                ..(*fresh_superfile(ROWS)).clone()
            })
        };
        let part = fresh_part(vec![
            entry(Some(wide()), constant.clone()),
            entry(Some(wide()), None),
            entry(Some(narrow), None),
            entry(None, None),
        ]);

        let bytes = encode(&part);
        let mut cursor = Cursor::new(bytes.as_slice());
        let AvroValue::Record(fields) =
            from_avro_datum(schema_shared(), &mut cursor, None).expect("parse")
        else {
            panic!("a part is a record");
        };
        let written = fields
            .iter()
            .find_map(|(name, value)| match value {
                AvroValue::Array(schemas) if name == "physical_schemas" => Some(schemas.len()),
                _ => None,
            })
            .expect("the schema table");
        assert_eq!(written, 2, "the two wide entries share one written schema");

        let decoded = decode(&bytes, &LegacyNames::none()).expect("decode");
        let schema = |i: usize| decoded.superfiles[i].physical_schema.as_ref();
        let (first, second) = (schema(0).expect("wide"), schema(1).expect("wide"));
        assert!(Arc::ptr_eq(first, second), "equal schemas decode shared");
        assert_eq!(**first, wide());
        let third = schema(2).expect("narrow");
        assert!(!Arc::ptr_eq(first, third));
        assert_eq!(third.columns().len(), 2);
        assert!(schema(3).is_none());
        assert_eq!(decoded.superfiles[0].constant_columns, constant);
        assert!(
            decoded.superfiles[1..]
                .iter()
                .all(|e| e.constant_columns.is_none())
        );

        let older = encode_at(&part, SummaryWireMode::Full, WireFormat::Ids);
        let decoded = decode(&older, &LegacyNames::none()).expect("decode the older format");
        assert_eq!(decoded.format_version, FORMAT_VERSION_IDS);
        let (first, second) = (
            decoded.superfiles[0]
                .physical_schema
                .as_ref()
                .expect("wide"),
            decoded.superfiles[1]
                .physical_schema
                .as_ref()
                .expect("wide"),
        );
        assert!(Arc::ptr_eq(first, second), "shared after decode");
        assert!(
            decoded
                .superfiles
                .iter()
                .all(|e| e.constant_columns.is_none())
        );
    }

    /// A part written before field ids keys its summaries by column name.
    /// This one is a committed fixture, not re-encoded bytes: it was written
    /// by an older engine over a table with one `title` column, and its
    /// names resolve to the ids that table would mint today.
    #[test]
    fn a_committed_pre_id_part_decodes_through_legacy_names() {
        use crate::supertable::schema::{FieldId, TableSchema};
        let dir = crate::test_helpers::old_format_fts_fixture().join("manifest-parts");
        let mut paths: Vec<_> = std::fs::read_dir(&dir)
            .expect("fixture parts dir")
            .map(|e| e.expect("entry").path())
            .collect();
        paths.sort();
        assert!(!paths.is_empty(), "the fixture carries manifest parts");
        let ts = Arc::new(TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
        ])));
        let legacy = LegacyNames::new(Arc::clone(&ts), "_id");
        for path in paths {
            let bytes = std::fs::read(&path).expect("read part");
            let part = decode(&bytes, &legacy).expect("old part decodes");
            assert!(
                part.format_version != FORMAT_VERSION_IDS
                    && part.format_version != FORMAT_VERSION_SHARED_SCHEMAS,
                "the fixture predates ids"
            );
            for sf in &part.superfiles {
                assert!(
                    sf.physical_schema.is_none(),
                    "written before the field existed"
                );
                assert!(
                    sf.fts_summary.contains_key(&FieldId(1)),
                    "the title FTS summary resolves to title's id"
                );
                assert!(
                    sf.scalar_stats.contains_key(&FieldId::ID_COLUMN),
                    "the id column's stats resolve to the reserved id"
                );
            }
            // Without names to resolve, the same bytes carry no keys at all.
            let dropped = decode(&bytes, &LegacyNames::none()).expect("decodes");
            assert!(
                dropped
                    .superfiles
                    .iter()
                    .all(|sf| sf.fts_summary.is_empty())
            );
        }
    }
    #[test]
    fn decode_refuses_a_stem_the_writer_could_not_have_written() {
        for hostile in [
            "../../etc",         // climbs out of the data prefix
            "other/tenant",      // a different key namespace
            "Customers",         // not lowercased
            "customers.parquet", // separators not folded
            "customers-",        // trailing separator
            " customers",        // untrimmed
        ] {
            let mut named = (*fresh_superfile(3)).clone();
            named.stem = Some(hostile.into());
            let part = fresh_part(vec![Arc::new(named)]);
            let err =
                decode(&encode(&part), &LegacyNames::none()).expect_err("must refuse: {hostile}");
            assert!(
                matches!(err, PartParseError::UnnormalizedStem(ref s) if s == hostile),
                "wrong error for {hostile}: {err:?}"
            );
        }

        // And the writer's own output still decodes: `superfile_stem` is
        // idempotent, so "normalizes to itself" admits exactly what it wrote.
        for ok in ["customers", "shard_00", "x_2024_q1_final", "seg", "a"] {
            let mut named = (*fresh_superfile(3)).clone();
            named.stem = Some(ok.into());
            let part = fresh_part(vec![Arc::new(named)]);
            let decoded = decode(&encode(&part), &LegacyNames::none())
                .unwrap_or_else(|e| panic!("{ok} must decode: {e:?}"));
            assert_eq!(decoded.superfiles[0].stem.as_deref(), Some(ok));
        }
    }

    /// Every supported major decodes; anything newer is refused as
    /// incompatible, with the message naming the newest version this reader
    /// knows.
    #[test]
    fn check_major_accepts_the_supported_majors_and_refuses_a_newer_one() {
        for ok in ["1.0", "1.7", "2.0", "2.3", "3.0", "3.3", "4.0", "4.2"] {
            check_major(ok).unwrap_or_else(|e| panic!("{ok} must be accepted: {e:?}"));
        }
        for bad in ["5.0", "0.9", ""] {
            let err = check_major(bad).expect_err("newer or malformed major is refused");
            assert!(
                matches!(
                    &err,
                    PartParseError::IncompatibleMajorVersion { got, supported }
                        if got == bad && supported == FORMAT_VERSION_SHARED_SCHEMAS
                ),
                "{bad}: {err:?}"
            );
        }
    }

    #[test]
    fn decode_superfile_rejects_malformed_uri_uuid() {
        // A record with a valid superfile_id but a non-UUID `uri`
        // exercises the second `Uuid::parse_str` (the `uri` arm) in
        // `decode_superfile`.
        let rec = AvroValue::Record(vec![
            (
                "superfile_id".into(),
                AvroValue::String(Uuid::new_v4().to_string()),
            ),
            ("uri".into(), AvroValue::String("not-a-uuid".into())),
        ]);
        let err = decode_superfile(rec, &OpenBlobBudget::unlimited(), None, None)
            .expect_err("bad uri uuid");
        assert!(
            matches!(err, PartParseError::BadSuperfileId(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn decode_rejects_malformed_part_id_uuid() {
        // Build a valid empty part, then re-encode with a part_id that
        // isn't a UUID by going through the Avro layer directly so the
        // `Uuid::parse_str(part_id)` arm in `decode` surfaces
        // `BadSuperfileId`.
        let record = AvroValue::Record(vec![
            (
                "format_version".into(),
                AvroValue::String(FORMAT_VERSION.into()),
            ),
            ("part_id".into(), AvroValue::String("not-a-uuid".into())),
            ("superfiles".into(), AvroValue::Array(vec![])),
        ]);
        let avro_bytes = to_avro_datum(schema(), record).expect("avro encode");
        let bytes = stream::encode_all(avro_bytes.as_slice(), 3).expect("zstd");
        let err = decode(&bytes, &LegacyNames::none()).expect_err("bad part_id");
        assert!(
            matches!(err, PartParseError::BadSuperfileId(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn decode_range_list_rejects_truncated_count_prefix() {
        // A version-3 blob truncated mid vec_open_ranges count prefix
        // surfaces SchemaMismatch from `decode_range_list`'s `take`.
        let bytes = encode_subsection_offsets(&SubsectionOffsets {
            total_size: 1,
            vec: None,
            fts: None,
            vec_open_ranges: vec![(1, 2)],
            fts_open_ranges: vec![],
            open_blob: vec![],
        });
        // Header is: ver(1) + total(8) + vec flag(1) + fts flag(1) = 11
        // bytes, then the vec_open_ranges u32 count. Cut into the count.
        let err = decode_subsection_offsets(&bytes[..12], &OpenBlobBudget::unlimited())
            .expect_err("truncated range count");
        assert!(
            matches!(err, PartParseError::SchemaMismatch(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn content_hash_of_matches_to_hex_for_known_input() {
        // Confirm `ContentHash::of` returns the same 32-byte digest the
        // hex form reflects, and equality holds across constructions.
        let h = ContentHash::of(b"abc");
        // Reconstruct from the raw bytes and compare.
        let same = ContentHash(h.0);
        assert_eq!(h, same);
        // BLAKE3's published digest of "abc": pins nibble order and case.
        assert_eq!(
            h.to_hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
    }

    // -----------------------------------------------------------------
    // Cold-open decode cost attribution (scratch diagnostic, run
    // manually with `--ignored --nocapture` in release). Builds one
    // manifest part at the measured 10M-doc shape (7 superfile entries,
    // each carrying ~4000 cells × 1 cluster × dim 1024 fp32) and times
    // each stage of the decode pipeline separately so the cold-open
    // CPU bill can be attributed: zstd frame, Avro value walk, and the
    // per-summary binary decode.
    // -----------------------------------------------------------------

    /// Entries per synthetic part (measured: 128 superfiles / 18 parts).
    const TIMING_ENTRIES_PER_PART: usize = 7;
    /// Populated cells per superfile summary at 10M docs / 4096-cell grid.
    const TIMING_CELLS_PER_SF: usize = 4000;
    /// Vector dim of the measured corpus.
    const TIMING_DIM: usize = 1024;
    /// Parts in the measured 10M user manifest (18 GET at open).
    const TIMING_PARTS_PER_MANIFEST: usize = 18;

    fn timing_superfile() -> Arc<SuperfileEntry> {
        use crate::supertable::manifest::{CellVectorSummary, ClusterCentroids};
        let id = Uuid::new_v4();
        let cells: Vec<CellVectorSummary> = (0..TIMING_CELLS_PER_SF)
            .map(|cell| {
                let centroids: Vec<f32> = (0..TIMING_DIM)
                    .map(|d| (cell * 31 + d) as f32 * 1e-3)
                    .collect();
                CellVectorSummary {
                    cell_id: Some(cell as u32),
                    clusters: ClusterCentroids::from_fp32(
                        1,
                        TIMING_DIM as u32,
                        &centroids,
                        vec![19],
                    ),
                }
            })
            .collect();
        let mut vec_summary = HashMap::new();
        vec_summary.insert(
            fid("emb"),
            VectorSummary {
                centroid: vec![0.5; TIMING_DIM],
                cells,
            },
        );
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 78_000,
            id_min: 0,
            id_max: 77_999,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: vec_summary,
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    #[test]
    #[ignore = "manual diagnostic: attributes cold-open manifest decode cost by stage"]
    fn timing_manifest_part_decode_stages() {
        use std::time::Instant;

        use crate::supertable::manifest::encoding::decode_vector_summary_map;

        let entries: Vec<Arc<SuperfileEntry>> = (0..TIMING_ENTRIES_PER_PART)
            .map(|_| timing_superfile())
            .collect();
        let summary_bytes_one =
            encode_vector_summary_map(&entries[0].vector_summary, SummaryWireMode::Full);
        let part = fresh_part(entries);

        let t = Instant::now();
        let encoded = encode(&part);
        let t_encode = t.elapsed();

        let t = Instant::now();
        let mut cursor = Cursor::new(encoded.as_slice());
        let value = from_avro_datum(schema(), &mut cursor, None).expect("avro");
        let t_avro = t.elapsed();
        drop(value);

        let t = Instant::now();
        let mut summaries = 0usize;
        for _ in 0..TIMING_ENTRIES_PER_PART {
            summaries += decode_vector_summary_map(&summary_bytes_one, None)
                .expect("summary")
                .len();
        }
        let t_summary = t.elapsed();

        let t = Instant::now();
        let decoded = decode(&encoded, &LegacyNames::none()).expect("full decode");
        let t_full = t.elapsed();

        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[part-timing] shape: {} entries × {} cells × dim {} — raw part {:.3} GiB",
            TIMING_ENTRIES_PER_PART,
            TIMING_CELLS_PER_SF,
            TIMING_DIM,
            gib(encoded.len()),
        );
        eprintln!(
            "[part-timing] encode {:?} | avro-walk {:?} | summary-decode {:?} ({} summaries) | full decode {:?}",
            t_encode, t_avro, t_summary, summaries, t_full,
        );
        eprintln!(
            "[part-timing] manifest-scale (×{} parts): avro {:.1?} | summary {:.1?} | full {:.1?}",
            TIMING_PARTS_PER_MANIFEST,
            t_avro * TIMING_PARTS_PER_MANIFEST as u32,
            t_summary * TIMING_PARTS_PER_MANIFEST as u32,
            t_full * TIMING_PARTS_PER_MANIFEST as u32,
        );
        assert_eq!(decoded.superfiles.len(), TIMING_ENTRIES_PER_PART);
    }
}
