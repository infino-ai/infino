// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Stable column identity for a supertable.
//!
//! Every user column carries a [`FieldId`] minted once from a monotonic
//! counter and never reused. Names are labels: a column keeps its id across
//! a rename, and a dropped column's id is tombstoned rather than recycled,
//! so an id in any persisted artifact always names exactly one column. The
//! id rides as Arrow field metadata under [`FIELD_ID_META_KEY`], which
//! parquet-rs writes as the Parquet `field_id` and reads back, so every
//! stored column is self-describing.
//!
//! The supertable-injected id column is the row identity, not a user
//! column, and carries no field id.
//!
//! [`TableSchema`] is also the schema *document*: the index a column
//! carries, the type it is converting from, the caps, and the counters
//! travel with the fields, and [`TableSchema::to_json`] /
//! [`TableSchema::from_json`] are its one spelling, written into the
//! manifest list and returned to a caller that asks for the schema.

pub mod cast;
pub mod change;
pub mod error;
#[cfg(test)]
mod generations;
pub mod map;
pub mod resolve;
pub mod types;

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::{Arc, OnceLock},
};

use arrow_schema::{DataType, Field, Schema};
use serde_json::{Map, Value};
use types::{data_type_from_keys, type_keys};

use crate::{
    catalog::DEFAULT_ROT_SEED,
    superfile::{
        builder::FtsConfig,
        format::fts::REPAIR_RELEASE,
        fts::{
            analysis::{
                Analyzer, REMOVED_ANALYZER, Stemmer, Stopwords, chain_tokenizer, check_chain,
            },
            bm25::Bm25Params,
            tokenize::Tokenizer,
        },
        vector::{builder::VectorConfig, distance::Metric, rerank_codec::RerankCodec},
    },
    supertable::query::exec::common::output_schema_with_score,
    utils::terms::{KEY_SEPARATOR, make_key},
};

/// How many fields a table may hold before an append or schema write
/// that would add one is refused.
pub const DEFAULT_MAX_FIELDS: u32 = 10_000;

/// How deep a document may nest before it is refused.
pub const DEFAULT_MAX_DEPTH: u32 = 20;

/// The most columns a table may be allowed to hold. A cap is what bounds
/// the per-column cost of a commit — Parquet statistics, a manifest entry,
/// an index region each — so the owner may raise their table's cap only up
/// to here.
pub const MAX_MAX_FIELDS: u32 = 100_000;

/// The deepest nesting a table may be allowed to admit, bounding the
/// mapper's recursion over a document.
pub const MAX_MAX_DEPTH: u32 = 100;

/// Arrow field-metadata key under which a batch names the index a column
/// it adds should carry, as the schema document spells an index. Read when
/// the column joins the schema; ignored for a column the table has.
pub const INDEX_META_KEY: &str = "infino:index";

/// Arrow field-metadata key under which a batch says what a column it
/// carries is: the thing the column holds, in the writer's own terms (a
/// loader promoting a document's fields to columns says which field). Two
/// writers can add a column of one name for two different things in the
/// same moment - two fields whose names make the same column name - and
/// neither sees the other's column before its own commit; the identity is
/// what tells them apart. A column keeps the identity it was added with
/// (it is part of its metadata, so the schema document carries it), and a
/// batch that names the column with another identity is refused whole
/// ([`error::SchemaError::IdentityMismatch`]), so its rows never land in a
/// column holding something else. A column or a batch without one is held
/// to nothing.
pub const IDENTITY_META_KEY: &str = "infino:identity";

/// Precision of the id column's `Decimal128`: the most a `Decimal128` can
/// carry, so every 128-bit id fits without truncation, Parquet annotates
/// the column as `DECIMAL(38, 0)`, and sort order matches the `i128`.
pub(crate) const DECIMAL128_PRECISION: u8 = 38;

/// Scale of the id column's `Decimal128`: ids are integers, so with
/// precision 38 and scale 0 the column behaves as a signed 128-bit
/// integer for Arrow's comparison kernels and Parquet's statistics alike.
pub(crate) const DECIMAL128_SCALE: i8 = 0;

/// Columns from which a [`PhysicalSchema`] looks ids up through an index.
/// A scan and the index tie at about this width and the index wins above
/// it, so a narrower schema scans and holds no index.
const INDEX_FROM_COLUMNS: usize = 64;

/// Arrow field-metadata key parquet-rs maps to the Parquet `field_id`.
/// Equal to `parquet::arrow::PARQUET_FIELD_ID_META_KEY`; spelled out so
/// the schema module does not depend on the parquet crate.
pub const FIELD_ID_META_KEY: &str = "PARQUET:field_id";

/// Stable identity of one user column. Minted at `1` for a table's first
/// column and never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FieldId(pub u32);

impl FieldId {
    /// The supertable-injected id column. Not a user column and never
    /// minted, so it is the one id outside `1..=last_field_id`. It is
    /// stamped on the id column's field so every stored column carries an
    /// id and the summary codecs need no name at all.
    pub const ID_COLUMN: FieldId = FieldId(0);
    /// Reserved key under which a manifest part's aggregate carries the
    /// birth-version range of its superfiles. Not a column.
    pub const BIRTH_VERSION: FieldId = FieldId(u32::MAX);
    /// The flag index's column (`inf.flags`): derived from the boolean
    /// columns and never minted, so outside `1..=last_field_id` too. The
    /// table's term index files each flag's term under it.
    pub(crate) const FLAGS: FieldId = FieldId(u32::MAX - 1);

    /// The key the table-level term index files `term` of this column under:
    /// the id in decimal, then the same separator and term bytes as a
    /// superfile's own dictionary key, so one encoding serves both tiers and
    /// a rename changes nothing at the table level.
    pub(crate) fn term_key(self, term: &str) -> Vec<u8> {
        make_key(&self.to_string(), term)
    }

    /// The column a term key names: the decimal id before the separator.
    pub(crate) fn of_term_key(key: &[u8]) -> Option<Self> {
        let end = key.iter().position(|b| *b == KEY_SEPARATOR)?;
        let id = str::from_utf8(&key[..end]).ok()?.parse().ok()?;
        Some(Self(id))
    }
}

impl fmt::Display for FieldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The index a column carries. Part of the column's definition: the
/// analyzer chain and the vector metric are fixed when the index is
/// created, so they live with the field rather than in a parallel list.
/// `#[non_exhaustive]`: the engine intends to grow the set of index kinds,
/// and a new one must not break a caller's `match`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ColumnIndex {
    /// A full-text index over a string column. `#[non_exhaustive]`, so the
    /// index can gain a setting without breaking a caller: build one with
    /// [`ColumnIndex::fts`], and match it with `..`.
    #[non_exhaustive]
    Fts {
        /// The base tokenizer.
        analyzer: Analyzer,
        /// The stopword filter applied after tokenizing.
        stopwords: Stopwords,
        /// The stemmer applied after tokenizing.
        stemmer: Stemmer,
        /// Whether token positions are recorded (phrase queries).
        positions: bool,
        /// Whether the text is also kept in the Parquet body.
        stored: bool,
        /// The BM25 parameters the index is scored with.
        bm25: Bm25Params,
    },
    /// A vector index over a `vector` (fixed-size `f32` list) column; the
    /// dimension is the column type's.
    Vector {
        /// The distance the index is built and searched with.
        metric: Metric,
        /// Seed of the random rotation applied before quantization.
        rot_seed: u64,
        /// How candidates are re-scored after the coarse search.
        rerank_codec: RerankCodec,
    },
    /// A range index over an integer, float, date or timestamp column: each
    /// superfile keeps the column's rows in value order, so a range or
    /// equality predicate on the column reads only the rows it matches,
    /// however the values are spread across the table.
    Range,
}

impl ColumnIndex {
    /// A full-text index with `analyzer` and the defaults a new full-text
    /// column takes: no stopwords, no stemmer, no positions, the text stored,
    /// and the standard BM25 parameters. Set any other value on the fields:
    ///
    /// ```
    /// use infino::{Analyzer, ColumnIndex};
    ///
    /// let mut index = ColumnIndex::fts(Analyzer::Standard);
    /// if let ColumnIndex::Fts { positions, .. } = &mut index {
    ///     *positions = true;
    /// }
    /// ```
    pub fn fts(analyzer: Analyzer) -> Self {
        Self::Fts {
            analyzer,
            stopwords: Stopwords::None,
            stemmer: Stemmer::None,
            positions: false,
            stored: true,
            bm25: Bm25Params::STANDARD,
        }
    }
}

/// One live user column: its identity, label, physical type and index.
///
/// Handed out by [`TableSchema::fields`]. `#[non_exhaustive]`, so a column
/// can gain an attribute without breaking a caller that reads one.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FieldDef {
    /// Stable identity; never changes once minted.
    pub id: FieldId,
    /// Current label; may change through a rename.
    pub name: String,
    /// Physical type of the column's values.
    pub data_type: DataType,
    /// Whether the column admits nulls.
    pub nullable: bool,
    /// The index the column carries, if any.
    pub index: Option<ColumnIndex>,
    /// The type the column is being converted from: set while files
    /// written in that type remain, cleared when the last is rewritten.
    pub converting_from: Option<DataType>,
    /// For a text column of JSON documents: the most of its paths each
    /// superfile stores as typed columns, or `None` when it stores none.
    /// A storage option rather than an index, so it sits beside the
    /// column's index and composes with any.
    pub json_paths: Option<u32>,
    /// Arrow field metadata the column was declared with, less the keys the
    /// engine owns. A consumer that stamps a column (a server that fills it,
    /// a tool that tags it) reads its own key back from the schema this
    /// document rebuilds, so the document has to carry what it did not write.
    /// Sorted, so the document's bytes do not depend on map iteration order.
    pub metadata: BTreeMap<String, String>,
}

/// Arrow field metadata minus the keys the engine stamps for itself: the
/// field id, the index request a batch carries, and the physical-kind mark.
/// Those are modelled by the document's own keys, so carrying them here too
/// would let a stale copy contradict it.
pub(crate) fn user_metadata(field: &Field) -> BTreeMap<String, String> {
    field
        .metadata()
        .iter()
        .filter(|(k, _)| {
            k.as_str() != FIELD_ID_META_KEY
                && k.as_str() != INDEX_META_KEY
                && k.as_str() != PHYSICAL_KIND_META_KEY
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// The table's current user columns, in declared order, with the counter
/// the next column is minted from.
#[derive(Debug, Clone, PartialEq)]
pub struct TableSchema {
    fields: Vec<FieldDef>,
    /// Where each live column's name sits in `fields`.
    ///
    /// Derived from `fields` and kept beside them so a lookup by name is one
    /// hash rather than a scan. Every path that reads a document does that
    /// lookup per key per row — the depth cap, the struct check, the target
    /// type, the shadow check — so without it a wide table makes a write
    /// quadratic in its own width.
    ///
    /// Rebuilt by [`TableSchema::reindex`], which every change to `fields`
    /// ends with: a construction, an `apply`, and the single-purpose edits
    /// ([`TableSchema::with_range_indexes`], `with_conversions_cleared`).
    by_name: HashMap<String, usize>,
    /// Each live column's index in `fields`, by its id: a filter's prune asks
    /// for a column by id once per condition. Rebuilt with
    /// [`TableSchema::by_name`].
    by_id: HashMap<FieldId, usize>,
    /// What [`TableSchema::scalar_schema`], [`TableSchema::stored_schema`]
    /// and [`TableSchema::range_column_types`] build from `fields`, kept
    /// once built. Every statement asks for them, several times over (the
    /// range columns once per filter DataFusion offers for pushdown), and
    /// each build walks every field anew: on a table of a thousand columns
    /// that was a large share of planning a statement. Reset with
    /// [`TableSchema::by_name`], as all derive from `fields`.
    built: Built,
    /// Ids retired by a drop. Never reused.
    tombstoned: Vec<FieldId>,
    /// The highest id ever minted, live or tombstoned.
    last_field_id: u32,
    /// Increments on every change to this document.
    schema_id: u32,
    /// The most fields the table may hold.
    max_fields: u32,
    /// How deep a document may nest.
    max_depth: u32,
}

impl TableSchema {
    /// Rebuild [`TableSchema::by_name`] and [`TableSchema::by_id`] from
    /// `fields`, and drop what was built from the fields before.
    pub(crate) fn reindex(&mut self) {
        self.built = Built::default();
        self.by_name = self
            .fields
            .iter()
            .enumerate()
            .map(|(at, f)| (f.name.clone(), at))
            .collect();
        self.by_id = self
            .fields
            .iter()
            .enumerate()
            .map(|(at, f)| (f.id, at))
            .collect();
    }

    /// The live column called `name`, in one lookup.
    pub(crate) fn field_named(&self, name: &str) -> Option<&FieldDef> {
        self.by_name.get(name).map(|&at| &self.fields[at])
    }

    /// The live column with the id `id`, in one lookup.
    pub(crate) fn field_with_id(&self, id: FieldId) -> Option<&FieldDef> {
        self.by_id.get(&id).map(|&at| &self.fields[at])
    }

    /// The schema of a table created from `user`: ids `1..=n` in declared
    /// order, `schema_id` 1, no indexes.
    pub(crate) fn from_user_schema(user: &Schema) -> Self {
        Self::from_options(user, &[], &[])
    }

    /// The schema of a table created from `user` with the indexes `fts` and
    /// `vectors` configure: ids `1..=n` in declared order, `schema_id` 1.
    /// Every config names a field of `user`; the options constructor checks
    /// that before this is reached.
    pub(crate) fn from_options(user: &Schema, fts: &[FtsConfig], vectors: &[VectorConfig]) -> Self {
        let fields: Vec<FieldDef> = user
            .fields()
            .iter()
            .enumerate()
            .map(|(i, f)| FieldDef {
                id: FieldId(i as u32 + 1),
                name: f.name().clone(),
                data_type: f.data_type().clone(),
                nullable: f.is_nullable(),
                index: column_index(f.name(), fts, vectors),
                converting_from: None,
                json_paths: None,
                metadata: user_metadata(f),
            })
            .collect();
        let last_field_id = fields.len() as u32;
        let mut schema = Self {
            fields,
            by_name: HashMap::new(),
            by_id: HashMap::new(),
            built: Built::default(),
            tombstoned: Vec::new(),
            last_field_id,
            schema_id: 1,
            max_fields: DEFAULT_MAX_FIELDS,
            max_depth: DEFAULT_MAX_DEPTH,
        };
        schema.reindex();
        schema
    }

    /// This schema with a range index on each of `columns`. The caller has
    /// checked each is a column the index keys and that carries no other
    /// index (`IndexSpec::check_ranges`); a name the schema lacks is passed
    /// over.
    pub(crate) fn with_range_indexes(mut self, columns: &[String]) -> Self {
        for field in &mut self.fields {
            if columns.contains(&field.name) {
                field.index = Some(ColumnIndex::Range);
            }
        }
        self.reindex();
        self
    }

    /// This schema with typed JSON paths stored for each of `columns`, a
    /// column name and the most paths a superfile types. The caller has
    /// checked each is a stored text column (`IndexSpec::check_json_paths`);
    /// a name the schema lacks is passed over.
    pub(crate) fn with_json_paths(mut self, columns: &[(String, usize)]) -> Self {
        for field in &mut self.fields {
            if let Some((_, cap)) = columns.iter().find(|(name, _)| *name == field.name) {
                field.json_paths = Some(u32::try_from(*cap).unwrap_or(u32::MAX));
            }
        }
        self.reindex();
        self
    }

    /// The user schema: every live column in declared order, unstamped.
    /// What [`Supertable::schema`](crate::Supertable::schema) answers for
    /// an open table, from the document alone, so a caller that has the
    /// document from [`Connection::schema`](crate::Connection::schema)
    /// gets the Arrow view without opening the table.
    ///
    /// Built once and kept: a lookup by id asks for it on every call, and
    /// over a table of a thousand columns building it cost more than the
    /// lookup's own read.
    pub fn user_schema(&self) -> Arc<Schema> {
        Arc::clone(self.built.user.get_or_init(|| {
            Arc::new(Schema::new(
                self.fields
                    .iter()
                    .map(|f| {
                        let field = Field::new(&f.name, f.data_type.clone(), f.nullable);
                        Arc::new(if f.metadata.is_empty() {
                            field
                        } else {
                            field.with_metadata(f.metadata.clone())
                        })
                    })
                    .collect::<Vec<_>>(),
            ))
        }))
    }

    /// The id column's field, which every stored schema starts with.
    pub(crate) fn id_field(id_column: &str) -> Arc<Field> {
        Arc::new(Field::new(
            id_column,
            DataType::Decimal128(DECIMAL128_PRECISION, DECIMAL128_SCALE),
            false,
        ))
    }

    /// The id column followed by every live column, stamped with ids: the
    /// shape of a batch after the id column is attached.
    #[cfg(test)]
    pub(crate) fn effective_schema(&self, id_column: &str) -> Arc<Schema> {
        self.stored_fields(id_column, |_| true)
    }

    /// The id column followed by every live column the Parquet body may
    /// hold, stamped with ids. A vector-indexed column lives in the vector
    /// blob, never in Parquet.
    pub(crate) fn scalar_schema(&self, id_column: &str) -> Arc<Schema> {
        built_once(&self.built.scalar, id_column, || {
            self.stored_fields(id_column, |f| {
                !matches!(f.index, Some(ColumnIndex::Vector { .. }))
            })
        })
    }

    /// [`Self::scalar_schema`] without the index-only full-text columns:
    /// exactly the columns a superfile's Parquet body holds.
    pub(crate) fn stored_schema(&self, id_column: &str) -> Arc<Schema> {
        built_once(&self.built.stored, id_column, || {
            self.stored_fields(id_column, |f| match &f.index {
                Some(ColumnIndex::Vector { .. }) => false,
                Some(ColumnIndex::Fts { stored, .. }) => *stored,
                Some(ColumnIndex::Range) | None => true,
            })
        })
    }

    /// [`Self::stored_schema`] with the trailing `score` a search returns:
    /// the columns a search's projection may name. Every search by a
    /// table's handle checks its projection against it and resolves its
    /// hits through it, a lookup by id included, so it is built once.
    pub(crate) fn scored_schema(&self, id_column: &str) -> Arc<Schema> {
        built_once(&self.built.scored, id_column, || {
            output_schema_with_score(&self.stored_schema(id_column))
        })
    }

    fn stored_fields(&self, id_column: &str, keep: impl Fn(&FieldDef) -> bool) -> Arc<Schema> {
        let mut fields = vec![Self::id_field(id_column)];
        fields.extend(
            self.fields
                .iter()
                .filter(|f| keep(f))
                .map(|f| Arc::new(Field::new(&f.name, f.data_type.clone(), f.nullable))),
        );
        self.stamp_field_ids(&Schema::new(fields), id_column)
    }

    /// The full-text index configs the schema's fields carry, in declared
    /// order.
    pub(crate) fn fts_configs(&self) -> Vec<FtsConfig> {
        self.fields
            .iter()
            .filter_map(|f| match &f.index {
                Some(ColumnIndex::Fts {
                    analyzer,
                    stopwords,
                    stemmer,
                    positions,
                    stored,
                    bm25,
                }) => Some(FtsConfig {
                    column: f.name.clone(),
                    analyzer: *analyzer,
                    stopwords: *stopwords,
                    stemmer: *stemmer,
                    positions: *positions,
                    stored: *stored,
                    bm25: *bm25,
                    carried_analysis_revision: None,
                }),
                _ => None,
            })
            .collect()
    }

    /// The vector index configs the schema's fields carry, in declared
    /// order. A config built here carries no provided centroids: those are
    /// a creation-time seed, not part of the schema.
    pub(crate) fn vector_configs(&self) -> Vec<VectorConfig> {
        self.fields
            .iter()
            .filter_map(|f| match (&f.index, &f.data_type) {
                (
                    Some(ColumnIndex::Vector {
                        metric,
                        rot_seed,
                        rerank_codec,
                    }),
                    DataType::FixedSizeList(_, dim),
                ) => Some(
                    VectorConfig::new(f.name.clone(), *dim as usize, *rot_seed, *metric)
                        .with_rerank_codec(*rerank_codec),
                ),
                _ => None,
            })
            .collect()
    }

    /// The columns whose JSON paths superfiles store typed, by name, each
    /// with the most paths a superfile types, in declared order.
    pub(crate) fn json_paths_columns(&self) -> Vec<(String, usize)> {
        self.fields
            .iter()
            .filter_map(|f| f.json_paths.map(|most| (f.name.clone(), most as usize)))
            .collect()
    }

    /// The range-indexed columns, by name, in declared order.
    pub(crate) fn range_columns(&self) -> Vec<String> {
        self.fields
            .iter()
            .filter(|f| matches!(f.index, Some(ColumnIndex::Range)))
            .map(|f| f.name.clone())
            .collect()
    }

    /// Each range-indexed column's id and type, by name: what a query lowers
    /// a range predicate against. A superfile's range index holds the
    /// column under the id. Built once per schema and kept.
    pub(crate) fn range_column_types(&self) -> Arc<HashMap<String, (FieldId, DataType)>> {
        Arc::clone(self.built.range.get_or_init(|| {
            Arc::new(
                self.fields
                    .iter()
                    .filter(|f| matches!(f.index, Some(ColumnIndex::Range)))
                    .map(|f| (f.name.clone(), (f.id, f.data_type.clone())))
                    .collect(),
            )
        }))
    }

    /// Whether any column is indexed by the `keyword` analyzer. One pass over
    /// the fields that copies nothing: every statement asks it of each table
    /// it reads.
    pub(crate) fn has_keyword_column(&self) -> bool {
        self.fields.iter().any(|f| {
            matches!(
                f.index,
                Some(ColumnIndex::Fts {
                    analyzer: Analyzer::Keyword,
                    ..
                })
            )
        })
    }

    /// The analyzer of the full-text column named `column`, or `None` when
    /// the column carries no full-text index.
    pub(crate) fn fts_analyzer_for(&self, column: &str) -> Option<Analyzer> {
        match &self.field_named(column)?.index {
            Some(ColumnIndex::Fts { analyzer, .. }) => Some(*analyzer),
            _ => None,
        }
    }

    /// The analyzer chain of the full-text column named `column`, or `None`
    /// when the column carries no full-text index — the signal a search
    /// path uses to reject up front instead of failing deep in the scan.
    /// The whole chain, not the base: every caller tokenizes query-side
    /// text and must produce the forms the column was indexed under.
    pub(crate) fn fts_tokenizer_for(&self, column: &str) -> Option<Arc<dyn Tokenizer>> {
        match &self.field_named(column)?.index {
            Some(ColumnIndex::Fts {
                analyzer,
                stopwords,
                stemmer,
                ..
            }) => Some(chain_tokenizer(*analyzer, *stopwords, *stemmer)),
            _ => None,
        }
    }

    /// The most fields the table may hold.
    pub fn max_fields(&self) -> u32 {
        self.max_fields
    }

    /// How deep a document may nest.
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// The document as JSON: the fields with their ids, types and indexes,
    /// the tombstoned ids, the caps and the counters.
    pub fn to_json(&self) -> Value {
        let fields: Vec<Value> = self
            .fields
            .iter()
            .map(|f| {
                let mut keys = type_keys(&f.data_type);
                keys.insert("id".into(), Value::from(f.id.0));
                keys.insert("name".into(), Value::from(f.name.as_str()));
                keys.insert("nullable".into(), Value::from(f.nullable));
                if let Some(index) = &f.index {
                    keys.insert("index".into(), index_to_json(index));
                }
                if let Some(from) = &f.converting_from {
                    keys.insert("converting_from".into(), Value::Object(type_keys(from)));
                }
                // Written only when set, so a document without typed paths
                // reads the same to an engine that predates them.
                if let Some(cap) = f.json_paths {
                    let mut options = Map::new();
                    options.insert("cap".into(), Value::from(cap));
                    keys.insert("json_paths".into(), Value::Object(options));
                }
                if !f.metadata.is_empty() {
                    keys.insert(
                        "metadata".into(),
                        Value::Object(
                            f.metadata
                                .iter()
                                .map(|(k, v)| (k.clone(), Value::from(v.as_str())))
                                .collect(),
                        ),
                    );
                }
                Value::Object(keys)
            })
            .collect();
        let mut doc = Map::new();
        doc.insert("schema_id".into(), Value::from(self.schema_id));
        doc.insert("last_field_id".into(), Value::from(self.last_field_id));
        doc.insert("max_fields".into(), Value::from(self.max_fields));
        doc.insert("max_depth".into(), Value::from(self.max_depth));
        doc.insert("fields".into(), Value::Array(fields));
        doc.insert(
            "tombstoned".into(),
            Value::Array(self.tombstoned.iter().map(|t| Value::from(t.0)).collect()),
        );
        Value::Object(doc)
    }

    /// The document `json` spells. Structural checks only: the writer was
    /// this engine, so values are trusted as they were validated when
    /// written.
    pub fn from_json(json: &Value) -> Result<Self, String> {
        let doc = json
            .as_object()
            .ok_or_else(|| "schema document is not an object".to_string())?;
        let u32_of = |key: &str| -> Result<u32, String> {
            doc.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| format!("schema document has no {key}"))
        };
        let schema_id = u32_of("schema_id")?;
        let last_field_id = u32_of("last_field_id")?;
        let max_fields = match doc.get("max_fields") {
            None => DEFAULT_MAX_FIELDS,
            Some(_) => u32_of("max_fields")?,
        };
        let max_depth = match doc.get("max_depth") {
            None => DEFAULT_MAX_DEPTH,
            Some(_) => u32_of("max_depth")?,
        };
        let fields = doc
            .get("fields")
            .and_then(Value::as_array)
            .ok_or_else(|| "schema document has no fields".to_string())?
            .iter()
            .map(field_from_json)
            .collect::<Result<Vec<_>, _>>()?;
        let tombstoned = doc
            .get("tombstoned")
            .and_then(Value::as_array)
            .map(|ids| {
                ids.iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|id| u32::try_from(id).ok())
                            .map(FieldId)
                            .ok_or_else(|| "tombstoned id is not a u32".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let mut schema = Self {
            fields,
            by_name: HashMap::new(),
            by_id: HashMap::new(),
            built: Built::default(),
            tombstoned,
            last_field_id,
            schema_id,
            max_fields,
            max_depth,
        };
        schema.reindex();
        Ok(schema)
    }

    /// Live columns in declared order.
    pub fn fields(&self) -> &[FieldDef] {
        &self.fields
    }

    /// Ids retired by a drop.
    pub fn tombstoned(&self) -> &[FieldId] {
        &self.tombstoned
    }

    /// The highest id ever minted, live or tombstoned.
    #[cfg(test)]
    pub(crate) fn last_field_id(&self) -> u32 {
        self.last_field_id
    }

    /// Whether this document is `older` with nullable columns added after
    /// its own and nothing else changed: no column dropped, renamed,
    /// retyped, tightened or re-indexed, and no conversion started. Adding a
    /// column appends it to `fields` under a freshly minted id, so an
    /// add-only history leaves `older`'s columns as an exact prefix. A
    /// superfile written under `older` reads correctly under this document:
    /// the columns it lacks read as null.
    pub(crate) fn extends(&self, older: &TableSchema) -> bool {
        let kept = older.fields.len();
        self.fields.len() >= kept
            && self.fields[..kept] == older.fields[..]
            && self.fields[kept..].iter().all(|field| {
                field.nullable
                    && field.converting_from.is_none()
                    && field.id.0 > older.last_field_id
            })
            && self.tombstoned == older.tombstoned
            && self.max_fields == older.max_fields
            && self.max_depth == older.max_depth
    }

    /// The version of this document; increments on every change.
    pub fn schema_id(&self) -> u32 {
        self.schema_id
    }

    /// The id of the live column named `name`.
    pub fn id_of(&self, name: &str) -> Option<FieldId> {
        self.field_named(name).map(|f| f.id)
    }

    /// The current name of the live column with id `id`.
    pub fn name_of(&self, id: FieldId) -> Option<&str> {
        self.fields
            .iter()
            .find(|f| f.id == id)
            .map(|f| f.name.as_str())
    }

    /// `stored` with every field stamped with its id under
    /// `FIELD_ID_META_KEY`: a live column gets its id, the field named
    /// `id_column` gets [`FieldId::ID_COLUMN`], and a field that is neither
    /// is left as it is. Existing metadata on a field is kept.
    pub(crate) fn stamp_field_ids(&self, stored: &Schema, id_column: &str) -> Arc<Schema> {
        let fields: Vec<Arc<Field>> = stored
            .fields()
            .iter()
            .map(|f| {
                let id = if f.name() == id_column {
                    Some(FieldId::ID_COLUMN)
                } else {
                    self.id_of(f.name())
                };
                match id {
                    Some(id) => Arc::new(with_field_id(f, id)),
                    None => Arc::clone(f),
                }
            })
            .collect();
        Arc::new(Schema::new_with_metadata(fields, stored.metadata().clone()))
    }
}

/// What a [`TableSchema`] builds from its fields: the Arrow schemas, each
/// but the user schema kept with the id column it was built for, and the
/// range-indexed columns. Derived state: two schemas with the same fields
/// are equal whatever each has built.
#[derive(Debug, Clone, Default)]
struct Built {
    user: OnceLock<Arc<Schema>>,
    scalar: OnceLock<(String, Arc<Schema>)>,
    stored: OnceLock<(String, Arc<Schema>)>,
    scored: OnceLock<(String, Arc<Schema>)>,
    range: OnceLock<Arc<HashMap<String, (FieldId, DataType)>>>,
}

impl PartialEq for Built {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The schema `cell` kept for `id_column`, or `build`'s, kept when `cell`
/// holds none. A table has one id column, so the cell is filled once; a call
/// for another builds afresh rather than answer with the kept one.
fn built_once(
    cell: &OnceLock<(String, Arc<Schema>)>,
    id_column: &str,
    build: impl FnOnce() -> Arc<Schema>,
) -> Arc<Schema> {
    if let Some((kept, schema)) = cell.get() {
        return if kept == id_column {
            Arc::clone(schema)
        } else {
            build()
        };
    }
    let schema = build();
    let (kept, held) = cell.get_or_init(|| (id_column.to_owned(), Arc::clone(&schema)));
    if kept == id_column {
        Arc::clone(held)
    } else {
        schema
    }
}

/// The index `fts` or `vectors` configure for the column named `name`.
fn column_index(name: &str, fts: &[FtsConfig], vectors: &[VectorConfig]) -> Option<ColumnIndex> {
    if let Some(fc) = fts.iter().find(|fc| fc.column == name) {
        return Some(ColumnIndex::Fts {
            analyzer: fc.analyzer,
            stopwords: fc.stopwords,
            stemmer: fc.stemmer,
            positions: fc.positions,
            stored: fc.stored,
            bm25: fc.bm25,
        });
    }
    vectors
        .iter()
        .find(|vc| vc.column == name)
        .map(|vc| ColumnIndex::Vector {
            metric: vc.metric,
            rot_seed: vc.rot_seed,
            rerank_codec: vc.rerank_codec,
        })
}

pub(crate) fn index_to_json(index: &ColumnIndex) -> Value {
    let mut out = Map::new();
    match index {
        ColumnIndex::Fts {
            analyzer,
            stopwords,
            stemmer,
            positions,
            stored,
            bm25,
        } => {
            out.insert("kind".into(), Value::from("fts"));
            out.insert("analyzer".into(), Value::from(analyzer.as_str()));
            if let Some(name) = stopwords.as_str() {
                out.insert("stopwords".into(), Value::from(name));
            }
            if let Some(name) = stemmer.as_str() {
                out.insert("stemmer".into(), Value::from(name));
            }
            out.insert("positions".into(), Value::from(*positions));
            out.insert("stored".into(), Value::from(*stored));
            out.insert("k1".into(), Value::from(bm25.k1));
            out.insert("b".into(), Value::from(bm25.b));
        }
        ColumnIndex::Vector {
            metric,
            rot_seed,
            rerank_codec,
        } => {
            out.insert("kind".into(), Value::from("vector"));
            out.insert("metric".into(), Value::from(metric.name()));
            // A decimal string, not a JSON number: `rot_seed` is a u64 and
            // the default sits far above the 2^53 a JSON number carries
            // exactly, so a consumer that reads numbers as doubles (any
            // JavaScript one) would round it and hand back a different seed
            // than it was given. Round-tripping the document has to be a
            // no-op, and a rounded seed is an identity change the merge
            // rightly refuses.
            out.insert("rot_seed".into(), Value::from(rot_seed.to_string()));
            out.insert(
                "rerank_codec".into(),
                serde_json::to_value(rerank_codec).expect("codec name"),
            );
        }
        ColumnIndex::Range => {
            out.insert("kind".into(), Value::from("range"));
        }
    }
    Value::Object(out)
}

pub(crate) fn index_from_json(json: &Value) -> Result<ColumnIndex, String> {
    let obj = json
        .as_object()
        .ok_or_else(|| "index is not an object".to_string())?;
    let str_of = |key: &str| -> Result<&str, String> {
        obj.get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("index has no {key}"))
    };
    // Keys a document may leave out take the defaults a freshly declared
    // index has, so a hand-written patch can say just
    // `{"kind": "fts"}`.
    let bool_or = |key: &str, default: bool| -> Result<bool, String> {
        match obj.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("index {key} is not a boolean")),
        }
    };
    let f32_or = |key: &str, default: f32| -> Result<f32, String> {
        match obj.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_f64()
                .map(|v| v as f32)
                .ok_or_else(|| format!("index {key} is not a number")),
        }
    };
    match str_of("kind")? {
        "fts" => {
            let defaults = FtsConfig::new("");
            // Only a known analyzer can be rebuilt. Any other name is
            // refused, so no index is queried with terms split another way.
            let analyzer = match obj.get("analyzer").and_then(Value::as_str) {
                None => defaults.analyzer,
                Some(name) => Analyzer::from_name(name).ok_or_else(|| {
                    if name == REMOVED_ANALYZER {
                        format!(
                            "index uses the removed analyzer '{name}'; copy the table's rows \
                             out with infino {REPAIR_RELEASE} before upgrading, then re-create \
                             it under \"standard\""
                        )
                    } else {
                        // A name no release ever shipped: a newer engine
                        // wrote this document.
                        format!(
                            "index uses the analyzer '{name}', which this version of infino \
                             does not know; open the table with the newer version that wrote it"
                        )
                    }
                })?,
            };
            let stopwords =
                named(obj, "stopwords", Stopwords::from_name)?.unwrap_or(defaults.stopwords);
            let stemmer = named(obj, "stemmer", Stemmer::from_name)?.unwrap_or(defaults.stemmer);
            check_chain(analyzer, stopwords, stemmer)?;
            Ok(ColumnIndex::Fts {
                analyzer,
                stopwords,
                stemmer,
                positions: bool_or("positions", defaults.positions)?,
                stored: bool_or("stored", defaults.stored)?,
                bm25: Bm25Params::new(
                    f32_or("k1", defaults.bm25.k1)?,
                    f32_or("b", defaults.bm25.b)?,
                ),
            })
        }
        "vector" => Ok(ColumnIndex::Vector {
            metric: {
                let name = str_of("metric")?;
                Metric::from_name(name)
                    .ok_or_else(|| format!("index has an unknown metric '{name}'"))?
            },
            rot_seed: obj
                .get("rot_seed")
                .map(|v| match v {
                    // Written as a string; a number is still read, so a
                    // hand-written patch can use whichever is natural.
                    Value::String(text) => text
                        .parse::<u64>()
                        .map_err(|_| format!("index rot_seed '{text}' is not a u64")),
                    other => other
                        .as_u64()
                        .ok_or_else(|| "index rot_seed is not a u64".to_string()),
                })
                .transpose()?
                .unwrap_or(DEFAULT_ROT_SEED),
            rerank_codec: obj
                .get("rerank_codec")
                .map(|v| {
                    serde_json::from_value(v.clone())
                        .map_err(|e| format!("index rerank_codec: {e}"))
                })
                .transpose()?
                .unwrap_or_default(),
        }),
        "range" => Ok(ColumnIndex::Range),
        other => Err(format!("unknown index kind '{other}'")),
    }
}

/// An optional named part of an index (`stopwords`, `stemmer`): absent is
/// `None`, present must parse.
fn named<T>(
    obj: &Map<String, Value>,
    key: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Option<T>, String> {
    match obj.get(key).and_then(Value::as_str) {
        None => Ok(None),
        Some(name) => parse(name)
            .map(Some)
            .ok_or_else(|| format!("index has an unknown {key} '{name}'")),
    }
}

fn field_from_json(json: &Value) -> Result<FieldDef, String> {
    let keys = json
        .as_object()
        .ok_or_else(|| "field is not an object".to_string())?;
    let id = keys
        .get("id")
        .and_then(Value::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .map(FieldId)
        .ok_or_else(|| "field has no id".to_string())?;
    let name = keys
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "field has no name".to_string())?
        .to_owned();
    let nullable = keys
        .get("nullable")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let index = keys.get("index").map(index_from_json).transpose()?;
    let converting_from = keys
        .get("converting_from")
        .map(|from| {
            from.as_object()
                .ok_or_else(|| "converting_from is not an object".to_string())
                .and_then(data_type_from_keys)
        })
        .transpose()?;
    let json_paths = keys
        .get("json_paths")
        .map(|options| {
            options
                .get("cap")
                .and_then(Value::as_u64)
                .and_then(|cap| u32::try_from(cap).ok())
                .ok_or_else(|| "json_paths has no cap".to_string())
        })
        .transpose()?;
    let metadata = keys
        .get("metadata")
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .map(|(k, v)| {
                    v.as_str()
                        .map(|v| (k.clone(), v.to_owned()))
                        .ok_or_else(|| format!("metadata value for `{k}` is not a string"))
                })
                .collect::<Result<BTreeMap<_, _>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    Ok(FieldDef {
        id,
        name,
        data_type: data_type_from_keys(keys)?,
        nullable,
        index,
        converting_from,
        json_paths,
        metadata,
    })
}

/// `schema` with [`FIELD_ID_META_KEY`] removed from every field, or `None`
/// when no field carries one. Other field and schema metadata is kept.
fn without_field_ids(schema: &Schema) -> Option<Arc<Schema>> {
    if !schema
        .fields()
        .iter()
        .any(|f| f.metadata().contains_key(FIELD_ID_META_KEY))
    {
        return None;
    }
    let fields: Vec<Arc<Field>> = schema
        .fields()
        .iter()
        .map(|f| {
            let mut m = f.metadata().clone();
            m.remove(FIELD_ID_META_KEY);
            Arc::new(f.as_ref().clone().with_metadata(m))
        })
        .collect();
    Some(Arc::new(Schema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    )))
}

/// `schema` as SQL plans against it: the same columns, without their field
/// ids. Ids are a table's own storage identity — two tables mint them
/// independently, so the same column name can carry different ids in each.
/// DataFusion treats field metadata as part of a column's type, and its
/// logical and physical planners reconcile it differently where inputs
/// meet: a `UNION` keeps only the metadata every input agrees on in the
/// logical plan but merges it in the physical one, so a column whose ids
/// disagree comes out of the two with different metadata, and an operator
/// above it that checks one against the other refuses to plan. Each file's
/// columns are still resolved by id, from the file's own schema and the
/// table's, when the scan opens it.
pub(crate) fn sql_schema(schema: Arc<Schema>) -> Arc<Schema> {
    without_field_ids(&schema).unwrap_or(schema)
}

/// `batch` with [`FIELD_ID_META_KEY`] removed from every field: ids are an
/// internal identity, and a query result carries the user's columns, not
/// the engine's bookkeeping. Other field metadata is kept.
pub fn strip_field_ids(batch: arrow_array::RecordBatch) -> arrow_array::RecordBatch {
    let Some(stripped) = without_field_ids(&batch.schema()) else {
        return batch;
    };
    arrow_array::RecordBatch::try_new(stripped, batch.columns().to_vec())
        .expect("same arrays under a schema that differs only in field metadata")
}

/// `field` with `id` stamped under [`FIELD_ID_META_KEY`], other metadata
/// kept.
pub fn with_field_id(field: &Field, id: FieldId) -> Field {
    let metadata = field
        .metadata()
        .clone()
        .with(FIELD_ID_META_KEY, id.to_string());
    field.clone().with_metadata(metadata)
}

/// The id stamped on `field`, if any. A field written without an id (a
/// file from before ids existed, or the injected id column) has none.
pub fn field_id_of(field: &Field) -> Option<FieldId> {
    field
        .metadata()
        .get(FIELD_ID_META_KEY)
        .and_then(|v| v.parse::<u32>().ok())
        .map(FieldId)
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::{change::SchemaChange, *};

    fn user() -> Schema {
        Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("score", DataType::Int64, true),
        ])
    }

    /// `base` with one more nullable text column, as an append adds it.
    fn with_added(base: &TableSchema, name: &str) -> TableSchema {
        base.apply(&[SchemaChange::AddColumn {
            name: name.to_string(),
            data_type: DataType::LargeUtf8,
            nullable: true,
            index: None,
            metadata: BTreeMap::new(),
        }])
        .expect("add")
    }

    #[test]
    fn a_schema_builds_its_arrow_schemas_once_and_again_after_a_change() {
        let base = TableSchema::from_user_schema(&user());
        let stored = base.stored_schema("_id");
        assert!(Arc::ptr_eq(&stored, &base.stored_schema("_id")));
        assert!(Arc::ptr_eq(
            &base.scalar_schema("_id"),
            &base.scalar_schema("_id")
        ));
        assert!(Arc::ptr_eq(&base.user_schema(), &base.user_schema()));
        let scored = base.scored_schema("_id");
        assert!(Arc::ptr_eq(&scored, &base.scored_schema("_id")));
        assert_eq!(scored, output_schema_with_score(&stored));
        // Another id column is built for, never answered with the kept one.
        assert_eq!(base.stored_schema("rowid").field(0).name(), "rowid");
        assert_eq!(base.stored_schema("_id").field(0).name(), "_id");

        let grown = with_added(&base, "tag");
        let after = grown.stored_schema("_id");
        assert_eq!(after.fields().len(), stored.fields().len() + 1);
        assert_eq!(after.field(after.fields().len() - 1).name(), "tag");
        assert_eq!(
            grown.scalar_schema("_id").fields().len(),
            after.fields().len()
        );
        assert_eq!(
            grown.user_schema().fields().len(),
            base.user_schema().fields().len() + 1
        );
        assert_eq!(grown.scored_schema("_id"), output_schema_with_score(&after));
        // What a schema has built leaves it equal to one that has built nothing.
        assert_eq!(base, TableSchema::from_user_schema(&user()));
    }

    #[test]
    fn a_schema_extends_itself_and_its_add_only_ancestors() {
        let base = TableSchema::from_user_schema(&user());
        let one = with_added(&base, "tag");
        let two = with_added(&one, "note");
        assert!(base.extends(&base));
        assert!(one.extends(&base));
        assert!(two.extends(&base));
        assert!(two.extends(&one));
        assert!(!base.extends(&one), "a schema missing a column");
    }

    #[test]
    fn only_added_nullable_columns_extend_a_schema() {
        let base = TableSchema::from_user_schema(&user());
        let score = base.id_of("score").expect("score");
        let title = base.id_of("title").expect("title");
        for change in [
            SchemaChange::DropColumn { id: score },
            SchemaChange::RenameColumn {
                id: score,
                to: "points".to_string(),
            },
            SchemaChange::SetNonNullable { id: score },
            SchemaChange::SetNullable { id: title },
            SchemaChange::AddColumn {
                name: "required".to_string(),
                data_type: DataType::Int64,
                nullable: false,
                index: None,
                metadata: BTreeMap::new(),
            },
        ] {
            let moved = base.apply(slice::from_ref(&change)).expect("apply");
            assert!(!moved.extends(&base), "{change:?} extends the schema");
        }
        // The same columns added to diverged schemas mint different ids:
        // one does not extend the other.
        let tag_then_note = with_added(&with_added(&base, "tag"), "note");
        let note_then_tag = with_added(&with_added(&base, "note"), "tag");
        assert!(!tag_then_note.extends(&note_then_tag));
    }

    #[test]
    fn a_new_table_mints_ids_in_declared_order_from_one() {
        let ts = TableSchema::from_user_schema(&user());
        assert_eq!(ts.id_of("title"), Some(FieldId(1)));
        assert_eq!(ts.id_of("score"), Some(FieldId(2)));
        assert_eq!(ts.id_of("absent"), None);
        assert_eq!(ts.name_of(FieldId(2)), Some("score"));
        assert_eq!(ts.last_field_id(), 2);
        assert_eq!(ts.schema_id(), 1);
        assert!(ts.tombstoned().is_empty());
    }

    #[test]
    fn stamping_puts_the_id_in_field_metadata_and_reads_it_back() {
        let ts = TableSchema::from_user_schema(&user());
        let stamped = ts.stamp_field_ids(&user(), "_id");
        assert_eq!(field_id_of(stamped.field(0)), Some(FieldId(1)));
        assert_eq!(field_id_of(stamped.field(1)), Some(FieldId(2)));
        // Name, type and nullability are untouched.
        assert_eq!(stamped.field(1).name(), "score");
        assert_eq!(stamped.field(1).data_type(), &DataType::Int64);
        assert!(stamped.field(1).is_nullable());
    }

    #[test]
    fn the_sql_schema_drops_field_ids_and_keeps_everything_else() {
        let user = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false)
                .with_metadata(HashMap::from([("ext".to_string(), "tag".to_string())])),
            Field::new("score", DataType::Int64, true),
        ])
        .with_metadata(HashMap::from([("k".to_string(), "v".to_string())]));
        let ts = TableSchema::from_user_schema(&user);
        let stored = ts.stamp_field_ids(&user, "_id");
        assert!(stored.fields().iter().all(|f| field_id_of(f).is_some()));

        let sql = sql_schema(Arc::clone(&stored));
        assert!(sql.fields().iter().all(|f| field_id_of(f).is_none()));
        for (s, f) in sql.fields().iter().zip(stored.fields()) {
            assert_eq!(
                (s.name(), s.data_type(), s.is_nullable()),
                (f.name(), f.data_type(), f.is_nullable())
            );
        }
        assert_eq!(
            sql.field(0).metadata().get("ext").map(String::as_str),
            Some("tag"),
            "user field metadata survives"
        );
        assert_eq!(sql.metadata(), stored.metadata());

        // A schema with no ids is handed back as is.
        let plain = Arc::new(user);
        assert!(Arc::ptr_eq(&sql_schema(Arc::clone(&plain)), &plain));
    }

    #[test]
    fn stamping_keeps_existing_metadata_and_skips_unknown_fields() {
        let ts = TableSchema::from_user_schema(&user());
        let mut keep = HashMap::new();
        keep.insert("note".to_string(), "x".to_string());
        let with_meta = Schema::new(vec![
            Field::new("_id", DataType::UInt64, false),
            Field::new("title", DataType::LargeUtf8, false).with_metadata(keep),
        ]);
        let stamped = ts.stamp_field_ids(&with_meta, "_id");
        assert_eq!(field_id_of(stamped.field(0)), Some(FieldId::ID_COLUMN));
        assert_eq!(field_id_of(stamped.field(1)), Some(FieldId(1)));
        assert_eq!(
            stamped.field(1).metadata().get("note").map(String::as_str),
            Some("x")
        );
    }

    fn indexed() -> (Schema, Vec<FtsConfig>, Vec<VectorConfig>) {
        let user = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
            Field::new("score", DataType::Int64, true),
        ]);
        let mut fts = FtsConfig::new("title")
            .stopwords(Stopwords::English)
            .stemmer(Stemmer::English);
        fts.positions = true;
        fts.stored = false;
        fts.bm25 = Bm25Params::new(0.9, 0.4);
        let vector = VectorConfig::new("emb".to_string(), 4, 77, Metric::L2Sq)
            .with_rerank_codec(RerankCodec::Fp32);
        (user, vec![fts], vec![vector])
    }

    #[test]
    fn range_columns_are_built_once_and_follow_a_change_to_the_fields() {
        let ts = TableSchema::from_user_schema(&user()).with_range_indexes(&["score".to_string()]);
        let first = ts.range_column_types();
        assert!(Arc::ptr_eq(&first, &ts.range_column_types()));
        assert_eq!(first.keys().collect::<Vec<_>>(), ["score"]);
        assert_eq!(first["score"].1, DataType::Int64);

        let added = with_added(&ts, "region").with_range_indexes(&["region".to_string()]);
        let mut names: Vec<_> = added.range_column_types().keys().cloned().collect();
        names.sort();
        assert_eq!(names, ["region", "score"]);
        assert_eq!(ts.range_column_types().len(), 1);
    }

    #[test]
    fn indexes_ride_on_their_fields_and_derive_the_configs_back() {
        let (user, fts, vectors) = indexed();
        let ts = TableSchema::from_options(&user, &fts, &vectors);
        assert_eq!(
            ts.fields()[0]
                .index
                .as_ref()
                .map(|i| matches!(i, ColumnIndex::Fts { .. })),
            Some(true)
        );
        assert!(ts.fields()[2].index.is_none());
        assert_eq!(*ts.user_schema(), user);

        let derived_fts = ts.fts_configs();
        assert_eq!(derived_fts.len(), 1);
        let d = &derived_fts[0];
        assert_eq!(
            (
                d.column.as_str(),
                d.stopwords,
                d.stemmer,
                d.positions,
                d.stored,
                d.bm25
            ),
            (
                "title",
                Stopwords::English,
                Stemmer::English,
                true,
                false,
                Bm25Params::new(0.9, 0.4)
            )
        );
        let derived_vec = ts.vector_configs();
        assert_eq!(derived_vec.len(), 1);
        let v = &derived_vec[0];
        assert_eq!(
            (
                v.column.as_str(),
                v.dim,
                v.rot_seed,
                v.metric,
                v.rerank_codec
            ),
            ("emb", 4, 77, Metric::L2Sq, RerankCodec::Fp32)
        );
        assert!(v.provided_centroids.is_none());
    }

    #[test]
    fn the_document_round_trips_through_json() {
        let (user, fts, vectors) = indexed();
        let mut ts = TableSchema::from_options(&user, &fts, &vectors);
        ts.fields[2].converting_from = Some(DataType::Int32);
        ts.tombstoned.push(FieldId(9));
        ts.last_field_id = 9;
        ts.schema_id = 4;
        ts.max_fields = 50;
        let json = ts.to_json();
        assert_eq!(json["schema_id"], 4);
        assert_eq!(json["fields"][0]["type"], "large_utf8");
        assert_eq!(json["fields"][0]["index"]["kind"], "fts");
        assert_eq!(json["fields"][0]["index"]["stopwords"], "english");
        assert_eq!(json["fields"][1]["type"], "vector");
        assert_eq!(json["fields"][1]["dim"], 4);
        assert_eq!(json["fields"][1]["index"]["metric"], "l2sq");
        assert_eq!(json["fields"][1]["index"]["rerank_codec"], "fp32");
        assert_eq!(json["fields"][2]["converting_from"]["type"], "i32");
        assert_eq!(TableSchema::from_json(&json).expect("decode"), ts);

        // A document without indexes spells no stopwords or stemmer and
        // reads back with the defaults.
        let plain = TableSchema::from_user_schema(&user);
        let json = plain.to_json();
        assert!(json["fields"][0].get("index").is_none());
        assert_eq!(TableSchema::from_json(&json).expect("decode"), plain);
    }

    /// A table has a `keyword` column only when some column's index uses
    /// that analyzer: another analyzer or no index has none.
    #[test]
    fn has_keyword_column_sees_only_the_keyword_analyzer() {
        let (user, _, _) = indexed();
        assert!(!TableSchema::from_user_schema(&user).has_keyword_column());
        let text = vec![FtsConfig::new("title")];
        assert!(!TableSchema::from_options(&user, &text, &[]).has_keyword_column());
        let keyword = vec![FtsConfig::new("title").analyzer(Analyzer::Keyword)];
        assert!(TableSchema::from_options(&user, &keyword, &[]).has_keyword_column());
    }

    /// A filter on a `pattern` index is refused when read, as on `keyword`.
    #[test]
    fn a_pattern_column_round_trips_by_name() {
        let (user, _, _) = indexed();
        let fts = vec![FtsConfig::new("title").analyzer(Analyzer::Pattern)];
        let ts = TableSchema::from_options(&user, &fts, &[]);
        let json = ts.to_json();
        assert_eq!(json["fields"][0]["index"]["analyzer"], "pattern");
        let back = TableSchema::from_json(&json).expect("decode");
        assert_eq!(back, ts);
        assert_eq!(
            back.fts_tokenizer_for("title").expect("indexed").name(),
            "pattern"
        );
        let mut filtered = json.clone();
        filtered["fields"][0]["index"]["stemmer"] = Value::from("english");
        let err = TableSchema::from_json(&filtered).expect_err("a filtered pattern index");
        assert!(err.contains("pattern"), "{err}");
    }

    /// A `split_by_non_alpha` index round-trips by name and refuses a
    /// filter when read, as `pattern` does.
    #[test]
    fn a_split_by_non_alpha_column_round_trips_by_name() {
        let (user, _, _) = indexed();
        let fts = vec![FtsConfig::new("title").analyzer(Analyzer::SplitByNonAlpha)];
        let ts = TableSchema::from_options(&user, &fts, &[]);
        let json = ts.to_json();
        assert_eq!(json["fields"][0]["index"]["analyzer"], "split_by_non_alpha");
        let back = TableSchema::from_json(&json).expect("decode");
        assert_eq!(back, ts);
        assert_eq!(
            back.fts_tokenizer_for("title").expect("indexed").name(),
            "split_by_non_alpha"
        );
        let mut filtered = json.clone();
        filtered["fields"][0]["index"]["stopwords"] = Value::from("english");
        let err = TableSchema::from_json(&filtered).expect_err("a filtered index");
        assert!(err.contains("split_by_non_alpha"), "{err}");
    }

    #[test]
    fn a_document_missing_its_counters_or_with_an_unknown_index_is_refused() {
        let (user, fts, vectors) = indexed();
        let ts = TableSchema::from_options(&user, &fts, &vectors);
        let mut json = ts.to_json();
        json["fields"][0]["index"]["kind"] = Value::from("bloom");
        assert!(TableSchema::from_json(&json).is_err());
        let mut json = ts.to_json();
        json["fields"][0]["index"]["stemmer"] = Value::from("klingon");
        assert!(TableSchema::from_json(&json).is_err());
        let mut json = ts.to_json();
        json.as_object_mut()
            .expect("object")
            .remove("last_field_id");
        assert!(TableSchema::from_json(&json).is_err());
        let mut json = ts.to_json();
        json.as_object_mut().expect("object").remove("max_fields");
        assert_eq!(
            TableSchema::from_json(&json).expect("decode").max_fields(),
            DEFAULT_MAX_FIELDS,
            "the cap defaults when a document predates it"
        );
    }

    /// A removed analyzer and a name no release shipped are both refused,
    /// each with its own fix: copy the first out with the repair release;
    /// open the second with the newer engine that wrote it.
    #[test]
    fn an_unknown_analyzer_names_a_newer_engine_and_a_removed_one_the_repair() {
        let (user, fts, vectors) = indexed();
        let ts = TableSchema::from_options(&user, &fts, &vectors);
        let refusal = |name: &str| {
            let mut json = ts.to_json();
            json["fields"][0]["index"]["analyzer"] = Value::from(name);
            TableSchema::from_json(&json).expect_err("refused")
        };
        let removed = refusal(REMOVED_ANALYZER);
        assert!(
            removed.contains("removed analyzer")
                && removed.contains(REPAIR_RELEASE)
                && !removed.contains("newer"),
            "{removed}"
        );
        let unknown = refusal("icu");
        assert!(
            unknown.contains("'icu'")
                && unknown.contains("newer version")
                && !unknown.contains("removed"),
            "{unknown}"
        );
    }

    #[test]
    fn the_metadata_key_is_the_one_parquet_rs_reads() {
        assert_eq!(FIELD_ID_META_KEY, parquet::arrow::PARQUET_FIELD_ID_META_KEY);
    }

    #[test]
    fn a_malformed_id_reads_as_none() {
        let mut m = HashMap::new();
        m.insert(FIELD_ID_META_KEY.to_string(), "seven".to_string());
        let f = Field::new("x", DataType::Int64, true).with_metadata(m);
        assert_eq!(field_id_of(&f), None);
    }
}

/// What one superfile physically holds: its stored columns with their
/// names, ids and types, exactly as its Parquet schema declares them.
/// Derived from the file once, when it is built, and carried on its
/// manifest entry so that deciding whether the file matches the table
/// never needs the file's footer.
#[derive(Clone, PartialEq)]
pub struct PhysicalSchema {
    /// Their ids never change once built: `by_id` indexes them on the first
    /// lookup.
    columns: Vec<PhysicalColumn>,
    by_id: IdIndex,
}

impl fmt::Debug for PhysicalSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhysicalSchema")
            .field("columns", &self.columns)
            .finish()
    }
}

/// Each field id's first position in a [`PhysicalSchema`]'s columns, sorted
/// by id, built on the first lookup of a schema of at least
/// [`INDEX_FROM_COLUMNS`] columns: 8 bytes a column carrying an id, kept
/// with the schema on its manifest entry. A narrower schema holds no cell,
/// so it pays one word, not a cell it never fills: a table's files can
/// carry thousands of distinct schemas. Derived state: two schemas with
/// the same columns are equal whatever each has built, and a clone builds
/// its own.
struct IdIndex(Option<Box<OnceLock<Box<[(FieldId, u32)]>>>>);

impl IdIndex {
    /// The cell a schema of `n_columns` looks ids up through, none below
    /// [`INDEX_FROM_COLUMNS`].
    fn for_columns(n_columns: usize) -> Self {
        Self((n_columns >= INDEX_FROM_COLUMNS).then(Box::default))
    }
}

impl Clone for IdIndex {
    fn clone(&self) -> Self {
        Self(self.0.as_ref().map(|_| Box::default()))
    }
}

impl PartialEq for IdIndex {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// One stored column of a superfile.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalColumn {
    /// The column's name as the file declares it.
    pub name: String,
    /// `None` on a column written before ids existed.
    pub id: Option<FieldId>,
    /// The column's type as the file declares it.
    pub data_type: DataType,
    /// Where the file holds the column.
    pub kind: PhysicalKind,
}

/// Where a superfile physically holds a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalKind {
    /// In the Parquet body (and, for an indexed text column, in the FTS
    /// blob as well).
    Stored,
    /// Only in the FTS blob: an index-only text column.
    FtsIndexOnly,
    /// Only in the vector blob.
    Vector,
}

/// Field-metadata key the physical schema's IPC form carries a non-stored
/// column's kind under; a stored column carries none.
const PHYSICAL_KIND_META_KEY: &str = "infino:physical";

impl PhysicalSchema {
    /// A physical schema of exactly `columns`, in file order.
    pub fn new(columns: Vec<PhysicalColumn>) -> Self {
        Self {
            by_id: IdIndex::for_columns(columns.len()),
            columns,
        }
    }

    /// The physical schema a stored Arrow schema (a superfile's
    /// `ARROW:schema`, or the builder's schema that wrote it) describes.
    pub fn of_stored_schema(schema: &Schema) -> Self {
        Self::new(
            schema
                .fields()
                .iter()
                .map(|f| PhysicalColumn {
                    name: f.name().clone(),
                    id: field_id_of(f),
                    data_type: f.data_type().clone(),
                    kind: PhysicalKind::Stored,
                })
                .collect(),
        )
    }

    /// The column with field id `id`, if the file holds one.
    pub fn column_by_id(&self, id: FieldId) -> Option<&PhysicalColumn> {
        let Some(cell) = &self.by_id.0 else {
            return self.columns.iter().find(|c| c.id == Some(id));
        };
        let by_id = cell.get_or_init(|| {
            // Positions are kept as u32: no schema reaches 4 billion columns.
            debug_assert!(u32::try_from(self.columns.len()).is_ok());
            let mut at: Vec<(FieldId, u32)> = (self.columns.iter().enumerate())
                .filter_map(|(i, c)| Some((c.id?, i as u32)))
                .collect();
            // A stable sort keeps each id's first column ahead of its repeats.
            at.sort_by_key(|&(id, _)| id);
            at.dedup_by_key(|&mut (id, _)| id);
            at.into_boxed_slice()
        });
        let i = by_id.binary_search_by_key(&id, |&(id, _)| id).ok()?;
        Some(&self.columns[by_id[i].1 as usize])
    }

    /// The column named `name`, if the file holds one.
    pub fn column_by_name(&self, name: &str) -> Option<&PhysicalColumn> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// The stored columns in file order.
    pub fn columns(&self) -> &[PhysicalColumn] {
        &self.columns
    }

    /// Everything a superfile physically holds: its stored Parquet columns,
    /// then the index-only FTS columns and the vector columns, which live
    /// in the blobs rather than the Parquet body. The one place a file's
    /// physical schema is derived; the builder calls it on the file it just
    /// wrote and stamps the result on the manifest entry.
    pub fn of_reader(reader: &crate::superfile::SuperfileReader, legacy: &LegacyNames) -> Self {
        let mut columns = Self::of_stored_schema(reader.schema()).columns;
        if let Some(fts) = reader.fts() {
            for meta in fts.fts_columns_config() {
                if !meta.stored {
                    columns.push(PhysicalColumn {
                        name: meta.name.clone(),
                        id: meta.field_id,
                        data_type: DataType::LargeUtf8,
                        kind: PhysicalKind::FtsIndexOnly,
                    });
                }
            }
        }
        if let Some(vec) = reader.vec() {
            for col in vec.vector_columns_config() {
                columns.push(PhysicalColumn {
                    name: col.name.clone(),
                    id: col.field_id,
                    data_type: DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        col.dim as i32,
                    ),
                    kind: PhysicalKind::Vector,
                });
            }
        }
        Self::new(columns).resolved(legacy)
    }

    /// This schema with every column that carries no id given the id its
    /// name resolves to through `legacy`: a file written before ids names
    /// its columns by their creation names, and once resolved here the
    /// manifest entry carries ids for it like any other file's.
    pub fn resolved(self, legacy: &LegacyNames) -> Self {
        let mut columns = self.columns;
        for column in &mut columns {
            if column.id.is_none() {
                column.id = legacy.resolve(&column.name);
            }
        }
        Self::new(columns)
    }

    /// Arrow IPC bytes of the stored schema this describes, the form the
    /// manifest part carries.
    pub fn to_ipc(&self) -> Vec<u8> {
        let fields: Vec<Arc<Field>> = self
            .columns
            .iter()
            .map(|c| {
                let mut f = Field::new(&c.name, c.data_type.clone(), true);
                if let Some(id) = c.id {
                    f = with_field_id(&f, id);
                }
                let kind = match c.kind {
                    PhysicalKind::Stored => None,
                    PhysicalKind::FtsIndexOnly => Some("fts"),
                    PhysicalKind::Vector => Some("vector"),
                };
                if let Some(kind) = kind {
                    let mut metadata = f.metadata().clone();
                    metadata.insert(PHYSICAL_KIND_META_KEY.to_string(), kind.to_string());
                    f = f.with_metadata(metadata);
                }
                Arc::new(f)
            })
            .collect();
        let schema = Schema::new(fields);
        let mut buf = Vec::new();
        {
            let mut w = arrow::ipc::writer::StreamWriter::try_new(&mut buf, &schema)
                .expect("IPC stream writer over an in-memory buffer");
            w.finish().expect("finish IPC stream");
        }
        buf
    }

    /// Inverse of [`Self::to_ipc`].
    pub fn from_ipc(bytes: &[u8]) -> Result<Self, String> {
        let reader = arrow::ipc::reader::StreamReader::try_new(std::io::Cursor::new(bytes), None)
            .map_err(|e| format!("physical schema IPC: {e}"))?;
        let mut physical = Self::of_stored_schema(&reader.schema());
        for (column, field) in physical.columns.iter_mut().zip(reader.schema().fields()) {
            column.kind = match field
                .metadata()
                .get(PHYSICAL_KIND_META_KEY)
                .map(String::as_str)
            {
                None => PhysicalKind::Stored,
                Some("fts") => PhysicalKind::FtsIndexOnly,
                Some("vector") => PhysicalKind::Vector,
                Some(other) => {
                    return Err(format!("physical schema: unknown column kind '{other}'"));
                }
            };
        }
        Ok(physical)
    }
}

/// Resolves the column *names* that parts and lists written before field
/// ids existed use as summary keys, against the table's live columns. The
/// id column and the birth-version aggregate key are the two names that
/// are not user columns.
///
/// Known limitation: a stored name is matched against the columns the
/// table has *now*, so a schema change that moves a name changes what a
/// file written before ids resolves to. Two cases, both confined to such
/// files:
///
/// - Renaming a column leaves its old name resolving to nothing, so the
///   rows of a file that predates ids read null under the new name.
/// - Dropping a column and giving its name to a new one resolves that
///   file's column to the new id, so the dropped column's values read as
///   the new column's.
///
/// A rewritten file carries ids and is resolved by id, so both go away for
/// any file compaction happens to rewrite. **Nothing makes that rewrite
/// happen on account of a rename or a drop**: compaction forces a rewrite
/// for a file whose columns are mid-type-conversion, and a rename is not a
/// type change, so a small pre-id file under the size thresholds can sit
/// unrewritten indefinitely and keep reading null under the new name.
///
/// Closing this needs one of two changes, neither of them here: force a
/// rewrite of every pre-id file once the schema retires or renames a name it
/// could hold, or have a retired name carry the id it belonged to, so a
/// stored name resolves to the column that wrote it rather than to whatever
/// holds the name today.
#[derive(Debug, Clone)]
pub struct LegacyNames {
    schema: Arc<TableSchema>,
    id_column: String,
}

/// The reserved aggregate key older lists carry the birth-version range
/// under.
pub const LEGACY_BIRTH_VERSION_KEY: &str = "__infino_birth_version";

impl LegacyNames {
    /// A resolver over `schema`, whose id column is named `id_column`.
    pub fn new(schema: Arc<TableSchema>, id_column: impl Into<String>) -> Self {
        Self {
            schema,
            id_column: id_column.into(),
        }
    }

    /// A resolver for an artifact that has no user columns (synthetic
    /// parts, the hidden vector-index sibling's blobs).
    pub fn none() -> Self {
        Self::new(
            Arc::new(TableSchema::from_user_schema(&Schema::empty())),
            "_id",
        )
    }

    /// The id of a column a superfile stores: the id its writer stamped when
    /// there is one, else the name resolved as a column written before ids
    /// existed.
    pub fn resolve_stored(&self, stamped: Option<FieldId>, name: &str) -> Option<FieldId> {
        stamped.or_else(|| self.resolve(name))
    }

    /// The id a stored column name resolves to, or `None` for a name the
    /// table does not have.
    pub fn resolve(&self, name: &str) -> Option<FieldId> {
        if name == self.id_column {
            Some(FieldId::ID_COLUMN)
        } else if name == LEGACY_BIRTH_VERSION_KEY {
            Some(FieldId::BIRTH_VERSION)
        } else {
            self.schema.id_of(name)
        }
    }
}

/// The on-disk spelling of a summary key: the id in decimal.
pub fn wire_key(id: FieldId) -> String {
    id.0.to_string()
}

/// Reads a summary key back. A key written by this engine is a decimal id;
/// a key from an older artifact is a column name, resolved through
/// `legacy` when one is given. `None` means the key names nothing the
/// table knows and the entry is dropped (it was data about a column that no
/// longer exists in a form the table can use).
pub fn parse_wire_key(key: &str, legacy: Option<&LegacyNames>) -> Option<FieldId> {
    match legacy {
        None => key.parse::<u32>().ok().map(FieldId),
        Some(names) => names.resolve(key),
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;

    #[test]
    fn stamping_marks_the_id_column_with_the_reserved_id() {
        let ts = TableSchema::from_user_schema(&Schema::new(vec![Field::new(
            "score",
            DataType::Int64,
            true,
        )]));
        let stored = ts.stamp_field_ids(
            &Schema::new(vec![
                Field::new("_id", DataType::Decimal128(38, 0), false),
                Field::new("score", DataType::Int64, true),
            ]),
            "_id",
        );
        assert_eq!(field_id_of(stored.field(0)), Some(FieldId::ID_COLUMN));
        assert_eq!(field_id_of(stored.field(1)), Some(FieldId(1)));
    }

    #[test]
    fn wire_keys_are_decimal_ids_and_legacy_names_resolve() {
        let ts = Arc::new(TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("score", DataType::Int64, true),
        ])));
        assert_eq!(wire_key(FieldId(2)), "2");
        assert_eq!(parse_wire_key("2", None), Some(FieldId(2)));
        assert_eq!(parse_wire_key("score", None), None);
        let legacy = LegacyNames::new(Arc::clone(&ts), "doc_id");
        assert_eq!(parse_wire_key("score", Some(&legacy)), Some(FieldId(2)));
        assert_eq!(
            parse_wire_key("doc_id", Some(&legacy)),
            Some(FieldId::ID_COLUMN)
        );
        assert_eq!(
            parse_wire_key(LEGACY_BIRTH_VERSION_KEY, Some(&legacy)),
            Some(FieldId::BIRTH_VERSION)
        );
        assert_eq!(parse_wire_key("gone", Some(&legacy)), None);
    }

    #[test]
    fn a_physical_schema_round_trips_through_ipc_with_ids() {
        let ts = TableSchema::from_user_schema(&Schema::new(vec![Field::new(
            "score",
            DataType::Int64,
            true,
        )]));
        let stored = ts.stamp_field_ids(
            &Schema::new(vec![
                Field::new("_id", DataType::Decimal128(38, 0), false),
                Field::new("score", DataType::Int64, true),
            ]),
            "_id",
        );
        let ps = PhysicalSchema::of_stored_schema(&stored);
        assert_eq!(ps.columns()[0].id, Some(FieldId::ID_COLUMN));
        assert_eq!(ps.columns()[1].id, Some(FieldId(1)));
        let back = PhysicalSchema::from_ipc(&ps.to_ipc()).expect("decode");
        assert_eq!(back, ps);
        assert!(PhysicalSchema::from_ipc(b"garbage").is_err());
    }
}

#[cfg(test)]
mod metadata_tests {
    use std::collections::HashMap;

    use arrow_schema::{DataType, Field, Schema};

    use super::*;

    /// A consumer stamps a column and reads its own key back off the schema
    /// the document rebuilds. The engine's own keys are modelled by the
    /// document's fields, so they are not carried a second time.
    #[test]
    fn a_columns_own_metadata_survives_the_document() {
        let stamped =
            Field::new("embedding", DataType::Float32, false).with_metadata(HashMap::from([
                (
                    "infino:embedding".to_string(),
                    "{\"model\":\"m\"}".to_string(),
                ),
                (FIELD_ID_META_KEY.to_string(), "7".to_string()),
            ]));
        let ts = TableSchema::from_user_schema(&Schema::new(vec![stamped]));

        let field = &ts.fields()[0];
        assert_eq!(
            field.metadata.get("infino:embedding").map(String::as_str),
            Some("{\"model\":\"m\"}"),
            "the consumer's key is kept"
        );
        assert!(
            !field.metadata.contains_key(FIELD_ID_META_KEY),
            "the engine's own key is not carried twice: {:?}",
            field.metadata
        );

        let reopened = TableSchema::from_json(&ts.to_json()).expect("document round-trips");
        assert_eq!(reopened, ts, "the document carries the metadata");

        let arrow = reopened.user_schema();
        assert_eq!(
            arrow.field(0).metadata().get("infino:embedding"),
            Some(&"{\"model\":\"m\"}".to_string()),
            "and hands it back on the Arrow schema a consumer reads"
        );
    }
}

#[cfg(test)]
mod physical_tests {
    use std::ptr::from_ref;

    use super::*;

    /// Ids of the columns that pad a schema past [`INDEX_FROM_COLUMNS`], clear
    /// of the ids the tests look up.
    const FILLER_IDS_FROM: u32 = 1_000;

    fn column(name: &str, id: Option<u32>) -> PhysicalColumn {
        PhysicalColumn {
            name: name.to_string(),
            id: id.map(FieldId),
            data_type: DataType::Int64,
            kind: PhysicalKind::Stored,
        }
    }

    /// Looking a column up by id finds what a scan of the columns finds, on
    /// a narrow schema and on one wide enough to be indexed: the first column
    /// carrying the id, none for an id no column carries, in a clone of a
    /// schema already looked up, and after `resolved` the ids it gave, even
    /// when the schema was looked up before. Building the index changes
    /// neither equality nor the bytes.
    #[test]
    fn column_by_id_finds_what_a_scan_finds() {
        let ts = Arc::new(TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ])));
        let legacy = LegacyNames::new(ts, "_id");
        let narrow = vec![
            column("x", Some(7)),
            column("a", None),
            column("y", Some(7)),
            column("_id", None),
            column("z", Some(3)),
        ];
        let filler = (narrow.len()..INDEX_FROM_COLUMNS).map(|i| {
            let id = u32::try_from(i).expect("small") + FILLER_IDS_FROM;
            column(&format!("f{i}"), Some(id))
        });
        let wide = narrow.iter().cloned().chain(filler).collect();
        let scan = |p: &PhysicalSchema, id: FieldId| {
            p.columns().iter().find(|c| c.id == Some(id)).map(from_ref)
        };
        let at = |p: &PhysicalSchema, id: FieldId| p.column_by_id(id).map(from_ref);
        let ids = [0, 1, 2, 3, 7, 8, FILLER_IDS_FROM + 10, FieldId::ID_COLUMN.0].map(FieldId);
        for columns in [narrow, wide] {
            let physical = PhysicalSchema::new(columns);
            let fresh = physical.clone();
            for id in ids {
                assert_eq!(at(&physical, id), scan(&physical, id), "{id:?}");
            }
            let wide_enough = physical.columns().len() >= INDEX_FROM_COLUMNS;
            let built = physical.by_id.0.as_ref().and_then(|cell| cell.get());
            assert_eq!(built.is_some(), wide_enough);
            assert_eq!(physical, fresh);
            assert_eq!(physical.to_ipc(), fresh.to_ipc());
            let cloned = physical.clone();
            for id in ids {
                assert_eq!(at(&cloned, id), scan(&cloned, id), "{id:?}");
            }

            let resolved = physical.resolved(&legacy);
            assert_eq!(
                resolved.column_by_id(FieldId(1)).map(|c| c.name.as_str()),
                Some("a")
            );
            for id in ids {
                assert_eq!(at(&resolved, id), scan(&resolved, id), "{id:?}");
            }
            assert_eq!(resolved, fresh.resolved(&legacy));
        }
    }
}
