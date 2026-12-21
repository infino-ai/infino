// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! How the format upgrade builds the superfile it commits.
//!
//! The migration drives compaction's seal → build → commit → unseal cycle,
//! because that cycle is what makes a rewrite safe across processes and is
//! worth exactly one implementation. Only what it *builds* differs.
//!
//! Both builds carry every row: dropping the dead ones would renumber the
//! survivors, and the job runner carries their tombstones onto the output.

use std::{
    collections::{BTreeSet, HashSet},
    io::{Error, Write},
    sync::Arc,
};

use crate::{
    superfile::{
        builder::{BuilderOptions, CarryScope, MergeInput, SuperfileBuilder, merge_builder_opts},
        error::BuildError as SuperfileBuildError,
        reader::SuperfileReader,
        stats::SuperfileStats,
    },
    supertable::{
        BuildError,
        manifest::SuperfileEntry,
        optimize::{
            compact::{CompactionMerge, MergeInputs, SuperfileMerge},
            upgrade::Repair,
        },
        schema::FieldId,
    },
};

/// The single resident input a carrying rewrite needs, or `None` when the
/// merge path has to run instead.
///
/// Four things have to hold: one input (the migration's job shape), a
/// reader over whole valid bytes (a lazily-opened one has no body to
/// copy), an FTS index over the columns the table indexes (the carry
/// splices the body in front of it), and no rows dropped (the carried body
/// would describe rows the output no longer has).
///
/// An upgrade job opens its input with no tombstone bitmap, so the
/// `deleted` half is true today. It is kept because the cost is one
/// compare and the alternative is a silently wrong body the day a caller
/// does pass one.
fn carry_body<'a>(
    inputs: &'a MergeInputs<'a>,
) -> Option<(&'a Arc<SuperfileReader>, &'a Arc<SuperfileEntry>)> {
    let ([input], [entry]) = (inputs.inputs, inputs.entries) else {
        return None;
    };
    let carries_every_row = input.deleted.as_ref().is_none_or(|b| b.is_empty())
        && inputs.superseded.iter().all(BTreeSet::is_empty);
    // The body is copied verbatim, so every column it stores must already
    // be in the table's shape; a file that needs adapting goes through the
    // merge instead. A column it leaves out reads as null from the copy as
    // from the original, unless it is a full-text column the file's index
    // does not hold, whose postings a repair would have to build from text
    // the file does not hold. One the index holds was null in every row
    // (see `BuilderOptions::storing_only`): its postings carry.
    let fts_columns: HashSet<&str> = inputs
        .builder_options
        .fts_columns
        .iter()
        .map(|c| c.column.as_str())
        .collect();
    let indexed: Vec<(String, Option<FieldId>)> = input
        .reader
        .fts()
        .map(|fts| {
            fts.fts_columns_config()
                .map(|meta| (meta.name.clone(), meta.field_id))
                .collect()
        })
        .unwrap_or_default();
    let held = |id: FieldId| {
        indexed
            .iter()
            .any(|(name, stamped)| inputs.legacy.resolve_stored(*stamped, name) == Some(id))
    };
    let same_shape = input.adapter.as_ref().is_none_or(|map| {
        map.is_identity()
            || (map.stores_as_is()
                && map
                    .absent_columns()
                    .all(|r| !fts_columns.contains(r.name.as_str()) || held(r.id)))
    });
    let same_fts =
        input.reader.fts().is_some() && inputs.builder_options.fts_carry_compatible(&input.reader);
    (carries_every_row && same_shape && same_fts && input.reader.is_fully_resident())
        .then_some((&input.reader, entry))
}

/// The row count a carried body will hold, checked against the manifest.
///
/// A carrying build reports `entry.n_docs` as its output count, so a
/// downstream comparison of output against entry compares a value with
/// itself. The file itself is the independent number: if the manifest and
/// the body disagree, the tombstones carried onto the output describe
/// different rows than it holds.
fn carried_doc_count(
    source: &Arc<SuperfileReader>,
    entry: &Arc<SuperfileEntry>,
) -> Result<(), BuildError> {
    if source.n_docs() != entry.n_docs {
        return Err(BuildError::Superfile(SuperfileBuildError::Io(
            Error::other(format!(
                "superfile {} holds {} rows but its manifest entry says {}",
                entry.superfile_id,
                source.n_docs(),
                entry.n_docs
            )),
        )));
    }
    Ok(())
}

/// An upgrade's build, parameterised by the repair the plan chose.
///
/// One type rather than two: the two repairs differ in which builder call
/// produces the terms and whether the stored columns are re-analyzed, and
/// nothing else. Spelling that as two structs and two carrying builds left
/// four places for the parts they share to drift apart.
pub(crate) struct RepairMerge(pub(crate) Repair);

impl SuperfileMerge for RepairMerge {
    fn build(
        &self,
        inputs: MergeInputs<'_>,
        output: &mut dyn Write,
    ) -> Result<SuperfileStats, BuildError> {
        match carry_body(&inputs) {
            Some((reader, entry)) => repair_carrying_body_to(
                self.0,
                reader,
                entry,
                inputs.builder_options.clone(),
                output,
            ),
            // Restating compaction's merge here would be a second copy that
            // could drift from the one the table is actually compacted with.
            // It also drops the index of a column the table no longer has,
            // which re-analysis cannot; the output still records the older
            // analysis, so the next re-analyzing optimize takes it.
            None => match self.0 {
                Repair::Terms
                    if inputs
                        .inputs
                        .iter()
                        .all(|i| inputs.builder_options.fts_carry_compatible(&i.reader)) =>
                {
                    reanalyze_to(inputs.inputs, inputs.builder_options, output)
                }
                _ => CompactionMerge.build(inputs, output),
            },
        }
    }

    fn preserves_tombstones(&self) -> bool {
        true
    }
}

/// Apply `repair` to `source`'s FTS index, and copy every other byte
/// across.
///
/// Rows are unchanged by either repair — only the index is — so the body
/// and the vector subsection carry and the vectors are never decoded. That
/// is what the append path cannot do for a quantized codec.
///
/// The output's stats are the input's: a carried body holds the same rows
/// in the same order, so recomputing them from a decode this build does
/// not perform would only be a chance to get them wrong.
fn repair_carrying_body_to(
    repair: Repair,
    source: &Arc<SuperfileReader>,
    entry: &Arc<SuperfileEntry>,
    base: BuilderOptions,
    output: &mut dyn Write,
) -> Result<SuperfileStats, BuildError> {
    let inputs = [MergeInput::same_shape(Arc::clone(source), None)];
    // The output's columns are the ones the carried body holds.
    let stored: HashSet<String> = source
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    // Apply the source's physical shape while the base schema still has every
    // full-text column: `storing_only` records the ones the body leaves out
    // in `body_omits`, and `into_merge_source_shape` then removes those
    // columns from the schema. The other order rebuilds `body_omits` after
    // the merge shape dropped them, leaving a stored full-text column in
    // neither place, which `SuperfileBuilder::new` refuses.
    let opts = merge_builder_opts(&inputs, base.storing_only(&stored))?;
    let mut builder = SuperfileBuilder::new(match repair {
        Repair::Layout => opts,
        Repair::Terms => opts.reanalyze_stored_columns(),
    })?;
    match repair {
        Repair::Layout => {
            builder.carry_fts_from_reader_scoped(source, None, CarryScope::AllColumns)?;
            builder.derive_flags_of_carried(source)?;
        }
        Repair::Terms => builder.reanalyze_fts_from_reader(source)?,
    }
    carried_doc_count(source, entry)?;
    builder.set_carried_doc_count(entry.n_docs);
    builder.finish_carrying_body_to(source, output)?;
    // The carried statistics are the entry's. An entry whose statistics
    // sit in a section this handle cannot read, whole, has none to carry,
    // and a repair that wrote the superfile without them would lose them
    // for good; it refuses instead, and a fresh handle reads the section.
    // Held through the copy below, so the groups read here are the ones copied.
    let Some(_held) = entry.scalar_stats.held_if_readable() else {
        return Err(BuildError::Store(format!(
            "the statistics of superfile {} are in a summaries section this handle could not read; \
             the repair is refused rather than written without them",
            entry.superfile_id
        )));
    };
    Ok(SuperfileStats {
        n_docs: entry.n_docs,
        id_min: entry.id_min,
        id_max: entry.id_max,
        scalar_stats: entry.scalar_stats.detached_map(),
    })
}

/// Rebuild `readers` into one superfile, re-analyzing every stored column.
///
/// A column whose text was never stored cannot be re-analyzed, so its
/// postings are carried and it keeps the revision it was built at.
///
/// Refuses a superfile with a vector index: this build would decode its
/// vectors and re-encode them, and the default codecs do not round-trip
/// exactly, so an FTS repair would quietly move the vectors. A user-table
/// repair carries its body instead and never reaches here; a file that
/// does needs a vector-preserving rebuild first.
fn reanalyze_to<W: Write>(
    inputs: &[MergeInput],
    base: BuilderOptions,
    output: W,
) -> Result<SuperfileStats, BuildError> {
    let builder_opts = merge_builder_opts(inputs, base)?.reanalyze_stored_columns();
    if !builder_opts.vector_columns.is_empty() {
        let columns: Vec<&str> = builder_opts
            .vector_columns
            .iter()
            .map(|c| c.column.as_str())
            .collect();
        return Err(BuildError::Superfile(SuperfileBuildError::Io(
            Error::other(format!(
                "re-analysis cannot carry the vector index on {columns:?} across \
                 untouched, and re-encoding it would move the vectors"
            )),
        )));
    }
    let mut builder = SuperfileBuilder::new(builder_opts)?;

    let mut stats = Vec::with_capacity(inputs.len());
    for input in inputs {
        stats.push(builder.add_batch_from_reader_scoped(
            &input.reader,
            input.deleted.clone(),
            input.adapter.as_ref(),
            CarryScope::UnstoredOnly,
        )?);
    }

    builder.finish_to(output)?;
    Ok(SuperfileStats::from_children(stats.as_slice()))
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use arrow_array::{LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use uuid::Uuid;

    use super::*;
    use crate::{
        superfile::{
            builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
            fts::reader::BoolMode,
            reader::SuperfileReader,
            vector::layout::VectorLayout,
        },
        supertable::{
            manifest::{ScalarStats, SuperfileUri},
            schema::{LegacyNames, PhysicalSchema, TableSchema, map::FileSchemaMap},
        },
        test_helpers::{
            decimal128_id_field, decimal128_ids, default_vector_config, distinct_unit_vectors,
        },
    };

    /// Rows in the vector-bearing fixture.
    const VECTOR_ROWS: usize = 4;
    /// Rotation seed for the fixture's vector column.
    const VECTOR_ROT_SEED: u64 = 7;

    /// Rows of the all-null full-text column fixture.
    const NULL_COLUMN_ROWS: usize = 4;

    /// A superfile whose full-text column `empty` is null in every row, in
    /// the shape a current writer gives it (`stored_in_body` false: the body
    /// leaves the column out) or the shape a file written before that has
    /// (`true`: the body stores the all-null column). The base options are
    /// the reindex job's: the table's columns, with only the column holding
    /// a value populated.
    fn all_null_fts_source(stored_in_body: bool) -> (Arc<SuperfileReader>, BuilderOptions) {
        all_null_fts_source_from(0, stored_in_body)
    }

    /// [`all_null_fts_source`] with ids from `first_id`.
    fn all_null_fts_source_from(
        first_id: u64,
        stored_in_body: bool,
    ) -> (Arc<SuperfileReader>, BuilderOptions) {
        let schema = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("empty", DataType::LargeUtf8, true),
        ]));
        let fts = vec![FtsConfig::new("title"), FtsConfig::new("empty")];
        let populated = HashSet::from([String::from("title")]);
        let base = BuilderOptions::new(schema.clone(), "doc_id", fts.clone(), vec![])
            .storing_only(&populated);
        let source_opts = match stored_in_body {
            true => BuilderOptions::new(schema.clone(), "doc_id", fts, vec![]),
            false => base.clone(),
        };
        let mut builder = SuperfileBuilder::new(source_opts).expect("source builder");
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(decimal128_ids(
                    (first_id..first_id + NULL_COLUMN_ROWS as u64).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(vec!["hello"; NULL_COLUMN_ROWS])),
                Arc::new(LargeStringArray::from(vec![None::<&str>; NULL_COLUMN_ROWS])),
            ],
        )
        .expect("batch matches the schema");
        builder.add_batch(&batch, &[]).expect("add");
        let source = Arc::new(
            SuperfileReader::open(Bytes::from(builder.finish().expect("finish")))
                .expect("open the source"),
        );
        (source, base)
    }

    /// The manifest entry a carrying repair reads beside `source`.
    fn entry_for(source: &SuperfileReader) -> Arc<SuperfileEntry> {
        let id = Uuid::from_u128(1);
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            superfile_id: id,
            uri: SuperfileUri(id),
            stem: None,
            n_docs: source.n_docs(),
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            subsection_offsets: None,
            birth_version: 0,
            vector_layout: VectorLayout::Ivf,
        })
    }

    /// A reindex keeps a full-text column that is null in every row: the
    /// column stays in the index as an empty document per row, whether the
    /// source body left it out or stored it, and under either repair.
    #[test]
    fn a_repair_keeps_an_all_null_full_text_column() {
        for (stored_in_body, shape) in [(false, "left out"), (true, "stored")] {
            let (source, base) = all_null_fts_source(stored_in_body);
            let entry = entry_for(&source);
            for repair in [Repair::Layout, Repair::Terms] {
                let mut out = Vec::new();
                repair_carrying_body_to(repair, &source, &entry, base.clone(), &mut out)
                    .unwrap_or_else(|e| panic!("{shape} body, {repair:?}: {e}"));
                let repaired =
                    SuperfileReader::open(Bytes::from(out)).expect("open the repaired file");
                assert_eq!(repaired.n_docs(), NULL_COLUMN_ROWS as u64);
                let fts = repaired.fts().expect("the repaired full-text index");
                assert_eq!(
                    fts.column_doc_lengths("empty")
                        .expect("the empty column stays indexed"),
                    vec![0; NULL_COLUMN_ROWS],
                    "{shape} body, {repair:?}"
                );
                assert_eq!(
                    repaired.schema().field_with_name("empty").is_ok(),
                    stored_in_body,
                    "{shape} body, {repair:?}: the carried body keeps the source's shape"
                );
            }
        }
    }

    /// A source like [`all_null_fts_source`]'s left-out shape, but written
    /// when `empty` had no full-text index: its body leaves the column out
    /// and its index holds no postings for it.
    fn unindexed_null_source() -> Arc<SuperfileReader> {
        let schema = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("empty", DataType::LargeUtf8, true),
        ]));
        let opts = BuilderOptions::new(
            Arc::clone(&schema),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        )
        .storing_only(&HashSet::from([String::from("title")]));
        // `empty` has no index and no value, so the builder takes the rows
        // without it.
        let stored = Arc::clone(&opts.schema);
        let mut builder = SuperfileBuilder::new(opts).expect("source builder");
        let batch = RecordBatch::try_new(
            stored,
            vec![
                Arc::new(decimal128_ids(
                    (0..NULL_COLUMN_ROWS as u64).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(vec!["hello"; NULL_COLUMN_ROWS])),
            ],
        )
        .expect("batch matches the schema");
        builder.add_batch(&batch, &[]).expect("add");
        Arc::new(
            SuperfileReader::open(Bytes::from(builder.finish().expect("finish")))
                .expect("open the source"),
        )
    }

    /// Whether a reindex of `source` into a table `base` describes takes
    /// the carrying build rather than the merge: the decision a job makes,
    /// with the input read through its map to the table's columns.
    fn carries(source: &Arc<SuperfileReader>, base: BuilderOptions) -> bool {
        let (inputs, legacy) = table_inputs(&[source], &base);
        let entries = [entry_for(source)];
        let superseded = [BTreeSet::new()];
        let merge = MergeInputs {
            inputs: &inputs,
            entries: &entries,
            term_heads: None,
            superseded: &superseded,
            builder_options: base,
            legacy: &legacy,
        };
        carry_body(&merge).is_some()
    }

    /// `sources` as a table compaction opens them, each read through its own
    /// map to the columns of the table `base` describes, with the resolver
    /// the maps were built with.
    fn table_inputs(
        sources: &[&Arc<SuperfileReader>],
        base: &BuilderOptions,
    ) -> (Vec<MergeInput>, LegacyNames) {
        let user = Schema::new(
            base.schema
                .fields()
                .iter()
                .filter(|f| f.name() != "doc_id")
                .cloned()
                .collect::<Vec<_>>(),
        );
        let table = TableSchema::from_options(&user, &base.fts_columns, &[]);
        let legacy = LegacyNames::new(Arc::new(table.clone()), "doc_id");
        let inputs = sources
            .iter()
            .map(|source| MergeInput {
                reader: Arc::clone(source),
                deleted: None,
                adapter: Some(FileSchemaMap::new(
                    &table,
                    "doc_id",
                    &PhysicalSchema::of_reader(source, &legacy),
                )),
            })
            .collect();
        (inputs, legacy)
    }

    /// The BM25 scores of `query` over `column` in `file`, every row it
    /// matches, highest first.
    async fn scores(file: &SuperfileReader, column: &str, query: &str) -> Vec<f32> {
        let rows = file.n_docs() as usize;
        let mut scores: Vec<f32> = file
            .fts()
            .expect("fts reader")
            .search(column, &[query], rows, BoolMode::Or)
            .await
            .expect("search")
            .into_iter()
            .map(|(_, score)| score)
            .collect();
        scores.sort_by(|a, b| b.total_cmp(a));
        scores
    }

    /// A table compaction of a file that stores `empty` null in every row
    /// (written before full-text columns were left out) with one that
    /// leaves it out, in either order, answers as the compaction of two
    /// files of the old shape (its dense twin): every row reads `empty`
    /// null and is an empty document of it, and `title` scores alike.
    #[tokio::test]
    async fn a_compaction_of_old_and_new_shape_files_answers_as_its_dense_twin() {
        let rows = 2 * NULL_COLUMN_ROWS;
        let first = NULL_COLUMN_ROWS as u64;
        let (old, base) = all_null_fts_source_from(0, true);
        let (new, _) = all_null_fts_source_from(first, false);
        let (old_later, _) = all_null_fts_source_from(first, true);
        let (new_earlier, _) = all_null_fts_source_from(0, false);
        let table = BuilderOptions::new(
            Arc::clone(&base.schema),
            "doc_id",
            base.fts_columns.clone(),
            vec![],
        );
        let compact = |sources: [&Arc<SuperfileReader>; 2]| {
            let (inputs, legacy) = table_inputs(&sources, &table);
            let entries = sources.map(|source| entry_for(source));
            let superseded = [BTreeSet::new(), BTreeSet::new()];
            let mut out = Vec::new();
            CompactionMerge
                .build(
                    MergeInputs {
                        inputs: &inputs,
                        entries: &entries,
                        term_heads: None,
                        superseded: &superseded,
                        builder_options: table.clone(),
                        legacy: &legacy,
                    },
                    &mut out,
                )
                .expect("compact");
            SuperfileReader::open(Bytes::from(out)).expect("open the compacted file")
        };
        let twin = compact([&old, &old_later]);
        let twin_scores = scores(&twin, "title", "hello").await;
        assert_eq!(twin_scores.len(), rows, "every row says hello");

        for (label, sources) in [
            ("old then new", [&old, &new]),
            ("new then old", [&new_earlier, &old_later]),
        ] {
            let merged = compact(sources);
            assert_eq!(merged.n_docs(), rows as u64, "{label}");
            let fts = merged.fts().expect("the compacted full-text index");
            assert_eq!(
                fts.column_doc_lengths("empty")
                    .expect("empty stays indexed"),
                vec![0; rows],
                "{label}: every row of empty is an empty document"
            );
            assert_eq!(
                scores(&merged, "title", "hello").await,
                twin_scores,
                "{label}: BM25 scores as the dense twin"
            );
            let empty_values = merged
                .record_batches_of(None, None)
                .expect("read the body")
                .map(|batch| batch.expect("a batch"))
                .filter_map(|batch| batch.column_by_name("empty").cloned())
                .map(|values| values.len() - values.null_count())
                .sum::<usize>();
            assert_eq!(empty_values, 0, "{label}: empty reads null in every row");
        }
    }

    /// A body that leaves out a full-text column its index holds carries:
    /// the column was null in every row, and its postings carry with the
    /// rest. One whose index does not hold the column goes through the
    /// merge, which builds the column's postings; a body that stores the
    /// column carries as it always did.
    #[test]
    fn a_repair_carries_a_body_only_when_its_index_holds_what_it_leaves_out() {
        let (left_out, base) = all_null_fts_source(false);
        assert!(
            left_out.schema().field_with_name("empty").is_err(),
            "the body leaves empty out"
        );
        assert!(
            carries(&left_out, base.clone()),
            "the index holds empty, so the body carries"
        );

        let (stored, _) = all_null_fts_source(true);
        assert!(carries(&stored, base.clone()), "a stored column carries");

        let unindexed = unindexed_null_source();
        assert!(
            unindexed.schema().field_with_name("empty").is_err(),
            "the body leaves empty out"
        );
        assert!(
            !carries(&unindexed, base),
            "the index holds no postings for empty, so the merge builds them"
        );
    }

    /// A carrying build reports the manifest's row count as its own, so
    /// the only number that can disagree is the file's. A manifest entry
    /// that has drifted from its superfile must stop the build: the
    /// tombstones carried onto the output are indexed by row position, so
    /// a different row count means they mark different rows.
    #[test]
    fn a_manifest_row_count_that_disagrees_with_the_file_refuses_the_carry() {
        let schema = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new builder");
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(decimal128_ids(vec![1u64, 2])),
                Arc::new(LargeStringArray::from(vec!["hello", "world"])),
            ],
        )
        .expect("batch matches schema");
        b.add_batch(&batch, &[]).expect("add");
        let source = Arc::new(
            SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"),
        );

        let honest = entry_for(&source);
        assert!(
            carried_doc_count(&source, &honest).is_ok(),
            "an entry that matches its file carries"
        );

        let drifted = Arc::new(SuperfileEntry {
            physical_schema: None,
            n_docs: source.n_docs() + 1,
            ..(*honest).clone()
        });
        assert!(
            carried_doc_count(&source, &drifted).is_err(),
            "an entry claiming a row the file does not hold must refuse"
        );
    }

    /// The rebuild fallback refuses a vector-bearing superfile rather than
    /// re-encode its vectors, so the day an FTS repair reaches it the run
    /// stops instead of moving them.
    #[test]
    fn a_rebuild_refuses_a_superfile_with_a_vector_index() {
        let schema = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let vector = default_vector_config("emb", VECTOR_ROT_SEED);
        let flat = distinct_unit_vectors(VECTOR_ROWS, vector.dim, VECTOR_ROT_SEED);
        let options = || {
            BuilderOptions::new(
                Arc::clone(&schema),
                "doc_id",
                vec![FtsConfig::new("title")],
                vec![default_vector_config("emb", VECTOR_ROT_SEED)],
            )
        };
        let mut b = SuperfileBuilder::new(options()).expect("new builder");
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(decimal128_ids(0..VECTOR_ROWS as u64)),
                Arc::new(LargeStringArray::from(vec!["hello"; VECTOR_ROWS])),
            ],
        )
        .expect("batch matches schema");
        b.add_batch(&batch, &[flat.as_slice()]).expect("add");
        let source = Arc::new(
            SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"),
        );

        let err = reanalyze_to(
            &[MergeInput::same_shape(source, None)],
            options(),
            Vec::new(),
        )
        .expect_err("a vector-bearing rebuild must refuse");
        assert!(err.to_string().contains("emb"), "{err}");
    }
}
