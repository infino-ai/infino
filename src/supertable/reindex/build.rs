// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! How a reindex builds the superfile it commits.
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
        optimize::compact::{CompactionMerge, MergeInputs, SuperfileMerge},
        reindex::Repair,
        schema::FieldId,
    },
};

/// The single resident input a carrying rewrite needs, or `None` when the
/// merge path has to run instead.
///
/// Three things have to hold: one input (the migration's job shape), a
/// reader over whole valid bytes (a lazily-opened one has no body to
/// copy), and no rows dropped (the carried body would describe rows the
/// output no longer has).
///
/// A reindex job opens its input with no tombstone bitmap, so the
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
    (carries_every_row && same_shape && input.reader.is_fully_resident())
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

/// A reindex's build, parameterised by the repair the plan chose.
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
            None => match self.0 {
                Repair::Layout => CompactionMerge.build(inputs, output),
                Repair::Terms => reanalyze_to(inputs.inputs, inputs.builder_options, output),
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
            builder.carry_fts_from_reader_scoped(source, None, CarryScope::AllColumns)?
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
    if !entry.scalar_stats.readable() {
        return Err(BuildError::Store(format!(
            "the statistics of superfile {} are in a summaries section this handle could not read; \
             the repair is refused rather than written without them",
            entry.superfile_id
        )));
    }
    Ok(SuperfileStats {
        n_docs: entry.n_docs,
        id_min: entry.id_min,
        id_max: entry.id_max,
        scalar_stats: entry.scalar_stats.map().into_owned(),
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
            reader::SuperfileReader,
            vector::layout::VectorLayout,
        },
        supertable::manifest::{ScalarStats, SuperfileUri},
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
                    (0..NULL_COLUMN_ROWS as u64).collect::<Vec<_>>(),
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
