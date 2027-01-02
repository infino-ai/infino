// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Which superfiles to merge, and into which jobs.
//!
//! Pure policy: every function here is a decision over
//! [`SuperfileStats`], with no I/O, no manifest and no async. The
//! schedule ([`super::schedule`]) gathers the stats and runs what
//! [`select`] returns.
//!
//! The packing is single-level and single-pass. A superfile already at
//! target size is done and never re-merged, unless enough of its rows are
//! deleted ([`RECLAIM_FULL_DELETED_PERCENT`]) to rewrite it without them.
//! Each candidate lands in **at most one** job, which is what lets the jobs
//! run independently. At most, not exactly: a candidate is dropped when it
//! is already at target size with few deletes or sealed by another
//! compactor, and a trailing group that clears no leg of the merge trigger
//! is left for a later pass. The
//! property the concurrent runner depends on is that no two jobs name the
//! same superfile, which [`prop_jobs_never_share_an_input`] pins.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashSet},
    mem,
};

use uuid::Uuid;

use crate::{
    config::CompactionSettings,
    superfile::{
        builder::{
            DECODE_BATCH_BYTES, DECODED_AHEAD_BYTES, DEFAULT_ROW_GROUP_ROWS, MERGE_COLUMN_BYTES,
            MERGE_DECODED_WINDOW_BYTES, MERGE_GATHERED_READ_BYTES, PARALLEL_MERGE_MAX_ROWS,
            PASS_FIELDS, REORDER_TERMS_PER_DOC, reorder_choice_bytes,
        },
        format::footer::ROW_GROUPS_ENCODED_TOGETHER,
        fts::sorted_merge::column_merge_bytes,
        vector::reservoir::training_rows_at_most,
    },
    supertable::manifest::{list::DrainedVersionRanges, listed_once},
};

/// Bytes in a mebibyte, the unit the settings are expressed in.
pub(super) const MIB: u64 = 1024 * 1024;

/// The most input bytes one merge takes under `cfg`: a compaction job's,
/// and a term-index fold's at optimize.
pub(crate) fn max_merge_input_bytes(cfg: &CompactionSettings) -> u64 {
    cfg.max_merge_input_mb.saturating_mul(MIB)
}

/// Bytes a full-text term is taken to hold, as no summary records term
/// lengths: a word of natural-language text. A table of longer tokens
/// holds more than its estimate counts for them.
const ASSUMED_TERM_BYTES: u64 = 8;

/// Bytes an indexed merge keeps per row of its output while it runs: the
/// survivor numbering of every input row, the document order it chooses,
/// that order's inverse, and each row's document length the order is
/// oriented by. A merge with no index carries its rows straight through
/// and keeps none of it.
pub(super) const INDEXED_MERGE_ROW_BYTES: u64 = 20;

/// What one column of an input file's footer takes held open by a merge:
/// its chunk metadata, its Arrow and Parquet schema nodes, and its entry in
/// the file's map to the table's columns. Measured at about 600 bytes on a
/// table of 2,900 mostly string columns, rounded up.
pub(crate) const INPUT_FOOTER_BYTES_PER_COLUMN: u64 = 1024;

/// Bytes a merge writing its rows in an order of its own (a vector-indexed
/// table's, whose cells order its rows) keeps per row beside
/// [`INDEXED_MERGE_ROW_BYTES`]. Each row's stable id, input and file row,
/// sorted to be looked up, is 25 bytes. The ids in the cells' order are 16
/// and each output row's input and file row 8. Rounded up.
pub(crate) const GATHERED_MERGE_ROW_BYTES: u64 = 56;

/// What one column chunk of an input takes in the footer a merge writing
/// its rows in an order of its own reads them through: its chunk metadata
/// and the offset index locating its pages, so that a row group's rows are
/// read without the pages around them. The merge holds this copy of every
/// input's footer from start to end. A few pages a chunk, rounded up.
pub(crate) const OFFSET_INDEXED_CHUNK_BYTES: u64 = 512;

/// What a merge of a table holds while it runs, and the most the planner
/// may give one merge.
///
/// A merge maps its inputs, and stages its output in a scratch file it maps
/// back for the commit; those pages are charged from start to finish, unless
/// the merge is [`Self::reclaimable`].
///
/// What it charges the connection budget is [`Self::charge`]. Its rows pass
/// through decoded, held in the row groups the body encoder encodes
/// together and in the batches decoded ahead of it, never more than
/// [`MERGE_DECODED_WINDOW_BYTES`] of them. A row is what its inputs' footers
/// say it decodes to ([`InputWidths::decoded_row`]), else the table's null
/// row plus its share of the stored bytes; a wide table's rows pass
/// [`PASS_FIELDS`] columns at a time, so only that share of a row is held.
/// Once its rows are written, a full-text merge merges its postings
/// ([`Self::postings_merge_bytes`]). Beside either, an indexed merge keeps
/// its reorder maps, and a full-text one chooses its document order first,
/// the larger of the two counted.
///
/// Beside its rows, a merge keeps a writer and a decoder for each column it
/// writes at once: every column of a narrow table, [`PASS_FIELDS`] of a
/// wide one however wide, [`MERGE_COLUMN_BYTES`] each. These and its
/// inputs' footers it holds uncharged.
///
/// A merge writing its rows in an order of its own, a vector-indexed
/// table's, keeps more. It holds a pass's input rows as it reads them, up
/// to [`MERGE_GATHERED_READ_BYTES`], and the order and each row's place in
/// its input ([`GATHERED_MERGE_ROW_BYTES`] a row). It reads every input
/// through a footer with an offset index, one [`OFFSET_INDEXED_CHUNK_BYTES`]
/// for each column of each input row group, uncharged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MergeMemory {
    /// What one row of the table decodes to at the least
    /// (`null_row_bytes` of its scalar schema).
    pub(crate) row_bytes: u64,
    /// Top-level fields of the table's scalar schema: the columns a merge
    /// writes, [`PASS_FIELDS`] at a time.
    pub(crate) fields: u64,
    /// Whether merges keep per-row bookkeeping: the table has an index.
    pub(crate) indexed: bool,
    /// Whether merges choose a document order for the table's full-text
    /// columns: the table has one.
    pub(crate) fts: bool,
    /// Whether merges write their rows in an order of their own, the one
    /// the cells of a vector index give: the table has a vector index.
    pub(crate) gathered: bool,
    /// Bytes of one full-precision vector of the table's widest vector
    /// column, 0 with none: what each row a cell trains on takes.
    pub(crate) training_row_bytes: u64,
    /// Whether a merge's inputs and output are read and written through
    /// mapped files, a cell at a time: the host takes those pages back when
    /// it needs them, so they are not charged.
    pub(crate) reclaimable: bool,
    /// The most one planned merge may be expected to hold: what the host
    /// can give a merge. `None` where it cannot be read, which never
    /// bounds a job.
    pub(crate) limit: Option<u64>,
}

/// What the inputs of one merge tell its estimate beyond the manifest's
/// sizes, read at admission from their footers and summaries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct InputWidths {
    /// The most a row of any input decodes to, as the merge sizes its
    /// decoded batches by it. `None` where no footer was read.
    pub(crate) decoded_row: Option<u64>,
    /// Tokens the inputs' full-text columns hold. `None` where unknown.
    pub(crate) fts_tokens: Option<u64>,
    /// Distinct terms the inputs' full-text columns hold, a term counted
    /// once for each input holding it. `None` where unknown.
    pub(crate) fts_terms: Option<u64>,
    /// Rows the inputs hold, deleted ones among them, as the merge maps
    /// each of them. `None` where unknown, taken as the merge's live rows.
    pub(crate) input_rows: Option<u64>,
}

impl MergeMemory {
    /// What a merge of `inputs` input files, `input_bytes` stored over
    /// `input_rows` rows, writing `output_bytes` over the `live_docs` of them
    /// left, is expected to hold once it is running: its mapped inputs and output, what it charges to the
    /// connection budget ([`Self::charge`]), and its column writers and
    /// input footers, which it holds uncharged. The host reading, not this,
    /// is what finally bounds how many run at once.
    pub(crate) fn footprint(
        &self,
        input_bytes: u64,
        output_bytes: u64,
        live_docs: u64,
        input_rows: u64,
        inputs: usize,
    ) -> u64 {
        let columns = match live_docs {
            0 => 0,
            _ => self
                .fields
                .min(PASS_FIELDS as u64)
                .saturating_mul(MERGE_COLUMN_BYTES),
        };
        let files = match self.reclaimable {
            true => 0,
            false => input_bytes.saturating_add(output_bytes),
        };
        files
            .saturating_add(self.charge(
                live_docs,
                inputs,
                input_bytes,
                None,
                InputWidths {
                    input_rows: Some(input_rows),
                    ..InputWidths::default()
                },
            ))
            .saturating_add(columns)
            .saturating_add(self.training(live_docs))
            .saturating_add(self.input_footers(inputs))
            .saturating_add(self.offset_indexed_footers(live_docs, inputs))
    }

    /// What `job`'s merge is expected to charge to the connection budget
    /// at its peak ([`Self::charge`]).
    pub(crate) fn admission_charge(&self, job: &CompactionJob, widths: InputWidths) -> u64 {
        self.charge(
            job.live_docs,
            job.inputs.len(),
            job.input_bytes,
            job.merge_input_mb,
            widths,
        )
    }

    /// The part of `job`'s [`Self::admission_charge`] for the batches the
    /// decoder may hold ahead ([`Self::decoded_ahead`]): it holds them only
    /// as far as the encoder lags, so a merge may peak short of its estimate
    /// by up to this much.
    #[cfg(test)]
    pub(crate) fn admission_ahead(&self, job: &CompactionJob, widths: InputWidths) -> u64 {
        let row = self.pass_row(job.live_docs, job.input_bytes, widths);
        self.decoded_ahead(job.live_docs, row)
    }

    /// What a merge of `live_docs` rows from `inputs` files, `input_bytes`
    /// stored, given `merge_input_mb`, charges at its peak: the rows it
    /// holds decoded ([`Self::decoded_rows_held`]), or once they are
    /// written what merging its postings holds
    /// ([`Self::postings_merge_bytes`]), beside what it keeps per row
    /// ([`Self::kept_beside_rows`]). Built from the sites that charge,
    /// with no factor fitted to a measurement. Posting density adds to a
    /// full-text merge as it encodes its postings, in its encoded batches
    /// and its workers' buffers, which this does not model, and its terms'
    /// lengths are assumed.
    pub(crate) fn charge(
        &self,
        live_docs: u64,
        inputs: usize,
        input_bytes: u64,
        merge_input_mb: Option<u64>,
        widths: InputWidths,
    ) -> u64 {
        if live_docs == 0 {
            return 0;
        }
        let row = self.pass_row(live_docs, input_bytes, widths);
        // The decoded rows are given back once written, before the
        // postings are merged.
        self.decoded_rows_held(live_docs, row)
            .max(self.postings_merge_bytes(live_docs, widths))
            .saturating_add(self.kept_beside_rows(live_docs, inputs, row, merge_input_mb, widths))
    }

    /// What a row of `stored` bytes over `rows` rows decodes to, as the
    /// manifest guesses it without a footer: the table's null row plus the
    /// row's share of the stored bytes.
    pub(crate) fn manifest_row(&self, stored: u64, rows: u64) -> u64 {
        self.row_bytes.saturating_add(stored / rows.max(1))
    }

    /// What a merge holds of a row at once. A row decodes to
    /// `widths.decoded_row`, else to the table's null row plus its share of
    /// the stored bytes, shared over every stored row, deleted ones among
    /// them ([`InputWidths::input_rows`]); a wide table's rows pass
    /// [`PASS_FIELDS`] columns at a time, so only that share of one is held.
    fn pass_row(&self, live_docs: u64, input_bytes: u64, widths: InputWidths) -> u64 {
        let rows = widths.input_rows.unwrap_or(live_docs);
        let row = widths
            .decoded_row
            .unwrap_or_else(|| self.manifest_row(input_bytes, rows));
        let fields = self.fields.max(1);
        (u128::from(row) * u128::from(fields.min(PASS_FIELDS as u64)) / u128::from(fields)) as u64
    }

    /// The rows a merge holds decoded, `row` bytes each, within the decoded
    /// window: the row groups the body encoder holds to encode together,
    /// and the batches decoded ahead of it. The decoder runs ahead across
    /// inputs until it holds [`DECODED_AHEAD_BYTES`], and one batch past it,
    /// so how much it holds depends on how far the encoder lags: up to every
    /// row of the merge, however many inputs they come from.
    fn decoded_rows_held(&self, live_docs: u64, row: u64) -> u64 {
        // Charged by `PlannedBodyEncoder` and `ParquetBodyEncoder`.
        let encoding = live_docs
            .min((ROW_GROUPS_ENCODED_TOGETHER * DEFAULT_ROW_GROUP_ROWS) as u64)
            .saturating_mul(row);
        encoding
            .saturating_add(self.decoded_ahead(live_docs, row))
            .min(MERGE_DECODED_WINDOW_BYTES)
    }

    /// The batches of `live_docs` rows, `row` bytes each, the decoder may
    /// hold ahead of the encoder, charged by `DecodedBytes` at the most it
    /// has held: every row, up to its bound and one batch past it.
    fn decoded_ahead(&self, live_docs: u64, row: u64) -> u64 {
        live_docs
            .saturating_mul(row)
            .min(DECODED_AHEAD_BYTES.saturating_add(DECODE_BATCH_BYTES))
    }

    /// What a merge of `live_docs` rows from `inputs` files keeps beside its
    /// decoded rows, `row` bytes each. An indexed merge keeps its reorder
    /// maps, and a full-text one chooses its document order first; the two
    /// are never held at once, so the larger counts. The order maps every
    /// input row ([`InputWidths::input_rows`]), and `widths.fts_tokens`
    /// stands in for the postings it groups by, [`REORDER_TERMS_PER_DOC`] a
    /// row where unknown. A merge writing its rows in its vector index's
    /// order keeps that order and its reads besides.
    fn kept_beside_rows(
        &self,
        live_docs: u64,
        inputs: usize,
        row: u64,
        merge_input_mb: Option<u64>,
        widths: InputWidths,
    ) -> u64 {
        // The maps `SuperfileBuilder::merge_rows_to` charges once the order
        // is chosen.
        let bookkeeping = match self.indexed {
            true => live_docs.saturating_mul(INDEXED_MERGE_ROW_BYTES),
            false => 0,
        };
        // `merge_doc_order`'s maps held throughout and one run's slots.
        let order = match self.fts {
            true => reorder_choice_bytes(
                live_docs,
                widths.input_rows.unwrap_or(live_docs),
                inputs,
                widths
                    .fts_tokens
                    .unwrap_or_else(|| live_docs.saturating_mul(REORDER_TERMS_PER_DOC as u64)),
                merge_input_mb,
            ),
            false => 0,
        };
        bookkeeping
            .max(order)
            .saturating_add(self.gathered_bytes(live_docs, row))
    }

    /// What a full-text merge holds as it merges its inputs' postings, the
    /// order it chose still held beside it ([`column_merge_bytes`]): a
    /// remap of its input rows and every term walked off the inputs'
    /// dictionaries, their tokens standing in where their terms are
    /// unknown, [`ASSUMED_TERM_BYTES`] each. With neither known, as when
    /// planning from the manifest's sizes alone, it counts nothing: a
    /// guess per row would count every token as a distinct term, far past
    /// what inputs of many rows hold, and the decoded rows stand instead.
    fn postings_merge_bytes(&self, live_docs: u64, widths: InputWidths) -> u64 {
        if !self.fts {
            return 0;
        }
        let Some(terms) = widths.fts_terms.or(widths.fts_tokens) else {
            return 0;
        };
        column_merge_bytes(
            widths.input_rows.unwrap_or(live_docs),
            terms,
            ASSUMED_TERM_BYTES,
        )
    }

    /// What a merge writing its rows in its vector index's order keeps:
    /// the order and each row's place ([`GATHERED_MERGE_ROW_BYTES`] a row),
    /// and a pass's input rows as it reads them, `row` bytes each, up to
    /// [`MERGE_GATHERED_READ_BYTES`].
    fn gathered_bytes(&self, live_docs: u64, row: u64) -> u64 {
        if !self.gathered {
            return 0;
        }
        // The order, and the rows `SuperfileBuilder::copy_gathered_pass`
        // charges.
        live_docs
            .saturating_mul(GATHERED_MERGE_ROW_BYTES)
            .saturating_add(live_docs.saturating_mul(row).min(MERGE_GATHERED_READ_BYTES))
    }

    /// What a merge writing its rows in its vector index's order holds,
    /// uncharged, of its inputs' footers: a column chunk of offset index
    /// ([`OFFSET_INDEXED_CHUNK_BYTES`]) for each column of each input row
    /// group.
    fn offset_indexed_footers(&self, live_docs: u64, inputs: usize) -> u64 {
        if !self.gathered || live_docs == 0 {
            return 0;
        }
        // Each input holds at most a row group more than its rows fill.
        let row_groups = live_docs
            .div_ceil(DEFAULT_ROW_GROUP_ROWS as u64)
            .saturating_add(inputs as u64);
        row_groups
            .saturating_mul(self.fields)
            .saturating_mul(OFFSET_INDEXED_CHUNK_BYTES)
    }

    /// What the rows a merge of `live_docs` rows trains its cells on take.
    /// Its cells train together, up to [`PARALLEL_MERGE_MAX_ROWS`] rows of
    /// them at once.
    fn training(&self, live_docs: u64) -> u64 {
        let rows = live_docs.min(PARALLEL_MERGE_MAX_ROWS as u64) as usize;
        (training_rows_at_most(rows) as u64).saturating_mul(self.training_row_bytes)
    }

    /// What the footers of `inputs` input files take while a merge holds
    /// them open: each input's parsed footer and Arrow schema, and its map
    /// to the table's columns, [`INPUT_FOOTER_BYTES_PER_COLUMN`] a column.
    /// A merge opens every input as it starts and holds it to its end, so
    /// on a wide table a merge of many small inputs holds this much beside
    /// its rows.
    fn input_footers(&self, inputs: usize) -> u64 {
        (inputs as u64)
            .saturating_mul(self.fields)
            .saturating_mul(INPUT_FOOTER_BYTES_PER_COLUMN)
    }

    /// Whether a merge of that shape is within [`Self::limit`]: its
    /// footprint, what the runner charges it at admission.
    fn admits(
        &self,
        input_bytes: u64,
        output_bytes: u64,
        live_docs: u64,
        input_rows: u64,
        inputs: usize,
    ) -> bool {
        self.limit.is_none_or(|limit| {
            self.footprint(input_bytes, output_bytes, live_docs, input_rows, inputs) <= limit
        })
    }
}

/// Stats for one superfile. The caller fills these in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuperfileStats {
    pub superfile_id: Uuid,
    /// Partition it belongs to.
    /// never merge across partitions.
    pub partition_key: Vec<u8>,
    pub size_bytes: u64,
    pub n_docs: u64,
    pub tombstoned_docs: u64,
    /// The smallest document id the superfile holds: the key compaction
    /// packs neighbours by, so merged outputs keep the disjoint, monotone
    /// id ranges ingest gave their inputs.
    pub id_min: i128,
    /// Already owned by another compaction so skip it.
    pub sealed_by_other: bool,
    /// Commit version the superfile was born at. A merged superfile carries
    /// the OLDEST input's `birth_version`, so user-table merge jobs must
    /// never mix inputs from opposite sides of the hidden drain watermark
    /// (see [`split_stats_by_drain_state`]).
    pub birth_version: u64,
    /// Whether the file holds some column in a type other than the
    /// table's. Such a file is rewritten by the next compaction whatever
    /// its size or fill, alone if need be, so a type change converges.
    pub stale_type: bool,
}

impl SuperfileStats {
    fn live_docs(&self) -> u64 {
        self.n_docs.saturating_sub(self.tombstoned_docs)
    }

    /// Bytes left after dropping deleted rows.
    fn live_bytes(&self) -> u64 {
        if self.n_docs == 0 {
            return 0;
        }
        (self.size_bytes as u128 * self.live_docs() as u128 / self.n_docs as u128) as u64
    }
}

/// Split merge candidates into the groups a merge may draw from, leaving
/// out what no merge may touch: inputs whose `birth_version` the hidden
/// index has already drained, and every other undrained input. The sources
/// of the drain in progress (`pending_epoch`, by id) are in neither, so they
/// are not merged at all until that drain finishes.
///
/// A merged superfile is stamped with the OLDEST input `birth_version` (see
/// `run_compaction_job`), and the drain marks versions drained, not
/// superfiles:
///
/// - a job mixing drained and undrained inputs would inherit a drained
///   version, and the drain's `!drained.contains(birth_version)` filter
///   would skip it, so the undrained inputs' vectors would never enter the
///   hidden index (a permanent recall hole);
/// - a job mixing the drain in progress with later inputs would inherit a
///   version that drain is about to mark drained, though it drains only its
///   own sources, with the same result for the later inputs;
/// - a job merging the drain in progress's own sources would remove them
///   from the manifest, and a resumed drain looks each of its sources up
///   there by id: it would fail on every attempt and never finish.
///
/// Merging within either group is safe: all-drained stays drained, and the
/// rest keep an undrained version and are drained as one source.
pub(super) fn split_stats_by_drain_state(
    stats: Vec<SuperfileStats>,
    drained: &DrainedVersionRanges,
    pending_epoch: &HashSet<Uuid>,
) -> [Vec<SuperfileStats>; 2] {
    let mut groups: [Vec<SuperfileStats>; 2] = Default::default();
    for s in stats {
        if pending_epoch.contains(&s.superfile_id) {
            continue;
        }
        let group = usize::from(!drained.contains(s.birth_version));
        groups[group].push(s);
    }
    groups
}

/// A set of superfiles to merge into one new superfile.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompactionJob {
    pub partition_key: Vec<u8>,
    pub inputs: Vec<Uuid>,
    /// Estimated size of the merged superfile.
    pub estimated_output_bytes: u64,
    /// Bytes of the inputs as stored. A merge maps every input whole and
    /// holds the mapping until it finishes, so its pages are charged to it
    /// from the moment it is admitted.
    pub input_bytes: u64,
    /// Rows the output will carry: the inputs' rows less their tombstones.
    /// An indexed merge keeps per-row bookkeeping for them.
    pub live_docs: u64,
    /// Rows the inputs hold, deleted ones among them, which share
    /// `input_bytes`. `None` for a job no compaction run planned, whose
    /// rows are taken as `live_docs`.
    pub input_rows: Option<u64>,
    /// Each input's rows less its tombstones, in `inputs`' order, so a job
    /// cut to some of its inputs carries theirs. Empty for a job no
    /// compaction run planned, whose inputs share `live_docs` by their rows.
    pub input_live_docs: Vec<u64>,
    /// Memory this job may use, in MiB, from the settings the run was given.
    /// Carried on the job because the planner is where those settings are in
    /// scope; the merge reads it rather than the global configuration, so a
    /// caller that raises the budget reorders more documents together.
    ///
    /// `None` for a job no compaction run planned, which takes the
    /// configured value because there is no other.
    pub merge_input_mb: Option<u64>,
}

/// Plan compaction: pack each partition's small superfiles into
/// as many target-sized jobs as they fill. Leftovers that can't
/// reach the floor are left for next time. Each `superfile_id` must appear
/// once: `compact_one_table` drops repeats with [`listed_once`] before the
/// drain-watermark split.
#[cfg(test)]
pub fn select(superfiles: &[SuperfileStats], cfg: &CompactionSettings) -> Vec<CompactionJob> {
    select_within(superfiles, cfg, &MergeMemory::default())
}

/// [`select`], with no job of more than one input planned past what
/// `memory` admits: a merge expected to hold more than the host can give
/// it is cut where its inputs reach that, as a job is cut at the target
/// size. One stale-typed superfile that alone exceeds it still starts a
/// job, which is what lets a stale-typed file be rewritten on any host; one
/// rewritten only to drop its deleted rows does not.
pub(crate) fn select_within(
    superfiles: &[SuperfileStats],
    cfg: &CompactionSettings,
    memory: &MergeMemory,
) -> Vec<CompactionJob> {
    debug_assert_eq!(
        listed_once(superfiles, |s| s.superfile_id).count(),
        superfiles.len(),
        "select was given a superfile_id twice"
    );

    let target_bytes = cfg.target_superfile_size_mb.saturating_mul(MIB);
    // Size leg of the merge trigger: a job's combined live bytes must reach this
    // fraction of the target. The count leg (`min_superfiles_for_merge`) fires
    // independently, so a partition fragmented into many tiny superfiles still
    // consolidates even when it sits far below this floor.
    let min_output_bytes =
        (target_bytes as u128 * cfg.min_fill_percent.clamp(0, 100) as u128 / 100) as u64;
    // Count leg: merge once a partition has this many sub-target superfiles.
    // Clamped to >= 2 — merging fewer than two inputs is a no-op rewrite, so a
    // misconfigured smaller value is raised rather than rejected.
    let min_superfiles_for_merge = cfg.min_superfiles_for_merge.max(2) as usize;
    let max_input_bytes = max_merge_input_bytes(cfg);

    let mut by_partition: BTreeMap<&[u8], Vec<&SuperfileStats>> = BTreeMap::new();
    for s in superfiles {
        by_partition.entry(&s.partition_key).or_default().push(s);
    }

    let mut jobs = Vec::new();
    for (key, segs) in by_partition {
        pack_partition(
            key,
            segs,
            target_bytes,
            min_output_bytes,
            min_superfiles_for_merge,
            max_input_bytes,
            memory,
            &mut jobs,
        );
    }
    jobs
}

/// A superfile at least this share deleted is rewritten by the next pass
/// whatever its neighbours amount to: packing by id would otherwise leave
/// it waiting for neighbours that may never fill a job, and the space its
/// deleted rows hold with it.
const RECLAIM_DELETED_PERCENT: u64 = 50;

/// A full superfile (see [`is_full`]) is rewritten without its deleted rows,
/// alone if no neighbour joins it, once this share is deleted. It is lower
/// than [`RECLAIM_DELETED_PERCENT`] because a full file has little room left
/// for a merge to take it in, so its deleted rows would otherwise stay.
const RECLAIM_FULL_DELETED_PERCENT: u64 = 20;

/// Whether `s` already meets the fill floor a merge packs to, so no merge
/// grows it. Judged by the bytes the file holds, deleted rows included, so a
/// file a burst of deletes took far below the floor between passes still
/// counts, and a target-sized file rewritten at
/// [`RECLAIM_FULL_DELETED_PERCENT`] is still full under the default 80% floor.
fn is_full(s: &SuperfileStats, full_bytes: u64) -> bool {
    s.size_bytes >= full_bytes
}

/// Whether at least `percent` of `s`'s rows are deleted.
fn deleted_at_least(s: &SuperfileStats, percent: u64) -> bool {
    s.tombstoned_docs as u128 * 100 >= s.n_docs.max(1) as u128 * percent as u128
}

/// Whether enough of `s`'s rows are deleted that a job holding it runs
/// however small: [`RECLAIM_FULL_DELETED_PERCENT`] for a full file,
/// [`RECLAIM_DELETED_PERCENT`] otherwise.
fn reclaim_due(s: &SuperfileStats, full_bytes: u64) -> bool {
    let percent = match is_full(s, full_bytes) {
        true => RECLAIM_FULL_DELETED_PERCENT,
        false => RECLAIM_DELETED_PERCENT,
    };
    deleted_at_least(s, percent)
}

/// Whether `s` is rewritten on its own when no neighbour joins it: it is
/// full, deleted enough, and one merge can take it, within the input cap and
/// the memory a merge is given.
fn reclaims_alone(
    s: &SuperfileStats,
    full_bytes: u64,
    max_input_bytes: u64,
    memory: &MergeMemory,
) -> bool {
    is_full(s, full_bytes)
        && reclaim_due(s, full_bytes)
        && PendingJob::default().admits(s, max_input_bytes, memory)
}

fn pack_partition(
    key: &[u8],
    segs: Vec<&SuperfileStats>,
    target_bytes: u64,
    min_output_bytes: u64,
    min_superfiles_for_merge: usize,
    max_input_bytes: u64,
    memory: &MergeMemory,
    jobs: &mut Vec<CompactionJob>,
) {
    // Exclude superfiles already at target size — they are done and
    // re-compacting them gains nothing — unless enough of their rows are
    // deleted to rewrite them without those, and one merge can take them.
    let full_bytes = min_output_bytes;
    let mut candidates: Vec<&SuperfileStats> = segs
        .into_iter()
        .filter(|s| {
            !s.sealed_by_other
                && (s.size_bytes < target_bytes
                    || s.stale_type
                    || reclaims_alone(s, full_bytes, max_input_bytes, memory))
        })
        .collect();

    // Neighbours by document id pack together: ingest gives each superfile
    // a contiguous id range disjoint from every other's, and a job over
    // adjacent ranges produces an output whose range is as disjoint and as
    // monotone as its inputs'. A ranked search profits from that — a
    // superfile whose best document can only tie the k-th score is skipped
    // when every id it holds is past the tied document's, which ranges
    // that do not interleave make the common case. Every sub-target
    // superfile is a candidate regardless; a deleted-heavy one no longer
    // leads the pass, and is instead rewritten with whatever neighbours
    // its job has gathered (see [`RECLAIM_DELETED_PERCENT`]).
    candidates.sort_by(|a, b| {
        a.id_min
            .cmp(&b.id_min)
            .then(a.superfile_id.cmp(&b.superfile_id))
    });

    // The same setting the packing limit was built from, back in the unit
    // the merge states it in.
    let merge_input_mb = Some(max_input_bytes / MIB);
    let mut pending = PendingJob::default();
    for s in candidates {
        if !pending.fits(s, target_bytes, max_input_bytes, memory) {
            pending.emit(
                key,
                min_output_bytes,
                min_superfiles_for_merge,
                merge_input_mb,
                jobs,
            );
        }
        let starts_job = pending.members.is_empty();
        pending.push(s, full_bytes);
        pending.reclaim_alone =
            starts_job && reclaims_alone(s, full_bytes, max_input_bytes, memory);
    }
    pending.emit(
        key,
        min_output_bytes,
        min_superfiles_for_merge,
        merge_input_mb,
        jobs,
    );
}

/// Size of the smallest size tier in [`select_size_tiered`]: shards below it
/// all share tier 0.
const SIZE_TIER_BASE_BYTES: u64 = MIB;

/// Superfiles of one size tier that [`select_size_tiered`] merges at once, and
/// how many times the size of the tier below each tier is.
const SIZE_TIER_FANOUT: u64 = 4;

/// How much a partition's other superfiles must hold, as a percentage of its
/// largest one, before [`select_size_tiered`] merges the whole partition.
const WHOLE_PARTITION_GROWTH_PERCENT: u64 = 50;

/// The most of the superfiles it is given, as a percentage of their bytes,
/// that one [`select_size_tiered`] merges as whole partitions. Partitions grow
/// at about the same rate and come due together; the rest wait for the next
/// pass, so no pass rewrites the table.
const WHOLE_PARTITIONS_PASS_PERCENT: u64 = 25;

/// Bytes of whole partitions one [`select_size_tiered`] may merge however
/// small the table: a table of this size is quick to rewrite.
const WHOLE_PARTITIONS_PASS_MIN_BYTES: u64 = 32 * 1024 * MIB;

/// The size tier of a shard of `size_bytes`: each tier is
/// [`SIZE_TIER_FANOUT`] times the size of the one below it.
fn size_tier(size_bytes: u64) -> u32 {
    let mut tier = 0;
    let mut ceiling = SIZE_TIER_BASE_BYTES.saturating_mul(SIZE_TIER_FANOUT);
    while size_bytes >= ceiling && ceiling < u64::MAX {
        tier += 1;
        ceiling = ceiling.saturating_mul(SIZE_TIER_FANOUT);
    }
    tier
}

/// What the superfiles beside a partition's largest one hold, as a percentage
/// of it.
fn growth_percent(shards: &[&SuperfileStats]) -> u64 {
    let sizes = shards.iter().map(|s| s.size_bytes);
    let largest = sizes.clone().max().unwrap_or(0);
    let beside = sizes.fold(0u64, u64::saturating_add) - largest;
    beside.saturating_mul(100) / largest.max(1)
}

/// One merge of all of `shards`, or `None` when it is more than one merge can
/// take.
fn whole_merge(
    shards: &[&SuperfileStats],
    max_input_bytes: u64,
    memory: &MergeMemory,
) -> Option<PendingJob> {
    let mut whole = PendingJob::default();
    for s in shards {
        if !whole.admits(s, max_input_bytes, memory) {
            return None;
        }
        whole.push(s, u64::MAX);
    }
    Some(whole)
}

/// The partitions to merge whole in this pass, each with its merge: those
/// grown by [`WHOLE_PARTITION_GROWTH_PERCENT`] that one merge can take, most
/// grown first, until the pass has its share of the bytes. The first is taken
/// whatever its size.
fn whole_partitions<'a>(
    by_partition: &BTreeMap<&'a [u8], Vec<&'a SuperfileStats>>,
    max_input_bytes: u64,
    memory: &MergeMemory,
) -> BTreeMap<&'a [u8], PendingJob> {
    let table_bytes: u64 = by_partition.values().flatten().map(|s| s.size_bytes).sum();
    let share = (table_bytes / 100)
        .saturating_mul(WHOLE_PARTITIONS_PASS_PERCENT)
        .max(WHOLE_PARTITIONS_PASS_MIN_BYTES);
    let mut due: Vec<(u64, &[u8], PendingJob)> = by_partition
        .iter()
        .filter(|(_, shards)| shards.len() > 1)
        .map(|(key, shards)| (growth_percent(shards), *key, shards))
        .filter(|(growth, _, _)| *growth >= WHOLE_PARTITION_GROWTH_PERCENT)
        .filter_map(|(growth, key, shards)| {
            Some((growth, key, whole_merge(shards, max_input_bytes, memory)?))
        })
        .collect();
    due.sort_by_key(|&(growth, key, _)| (Reverse(growth), key));
    let mut taken = 0u64;
    due.into_iter()
        .take_while(|(_, _, job)| {
            let fits = taken == 0 || taken.saturating_add(job.raw_bytes) <= share;
            taken = taken.saturating_add(job.raw_bytes);
            fits
        })
        .map(|(_, key, job)| (key, job))
        .collect()
}

/// Plan size-tiered compaction. A partition whose newer superfiles have grown
/// enough beside its largest one is merged whole, when one merge can take it,
/// so its overfull clusters are trained again over all their rows; a pass takes
/// a share of the partitions due (see [`whole_partitions`]). Otherwise,
/// within each partition, merge [`SIZE_TIER_FANOUT`] superfiles once that many
/// share a size tier (see [`size_tier`]), oldest ids first, with no target
/// size. A merge's output lands a tier or two up and merges again only once as
/// many peers join it there, so each row is rewritten about once per tier. A
/// superfile one merge cannot take is left as it is; one holding a column of a
/// type the table has moved on from is rewritten alone when no tier job takes
/// it. The input cap does not apply to
/// merges that work through mapped files ([`MergeMemory::reclaimable`]): only
/// the memory a merge is given bounds them. Jobs come largest first, so that
/// no large merge starts last and runs alone on its share of the threads.
pub(crate) fn select_size_tiered(
    superfiles: &[SuperfileStats],
    cfg: &CompactionSettings,
    memory: &MergeMemory,
) -> Vec<CompactionJob> {
    let merge_input_mb = Some(cfg.max_merge_input_mb);
    let max_input_bytes = match memory.reclaimable {
        true => u64::MAX,
        false => max_merge_input_bytes(cfg),
    };
    let mut by_partition: BTreeMap<&[u8], Vec<&SuperfileStats>> = BTreeMap::new();
    for s in superfiles.iter().filter(|s| !s.sealed_by_other) {
        by_partition.entry(&s.partition_key).or_default().push(s);
    }

    let mut jobs = Vec::new();
    let mut by_tier: BTreeMap<(&[u8], u32), Vec<&SuperfileStats>> = BTreeMap::new();
    for shards in by_partition.values_mut() {
        shards.sort_by_key(|s| (s.id_min, s.superfile_id));
    }
    let mut whole_now = whole_partitions(&by_partition, max_input_bytes, memory);
    for (key, shards) in by_partition {
        if let Some(mut whole) = whole_now.remove(key) {
            push_job(key, &mut whole, merge_input_mb, &mut jobs);
            continue;
        }
        for s in shards {
            if PendingJob::default().admits(s, max_input_bytes, memory) {
                by_tier
                    .entry((key, size_tier(s.size_bytes)))
                    .or_default()
                    .push(s);
            }
        }
    }

    for ((key, _), segs) in by_tier {
        let mut pending = PendingJob::default();
        let mut left: Vec<&SuperfileStats> = Vec::new();
        for s in segs {
            if !pending.admits(s, max_input_bytes, memory) {
                left.push(s);
                continue;
            }
            pending.push(s, u64::MAX);
            if pending.members.len() as u64 == SIZE_TIER_FANOUT {
                push_job(key, &mut pending, merge_input_mb, &mut jobs);
            }
        }
        // The tier's remainder waits for peers, except a stale-typed superfile,
        // which is rewritten alone so its type converges.
        let waiting: HashSet<Uuid> = pending.members.iter().copied().collect();
        for s in left.into_iter().chain(
            superfiles
                .iter()
                .filter(|s| waiting.contains(&s.superfile_id)),
        ) {
            if s.stale_type {
                let mut alone = PendingJob::default();
                alone.push(s, u64::MAX);
                push_job(key, &mut alone, merge_input_mb, &mut jobs);
            }
        }
    }
    jobs.sort_by_key(|job| Reverse(job.live_docs));
    jobs
}

/// Turn `pending`'s inputs into one job and reset it.
fn push_job(
    key: &[u8],
    pending: &mut PendingJob,
    merge_input_mb: Option<u64>,
    jobs: &mut Vec<CompactionJob>,
) {
    jobs.push(CompactionJob {
        partition_key: key.to_vec(),
        inputs: mem::take(&mut pending.members),
        input_live_docs: mem::take(&mut pending.member_live_docs),
        estimated_output_bytes: pending.live_bytes,
        input_bytes: pending.raw_bytes,
        live_docs: pending.live_docs,
        input_rows: Some(pending.raw_docs),
        merge_input_mb,
    });
    *pending = PendingJob::default();
}

#[derive(Default)]
struct PendingJob {
    /// The job's inputs, in the id order they were gathered in.
    members: Vec<Uuid>,
    /// Each input's live rows, in `members`' order.
    member_live_docs: Vec<u64>,
    live_bytes: u64,
    raw_bytes: u64,
    live_docs: u64,
    /// Rows the inputs hold, deleted ones among them.
    raw_docs: u64,
    /// Whether an input holds a column in a type the table has moved on
    /// from; the job then runs however small.
    stale_type: bool,
    /// Whether an input is deleted enough to be rewritten (see
    /// [`reclaim_due`]); the job then runs however small, to reclaim the
    /// space.
    reclaiming: bool,
    /// Whether the job's first input may be rewritten on its own (see
    /// [`reclaims_alone`]).
    reclaim_alone: bool,
}

impl PendingJob {
    fn fits(
        &self,
        s: &SuperfileStats,
        target_bytes: u64,
        max_input_bytes: u64,
        memory: &MergeMemory,
    ) -> bool {
        self.live_bytes + s.live_bytes() <= target_bytes && self.admits(s, max_input_bytes, memory)
    }

    /// Whether one merge can take `s` with the inputs it has: within the
    /// input cap and the memory a merge is given.
    fn admits(&self, s: &SuperfileStats, max_input_bytes: u64, memory: &MergeMemory) -> bool {
        self.raw_bytes + s.size_bytes <= max_input_bytes
            && memory.admits(
                self.raw_bytes + s.size_bytes,
                self.live_bytes + s.live_bytes(),
                self.live_docs + s.live_docs(),
                self.raw_docs + s.n_docs,
                self.members.len() + 1,
            )
    }

    fn push(&mut self, s: &SuperfileStats, full_bytes: u64) {
        self.raw_bytes += s.size_bytes;
        self.members.push(s.superfile_id);
        self.member_live_docs.push(s.live_docs());
        self.live_bytes += s.live_bytes();
        self.live_docs += s.live_docs();
        self.raw_docs += s.n_docs;
        self.stale_type |= s.stale_type;
        self.reclaiming |= reclaim_due(s, full_bytes);
    }

    /// Emit a CompactionJob when the pending inputs clear either leg of the
    /// merge trigger — size OR count:
    /// - size: `>= 2` inputs and live bytes reach `min_output_bytes`;
    /// - count: `>= min_superfiles_for_merge` inputs (already `>= 2`), which
    ///   fires even when the live bytes sit far below the size floor.
    ///
    /// A job holding a stale-typed input runs however small, one input
    /// included: the rewrite converges the type. One holding an input
    /// deleted enough runs however small too, one input included when it is
    /// full and one merge can take it: the rewrite reclaims the deleted rows'
    /// space.
    fn emit(
        &mut self,
        key: &[u8],
        min_output_bytes: u64,
        min_superfiles_for_merge: usize,
        merge_input_mb: Option<u64>,
        jobs: &mut Vec<CompactionJob>,
    ) {
        let size_ready = self.members.len() >= 2 && self.live_bytes >= min_output_bytes;
        let count_ready = self.members.len() >= min_superfiles_for_merge;
        let converging = self.stale_type && !self.members.is_empty();
        let reclaiming = match self.members.len() {
            0 => false,
            1 => self.reclaim_alone,
            _ => self.reclaiming,
        };
        if size_ready || count_ready || converging || reclaiming {
            // Inputs merge in id order, which is ingest order and does not
            // depend on how ingest cut the rows into superfiles.
            jobs.push(CompactionJob {
                partition_key: key.to_vec(),
                inputs: mem::take(&mut self.members),
                input_live_docs: mem::take(&mut self.member_live_docs),
                estimated_output_bytes: self.live_bytes,
                input_bytes: self.raw_bytes,
                live_docs: self.live_docs,
                input_rows: Some(self.raw_docs),
                merge_input_mb,
            });
        }
        *self = PendingJob::default();
    }
}

#[cfg(test)]
pub(in crate::supertable::optimize::compact) mod tests {
    use std::{
        collections::{HashMap, HashSet},
        slice::from_ref,
    };

    use proptest::{bool::weighted, option::of as optional, prelude::*};
    use uuid::Uuid;

    use super::*;
    use crate::{
        config::CompactionSettings, superfile::builder::REORDER_MIN_DOCS,
        supertable::optimize::compact::expected_merge_footprint,
    };

    pub(in crate::supertable::optimize::compact) fn mib(n: u64) -> u64 {
        n * MIB
    }

    pub(in crate::supertable::optimize::compact) fn seg(
        id: u128,
        size_mib: u64,
        n_docs: u64,
        tombstoned: u64,
    ) -> SuperfileStats {
        SuperfileStats {
            superfile_id: Uuid::from_u128(id),
            partition_key: Vec::new(),
            size_bytes: mib(size_mib),
            n_docs,
            tombstoned_docs: tombstoned,
            id_min: id as i128,
            sealed_by_other: false,
            birth_version: 0,
            stale_type: false,
        }
    }

    /// The rows `job`'s inputs hold among `stats`, deleted ones among them.
    fn stored_rows(stats: &[SuperfileStats], job: &CompactionJob) -> u64 {
        stats
            .iter()
            .filter(|s| job.inputs.contains(&s.superfile_id))
            .map(|s| s.n_docs)
            .sum()
    }

    /// Each job carries the memory budget of the run that planned it, so the
    /// merge sizes its reordering from the settings the caller passed rather
    /// than from the configured default.
    #[test]
    fn a_job_carries_the_budget_of_the_run_that_planned_it() {
        let stats = vec![seg(1, 1, 1000, 0), seg(2, 1, 1000, 0)];
        for mb in [512u64, 3072, 16_384] {
            let cfg = CompactionSettings {
                max_merge_input_mb: mb,
                // Two fragments are enough to plan on, so the job exists to
                // be inspected whatever the budget is.
                min_superfiles_for_merge: 2,
                ..CompactionSettings::default()
            };
            let jobs = select(&stats, &cfg);
            assert!(!jobs.is_empty(), "{mb} MiB should still plan a job");
            for job in &jobs {
                assert_eq!(
                    job.merge_input_mb,
                    Some(mb),
                    "a job planned at {mb} MiB should carry it"
                );
            }
        }
    }

    /// Rows of each input of the skewed-deletes planner test.
    const SKEWED_ROWS: u64 = 1_000;
    /// What the skewed-deletes test deletes of its inputs: most of some,
    /// none of others.
    const SKEWED_DELETES: [u64; 3] = [950, 0, 950];

    /// A planned job carries each input's own live rows beside their sum,
    /// so a cut of it keeps what its inputs hold however unevenly deleted.
    #[test]
    fn a_job_carries_each_inputs_live_rows() {
        let stats: Vec<SuperfileStats> = (1..)
            .zip(SKEWED_DELETES)
            .map(|(id, deleted)| seg(id, 1, SKEWED_ROWS, deleted))
            .collect();
        let cfg = CompactionSettings {
            min_superfiles_for_merge: SKEWED_DELETES.len() as u64,
            ..CompactionSettings::default()
        };
        let jobs = select(&stats, &cfg);
        assert_eq!(jobs.len(), 1, "guard: one job of every input");
        let live: Vec<u64> = SKEWED_DELETES.iter().map(|d| SKEWED_ROWS - d).collect();
        assert_eq!(jobs[0].input_live_docs, live);
        assert_eq!(jobs[0].live_docs, live.iter().sum::<u64>());
    }

    /// Two mergeable fragments on opposite sides of the drain watermark must
    /// land in different selection groups: a single mixed job would stamp the
    /// merged superfile with the drained input's (older) `birth_version` and
    /// the drain would skip the undrained rows forever.
    #[test]
    fn drain_watermark_partition_never_mixes_drained_and_undrained() {
        // Watermark: versions 0..=10 drained.
        let drained = DrainedVersionRanges::from_intervals(vec![(0, 10)]).expect("valid intervals");
        let mut a = seg(1, 1, 1000, 0);
        a.birth_version = 5; // drained
        let mut b = seg(2, 1, 1000, 0);
        b.birth_version = 20; // undrained
        let mut c = seg(3, 1, 1000, 0);
        c.birth_version = 21; // undrained

        // Sanity: without the watermark split, selection would happily merge
        // all three into one job — the exact F1 hazard.
        let all = vec![a.clone(), b.clone(), c.clone()];
        let cfg = CompactionSettings {
            target_superfile_size_mb: 2048,
            min_fill_percent: 0,
            ..CompactionSettings::default()
        };
        let mixed = select(&all, &cfg);
        assert_eq!(mixed.len(), 1);
        assert_eq!(mixed[0].inputs.len(), 3, "guard: unsplit selection mixes");

        let [drained_side, undrained_side] =
            split_stats_by_drain_state(all, &drained, &HashSet::new());
        assert_eq!(
            drained_side
                .iter()
                .map(|s| s.superfile_id)
                .collect::<Vec<_>>(),
            vec![Uuid::from_u128(1)]
        );
        assert_eq!(undrained_side.len(), 2);
        // Group-wise selection: the drained side alone can't merge (one
        // input); the undrained side merges its two fragments.
        assert!(select(&drained_side, &cfg).is_empty());
        let jobs = select(&undrained_side, &cfg);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs.len(), 2);
        assert!(
            !jobs[0].inputs.contains(&Uuid::from_u128(1)),
            "undrained job must not contain the drained input"
        );
    }

    #[test]
    fn the_drain_in_progress_is_left_out_of_every_merge() {
        let drained = DrainedVersionRanges::from_intervals(vec![(0, 10)]).expect("ranges");
        let at = |id: u128, version: u64| {
            let mut s = seg(id, 1, 1000, 0);
            s.birth_version = version;
            s
        };
        // 1 is drained, 2 and 3 are sources of the drain in progress, 4 and 5
        // were committed after it started.
        let all = vec![at(1, 5), at(2, 20), at(3, 21), at(4, 22), at(5, 23)];
        let pending: HashSet<Uuid> = [2, 3].into_iter().map(Uuid::from_u128).collect();
        let ids = |group: &[SuperfileStats]| -> Vec<u128> {
            group.iter().map(|s| s.superfile_id.as_u128()).collect()
        };
        let [drained_side, rest] = split_stats_by_drain_state(all, &drained, &pending);
        assert_eq!(ids(&drained_side), vec![1]);
        assert_eq!(
            ids(&rest),
            vec![4, 5],
            "the drain's own sources are in no group"
        );

        let cfg = CompactionSettings {
            target_superfile_size_mb: 2048,
            min_fill_percent: 0,
            ..CompactionSettings::default()
        };
        let jobs = select(&rest, &cfg);
        assert_eq!(jobs.len(), 1);
        let mut inputs: Vec<u128> = jobs[0].inputs.iter().map(|id| id.as_u128()).collect();
        inputs.sort_unstable();
        assert_eq!(inputs, vec![4, 5]);
    }

    pub(in crate::supertable::optimize::compact) fn default_cfg() -> CompactionSettings {
        CompactionSettings::default() // 1 GiB target, 80% floor
    }

    #[test]
    fn listed_once_keeps_the_first_copy_of_each_id() {
        // Superfile 1 listed at versions 5 and 9, superfile 2 once.
        //  - the repeat is dropped, so the plan holds each superfile once.
        //  - the kept copy is the earlier one, at version 5, so a merge of it
        //    inherits the earlier `birth_version`.
        let mut first = seg(1, 1, 1000, 0);
        first.birth_version = 5;
        let mut repeat = seg(1, 1, 1000, 0);
        repeat.birth_version = 9;
        let other = seg(2, 1, 1000, 0);
        let kept: Vec<SuperfileStats> =
            listed_once(vec![first.clone(), repeat, other.clone()], |s| {
                s.superfile_id
            })
            .collect();
        assert_eq!(kept, vec![first, other]);
    }

    /// Size of a shard large enough that the tier tests' small ones do not
    /// make their partition due for a whole merge.
    const LARGE_SHARD_MIB: u64 = 1000;

    #[test]
    fn size_tier_grows_by_the_fanout() {
        assert_eq!(size_tier(0), 0);
        assert_eq!(size_tier(mib(3)), 0);
        assert_eq!(size_tier(mib(4)), 1);
        assert_eq!(size_tier(mib(15)), 1);
        assert_eq!(size_tier(mib(16)), 2);
        assert_eq!(size_tier(u64::MAX), 21);
    }

    #[test]
    fn size_tiered_merges_only_full_tiers() {
        // Five small shards and three mid-sized ones: one job of the four
        // oldest small shards; the fifth and the mid tier wait for peers.
        let mut segs: Vec<SuperfileStats> = (0..5).map(|i| seg(i, 2, 100, 0)).collect();
        segs.extend((5..8).map(|i| seg(i, 8, 400, 0)));
        segs.push(seg(8, LARGE_SHARD_MIB, 10_000, 0));
        let jobs = select_size_tiered(&segs, &default_cfg(), &MergeMemory::default());
        assert_eq!(jobs.len(), 1);
        let want: Vec<Uuid> = (0..4).map(Uuid::from_u128).collect();
        assert_eq!(jobs[0].inputs, want);
    }

    #[test]
    fn size_tiered_merges_shards_past_the_target() {
        // Four shards each over a 64 MiB target still merge beside a larger one:
        // tiers have no target size.
        let cfg = CompactionSettings {
            target_superfile_size_mb: 64,
            ..default_cfg()
        };
        let mut segs: Vec<SuperfileStats> = (0..4).map(|i| seg(i, 100, 1000, 0)).collect();
        segs.push(seg(4, LARGE_SHARD_MIB, 10_000, 0));
        let jobs = select_size_tiered(&segs, &cfg, &MergeMemory::default());
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs.len(), 4);
    }

    #[test]
    fn size_tiered_keeps_partitions_apart() {
        // Three small shards beside a large one, and a fourth in another
        // partition: no tier is full and neither partition has grown.
        let mut segs: Vec<SuperfileStats> = (0..4).map(|i| seg(i, 2, 100, 0)).collect();
        segs[3].partition_key = vec![1];
        segs.push(seg(4, LARGE_SHARD_MIB, 10_000, 0));
        let jobs = select_size_tiered(&segs, &default_cfg(), &MergeMemory::default());
        assert!(jobs.is_empty());
    }

    #[test]
    fn a_partition_is_merged_whole_once_it_has_grown_by_half() {
        let plan = |added_mib: u64, cfg: &CompactionSettings| {
            let segs = [
                seg(0, LARGE_SHARD_MIB, 10_000, 0),
                seg(1, added_mib, 1_000, 0),
            ];
            select_size_tiered(&segs, cfg, &MergeMemory::default())
        };
        assert!(plan(LARGE_SHARD_MIB / 2 - 1, &default_cfg()).is_empty());
        let jobs = plan(LARGE_SHARD_MIB / 2, &default_cfg());
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs, vec![Uuid::from_u128(0), Uuid::from_u128(1)]);

        // More than one merge can take: nothing to do until a tier fills.
        let small_merges = CompactionSettings {
            max_merge_input_mb: LARGE_SHARD_MIB,
            ..default_cfg()
        };
        assert!(plan(LARGE_SHARD_MIB / 2, &small_merges).is_empty());
    }

    /// When every partition of a large table is due at once, a pass merges its
    /// share of them whole, most grown first, and later passes the rest. A
    /// partition no merge can take does not hold the others up.
    #[test]
    fn whole_partitions_are_spread_over_passes() {
        const PARTITIONS: u64 = 16;
        const LARGEST_MIB: u64 = 40 * 1024;
        let stats: Vec<SuperfileStats> = (0..PARTITIONS)
            .flat_map(|p| {
                // Each partition has grown a little more than the one before.
                let beside = LARGEST_MIB / 2 + p * 1024;
                [LARGEST_MIB, beside].map(|size_mib| SuperfileStats {
                    partition_key: vec![p as u8],
                    ..seg(u128::from(p), size_mib, 1_000, 0)
                })
            })
            .collect();
        let whole = |merged: &[u8], max_input_bytes: u64| -> Vec<u8> {
            let mut by_partition: BTreeMap<&[u8], Vec<&SuperfileStats>> = BTreeMap::new();
            for s in &stats {
                if !merged.contains(&s.partition_key[0]) {
                    by_partition.entry(&s.partition_key).or_default().push(s);
                }
            }
            whole_partitions(&by_partition, max_input_bytes, &MergeMemory::default())
                .into_keys()
                .map(|key| key[0])
                .collect()
        };
        assert_eq!(whole(&[], u64::MAX), [13, 14, 15], "a quarter of the bytes");
        assert_eq!(
            whole(&[13, 14, 15], u64::MAX),
            [10, 11, 12],
            "the rest follow"
        );
        // One merge can take the partitions up to the tenth.
        let most = mib(LARGEST_MIB + LARGEST_MIB / 2 + 9 * 1024);
        assert_eq!(whole(&[], most), [7, 8, 9]);
    }

    #[test]
    fn size_tiered_plans_the_largest_merges_first() {
        // One partition per entry, each due for a whole merge of two shards.
        const SHARD_ROWS: [u64; 4] = [2_000, 9_000, 500, 4_000];
        let segs: Vec<SuperfileStats> = SHARD_ROWS
            .iter()
            .enumerate()
            .flat_map(|(partition, &rows)| {
                [0, 1].map(|shard| SuperfileStats {
                    partition_key: vec![partition as u8],
                    ..seg((2 * partition + shard) as u128, 100, rows, 0)
                })
            })
            .collect();
        let jobs = select_size_tiered(&segs, &default_cfg(), &MergeMemory::default());
        let partitions: Vec<u8> = jobs.iter().map(|job| job.partition_key[0]).collect();
        assert_eq!(partitions, [1, 3, 0, 2]);
    }

    /// Merges that work through mapped files are bounded by the memory their
    /// rows take, not by the size of their files.
    #[test]
    fn a_partition_past_the_input_cap_is_merged_whole_through_mapped_files() {
        const ROWS: u64 = 10_000;
        let segs = [
            seg(0, LARGE_SHARD_MIB, ROWS, 0),
            seg(1, LARGE_SHARD_MIB, ROWS, 0),
        ];
        let cfg = CompactionSettings {
            max_merge_input_mb: LARGE_SHARD_MIB,
            ..default_cfg()
        };
        let plan = |limit: u64| {
            let memory = MergeMemory {
                indexed: true,
                reclaimable: true,
                limit: Some(limit),
                ..MergeMemory::default()
            };
            select_size_tiered(&segs, &cfg, &memory)
        };
        let mapped = MergeMemory {
            indexed: true,
            reclaimable: true,
            ..MergeMemory::default()
        };
        let input_bytes: u64 = segs.iter().map(|s| s.size_bytes).sum();
        let output_bytes = segs.iter().map(SuperfileStats::live_bytes).sum();
        let rows_take = mapped.footprint(input_bytes, output_bytes, 2 * ROWS, 2 * ROWS, segs.len());
        assert!(
            rows_take < input_bytes,
            "guard: the rows take less than the files"
        );
        let jobs = plan(rows_take);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs, vec![Uuid::from_u128(0), Uuid::from_u128(1)]);
        assert!(plan(rows_take - 1).is_empty(), "the rows alone do not fit");
    }

    #[test]
    fn size_tiered_rewrites_a_waiting_stale_typed_shard_alone() {
        let mut segs: Vec<SuperfileStats> = (0..2).map(|i| seg(i, 2, 100, 0)).collect();
        segs.push(seg(2, LARGE_SHARD_MIB, 10_000, 0));
        segs[1].stale_type = true;
        let jobs = select_size_tiered(&segs, &default_cfg(), &MergeMemory::default());
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs, vec![Uuid::from_u128(1)]);
    }

    #[test]
    fn empty_input_yields_no_jobs() {
        assert!(select(&[], &default_cfg()).is_empty());
    }

    #[test]
    fn below_fill_floor_skips() {
        // 400 MiB total < 80% of 1 GiB.
        let segs = vec![seg(1, 200, 1000, 0), seg(2, 200, 1000, 0)];
        assert!(select(&segs, &default_cfg()).is_empty());
    }

    #[test]
    fn packs_one_job_and_leaves_remainder() {
        // 6 × 200 MiB: one job of 5 (1000 MiB), 6th left over.
        let segs: Vec<_> = (0..6).map(|i| seg(i, 200, 1000, 0)).collect();
        let jobs = select(&segs, &default_cfg());
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs.len(), 5);
        assert_eq!(jobs[0].estimated_output_bytes, mib(1000));
    }

    #[test]
    fn splits_many_superfiles_into_multiple_jobs() {
        // 12 × 200 MiB: two jobs of 5, last 2 left over.
        let segs: Vec<_> = (0..12).map(|i| seg(i, 200, 1000, 0)).collect();
        let jobs = select(&segs, &default_cfg());
        assert_eq!(jobs.len(), 2);
        assert!(jobs.iter().all(|j| j.inputs.len() == 5));
    }

    #[test]
    fn already_target_sized_superfile_is_never_re_compacted() {
        let big = seg(99, 1024, 1_000_000, 0);
        let mut segs = vec![big.clone()];
        segs.extend((0..5).map(|i| seg(i, 200, 1000, 0)));
        let jobs = select(&segs, &default_cfg());
        assert_eq!(jobs.len(), 1);
        assert!(!jobs[0].inputs.contains(&big.superfile_id));
    }

    #[test]
    fn output_estimate_uses_live_bytes() {
        // 5 × 400 MiB raw, half deleted → 200 MiB live each.
        let segs: Vec<_> = (0..5).map(|i| seg(i, 400, 1000, 500)).collect();
        let jobs = select(&segs, &default_cfg());
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs.len(), 5);
        assert_eq!(jobs[0].estimated_output_bytes, mib(1000));
    }

    /// Candidates pack by document id, whatever order they are listed in
    /// and however deleted: a job's inputs are id-adjacent, so its output's
    /// range does not interleave with any other output's.
    /// Packing by id must not strand a mostly deleted superfile: four
    /// 300 MiB superfiles fill a job without the 900 MiB one at the
    /// highest id that is 72% deleted, which the reclaim leg then rewrites
    /// with the neighbour left over. Alone it is rewritten alone, as it meets
    /// the fill floor; one below the floor as deleted waits alone, as every
    /// merge needs two inputs. Under the share it waits for its neighbours as
    /// any other does.
    #[test]
    fn a_mostly_deleted_superfile_is_rewritten_by_the_next_pass() {
        let mut segs: Vec<_> = (0..4).map(|i| seg(i, 300, 1000, 0)).collect();
        let dead_heavy = seg(4, 900, 1000, 720);
        segs.push(dead_heavy.clone());
        let jobs = select(&segs, &default_cfg());
        let holder = jobs
            .iter()
            .find(|j| j.inputs.contains(&dead_heavy.superfile_id))
            .expect("the mostly deleted superfile is in a job");
        assert_eq!(holder.inputs.len(), 2, "with the neighbour left over");
        let alone = select(&segs[4..], &default_cfg());
        assert_eq!(alone.len(), 1, "alone");
        assert_eq!(alone[0].inputs, vec![dead_heavy.superfile_id]);
        let below_floor = seg(4, 500, 1000, 720);
        assert!(
            select(from_ref(&below_floor), &default_cfg()).is_empty(),
            "below the floor, alone it waits"
        );
        segs[4] = seg(4, 900, 1000, 100);
        let jobs = select(&segs, &default_cfg());
        assert!(
            jobs.iter()
                .all(|j| !j.inputs.contains(&segs[4].superfile_id)),
            "lightly deleted, it waits with its neighbour: {jobs:?}"
        );
    }

    #[test]
    fn packs_id_adjacent_superfiles_together() {
        // Ten sub-target superfiles listed out of id order, one of them
        // mostly deleted; each job fills to the target from the lowest ids.
        let order = [7u128, 2, 9, 0, 4, 1, 8, 3, 6, 5];
        let segs: Vec<_> = order
            .iter()
            .map(|&i| seg(i, 300, 1000, if i == 9 { 900 } else { 0 }))
            .collect();
        let jobs = select(&segs, &default_cfg());
        assert!(jobs.len() >= 2, "several jobs");
        let mut seen = 0u128;
        for job in &jobs {
            let ids: Vec<u128> = job.inputs.iter().map(|u| u.as_u128()).collect();
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            assert!(
                sorted.windows(2).all(|w| w[0] + 1 == w[1]) && sorted[0] == seen,
                "job inputs are the next ids: {ids:?} after {seen}"
            );
            seen = sorted[sorted.len() - 1] + 1;
        }
    }

    #[test]
    fn a_job_merges_its_inputs_in_id_order() {
        // Four id-adjacent inputs of one job, listed out of order, of
        // different sizes and one deleted-heavy: they merge in id order.
        let segs = vec![
            seg(2, 300, 1000, 600),
            seg(0, 300, 1000, 0),
            seg(3, 200, 1000, 0),
            seg(1, 200, 1000, 0),
        ];
        let jobs = select(&segs, &default_cfg());
        assert_eq!(jobs.len(), 1, "one job: {jobs:?}");
        let ids: Vec<u128> = jobs[0].inputs.iter().map(|u| u.as_u128()).collect();
        assert_eq!(ids, vec![0, 1, 2, 3]);
    }

    #[test]
    fn sealed_by_other_is_excluded() {
        let mut owned = seg(1, 200, 1000, 0);
        owned.sealed_by_other = true;
        let segs = vec![owned, seg(2, 200, 1000, 0), seg(3, 200, 1000, 0)];
        for job in select(&segs, &default_cfg()) {
            assert!(!job.inputs.contains(&Uuid::from_u128(1)));
        }
    }

    #[test]
    fn fewer_than_two_candidates_skips() {
        assert!(select(&[seg(1, 200, 1000, 0)], &default_cfg()).is_empty());
    }

    // ---- SuperfileStats live_docs / live_bytes -----------------------

    #[test]
    fn live_docs_subtracts_tombstones_and_saturates() {
        let s = seg(1, 100, 1000, 250);
        assert_eq!(s.live_docs(), 750);
        // More tombstones than docs saturates to zero rather than
        // underflowing.
        let over = seg(2, 100, 100, 200);
        assert_eq!(over.live_docs(), 0);
    }

    #[test]
    fn live_bytes_scales_by_live_fraction() {
        // 100 MiB, half the docs tombstoned → ~50 MiB live.
        let s = seg(1, 100, 1000, 500);
        assert_eq!(s.live_bytes(), mib(100) / 2);
    }

    #[test]
    fn live_bytes_zero_docs_is_zero() {
        // A 0-doc superfile must report 0 live bytes (guards the
        // division-by-zero branch).
        let s = seg(1, 100, 0, 0);
        assert_eq!(s.live_bytes(), 0);
    }

    // ---- PendingJob fits / push -------------------------------------

    #[test]
    fn pending_job_fits_until_target_exceeded() {
        let target = mib(100);
        let max_memory = mib(1000);
        let mut p = PendingJob::default();
        let a = seg(1, 60, 1000, 0); // 60 MiB live
        assert!(p.fits(&a, target, max_memory, &MergeMemory::default()));
        p.push(&a, target);
        assert_eq!(p.live_bytes, mib(60));
        assert_eq!(p.members.len(), 1);
        // A second 60 MiB superfile would overflow the 100 MiB target.
        let b = seg(2, 60, 1000, 0);
        assert!(!p.fits(&b, target, max_memory, &MergeMemory::default()));
        // A 40 MiB superfile fits exactly to the boundary.
        let c = seg(3, 40, 1000, 0);
        assert!(p.fits(&c, target, max_memory, &MergeMemory::default()));
    }

    #[test]
    fn pending_job_fits_respects_max_memory_even_under_target() {
        // live_bytes fits comfortably under target, but raw size_bytes
        // (pre-tombstone) would blow past a tight memory ceiling.
        let target = mib(1000);
        let max_memory = mib(100);
        let mut p = PendingJob::default();
        let a = seg(1, 60, 1000, 0); // 60 MiB raw, 60 MiB live
        assert!(p.fits(&a, target, max_memory, &MergeMemory::default()));
        p.push(&a, target);
        let b = seg(2, 60, 1000, 0); // would push raw to 120 MiB > 100 MiB cap
        assert!(!p.fits(&b, target, max_memory, &MergeMemory::default()));
    }

    /// A job is cut where its inputs' footers, which a merge holds open to
    /// its end, would pass the limit, though its bytes and rows fit: the
    /// planner charges a job what the runner charges it at admission.
    #[test]
    fn pending_job_fits_charges_its_inputs_footers() {
        let (target, max_input) = (mib(1_000), mib(1_000));
        let wide = MergeMemory {
            fields: WIDE_FIELDS,
            ..MergeMemory::default()
        };
        let mut p = PendingJob::default();
        p.push(&seg(1, 1, 10, 0), target);
        let b = seg(2, 1, 10, 0);
        let shape = (
            p.raw_bytes + b.size_bytes,
            p.live_bytes + b.live_bytes(),
            p.live_docs + b.live_docs(),
        );
        let bytes = wide.footprint(shape.0, shape.1, shape.2, shape.2, 2);
        let footers = wide.input_footers(2);
        assert!(footers > 0, "guard: a wide table's footers are charged");
        let charged = wide.charge(shape.2, 2, shape.0, None, InputWidths::default());
        assert_eq!(
            bytes,
            shape.0 + shape.1 + charged + PASS_FIELDS as u64 * MERGE_COLUMN_BYTES + footers,
            "the footprint carries the footers"
        );
        let within = |limit| MergeMemory {
            limit: Some(limit),
            ..wide
        };
        assert!(p.fits(&b, target, max_input, &within(bytes)));
        assert!(!p.fits(&b, target, max_input, &within(bytes - 1)));
    }

    /// A decoded row of a table thousands of columns wide, nearly all null.
    const WIDE_ROW_BYTES: u64 = 20_000;

    /// Columns of a table thousands of columns wide.
    const WIDE_FIELDS: u64 = 2_900;

    /// Superfiles of a wide table: small as stored, as a table of mostly
    /// nulls is, with many rows each.
    fn wide_segs() -> Vec<SuperfileStats> {
        (1..=WIDE_SEGS).map(|i| seg(i, 4, 3_000, 0)).collect()
    }

    /// Superfiles in the wide fixture.
    const WIDE_SEGS: u128 = 100;

    /// A wide table's job is cut where its expected footprint would pass
    /// what the host can give a merge, every input still lands in exactly
    /// one job, and with no limit the same superfiles make one job.
    #[test]
    fn a_wide_tables_jobs_fit_the_memory_a_merge_is_given() {
        let cfg = CompactionSettings {
            min_superfiles_for_merge: 2,
            ..CompactionSettings::default()
        };
        let segs = wide_segs();
        let unbounded = MergeMemory {
            row_bytes: WIDE_ROW_BYTES,
            fields: WIDE_FIELDS,
            ..MergeMemory::default()
        };
        let whole = select_within(&segs, &cfg, &unbounded);
        assert_eq!(
            whole.len(),
            1,
            "stored bytes alone put all of it in one job"
        );

        let limit = mib(1_024);
        let bounded = MergeMemory {
            limit: Some(limit),
            ..unbounded
        };
        let jobs = select_within(&segs, &cfg, &bounded);
        assert!(jobs.len() > 1, "the limit cuts the table into several jobs");
        let mut seen = HashSet::new();
        for job in &jobs {
            assert!(job.inputs.len() >= 2);
            let footprint = bounded.footprint(
                job.input_bytes,
                job.estimated_output_bytes,
                job.live_docs,
                stored_rows(&segs, job),
                job.inputs.len(),
            );
            assert!(
                footprint <= limit,
                "a job expected to hold {footprint} bytes"
            );
            for id in &job.inputs {
                assert!(seen.insert(*id), "{id} is in two jobs");
            }
        }
        // Every superfile still merges: the limit cuts, it drops nothing.
        assert_eq!(seen.len() as u128, WIDE_SEGS);
    }

    /// A limit no merge of two inputs fits plans nothing rather than a job
    /// past it; a stale-typed superfile is still rewritten alone.
    #[test]
    fn a_limit_no_pair_fits_plans_only_the_rewrites() {
        let cfg = CompactionSettings {
            min_superfiles_for_merge: 2,
            ..CompactionSettings::default()
        };
        let mut segs = wide_segs();
        segs[0].stale_type = true;
        let memory = MergeMemory {
            row_bytes: WIDE_ROW_BYTES,
            fields: WIDE_FIELDS,
            indexed: false,
            fts: false,
            gathered: false,
            training_row_bytes: 0,
            reclaimable: false,
            limit: Some(1),
        };
        let jobs = select_within(&segs, &cfg, &memory);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs, vec![segs[0].superfile_id]);
    }

    // ---- what a merge is expected to charge the connection budget ----

    /// Rows of the charge fixture's merges: more row groups than the
    /// encoder holds at once.
    const CHARGE_ROWS: u64 = 6 * DEFAULT_ROW_GROUP_ROWS as u64;
    /// Bytes a row of the charge fixture decodes to.
    const CHARGE_ROW_BYTES: u64 = 40;
    /// Inputs the charge fixture's merges read.
    const CHARGE_INPUTS: usize = 6;
    /// Rows of a merge smaller than a row group.
    const SMALL_MERGE_ROWS: u64 = 1_000;

    /// Widths of inputs whose rows decode to `row` bytes.
    fn decoded(row: u64) -> InputWidths {
        InputWidths {
            decoded_row: Some(row),
            ..InputWidths::default()
        }
    }

    /// Rows of the decoded-ahead fixture's merge: an input's share decodes
    /// to far past what the decoder holds ahead.
    const AHEAD_ROWS: u64 = 10_000_000;
    /// Bytes a row of the decoded-ahead fixture decodes to.
    const AHEAD_ROW_BYTES: u64 = 50;

    /// Batches decoded ahead are held only up to the decoder's bound and one
    /// batch past it, however many rows the merge holds.
    #[test]
    fn a_large_merge_is_charged_what_the_decoder_holds_ahead_not_an_inputs_rows() {
        let memory = MergeMemory::default();
        let encoding = (ROW_GROUPS_ENCODED_TOGETHER * DEFAULT_ROW_GROUP_ROWS) as u64;
        let held = encoding * AHEAD_ROW_BYTES + DECODED_AHEAD_BYTES + DECODE_BATCH_BYTES;
        assert!(
            held < MERGE_DECODED_WINDOW_BYTES,
            "guard: under the decoded window"
        );
        assert_eq!(
            memory.charge(AHEAD_ROWS, 2, 0, None, decoded(AHEAD_ROW_BYTES)),
            held
        );
    }

    /// A merge holds decoded the row groups the encoder encodes together and
    /// every row the decoder may run ahead with, at what a row decodes to. A
    /// merge smaller than those row groups holds all of it twice.
    #[test]
    fn a_merge_is_charged_the_row_groups_it_encodes_and_every_row_decoded_ahead() {
        let memory = MergeMemory::default();
        let encoding = (ROW_GROUPS_ENCODED_TOGETHER * DEFAULT_ROW_GROUP_ROWS) as u64;
        const {
            assert!(
                CHARGE_ROWS * CHARGE_ROW_BYTES < DECODED_AHEAD_BYTES,
                "guard: the rows are under the decoder's bound"
            );
        }
        let rows = encoding.min(CHARGE_ROWS) + CHARGE_ROWS;
        assert_eq!(
            memory.charge(
                CHARGE_ROWS,
                CHARGE_INPUTS,
                0,
                None,
                decoded(CHARGE_ROW_BYTES)
            ),
            rows * CHARGE_ROW_BYTES
        );
        assert_eq!(
            memory.charge(SMALL_MERGE_ROWS, 1, 0, None, decoded(CHARGE_ROW_BYTES)),
            2 * SMALL_MERGE_ROWS * CHARGE_ROW_BYTES
        );
        assert_eq!(memory.charge(0, 1, 0, None, decoded(CHARGE_ROW_BYTES)), 0);
    }

    /// A wide table's rows pass a pass of columns at a time, so a merge
    /// holds that share of each row, and never more than the decoded window.
    #[test]
    fn a_wide_merge_is_charged_a_pass_of_each_row_up_to_the_window() {
        let fields = 4 * PASS_FIELDS as u64;
        let wide = MergeMemory {
            fields,
            ..MergeMemory::default()
        };
        let row = decoded(fields * CHARGE_ROW_BYTES);
        assert_eq!(
            wide.charge(SMALL_MERGE_ROWS, 1, 0, None, row),
            2 * SMALL_MERGE_ROWS * PASS_FIELDS as u64 * CHARGE_ROW_BYTES
        );
        assert_eq!(
            wide.charge(CHARGE_ROWS * CHARGE_ROWS, 1, 0, None, row),
            MERGE_DECODED_WINDOW_BYTES
        );
    }

    /// The decoder runs ahead across inputs, so a merge of many inputs, wide
    /// or narrow, may hold as many rows decoded as a merge of one.
    #[test]
    fn a_merge_of_many_inputs_is_charged_every_row_decoded_ahead() {
        let fields = 2 * PASS_FIELDS as u64;
        let wide = MergeMemory {
            fields,
            ..MergeMemory::default()
        };
        let row = decoded(fields * CHARGE_ROW_BYTES);
        assert_eq!(
            wide.charge(SMALL_MERGE_ROWS, CHARGE_INPUTS, 0, None, row),
            wide.charge(SMALL_MERGE_ROWS, 1, 0, None, row)
        );
        let narrow = MergeMemory::default();
        let row = decoded(CHARGE_ROW_BYTES);
        assert_eq!(
            narrow.charge(SMALL_MERGE_ROWS, CHARGE_INPUTS, 0, None, row),
            narrow.charge(SMALL_MERGE_ROWS, 1, 0, None, row)
        );
    }

    /// With neither its terms nor its tokens known, a full-text merge is
    /// charged no postings walk, as no guess per row bounds the terms its
    /// inputs hold; with its tokens known, it is.
    #[test]
    fn a_full_text_merge_of_unknown_terms_is_charged_no_postings_merge() {
        let fts = MergeMemory {
            fts: true,
            ..MergeMemory::default()
        };
        assert_eq!(
            fts.postings_merge_bytes(SMALL_MERGE_ROWS, InputWidths::default()),
            0
        );
        let tokens = InputWidths {
            fts_tokens: Some(SMALL_MERGE_ROWS),
            ..InputWidths::default()
        };
        assert!(
            fts.postings_merge_bytes(SMALL_MERGE_ROWS, tokens) > 0,
            "guard: known tokens are walked"
        );
    }

    /// A table with no full-text column merges no postings, so the term for
    /// merging them adds nothing to its estimate, whatever its inputs hold.
    #[test]
    fn a_merge_with_no_full_text_column_is_charged_no_postings_merge() {
        let widths = InputWidths {
            fts_terms: Some(SMALL_MERGE_ROWS),
            fts_tokens: Some(SMALL_MERGE_ROWS),
            ..decoded(CHARGE_ROW_BYTES)
        };
        let plain = MergeMemory::default();
        assert_eq!(plain.postings_merge_bytes(SMALL_MERGE_ROWS, widths), 0);
        let fts = MergeMemory {
            fts: true,
            ..MergeMemory::default()
        };
        assert!(
            fts.postings_merge_bytes(SMALL_MERGE_ROWS, widths) > 0,
            "guard: a full-text table's merge holds its postings"
        );
    }

    /// With no footer read, a row decodes to the table's null row plus its
    /// share of the stored bytes; a width read from a footer wins.
    #[test]
    fn a_merge_with_no_footer_read_sizes_a_row_from_the_manifest() {
        let memory = MergeMemory {
            row_bytes: CHARGE_ROW_BYTES,
            ..MergeMemory::default()
        };
        let stored = SMALL_MERGE_ROWS * CHARGE_ROW_BYTES;
        let held_rows = 2 * SMALL_MERGE_ROWS;
        assert_eq!(
            memory.charge(SMALL_MERGE_ROWS, 1, stored, None, InputWidths::default()),
            held_rows * 2 * CHARGE_ROW_BYTES
        );
        assert_eq!(
            memory.charge(SMALL_MERGE_ROWS, 1, stored, None, decoded(CHARGE_ROW_BYTES)),
            held_rows * CHARGE_ROW_BYTES
        );
    }

    /// An indexed merge keeps its reorder maps, [`INDEXED_MERGE_ROW_BYTES`]
    /// a row; one with no rows keeps none.
    #[test]
    fn an_indexed_merge_is_charged_its_reorder_maps() {
        let plain = MergeMemory::default();
        let indexed = MergeMemory {
            indexed: true,
            ..plain
        };
        let extra = |rows| {
            indexed.charge(rows, 1, 0, None, decoded(0))
                - plain.charge(rows, 1, 0, None, decoded(0))
        };
        assert_eq!(
            extra(SMALL_MERGE_ROWS),
            SMALL_MERGE_ROWS * INDEXED_MERGE_ROW_BYTES
        );
        assert_eq!(extra(0), 0);
    }

    /// Rows of the full-text fixture: past the fewest a merge reorders.
    const ORDERED_ROWS: u64 = 1_000_000;
    /// The merge input cap the full-text fixture sizes its order by.
    const ORDER_INPUT_MB: u64 = 3_072;
    /// What the order keeps a row throughout: the row's output row (8 B)
    /// and its length and place in the order (4 B each).
    const ORDER_ROW_BYTES: u64 = 16;
    /// The order's term document counts: 2^22 buckets of 4 B.
    const ORDER_DF_BYTES: u64 = 16 * MIB;
    /// What a run of the order holds a row at full width while its forward
    /// index is built: 16 term slots of 4 B, an 8 B pick, a 16 B slice of
    /// its terms, and the index's 16 terms of 4 B and a 4 B start.
    const RUN_ROW_BYTES: u64 = 16 * 4 + 8 + 16 + 16 * 4 + 4;
    /// The table a run renumbers its terms through: 2^22 buckets of 4 B.
    const RENUMBER_BYTES: u64 = 16 * MIB;
    /// An input's row span in the order: an optional pair of 8 B bounds.
    const ORDER_SPAN_BYTES: u64 = 24;
    /// What the order maps an input row to: its output row, 8 B.
    const ORDER_INPUT_ROW_BYTES: u64 = 8;

    /// A full-text merge is charged the larger of its reorder maps and its
    /// document order.
    fn order_charge(memory: &MergeMemory, rows: u64, tokens: Option<u64>, input_mb: u64) -> u64 {
        let widths = InputWidths {
            decoded_row: Some(0),
            fts_tokens: tokens,
            ..InputWidths::default()
        };
        memory.charge(rows, 1, 0, Some(input_mb), widths)
            - memory.postings_merge_bytes(rows, widths)
    }

    /// What the postings merge holds a row of its inputs: its packed remap.
    const REMAP_ROW_BYTES: u64 = 4;
    /// What the postings merge holds of a term walked: the input's 24 B
    /// dictionary value, the term's 32 B place in its batch, and its
    /// assumed 8 bytes with room to double.
    const WALKED_TERM_BYTES: u64 = 24 + 32 + 2 * 8;
    /// Terms the postings fixture's inputs hold.
    const WALKED_TERMS: u64 = 50_000;

    /// A full-text merge holds, as it merges its postings, a remap of its
    /// input rows and every term walked off its inputs' dictionaries, its
    /// tokens standing in where its terms are unknown. A table with no
    /// full-text column holds none of it.
    #[test]
    fn a_full_text_merge_is_charged_the_terms_it_walks() {
        let fts = MergeMemory {
            fts: true,
            ..MergeMemory::default()
        };
        let widths = |fts_terms, fts_tokens| InputWidths {
            decoded_row: Some(0),
            fts_tokens,
            fts_terms,
            input_rows: None,
        };
        let walked = SMALL_MERGE_ROWS * REMAP_ROW_BYTES + WALKED_TERMS * WALKED_TERM_BYTES;
        let charge =
            |memory: &MergeMemory, widths| memory.charge(SMALL_MERGE_ROWS, 1, 0, None, widths);
        assert_eq!(charge(&fts, widths(Some(WALKED_TERMS), None)), walked);
        assert_eq!(charge(&fts, widths(None, Some(WALKED_TERMS))), walked);
        assert_eq!(
            charge(&MergeMemory::default(), widths(Some(WALKED_TERMS), None)),
            0
        );
    }

    /// The order maps every row of its inputs, deleted ones among them, so
    /// a merge of inputs half deleted is charged a map entry for each row
    /// it drops too, in its order and in its postings merge.
    #[test]
    fn a_full_text_merge_is_charged_a_map_entry_for_each_deleted_input_row() {
        let fts = MergeMemory {
            fts: true,
            ..MergeMemory::default()
        };
        let widths = |input_rows| InputWidths {
            decoded_row: Some(0),
            fts_tokens: Some(ORDERED_ROWS * REORDER_TERMS_PER_DOC as u64),
            fts_terms: None,
            input_rows,
        };
        let charge =
            |input_rows| fts.charge(ORDERED_ROWS, 1, 0, Some(ORDER_INPUT_MB), widths(input_rows));
        assert_eq!(charge(Some(ORDERED_ROWS)), charge(None));
        assert_eq!(
            charge(Some(2 * ORDERED_ROWS)) - charge(None),
            ORDERED_ROWS * (ORDER_INPUT_ROW_BYTES + REMAP_ROW_BYTES),
            "the order and the postings merge map each deleted row"
        );
    }

    /// A full-text merge chooses its document order before it writes: each
    /// row's output row, length and place, the term document counts, and
    /// one run's slots and picks beside the forward index built from them.
    /// Too few rows are not reordered, and with no tokens there is nothing
    /// to group by.
    #[test]
    fn a_full_text_merge_is_charged_its_document_order() {
        let fts = MergeMemory {
            fts: true,
            ..MergeMemory::default()
        };
        let tokens = Some(ORDERED_ROWS * REORDER_TERMS_PER_DOC as u64);
        assert_eq!(
            order_charge(&fts, ORDERED_ROWS, tokens, ORDER_INPUT_MB),
            ORDERED_ROWS * ORDER_ROW_BYTES
                + ORDER_DF_BYTES
                + ORDER_SPAN_BYTES
                + ORDERED_ROWS * RUN_ROW_BYTES
                + RENUMBER_BYTES
        );
        let few = REORDER_MIN_DOCS as u64;
        assert_eq!(order_charge(&fts, few, Some(few), ORDER_INPUT_MB), 0);
        assert_eq!(order_charge(&fts, ORDERED_ROWS, Some(0), ORDER_INPUT_MB), 0);
        assert_eq!(
            order_charge(
                &MergeMemory::default(),
                ORDERED_ROWS,
                tokens,
                ORDER_INPUT_MB
            ),
            0,
            "a table with no full-text column chooses no order"
        );
    }

    /// The reorder maps are built after the order is chosen, so a merge is
    /// charged the larger of the two, not both.
    #[test]
    fn a_full_text_merge_is_charged_its_order_or_its_maps_not_both() {
        let fts = MergeMemory {
            fts: true,
            ..MergeMemory::default()
        };
        let both = MergeMemory {
            indexed: true,
            ..fts
        };
        let tokens = Some(ORDERED_ROWS * REORDER_TERMS_PER_DOC as u64);
        let order = order_charge(&fts, ORDERED_ROWS, tokens, ORDER_INPUT_MB);
        assert!(
            order > ORDERED_ROWS * INDEXED_MERGE_ROW_BYTES,
            "guard: the order is the larger"
        );
        assert_eq!(
            order_charge(&both, ORDERED_ROWS, tokens, ORDER_INPUT_MB),
            order
        );
    }

    /// A merge input cap whose order holds a quarter of the full-text
    /// fixture's rows at full width but all of them two terms wide.
    const SPLIT_INPUT_MB: u64 = 40;
    /// Rows of the split fixture: past what [`SPLIT_INPUT_MB`] holds at full
    /// width.
    const SPLIT_ROWS: u64 = 200_000;

    /// Unknown tokens count as many a row as the order has slots, which is
    /// what decides its width when the cap would split the merge.
    #[test]
    fn a_full_text_merge_of_unknown_tokens_counts_a_full_row_of_them() {
        let fts = MergeMemory {
            fts: true,
            ..MergeMemory::default()
        };
        let full = Some(SPLIT_ROWS * REORDER_TERMS_PER_DOC as u64);
        let two = Some(SPLIT_ROWS * 2);
        let unknown = order_charge(&fts, SPLIT_ROWS, None, SPLIT_INPUT_MB);
        assert_eq!(
            unknown,
            order_charge(&fts, SPLIT_ROWS, full, SPLIT_INPUT_MB)
        );
        assert_ne!(unknown, order_charge(&fts, SPLIT_ROWS, two, SPLIT_INPUT_MB));
    }

    // ---- job disjointness (the invariant concurrent merging rests on) ----

    /// Upper bound on generated superfiles per case. Large enough that the
    /// packer emits several jobs per partition, small enough to keep a
    /// 256-case proptest run under a second.
    const PROP_MAX_SUPERFILES: usize = 40;
    /// Distinct partition keys a generated case spreads its superfiles over,
    /// so the multi-partition path is exercised and not just one packer run.
    const PROP_PARTITIONS: u64 = 3;

    prop_compose! {
        /// One superfile. `index` supplies the id, so a generated vector
        /// never repeats one -- `select` debug-asserts that its input is
        /// already deduped, and duplicate inputs are a separate, upstream
        /// concern (`listed_once` in the schedule).
        fn arb_stats(index: usize)(
            partition in 0u64..PROP_PARTITIONS,
            size_mib in 0u64..3000,
            n_docs in 0u64..10_000,
            tombstone_pct in 0u64..=100,
            sealed_by_other in any::<bool>(),
            birth_version in 0u64..100,
            stale_type in weighted(PROP_STALE_SHARE),
        ) -> SuperfileStats {
            SuperfileStats {
                superfile_id: Uuid::from_u128(index as u128 + 1),
                partition_key: partition.to_le_bytes().to_vec(),
                size_bytes: mib(size_mib),
                n_docs,
                tombstoned_docs: n_docs * tombstone_pct / 100,
                id_min: index as i128,
                sealed_by_other,
                birth_version,
                stale_type,
            }
        }
    }

    /// Share of generated superfiles holding a column in a stale type.
    const PROP_STALE_SHARE: f64 = 0.1;

    fn arb_stats_vec() -> impl Strategy<Value = Vec<SuperfileStats>> {
        (0..=PROP_MAX_SUPERFILES).prop_flat_map(|len| (0..len).map(arb_stats).collect::<Vec<_>>())
    }

    prop_compose! {
        /// Settings across the whole trigger space: fill floors from "merge
        /// anything" to "merge nothing", count legs below and above the
        /// clamp, and memory ceilings tight enough to cut a job short.
        fn arb_cfg()(
            target_superfile_size_mb in 1u64..4096,
            min_fill_percent in 0u8..=100,
            min_superfiles_for_merge in 0u64..12,
            max_merge_input_mb in 1u64..8192,
        ) -> CompactionSettings {
            CompactionSettings {
                target_superfile_size_mb,
                min_fill_percent,
                min_superfiles_for_merge,
                max_merge_input_mb,
                ..CompactionSettings::default()
            }
        }
    }

    proptest! {
        /// The property the concurrent job runner rests on: the jobs a single
        /// `select` returns never name the same superfile twice, so two jobs
        /// can seal, merge and commit without coordinating.
        ///
        /// Coverage is deliberately NOT asserted -- a candidate legitimately
        /// reaches no job at all (already at target size, sealed by another
        /// compactor, or a trailing group below both trigger legs).
        #[test]
        fn prop_jobs_never_share_an_input(
            stats in arb_stats_vec(),
            cfg in arb_cfg(),
        ) {
            let jobs = select(&stats, &cfg);

            let target_bytes = cfg.target_superfile_size_mb.saturating_mul(MIB);
            let candidates: HashSet<Uuid> = stats.iter().map(|s| s.superfile_id).collect();
            let by_id: HashMap<Uuid, &SuperfileStats> =
                stats.iter().map(|s| (s.superfile_id, s)).collect();

            let max_input_bytes = max_merge_input_bytes(&cfg);
            let full_bytes = full_bytes(&cfg);
            let memory = MergeMemory::default();
            let mut claimed: HashSet<Uuid> = HashSet::new();
            for job in &jobs {
                // One input alone is a rewrite that converges a type or
                // drops deleted rows, of a file one merge can take.
                match job.inputs.as_slice() {
                    [] => prop_assert!(false, "a job of no input"),
                    [only] => {
                        let s = by_id.get(only).expect("input is a candidate");
                        prop_assert!(
                            s.stale_type
                                || reclaims_alone(s, full_bytes, max_input_bytes, &memory),
                            "a job of one input rewrites nothing: {:?}",
                            job
                        );
                    }
                    _ => {}
                }
                for id in &job.inputs {
                    prop_assert!(
                        claimed.insert(*id),
                        "superfile {id} appears in two jobs; concurrent jobs would \
                         seal and merge the same input"
                    );
                    prop_assert!(
                        candidates.contains(id),
                        "job names {id}, which was never offered to select"
                    );
                    // Each input must also have survived the packer's filters,
                    // which is the other half of "no two compactors touch it".
                    let s = by_id.get(id).expect("input is a candidate");
                    prop_assert!(!s.sealed_by_other, "sealed input {id} was packed");
                    prop_assert!(
                        s.size_bytes < target_bytes
                            || s.stale_type
                            || reclaims_alone(s, full_bytes, max_input_bytes, &memory),
                        "at-target input {id} with few deletes was packed"
                    );
                    prop_assert_eq!(
                        &s.partition_key,
                        &job.partition_key,
                        "job mixes partitions"
                    );
                }
            }
        }
    }

    proptest! {
        /// An at-target superfile is planned exactly when at least
        /// [`RECLAIM_FULL_DELETED_PERCENT`] of it is deleted and one merge
        /// can take it, under the input cap and the memory a merge is given;
        /// a full one below the target, at least then.
        #[test]
        fn prop_full_superfiles_are_reclaimed_past_the_share_within_the_caps(
            stats in arb_stats_vec(),
            cfg in arb_cfg(),
            limit_mib in optional(1u64..8192),
        ) {
            let memory = MergeMemory {
                limit: limit_mib.map(mib),
                ..MergeMemory::default()
            };
            let jobs = select_within(&stats, &cfg, &memory);
            let target_bytes = cfg.target_superfile_size_mb.saturating_mul(MIB);
            let max_input_bytes = max_merge_input_bytes(&cfg);
            let job_of: HashMap<Uuid, &CompactionJob> = jobs
                .iter()
                .flat_map(|job| job.inputs.iter().map(move |id| (*id, job)))
                .collect();
            for job in &jobs {
                if job.inputs.len() > 1 {
                    prop_assert!(job.input_bytes <= max_input_bytes, "over the input cap");
                    prop_assert!(
                        memory.footprint(
                            job.input_bytes,
                            job.estimated_output_bytes,
                            job.live_docs,
                            stored_rows(&stats, job),
                            job.inputs.len(),
                        )
                            <= memory.limit.unwrap_or(u64::MAX),
                        "past the memory a merge is given"
                    );
                }
            }
            let full_bytes = full_bytes(&cfg);
            let full = stats.iter().filter(|s| {
                s.size_bytes >= full_bytes && !s.sealed_by_other && !s.stale_type
            });
            for s in full {
                let due = deleted_at_least(s, RECLAIM_FULL_DELETED_PERCENT)
                    && s.size_bytes <= max_input_bytes
                    && memory.admits(s.size_bytes, s.live_bytes(), s.live_docs(), s.n_docs, 1);
                let planned = job_of.contains_key(&s.superfile_id);
                match s.size_bytes >= target_bytes {
                    true => prop_assert_eq!(planned, due, "{:?} in {:?}", s, job_of.get(&s.superfile_id)),
                    false => prop_assert!(planned || !due, "{:?} left out", s),
                }
            }
        }
    }

    fn reclaim_cfg() -> CompactionSettings {
        CompactionSettings {
            target_superfile_size_mb: 100,
            ..CompactionSettings::default()
        }
    }

    /// The fill floor `select` packs to under `cfg`, which is also the size
    /// a full superfile reaches.
    fn full_bytes(cfg: &CompactionSettings) -> u64 {
        let target_bytes = cfg.target_superfile_size_mb.saturating_mul(MIB);
        (target_bytes as u128 * cfg.min_fill_percent.clamp(0, 100) as u128 / 100) as u64
    }

    /// A target-sized superfile rewritten at a fifth deleted comes out at the
    /// fill floor, still full, so it is rewritten again at a fifth. The
    /// second rewrite comes out below the floor, where it waits alone for
    /// neighbours however deleted, as any small file does.
    #[test]
    fn a_rewritten_full_superfile_is_reclaimed_at_a_fifth_again() {
        let cfg = reclaim_cfg();
        let first = seg(1, 100, 1_000, 200);
        let jobs = select(from_ref(&first), &cfg);
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        let mut output = after_pass(from_ref(&first), &jobs).remove(0);
        assert_eq!(output.size_bytes, mib(80));
        assert!(output.size_bytes >= full_bytes(&cfg), "the output is full");

        output.tombstoned_docs = output.n_docs / 5 - 1;
        assert!(select(from_ref(&output), &cfg).is_empty(), "under a fifth");
        output.tombstoned_docs = output.n_docs / 5;
        let jobs = select(from_ref(&output), &cfg);
        assert_eq!(jobs.len(), 1, "a fifth again: {jobs:?}");
        assert_eq!(jobs[0].inputs, vec![output.superfile_id]);

        let mut below_floor = after_pass(from_ref(&output), &jobs).remove(0);
        assert_eq!(below_floor.size_bytes, mib(64));
        below_floor.tombstoned_docs = below_floor.n_docs * 3 / 5;
        assert!(
            select(from_ref(&below_floor), &cfg).is_empty(),
            "below the floor, alone it waits"
        );
        let neighbour = seg(9, 10, 1_000, 0);
        assert_eq!(
            select(&[below_floor, neighbour], &cfg).len(),
            1,
            "with a neighbour"
        );
    }

    /// A superfile at the target size is rewritten once a fifth of its rows
    /// are deleted, and not before: alone, or with the neighbours its live
    /// rows leave room for.
    #[test]
    fn a_full_superfile_is_rewritten_once_a_fifth_is_deleted() {
        let cfg = reclaim_cfg();
        let below = seg(1, 100, 1_000, 199);
        assert!(select(from_ref(&below), &cfg).is_empty());
        let full = seg(1, 100, 1_000, 200);
        let jobs = select(from_ref(&full), &cfg);
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        assert_eq!(jobs[0].inputs, vec![full.superfile_id]);
        assert_eq!(jobs[0].live_docs, 800);
        assert_eq!(jobs[0].estimated_output_bytes, mib(80));

        let neighbour = seg(2, 10, 1_000, 0);
        let jobs = select(&[below, neighbour.clone()], &cfg);
        assert!(jobs.is_empty(), "under the share nothing is due: {jobs:?}");
        let jobs = select(&[full.clone(), neighbour.clone()], &cfg);
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        let mut inputs = jobs[0].inputs.clone();
        inputs.sort();
        assert_eq!(inputs, vec![full.superfile_id, neighbour.superfile_id]);
    }

    /// The superfiles after `jobs` ran over `stats`: each job's inputs
    /// replaced by one superfile of its live rows, with no deletes.
    fn after_pass(stats: &[SuperfileStats], jobs: &[CompactionJob]) -> Vec<SuperfileStats> {
        let merged: HashSet<Uuid> = jobs.iter().flat_map(|job| job.inputs.clone()).collect();
        let mut next: Vec<SuperfileStats> = stats
            .iter()
            .filter(|s| !merged.contains(&s.superfile_id))
            .cloned()
            .collect();
        for (at, job) in jobs.iter().enumerate() {
            let id_min = stats
                .iter()
                .filter(|s| job.inputs.contains(&s.superfile_id))
                .map(|s| s.id_min)
                .min()
                .expect("a job has inputs");
            next.push(SuperfileStats {
                superfile_id: Uuid::from_u128(u128::MAX - at as u128),
                size_bytes: job.estimated_output_bytes,
                n_docs: job.live_docs,
                tombstoned_docs: 0,
                id_min,
                ..seg(0, 0, 0, 0)
            });
        }
        next
    }

    /// Over two passes, a full superfile a quarter deleted is rewritten
    /// once: alone, its output is not merged with the same neighbours the
    /// next pass, and packed with a neighbour, that job's output is left
    /// alone too. Only when the input cap kept the neighbour out does the
    /// smaller output take it in next pass.
    #[test]
    fn a_reclaimed_superfile_is_rewritten_once_over_two_passes() {
        let cfg = reclaim_cfg();
        let full = seg(3, 100, 1_000, 250);
        for stats in [
            vec![seg(1, 30, 1_000, 0), seg(2, 30, 1_000, 0), full.clone()],
            vec![full.clone(), seg(4, 10, 1_000, 0)],
        ] {
            let first = select(&stats, &cfg);
            assert_eq!(first.len(), 1, "{first:?}");
            assert!(first[0].inputs.contains(&full.superfile_id));
            let second = select(&after_pass(&stats, &first), &cfg);
            assert!(second.is_empty(), "rewritten again: {second:?}");
        }

        let mut capped = reclaim_cfg();
        capped.max_merge_input_mb = 105;
        let stats = vec![full.clone(), seg(4, 10, 1_000, 0)];
        let first = select(&stats, &capped);
        assert_eq!(first.len(), 1);
        assert_eq!(
            first[0].inputs,
            vec![full.superfile_id],
            "the cap kept them apart"
        );
        let second = select(&after_pass(&stats, &first), &capped);
        assert_eq!(second.len(), 1, "the smaller output takes the neighbour in");
    }

    /// A full superfile larger than one merge may read, or than the memory
    /// a merge is given, stays as it is however deleted.
    #[test]
    fn a_full_superfile_one_merge_cannot_take_stays() {
        let mut cfg = reclaim_cfg();
        cfg.max_merge_input_mb = 150;
        let huge = seg(1, 200, 1_000, 900);
        assert!(
            select(from_ref(&huge), &cfg).is_empty(),
            "over the input cap"
        );
        cfg.max_merge_input_mb = 400;
        assert_eq!(select(from_ref(&huge), &cfg).len(), 1, "within it");
        let tight = MergeMemory {
            limit: Some(mib(100)),
            ..MergeMemory::default()
        };
        assert!(
            select_within(from_ref(&huge), &cfg, &tight).is_empty(),
            "past the memory a merge is given"
        );
    }

    /// A full superfile one merge cannot take is passed over, so the small
    /// neighbours on either side of it still pack together.
    #[test]
    fn a_full_superfile_one_merge_cannot_take_does_not_split_its_neighbours() {
        let mut cfg = reclaim_cfg();
        cfg.max_merge_input_mb = 150;
        let stats = vec![
            seg(1, 45, 1_000, 0),
            seg(2, 200, 1_000, 900),
            seg(3, 45, 1_000, 0),
        ];
        let jobs = select(&stats, &cfg);
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        let mut inputs = jobs[0].inputs.clone();
        inputs.sort();
        assert_eq!(inputs, vec![stats[0].superfile_id, stats[2].superfile_id]);
    }

    /// A full superfile with most of its rows deleted: its stored bytes are
    /// shared over every stored row, so a merge limit its rewrite fits still
    /// plans the rewrite, and the runner counts it within that limit too.
    /// Shared over its live rows alone, each row would look twenty times its
    /// size.
    #[test]
    fn a_mostly_deleted_superfile_is_sized_by_its_stored_rows() {
        let file = seg(1, 100, 1_000, 950);
        let shape = (file.size_bytes, file.live_bytes(), file.live_docs());
        let unbounded = MergeMemory::default();
        let by_stored = unbounded.footprint(shape.0, shape.1, shape.2, file.n_docs, 1);
        let by_live = unbounded.footprint(shape.0, shape.1, shape.2, shape.2, 1);
        assert!(by_live > by_stored, "guard: live rows alone size it larger");
        let memory = MergeMemory {
            limit: Some(by_stored + (by_live - by_stored) / 2),
            ..unbounded
        };
        let jobs = select_within(from_ref(&file), &reclaim_cfg(), &memory);
        assert_eq!(jobs.len(), 1, "the rewrite is planned: {jobs:?}");
        assert_eq!(jobs[0].inputs, vec![file.superfile_id]);
        assert_eq!(expected_merge_footprint(&jobs[0], &memory), by_stored);
    }

    /// A size-tiered merge of mostly deleted superfiles is counted by every row it stores, as
    /// the planner counted it, not by its live rows alone.
    #[test]
    fn a_size_tiered_merge_of_mostly_deleted_files_is_sized_by_its_stored_rows() {
        let segs = [seg(1, 2, 1_000, 950), seg(2, 2, 1_000, 950)];
        let memory = MergeMemory::default();
        let jobs = select_size_tiered(&segs, &default_cfg(), &memory);
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        let job = &jobs[0];
        let held = |rows| {
            memory.footprint(
                job.input_bytes,
                job.estimated_output_bytes,
                job.live_docs,
                rows,
                job.inputs.len(),
            )
        };
        let stored = segs.iter().map(|s| s.n_docs).sum();
        assert!(
            held(job.live_docs) > held(stored),
            "guard: live rows alone size it larger"
        );
        assert_eq!(expected_merge_footprint(job, &memory), held(stored));
    }

    /// A vector table's merge through mapped files holds its cells' training rows and what it
    /// charges the connection budget, each once, and not its files.
    #[test]
    fn a_mapped_merge_holds_its_training_rows_and_its_charge_but_not_its_files() {
        /// One full-precision vector.
        const VECTOR_BYTES: u64 = 3_072;
        /// Live rows of the merge.
        const ROWS: u64 = 4_000_000;
        /// Rows its inputs store, deleted ones among them.
        const STORED_ROWS: u64 = 2 * ROWS;
        /// What its inputs store.
        const INPUT_BYTES: u64 = 1 << 30;
        /// What it writes.
        const OUTPUT_BYTES: u64 = 1 << 29;
        let indexed = MergeMemory {
            indexed: true,
            ..MergeMemory::default()
        };
        let training = MergeMemory {
            training_row_bytes: VECTOR_BYTES,
            ..indexed
        };
        let mapped = MergeMemory {
            reclaimable: true,
            ..indexed
        };
        let both = MergeMemory {
            reclaimable: true,
            ..training
        };
        let held =
            |memory: MergeMemory| memory.footprint(INPUT_BYTES, OUTPUT_BYTES, ROWS, STORED_ROWS, 1);
        let widths = InputWidths {
            input_rows: Some(STORED_ROWS),
            ..InputWidths::default()
        };
        let charged = indexed.charge(ROWS, 1, INPUT_BYTES, None, widths);
        assert!(charged > 0, "guard: an indexed merge charges its maps");
        assert_eq!(
            held(mapped),
            charged,
            "a mapped merge holds its charge alone"
        );
        assert_eq!(
            held(indexed) - held(mapped),
            INPUT_BYTES + OUTPUT_BYTES,
            "and not its files"
        );
        assert_eq!(
            held(both) - held(mapped),
            ROWS / 4 * VECTOR_BYTES,
            "beside its training rows"
        );
    }

    /// What a reclaim writes has no deleted rows, so the next pass never
    /// selects it again.
    #[test]
    fn a_reclaimed_superfile_is_not_selected_again() {
        let cfg = reclaim_cfg();
        let full = seg(1, 150, 1_000, 300);
        let jobs = select(from_ref(&full), &cfg);
        assert_eq!(jobs.len(), 1);
        let job = &jobs[0];
        let output = SuperfileStats {
            superfile_id: Uuid::from_u128(3),
            size_bytes: job.estimated_output_bytes,
            n_docs: job.live_docs,
            tombstoned_docs: 0,
            ..seg(3, 0, 0, 0)
        };
        assert!(output.size_bytes >= mib(cfg.target_superfile_size_mb));
        assert!(select(from_ref(&output), &cfg).is_empty());
    }

    #[test]
    fn pending_job_emit_requires_two_inputs_without_a_reclaim() {
        // A single input with no deleted rows to reclaim never emits, even if
        // it reaches the fill floor and the count trigger (emit takes a
        // pre-clamped count of 2, so one input clears neither the size nor
        // the count leg). Only a reclaim emits a job of one input.
        let mut jobs = Vec::new();
        let mut p = PendingJob::default();
        p.push(&seg(1, 200, 1000, 0), mib(1024));
        p.emit(&[], 0, 2, None, &mut jobs);
        assert!(jobs.is_empty(), "single-input job must not emit");
        // Reset to default after emit attempt.
        assert_eq!(p.members.len(), 0);
        assert_eq!(p.live_bytes, 0);
    }
    /// A file holding a column in a type the table has moved on from is a
    /// compaction input whatever its size: alone, above the target, below
    /// the fill floor. An ordinary file of the same shape stays out.
    #[test]
    fn a_stale_typed_file_is_rewritten_however_large_or_lonely() {
        let cfg = CompactionSettings {
            target_superfile_size_mb: 100,
            min_fill_percent: 80,
            min_superfiles_for_merge: 4,
            ..CompactionSettings::default()
        };
        let mut lonely = seg(1, 10, 1_000, 0);
        assert!(
            select(&[lonely.clone()], &cfg).is_empty(),
            "a small file alone waits"
        );
        lonely.stale_type = true;
        let jobs = select(&[lonely.clone()], &cfg);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].inputs, vec![lonely.superfile_id]);

        let mut huge = seg(2, 500, 1_000, 0);
        assert!(
            select(from_ref(&huge), &cfg).is_empty(),
            "a target-sized file is left alone"
        );
        huge.stale_type = true;
        let jobs = select(from_ref(&huge), &cfg);
        assert_eq!(jobs.len(), 1, "unless its type is stale");
        assert_eq!(jobs[0].inputs, vec![huge.superfile_id]);
    }

    /// A stale file packs with ordinary candidates of its partition; the
    /// job it lands in runs even when it would otherwise be too small.
    #[test]
    fn a_stale_typed_file_packs_with_its_neighbours() {
        let cfg = CompactionSettings {
            target_superfile_size_mb: 100,
            min_fill_percent: 80,
            min_superfiles_for_merge: 4,
            ..CompactionSettings::default()
        };
        let mut stale = seg(1, 10, 1_000, 0);
        stale.stale_type = true;
        let fresh = seg(2, 10, 1_000, 0);
        let jobs = select(&[stale.clone(), fresh.clone()], &cfg);
        assert_eq!(jobs.len(), 1);
        let mut inputs = jobs[0].inputs.clone();
        inputs.sort();
        assert_eq!(inputs, vec![stale.superfile_id, fresh.superfile_id]);
    }
}
