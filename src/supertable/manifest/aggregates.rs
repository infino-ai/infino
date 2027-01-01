// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Per-`ManifestPart` aggregate skip summaries — writer-side.
//!
//! When the writer commits a manifest part containing N
//! superfiles, [`compute`] walks the superfiles and produces the
//! list-level aggregate values that drive list-level prune
//! pruning:
//!
//! - `id_range`: `(min(seg.id_min), max(seg.id_max))`.
//! - `scalar_stats_agg`: per scalar column, column-wise min /
//!   max across all superfiles. Encoded as length-1 Arrow IPC
//!   bytes (same encoding `ManifestPartEntry` uses).
//! - `fts_summary_agg`: per FTS column, the union of the superfiles'
//!   [`FtsSummaryAgg`]s — bloom bit-OR union + `(min(min_term),
//!   max(max_term))` term-range union — folded over the part's
//!   superfiles.
//!
//! The bloom union is exact for "any superfile contained this term"
//! (the block-and-mask scheme is positional). `n_terms_distinct` is a
//! deferred planner hint; a true HLL-based distinct-term union lands
//! when measured.

use std::{
    cmp::{max, min},
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};

use arrow_array::{ArrayRef, UInt64Array};
use rustc_hash::FxHashMap;

use crate::{
    superfile::fts::reader::ColumnLengthStats,
    supertable::{
        manifest::{
            SuperfileEntry,
            bloom::Bloom,
            encoding::detach_bound,
            list::{FtsSummaryAgg, ManifestPartEntry, ScalarStatsAgg},
        },
        schema::FieldId,
    },
};

/// All three aggregate buckets for one [`ManifestPartEntry`].
/// Built by [`compute`] and inserted verbatim into the entry.
#[derive(Debug, Default)]
pub struct AggregateSet {
    pub id_range: (i128, i128),
    /// Shared with the entry built from it, and from there with every list
    /// that carries the entry forward (see [`ManifestPartEntry`]).
    pub scalar_stats_agg: Arc<HashMap<FieldId, ScalarStatsAgg>>,
    /// Shared the same way.
    pub fts_summary_agg: Arc<BTreeMap<FieldId, FtsSummaryAgg>>,
}

/// Build the aggregate set for one manifest part from its
/// superfile list.
///
/// Empty `superfiles` → all-default `AggregateSet` (id_range
/// `(0, 0)`, empty maps). The list-level pruner treats empty
/// maps as "no info on these columns" and defaults to
/// "always-keep" — correctness is preserved.
#[cfg(test)]
pub fn compute(
    superfiles: &[Arc<SuperfileEntry>],
    base_part: Option<&ManifestPartEntry>,
) -> AggregateSet {
    let summaries = match base_part {
        Some(base_part) if superfiles.is_empty() => Arc::clone(&base_part.fts_summary_agg),
        base_part => {
            let mut summaries = fts_summary_agg(superfiles);
            if let Some(base_part) = base_part {
                FtsSummaryAgg::merge(&mut summaries, &base_part.fts_summary_agg);
            }
            Arc::new(summaries)
        }
    };
    AggregateSet {
        fts_summary_agg: summaries,
        ..compute_bounds(superfiles, base_part)
    }
}

/// The id range and column bounds of `superfiles` folded onto `base_part`'s.
/// The full-text summaries are left empty: a part folds them from every
/// superfile it holds ([`fts_summary_agg`]), not onto its base's.
pub fn compute_bounds(
    superfiles: &[Arc<SuperfileEntry>],
    base_part: Option<&ManifestPartEntry>,
) -> AggregateSet {
    if superfiles.is_empty() {
        return base_part
            .map(|b| AggregateSet {
                id_range: (b.id_range.0, b.id_range.1),
                scalar_stats_agg: Arc::clone(&b.scalar_stats_agg),
                fts_summary_agg: Arc::default(),
            })
            .unwrap_or_default();
    }

    let mut id_min = superfiles.iter().map(|s| s.id_min).min().unwrap_or(0);
    let mut id_max = superfiles.iter().map(|s| s.id_max).max().unwrap_or(0);
    let ScalarRollup {
        mut scalar_stats_agg,
        conflicted,
    } = scalar_stats_agg(superfiles);
    let birth_min = superfiles
        .iter()
        .map(|entry| entry.birth_version)
        .min()
        .unwrap_or(0);
    let birth_max = superfiles
        .iter()
        .map(|entry| entry.birth_version)
        .max()
        .unwrap_or(0);
    scalar_stats_agg.insert(
        FieldId::BIRTH_VERSION,
        ScalarStatsAgg {
            min: Arc::new(UInt64Array::from(vec![birth_min])) as ArrayRef,
            max: Arc::new(UInt64Array::from(vec![birth_max])) as ArrayRef,
            null_count: None,
            sum: None,
            hll: None,
            value_counts: None,
        },
    );

    if let Some(base_part) = base_part {
        id_min = min(id_min, base_part.id_range.0);
        id_max = max(id_max, base_part.id_range.1);
        ScalarStatsAgg::merge(&mut scalar_stats_agg, &base_part.scalar_stats_agg);
        // A column the new superfiles disagree on the type of stays out:
        // the base part's bounds alone would describe only its superfiles.
        for column in &conflicted {
            scalar_stats_agg.remove(column);
        }
    }

    AggregateSet {
        id_range: (id_min, id_max),
        scalar_stats_agg: Arc::new(scalar_stats_agg),
        fts_summary_agg: Arc::default(),
    }
}

/// Per-FTS-column length totals summed over every superfile of a part,
/// the exact sums table-wide scoring statistics fold from. `None` when any
/// superfile's totals are unknown.
pub fn fts_length_totals(
    superfiles: &[Arc<SuperfileEntry>],
) -> Option<BTreeMap<FieldId, ColumnLengthStats>> {
    let mut totals: BTreeMap<FieldId, ColumnLengthStats> = BTreeMap::new();
    for sf in superfiles {
        for (column, summary) in &sf.fts_summary {
            totals
                .entry(*column)
                .or_default()
                .merge_with(&summary.length_stats?);
        }
    }
    Some(totals)
}

// ---------------------------------------------------------
// Scalar stats: per column, fold the superfiles' aggregates.
// ---------------------------------------------------------

/// A part's per-column rollup, with the columns the fold could not roll up.
struct ScalarRollup {
    scalar_stats_agg: HashMap<FieldId, ScalarStatsAgg>,
    /// Columns whose bounds differ in type between superfiles. Once
    /// conflicted a column stays out of the rollup: bounds folded from the
    /// superfiles after the conflict alone would describe only those, and
    /// the part-level pruner would act on them.
    conflicted: HashSet<FieldId>,
}

fn scalar_stats_agg(superfiles: &[Arc<SuperfileEntry>]) -> ScalarRollup {
    // The list reads a part's rollup for its bounds and its null count: the
    // list-level pruner compares a filter against min/max, the IS NULL prune
    // asks whether the part can hold a null, and the drain reads the birth
    // version range. The sum, the HLL sketch and the value table are read
    // from the superfiles' own entries, never from a part's rollup, yet
    // carrying them here put a 1 KiB sketch and a value table for every
    // field of every part into the list: a table of 3,882 fields had a
    // 247 MB JSON list at 46 parts, rewritten at every commit and parsed
    // whole by every handle. So the fold reads each superfile's bounds and
    // null count in place and never builds the rest: a rebuild over a big
    // part otherwise decoded every value table only to drop it. Per column
    // the fold is `merge_with`'s: min/max take the extremes and the null
    // count folds while every contributor carries it. A column whose types
    // disagree between superfiles is dropped from the rollup, for the rest
    // of the fold (no info, so the pruner keeps the part), rather than kept
    // with bounds that cover only some of the superfiles.
    let mut out: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
    let mut conflicted: HashSet<FieldId> = HashSet::new();
    for seg in superfiles {
        for (column, stats) in seg.scalar_stats.columns() {
            if conflicted.contains(&column) {
                continue;
            }
            // A section row's bound is a slice of its group's column; the
            // rollup outlives the section's residency, so it takes a copy.
            let (Ok(min), Ok(max)) = (detach_bound(&stats.min()), detach_bound(&stats.max()))
            else {
                conflicted.insert(column);
                out.remove(&column);
                continue;
            };
            let bounds = ScalarStatsAgg {
                min,
                max,
                null_count: stats.null_count(),
                sum: None,
                hll: None,
                value_counts: None,
            };
            match out.get_mut(&column) {
                Some(existing) => {
                    if existing.merge_with(&bounds).is_err() {
                        out.remove(&column);
                        conflicted.insert(column);
                    }
                }
                None => {
                    out.insert(column, bounds);
                }
            }
        }
    }
    ScalarRollup {
        scalar_stats_agg: out,
        conflicted,
    }
}

// ---------------------------------------------------------
// FTS summary aggregate: fold the superfiles' summaries.
// ---------------------------------------------------------

/// The per-column full-text summaries of a part holding `superfiles`:
/// ranges widen through `FtsSummaryAgg::merge_with`, and blooms union in one
/// pass, or none if a superfile has none. A column is indexed from the
/// moment it is added, so a superfile with no summary for it holds no value
/// in it. The flag index is the one exception, and part pruning does not
/// read it.
pub fn fts_summary_agg(superfiles: &[Arc<SuperfileEntry>]) -> BTreeMap<FieldId, FtsSummaryAgg> {
    let mut folded: FxHashMap<FieldId, FtsFold<'_>> = FxHashMap::default();
    for seg in superfiles {
        for (col, summary) in &seg.fts_summary {
            folded
                .entry(*col)
                .and_modify(|fold| fold.add(summary))
                .or_insert_with(|| FtsFold::of(summary));
        }
    }
    folded
        .into_iter()
        .map(|(col, fold)| (col, fold.finish()))
        .collect()
}

/// One column's summaries as they fold. It borrows from them until the end:
/// every commit folds each superfile of the part it adds to, and copying term
/// ranges on the way was a good part of a commit to a wide table.
struct FtsFold<'a> {
    /// `None` once a superfile has no bloom. Kept aside and unioned once:
    /// folding pairwise would copy the growing union once per superfile.
    blooms: Option<Vec<&'a Bloom>>,
    n_terms_distinct: u64,
    term_range: Option<(&'a [u8], &'a [u8])>,
    length_stats: Option<ColumnLengthStats>,
}

impl<'a> FtsFold<'a> {
    fn of(summary: &'a FtsSummaryAgg) -> Self {
        Self {
            blooms: summary.term_bloom.as_ref().map(|bloom| vec![bloom]),
            n_terms_distinct: summary.n_terms_distinct,
            term_range: borrowed_range(summary),
            length_stats: summary.length_stats,
        }
    }

    /// Folds `summary` in as [`FtsSummaryAgg::merge_with`] does.
    fn add(&mut self, summary: &'a FtsSummaryAgg) {
        self.blooms = self.blooms.take().and_then(|mut blooms| {
            blooms.push(summary.term_bloom.as_ref()?);
            Some(blooms)
        });
        self.n_terms_distinct = self.n_terms_distinct.max(summary.n_terms_distinct);
        self.term_range = match (self.term_range, borrowed_range(summary)) {
            (Some((a_min, a_max)), Some((b_min, b_max))) => {
                Some((a_min.min(b_min), a_max.max(b_max)))
            }
            (one, other) => one.or(other),
        };
        self.length_stats = ColumnLengthStats::fold(self.length_stats, summary.length_stats);
    }

    fn finish(self) -> FtsSummaryAgg {
        FtsSummaryAgg {
            term_bloom: self.blooms.and_then(|blooms| Bloom::union_all(&blooms)),
            n_terms_distinct: self.n_terms_distinct,
            term_range: self
                .term_range
                .map(|(min, max)| (min.to_vec(), max.to_vec())),
            length_stats: self.length_stats,
            // The average one file was built at says nothing about a part,
            // and the list does not store it.
            baked_avgdl: None,
        }
    }
}

fn borrowed_range(summary: &FtsSummaryAgg) -> Option<(&[u8], &[u8])> {
    summary
        .term_range
        .as_ref()
        .map(|(min, max)| (min.as_slice(), max.as_slice()))
}

/// [`fts_length_totals`] of the superfiles `summaries` was folded from
/// ([`fts_summary_agg`]), which already summed them.
pub fn length_totals_of(
    summaries: &BTreeMap<FieldId, FtsSummaryAgg>,
) -> Option<BTreeMap<FieldId, ColumnLengthStats>> {
    summaries
        .iter()
        .map(|(column, summary)| Some((*column, summary.length_stats?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_array::{
        ArrayRef, BooleanArray, Int32Array, Int64Array, LargeStringArray, StringArray,
    };
    use bytes::Bytes;
    use datafusion::scalar::ScalarValue;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use uuid::Uuid;

    use super::*;
    use crate::{
        superfile::vector::layout::VectorLayout,
        supertable::{
            manifest::{
                ConstantColumns, FtsSummaryAgg, ScalarStats, ScalarStatsAgg, SuperfileEntry,
                SuperfileUri,
                bloom::BloomBuilder,
                part::{ContentHash, PartId},
                summaries::{SummariesSection, rows_from_entries},
            },
            schema::FieldId,
        },
        test_helpers::fid,
    };

    /// A `ManifestPartEntry` standing in for an existing part, carrying the
    /// given id range + per-column scalar aggregates (empty fts/vector aggs).
    fn base_entry(
        id_range: (i128, i128),
        scalar_stats_agg: HashMap<FieldId, ScalarStatsAgg>,
    ) -> ManifestPartEntry {
        ManifestPartEntry {
            rollups: Default::default(),
            part_id: PartId(uuid::Uuid::from_bytes([0xb; 16])),
            uri: "manifests/part-base.avro.zst".into(),
            n_superfiles: 1,
            size_bytes_compressed: 1,
            size_bytes_uncompressed: 1,
            content_hash: ContentHash([0u8; 32]),
            routing: None,
            id_range,
            scalar_stats_agg: Arc::new(scalar_stats_agg),
            fts_summary_agg: Default::default(),
            fts_length_totals: None,
            summaries: None,
        }
    }

    /// A single-column i64 scalar-stats table, for building `base_entry`s.
    fn scalar_i64(col: &str, vals: Vec<i64>) -> HashMap<FieldId, ScalarStatsAgg> {
        let arr: ArrayRef = Arc::new(Int64Array::from(vals));
        let mut m = HashMap::new();
        m.insert(
            fid(col),
            ScalarStatsAgg::from_column(&arr).expect("i64 is orderable"),
        );
        m
    }

    #[test]
    fn compute_stamps_part_birth_version_range() {
        let mut first = (*seg_with_string_minmax("title", "a", "b", false)).clone();
        first.birth_version = 3;
        let mut second = (*seg_with_string_minmax("title", "c", "d", false)).clone();
        second.birth_version = 9;
        let aggregate = compute(&[Arc::new(first), Arc::new(second)], None);
        let birth = aggregate
            .scalar_stats_agg
            .get(&FieldId::BIRTH_VERSION)
            .expect("birth aggregate");
        let min = birth
            .min
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("u64 min");
        let max = birth
            .max
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("u64 max");
        assert_eq!((min.value(0), max.value(0)), (3, 9));
    }

    fn seg_with_string_minmax(col: &str, min: &str, max: &str, large: bool) -> Arc<SuperfileEntry> {
        let (mn, mx): (ArrayRef, ArrayRef) = if large {
            (
                Arc::new(LargeStringArray::from(vec![Some(min)])),
                Arc::new(LargeStringArray::from(vec![Some(max)])),
            )
        } else {
            (
                Arc::new(StringArray::from(vec![Some(min)])),
                Arc::new(StringArray::from(vec![Some(max)])),
            )
        };
        let mut cols = HashMap::new();
        cols.insert(fid(col), ScalarStatsAgg::from_min_max(mn, mx));
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: uuid::Uuid::new_v4(),
            uri: SuperfileUri::new_v4(),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: cols.into(),
            fts_summary: HashMap::<FieldId, FtsSummaryAgg>::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    fn string_val(arr: &ArrayRef) -> String {
        if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
            return a.value(0).to_string();
        }
        if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
            return a.value(0).to_string();
        }
        panic!(
            "expected Utf8 or LargeUtf8 column; got {:?}",
            arr.data_type()
        );
    }

    #[test]
    fn scalar_stats_agg_unions_utf8_min_max_across_superfiles() {
        let segs = vec![
            seg_with_string_minmax("title", "alpha", "delta", false),
            seg_with_string_minmax("title", "bravo", "echo", false),
        ];
        let aggs = scalar_stats_agg(&segs).scalar_stats_agg;
        let agg = aggs.get(&fid("title")).expect("title agg present");
        assert_eq!(string_val(&agg.min), "alpha");
        assert_eq!(string_val(&agg.max), "echo");
    }

    #[test]
    fn scalar_stats_agg_unions_large_utf8_min_max_across_superfiles() {
        let segs = vec![
            seg_with_string_minmax("body", "mango", "papaya", true),
            seg_with_string_minmax("body", "apple", "orange", true),
        ];
        let aggs = scalar_stats_agg(&segs).scalar_stats_agg;
        let agg = aggs.get(&fid("body")).expect("body agg present");
        assert_eq!(string_val(&agg.min), "apple");
        assert_eq!(string_val(&agg.max), "papaya");
    }

    /// Build a superfile carrying full per-column stats for one Int64 column
    /// (min/max, null count, exact sum, and the value table a column of a
    /// few values gets in place of a sketch), via `from_column`.
    fn seg_with_i64(col: &str, vals: Vec<i64>) -> Arc<SuperfileEntry> {
        let arr: ArrayRef = Arc::new(Int64Array::from(vals));
        let mut cols = HashMap::new();
        cols.insert(
            fid(col),
            ScalarStatsAgg::from_column(&arr).expect("i64 is orderable"),
        );
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: uuid::Uuid::new_v4(),
            uri: SuperfileUri::new_v4(),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: cols.into(),
            fts_summary: HashMap::<FieldId, FtsSummaryAgg>::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    fn i64_val(arr: &ArrayRef) -> i64 {
        arr.as_any()
            .downcast_ref::<Int64Array>()
            .expect("int64 array")
            .value(0)
    }

    #[test]
    fn scalar_stats_agg_folds_null_counts_and_drops_sum_sketch_and_table() {
        // Two superfiles, same column: min/max take the extremes and the
        // null count folds; the sum, the sketch and the value table are
        // read from the superfiles' own entries, so the rollup drops them.
        let segs = vec![
            seg_with_i64("n", vec![10, 50]),
            seg_with_i64("n", vec![5, 30]),
        ];
        let aggs = scalar_stats_agg(&segs).scalar_stats_agg;
        let agg = aggs.get(&fid("n")).expect("n agg present");
        assert_eq!(i64_val(&agg.min), 5);
        assert_eq!(i64_val(&agg.max), 50);
        assert_eq!(agg.null_count, Some(0)); // no nulls in either
        assert!(agg.sum.is_none(), "the rollup carries no sum");
        assert!(agg.hll.is_none(), "the rollup carries no sketch");
        assert!(
            agg.value_counts.is_none(),
            "the rollup carries no value table"
        );
    }

    /// The fold reads a sectioned superfile's bounds and null count in
    /// place and comes to the same rollup as over the decoded statistics.
    #[test]
    fn scalar_stats_agg_folds_sectioned_entries_as_it_folds_decoded_ones() {
        let decoded = vec![
            seg_with_i64("n", vec![10, 50]),
            seg_with_i64("n", vec![5, 30]),
        ];
        let ids: Vec<Uuid> = decoded.iter().map(|seg| seg.superfile_id).collect();
        let bytes = SummariesSection::encode(PartId::new_v4(), &ids, rows_from_entries(&decoded))
            .expect("encode");
        let section = Arc::new(SummariesSection::parse(Bytes::from(bytes)).expect("parse"));
        let sectioned: Vec<Arc<SuperfileEntry>> = decoded
            .iter()
            .enumerate()
            .map(|(row, seg)| {
                Arc::new(SuperfileEntry {
                    scalar_stats: ScalarStats::in_section(Arc::clone(&section), row as u32, seg),
                    ..(**seg).clone()
                })
            })
            .collect();
        let from_decoded = scalar_stats_agg(&decoded).scalar_stats_agg;
        let from_sectioned = scalar_stats_agg(&sectioned).scalar_stats_agg;
        assert_eq!(from_decoded, from_sectioned);
        let agg = from_sectioned.get(&fid("n")).expect("n agg present");
        assert_eq!((i64_val(&agg.min), i64_val(&agg.max)), (5, 50));
        assert_eq!(agg.null_count, Some(0));
        assert!(agg.sum.is_none() && agg.hll.is_none() && agg.value_counts.is_none());
    }

    /// A column the entry records as constant (here a flag false in every
    /// row) gets no row in the summaries section, and the sectioned entry
    /// still answers for it with the statistics of the column, so the fold
    /// is the same.
    #[test]
    fn a_constant_column_has_no_section_row_and_still_folds() {
        let (n, flag) = (fid("n"), fid("flag"));
        let rows = 3u64;
        let bools: ArrayRef = Arc::new(BooleanArray::from(vec![false; rows as usize]));
        let ints: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let mut cols = HashMap::new();
        cols.insert(n, ScalarStatsAgg::from_column(&ints).expect("i64 stats"));
        cols.insert(
            flag,
            ScalarStatsAgg::from_column(&bools).expect("bool stats"),
        );
        let flag_stats = cols[&flag].clone();
        let constant_columns = ConstantColumns::of_stats(&cols, rows);
        assert!(
            constant_columns
                .as_ref()
                .is_some_and(|all| all.contains(flag) && !all.contains(n))
        );
        let decoded = vec![Arc::new(SuperfileEntry {
            constant_columns,
            n_docs: rows,
            scalar_stats: cols.into(),
            ..(*seg_with_i64("n", vec![1, 3])).clone()
        })];
        let ids: Vec<Uuid> = decoded.iter().map(|seg| seg.superfile_id).collect();
        let bytes = SummariesSection::encode(PartId::new_v4(), &ids, rows_from_entries(&decoded))
            .expect("encode");
        let section = Arc::new(SummariesSection::parse(Bytes::from(bytes)).expect("parse"));
        assert!(section.column(0, flag).is_none(), "no row for the flag");
        assert!(section.column(0, n).is_some());
        let sectioned = ScalarStats::in_section(Arc::clone(&section), 0, &decoded[0]);
        let read = sectioned.column(flag).expect("answered").stats();
        assert_eq!(read, flag_stats);
        assert_eq!(
            read.value_counts
                .as_ref()
                .and_then(|t| t.rows_holding(&[ScalarValue::Boolean(Some(false))])),
            Some(rows)
        );
        let mut keys: Vec<FieldId> = sectioned.columns().into_iter().map(|(c, _)| c).collect();
        keys.sort();
        let mut want = vec![n, flag];
        want.sort();
        assert_eq!(keys, want);
        assert!(!sectioned.is_empty());
        let as_sectioned = vec![Arc::new(SuperfileEntry {
            scalar_stats: sectioned,
            ..(*decoded[0]).clone()
        })];
        assert_eq!(
            scalar_stats_agg(&decoded).scalar_stats_agg,
            scalar_stats_agg(&as_sectioned).scalar_stats_agg
        );
    }

    /// A column whose bounds change type between superfiles stays out of
    /// the rollup for the rest of the fold and out of the merge with the
    /// base part: bounds from the superfiles after the conflict alone
    /// would cover only those, and the part-level pruner would drop the
    /// part for a value the earlier superfiles hold.
    #[test]
    fn a_column_conflicted_between_superfiles_never_re_enters_the_rollup() {
        let narrow = |col: &str, lo: i32, hi: i32| -> Arc<SuperfileEntry> {
            let arr: ArrayRef = Arc::new(Int32Array::from(vec![lo, hi]));
            let mut cols = HashMap::new();
            cols.insert(
                fid(col),
                ScalarStatsAgg::from_column(&arr).expect("i32 is orderable"),
            );
            let mut entry = (*seg_with_i64("other", vec![1])).clone();
            entry.scalar_stats = cols.into();
            Arc::new(entry)
        };
        // Int32, then Int64, then Int32 again: the last superfile must not
        // re-enter the column as if it were the first.
        let segs = vec![
            narrow("n", 1, 10),
            seg_with_i64("n", vec![100, 200]),
            narrow("n", 5, 6),
        ];
        let rollup = scalar_stats_agg(&segs);
        assert!(!rollup.scalar_stats_agg.contains_key(&fid("n")));
        assert!(rollup.conflicted.contains(&fid("n")));

        // Nor through the base part's rollup, which covers other superfiles.
        let base = base_entry((0, 9), scalar_i64("n", vec![50, 60]));
        let aggregate = compute(&segs, Some(&base));
        assert!(
            !aggregate.scalar_stats_agg.contains_key(&fid("n")),
            "the base's bounds alone would describe only its superfiles"
        );
        assert!(
            aggregate
                .scalar_stats_agg
                .contains_key(&FieldId::BIRTH_VERSION)
        );
    }

    #[test]
    fn scalar_stats_agg_drops_additive_when_a_superfile_lacks_the_stat() {
        // One superfile carries full stats; the other carries only min/max
        // (e.g. an older segment). The additive stats become unknowable at
        // the part level, but min/max still union.
        let bounds_only = {
            let mn: ArrayRef = Arc::new(Int64Array::from(vec![3]));
            let mx: ArrayRef = Arc::new(Int64Array::from(vec![4]));
            let mut cols = HashMap::new();
            cols.insert(fid("n"), ScalarStatsAgg::from_min_max(mn, mx));
            Arc::new(SuperfileEntry {
                constant_columns: None,
                physical_schema: None,
                stem: None,
                birth_version: 0,
                superfile_id: uuid::Uuid::new_v4(),
                uri: SuperfileUri::new_v4(),
                n_docs: 1,
                id_min: 0,
                id_max: 0,
                scalar_stats: cols.into(),
                fts_summary: HashMap::<FieldId, FtsSummaryAgg>::new(),
                vector_summary: HashMap::new(),
                partition_key: Vec::new(),
                partition_hint: None,
                vector_layout: VectorLayout::Ivf,
                subsection_offsets: None,
            })
        };
        let segs = vec![seg_with_i64("n", vec![1, 100]), bounds_only];
        let aggs = scalar_stats_agg(&segs).scalar_stats_agg;
        let agg = aggs.get(&fid("n")).expect("n agg present");
        // min/max union across both.
        assert_eq!(i64_val(&agg.min), 1);
        assert_eq!(i64_val(&agg.max), 100);
        // Additive stats drop to None because one contributor lacks them.
        assert!(agg.sum.is_none(), "sum unknowable when a segment lacks it");
        assert!(agg.null_count.is_none());
        assert!(agg.hll.is_none());
    }

    #[test]
    fn compute_empty_superfiles_with_base_part_returns_base_aggregates() {
        // No new superfiles, but an existing part is supplied → `compute`
        // carries the base part's aggregates forward verbatim (the rebalance
        // "nothing new for this partition" case), shared rather than copied.
        let mut base = base_entry((100, 200), scalar_i64("n", vec![5, 9]));
        base.fts_summary_agg = Arc::new(BTreeMap::from([(
            fid("body"),
            FtsSummaryAgg {
                n_terms_distinct: 7,
                ..FtsSummaryAgg::default()
            },
        )]));
        let aggs = compute(&[], Some(&base));
        assert_eq!(aggs.id_range, (100, 200));
        let n = aggs
            .scalar_stats_agg
            .get(&fid("n"))
            .expect("n carried forward");
        assert_eq!(i64_val(&n.min), 5);
        assert_eq!(i64_val(&n.max), 9);
        assert!(Arc::ptr_eq(&aggs.scalar_stats_agg, &base.scalar_stats_agg));
        assert!(Arc::ptr_eq(&aggs.fts_summary_agg, &base.fts_summary_agg));
    }

    #[test]
    fn compute_empty_superfiles_without_base_part_is_default() {
        // The `None` arm of the empty-superfiles branch → all-default.
        let aggs = compute(&[], None);
        assert_eq!(aggs.id_range, (0, 0));
        assert!(aggs.scalar_stats_agg.is_empty());
    }

    #[test]
    fn compute_nonempty_superfiles_folds_base_part() {
        // New superfiles for column "n"; the base part spans a wider id range
        // on both ends and also carries a column "m" the new superfiles lack.
        // The fold must: extend id_range to cover both, merge "n", and carry
        // "m" forward.
        let new_segs = vec![seg_with_i64("n", vec![20, 80])]; // seg id_range is (0, 0)
        let mut base_scalar = scalar_i64("n", vec![10, 60]);
        base_scalar.extend(scalar_i64("m", vec![1, 2]));
        // Base id_range (-5, 200) straddles the segs' (0, 0) on both ends.
        let base = base_entry((-5, 200), base_scalar);

        let aggs = compute(&new_segs, Some(&base));

        // id_range = (min(0, -5), max(0, 200)).
        assert_eq!(aggs.id_range, (-5, 200));
        // "n" merged across new superfiles + base: min(20, 10), max(80, 60).
        let n = aggs.scalar_stats_agg.get(&fid("n")).expect("n");
        assert_eq!(i64_val(&n.min), 10);
        assert_eq!(i64_val(&n.max), 80);
        // "m" exists only in the base part → carried forward by the merge.
        let m = aggs.scalar_stats_agg.get(&fid("m")).expect("m from base");
        assert_eq!(i64_val(&m.min), 1);
        assert_eq!(i64_val(&m.max), 2);
    }

    /// A superfile written to storage, with no bloom, whose `title` terms run
    /// from `min` to `max`.
    fn titled(min: &str, max: &str) -> Arc<SuperfileEntry> {
        let mut entry = (*seg_with_i64("n", vec![1])).clone();
        entry.fts_summary = HashMap::from([(
            fid("title"),
            FtsSummaryAgg {
                term_bloom: None,
                n_terms_distinct: 2,
                term_range: Some((min.into(), max.into())),
                length_stats: Some(ColumnLengthStats {
                    total_tokens: 2,
                    n_scored_docs: 1,
                }),
                baked_avgdl: None,
            },
        )]);
        Arc::new(entry)
    }

    /// A superfile titled `term`, its bloom `n_blocks` wide, or none.
    fn bloomed(term: &str, n_blocks: Option<usize>) -> Arc<SuperfileEntry> {
        let mut entry = (*titled(term, term)).clone();
        let summary = entry.fts_summary.get_mut(&fid("title")).expect("titled");
        summary.term_bloom = n_blocks.map(|n| {
            let mut bloom = BloomBuilder::with_n_blocks(n);
            bloom.insert(term.as_bytes());
            bloom.finish()
        });
        Arc::new(entry)
    }

    /// The one-pass bloom union matches folding the superfiles pairwise, at
    /// mixed sizes, and a superfile with no bloom leaves the part none.
    #[test]
    fn a_part_bloom_is_the_union_of_its_superfiles_blooms() {
        let superfiles = [
            bloomed("alpha", Some(16)),
            bloomed("bravo", Some(4)),
            bloomed("charlie", Some(8)),
        ];
        let rollup = fts_summary_agg(&superfiles);
        let bloom = rollup[&fid("title")]
            .term_bloom
            .as_ref()
            .expect("all bloomed");

        let mut pairwise = superfiles[0].fts_summary[&fid("title")].clone();
        for seg in &superfiles[1..] {
            pairwise.merge_with(&seg.fts_summary[&fid("title")]);
        }
        let expected = pairwise.term_bloom.expect("pairwise union");
        assert_eq!(bloom.to_bytes(), expected.to_bytes());
        for term in ["alpha", "bravo", "charlie"] {
            assert!(
                bloom.contains(term.as_bytes()),
                "{term} is in the part bloom"
            );
        }

        let mut unbloomed = superfiles.to_vec();
        unbloomed.push(bloomed("delta", None));
        assert!(
            fts_summary_agg(&unbloomed)[&fid("title")]
                .term_bloom
                .is_none()
        );
    }

    /// Folding a part's superfiles at once gives what merging their summaries
    /// one after another does, for every fact and whichever are unknown, and
    /// the length totals read off it are the ones summed from the superfiles.
    #[test]
    fn a_fold_matches_merging_one_after_another() {
        const CASES: u64 = 200;
        const COLUMNS: u32 = 4;
        let mut rng = StdRng::seed_from_u64(0xF01D);
        for _ in 0..CASES {
            let superfiles: Vec<Arc<SuperfileEntry>> = (0..rng.random_range(0..6))
                .map(|_| {
                    let term = |rng: &mut StdRng| format!("t{}", rng.random_range(0..9));
                    let mut entry = (*titled("x", "x")).clone();
                    entry.fts_summary = (0..COLUMNS)
                        .filter(|_| rng.random_bool(0.8))
                        .collect::<Vec<_>>()
                        .into_iter()
                        .map(|column| {
                            let (a, b) = (term(&mut rng), term(&mut rng));
                            let bloomed = bloomed(&a, rng.random_bool(0.8).then_some(4));
                            let mut summary = bloomed.fts_summary[&fid("title")].clone();
                            summary.term_range = rng
                                .random_bool(0.8)
                                .then(|| (a.clone().min(b.clone()).into(), a.max(b).into()));
                            summary.n_terms_distinct = rng.random_range(0..9);
                            summary.length_stats =
                                rng.random_bool(0.9).then(|| ColumnLengthStats {
                                    total_tokens: rng.random_range(0..99),
                                    n_scored_docs: rng.random_range(0..9),
                                });
                            summary.baked_avgdl = Some(1.5);
                            (FieldId(column), summary)
                        })
                        .collect();
                    Arc::new(entry)
                })
                .collect();

            let mut merged: BTreeMap<FieldId, FtsSummaryAgg> = BTreeMap::new();
            for superfile in &superfiles {
                let one = superfile
                    .fts_summary
                    .iter()
                    .map(|(column, summary)| (*column, summary.clone()))
                    .collect();
                FtsSummaryAgg::merge(&mut merged, &one);
            }
            // A part records no average, even over a single superfile.
            merged.values_mut().for_each(|s| s.baked_avgdl = None);

            let folded = fts_summary_agg(&superfiles);
            assert_eq!(format!("{folded:?}"), format!("{merged:?}"));
            assert_eq!(length_totals_of(&folded), fts_length_totals(&superfiles));
        }
    }

    /// A superfile whose column holds no terms still summarizes it: folded
    /// first or last, the part keeps the column and its range widens by
    /// nothing.
    #[test]
    fn a_superfile_with_no_terms_keeps_the_column_and_widens_nothing() {
        let mut empty = (*titled("x", "x")).clone();
        let summary = empty.fts_summary.get_mut(&fid("title")).expect("titled");
        summary.term_range = None;
        let (empty, ranged) = (Arc::new(empty), titled("echo", "golf"));

        for superfiles in [
            [Arc::clone(&empty), Arc::clone(&ranged)],
            [Arc::clone(&ranged), Arc::clone(&empty)],
        ] {
            let rollup = fts_summary_agg(&superfiles);
            assert_eq!(
                rollup.get(&fid("title")).map(|s| s.term_range.clone()),
                Some(Some(("echo".into(), "golf".into())))
            );
        }
    }
}
