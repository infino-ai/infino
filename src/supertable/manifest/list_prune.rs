// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! List-level skip pruning — reader-side.
//!
//! Walks a `Manifest`'s `parts` and applies the
//! aggregate skip tests in [`ManifestPartEntry`] to identify
//! candidate parts for a given query shape. Survivors are
//! the parts the query layer should load (via
//! [`ManifestSnapshot::part`]) for per-superfile pruning.
//!
//! These functions are standalone — they don't depend on
//! the in-memory `ManifestSnapshot` or its `ManifestPartLoader`.
//! That keeps them testable in isolation and lets the
//! query-layer integration choose its own loading shape.
//!
//! ## Correctness invariants
//!
//! - **Monotonic**: every part the flat (superfile-level) prune
//!   would visit is also a survivor here. Aggregate
//!   summaries are constructed to over-approximate the union
//!   of superfile-level skip data, so a query that matches any
//!   superfile in a part necessarily matches the part's
//!   aggregate.
//! - **"Always-keep" defaults**: parts with empty `*_agg`
//!   entries for the queried column trivially survive (e.g.
//!   pre-aggregate manifests, or entries where a particular
//!   column has no info).
//!
//! [`ManifestSnapshot`]: super::ManifestSnapshot
//! [`ManifestSnapshot::part`]: super::ManifestSnapshot::part
//! [`Manifest`]: super::list::Manifest
//! [`ManifestPartEntry`]: super::list::ManifestPartEntry

use crate::{
    superfile::fts::reader::BoolMode,
    supertable::{
        manifest::{
            list::{Manifest, ManifestPartEntry},
            part::PartId,
            term_range::prefix_upper_bound,
        },
        schema::FieldId,
    },
};

/// Filter the list's parts to those whose
/// `fts_summary_agg[column].term_range` overlaps the prefix
/// `[prefix, prefix_upper_bound)`.
///
/// Parts without an `fts_summary_agg` entry for this column
/// (no info) survive — same "always-keep" treatment the
/// list-level pruner gives to missing aggregates.
///
/// An empty `prefix` (every term matches) keeps every part, as
/// the superfile-level `fts_prefix_skip` does. The term range
/// cannot answer it: a part whose only term is the empty string
/// (a keyword column whose values are all `''`) has an empty
/// `(min, max)`, which the summary records as "no range".
pub fn prune_parts_for_fts_prefix(list: &Manifest, column: FieldId, prefix: &[u8]) -> Vec<PartId> {
    if prefix.is_empty() {
        return list.parts.iter().map(|entry| entry.part_id).collect();
    }
    let upper = prefix_upper_bound(prefix);
    list.parts
        .iter()
        .filter_map(|entry| {
            if part_overlaps_prefix(entry, column, prefix, upper.as_deref()) {
                Some(entry.part_id)
            } else {
                None
            }
        })
        .collect()
}

fn part_overlaps_prefix(
    entry: &ManifestPartEntry,
    column: FieldId,
    prefix: &[u8],
    upper: Option<&[u8]>,
) -> bool {
    let Some(agg) = entry.fts_summary_agg.get(&column) else {
        // No info → always-keep.
        return true;
    };
    let Some((min_term, max_term)) = agg.term_range.as_ref() else {
        // No superfile holds a non-empty term for this column. The
        // empty term may still be there, but only an empty prefix
        // matches it, and the caller keeps every part for that.
        return false;
    };
    // Overlap check: [prefix, upper) intersects [min_term, max_term]
    // iff prefix <= max_term && (upper is None || min_term < upper).
    if prefix > max_term.as_slice() {
        return false;
    }
    !matches!(upper, Some(u) if min_term.as_slice() >= u)
}

/// Filter the list's parts to those whose
/// `fts_summary_agg[column].term_bloom` allows at least one query
/// term (mode = Or) or all of them (mode = And) — i.e. the
/// list-level analogue of superfile-level `fts_bloom_skip`.
///
/// Parts without a bloom union entry for this column (e.g.,
/// pre-aggregate manifests or aggregates that fell back
/// to "no info" due to a shape mismatch) survive — same
/// always-keep treatment as the rest of `list_prune`. An
/// empty `query_terms` slice yields an empty mask; callers
/// should special-case that upstream.
///
/// Used by `bm25_search` (exact-term) to prune entire parts
/// before lazy-loading. Complements
/// `prune_parts_for_fts_prefix` (which uses term-range
/// overlap on prefix queries) and superfile-level
/// `fts_bloom_skip` (applied after a part is loaded).
pub fn prune_parts_for_fts_terms(
    list: &Manifest,
    column: FieldId,
    query_terms: &[&str],
    mode: BoolMode,
) -> Vec<PartId> {
    if query_terms.is_empty() {
        return Vec::new();
    }
    list.parts
        .iter()
        .filter_map(|entry| {
            if part_matches_terms(entry, column, query_terms, mode) {
                Some(entry.part_id)
            } else {
                None
            }
        })
        .collect()
}

fn part_matches_terms(
    entry: &ManifestPartEntry,
    column: FieldId,
    query_terms: &[&str],
    mode: BoolMode,
) -> bool {
    let Some(agg) = entry.fts_summary_agg.get(&column) else {
        return true; // no info → always-keep
    };
    let Some(bloom) = agg.term_bloom.as_ref() else {
        // No bloom info → always-keep (correctness over selectivity).
        return true;
    };
    match mode {
        BoolMode::Or => query_terms.iter().any(|t| bloom.contains(t.as_bytes())),
        BoolMode::And => query_terms.iter().all(|t| bloom.contains(t.as_bytes())),
    }
}

/// Filter the list's parts to those whose `id_range`
/// overlaps the inclusive range `[query_min, query_max]`.
///
/// The id column is `Decimal128(38, 0)` (the supertable-
/// injected `_id` column), so this is the type-specialized
/// hot path for `WHERE _id BETWEEN ? AND ?`. For other
/// scalar columns, use [`prune_parts_for_scalar_min_max_bytes`].
pub fn prune_parts_for_id_range(list: &Manifest, query_min: i128, query_max: i128) -> Vec<PartId> {
    list.parts
        .iter()
        .filter_map(|entry| {
            let (lo, hi) = entry.id_range;
            // `(query_min, query_max)` overlaps `(lo, hi)` iff
            // query_min <= hi && query_max >= lo.
            if query_min <= hi && query_max >= lo {
                Some(entry.part_id)
            } else {
                None
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use arrow_array::{ArrayRef, Decimal128Array, Int64Array};
    use uuid::Uuid;

    use super::*;
    use crate::{
        superfile::fts::reader::ColumnLengthStats,
        supertable::{
            FtsSummaryAgg, ScalarStatsAgg, SuperfileEntry, SuperfileUri, VectorSummary,
            manifest::{
                ScalarStats, aggregates,
                bloom::BloomBuilder,
                list::{FORMAT_VERSION, PartitionStrategy},
                part::ContentHash,
            },
            schema::FieldId,
        },
        test_helpers::fid,
    };

    // ---- Helpers for the aggregates::compute and
    //      prune_parts_for_* tests below.

    fn seg(
        id_min: i128,
        id_max: i128,
        title_terms: &[&str],
        vec_centroid: Option<Vec<f32>>,
    ) -> Arc<SuperfileEntry> {
        let id = Uuid::new_v4();
        let mut fts = HashMap::new();
        if !title_terms.is_empty() {
            let mut bloom = BloomBuilder::with_n_blocks(16);
            for t in title_terms {
                bloom.insert(t.as_bytes());
            }
            let term_range = {
                let mut sorted = title_terms
                    .iter()
                    .map(|t| t.as_bytes().to_vec())
                    .collect::<Vec<_>>();
                sorted.sort();
                (
                    sorted.first().cloned().unwrap_or_default(),
                    sorted.last().cloned().unwrap_or_default(),
                )
            };
            fts.insert(
                fid("title"),
                FtsSummaryAgg::new_with_params(
                    Some(bloom.finish()),
                    title_terms.len() as u32,
                    term_range,
                    ColumnLengthStats::default(),
                    None,
                ),
            );
        }
        let mut vec_summary = HashMap::new();
        if let Some(c) = vec_centroid {
            vec_summary.insert(
                fid("emb"),
                VectorSummary {
                    centroid: c,
                    cells: Vec::new(),
                },
            );
        }
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: ((id_max - id_min) + 1) as u64,
            id_min,
            id_max,
            scalar_stats: ScalarStats::default(),
            fts_summary: fts,
            vector_summary: vec_summary,
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    fn entry_from_superfiles(superfiles: &[Arc<SuperfileEntry>], seed: u8) -> ManifestPartEntry {
        let aggs = aggregates::compute(superfiles, None);
        ManifestPartEntry {
            rollups: Default::default(),
            part_id: PartId(Uuid::from_bytes([seed; 16])),
            uri: format!("manifests/part-{seed:02x}.avro.zst"),
            n_superfiles: superfiles.len() as u64,
            size_bytes_compressed: 1024,
            size_bytes_uncompressed: 4096,
            content_hash: ContentHash([seed; 32]),
            routing: None,
            id_range: aggs.id_range,
            scalar_stats_agg: aggs.scalar_stats_agg,
            fts_summary_agg: aggs.fts_summary_agg,
            fts_length_totals: None,
            summaries: None,
        }
    }

    fn list_with(entries: Vec<ManifestPartEntry>) -> Manifest {
        Manifest {
            drained_ranges: Default::default(),
            global_vector_index: None,
            tombstone_seqs: Default::default(),
            superseded_cells: Default::default(),
            split_checks: Default::default(),
            idempotency: Default::default(),
            format_version: FORMAT_VERSION.into(),
            manifest_id: 1,
            options_hash: ContentHash([0u8; 32]),
            schema: None,
            id_column: "_id".into(),
            commit_token: Uuid::nil(),
            parent_manifest_id: None,
            partition_strategy: PartitionStrategy::Hash {
                column: "_id".into(),
                n_buckets: 64,
            },
            vector_index_storage_prefix: None,
            companions: Default::default(),
            deleted_user_ids_inline: None,
            slow_vector_state_uri: None,
            slow_vector_state_content_hash: None,
            slow_vector_state_centroids: None,
            slow_vector_state_graphs: None,
            slow_vector_state_centroid_graph: None,
            slow_vector_state_centroid_graph_last: None,
            term_index: None,
            term_index_complete: false,
            parts: entries,
        }
    }

    // ---- aggregates::compute — value correctness.

    #[test]
    fn aggregates_compute_empty_returns_default() {
        let aggs = aggregates::compute(&[], None);
        assert_eq!(aggs.id_range, (0, 0));
        assert!(aggs.scalar_stats_agg.is_empty());
        assert!(aggs.fts_summary_agg.is_empty());
    }

    #[test]
    fn aggregates_compute_id_range_is_min_max_across_superfiles() {
        let s_a = seg(100, 199, &["alpha"], None);
        let s_b = seg(0, 99, &["beta"], None);
        let s_c = seg(500, 599, &["gamma"], None);
        let aggs = aggregates::compute(&[s_a, s_b, s_c], None);
        assert_eq!(aggs.id_range, (0, 599));
    }

    #[test]
    fn aggregates_compute_fts_term_range_union() {
        // Three superfiles with different term ranges; the
        // empty-dictionary one contributes nothing to the union.
        let s_a = seg(0, 10, &["alpha", "bravo", "charlie"], None);
        let s_b = seg(11, 20, &["bravo", "charlie", "delta"], None);
        let id = Uuid::new_v4();
        let mut empty_fts = HashMap::new();
        empty_fts.insert(
            fid("title"),
            FtsSummaryAgg::new_with_params(
                Some(BloomBuilder::with_n_blocks(16).finish()),
                0,
                (Vec::new(), Vec::new()),
                ColumnLengthStats::default(),
                None,
            ),
        );
        let s_c = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs: 5,
            id_min: 21,
            id_max: 25,
            scalar_stats: ScalarStats::default(),
            fts_summary: empty_fts,
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        });

        let aggs = aggregates::compute(&[s_a, s_b, s_c], None);
        let fts_agg = aggs.fts_summary_agg.get(&fid("title")).expect("title agg");
        let (mn, mx) = fts_agg.term_range.as_ref().expect("range");
        assert_eq!(mn, b"alpha", "min of mins across non-empty dictionaries");
        assert_eq!(mx, b"delta", "max of maxes across non-empty dictionaries");
    }

    #[test]
    fn aggregates_compute_fts_all_empty_yields_none_range() {
        let id = Uuid::new_v4();
        let mut empty_fts = HashMap::new();
        empty_fts.insert(
            fid("title"),
            FtsSummaryAgg::new_with_params(
                Some(BloomBuilder::with_n_blocks(16).finish()),
                0,
                (Vec::new(), Vec::new()),
                ColumnLengthStats::default(),
                None,
            ),
        );
        let s = Arc::new(SuperfileEntry {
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
            fts_summary: empty_fts,
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        });

        let aggs = aggregates::compute(&[s], None);
        // Column not in the map (skipped entirely) — list-
        // level pruner treats this as "no info, always-keep".
        assert!(
            !aggs.fts_summary_agg.contains_key(&fid("title"))
                || aggs
                    .fts_summary_agg
                    .get(&fid("title"))
                    .expect("agg")
                    .term_range
                    .is_none()
        );
    }

    #[test]
    fn aggregates_compute_scalar_min_max_per_column() {
        use std::collections::HashMap as Map;
        fn make(id_min: i128, ts_lo: i64, ts_hi: i64) -> Arc<SuperfileEntry> {
            let id = Uuid::new_v4();
            let mut cols: Map<FieldId, ScalarStatsAgg> = Map::new();
            let mn: ArrayRef = Arc::new(Int64Array::from(vec![ts_lo]));
            let mx: ArrayRef = Arc::new(Int64Array::from(vec![ts_hi]));
            cols.insert(fid("ts"), ScalarStatsAgg::from_min_max(mn, mx));
            Arc::new(SuperfileEntry {
                constant_columns: None,
                physical_schema: None,
                stem: None,
                birth_version: 0,
                superfile_id: id,
                uri: SuperfileUri(id),
                n_docs: 1,
                id_min,
                id_max: id_min,
                scalar_stats: cols.into(),
                fts_summary: HashMap::new(),
                vector_summary: HashMap::new(),
                partition_key: Vec::new(),
                partition_hint: None,
                vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
                subsection_offsets: None,
            })
        }
        let segs = vec![make(0, 100, 200), make(1, 50, 150), make(2, 300, 400)];
        let aggs = aggregates::compute(&segs, None);
        let s = aggs
            .scalar_stats_agg
            .get(&fid("ts"))
            .expect("ts scalar agg present");
        // The aggregate min/max are length-1 arrays of the column type.
        assert_eq!(s.min.len(), 1, "ts min must be a length-1 array");
        assert_eq!(s.max.len(), 1, "ts max must be a length-1 array");
    }

    #[test]
    fn aggregates_compute_id_range_for_uint64_column_via_stats_table() {
        // The id column's min/max as Arrow stats survive the
        // aggregate path even though id_min/id_max are
        // tracked separately.
        use std::collections::HashMap as Map;
        fn make(id_lo: i128, id_hi: i128) -> Arc<SuperfileEntry> {
            let id = Uuid::new_v4();
            let mut cols: Map<FieldId, ScalarStatsAgg> = Map::new();
            let mn: ArrayRef = Arc::new(
                Decimal128Array::from(vec![id_lo])
                    .with_precision_and_scale(38, 0)
                    .expect("decimal128"),
            );
            let mx: ArrayRef = Arc::new(
                Decimal128Array::from(vec![id_hi])
                    .with_precision_and_scale(38, 0)
                    .expect("decimal128"),
            );
            cols.insert(fid("_id"), ScalarStatsAgg::from_min_max(mn, mx));
            Arc::new(SuperfileEntry {
                constant_columns: None,
                physical_schema: None,
                stem: None,
                birth_version: 0,
                superfile_id: id,
                uri: SuperfileUri(id),
                n_docs: 1,
                id_min: id_lo,
                id_max: id_hi,
                scalar_stats: cols.into(),
                fts_summary: HashMap::new(),
                vector_summary: HashMap::new(),
                partition_key: Vec::new(),
                partition_hint: None,
                vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
                subsection_offsets: None,
            })
        }
        let segs = vec![make(0, 99), make(100, 199), make(200, 299)];
        let aggs = aggregates::compute(&segs, None);
        assert_eq!(aggs.id_range, (0, 299));
        assert!(aggs.scalar_stats_agg.contains_key(&fid("_id")));
    }

    // ---- list_prune — query-shape correctness.

    #[test]
    fn prune_parts_for_id_range_filters_non_overlapping_parts() {
        let part0 = entry_from_superfiles(&[seg(0, 99, &[], None)], 0);
        let part1 = entry_from_superfiles(&[seg(100, 199, &[], None)], 1);
        let part2 = entry_from_superfiles(&[seg(200, 299, &[], None)], 2);
        let part3 = entry_from_superfiles(&[seg(300, 399, &[], None)], 3);
        let list = list_with(vec![part0, part1.clone(), part2.clone(), part3]);

        let survivors = prune_parts_for_id_range(&list, 150, 250);
        let ids: Vec<_> = survivors.into_iter().collect();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&part1.part_id));
        assert!(ids.contains(&part2.part_id));
    }

    #[test]
    fn prune_parts_for_fts_prefix_filters_disjoint_term_ranges() {
        let part0 = entry_from_superfiles(&[seg(0, 10, &["alpha", "bravo", "charlie"], None)], 0);
        let part1 = entry_from_superfiles(&[seg(11, 20, &["delta", "echo", "foxtrot"], None)], 1);
        let part2 = entry_from_superfiles(&[seg(21, 30, &["hotel", "kilo", "lima"], None)], 2);
        let list = list_with(vec![part0, part1.clone(), part2]);

        let survivors = prune_parts_for_fts_prefix(&list, fid("title"), b"echo");
        assert_eq!(survivors.len(), 1);
        assert_eq!(survivors[0], part1.part_id);
    }

    /// A part whose only term is the empty string (a keyword column
    /// whose values are all `''`) has an empty `(min, max)`, which the
    /// summary records as no range. An empty prefix matches that term,
    /// so it keeps the part; any other prefix still prunes it.
    #[test]
    fn prune_parts_for_fts_prefix_empty_prefix_keeps_an_all_empty_part() {
        let empty = entry_from_superfiles(&[seg(0, 10, &[""], None)], 0);
        let words = entry_from_superfiles(&[seg(11, 20, &["alpha"], None)], 1);
        let fts = &empty.fts_summary_agg[&fid("title")];
        assert_eq!(fts.term_range, None, "the empty term reads as no range");
        let list = list_with(vec![empty.clone(), words.clone()]);

        let survivors = prune_parts_for_fts_prefix(&list, fid("title"), b"");
        assert_eq!(survivors, vec![empty.part_id, words.part_id]);
        let survivors = prune_parts_for_fts_prefix(&list, fid("title"), b"al");
        assert_eq!(survivors, vec![words.part_id]);
    }

    #[test]
    fn prune_parts_for_fts_prefix_keeps_part_with_no_aggregate() {
        // Part has no FTS aggregate for the queried column —
        // always-keep.
        let part = entry_from_superfiles(&[seg(0, 10, &[], None)], 0);
        let list = list_with(vec![part.clone()]);
        let survivors = prune_parts_for_fts_prefix(&list, fid("missing"), b"any");
        assert_eq!(survivors, vec![part.part_id]);
    }

    #[test]
    fn pruning_is_monotonic_no_false_negatives() {
        // Property: any superfile the flat (superfile-level)
        // pruner would visit is necessarily in a part the
        // list-level pruner keeps. Aggregates over-
        // approximate the superfile-level skip data.
        let segs_part0 = vec![
            seg(0, 10, &["apple"], None),
            seg(11, 20, &["banana", "cherry"], None),
        ];
        let segs_part1 = vec![
            seg(21, 30, &["alpha"], None),
            seg(31, 40, &["echo", "foxtrot"], None),
        ];
        let part0 = entry_from_superfiles(&segs_part0, 0);
        let part1 = entry_from_superfiles(&segs_part1, 1);
        let list = list_with(vec![part0.clone(), part1.clone()]);

        let survivors = prune_parts_for_fts_prefix(&list, fid("title"), b"ban");
        assert!(
            survivors.contains(&part0.part_id),
            "must keep matching part"
        );

        let survivors2 = prune_parts_for_fts_prefix(&list, fid("title"), b"ec");
        assert!(survivors2.contains(&part1.part_id));
    }
}
