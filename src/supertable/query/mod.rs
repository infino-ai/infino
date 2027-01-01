// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Query-time machinery for the supertable.
//!
//! Each submodule owns one query shape:
//!
//! - [`sql`] — DataFusion SQL via `Supertable::query_sql`.
//! - [`fts`] — BM25 + prefix BM25 fan-out methods on
//!   [`super::SupertableReader`].
//! - [`vector`] — cluster-aware kNN fan-out method on
//!   [`super::SupertableReader`].
//!
//! All non-SQL paths return [`SuperfileHit`] tuples — `(superfile_uri,
//! local_doc_id, score)`. Doc-id space is local to a superfile in
//! v1, so global identity resolution is the caller's
//! responsibility.
//!
//! [`skip`] holds the manifest-only skip helpers (bloom +
//! term-range + centroid) shared across the query paths.

pub(crate) mod aggregate_statistics;
pub mod candidate;
pub(crate) mod column_cache;
pub(crate) mod counted_values_filter;
pub mod covered_agg;
pub(crate) mod deleted_stats;
pub mod df_object_store;
pub mod dispatch;
pub mod exec;
pub(crate) mod filter_in_scan;
pub(crate) mod fine_graph_cache;
pub(crate) mod fine_graph_follow;
pub(crate) mod fine_graph_publish;
pub(crate) mod fine_graph_store;
pub mod fts;
#[cfg(feature = "graph-index")]
pub mod graph;
pub(crate) mod group_counts;
pub(crate) mod heads;
pub mod hierarchical_iter;
pub(crate) mod id_order;
pub(crate) mod join_build_size;
pub(crate) mod json_aggregate_presence;
pub(crate) mod json_field;
pub(crate) mod json_functions;
pub(crate) mod json_index;
pub(crate) mod json_paths_scan;
mod levenshtein;
pub(crate) mod limit_stage;
pub(crate) mod match_order;
pub mod multi_field;
pub(crate) mod nan_bounds;
pub mod provider;
pub mod prune;
pub(crate) mod range_counts;
pub(crate) mod range_top_k;
pub(crate) mod read_ahead;
pub(crate) mod read_ahead_rule;
pub(crate) mod requirements_hold;
pub(crate) mod scalar_cache;
pub(crate) mod scan_order;
pub(crate) mod schema_adapter;
pub(crate) mod signed_zeros;
pub mod skip;
pub(crate) mod sorted;
pub(crate) mod sorted_root;
pub mod sql;
pub(crate) mod store_reader;
pub mod superfile_reader;
pub(crate) mod text_match;
pub(crate) mod tier;
pub(crate) mod time_buckets;
pub(crate) mod topk_row_filter;
pub(crate) mod typed_path_agg;
pub(crate) mod value_count_carry;
pub(crate) mod values_subquery;
pub mod vector;
pub(crate) mod widening;
pub(crate) mod word_distance;

pub use vector::VectorSearchOptions;

use super::manifest::SuperfileUri;

/// One scored result from a fan-out query (BM25 or vector).
///
/// `local_doc_id` is the row offset *within* `superfile`; doc-id
/// space is local to a superfile in v1. Resolving to a global
/// identity goes through the caller's primary-key column —
/// typically a
/// `Supertable::query_sql("SELECT pk FROM supertable WHERE
/// superfile = ? AND doc_id = ?")` follow-up, or by carrying the
/// caller's own surrogate key as a scalar column.
///
/// Cheap to copy: `SuperfileUri` (16) + 4 + 4 + the optional inline `_id`
/// (`Option<i128>`, 16-aligned) — a small, `Copy` value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuperfileHit {
    /// Source superfile.
    pub superfile: SuperfileUri,
    /// Row offset within `superfile`.
    pub local_doc_id: u32,
    /// Score. Direction is method-dependent — see the originating
    /// method's docs:
    ///
    /// - [`Supertable::bm25_search`](super::super::Supertable::bm25_search) /
    ///   [`Supertable::bm25_search_prefix`](super::super::Supertable::bm25_search_prefix)
    ///   — BM25 relevance, higher is better. Result vector is sorted
    ///   descending.
    /// - [`Supertable::vector_search`](super::super::Supertable::vector_search)
    ///   — distance under the column's metric (cosine: `1 - dot(a, b)`,
    ///   L2-sq: squared L2). Smaller is better. Result vector is sorted
    ///   ascending.
    pub score: f32,
    /// Inline stable `_id` resolved during search, when available. Hidden
    /// vector-index hits carry the user `_id` here — resolved at the fan-out
    /// tag site from the in-wave-prefetched `_id` region — so the remap step
    /// reuses it instead of issuing a trailing region GET. `None` on every
    /// other path (FTS, user-table, hits without an inline region); the remap
    /// then falls back to the region/scalar read.
    pub stable_id: Option<i128>,
}

#[cfg(feature = "graph-index")]
impl SuperfileHit {
    /// A hit known by its stable `_id` alone, before placement — what a
    /// graph walk reaches. `user_placement_for_scalar_resolve` places it
    /// by the id, like a hidden-index hit.
    pub(crate) fn by_id(stable_id: i128, score: f32) -> Self {
        Self {
            superfile: SuperfileUri::UNPLACED,
            local_doc_id: 0,
            score,
            stable_id: Some(stable_id),
        }
    }
}
