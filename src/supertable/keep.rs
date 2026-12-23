// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What a table keeps between queries, cache by cache.
//!
//! A query fills caches that outlive it: on the connection, the table
//! handle, its options, its manifest, the term index, and the superfile
//! readers a table without a disk cache keeps. Under
//! [`KeepBetweenQueries::Metadata`](super::KeepBetweenQueries) each is either
//! metadata, kept, or something read from the table's data or worked out from
//! it, which must not reach the next query.
//! [`Supertable::forget_query_data`](super::Supertable) is where that happens,
//! once a query has returned.
//!
//! [`CROSS_QUERY_CACHES`] lists every field of the structs that hold such
//! caches, with what it is. A test reads those structs' definitions and fails
//! on a field the list does not name, so a cache added to any of them is
//! classified, and handled, before it lands.

/// What a field of a cache-holding struct is, as far as what a table keeps
/// between queries goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Held {
    /// Not a cache: configuration, a lock, a handle, an identity, a counter
    /// or a structure that holds a query's work only while it runs.
    NotACache,
    /// Metadata: describes the table or a file, and is kept. Why it counts
    /// as metadata.
    Metadata(&'static str),
    /// Read from the data or worked out from it: dropped once each query has
    /// returned. How.
    Dropped(&'static str),
    /// Read from the data or worked out from it: never kept under the
    /// option, so there is nothing to drop. How.
    Bypassed(&'static str),
    /// Holds caches of its own, classified under their own struct.
    Holds(&'static str),
}

/// One field of a struct that holds caches.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cache {
    /// The struct.
    pub(crate) owner: &'static str,
    /// The field.
    pub(crate) field: &'static str,
    pub(crate) held: Held,
}

const fn c(owner: &'static str, field: &'static str, held: Held) -> Cache {
    Cache { owner, field, held }
}

use Held::{Bypassed, Dropped, Holds, Metadata, NotACache};

/// Every field of every struct that holds a cache a query fills, with what it
/// is. Fields marked [`Held::NotACache`] are listed so the test can tell a new
/// field from one already looked at.
pub(crate) const CROSS_QUERY_CACHES: &[Cache] = &[
    // The connection.
    c("ConnectionInner", "backend", NotACache),
    c("ConnectionInner", "options", NotACache),
    c(
        "ConnectionInner",
        "store",
        Holds("the open tables, each a SupertableInner"),
    ),
    c("ConnectionInner", "connection_memory_budget", NotACache),
    c(
        "ConnectionInner",
        "statement_plans",
        Metadata("parsed statements and the tables they name; no snapshot, no rows"),
    ),
    c("ConnectionInner", "sql_spill", NotACache),
    c("ConnectionInner", "sql_session_template", NotACache),
    c("ConnectionInner", "usage_meter", NotACache),
    c("ConnectionInner", "gcs_credential", NotACache),
    c("ConnectionInner", "graph", NotACache),
    // The table handle.
    c("SupertableInner", "role", NotACache),
    c("SupertableInner", "options", Holds("SupertableOptions")),
    c("SupertableInner", "manifest", Holds("ManifestSnapshot")),
    c("SupertableInner", "statistics_loading", NotACache),
    c("SupertableInner", "recalibrations_refused", NotACache),
    c("SupertableInner", "recalibration_owed", NotACache),
    c("SupertableInner", "writer_slot", NotACache),
    c("SupertableInner", "append_queue", NotACache),
    c("SupertableInner", "compaction_outstanding", NotACache),
    c(
        "SupertableInner",
        "open_cost_ns",
        Dropped("learned from earlier queries' walls; reset to zero"),
    ),
    c(
        "SupertableInner",
        "tier_entry_cost_ns",
        Dropped("learned from earlier queries' walls; reset to zero"),
    ),
    c(
        "SupertableInner",
        "tier_policy",
        Dropped("learned from earlier queries' walls; reset"),
    ),
    c("SupertableInner", "id_generator", NotACache),
    c(
        "SupertableInner",
        "sql_session_cache",
        Dropped("its provider keeps prepared readers, value counts and term lookups; emptied"),
    ),
    c("SupertableInner", "sql_session_template", NotACache),
    c(
        "SupertableInner",
        "may_match_answers",
        Metadata(
            "yes or no per predicate over the latest snapshot, at most 256, worked out from its statistics and term index; no rows",
        ),
    ),
    c(
        "SupertableInner",
        "sql_logical_plan_cache",
        Dropped("its plans hold the provider the session cache does; emptied"),
    ),
    c(
        "SupertableInner",
        "decoded_scalar_cache",
        Dropped("decoded rows of superfiles; cleared"),
    ),
    c(
        "SupertableInner",
        "value_count_carry",
        Metadata("table-wide sums of the manifest's per-file value counts"),
    ),
    c(
        "SupertableInner",
        "deleted_stats",
        Dropped("statistics worked out by reading deleted rows; cleared"),
    ),
    c(
        "SupertableInner",
        "global_idf_cache",
        Dropped("per-term idfs gathered from the files' dictionaries; cleared"),
    ),
    c(
        "SupertableInner",
        "tombstone_cache",
        Metadata("which rows are deleted, per sidecar version: the table's state"),
    ),
    c("SupertableInner", "handle_id", NotACache),
    c(
        "SupertableInner",
        "vector_index_table",
        Holds("a SupertableInner of its own, forgotten with this one"),
    ),
    c(
        "SupertableInner",
        "companions",
        Holds("SupertableInners of their own, each read and forgotten through its own handle"),
    ),
    c("SupertableInner", "hidden_index_open_error", NotACache),
    c("SupertableInner", "last_pointer_check", NotACache),
    c("SupertableInner", "last_pointer_etag", NotACache),
    c("SupertableInner", "superseded", NotACache),
    c("SupertableInner", "reclaim_fence", NotACache),
    c(
        "SupertableInner",
        "live_superfiles",
        Metadata("the manifest's superfiles, as a set"),
    ),
    c("SupertableInner", "pointer_vanished", NotACache),
    c("SupertableInner", "commit_contention", NotACache),
    c("SupertableInner", "unowned_hits_warned", NotACache),
    c("SupertableInner", "unfinished_wals", NotACache),
    c(
        "SupertableInner",
        "sql_schemas",
        Metadata("Arrow schemas built from the table schema"),
    ),
    c(
        "SupertableInner",
        "hidden_deleted_cache",
        Metadata("the hidden manifest's inline deleted ids, decoded"),
    ),
    c(
        "SupertableInner",
        "term_index_objects_seen",
        Metadata("which term index objects exist, for maintenance"),
    ),
    c("SupertableInner", "retired_scratch", NotACache),
    c("SupertableInner", "test_pauses", NotACache),
    c("SupertableInner", "schema_rebuilds", NotACache),
    c("SupertableInner", "grid_rebuilds", NotACache),
    // The table's options.
    c("SupertableOptions", "schema", NotACache),
    c("SupertableOptions", "table_schema", NotACache),
    c("SupertableOptions", "id_column", NotACache),
    c("SupertableOptions", "fts_columns", NotACache),
    c("SupertableOptions", "vector_columns", NotACache),
    c("SupertableOptions", "reader_pool", NotACache),
    c("SupertableOptions", "writer_pool", NotACache),
    c("SupertableOptions", "store", Holds("InMemoryReaderCache")),
    c("SupertableOptions", "storage", NotACache),
    c(
        "SupertableOptions",
        "disk_cache",
        Bypassed("a connection keeping only metadata refuses a disk cache"),
    ),
    c(
        "SupertableOptions",
        "metadata_disk_cache",
        Bypassed("comes with the disk cache, which is refused"),
    ),
    c("SupertableOptions", "sql_spill", NotACache),
    c("SupertableOptions", "bound_ordered_open_window", NotACache),
    c("SupertableOptions", "term_tier_entries_per_term", NotACache),
    c("SupertableOptions", "term_head_depth", NotACache),
    c("SupertableOptions", "tier_merge_gate", NotACache),
    c("SupertableOptions", "term_index", NotACache),
    c("SupertableOptions", "block_scoring_min_rows", NotACache),
    c("SupertableOptions", "superfiles_in_flight", NotACache),
    c("SupertableOptions", "memory_budget_bytes", NotACache),
    c("SupertableOptions", "connection_memory_budget", NotACache),
    c(
        "SupertableOptions",
        "decoded_columns",
        Bypassed("the process's decoded columns serve other tables too; set to none"),
    ),
    c(
        "SupertableOptions",
        "centroid_section_cache",
        Metadata("the vector index's centroids: routing, from the manifest"),
    ),
    c(
        "SupertableOptions",
        "resident_index_cache",
        Dropped(
            "a resident graph bundle: an index's graph with its rows' vectors, or an edge table's adjacency; emptied",
        ),
    ),
    c("SupertableOptions", "graph_hydration_lock", NotACache),
    c(
        "SupertableOptions",
        "centroid_router_cache",
        Metadata("a graph over the fine centroids: routing"),
    ),
    c("SupertableOptions", "centroid_router_build_lock", NotACache),
    c(
        "SupertableOptions",
        "gapped_id_placement_cache",
        Dropped("each superfile's ids, read from it and sorted for lookup; emptied"),
    ),
    c(
        "SupertableOptions",
        "damaged_id_sidecars",
        Metadata("which files' id sidecars failed their checks"),
    ),
    c("SupertableOptions", "row_group_size", NotACache),
    c("SupertableOptions", "streams_cell_splits", NotACache),
    c(
        "SupertableOptions",
        "streamed_split_max_open_files",
        NotACache,
    ),
    c("SupertableOptions", "writes_without_flag_index", NotACache),
    c(
        "SupertableOptions",
        "writes_json_path_without_positions",
        NotACache,
    ),
    c(
        "SupertableOptions",
        "user_centroid_cache",
        Metadata("the table's fine centroids, from its manifest parts: routing"),
    ),
    c(
        "SupertableOptions",
        "prepopulate_cache_on_commit",
        NotACache,
    ),
    c("SupertableOptions", "partition_strategy", NotACache),
    c("SupertableOptions", "vector_layout", NotACache),
    c("SupertableOptions", "target_superfiles_per_part", NotACache),
    c("SupertableOptions", "part_size_threshold_bytes", NotACache),
    c("SupertableOptions", "drain_batch_superfiles", NotACache),
    c("SupertableOptions", "drain_max_rows", NotACache),
    c("SupertableOptions", "target_recall", NotACache),
    c("SupertableOptions", "drain_consolidate", NotACache),
    c("SupertableOptions", "eager_load_threshold_parts", NotACache),
    c("SupertableOptions", "max_commit_retries", NotACache),
    c("SupertableOptions", "idempotency_token_ttl", NotACache),
    c("SupertableOptions", "max_sealed_retries", NotACache),
    c("SupertableOptions", "commit_threshold_size_mb", NotACache),
    c("SupertableOptions", "superfile_buffer_split_mb", NotACache),
    c(
        "SupertableOptions",
        "put_multipart_threshold_bytes",
        NotACache,
    ),
    c("SupertableOptions", "crc_verification", NotACache),
    c("SupertableOptions", "read_consistency", NotACache),
    c(
        "SupertableOptions",
        "summary_centroids_from_superfiles",
        NotACache,
    ),
    c("SupertableOptions", "load_statistics", NotACache),
    c("SupertableOptions", "keep_between_queries", NotACache),
    c("SupertableOptions", "user_cell_count", NotACache),
    c("SupertableOptions", "hidden_cell_count", NotACache),
    c("SupertableOptions", "companions", NotACache),
    // The reader cache of a table without a disk cache.
    c("InMemoryReaderCache", "inner", NotACache),
    c(
        "InMemoryReaderCache",
        "kept_lazy",
        Dropped("each kept reader swapped for one holding only its file's metadata"),
    ),
    c(
        "InMemoryReaderCache",
        "kept_ranges",
        Dropped("postings, positions and dictionary ranges fetched; emptied"),
    ),
    // The manifest.
    c(
        "ManifestSnapshot",
        "superfile_list",
        Metadata("the manifest"),
    ),
    c("ManifestSnapshot", "list", Metadata("the manifest list")),
    c(
        "ManifestSnapshot",
        "parts",
        Metadata("manifest parts, with their statistics"),
    ),
    c("ManifestSnapshot", "loader", Holds("ManifestPartLoader")),
    c("ManifestSnapshot", "stamped_partition_strategy", NotACache),
    c("ManifestSnapshot", "stamped_global_vector_index", NotACache),
    c("ManifestSnapshot", "stamped_drained_ranges", NotACache),
    c("ManifestSnapshot", "stamped_schema", NotACache),
    c(
        "ManifestSnapshot",
        "derived_length_totals",
        Metadata("parts' full-text length totals"),
    ),
    c("ManifestSnapshot", "inline_rollups_fit", NotACache),
    c(
        "ManifestSnapshot",
        "let_go_members",
        Metadata("the superfile ids of each part a commit let go"),
    ),
    c("ManifestPartLoader", "storage", NotACache),
    c("ManifestPartLoader", "parts_index", NotACache),
    c(
        "ManifestPartLoader",
        "metadata_disk_cache",
        Bypassed("comes with the disk cache, which is refused"),
    ),
    c("ManifestPartLoader", "prefer_routing", NotACache),
    c("ManifestPartLoader", "open_blob_budget", NotACache),
    c("ManifestPartLoader", "term_index", Holds("TermIndex")),
    c("ManifestPartLoader", "tier_chunks", Holds("TierChunks")),
    // The names of term-index objects reads found gone: what keeps reads working, not data.
    c("ManifestPartLoader", "term_index_gone", NotACache),
    c("ManifestPartLoader", "legacy", NotACache),
    c("ManifestPartLoader", "statistics", NotACache),
    c("ManifestPartLoader", "keep", NotACache),
    // The manifest's statistics sections, kept with the manifest.
    c("SummariesSection", "source", NotACache),
    c("SummariesSection", "len", NotACache),
    c("SummariesSection", "part_id", NotACache),
    c(
        "SummariesSection",
        "superfile_ids",
        Metadata("the section's directory"),
    ),
    c(
        "SummariesSection",
        "directory",
        Metadata("the section's directory"),
    ),
    c(
        "SummariesSection",
        "groups",
        Metadata("the section's directory"),
    ),
    c("SummariesSection", "cells", Holds("GroupCell")),
    c(
        "SummariesSection",
        "runs",
        Metadata("directory runs of the manifest's statistics"),
    ),
    c("SummariesSection", "passing_runs", NotACache),
    c("SummariesSection", "line_asks", NotACache),
    c(
        "GroupCell",
        "decoded",
        Metadata("per-file statistics of the manifest, decoded"),
    ),
    c("GroupCell", "passing", NotACache),
    c("GroupCell", "defect", NotACache),
    c(
        "GroupCell",
        "slices",
        Metadata("block hashes and layout of a statistics group of the manifest"),
    ),
    c("GroupCell", "decodes", NotACache),
    c("GroupCell", "learns", NotACache),
    c("GroupCell", "slice_reads", NotACache),
    c("GroupCell", "slice_bytes", NotACache),
    c("GroupCell", "reading", NotACache),
    c("GroupCell", "read_failed", NotACache),
    c("GroupCell", "retry_after", NotACache),
    c(
        "Group",
        "superfile",
        Metadata("per-file statistics of the manifest"),
    ),
    c(
        "Group",
        "min",
        Metadata("per-file statistics of the manifest"),
    ),
    c(
        "Group",
        "max",
        Metadata("per-file statistics of the manifest"),
    ),
    c(
        "Group",
        "null_count",
        Metadata("per-file statistics of the manifest"),
    ),
    c(
        "Group",
        "sum",
        Metadata("per-file statistics of the manifest"),
    ),
    c(
        "Group",
        "hll",
        Metadata("per-file statistics of the manifest"),
    ),
    c(
        "Group",
        "value_counts",
        Metadata("per-file statistics of the manifest"),
    ),
    c(
        "Group",
        "values_sketches",
        Metadata("sketches of the manifest's value tables, worked out from them alone"),
    ),
    c("Group", "budget", NotACache),
    c(
        "Group",
        "searchable",
        Metadata("whether each value table of the manifest can be searched"),
    ),
    c("Group", "_sliced", NotACache),
    c("Group", "_live", NotACache),
    // The term index.
    c("TermIndex", "root", Metadata("the term index's root")),
    c("TermIndex", "root_uri", NotACache),
    c(
        "TermIndex",
        "indexed",
        Metadata("the superfiles the root lists"),
    ),
    c("TermIndex", "storage", NotACache),
    c(
        "TermIndex",
        "disk_cache",
        Bypassed("comes with the disk cache, which is refused"),
    ),
    c("TermIndex", "tier_chunks", Holds("TierChunks")),
    // The handle's record of term-index objects reads found gone; see `ManifestPartLoader`.
    c("TermIndex", "gone", NotACache),
    c(
        "TermIndex",
        "runs",
        Dropped("each term's postings per superfile, with document counts; emptied"),
    ),
    c("TermIndex", "small_slice_bytes", NotACache),
    c("TermIndex", "preload_max_bytes", NotACache),
    c("TermIndex", "preload_max_slices", NotACache),
    c("TermIndex", "block_runs_max_bytes", NotACache),
    c(
        "TermIndex",
        "promote",
        Bypassed("no slice is read whole in the background"),
    ),
    c("TermIndex", "fetch_budget_bytes", NotACache),
    c("TermIndex", "requests_at_once", NotACache),
    c("TermIndex", "lookup_pool", NotACache),
    c("TermIndex", "missing", NotACache),
    c(
        "TierChunks",
        "resident",
        Dropped("tier chunks: terms' entries; emptied"),
    ),
    c("TierChunks", "in_flight", NotACache),
    c(
        "TierChunks",
        "head_levels",
        Metadata("the term index's level heads"),
    ),
    c(
        "TierChunks",
        "slices",
        Dropped("slices kept whole are dropped; their block indexes, metadata, stay"),
    ),
    c(
        "TierChunks",
        "read_whole",
        Metadata("which slices failed a check"),
    ),
    c("TierChunks", "promotions", NotACache),
    c(
        "TierChunks",
        "unpromotable",
        Metadata("which slices failed a check"),
    ),
    c("TierChunks", "disk_reads", NotACache),
    c("TierChunks", "index_reads", NotACache),
    c(
        "TierChunks",
        "preloaded",
        Metadata("which block indexes an open read ahead"),
    ),
    c(
        "TierChunks",
        "prefix_walks",
        Dropped("prefix walks read by range: terms' entries; emptied"),
    ),
    // A kept superfile reader.
    c("SuperfileReader", "bytes", NotACache),
    c(
        "SuperfileReader",
        "footer",
        Metadata("the Parquet footer, with its page index"),
    ),
    c(
        "SuperfileReader",
        "page_index_loaded",
        Metadata("the page index is in the footer"),
    ),
    c(
        "SuperfileReader",
        "scan_footer",
        Metadata("the footer a scan prunes by, derived from the footer alone"),
    ),
    c(
        "SuperfileReader",
        "scan_shape",
        Metadata("what a scan reads off the footer, derived from it alone"),
    ),
    c("SuperfileReader", "footer_counted", NotACache),
    c("SuperfileReader", "footer_counted_indexed", NotACache),
    c("SuperfileReader", "scan_footer_heap_counted", NotACache),
    c(
        "SuperfileReader",
        "source",
        Metadata("the file's open batch: its tail and the index headers"),
    ),
    c("SuperfileReader", "schema", NotACache),
    c("SuperfileReader", "id_column", NotACache),
    c("SuperfileReader", "n_docs", NotACache),
    c("SuperfileReader", "packed_without_vectors", NotACache),
    c("SuperfileReader", "fts", Holds("FtsReader")),
    c(
        "SuperfileReader",
        "scored_fts",
        Dropped("a scored view sharing the doc map and norms; not carried over"),
    ),
    c("SuperfileReader", "vec", Holds("VectorReader")),
    c("SuperfileReader", "id_sidecar", NotACache),
    c("SuperfileReader", "id_sidecar_broken", NotACache),
    c(
        "SuperfileReader",
        "id_blocks",
        Dropped("block bounds read from the whole id sidecar; not carried over"),
    ),
    c(
        "SuperfileReader",
        "id_directory",
        Metadata("the id sidecar's directory"),
    ),
    c("SuperfileReader", "range_region", NotACache),
    c("SuperfileReader", "paths_region", NotACache),
    c(
        "SuperfileReader",
        "typed_paths",
        Metadata("the typed JSON paths' footer and the routes it names"),
    ),
    c(
        "SuperfileReader",
        "typed_scan_footer",
        Metadata(
            "the scan footer spliced with the typed JSON paths' footer, derived from the two alone",
        ),
    ),
    c(
        "SuperfileReader",
        "range_directory",
        Metadata("the range index's directory"),
    ),
    c(
        "SuperfileReader",
        "paths_directory",
        Metadata("the typed JSON paths region's directory: its totals and block index"),
    ),
    c(
        "SuperfileReader",
        "overflow_footer",
        Metadata("the footer of the typed JSON paths region's overflow column"),
    ),
    c(
        "SuperfileReader",
        "overflow_typed",
        Dropped("typed files built from overflowed paths' values; not carried over"),
    ),
    c(
        "SuperfileReader",
        "typed_subset_footers",
        Dropped("scan footers narrowed to some typed JSON paths; not carried over"),
    ),
    c("SuperfileReader", "resident_hole", NotACache),
    c("SuperfileReader", "loads", NotACache),
    c(
        "FtsReader",
        "source",
        Metadata("the blob's header and directories read at open"),
    ),
    c("FtsReader", "n_docs", NotACache),
    c("FtsReader", "n_terms_total", NotACache),
    c("FtsReader", "dict_range", NotACache),
    c("FtsReader", "side_dict_range", NotACache),
    c("FtsReader", "dict_keys_at", NotACache),
    c(
        "FtsReader",
        "dict_index",
        Metadata("the term dictionary's block index"),
    ),
    c(
        "FtsReader",
        "side_dict",
        Dropped("the side dictionary's terms; not carried over"),
    ),
    c("FtsReader", "word_index_read", NotACache),
    c("FtsReader", "norms_reads", NotACache),
    c("FtsReader", "postings_range", NotACache),
    c("FtsReader", "positions_range", NotACache),
    c("FtsReader", "version", NotACache),
    c(
        "FtsReader",
        "block_tables",
        Dropped("long terms' block tables, decoded from postings; not carried over"),
    ),
    c("FtsReader", "columns", Holds("ColumnMeta")),
    c("FtsReader", "column_id_by_name", NotACache),
    c(
        "FtsReader",
        "doc_map",
        Dropped("the doc-id map; not carried over (a blob in row order needs none)"),
    ),
    c(
        "FtsReader",
        "kept_pages",
        Dropped("doc-id map pages; not carried over"),
    ),
    c("FtsReader", "doc_map_region", NotACache),
    c("FtsReader", "verify_crc", NotACache),
    c("FtsReader", "loads", NotACache),
    c("FtsReader", "heap_budget", NotACache),
    c(
        "FtsReader",
        "kept_ranges",
        Holds("the handle into InMemoryReaderCache::kept_ranges"),
    ),
    c("FtsReader", "doc_map_reads", NotACache),
    c("ColumnMeta", "name", NotACache),
    c("ColumnMeta", "field_id", NotACache),
    c("ColumnMeta", "doc_lengths_range", NotACache),
    c("ColumnMeta", "params", NotACache),
    c("ColumnMeta", "positions", NotACache),
    c("ColumnMeta", "tokenizer", NotACache),
    c("ColumnMeta", "analyzer", NotACache),
    c("ColumnMeta", "stopwords", NotACache),
    c("ColumnMeta", "stemmer", NotACache),
    c("ColumnMeta", "stored", NotACache),
    c("ColumnMeta", "analysis_revision", NotACache),
    c("ColumnMeta", "source", NotACache),
    c("ColumnMeta", "n_docs", NotACache),
    c("ColumnMeta", "wide_blocks", NotACache),
    c("ColumnMeta", "baked_avgdl", NotACache),
    c("ColumnMeta", "score_avgdl", NotACache),
    c("ColumnMeta", "declared_params", NotACache),
    c("ColumnMeta", "verify_crc", NotACache),
    c(
        "ColumnMeta",
        "stored_norms",
        Metadata("where the stored norms lie"),
    ),
    c(
        "ColumnMeta",
        "base_norms",
        Dropped("the column's norms; not carried over"),
    ),
    c(
        "ColumnMeta",
        "view_norms",
        Dropped("a rescored view's norms; not carried over"),
    ),
    c(
        "VectorReader",
        "source",
        Metadata("the blob's header and directory read at open"),
    ),
    c("VectorReader", "n_docs", NotACache),
    c("VectorReader", "columns", Holds("ColumnReader")),
    c("VectorReader", "column_id_by_name", NotACache),
    c("VectorReader", "cell_ids", NotACache),
    c("VectorReader", "flat_cluster_base", NotACache),
    c(
        "VectorReader",
        "cold_stable_id_region",
        Dropped("the stable-id region read by a probe; not carried over"),
    ),
    c("VectorReader", "loads", NotACache),
    c("VectorReader", "range_hint", NotACache),
    c(
        "ColumnReader",
        "transposed_codes",
        Dropped("cluster codes, transposed; not carried over"),
    ),
    c("ColumnReader", "name", NotACache),
    c("ColumnReader", "field_id", NotACache),
    c("ColumnReader", "dim", NotACache),
    c("ColumnReader", "n_cent", NotACache),
    c("ColumnReader", "n_docs", NotACache),
    c("ColumnReader", "metric", NotACache),
    c("ColumnReader", "rot_seed", NotACache),
    c("ColumnReader", "rerank_codec", NotACache),
    c(
        "ColumnReader",
        "sq8_meta",
        Metadata("the quantizer's metadata parsed at open"),
    ),
    c(
        "ColumnReader",
        "lazy_sq8_parsed",
        Dropped("the quantizer with its per-doc norms; not carried over"),
    ),
    c("ColumnReader", "loads", NotACache),
    c("ColumnReader", "subsection_range", NotACache),
    c("ColumnReader", "summary_off", NotACache),
    c("ColumnReader", "centroids_off", NotACache),
    c("ColumnReader", "cluster_idx_off", NotACache),
    c("ColumnReader", "codec_meta_off", NotACache),
    c("ColumnReader", "per_cluster_blocks_off", NotACache),
    c("ColumnReader", "stable_ids_off", NotACache),
    c("ColumnReader", "quant", NotACache),
    c(
        "ColumnReader",
        "rot",
        Metadata("the column's rotation, built from its seed"),
    ),
];

/// The structs of a kept superfile reader: what their dropped fields hold
/// counts together, as the reader cache's `kept_lazy`.
const READER_OWNERS: &[&str] = &[
    "SuperfileReader",
    "FtsReader",
    "ColumnMeta",
    "VectorReader",
    "ColumnReader",
];

/// Each dropped cache outside a reader, as `owner::field`: what
/// `Supertable::query_data_held` must report.
pub(crate) fn dropped_outside_readers() -> Vec<String> {
    CROSS_QUERY_CACHES
        .iter()
        .filter(|cache| matches!(cache.held, Dropped(_)))
        .filter(|cache| !READER_OWNERS.contains(&cache.owner))
        .map(|cache| format!("{}::{}", cache.owner, cache.field))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    /// The structs that hold caches, each with the source that defines it.
    const OWNERS: &[(&str, &str)] = &[
        ("ConnectionInner", include_str!("../catalog/mod.rs")),
        ("SupertableInner", include_str!("handle.rs")),
        ("SupertableOptions", include_str!("options.rs")),
        (
            "InMemoryReaderCache",
            include_str!("reader_cache/in_memory.rs"),
        ),
        ("ManifestSnapshot", include_str!("manifest/mod.rs")),
        ("ManifestPartLoader", include_str!("manifest/mod.rs")),
        ("SummariesSection", include_str!("manifest/summaries.rs")),
        ("GroupCell", include_str!("manifest/summaries.rs")),
        ("Group", include_str!("manifest/summaries.rs")),
        ("TermIndex", include_str!("manifest/term_index/mod.rs")),
        ("TierChunks", include_str!("manifest/term_index/mod.rs")),
        ("SuperfileReader", include_str!("../superfile/reader.rs")),
        ("FtsReader", include_str!("../superfile/fts/reader/core.rs")),
        (
            "ColumnMeta",
            include_str!("../superfile/fts/reader/metadata.rs"),
        ),
        (
            "VectorReader",
            include_str!("../superfile/vector/reader.rs"),
        ),
        (
            "ColumnReader",
            include_str!("../superfile/vector/reader.rs"),
        ),
    ];

    /// The fields `owner`'s definition in `source` declares: each line of its
    /// body indented once that names a field.
    fn declared_fields(owner: &str, source: &str) -> BTreeSet<String> {
        let header = source
            .lines()
            .position(|line| {
                let line = match line.split_once(' ') {
                    Some((visibility, rest)) if visibility.starts_with("pub") => rest,
                    _ => line,
                };
                line == format!("struct {owner} {{")
            })
            .unwrap_or_else(|| panic!("no definition of {owner}"));
        source
            .lines()
            .skip(header + 1)
            .take_while(|line| *line != "}")
            .filter_map(|line| {
                let line = line.strip_prefix("    ")?;
                if line.starts_with(' ') || line.starts_with('/') || line.starts_with('#') {
                    return None;
                }
                let line = line
                    .strip_prefix("pub(crate) ")
                    .or_else(|| line.strip_prefix("pub(super) "))
                    .or_else(|| line.strip_prefix("pub "))
                    .unwrap_or(line);
                let (name, _) = line.split_once(':')?;
                name.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                    .then(|| name.to_owned())
            })
            .collect()
    }

    #[test]
    fn every_field_of_a_cache_holding_struct_is_classified() {
        // Each struct that holds a cache a query fills, read from its source:
        //  - every field it declares is in CROSS_QUERY_CACHES;
        //  - every entry there names a field it declares, once.
        // This test pins the inventory: a field added to one of these structs
        // fails here until it is classified, and a cache that holds data is
        // dropped in `Supertable::forget_query_data` before it is marked so.
        let mut listed: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
        for cache in CROSS_QUERY_CACHES {
            assert!(
                listed
                    .entry(cache.owner)
                    .or_default()
                    .insert(cache.field.to_owned()),
                "{}::{} is listed twice",
                cache.owner,
                cache.field
            );
        }
        for (owner, source) in OWNERS {
            let declared = declared_fields(owner, source);
            let classified = listed.remove(owner).unwrap_or_default();
            let unclassified: Vec<_> = declared.difference(&classified).collect();
            let stale: Vec<_> = classified.difference(&declared).collect();
            assert!(
                unclassified.is_empty(),
                "{owner} has fields CROSS_QUERY_CACHES does not classify: {unclassified:?}"
            );
            assert!(
                stale.is_empty(),
                "CROSS_QUERY_CACHES lists fields {owner} no longer has: {stale:?}"
            );
        }
        assert!(
            listed.is_empty(),
            "CROSS_QUERY_CACHES lists structs the test does not read: {:?}",
            listed.keys()
        );
    }
}
