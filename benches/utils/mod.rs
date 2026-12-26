// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

// Shared bench library:
//
// - `corpus/` — synthetic data (stream + optional grading cache)
// - `ingest/` — stream corpus → append → commit → object storage
// - `fixture/` — one shared 10M ingest per process (`supertable_all`)
// - `superfile`, `supertable` — tier-specific bench runners by modality
// - `tiers`, `markdown`, `rss` — storage backends + reporting

pub mod cold_store;
pub mod corpus;
pub mod cost;
pub mod cpu;
pub mod dataset;
pub mod executors;
pub mod fixture;
pub mod harness;
pub mod ingest;
pub mod markdown;
pub mod report;
pub mod rss;
pub mod rustfs_server;
pub mod storage_meter;
pub mod storage_options;
pub mod tiers;

pub mod superfile;
pub mod supertable;

pub mod analyzers;
pub mod catalog_sql;
pub mod commit_contention;
pub mod commit_latency;
pub mod concurrent;
pub mod diag_common;
/// Linux-only relies on `/proc/self/io` and `posix_fadvise`
#[cfg(target_os = "linux")]
pub mod disk_warm;
pub mod filtered_vector;
pub mod fts_diag;
pub mod fts_fields;
pub mod fts_merge;
pub mod fts_quality;
pub mod hybrid_optimize;
pub mod json_path;
pub mod null_prune;
pub mod recall_while_ingest;
pub mod scale;
pub mod sql_diag;
pub mod stats_deletes;
pub mod supertable_update;
pub mod tombstone_overhead;
pub mod unified_object_store;
pub mod wide_sparse;
pub mod wide_statements;
pub mod write_diag;
