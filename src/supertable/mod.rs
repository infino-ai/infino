// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Supertable layer — the in-memory cross-superfile query + manifest
//! layer over [`SuperfileBuilder`] / [`SuperfileReader`].
//!
//! A supertable is to superfile what an Iceberg / Delta table is
//! to Parquet: a small in-memory manifest on top of an append-only
//! set of immutable superfile superfiles, queryable as one logical
//! table via SQL + FTS + vector kNN.
//!
//! ## Layout
//!
//! - [`options`] — `SupertableOptions` + `::new` validation.
//! - [`utils::vector_split`] — pulls `FixedSizeList<Float32>` columns
//!   out of an input `RecordBatch` so the scalar-only batch can be
//!   handed to the underlying [`SuperfileBuilder`].
//! - [`utils::idgen`] — 128-bit Snowflake-style generator for the
//!   auto-injected `_id` column.
//! - [`manifest`] — `ManifestSnapshot`, `SuperfileEntry`, `ScalarStatsAgg`,
//!   `FtsSummaryAgg`, `VectorSummary`, plus the `Bloom` skip-summary
//!   container.
//! - [`handle`] — `Supertable` (clone-shared handle) and
//!   `SupertableReader` (snapshot-pinned reader).

pub(crate) mod build;
pub(crate) mod companion;
pub mod error;
pub(crate) mod gc;
#[cfg(feature = "graph-index")]
pub(crate) mod graph_index;
pub mod handle;
pub(crate) mod hidden_deleted;
pub(crate) mod hydrate;
pub mod idempotency;
/// The inventory of what a table keeps between queries, checked by tests.
#[cfg(test)]
pub(crate) mod keep;
pub mod lazy_source;
pub mod manifest;
#[cfg(any(test, feature = "test-helpers"))]
pub mod merge;
pub mod mutations;
pub(crate) mod opann;
pub(crate) mod optimize;
pub mod options;
pub mod query;
pub mod reader_cache;
pub(crate) mod reindex;
pub mod schema;
pub(crate) mod slow_vector_state;
pub mod stats;
pub mod tombstones;
pub mod utils;
pub mod wal;
pub mod writer;

pub use error::{
    BuildError, CommitError, GcError, OpenError, OptimizeError, QueryError, ReindexError,
};
pub use gc::GcReport;
pub use handle::{Supertable, SupertableReader};
pub use lazy_source::StorageRangeSource;
pub use manifest::{
    FtsSummaryAgg, ManifestLoadError, ManifestPartLoader, ManifestSnapshot, ScalarStatsAgg,
    SuperfileEntry, SuperfileList, SuperfileUri, VectorSummary,
};
pub use mutations::MutationStats;
pub use options::{Consistency, KeepBetweenQueries, SupertableOptions};
pub use reader_cache::{InMemoryReaderCache, ReaderCacheError, SuperfileReaderCache};
pub use stats::SupertableStats;
pub use writer::SupertableWriter;

/// Re-export of [`crate::storage`] under the
/// `supertable::storage::*` path. Storage moved out from
/// under `supertable` so the trait + impls can be consumed
/// by `superfile` (and any other crate-level module)
/// without inverting the layering — the alias preserves
/// existing call-site paths.
// `supertable::storage` alias. `pub` under `test-helpers` (tests reach
// `infino::supertable::storage::*`); `pub(crate)` otherwise so internal
// `supertable::storage::…` paths still resolve without re-exporting a
// crate-private module onto the public surface (which would be E0365).
#[cfg(feature = "test-helpers")]
pub use crate::storage;
#[cfg(not(feature = "test-helpers"))]
pub(crate) use crate::storage;
pub use crate::storage::{
    AzureStorageProvider, LocalFsStorageProvider, ObjectMeta, S3StorageProvider, StorageError,
    StorageProvider,
};
