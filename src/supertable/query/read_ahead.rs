// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Read-ahead for SQL scans of superfiles that are not local yet.
//!
//! The Parquet reader asks for one row group's columns, decodes them, and only
//! then asks for the next row group. On a cold superfile every ask is a GET to
//! object storage, so the scan waits on one GET at a time while the CPU sits
//! idle. Read-ahead downloads the next row groups while the scan decodes:
//!
//! ```text
//!   without:  fetch 0 | decode 0 | fetch 1 | decode 1 | fetch 2 | decode 2 | ...
//!   with:     fetch 0 | decode 0 | fetch 1 | decode 1 | decode 2 | decode 3 | ...
//!                                           └fetch 2,3┘ └────fetch 4,5────┘
//! ```
//!
//! **It downloads only what the scan would download itself, just earlier.** A
//! scan a `LIMIT` or top-k stops early may leave some of it unread: per
//! reader, no more row groups than the scan has read (see below).
//!
//! # Which row groups
//!
//! DataFusion prunes a file's row groups (by the partition's byte range, the
//! row-group statistics and the page index) only after it creates the reader,
//! so the reader repeats that pruning first. Of a row group the scan reads
//! only in part (deleted rows, an index's row selection, pages the page index
//! rules out), it downloads only the pages the scan will read, by Parquet's
//! own rule (see [`Order::fetched_ranges`]), or leaves the row group to the
//! scan when it can't know them (see [`ScanReadAhead::pages_known`]).
//!
//! # When it starts and stops
//!
//! - It starts once the scan reads a second planned row group in order, and
//!   that read took most of what the plan selects of each column (see
//!   [`MIN_SELECTED_READ_PERCENT`]).
//! - It stops for good when the scan reads out of order, keeping only the
//!   batch the scan is in. At most two batches are wasted.
//! - It never starts while every read finds its bytes already local.
//! - It runs under a `LIMIT` or a top-k too. Such a scan is marked before it
//!   runs (see [`ScanReadAhead::set_may_stop_early`]), and wastes only what
//!   its readers hold unread when it stops: per reader, no more row groups
//!   than it has read (see below), and at most [`READ_AHEAD_SCAN_MAX_BYTES`]
//!   for the whole scan. A top-k's filter also prunes the row groups of each
//!   file planned after it tightens.
//!
//! # How it downloads
//!
//! One batch at a time: the next batch starts once the scan reads from the
//! last one. A full scan's batch takes as many row groups as fit half the
//! reader's byte cap. In a scan a `LIMIT` or top-k can stop early, a reader
//! never holds more row groups unread than the scan has read in order
//! (counting row groups it found already local), so its batches grow as the
//! scan keeps reading, and a scan that stops has fetched ahead no more row
//! groups than it read.
//!
//! A batch downloads each row group in the spans the scan would read it in
//! (see [`ReadAhead::walk_ahead`]), and keeps clear of bytes another read may
//! be downloading at the same moment, so no block is downloaded twice (see
//! [`leave_shared_ends`]).
//!
//! # Memory
//!
//! Downloaded bytes are held here until the scan reads them, reserved from the
//! connection's memory budget: at most half of it ([`BUDGET_SHARE_PERCENT`]),
//! 16 MiB per reader (one file in one partition) and 256 MiB per scan. A batch
//! reserves what the cache downloads for it, which can be more than the
//! scan's bytes. It also takes room under the disk cache's write-behind cap
//! first, so the cache keeps what it downloads. With no room there (a cache
//! disk slower than the network, say), it starts nothing, and the scan reads
//! those row groups itself.
//!
//! When anything else on the connection needs memory the budget can't give, a
//! join's build side say, read-ahead gives back everything it holds and stays
//! off for the rest of the scan (see [`Reclaim`]). The scan then reads those
//! row groups itself, usually from the disk cache.
//!
//! # Counting
//!
//! Read-ahead's downloads are not counted as page reads, and the scan's reads
//! are counted as usual, so `sql_page_bytes` is the same with or without it.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt, mem,
    ops::Range,
    panic::resume_unwind,
    slice::from_ref,
    sync::{
        Arc, Mutex, MutexGuard, Once, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use arrow_schema::SchemaRef;
use bytes::Bytes;
use datafusion::{
    common::parquet_config::RowGroupRangeAssignment,
    datasource::{
        listing::{FileRange, PartitionedFile},
        physical_plan::parquet::{
            PagePruningAccessPlanFilter, ParquetAccessPlan, ParquetFileMetrics, RowGroupAccess,
            RowGroupAccessPlanFilter, apply_file_schema_type_coercions,
        },
    },
    object_store::path::Path as ObjPath,
    physical_expr::{PhysicalExpr, PhysicalExprSimplifier},
    physical_expr_adapter::{DefaultPhysicalExprAdapterFactory, PhysicalExprAdapterFactory},
    physical_expr_common::physical_expr::snapshot_generation,
    physical_optimizer::pruning::{PruningPredicate, PruningPredicateBuilder},
    physical_plan::metrics::ExecutionPlanMetricsSet,
};
use futures::{FutureExt, future::BoxFuture};
use object_store::{ObjectStore, Result as OsResult};
use parquet::{
    arrow::{
        arrow_reader::ArrowReaderOptions, async_reader::AsyncFileReader, parquet_to_arrow_schema,
    },
    errors::{ParquetError, Result as ParquetResult},
    file::metadata::{ParquetMetaData, RowGroupMetaData},
};
use tokio::{
    spawn,
    task::{AbortHandle, JoinHandle},
};
use tracing::Instrument;

use crate::{
    memory::{ConnectionMemoryBudget, Reclaim, Reservation},
    superfile::CacheBlocks,
    supertable::query::{
        df_object_store::{SuperfileObjectStore, merged_ranges},
        store_reader::StoreReader,
    },
};

/// Row groups a batch looks at before half the reader's cap can end it, so a
/// batch is more than the row group the scan reads next. Fitting the batch to
/// the cap can still cut it to one.
const READ_AHEAD_MIN_ROW_GROUPS: usize = 2;

/// Planned row groups a reader has read when it enters the order: the one
/// before, and the one entered.
const ENTERED_ORDER_ROW_GROUPS: usize = 2;

/// Batches a reader keeps in flight: one the scan decodes from and one
/// downloading, so each batch is sized to half the reader's cap.
const READ_AHEAD_BATCHES_IN_FLIGHT: usize = 2;

/// Most bytes one reader (one file in one partition) may hold. A batch takes
/// as many row groups as fit half of it (in a scan that may stop early, no
/// more than the scan has read): on a file of small row groups, one round trip
/// per batch instead of one per row group. A row group over half of it is read
/// ahead on its own; one over all of it is left to the scan.
const READ_AHEAD_MAX_BYTES: usize = 16 << 20;

/// Most bytes all readers of one scan may hold, so a scan stays bounded even
/// when the memory budget has no limit.
const READ_AHEAD_SCAN_MAX_BYTES: usize = 256 << 20;

/// How much of what the plan selects of each column, in percent, a row
/// group's read must take before read-ahead downloads the next row groups'
/// selected pages. A read that takes less isn't the scan the plan describes.
const MIN_SELECTED_READ_PERCENT: u64 = 75;

/// Read-ahead uses at most this share of the connection's memory budget, and
/// leaves the rest to joins, sorts and appends, which can't do without it. A
/// take's prefetch is held to the same share.
pub(crate) const BUDGET_SHARE_PERCENT: usize = 50;

/// Widest run of skipped pages inside one column chunk that the scan reads
/// through to fetch the cold kept pages on either side in one GET. The store
/// already reads through gaps up to 1 MiB (see [`merged_ranges`]); inside one
/// chunk this goes to 2 MiB, about what one stream moves while a GET waits for
/// its first byte (25 to 45 ms on GCS, at about 60 MB/s: 1.5 to 2.7 MB). It
/// saves GETs, which are billed while in-region bytes are not, rather than
/// time: the two GETs would have run side by side, and the one GET now streams
/// the gap too.
pub(super) const PAGE_READ_THROUGH_BYTES: u64 = 2 << 20;

/// Longest span a chain of read-throughs may grow to. One stream carries the
/// whole span, where the GETs it replaces would have run side by side, so a
/// longer chain trades time for GETs; at 16 MiB a span is a large GET of the
/// size object stores serve at full speed, and the memory one download holds
/// beyond the pages it keeps stays bounded.
const MAX_READ_THROUGH_SPAN_BYTES: u64 = 16 << 20;

/// Shared by every reader of one scan: the store, the memory budget and the
/// scan's filter.
pub(crate) struct ScanReadAhead {
    store: Arc<SuperfileObjectStore>,
    budget: Arc<ConnectionMemoryBudget>,
    /// The scan's filter (including a join's filter that fills in while the
    /// join runs), and the adapter that maps it onto each file's schema. Set
    /// when the scan starts, see [`Self::set_predicate`]; unset without one.
    predicate: OnceLock<(Arc<dyn PhysicalExpr>, Arc<dyn PhysicalExprAdapterFactory>)>,
    /// The table's schema, which the filter is written against.
    schema: SchemaRef,
    /// Turned off when the budget takes read-ahead's memory back (see
    /// [`Reclaim`]).
    enabled: AtomicBool,
    /// Set when a `LIMIT` or top-k can stop the scan early (see
    /// [`Self::set_may_stop_early`]).
    may_stop_early: AtomicBool,
    /// Set when the scan pushes its filter down as a row filter (see
    /// [`Self::set_predicate`]).
    row_filter: AtomicBool,
    /// The file each partition opened last, and the filter's generation then
    /// (see [`Self::opened`]).
    opens: Mutex<HashMap<usize, (ObjPath, Option<FileRange>, u64)>>,
    /// Bytes all readers of this scan hold, capped at
    /// [`READ_AHEAD_SCAN_MAX_BYTES`].
    held: AtomicUsize,
    /// Every reader's batches, so [`Reclaim::reclaim`] can give them back.
    batches: Mutex<Vec<Weak<Mutex<Held>>>>,
    /// Registers the scan with the budget on its first batch.
    registered: Once,
    /// Less than [`READ_AHEAD_MAX_BYTES`] for a test over a small file.
    #[cfg(test)]
    reader_cap_bytes: usize,
}

impl fmt::Debug for ScanReadAhead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScanReadAhead")
            .field("enabled", &self.enabled.load(Ordering::Relaxed))
            .field(
                "may_stop_early",
                &self.may_stop_early.load(Ordering::Relaxed),
            )
            .field("row_filter", &self.row_filter.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl ScanReadAhead {
    /// Read-ahead for a scan over `schema`, on until the budget takes its
    /// memory back.
    pub(crate) fn new(
        store: Arc<SuperfileObjectStore>,
        budget: Arc<ConnectionMemoryBudget>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            store,
            budget,
            predicate: OnceLock::new(),
            schema,
            enabled: AtomicBool::new(true),
            may_stop_early: AtomicBool::new(false),
            row_filter: AtomicBool::new(false),
            opens: Mutex::new(HashMap::new()),
            held: AtomicUsize::new(0),
            batches: Mutex::new(Vec::new()),
            registered: Once::new(),
            #[cfg(test)]
            reader_cap_bytes: READ_AHEAD_MAX_BYTES,
        }
    }

    /// Most bytes one reader may hold: [`READ_AHEAD_MAX_BYTES`], or less
    /// under test.
    fn reader_cap(&self) -> usize {
        #[cfg(test)]
        {
            self.reader_cap_bytes
        }
        #[cfg(not(test))]
        {
            READ_AHEAD_MAX_BYTES
        }
    }

    /// Most bytes one batch may take: half the reader's cap, so the next batch
    /// can download while the scan decodes this one.
    fn batch_cap(&self) -> usize {
        self.reader_cap() / READ_AHEAD_BATCHES_IN_FLIGHT
    }

    /// The same scan with a smaller per-reader cap, so a test over a small
    /// file can pin how many row groups a batch takes.
    #[cfg(test)]
    pub(crate) fn with_reader_cap(mut self, bytes: usize) -> Self {
        self.reader_cap_bytes = bytes;
        self
    }

    /// Hand over the scan's filter, its schema adapter (DataFusion's default
    /// if none), and whether the scan pushes it down as a row filter, so
    /// readers prune row groups the way the scan does. The first call wins,
    /// since every partition runs the same plan.
    pub(crate) fn set_predicate(
        &self,
        predicate: Arc<dyn PhysicalExpr>,
        adapter: Option<Arc<dyn PhysicalExprAdapterFactory>>,
        row_filter: bool,
    ) {
        let adapter = adapter.unwrap_or_else(|| Arc::new(DefaultPhysicalExprAdapterFactory));
        let _ = self.predicate.set((predicate, adapter));
        self.row_filter.fetch_or(row_filter, Ordering::Relaxed);
    }

    /// Whether the scan of a file opened at filter generation `opened` reads
    /// exactly the pages its plan selects; if not, read-ahead leaves a row
    /// group read in part to the scan. It doesn't when:
    /// - the filter moved since the file opened: it prunes other pages;
    /// - the scan pushes its filter down as a row filter: it reads the
    ///   filter's columns over pages widened to its batches, and the rest
    ///   over the rows the filter keeps;
    /// - the scan may stop early ([`Self::set_may_stop_early`]): a `LIMIT` on
    ///   the scan prunes pages to the first that fill it. A top-k or a `LIMIT`
    ///   above a filter doesn't, but is marked the same, so read-ahead leaves
    ///   their row groups read in part to the scan too.
    fn pages_known(&self, opened: u64) -> bool {
        self.generation() == opened
            && !self.row_filter.load(Ordering::Relaxed)
            && !self.may_stop_early()
    }

    /// The filter handed over, if any.
    #[cfg(test)]
    pub(crate) fn predicate(&self) -> Option<&Arc<dyn PhysicalExpr>> {
        self.predicate.get().map(|(predicate, _)| predicate)
    }

    /// The filter's generation when `partition` opened `file`, one entry per
    /// partition. A second reader of the file (for its bloom filters) keeps it.
    fn opened(&self, partition: usize, file: &PartitionedFile) -> u64 {
        let now = self.generation();
        let (location, range) = (&file.object_meta.location, &file.range);
        let mut opens = self.opens.lock().unwrap_or_else(PoisonError::into_inner);
        match opens.get(&partition) {
            Some((opened, opened_range, generation))
                if opened == location && opened_range == range =>
            {
                *generation
            }
            _ => {
                opens.insert(partition, (location.clone(), range.clone(), now));
                now
            }
        }
    }

    /// The filter's generation now, `0` without a filter or for one that never
    /// changes.
    fn generation(&self) -> u64 {
        self.predicate
            .get()
            .map_or(0, |(predicate, _)| snapshot_generation(predicate))
    }

    /// Whether readers created now read ahead.
    fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Mark the scan as one a `LIMIT` or top-k can stop early, so its readers
    /// never hold more row groups unread than the scan has read: what it
    /// downloaded past the stop is wasted. Set by the plan rule
    /// `ReadAheadUnderLimit` before the scan runs.
    pub(crate) fn set_may_stop_early(&self) {
        self.may_stop_early.store(true, Ordering::Relaxed);
    }

    /// Whether a `LIMIT` or top-k can stop the scan early.
    pub(crate) fn may_stop_early(&self) -> bool {
        self.may_stop_early.load(Ordering::Relaxed)
    }

    /// A reader for a file whose footer wasn't parsed at open. It reads the
    /// footer itself, like DataFusion's own reader, and never reads ahead.
    pub(crate) fn plain_reader(
        &self,
        file: &PartitionedFile,
        footer_size_hint: Option<usize>,
    ) -> StoreReader {
        let store: Arc<dyn ObjectStore> = Arc::clone(&self.store) as Arc<dyn ObjectStore>;
        let reader = StoreReader::new(store, file.object_meta.location.clone())
            .with_file_size(file.object_meta.size);
        match footer_size_hint {
            Some(hint) => reader.with_footer_size_hint(hint),
            None => reader,
        }
    }

    /// The reader for `file` in one partition, using the footer parsed at
    /// open. `file` carries the access plan and the partition's byte range.
    pub(crate) fn reader(
        self: &Arc<Self>,
        partition: usize,
        file: PartitionedFile,
        meta: Arc<ParquetMetaData>,
    ) -> ReadAhead {
        ReadAhead {
            scan: Arc::clone(self),
            meta,
            order: None,
            generation: self.opened(partition, &file),
            state: if self.is_enabled() {
                State::Unplanned(None)
            } else {
                State::Off
            },
            batches: Vec::new(),
            columns: BTreeSet::new(),
            decoding: false,
            admitted: None,
            file_schema: None,
            file,
        }
    }

    /// The row-group pruning for one file ([`file_pruning`] of the filter
    /// handed over). `None` without a filter, or if it doesn't convert. Then
    /// the scan may skip row groups this reader planned, and read-ahead turns
    /// off when the reads go out of order.
    fn pruning(&self, file_schema: &SchemaRef) -> Option<(PruningPredicate, SchemaRef)> {
        let (predicate, adapter) = self.predicate.get()?;
        file_pruning(predicate, adapter, &self.schema, file_schema)
    }

    /// Reserve `bytes`, or `None` if that takes the budget past
    /// [`BUDGET_SHARE_PERCENT`] or the scan past [`READ_AHEAD_SCAN_MAX_BYTES`].
    /// The share is checked before and after reserving, so readers racing for
    /// the last of it can't all get through.
    fn reserve(self: &Arc<Self>, bytes: usize) -> Option<Hold> {
        self.registered.call_once(|| {
            let scan: Weak<ScanReadAhead> = Arc::downgrade(self);
            self.budget.register_reclaim(scan);
        });
        let held = Hold {
            scan: Arc::clone(self),
            bytes,
            _reservation: self
                .budget
                .try_reserve_within_share(bytes, BUDGET_SHARE_PERCENT)?,
        };
        self.held.fetch_add(bytes, Ordering::Relaxed);
        (self.held.load(Ordering::Relaxed) <= READ_AHEAD_SCAN_MAX_BYTES).then_some(held)
    }

    /// Track a reader's batch so [`Reclaim::reclaim`] can give it back, or give
    /// it back now if read-ahead was turned off while it was being set up.
    fn track(&self, held: &Arc<Mutex<Held>>) {
        let mut batches = self.batches.lock().unwrap_or_else(PoisonError::into_inner);
        if self.is_enabled() {
            batches.retain(|batch| batch.strong_count() > 0);
            batches.push(Arc::downgrade(held));
        } else {
            lock(held).give_back();
        }
    }
}

impl Reclaim for ScanReadAhead {
    /// Turn read-ahead off and give back what every reader holds; each reader
    /// then reads for itself. Off for the rest of the scan, so a join that
    /// grows step by step doesn't race read-ahead for the memory.
    fn reclaim(&self) {
        // Readers created from now on never read ahead, and readers already
        // reading start no more batches.
        self.enabled.store(false, Ordering::Relaxed);
        let batches = mem::take(&mut *self.batches.lock().unwrap_or_else(PoisonError::into_inner));
        for held in batches.iter().filter_map(Weak::upgrade) {
            lock(&held).give_back();
        }
    }
}

/// Bytes held ahead: a budget reservation and the scan's count, both given
/// back on drop.
struct Hold {
    scan: Arc<ScanReadAhead>,
    bytes: usize,
    _reservation: Reservation,
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.scan.held.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Where a reader is in its file; each read moves it on:
///
/// ```text
///   Unplanned(None) ──any read──▶ Unplanned(that offset)
///
///   Unplanned(at):  every range of this read is local, nothing planned yet ──▶ Unplanned(this offset)
///                   bytes outside every row group ──────────────────────────▶ stay
///                   `at` was outside every row group, this read is inside ──▶ Unplanned(this offset)
///                   the same row group as `at` ─────────────────────────────▶ stay
///                   the planned row group after `at`'s ─────────────────────▶ InOrder { last: it, read_count: 2 }, look ahead
///                   any other row group ────────────────────────────────────▶ Off
///
///   InOrder:        bytes outside every row group ──────────────────────────▶ stay
///                   row group `last` again ─────────────────────────────────▶ stay
///                   the next planned row group ─────────────────────────────▶ last = it, read_count + 1, serve it, look ahead
///                   any other row group ────────────────────────────────────▶ serve it if held, drop the rest, Off
///
///   Off:            terminal. Also where a reader starts once the budget has
///                   taken read-ahead's memory back.
/// ```
///
/// "Look ahead" happens only if the read took most of what the plan selects
/// of each column (see [`MIN_SELECTED_READ_PERCENT`]) and the scan has read
/// from every batch held.
#[derive(Clone, Copy)]
enum State {
    /// Not reading in the planned order yet. Holds the offset to compare the
    /// next read with: the first read inside a row group, or the latest read
    /// while every read was local. `None` before any read.
    Unplanned(Option<u64>),
    /// Reading in the planned order; `last` is the row group read last, and
    /// `read_count` how many planned row groups the scan has read in order.
    InOrder {
        last: usize,
        read_count: usize,
    },
    Off,
}

/// The row groups this partition reads, and how.
struct Order {
    /// Every row group's byte span in the file, in file order (not only this
    /// partition's), so a binary search finds an offset's row group.
    spans: Vec<Range<u64>>,
    /// The access plan after repeating DataFusion's pruning.
    plan: ParquetAccessPlan,
    /// Per row group, whether another partition reads it (it survives the
    /// same pruning but is outside this partition's byte range).
    elsewhere: Vec<bool>,
    /// Whether the scan reads exactly the pages `plan` selects (see
    /// [`ScanReadAhead::pages_known`]).
    pages_known: bool,
}

impl Order {
    /// The row group holding `offset`, or `None` outside every row group (the
    /// footer, page indexes, bloom filters).
    fn row_group_of(&self, offset: u64) -> Option<usize> {
        let i = self.spans.partition_point(|span| span.end <= offset);
        self.spans
            .get(i)
            .filter(|span| span.contains(&offset))
            .map(|_| i)
    }

    /// Planned row groups after `row_group`, in order.
    fn after(&self, row_group: usize) -> impl Iterator<Item = usize> + '_ {
        (row_group + 1..self.plan.len()).filter(|&rg| self.plan.should_scan(rg))
    }

    /// The byte ranges the scan fetches for `columns` of `row_group`, by
    /// Parquet's own rule: with a row selection and an offset index, each
    /// column's dictionary page and the data pages holding a selected row;
    /// otherwise its whole chunk. `None` for a row group the scan reads in
    /// part while its pages aren't known: read-ahead leaves it to the scan.
    fn fetched_ranges(
        &self,
        meta: &ParquetMetaData,
        row_group: usize,
        columns: &[usize],
    ) -> Option<Vec<Range<u64>>> {
        let row_group_meta = meta.row_group(row_group);
        let chunks = || {
            columns
                .iter()
                .map(|&c| chunk_range(row_group_meta, c))
                .collect()
        };
        let RowGroupAccess::Selection(selection) = &self.plan.inner()[row_group] else {
            return Some(chunks());
        };
        if !self.pages_known {
            let rows = row_group_meta.num_rows() as usize;
            return (selection.row_count() >= rows).then(chunks);
        }
        let page_index = meta.page_index_for_row_group(row_group);
        let pages = |column: usize| {
            let chunk = chunk_range(row_group_meta, column);
            let Some(locations) = page_index
                .offset_index(column)
                .map(|index| index.page_locations().as_slice())
            else {
                return vec![chunk];
            };
            let dictionary = locations
                .first()
                .map(|first| chunk.start..first.offset as u64)
                .filter(|dictionary| !dictionary.is_empty());
            dictionary
                .into_iter()
                .chain(selection.scan_ranges(locations))
                .collect()
        };
        Some(columns.iter().flat_map(|&c| pages(c)).collect())
    }
}

/// The next planned row groups that aren't all local, downloaded together.
/// Dropping it cancels the download and gives its bytes back to the budget
/// (dropping a tokio `JoinHandle` alone would leave the download running).
struct Batch {
    /// Each row group and the spans it downloads in.
    row_groups: Vec<(usize, Vec<Span>)>,
    /// What the download fetches, in order (see [`fetch_spans`]).
    spans: Vec<Span>,
    /// The download, until the scan has waited for it.
    task: Option<JoinHandle<OsResult<Vec<Bytes>>>>,
    /// Which of `row_groups` the scan has read.
    served: Vec<bool>,
    /// What the batch reserved (see [`Cost::reserved`]), counted against the
    /// reader's cap.
    reserved: usize,
    /// What the batch holds, shared with the scan so it can give it back.
    held: Arc<Mutex<Held>>,
}

/// A batch's bytes and the memory reserved for them. The scan can empty it
/// from any thread when the connection needs the memory (see
/// [`Reclaim::reclaim`]); the reader then reads those row groups itself.
struct Held {
    /// The bytes of the batch's spans. `None` while downloading, or if the
    /// download failed or was given back.
    bytes: Option<Vec<Bytes>>,
    /// The memory reserved; `None` once given back.
    hold: Option<Hold>,
    /// Cancels the download.
    download: AbortHandle,
}

impl Held {
    /// Cancel the download, and drop the bytes and their reservation.
    fn give_back(&mut self) {
        self.download.abort();
        self.bytes = None;
        self.hold = None;
    }
}

fn lock(held: &Mutex<Held>) -> MutexGuard<'_, Held> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Batch {
    fn position(&self, row_group: usize) -> Option<usize> {
        self.row_groups.iter().position(|(rg, _)| *rg == row_group)
    }

    /// Whether the scan has yet to read from this batch. Its download may be
    /// done already: the task is let go only on the scan's first read.
    fn unreached(&self) -> bool {
        self.task.is_some()
    }

    /// Whether the batch has bytes to serve: downloaded, and not given back.
    fn has_bytes(&self) -> bool {
        lock(&self.held).bytes.is_some()
    }

    /// Wait for the download, if it's still running. Bytes given back while
    /// it ran stay given back.
    async fn settle(&mut self) {
        if let Some(task) = &mut self.task {
            let fetched = match task.await {
                Ok(Ok(spans)) => Some(spans),
                Err(e) if e.is_panic() => resume_unwind(e.into_panic()),
                Ok(Err(_)) | Err(_) => None,
            };
            self.task = None;
            let mut held = lock(&self.held);
            if held.hold.is_some() {
                held.bytes = fetched;
            }
        }
    }

    /// `range` split, in order, into bytes the batch holds and the gaps it
    /// doesn't.
    fn pieces(&self, range: &Range<u64>) -> Vec<Piece> {
        let mut pieces = Vec::new();
        let mut at = range.start;
        if let Some(fetched) = &lock(&self.held).bytes {
            for (span, bytes) in self.spans.iter().zip(fetched) {
                let (start, end) = (
                    at.max(span.bytes.start),
                    range.end.min(span.bytes.start + bytes.len() as u64),
                );
                if start >= end {
                    continue;
                }
                if at < start {
                    pieces.push(Piece::Missing(at..start));
                }
                pieces.push(Piece::Held(span.piece(bytes, start..end)));
                at = end;
            }
        }
        if at < range.end {
            pieces.push(Piece::Missing(at..range.end));
        }
        pieces
    }
}

/// Part of a requested range: bytes the batch holds, or a gap it doesn't.
enum Piece {
    Held(Bytes),
    Missing(Range<u64>),
}

impl Drop for Batch {
    fn drop(&mut self) {
        lock(&self.held).download.abort();
    }
}

/// How a batch downloads its row groups' spans, each already merged the way
/// the scan would read that row group alone (see [`ReadAhead::walk_ahead`]):
/// - across row groups, spans that touch become one span, which reads through
///   skipped pages if either did;
/// - two spans whose cache downloads could overlap go in one cluster and
///   download one after the other: a span planned while the one before is
///   still downloading counts those blocks as missing and plans a window that
///   reaches less far, so a cluster of short spans would take more GETs;
/// - every other span starts its own cluster, and clusters download in
///   parallel.
///
/// Only an overlap puts two spans in order: ordering every span would
/// download a batch one span at a time, no faster than the scan itself.
fn fetch_spans(row_groups: &[(usize, Vec<Span>)], blocks: Option<CacheBlocks>) -> Vec<Vec<Span>> {
    let mut clusters: Vec<Vec<Span>> = Vec::new();
    for span in row_groups.iter().flat_map(|(_, spans)| spans) {
        if let Some(cluster) = clusters.last_mut()
            && let Some(prev) = cluster.last_mut()
        {
            if span.bytes.start <= prev.bytes.end {
                prev.bytes.end = prev.bytes.end.max(span.bytes.end);
                prev.read_through |= span.read_through;
                continue;
            }
            if blocks.is_some_and(|blocks| {
                blocks.reach(&span.bytes).start < blocks.reach(&prev.bytes).end
            }) {
                cluster.push(span.clone());
                continue;
            }
        }
        clusters.push(vec![span.clone()]);
    }
    clusters
}

/// Trim the batch so its ends stay clear of `others`, pieces another read may
/// be downloading at the same time. Only the ends can meet another read:
/// - before the batch, under a row filter the scan reads a row group's
///   columns in turns, so it can still be downloading the end of the row
///   group before the batch;
/// - after the batch, another partition can be reading the next row group.
///
/// ```text
///        others before          batch spans            others after
///   ...[ chunk ]---reach--->|  [  ]  [     ]  [ ]  |<-reach---[ chunk ]...
///                           ^ from                 ^ to
/// ```
///
/// The batch keeps only what lies between `from` and `to`, and drops an end
/// span whose own download would cross either line. The scan downloads what
/// is left out itself. A trimmed span stays marked as reading through.
fn leave_shared_ends(
    mut clusters: Vec<Vec<Span>>,
    blocks: CacheBlocks,
    others: &[Range<u64>],
) -> Vec<Vec<Span>> {
    let (Some(start), Some(end)) = (
        clusters
            .first()
            .and_then(|c| c.first())
            .map(|s| s.bytes.start),
        clusters.last().and_then(|c| c.last()).map(|s| s.bytes.end),
    ) else {
        return clusters;
    };
    let from = others
        .iter()
        .filter(|o| o.start < start)
        .map(|o| blocks.reach(o).end)
        .max();
    let to = others
        .iter()
        .filter(|o| o.start >= end)
        .map(|o| blocks.reach(o).start)
        .fold(u64::MAX, u64::min);
    let reaches_before =
        |span: &Span| from.is_some_and(|from| blocks.reach(&span.bytes).start < from);
    for cluster in &mut clusters {
        for span in cluster.iter_mut() {
            span.bytes = span.bytes.start.max(from.unwrap_or(0))..span.bytes.end.min(to);
        }
        cluster.retain(|span| span.bytes.start < span.bytes.end);
        while cluster.first().is_some_and(reaches_before) {
            cluster.remove(0);
        }
        while cluster
            .last()
            .is_some_and(|last| blocks.reach(&last.bytes).end > to)
        {
            cluster.pop();
        }
    }
    clusters.retain(|cluster| !cluster.is_empty());
    clusters
}

/// The most bytes the cache could download for `spans` on a cold file: the
/// union of their [`CacheBlocks::reach`], or the sum of their
/// [`CacheBlocks::download_len`], whichever is smaller.
fn download_bytes<'a>(spans: impl Iterator<Item = &'a Span> + Clone, blocks: CacheBlocks) -> u64 {
    let mut reaches: Vec<Range<u64>> = spans.clone().map(|s| blocks.reach(&s.bytes)).collect();
    reaches.sort_by_key(|r| r.start);
    let (mut reached, mut covered) = (0, 0);
    for reach in reaches {
        reached += reach.end.saturating_sub(reach.start.max(covered));
        covered = covered.max(reach.end);
    }
    let windows = spans.map(|s| blocks.download_len(&s.bytes)).sum();
    reached.min(windows)
}

/// What downloading some spans ahead costs.
#[derive(Clone, Copy)]
struct Cost {
    /// What the cache downloads for them: their own bytes without a cache.
    downloads: u64,
    /// What a batch holding them reserves: the spans, or the downloads if
    /// more, since a read of a whole download is a slice that keeps it alive.
    reserved: usize,
}

/// What downloading `spans` ahead costs, behind the cache `blocks` describe.
fn cost_of<'a>(spans: impl Iterator<Item = &'a Span> + Clone, blocks: Option<CacheBlocks>) -> Cost {
    let bytes: u64 = spans.clone().map(Span::len).sum();
    let downloads = blocks.map_or(bytes, |blocks| download_bytes(spans, blocks));
    Cost {
        downloads,
        reserved: bytes.max(downloads) as usize,
    }
}

/// The [`AsyncFileReader`] for one superfile in one scan partition. It serves
/// the scan's byte ranges, downloads the next row groups while the scan reads
/// in order, and returns the footer parsed at open. See the module docs.
pub(crate) struct ReadAhead {
    scan: Arc<ScanReadAhead>,
    /// The file as DataFusion handed it over: path, access plan, byte range.
    file: PartitionedFile,
    meta: Arc<ParquetMetaData>,
    /// Built on the first read that finds bytes not local yet.
    order: Option<Order>,
    /// The filter's generation when DataFusion opened the file, just before it
    /// pruned the file's pages (see [`ScanReadAhead::pages_known`]).
    generation: u64,
    state: State,
    /// Batches held, oldest first; at most one still downloading.
    batches: Vec<Batch>,
    /// The columns the scan has read since the order was built. Under a row
    /// filter that's more than one read's columns.
    columns: BTreeSet<usize>,
    /// Whether the file's source was told the scan decodes its rows, which
    /// the scan's first read does (see
    /// [`LazyByteSource::decoding_rows`](crate::superfile::LazyByteSource::decoding_rows)).
    decoding: bool,
    /// The row groups the filter admits as it stands, with the filter's
    /// generation they were worked out at ([`ReadAhead::admitted_now`]).
    admitted: Option<(u64, Vec<bool>)>,
    /// The file's Arrow schema, parsed from its footer on first use: a top-k's
    /// filter can change at every row group, and each change prunes again.
    file_schema: Option<Option<SchemaRef>>,
}

impl AsyncFileReader for ReadAhead {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        async move {
            self.read(vec![range])
                .await?
                .pop()
                .ok_or_else(|| ParquetError::General("read-ahead: no bytes for a range".into()))
        }
        .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        self.read(ranges).boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        _options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        let meta = Arc::clone(&self.meta);
        async move { Ok(meta) }.boxed()
    }
}

impl ReadAhead {
    fn location(&self) -> &ObjPath {
        &self.file.object_meta.location
    }

    /// The bytes of `ranges`, in order: from a batch if one holds the row
    /// group, else downloaded now. If this read entered the next planned row
    /// group and took most of what the plan selects of each column, it starts
    /// the next batch.
    async fn read(&mut self, ranges: Vec<Range<u64>>) -> ParquetResult<Vec<Bytes>> {
        if !self.decoding {
            self.decoding = true;
            if let Ok(source) = self.scan.store.source(self.location()) {
                source.decoding_rows();
            }
        }
        let entered = self.advance(&ranges);
        if let Some(order) = &self.order {
            for range in &ranges {
                if let Some(column) = order
                    .row_group_of(range.start)
                    .and_then(|rg| column_of(self.meta.row_group(rg), range))
                {
                    self.columns.insert(column);
                }
            }
        }
        let held = entered.and_then(|rg| {
            let batch = self.batches.iter().position(|b| b.position(rg).is_some())?;
            Some((rg, batch))
        });
        let bytes = match held {
            Some((rg, batch)) => self.serve(rg, batch, &ranges).await?,
            None => self.fetch(&ranges).await?,
        };
        // Only a row group's first read starts a batch, so a second read can't
        // replace it. Under a row filter the scan reads the filter's columns
        // first and the rest after, so a batch holds the filter's columns and
        // the scan reads the rest itself.
        if let Some(rg) = entered
            && matches!(self.state, State::InOrder { last, .. } if last == rg)
            && let Some(columns) = self.mostly_read_columns(rg, &ranges)
        {
            self.start_ahead(rg, &columns);
        }
        Ok(bytes)
    }

    /// Move the state on for a read of `ranges` (see [`State`]). Returns the
    /// row group it enters: the next planned one, or the one it jumped to when
    /// it left the order, so a batch holding it can still serve it.
    fn advance(&mut self, ranges: &[Range<u64>]) -> Option<usize> {
        let offset = ranges.first()?.start;
        let (state, entered) = match self.state {
            State::Off => return None,
            State::Unplanned(None) => (State::Unplanned(Some(offset)), None),
            // Nothing is planned while every read is local: a warm file never
            // pays for planning, and a file cached only at the front starts
            // reading ahead at its first cold row group.
            State::Unplanned(Some(_))
                if self.order.is_none()
                    && ranges
                        .iter()
                        .all(|r| self.scan.store.is_local(self.location(), r)) =>
            {
                (State::Unplanned(Some(offset)), None)
            }
            State::Unplanned(Some(at)) => {
                let order = self.order();
                match (order.row_group_of(at), order.row_group_of(offset)) {
                    (_, None) => (State::Unplanned(Some(at)), None),
                    (None, Some(_)) => (State::Unplanned(Some(offset)), None),
                    (Some(was), Some(rg)) if rg == was => (State::Unplanned(Some(at)), None),
                    (Some(was), Some(rg)) if self.next_read(was, rg) => (
                        State::InOrder {
                            last: rg,
                            read_count: ENTERED_ORDER_ROW_GROUPS,
                        },
                        Some(rg),
                    ),
                    (Some(_), Some(_)) => (State::Off, None),
                }
            }
            State::InOrder { last, read_count } => {
                let order = self.order();
                match order.row_group_of(offset) {
                    None => return None,
                    Some(rg) if rg == last => return None,
                    Some(rg) if self.next_read(last, rg) => {
                        self.pass(last, rg);
                        (
                            State::InOrder {
                                last: rg,
                                read_count: read_count + 1,
                            },
                            Some(rg),
                        )
                    }
                    // Out of order: the scan pruned something this reader
                    // couldn't, so the rest may never be read. Keep only the
                    // batch holding this row group, to serve it.
                    Some(rg) => {
                        self.batches.retain(|b| b.position(rg).is_some());
                        (State::Off, Some(rg))
                    }
                }
            }
        };
        self.state = state;
        entered
    }

    /// Whether the scan reading `rg` after `last` keeps to the planned order:
    /// `rg` is the next planned row group, or every planned one between them
    /// is ruled out by the filter as it stands now. A top-k's or a join's
    /// filter tightens while the scan runs, and DataFusion's opener skips the
    /// row groups it rules out at each row group boundary.
    fn next_read(&mut self, last: usize, rg: usize) -> bool {
        let between: Vec<usize> = match &self.order {
            Some(order) => order.after(last).take_while(|&r| r < rg).collect(),
            None => return false,
        };
        let planned = self
            .order
            .as_ref()
            .is_some_and(|order| order.after(last).any(|r| r == rg));
        planned
            && (between.is_empty() || {
                let admitted = self.admitted_now();
                between
                    .iter()
                    .all(|&r| admitted.is_some_and(|admitted| !admitted[r]))
            })
    }

    /// The scan jumped from `last` to `rg` over planned row groups the filter
    /// now rules out: count them read, and give back each batch left with
    /// nothing to serve. Otherwise a batch the scan jumped over would stay
    /// unreached, hold its memory to the end of the file, and stop the reader
    /// from starting another.
    fn pass(&mut self, last: usize, rg: usize) {
        let Some(order) = &self.order else {
            return;
        };
        let skipped: Vec<usize> = order.after(last).take_while(|&r| r < rg).collect();
        if skipped.is_empty() {
            return;
        }
        self.batches.retain_mut(|batch| {
            for &r in &skipped {
                if let Some(position) = batch.position(r) {
                    batch.served[position] = true;
                }
            }
            let done = batch.served.iter().all(|&served| served);
            if done {
                lock(&batch.held).give_back();
            }
            !done
        });
    }

    /// Per row group, whether the filter as it stands now admits it by its
    /// statistics; `None` without a filter. Worked out again only when the
    /// filter's generation moves, as DataFusion's opener does.
    fn admitted_now(&mut self) -> Option<&[bool]> {
        self.scan.predicate.get()?;
        let generation = self.scan.generation();
        if self
            .admitted
            .as_ref()
            .is_none_or(|(at, _)| *at != generation)
        {
            let groups = self.meta.num_row_groups();
            let file_schema = self
                .file_schema
                .get_or_insert_with(|| parsed_file_schema(&self.meta));
            let pruning = file_schema
                .as_ref()
                .and_then(|schema| self.scan.pruning(schema));
            let admitted = match pruning {
                Some(pruning) => {
                    let plan = statistics_pruned(
                        ParquetAccessPlan::new_all(groups),
                        &self.meta,
                        &pruning,
                        self.file.object_meta.location.as_ref(),
                    );
                    (0..groups).map(|rg| plan.should_scan(rg)).collect()
                }
                None => vec![true; groups],
            };
            self.admitted = Some((generation, admitted));
        }
        self.admitted
            .as_ref()
            .map(|(_, admitted)| admitted.as_slice())
    }

    /// The planned order, built on first use.
    fn order(&mut self) -> &Order {
        let Self {
            scan,
            file,
            meta,
            order,
            generation,
            ..
        } = self;
        order.get_or_insert_with(|| planned_order(scan, file, meta, scan.pages_known(*generation)))
    }

    /// The bytes of `ranges`, downloaded now and counted as read.
    async fn fetch(&self, ranges: &[Range<u64>]) -> ParquetResult<Vec<Bytes>> {
        let clamped = self.scan.store.clamped(self.location(), ranges)?;
        // Counted as the ranges asked for, the way the store counts them: what
        // is read through depends on what the cache holds, and the counts must
        // not.
        self.scan.store.count_page_reads(&clamped);
        self.download(&clamped).await
    }

    /// The bytes of `ranges`, already clamped and counted, downloaded now. Cold
    /// kept pages of one column chunk a little apart come down in one span (see
    /// [`read_through_spans`]).
    async fn download(&self, ranges: &[Range<u64>]) -> ParquetResult<Vec<Bytes>> {
        let store = &self.scan.store;
        let location = self.location();
        let Some(spans) = self.read_through(ranges) else {
            return Ok(store.get_ranges_uncounted(location, ranges).await?);
        };
        let downloads: Vec<Range<u64>> = spans.iter().map(|span| span.bytes.clone()).collect();
        let fetched = store.get_ranges_uncounted(location, &downloads).await?;
        cut(ranges, &spans, &fetched).map_err(|range| {
            ParquetError::General(format!(
                "{location}: range {range:?} came back short from its read-through download"
            ))
        })
    }

    /// The spans the scan downloads `ranges` in, reading them itself; `None`
    /// when it reads through no gap (see [`read_through_spans`]).
    fn read_through(&self, ranges: &[Range<u64>]) -> Option<Vec<Span>> {
        read_through_spans(
            ranges,
            |gap| chunk_holding(&self.meta, gap),
            |around| self.scan.store.is_untouched(self.location(), around),
        )
    }

    /// `ranges` of `row_group`: what `batch` holds comes from it, the rest is
    /// downloaded now. If the batch's download failed, `ranges` are downloaded
    /// as if nothing was read ahead. The batch is dropped once all its row
    /// groups are read, or once this reader is off.
    async fn serve(
        &mut self,
        row_group: usize,
        batch: usize,
        ranges: &[Range<u64>],
    ) -> ParquetResult<Vec<Bytes>> {
        self.batches[batch].settle().await;
        let held = &self.batches[batch];
        let (Some(position), true) = (held.position(row_group), held.has_bytes()) else {
            self.batches.remove(batch);
            return self.fetch(ranges).await;
        };
        // Clamp and count the request the way the store does, wherever its
        // bytes come from.
        let ranges = self
            .scan
            .store
            .clamped(&self.file.object_meta.location, ranges)?;
        self.scan.store.count_page_reads(&ranges);
        // The cache doesn't see reads served from here, so tell it where this
        // reader is, or it may take the reader's next miss for a jump back.
        self.scan.store.note_reads(self.location(), &ranges);
        let held = &mut self.batches[batch];
        let pieces: Vec<Vec<Piece>> = ranges.iter().map(|r| held.pieces(r)).collect();
        held.served[position] = true;
        if held.served.iter().all(|&s| s) || matches!(self.state, State::Off) {
            self.batches.remove(batch);
        }
        let missing: Vec<Range<u64>> = pieces
            .iter()
            .flatten()
            .filter_map(|piece| match piece {
                Piece::Missing(range) => Some(range.clone()),
                Piece::Held(_) => None,
            })
            .collect();
        // Not counted again: the whole request was counted above.
        let mut fetched = self.download(&missing).await?.into_iter();
        pieces
            .into_iter()
            .map(|pieces| {
                let mut parts = pieces
                    .into_iter()
                    .map(|piece| match piece {
                        Piece::Held(bytes) => Some(bytes),
                        // A short gap would shift every byte after it.
                        Piece::Missing(range) => fetched
                            .next()
                            .filter(|bytes| bytes.len() as u64 == range.end - range.start),
                    })
                    .collect::<Option<Vec<Bytes>>>()
                    .ok_or_else(|| {
                        ParquetError::General("read-ahead: a range was not served".into())
                    })?;
                Ok(match parts.len() {
                    1 => parts.pop().unwrap_or_default(),
                    _ => Bytes::from(parts.concat()),
                })
            })
            .collect()
    }

    /// Row groups this reader holds that the scan hasn't read yet.
    fn unread(&self) -> usize {
        self.batches
            .iter()
            .map(|b| b.served.iter().filter(|&&served| !served).count())
            .sum()
    }

    /// Start downloading the next batch: the row groups [`Self::walk_ahead`]
    /// plans, less any from the end that don't fit the reader's cap. Nothing
    /// starts until the scan has read from the newest batch (even one done
    /// downloading), or if the budget or the cache's write-behind cap has no
    /// room.
    fn start_ahead(&mut self, row_group: usize, columns: &[usize]) {
        let State::InOrder { read_count, .. } = self.state else {
            return;
        };
        if !self.scan.is_enabled() || self.batches.iter().any(Batch::unreached) {
            return;
        }
        let blocks = self.scan.store.cache_blocks(self.location());
        let mut row_groups = self.walk_ahead(row_group, read_count, columns, blocks);
        let location = &self.file.object_meta.location;
        let cap = self.scan.reader_cap();
        let batch_cap = self.scan.batch_cap();
        let held: usize = self.batches.iter().map(|b| b.reserved).sum();
        // Drop row groups from the end until the batch fits its share and the
        // reader's cap. One row group may take the whole cap: a row group over
        // half of it is still worth downloading while the scan decodes.
        let (clusters, cost) = loop {
            if row_groups.is_empty() {
                return;
            }
            let mut clusters = fetch_spans(&row_groups, blocks);
            if let Some(blocks) = blocks {
                let others =
                    self.others_near(row_group..row_groups[0].0, columns, &clusters, blocks);
                clusters = leave_shared_ends(clusters, blocks, &others);
            }
            if clusters.is_empty() {
                return;
            }
            let cost = cost_of(clusters.iter().flatten(), blocks);
            let fits = cost.reserved <= batch_cap || row_groups.len() == 1;
            if fits && held + cost.reserved <= cap {
                break (clusters, cost);
            }
            row_groups.pop();
        };
        // Room under the cache's write-behind cap for what the cache will
        // download, held until the download ends, so the cache keeps it.
        let Some(room) = self.scan.store.cache_room_ahead(location, cost.downloads) else {
            return;
        };
        let Some(hold) = self.scan.reserve(cost.reserved) else {
            return;
        };
        let ranges: Vec<Vec<Range<u64>>> = clusters
            .iter()
            .map(|cluster| cluster.iter().map(|span| span.bytes.clone()).collect())
            .collect();
        let store = Arc::clone(&self.scan.store);
        let path = location.clone();
        let task = spawn(
            async move {
                let fetched = store.get_spans_ahead(&path, &ranges).await;
                drop(room);
                fetched
            }
            .in_current_span(),
        );
        let held = Arc::new(Mutex::new(Held {
            bytes: None,
            hold: Some(hold),
            download: task.abort_handle(),
        }));
        self.scan.track(&held);
        let served = vec![false; row_groups.len()];
        self.batches.push(Batch {
            row_groups,
            spans: clusters.into_iter().flatten().collect(),
            task: Some(task),
            served,
            reserved: cost.reserved,
            held,
        });
    }

    /// The row groups the next batch takes, each with the spans the scan would
    /// read it in: `columns` of the planned row groups after the last one held
    /// (`row_group` if none), past [`READ_AHEAD_MIN_ROW_GROUPS`] only while
    /// they fit half the reader's cap by what the cache downloads for them.
    /// - Of a row group the scan reads in part, it takes only the pages the
    ///   scan will read, or stops there while those aren't known (see
    ///   [`Order::fetched_ranges`]).
    /// - It skips row groups whose columns are already local.
    /// - In a scan that may stop early (a `LIMIT`, a top-k; see
    ///   [`ScanReadAhead::set_may_stop_early`]), it holds no more row groups
    ///   unread than the scan has read in order (`read_count`), so the scan
    ///   wastes at most that. Skipped local ones don't count. A full scan
    ///   reads every row group, so its batches take as many as fit.
    fn walk_ahead(
        &mut self,
        row_group: usize,
        read_count: usize,
        columns: &[usize],
        blocks: Option<CacheBlocks>,
    ) -> Vec<(usize, Vec<Span>)> {
        if self.order.is_none() {
            return Vec::new();
        }
        // Row groups the filter rules out as it stands, the scan skips.
        let admitted: Option<Vec<bool>> = self.admitted_now().map(<[bool]>::to_vec);
        let Some(order) = &self.order else {
            return Vec::new();
        };
        let after = self
            .batches
            .iter()
            .flat_map(|b| b.row_groups.iter().map(|(rg, _)| *rg))
            .max()
            .map_or(row_group, |held| held.max(row_group));
        let location = self.location();
        let batch_cap = self.scan.batch_cap();
        let most_unread = if self.scan.may_stop_early() {
            read_count.saturating_sub(self.unread())
        } else {
            usize::MAX
        };
        let kept = |rg: &usize| admitted.as_ref().is_none_or(|admitted| admitted[*rg]);
        let mut row_groups: Vec<(usize, Vec<Span>)> = Vec::new();
        let mut planned = 0usize;
        for (walked, rg) in order.after(after).filter(kept).enumerate() {
            if row_groups.len() >= most_unread {
                break;
            }
            let Some(ranges) = order.fetched_ranges(&self.meta, rg, columns) else {
                break;
            };
            // In the spans the scan would read it in, so no more GETs than it
            // takes: a few selected pages can span more.
            let spans = self
                .read_through(&ranges)
                .unwrap_or_else(|| merged_spans(&ranges));
            // A few selected pages span little, but each miss downloads a
            // whole window.
            let bytes = cost_of(spans.iter(), blocks).reserved;
            if walked >= READ_AHEAD_MIN_ROW_GROUPS && planned + bytes > batch_cap {
                break;
            }
            planned += bytes;
            if !ranges.iter().all(|r| self.scan.store.is_local(location, r)) {
                row_groups.push((rg, spans));
            }
        }
        row_groups
    }

    /// The columns of `row_group` that `ranges` read, or `None` if a range is
    /// outside every column, or a column had less than
    /// [`MIN_SELECTED_READ_PERCENT`] of what the plan selects of it read.
    fn mostly_read_columns(&self, row_group: usize, ranges: &[Range<u64>]) -> Option<Vec<usize>> {
        let order = self.order.as_ref()?;
        let meta = self.meta.row_group(row_group);
        let mut read: BTreeMap<usize, u64> = BTreeMap::new();
        for range in ranges {
            *read.entry(column_of(meta, range)?).or_default() += range.end - range.start;
        }
        read.iter()
            .all(|(&c, &bytes)| {
                // A row group left to the scan is measured by the whole chunk.
                let selected: u64 = order
                    .fetched_ranges(&self.meta, row_group, from_ref(&c))
                    .unwrap_or_else(|| vec![chunk_range(meta, c)])
                    .iter()
                    .map(|r| r.end - r.start)
                    .sum();
                bytes * 100 >= selected * MIN_SELECTED_READ_PERCENT
            })
            .then(|| read.into_keys().collect())
    }

    /// What another read may be downloading near the batch while it downloads:
    /// - row groups another partition reads, every column the scan reads;
    /// - row groups this reader may still be reading (`reading`: the one just
    ///   entered, up to the batch), only the columns the batch doesn't hold.
    ///   Under a row filter the scan reads a row group's other columns after
    ///   its filter's, so it downloads those itself. Without one the batch
    ///   holds every column and this adds nothing.
    ///
    /// Only chunks not local yet count. Row groups before `reading` are read
    /// already (the scan reads in order and waits for each read), pruned ones
    /// are read by no one, and later ones only after the batch is done.
    fn others_near(
        &self,
        reading: Range<usize>,
        columns: &[usize],
        clusters: &[Vec<Span>],
        blocks: CacheBlocks,
    ) -> Vec<Range<u64>> {
        let (Some(order), Some(start), Some(end)) = (
            &self.order,
            clusters
                .first()
                .and_then(|c| c.first())
                .map(|s| s.bytes.start),
            clusters.last().and_then(|c| c.last()).map(|s| s.bytes.end),
        ) else {
            return Vec::new();
        };
        // Anything further away can't overlap the batch's downloads.
        let near = start.saturating_sub(blocks.min_get_bytes + blocks.block_bytes)
            ..end + blocks.min_get_bytes + blocks.block_bytes;
        order
            .spans
            .iter()
            .enumerate()
            .filter(|&(rg, span)| {
                (order.elsewhere[rg] || (reading.contains(&rg) && order.plan.should_scan(rg)))
                    && span.start < near.end
                    && near.start < span.end
            })
            .flat_map(|(rg, _)| {
                let mine = !order.elsewhere[rg];
                self.columns
                    .iter()
                    .filter(move |c| !(mine && columns.contains(c)))
                    .map(move |&c| chunk_range(self.meta.row_group(rg), c))
            })
            .filter(|chunk| {
                chunk.start < near.end
                    && near.start < chunk.end
                    && !self.scan.store.is_local(self.location(), chunk)
            })
            .collect()
    }
}

/// The Arrow schema of the file `meta` describes, parsed from its footer.
/// `None` if it doesn't parse; nothing can be pruned then. A superfile's
/// reader parses it once at open ([`SuperfileReader::schema`]), and a
/// caller that holds the reader takes it from there: a wide table's schema
/// costs more to parse than a small statement does to plan.
///
/// [`SuperfileReader::schema`]: crate::superfile::reader::SuperfileReader::schema
pub(crate) fn parsed_file_schema(meta: &ParquetMetaData) -> Option<SchemaRef> {
    let file_meta = meta.file_metadata();
    parquet_to_arrow_schema(file_meta.schema_descr(), file_meta.key_value_metadata())
        .ok()
        .map(Arc::new)
}

/// `file`, a file's own Arrow schema, coerced to read against `table` as
/// DataFusion's opener reads it (a column widened since the file was
/// written reads as the wider type).
///
/// A file's schema is fixed, so this is read once per file; the pruning of a
/// filter that tightens as the statement runs ([`pruning_for`]) is rebuilt
/// against it.
pub(crate) fn file_schema(table: &SchemaRef, file: &SchemaRef) -> SchemaRef {
    apply_file_schema_type_coercions(table, file).map_or_else(|| Arc::clone(file), Arc::new)
}

/// The row-group pruning of a scan filtered by `predicate`, written against
/// `table`, for a file whose coerced schema is `schema` ([`file_schema`]),
/// built the way DataFusion's opener builds it:
/// - the filter is mapped by `adapter` onto the file's own schema (a column
///   the file lacks becomes null, a renamed one its stored name), then
///   simplified;
/// - it's built per file, since files written under older schemas map the
///   filter differently.
///
/// `None` if the filter doesn't convert; nothing can be pruned then.
pub(crate) fn pruning_for(
    predicate: &Arc<dyn PhysicalExpr>,
    adapter: &Arc<dyn PhysicalExprAdapterFactory>,
    table: &SchemaRef,
    schema: &SchemaRef,
) -> Option<PruningPredicate> {
    let mapped = adapter
        .create(Arc::clone(table), Arc::clone(schema))
        .ok()?
        .rewrite(Arc::clone(predicate))
        .ok()?;
    let simplified = PhysicalExprSimplifier::new(schema).simplify(mapped).ok()?;
    PruningPredicateBuilder::new()
        .with_file_schema(Arc::clone(schema))
        .try_build(simplified)
        .ok()
}

/// The row-group pruning for a file whose own Arrow schema is `file`: its
/// coerced schema ([`file_schema`]) and the pruning of `predicate` against it
/// ([`pruning_for`]). `None` if the filter doesn't convert; nothing can be
/// pruned then.
pub(crate) fn file_pruning(
    predicate: &Arc<dyn PhysicalExpr>,
    adapter: &Arc<dyn PhysicalExprAdapterFactory>,
    table: &SchemaRef,
    file: &SchemaRef,
) -> Option<(PruningPredicate, SchemaRef)> {
    let schema = file_schema(table, file);
    let pruning = pruning_for(predicate, adapter, table, &schema)?;
    Some((pruning, schema))
}

/// `plan` with the row groups of the file `meta` describes, at `location`,
/// that their statistics show can't match `pruning` ([`file_pruning`])
/// skipped. DataFusion reports its own pruning counts; this repeat goes to
/// a throwaway set so they aren't counted twice.
pub(crate) fn statistics_pruned(
    plan: ParquetAccessPlan,
    meta: &ParquetMetaData,
    (predicate, file_schema): &(PruningPredicate, SchemaRef),
    location: &str,
) -> ParquetAccessPlan {
    let metrics = ParquetFileMetrics::new(0, location, &ExecutionPlanMetricsSet::new());
    let mut filter = RowGroupAccessPlanFilter::new(plan);
    filter.prune_by_statistics(
        file_schema,
        meta.file_metadata().schema_descr(),
        meta.row_groups(),
        predicate,
        &metrics,
    );
    filter.build()
}

/// The row groups `file` reads in this partition: the access plan, pruned by
/// the row-group statistics, the page index and the partition's byte range,
/// as DataFusion's opener prunes it after creating the reader.
fn planned_order(
    scan: &ScanReadAhead,
    file: &PartitionedFile,
    meta: &ParquetMetaData,
    pages_known: bool,
) -> Order {
    let groups = meta.row_groups();
    let plan = file
        .extension::<ParquetAccessPlan>()
        .cloned()
        .unwrap_or_else(|| ParquetAccessPlan::new_all(groups.len()));
    let file_meta = meta.file_metadata();
    let location = file.object_meta.location.as_ref();
    let pruning = parsed_file_schema(meta).and_then(|schema| scan.pruning(&schema));
    let mut plan = match &pruning {
        Some(pruning) => statistics_pruned(plan, meta, pruning, location),
        None => plan,
    };
    // DataFusion already reports its pruning counts; this repeat goes to a
    // throwaway set so they aren't counted twice.
    let metrics = ParquetFileMetrics::new(0, location, &ExecutionPlanMetricsSet::new());
    if let Some((predicate, file_schema)) = &pruning
        && meta
            .page_index()
            .is_some_and(|index| index.has_offset_indexes())
    {
        plan = PagePruningAccessPlanFilter::new(predicate.orig_expr(), Arc::clone(file_schema))
            .prune_plan_with_page_index(
                plan,
                file_schema,
                file_meta.schema_descr(),
                meta,
                &metrics,
            );
    }
    // Parquet skips a row group whose selection keeps no row, reading nothing.
    for rg in 0..groups.len() {
        let keeps_none = matches!(
            &plan.inner()[rg],
            RowGroupAccess::Selection(selection) if selection.row_count() == 0
        );
        if keeps_none {
            plan.skip(rg);
        }
    }
    // Prune for all partitions first, then narrow to this one's range, so we
    // also know which row groups the other partitions read.
    let everywhere: Vec<bool> = (0..groups.len()).map(|rg| plan.should_scan(rg)).collect();
    if let Some(range) = &file.range {
        // The scan's `ParquetSource` is built with default options, whose
        // opener assigns a row group to the range holding its start offset.
        let mut filter = RowGroupAccessPlanFilter::new(plan);
        filter.prune_by_range(groups, range, RowGroupRangeAssignment::StartOffset);
        plan = filter.build();
    }
    let elsewhere = everywhere
        .iter()
        .enumerate()
        .map(|(rg, &read)| read && !plan.should_scan(rg))
        .collect();
    Order {
        spans: groups.iter().map(row_group_span).collect(),
        plan,
        elsewhere,
        pages_known,
    }
}

/// One download of a scan's fetch: a span of the file, and whether it reads
/// through skipped pages (see [`read_through_spans`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Span {
    bytes: Range<u64>,
    read_through: bool,
}

impl Span {
    /// A span of the store's own merge, reading through no skipped pages.
    fn merged(bytes: Range<u64>) -> Self {
        Self {
            bytes,
            read_through: false,
        }
    }

    /// The span's length in bytes.
    fn len(&self) -> u64 {
        self.bytes.end - self.bytes.start
    }

    /// The bytes `at` of this span, out of its download `fetched`: copied if
    /// it reads through skipped pages, so they don't stay alive, else sliced.
    fn piece(&self, fetched: &Bytes, at: Range<u64>) -> Bytes {
        let at = (at.start - self.bytes.start) as usize..(at.end - self.bytes.start) as usize;
        if self.read_through {
            Bytes::copy_from_slice(&fetched[at])
        } else {
            fetched.slice(at)
        }
    }
}

/// The spans to download for `ranges`: the store's own merges (gaps up to 1
/// MiB, see [`merged_ranges`]), then neighbours joined across a gap of up to
/// [`PAGE_READ_THROUGH_BYTES`] of skipped pages, so the kept pages on both
/// sides come down in one GET. `None` when nothing is joined, so the store
/// fetches `ranges` as it always has.
///
/// ```text
///   kept pages of one chunk:  [p0]---- > 1 MiB, <= 2 MiB ----[p10]
///   the store alone:          GET p0                         GET p10
///   read through:             GET p0 ................................ p10
/// ```
///
/// Two neighbours join only when:
/// - `chunk_holding(gap)` is a column chunk that holds the gap and is not just
///   the gap, so the gap is skipped pages of a column the scan reads, never a
///   column it skips.
/// - `untouched(around)` holds for the gap and the byte on each side of it:
///   none of it is local or being downloaded by another read. The cache splits
///   a download at the blocks it holds and waits for the blocks another read
///   is fetching, so this is what makes the two GETs one. Blocks it holds
///   further inside either side split the download the same way joined or not.
///   A block another read starts on between this check and the download can
///   still split it: rare, and at worst one GET more than not joining.
///
/// Joins chain, so kept pages each a little apart come down as one span, up to
/// [`MAX_READ_THROUGH_SPAN_BYTES`]: past that, one stream would take longer than
/// the GETs it saves would have taken side by side.
fn read_through_spans(
    ranges: &[Range<u64>],
    chunk_holding: impl Fn(&Range<u64>) -> Option<Range<u64>>,
    untouched: impl Fn(&Range<u64>) -> bool,
) -> Option<Vec<Span>> {
    let merged = merged_ranges(ranges);
    let mut spans: Vec<Span> = Vec::with_capacity(merged.len());
    for next in merged {
        // `last` ends where the merged span before `next` ends, and merged
        // spans are sorted and more than 1 MiB apart.
        let joins = spans.last().is_some_and(|last| {
            let gap = last.bytes.end..next.start;
            let around = gap.start.saturating_sub(1)..gap.end + 1;
            gap.end - gap.start <= PAGE_READ_THROUGH_BYTES
                && next.end - last.bytes.start <= MAX_READ_THROUGH_SPAN_BYTES
                && chunk_holding(&gap).is_some_and(|chunk| chunk != gap)
                && untouched(&around)
        });
        match spans.last_mut() {
            Some(last) if joins => {
                last.bytes.end = next.end;
                last.read_through = true;
            }
            _ => spans.push(Span::merged(next)),
        }
    }
    spans.iter().any(|span| span.read_through).then_some(spans)
}

/// `ranges` in the spans the store merges them into (see [`merged_ranges`]),
/// reading through no skipped pages.
fn merged_spans(ranges: &[Range<u64>]) -> Vec<Span> {
    merged_ranges(ranges)
        .into_iter()
        .map(Span::merged)
        .collect()
}

/// The column chunk of `meta` that holds all of `range`, if one does.
fn chunk_holding(meta: &ParquetMetaData, range: &Range<u64>) -> Option<Range<u64>> {
    let row_group = meta.row_group(row_group_holding(meta, range.start)?);
    column_of(row_group, range).map(|column| chunk_range(row_group, column))
}

/// The row group whose bytes hold `offset`, or `None` outside every row group
/// (the footer, page indexes, bloom filters).
fn row_group_holding(meta: &ParquetMetaData, offset: u64) -> Option<usize> {
    let groups = meta.row_groups();
    let i = groups.partition_point(|rg| row_group_span(rg).end <= offset);
    groups
        .get(i)
        .filter(|rg| row_group_span(rg).contains(&offset))
        .map(|_| i)
}

/// Each of `ranges`, out of the downloaded `spans` (see [`Span::piece`]):
/// `fetched[i]` holds `spans[i]`, and the spans are sorted and apart. `Err`
/// holds a range no span served in full, which only a short download leaves.
fn cut(ranges: &[Range<u64>], spans: &[Span], fetched: &[Bytes]) -> Result<Vec<Bytes>, Range<u64>> {
    ranges
        .iter()
        .map(|range| {
            let i = spans.partition_point(|span| span.bytes.end < range.end);
            let (span, bytes) = spans.get(i).zip(fetched.get(i)).ok_or(range.clone())?;
            let served = span.bytes.start <= range.start
                && bytes.len() as u64 == span.bytes.end - span.bytes.start;
            if !served {
                return Err(range.clone());
            }
            Ok(span.piece(bytes, range.clone()))
        })
        .collect()
}

/// The column whose chunk in `row_group` holds all of `range`, if one does.
fn column_of(row_group: &RowGroupMetaData, range: &Range<u64>) -> Option<usize> {
    (0..row_group.num_columns()).find(|&c| {
        let chunk = chunk_range(row_group, c);
        chunk.start <= range.start && range.end <= chunk.end
    })
}

/// A column chunk's bytes: its dictionary page, if any, through its last data page.
fn chunk_range(row_group: &RowGroupMetaData, column: usize) -> Range<u64> {
    let (start, len) = row_group.column(column).byte_range();
    start..start + len
}

/// A row group's bytes, from its first column chunk to the end of its last.
fn row_group_span(row_group: &RowGroupMetaData) -> Range<u64> {
    (0..row_group.num_columns())
        .map(|c| chunk_range(row_group, c))
        .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
        .unwrap_or(0..0)
}

/// Test superfiles, shared with the provider's tests: an in-memory source that
/// records what it serves, files of a chosen shape, and a block-cached view.
#[cfg(test)]
pub(crate) mod fixture {
    use std::{
        ops::Range,
        path::Path,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
        },
        time::Duration,
    };

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use async_trait::async_trait;
    use bytes::Bytes;
    use parquet::{
        arrow::ArrowWriter,
        file::{
            metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader},
            properties::WriterProperties,
        },
        schema::types::ColumnPath,
    };
    use tokio::time::sleep;

    use crate::{
        storage::LocalFsStorageProvider,
        superfile::{
            CacheRoom,
            lazy_source::{LazyByteSource, LazyByteSourceError},
        },
        supertable::{
            manifest::SuperfileUri,
            reader_cache::{
                ColdFetchMode, DiskCacheConfig, DiskCacheStore, LruPolicy,
                block_source::BlockCachedSource,
            },
        },
    };

    /// Rows per row group in the small file.
    pub(crate) const ROWS_PER_GROUP: usize = 1_000;
    /// Row groups in every file.
    pub(crate) const GROUPS: usize = 8;

    /// A superfile on object storage. `range` records every read, unless
    /// `resident` makes them local.
    /// - `fail_at` fails the first read starting at that offset.
    /// - `latency` makes each read take that long, like a GET, so reads in
    ///   flight together really overlap.
    pub(crate) struct Superfile {
        pub(crate) bytes: Bytes,
        resident: bool,
        latency: Option<Duration>,
        pub(crate) fail_at: Mutex<Option<u64>>,
        /// Returns the first read starting at this offset one byte short.
        pub(crate) short_at: Mutex<Option<u64>>,
        /// Whether it reports room in the cache for downloads ahead.
        pub(crate) has_room: AtomicBool,
        reads: Mutex<Vec<Range<u64>>>,
        /// Reads noted without a download, see [`LazyByteSource::note_read`].
        noted: Mutex<Vec<Range<u64>>>,
    }

    #[async_trait]
    impl LazyByteSource for Superfile {
        fn size(&self) -> u64 {
            self.bytes.len() as u64
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            {
                let mut fail_at = self.fail_at.lock().expect("fail_at");
                if *fail_at == Some(start) {
                    *fail_at = None;
                    return Err(LazyByteSourceError::OutOfBounds {
                        start,
                        len,
                        size: 0,
                    });
                }
            }
            self.reads.lock().expect("reads").push(start..start + len);
            if let Some(latency) = self.latency {
                sleep(latency).await;
            }
            let short = self
                .short_at
                .lock()
                .expect("short_at")
                .take_if(|at| *at == start);
            let end = start + len - u64::from(short.is_some());
            Ok(self.bytes.slice(start as usize..end as usize))
        }

        fn try_get_range_sync(&self, start: u64, len: u64) -> Option<Bytes> {
            self.resident
                .then(|| self.bytes.slice(start as usize..(start + len) as usize))
        }

        fn cache_room_ahead(&self, _bytes: u64) -> Option<CacheRoom> {
            self.has_room
                .load(Ordering::Relaxed)
                .then(|| Box::new(()) as CacheRoom)
        }

        fn note_read(&self, start: u64, len: u64) {
            self.noted.lock().expect("noted").push(start..start + len);
        }
    }

    impl Superfile {
        pub(crate) fn new(bytes: Bytes, resident: bool) -> Arc<Self> {
            Arc::new(Self {
                bytes,
                resident,
                latency: None,
                fail_at: Mutex::new(None),
                short_at: Mutex::new(None),
                has_room: AtomicBool::new(true),
                reads: Mutex::new(Vec::new()),
                noted: Mutex::new(Vec::new()),
            })
        }

        /// A cold superfile whose every read takes `latency`.
        pub(crate) fn with_latency(bytes: Bytes, latency: Duration) -> Arc<Self> {
            Arc::new(Self {
                bytes,
                resident: false,
                latency: Some(latency),
                fail_at: Mutex::new(None),
                short_at: Mutex::new(None),
                has_room: AtomicBool::new(true),
                reads: Mutex::new(Vec::new()),
                noted: Mutex::new(Vec::new()),
            })
        }

        pub(crate) fn reads(&self) -> Vec<Range<u64>> {
            self.reads.lock().expect("reads").clone()
        }

        /// Bytes served so far, overlapping reads counted each time.
        pub(crate) fn fetched_bytes(&self) -> u64 {
            self.reads().iter().map(|r| r.end - r.start).sum()
        }

        pub(crate) fn noted(&self) -> Vec<Range<u64>> {
            self.noted.lock().expect("noted").clone()
        }

        pub(crate) fn clear(&self) {
            self.reads.lock().expect("reads").clear();
        }

        pub(crate) fn slices(&self, ranges: &[Range<u64>]) -> Vec<Bytes> {
            ranges
                .iter()
                .map(|r| self.bytes.slice(r.start as usize..r.end as usize))
                .collect()
        }
    }

    /// The test table: `a` counts up from 0 (so min/max and page pruning on
    /// it work), `b` is text, `c` is `a` times 7 in the small file and
    /// scrambled in the wide one.
    pub(crate) fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Int64, false),
        ]))
    }

    /// A small file: [`GROUPS`] row groups of [`ROWS_PER_GROUP`] rows, one page
    /// per column. Its footer includes the page index, like the provider's.
    pub(crate) fn small_file() -> (Bytes, Arc<ParquetMetaData>) {
        write(ROWS_PER_GROUP, None, false)
    }

    /// A wide file: [`GROUPS`] row groups of `rows_per_group` rows, big enough
    /// to cross the cache's blocks, `b` and `c` scrambled so they don't
    /// compress away, and pages of `page_rows` rows.
    pub(crate) fn wide_file(
        rows_per_group: usize,
        page_rows: usize,
    ) -> (Bytes, Arc<ParquetMetaData>) {
        write(rows_per_group, Some(page_rows), true)
    }

    fn write(
        rows_per_group: usize,
        page_rows: Option<usize>,
        wide: bool,
    ) -> (Bytes, Arc<ParquetMetaData>) {
        write_groups(rows_per_group, page_rows, wide, GROUPS)
    }

    /// A small file of `groups` row groups, for a test that reads past
    /// [`GROUPS`] of them.
    pub(crate) fn long_file(groups: usize) -> (Bytes, Arc<ParquetMetaData>) {
        write_groups(ROWS_PER_GROUP, None, false, groups)
    }

    pub(super) fn write_groups(
        rows_per_group: usize,
        page_rows: Option<usize>,
        wide: bool,
        groups: usize,
    ) -> (Bytes, Arc<ParquetMetaData>) {
        let mut props =
            WriterProperties::builder().set_max_row_group_row_count(Some(rows_per_group));
        if let Some(rows) = page_rows {
            props = props
                .set_data_page_row_count_limit(rows)
                .set_write_batch_size(rows);
        }
        if wide {
            // No dictionary for the scrambled text, so the page index can
            // narrow `b` too.
            props = props.set_column_dictionary_enabled(ColumnPath::from("b"), false);
        }
        let n = (rows_per_group * groups) as i64;
        let scramble = |i: i64| {
            // splitmix64: cheap, deterministic, incompressible.
            let mut z = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let batch = RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n)),
                Arc::new(StringArray::from_iter_values((0..n).map(|i| {
                    if wide {
                        // 64 characters, so `b` is wider than object_store's
                        // 1 MiB merge gap and a scan of `a` and `c` skips it.
                        format!(
                            "{:016x}{:016x}{:016x}{:016x}",
                            scramble(i),
                            scramble(-i),
                            scramble(i ^ 0x5555),
                            scramble(i ^ 0x2AAA)
                        )
                    } else {
                        format!("row {i}")
                    }
                }))),
                Arc::new(Int64Array::from_iter_values(
                    (0..n).map(|i| if wide { scramble(i) as i64 } else { i * 7 }),
                )),
            ],
        )
        .expect("batch");
        let mut buf = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut buf, schema(), Some(props.build())).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let bytes = Bytes::from(buf);
        let meta = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&bytes)
            .expect("metadata");
        (bytes, Arc::new(meta))
    }

    /// `inner` behind the disk cache, read cold: missing blocks are downloaded
    /// and kept. The store must outlive the source.
    pub(crate) fn block_cached(
        inner: &Arc<Superfile>,
        dir: &Path,
    ) -> (Arc<DiskCacheStore>, Arc<dyn LazyByteSource>) {
        let storage =
            Arc::new(LocalFsStorageProvider::new(dir.join("storage")).expect("local storage"));
        let config = DiskCacheConfig {
            cache_root: dir.join("cache"),
            disk_budget_bytes: u64::MAX,
            cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
            eviction: Box::new(LruPolicy::new()),
            ..DiskCacheConfig::default()
        };
        let store = DiskCacheStore::new_unpinned(storage, config).expect("disk cache");
        let uri = SuperfileUri::new_v4();
        let source = BlockCachedSource::new(
            Arc::clone(inner) as Arc<dyn LazyByteSource>,
            Arc::downgrade(&store),
            uri,
            dir.join("sf.blocks"),
        );
        store.install_block_entry_for_test(uri, Arc::clone(&source));
        (store, source as Arc<dyn LazyByteSource>)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        ops::Range,
        slice::from_ref,
        sync::{Arc, Mutex, atomic::Ordering},
        time::Duration,
    };

    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use bytes::Bytes;
    use datafusion::{
        common::DFSchema,
        datasource::{
            listing::{FileRange, PartitionedFile},
            physical_plan::parquet::ParquetAccessPlan,
        },
        execution::context::ExecutionProps,
        logical_expr::{
            Expr, col, lit, physical_planning_context::PhysicalPlanningContext, utils::conjunction,
        },
        object_store::path::Path as ObjPath,
        physical_expr::{
            PhysicalExpr, create_physical_expr,
            expressions::{Column, DynamicFilterPhysicalExpr},
        },
    };
    use object_store::OBJECT_STORE_COALESCE_DEFAULT;
    use parquet::{
        arrow::{
            arrow_reader::{RowSelection, RowSelector},
            async_reader::AsyncFileReader,
        },
        file::{metadata::ParquetMetaData, page_index::offset_index::PageLocation},
    };
    use tempfile::{TempDir, tempdir};
    use tokio::{spawn, task::yield_now, time::timeout};

    use crate::{
        memory::{ConnectionMemoryBudget, Reclaim},
        runtime_metrics::op_stats::with_op_stats,
        superfile::{CacheBlocks, lazy_source::LazyByteSource},
        supertable::{
            query::{
                df_object_store::SuperfileObjectStore,
                read_ahead::{
                    Batch, ENTERED_ORDER_ROW_GROUPS, Held, MAX_READ_THROUGH_SPAN_BYTES, Order,
                    PAGE_READ_THROUGH_BYTES, READ_AHEAD_BATCHES_IN_FLIGHT,
                    READ_AHEAD_MIN_ROW_GROUPS, ReadAhead, ScanReadAhead, Span, chunk_range, cut,
                    download_bytes, fetch_spans,
                    fixture::{
                        GROUPS, ROWS_PER_GROUP, Superfile, block_cached, long_file, schema,
                        small_file, wide_file, write_groups,
                    },
                    leave_shared_ends, lock, merged_spans, read_through_spans, row_group_span,
                },
            },
            reader_cache::DiskCacheStore,
        },
    };

    /// Columns `a` and `c`: the scan reads both, leaving `b` unread between them.
    const PROJECTED: [usize; 2] = [0, 2];
    /// Row groups in the file the batch-growth test reads through.
    const LONG_GROUPS: usize = 40;
    /// The cache block size the span tests assume.
    const BLOCK: u64 = 64 * 1024;
    /// The fewest bytes one of the cache's downloads covers, in those tests.
    const MIN_GET: u64 = 512 * 1024;
    /// The cache the span tests assume.
    const BLOCKS: CacheBlocks = CacheBlocks {
        block_bytes: BLOCK,
        min_get_bytes: MIN_GET,
        group_bytes: MIN_GET,
        grouped: (0, 0),
    };
    /// The short-spans test: spans of two cache blocks, seven blocks apart, so
    /// each one's grown download reaches into the next.
    const SHORT_SPANS: u64 = 3;
    const SHORT_SPAN_BLOCKS: u64 = 2;
    const SHORT_SPAN_GAP_BLOCKS: u64 = 7;
    const SHORT_SPANS_FILE_BYTES: usize = 32 * BLOCK as usize;
    /// How long a download takes in the tests that need one still running:
    /// the reader and batch given back mid-download (through [`setup_slow`]),
    /// and the short-spans test, where a span must plan its download while the
    /// one before is still downloading.
    const SLOW_DOWNLOAD: Duration = Duration::from_millis(200);
    /// How long a test waits for downloads ahead from an in-memory source.
    const SETTLE_DEADLINE: Duration = Duration::from_secs(10);
    /// A page's bytes in the read-through tests.
    const PAGE: u64 = 64 * 1024;

    /// The superfile, a store serving it, its path and its footer.
    fn setup(
        resident: bool,
    ) -> (
        Arc<Superfile>,
        Arc<SuperfileObjectStore>,
        ObjPath,
        Arc<ParquetMetaData>,
    ) {
        let (bytes, meta) = small_file();
        let superfile = Superfile::new(bytes, resident);
        let path = ObjPath::from("t/sf.parquet");
        let mut sources: HashMap<ObjPath, Arc<dyn LazyByteSource>> = HashMap::new();
        sources.insert(
            path.clone(),
            Arc::clone(&superfile) as Arc<dyn LazyByteSource>,
        );
        let (store, _) = with_op_stats(|| SuperfileObjectStore::from_sources(sources));
        (superfile, Arc::new(store), path, meta)
    }

    /// [`setup`] over a superfile whose every download takes
    /// [`SLOW_DOWNLOAD`], so a test can act while a batch downloads.
    fn setup_slow() -> (
        Arc<Superfile>,
        Arc<SuperfileObjectStore>,
        ObjPath,
        Arc<ParquetMetaData>,
    ) {
        let (bytes, meta) = small_file();
        let superfile = Superfile::with_latency(bytes, SLOW_DOWNLOAD);
        let path = ObjPath::from("t/sf.parquet");
        let store = store_over(&path, Arc::clone(&superfile) as Arc<dyn LazyByteSource>);
        (superfile, store, path, meta)
    }

    /// A store serving `source` at `path`.
    fn store_over(path: &ObjPath, source: Arc<dyn LazyByteSource>) -> Arc<SuperfileObjectStore> {
        let sources = HashMap::from([(path.clone(), source)]);
        Arc::new(SuperfileObjectStore::from_sources(sources))
    }

    /// A cold file behind the disk cache, and a store serving it.
    struct Cached {
        superfile: Arc<Superfile>,
        source: Arc<dyn LazyByteSource>,
        path: ObjPath,
        store: Arc<SuperfileObjectStore>,
        /// Kept for the test's life, the cache before its directory.
        _cache: Arc<DiskCacheStore>,
        _dir: TempDir,
    }

    /// `bytes` as a cold file behind the disk cache.
    fn cached_store(bytes: Bytes) -> Cached {
        let superfile = Superfile::new(bytes, false);
        let dir = tempdir().expect("tempdir");
        let (cache, source) = block_cached(&superfile, dir.path());
        let path = ObjPath::from("t/sf.parquet");
        let store = store_over(&path, Arc::clone(&source));
        Cached {
            superfile,
            source,
            path,
            store,
            _cache: cache,
            _dir: dir,
        }
    }

    /// A dynamic filter on `a`, like a top-k's or a join's, that admits every
    /// row until it is updated.
    fn filter_on_a() -> Arc<DynamicFilterPhysicalExpr> {
        let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        Arc::new(DynamicFilterPhysicalExpr::new(
            vec![a],
            predicate(&lit(true), schema()),
        ))
    }

    /// The bytes of the page at `location`.
    fn page_range(location: &PageLocation) -> Range<u64> {
        let start = location.offset as u64;
        start..start + location.compressed_page_size as u64
    }

    /// A scan of the test table with `filters`, handed over the way the meter
    /// hands them over when the scan runs.
    fn scan(
        store: &Arc<SuperfileObjectStore>,
        budget: &Arc<ConnectionMemoryBudget>,
        filters: &[Expr],
    ) -> Arc<ScanReadAhead> {
        scan_over(store, budget, filters, schema())
    }

    /// A scan of a table with `table`'s schema and `filters`.
    fn scan_over(
        store: &Arc<SuperfileObjectStore>,
        budget: &Arc<ConnectionMemoryBudget>,
        filters: &[Expr],
        table: SchemaRef,
    ) -> Arc<ScanReadAhead> {
        // The test file's row groups are small, so the default cap would
        // take them all; these tests pin batches of two.
        let scan = Arc::new(
            ScanReadAhead::new(Arc::clone(store), Arc::clone(budget), Arc::clone(&table))
                .with_reader_cap(two_row_groups_cap()),
        );
        if let Some(filter) = conjunction(filters.iter().cloned()) {
            scan.set_predicate(predicate(&filter, table), None, false);
        }
        scan
    }

    /// `filter` planned over `table`.
    fn predicate(filter: &Expr, table: SchemaRef) -> Arc<dyn PhysicalExpr> {
        let schema = DFSchema::try_from(table).expect("schema");
        create_physical_expr(
            filter,
            &schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )
        .expect("predicate")
    }

    /// The file as DataFusion hands it to the reader, with the provider's
    /// access `plan` and the partition's byte `range`.
    fn partitioned(
        path: &ObjPath,
        meta: &ParquetMetaData,
        plan: Option<ParquetAccessPlan>,
        range: Option<FileRange>,
    ) -> PartitionedFile {
        let size = meta
            .row_groups()
            .iter()
            .map(|rg| rg.compressed_size() as u64)
            .sum();
        let mut file = PartitionedFile::new(path.to_string(), size);
        if let Some(plan) = plan {
            file = file.with_extension(plan);
        }
        file.range = range;
        file
    }

    /// A reader over `scan` with no plan and no range.
    fn reader_of(
        scan: &Arc<ScanReadAhead>,
        path: &ObjPath,
        meta: &Arc<ParquetMetaData>,
    ) -> ReadAhead {
        scan.reader(0, partitioned(path, meta, None, None), Arc::clone(meta))
    }

    /// A reader over a plain scan: no LIMIT, no pruning, no plan, no range.
    fn plain_reader(
        store: &Arc<SuperfileObjectStore>,
        budget: &Arc<ConnectionMemoryBudget>,
        path: &ObjPath,
        meta: &Arc<ParquetMetaData>,
    ) -> ReadAhead {
        reader_of(&scan(store, budget, &[]), path, meta)
    }

    /// A reader cap under which a batch takes two of the test file's row
    /// groups but not three, with room for two such batches: a batch gets
    /// half the cap, one byte short of what three row groups take. The
    /// file's row groups are alike in size, so any two fit and no three do.
    fn two_row_groups_cap() -> usize {
        let (_, meta) = small_file();
        two_row_groups_cap_for(&meta)
    }

    /// [`two_row_groups_cap`] for a file other than the small one.
    fn two_row_groups_cap_for(meta: &ParquetMetaData) -> usize {
        (span_bytes(meta, &[0, 1, 2]) - 1) * READ_AHEAD_BATCHES_IN_FLIGHT
    }

    /// The projected columns' whole chunks in row group `rg`.
    fn chunks(meta: &ParquetMetaData, rg: usize) -> Vec<Range<u64>> {
        PROJECTED
            .iter()
            .map(|&c| chunk_range(meta.row_group(rg), c))
            .collect()
    }

    /// The bytes a batch of row groups `rgs` spans, each read whole.
    fn span_bytes(meta: &ParquetMetaData, rgs: &[usize]) -> usize {
        let row_groups: Vec<(usize, Vec<Span>)> = rgs
            .iter()
            .map(|&rg| (rg, merged_spans(&chunks(meta, rg))))
            .collect();
        // The test sources cache nothing, so spans are never ordered.
        fetch_spans(&row_groups, None)
            .iter()
            .flatten()
            .map(|span| span.len() as usize)
            .sum()
    }

    /// Whether any recorded read touches row group `rg`'s bytes.
    fn touched(reads: &[Range<u64>], meta: &ParquetMetaData, rg: usize) -> bool {
        let span = row_group_span(meta.row_group(rg));
        reads
            .iter()
            .any(|r| r.start < span.end && span.start < r.end)
    }

    /// Wait until every fetch `reader` holds has finished, so what they read
    /// is recorded before a test looks.
    async fn settle(reader: &ReadAhead) {
        timeout(SETTLE_DEADLINE, async {
            while reader
                .batches
                .iter()
                .any(|b| b.task.as_ref().is_some_and(|task| !task.is_finished()))
            {
                yield_now().await;
            }
        })
        .await
        .expect("fetches ahead finish");
    }

    /// Read the projected chunks of each row group in `rgs`, in turn.
    async fn read_row_groups(reader: &mut ReadAhead, meta: &ParquetMetaData, rgs: &[usize]) {
        for &rg in rgs {
            reader
                .get_byte_ranges(chunks(meta, rg))
                .await
                .expect("read");
        }
    }

    #[tokio::test]
    async fn an_in_order_scan_fetches_the_next_two_row_groups_and_serves_them() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(touched(&reads, &meta, 2) && touched(&reads, &meta, 3));
        assert!(!touched(&reads, &meta, 4), "one batch of two, not more");

        superfile.clear();
        let got = reader
            .get_byte_ranges(chunks(&meta, 2))
            .await
            .expect("rg 2");
        assert_eq!(got, superfile.slices(&chunks(&meta, 2)));
        settle(&reader).await;
        assert!(!touched(&superfile.reads(), &meta, 2), "served from memory");
        assert_eq!(
            superfile.noted(),
            chunks(&meta, 2),
            "and the cache is told, so it still knows where the scan is"
        );
    }

    /// A full scan takes every row group that fits the cap in its first
    /// batch: on a file of small row groups that is all of them, one round
    /// trip instead of one per pair. Only a scan a `LIMIT` or top-k can stop
    /// early holds to what it has read.
    #[tokio::test]
    async fn a_full_scan_takes_as_many_row_groups_as_fit_the_cap() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let scan = Arc::new(ScanReadAhead::new(
            Arc::clone(&store),
            Arc::clone(&budget),
            schema(),
        ));
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        for rg in 2..GROUPS {
            assert!(touched(&reads, &meta, rg), "row group {rg} fetched ahead");
        }
    }

    #[tokio::test]
    async fn batches_grow_with_what_the_scan_reads_and_never_pass_it() {
        // A scan a `LIMIT` or top-k can stop early reads a file of many small
        // row groups in order, one at a time, with the shipped cap.
        //  - after each read, the reader holds no more row groups unread than
        //    it has read;
        //  - batches grow: the biggest takes more than twice the first's two;
        //  - every row group after the first two comes from a batch, not the
        //    store.
        // This test pins both sides: a scan that stops has fetched ahead no
        // more than it read, and one that keeps reading gets big batches.
        let (bytes, meta) = long_file(LONG_GROUPS);
        let superfile = Superfile::new(bytes, false);
        let path = ObjPath::from("t/sf.parquet");
        let store = store_over(&path, Arc::clone(&superfile) as Arc<dyn LazyByteSource>);
        let budget = ConnectionMemoryBudget::measured();
        let scan = Arc::new(ScanReadAhead::new(
            Arc::clone(&store),
            Arc::clone(&budget),
            schema(),
        ));
        scan.set_may_stop_early();
        let mut reader = reader_of(&scan, &path, &meta);
        let mut biggest = 0;
        let mut from_store = Vec::new();
        for rg in 0..LONG_GROUPS {
            if rg >= READ_AHEAD_MIN_ROW_GROUPS {
                superfile.clear();
            }
            read_row_groups(&mut reader, &meta, &[rg]).await;
            settle(&reader).await;
            if rg >= READ_AHEAD_MIN_ROW_GROUPS && touched(&superfile.reads(), &meta, rg) {
                from_store.push(rg);
            }
            let unread = reader.unread();
            assert!(
                unread <= rg + 1,
                "after row group {rg}: {unread} held unread"
            );
            biggest = reader
                .batches
                .iter()
                .map(|b| b.row_groups.len())
                .fold(biggest, usize::max);
        }
        assert!(
            biggest > 2 * READ_AHEAD_MIN_ROW_GROUPS,
            "batches grew, the biggest took {biggest} row groups"
        );
        assert!(from_store.is_empty(), "read from the store: {from_store:?}");
    }

    /// A row group over half the reader's cap, but under the cap, is read
    /// ahead on its own: the next one does not fit beside it.
    #[tokio::test]
    async fn a_row_group_over_half_the_cap_is_read_ahead_alone() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        // Two row groups do not fit the cap, one does, and a batch's share
        // (half the cap) is one byte short of one row group.
        let cap = span_bytes(&meta, &[2]) * READ_AHEAD_BATCHES_IN_FLIGHT - 1;
        let scan = Arc::new(
            ScanReadAhead::new(Arc::clone(&store), Arc::clone(&budget), schema())
                .with_reader_cap(cap),
        );
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(touched(&reads, &meta, 2), "row group 2 fetched ahead alone");
        assert!(
            !touched(&reads, &meta, 3),
            "row group 3 does not fit beside it"
        );
        let batch = reader.batches.first().expect("a batch");
        assert_eq!(batch.row_groups.len(), 1);
    }

    #[tokio::test]
    async fn under_a_row_filter_a_batch_keeps_clear_of_what_the_scan_reads_next() {
        // A row filter on `a`: the scan reads each row group's `a`, then its
        // `c`. A batch holds `a` alone, and one row group's `a` fills it. The
        // statistics prune row group 2, so the batch for 3 is far from 1's `c`
        // and keeps all of 3's `a`, and the scan's read of 3's `a` comes all
        // from it. That read starts the batch for 4 while
        // the scan has yet to download 3's `c` itself, so the new batch must
        // start past where that download can reach, or both download the
        // blocks between them.
        let (bytes, meta) = wide_file(WIDE_ROWS, WIDE_ROWS);
        let Cached {
            source,
            path,
            store,
            ..
        } = &cached_store(bytes);
        let column = |rg: usize, c: usize| chunk_range(meta.row_group(rg), c);
        let a_len = (column(3, 0).end - column(3, 0).start) as usize;
        let scan = Arc::new(
            ScanReadAhead::new(
                Arc::clone(store),
                ConnectionMemoryBudget::measured(),
                schema(),
            )
            .with_reader_cap(a_len * READ_AHEAD_BATCHES_IN_FLIGHT - 1),
        );
        let pruned = (2 * WIDE_ROWS) as i64..(3 * WIDE_ROWS) as i64;
        let filter = col("a")
            .lt(lit(pruned.start))
            .or(col("a").gt_eq(lit(pruned.end)));
        scan.set_predicate(predicate(&filter, schema()), None, false);
        let mut reader = reader_of(&scan, path, &meta);
        for rg in [0, 1, 3] {
            reader
                .get_byte_ranges(vec![column(rg, 0)])
                .await
                .expect("a");
            if rg < 3 {
                reader
                    .get_byte_ranges(vec![column(rg, 2)])
                    .await
                    .expect("c");
            }
        }
        let c3 = column(3, 2);
        assert!(
            !source.is_local(c3.start, c3.end - c3.start),
            "the scan has yet to download row group 3's c"
        );
        let reach = source.cache_blocks().expect("a block cache").reach(&c3).end;
        for batch in &reader.batches {
            for span in &batch.spans {
                assert!(
                    span.bytes.start >= reach,
                    "a batch span at {span:?} is within reach of row group 3's c ({c3:?}, \
                     reaching {reach})"
                );
            }
        }
    }

    #[tokio::test]
    async fn the_next_batch_starts_only_once_the_last_one_is_read_from() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        assert!(!touched(&superfile.reads(), &meta, 4));
        read_row_groups(&mut reader, &meta, &[2]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(touched(&reads, &meta, 4) && touched(&reads, &meta, 5));
        assert!(!touched(&reads, &meta, 6));
    }

    /// Row groups with the given `(start, end)` chunks, for [`fetch_spans`].
    fn with_chunks(rgs: &[&[(u64, u64)]]) -> Vec<(usize, Vec<Span>)> {
        rgs.iter()
            .enumerate()
            .map(|(rg, chunks)| {
                let spans = chunks.iter().map(|&(s, e)| Span::merged(s..e));
                (rg, spans.collect())
            })
            .collect()
    }

    /// `clusters` of spans that read through nothing.
    fn unmarked(clusters: Vec<Vec<Range<u64>>>) -> Vec<Vec<Span>> {
        clusters
            .into_iter()
            .map(|cluster| cluster.into_iter().map(Span::merged).collect())
            .collect()
    }

    /// The spans of each cluster as `(start, end)`.
    fn bounds(clusters: &[Vec<Span>]) -> Vec<Vec<(u64, u64)>> {
        clusters
            .iter()
            .map(|cluster| {
                let bounds = cluster.iter().map(|s| (s.bytes.start, s.bytes.end));
                bounds.collect()
            })
            .collect()
    }

    /// The spans of each cluster [`fetch_spans`] makes behind [`BLOCKS`].
    fn clusters_of(row_groups: &[(usize, Vec<Span>)]) -> Vec<Vec<(u64, u64)>> {
        bounds(&fetch_spans(row_groups, Some(BLOCKS)))
    }

    #[test]
    fn a_batch_fetches_what_each_row_group_would_alone_and_joins_what_touches() {
        // Two row groups whose chunks touch at the boundary: one span.
        let touching = with_chunks(&[&[(0, 10), (10, 20)], &[(20, 30)]]);
        assert_eq!(clusters_of(&touching), vec![vec![(0, 30)]]);
        // The second span is inside the first one's 512 KiB window:
        //  - one cluster, downloaded in turn, so shared bytes come down once;
        //  - the gap between them isn't asked for.
        let close = with_chunks(&[&[(0, 10)], &[(MIN_GET - 10, MIN_GET)]]);
        assert_eq!(
            clusters_of(&close),
            vec![vec![(0, 10), (MIN_GET - 10, MIN_GET)]]
        );
        // Just past it, but the second span's window may reach back into it:
        // still one cluster.
        let behind = with_chunks(&[&[(0, 10)], &[(MIN_GET, MIN_GET + 10)]]);
        assert_eq!(clusters_of(&behind).len(), 1);
        // Out of reach of both windows: two clusters, downloaded in parallel.
        let far = 2 * MIN_GET - BLOCK;
        let apart = with_chunks(&[&[(0, 10)], &[(far, far + 10)]]);
        assert_eq!(
            clusters_of(&apart),
            vec![vec![(0, 10)], vec![(far, far + 10)]]
        );
        // A long span downloads just its own blocks, so the next span is
        // separate once it starts past the block the first one ends in.
        let long = with_chunks(&[&[(0, 2 * MIN_GET)], &[(2 * MIN_GET + BLOCK, 3 * MIN_GET)]]);
        assert_eq!(clusters_of(&long).len(), 2);
        let shared = with_chunks(&[&[(0, 2 * MIN_GET - 10)], &[(2 * MIN_GET - 5, 3 * MIN_GET)]]);
        assert_eq!(clusters_of(&shared).len(), 1);
        // Spans that touch read through skipped pages if either did.
        let mut marked = with_chunks(&[&[(0, 10)], &[(10, 20)]]);
        marked[1].1[0].read_through = true;
        assert_eq!(
            fetch_spans(&marked, None),
            vec![vec![Span {
                bytes: 0..20,
                read_through: true
            }]]
        );
    }

    #[test]
    fn a_batch_reserves_what_the_cache_downloads_for_it() {
        //  - a short span downloads a whole 512 KiB window;
        //  - two overlapping downloads count the overlap once;
        //  - a long span downloads just its blocks.
        let downloads = |ranges: &[Range<u64>]| {
            let spans: Vec<Span> = ranges.iter().cloned().map(Span::merged).collect();
            download_bytes(spans.iter(), BLOCKS)
        };
        assert_eq!(downloads(from_ref(&(10..20))), MIN_GET);
        let overlapping = [10..20, BLOCK + 10..BLOCK + 20];
        assert_eq!(downloads(&overlapping), MIN_GET + BLOCK);
        assert_eq!(
            downloads(from_ref(&(BLOCK + 10..3 * MIN_GET))),
            3 * MIN_GET - BLOCK
        );
        // A short span away from the file's start can reach either way, but
        // still downloads one window.
        assert_eq!(downloads(from_ref(&(MIN_GET + 10..MIN_GET + 20))), MIN_GET);
    }

    #[test]
    fn a_batch_without_a_cache_fetches_every_span_in_parallel() {
        let close = with_chunks(&[&[(0, 10)], &[(100, 110)]]);
        assert_eq!(fetch_spans(&close, None).len(), 2);
    }

    #[test]
    fn a_batch_keeps_clear_of_what_other_reads_may_download_at_its_ends() {
        let spans = |clusters: Vec<Vec<Span>>| bounds(&clusters);
        // Offsets in blocks from a block-aligned base.
        let base = 10 * MIN_GET;
        let at = |blocks: u64| base + blocks * BLOCK;
        let batch = || {
            unmarked(vec![
                vec![at(0)..at(16)],
                vec![at(20)..at(30)],
                vec![at(36)..at(36) + 100],
            ])
        };
        // No other read near: fetched whole.
        assert_eq!(
            spans(leave_shared_ends(batch(), BLOCKS, &[])),
            spans(batch())
        );
        // Short chunks just before and just after the batch:
        //  - the batch starts where the chunk before can reach to;
        //  - it stops where the chunk after can reach back to;
        //  - its short last span would download into that, so it's left to
        //    the scan.
        let before = base - 100..base - 50;
        let after = at(40)..at(40) + 100;
        assert_eq!(BLOCKS.reach(&before).end, at(7));
        assert_eq!(BLOCKS.reach(&after).start, at(33));
        assert_eq!(
            spans(leave_shared_ends(
                batch(),
                BLOCKS,
                &[before.clone(), after.clone()]
            )),
            vec![vec![(at(7), at(16))], vec![(at(20), at(30))]]
        );
        // A trimmed span that reads through still does.
        let mut marked = batch();
        marked[0][0].read_through = true;
        let trimmed = leave_shared_ends(marked, BLOCKS, &[before.clone(), after]);
        assert!(trimmed[0][0].read_through);
        // A long chunk after the batch reaches only its own blocks, so the
        // batch keeps everything. A short one reaches back into the batch's
        // last span, so that span is left to the scan.
        let long_last = || unmarked(vec![vec![at(0)..at(16)], vec![at(20)..at(30)]]);
        let long_after = at(34)..at(42);
        assert_eq!(
            spans(leave_shared_ends(long_last(), BLOCKS, &[long_after])),
            spans(long_last())
        );
        let short_after = at(34)..at(34) + 100;
        assert_eq!(
            spans(leave_shared_ends(long_last(), BLOCKS, &[short_after])),
            vec![vec![(at(0), at(16))]]
        );
        // A short first span would download back into what the chunk before
        // may download, so it's left to the scan and the next span starts the
        // batch.
        let short_first = || {
            unmarked(vec![
                vec![at(8)..at(8) + 100, at(9)..at(20)],
                vec![at(28)..at(36)],
            ])
        };
        assert_eq!(
            spans(leave_shared_ends(short_first(), BLOCKS, &[before])),
            vec![vec![(at(9), at(20))], vec![(at(28), at(36))]]
        );
        // With nothing before the batch, a short first span stays.
        assert_eq!(
            spans(leave_shared_ends(short_first(), BLOCKS, &[])),
            spans(short_first())
        );
    }

    /// `read_through_spans` over `pages` of a file whose column chunks are
    /// `chunks` and whose cache holds `local`.
    fn read_through(
        pages: &[Range<u64>],
        chunks: &[Range<u64>],
        local: &[Range<u64>],
    ) -> Option<Vec<Span>> {
        read_through_spans(
            pages,
            |gap| {
                chunks
                    .iter()
                    .find(|chunk| chunk.start <= gap.start && gap.end <= chunk.end)
                    .cloned()
            },
            |around| {
                !local
                    .iter()
                    .any(|held| held.start < around.end && around.start < held.end)
            },
        )
    }

    fn span(bytes: Range<u64>, read_through: bool) -> Span {
        Span {
            bytes,
            read_through,
        }
    }

    /// A page starting `gap` bytes after `before` ends.
    fn page_after(before: &Range<u64>, gap: u64) -> Range<u64> {
        let start = before.end + gap;
        start..start + PAGE
    }

    #[test]
    fn cold_kept_pages_of_one_chunk_a_little_apart_are_read_through() {
        let first = 0..PAGE;
        for gap in [OBJECT_STORE_COALESCE_DEFAULT + 1, PAGE_READ_THROUGH_BYTES] {
            let next = page_after(&first, gap);
            let both = first.start..next.end;
            assert_eq!(
                read_through(&[first.clone(), next.clone()], from_ref(&both), &[]),
                Some(vec![span(both, true)]),
                "a gap of {gap} bytes is read through"
            );
        }
        // Only the gap's edges must be cold: a block the cache holds deep inside
        // a side splits that side's download whether or not it joins.
        let long = 0..4 * PAGE;
        let held = 0..PAGE;
        let next = page_after(&long, OBJECT_STORE_COALESCE_DEFAULT + 1);
        let both = long.start..next.end;
        assert_eq!(
            read_through(&[long.clone(), next], from_ref(&both), from_ref(&held)),
            Some(vec![span(both, true)]),
            "a block held at the far end of a side"
        );
    }

    #[test]
    fn every_other_gap_is_left_to_the_store() {
        let first = 0..PAGE;
        let near = page_after(&first, OBJECT_STORE_COALESCE_DEFAULT + 1);
        let chunk = first.start..u64::MAX;
        let split = first.end + OBJECT_STORE_COALESCE_DEFAULT / 2;
        let island = split..split + PAGE;
        let cases = [
            (
                "the store merges it already",
                page_after(&first, OBJECT_STORE_COALESCE_DEFAULT),
                vec![chunk.clone()],
                vec![],
            ),
            (
                "it costs more than a GET",
                page_after(&first, PAGE_READ_THROUGH_BYTES + 1),
                vec![chunk.clone()],
                vec![],
            ),
            (
                "the gap crosses into another column's chunk",
                near.clone(),
                vec![0..split, split..u64::MAX],
                vec![],
            ),
            (
                "the gap is another column's whole chunk",
                near.clone(),
                vec![0..first.end, first.end..near.start, near.start..u64::MAX],
                vec![],
            ),
            ("outside every chunk", near.clone(), vec![], vec![]),
            (
                "the first page is local",
                near.clone(),
                vec![chunk.clone()],
                vec![first.clone()],
            ),
            (
                "the next page is local",
                near.clone(),
                vec![chunk.clone()],
                vec![near.clone()],
            ),
            (
                "the cache holds bytes inside the gap",
                near,
                vec![chunk],
                vec![island],
            ),
        ];
        for (name, next, chunks, local) in cases {
            let pages = [first.clone(), next];
            let spans = read_through(&pages, &chunks, &local);
            assert_eq!(spans, None, "{name}");
        }
    }

    #[test]
    fn read_through_keeps_the_stores_merges_in_any_order() {
        // p0 and p1 merge as the store would, p2 is read through after them,
        // and the other column's page far away stays a span of its own.
        let p0 = 0..PAGE;
        let p1 = page_after(&p0, PAGE);
        let p2 = page_after(&p1, OBJECT_STORE_COALESCE_DEFAULT + 1);
        let other = page_after(&p2, PAGE_READ_THROUGH_BYTES + 1);
        let pages = [p2.clone(), other.clone(), p0.clone(), p1];
        let chunks = [p0.start..p2.end, other.clone()];
        assert_eq!(
            read_through(&pages, &chunks, &[]),
            Some(vec![span(p0.start..p2.end, true), span(other, false)])
        );
    }

    #[test]
    fn a_chain_of_read_throughs_stops_at_the_longest_span() {
        // Kept pages each a little more than the store's merge gap apart, over
        // twice the longest span: they come down as a few long spans, never
        // one span longer than the cap.
        let gap = OBJECT_STORE_COALESCE_DEFAULT + 1;
        let first = 0..PAGE;
        let mut pages = vec![first];
        while pages[pages.len() - 1].end < 2 * MAX_READ_THROUGH_SPAN_BYTES {
            let next = page_after(&pages[pages.len() - 1], gap);
            pages.push(next);
        }
        let chunk = 0..u64::MAX;
        let spans = read_through(&pages, from_ref(&chunk), &[]).expect("pages join");
        assert!(spans.len() > 2, "the chain is cut: {spans:?}");
        for span in &spans {
            assert!(span.bytes.end - span.bytes.start <= MAX_READ_THROUGH_SPAN_BYTES);
        }
        for page in &pages {
            assert!(
                spans
                    .iter()
                    .any(|span| span.bytes.start <= page.start && page.end <= span.bytes.end),
                "page {page:?} is in no span"
            );
        }
    }

    #[test]
    fn each_range_is_cut_from_its_span_or_fails_when_one_came_back_short() {
        let bytes = Bytes::from(
            (0..=u8::MAX)
                .cycle()
                .take(4 * PAGE as usize)
                .collect::<Vec<_>>(),
        );
        let spans = [span(0..2 * PAGE, true), span(3 * PAGE..4 * PAGE, false)];
        let fetched: Vec<Bytes> = spans
            .iter()
            .map(|span| bytes.slice(span.bytes.start as usize..span.bytes.end as usize))
            .collect();
        let ranges = [PAGE..2 * PAGE, 0..PAGE / 2, 3 * PAGE..4 * PAGE];
        let cut_out = cut(&ranges, &spans, &fetched).expect("every range is served");
        for (range, got) in ranges.iter().zip(&cut_out) {
            assert_eq!(got, &bytes.slice(range.start as usize..range.end as usize));
            let copied = !bytes.as_ptr_range().contains(&got.as_ptr());
            assert_eq!(
                copied,
                range.end <= 2 * PAGE,
                "{range:?}: copied only out of the span that read through"
            );
        }
        let short = [fetched[0].clone(), fetched[1].slice(..PAGE as usize - 1)];
        assert_eq!(cut(&ranges, &spans, &short), Err(3 * PAGE..4 * PAGE));
    }

    #[tokio::test]
    async fn a_range_with_any_cached_block_is_not_untouched() {
        // One short read leaves a window of blocks cached in the middle of a
        // range whose ends are still cold.
        let (bytes, _) = wide_file(WIDE_ROWS, WIDE_ROWS);
        let island = OBJECT_STORE_COALESCE_DEFAULT * 3;
        let range = 0..island + OBJECT_STORE_COALESCE_DEFAULT;
        assert!(bytes.len() as u64 >= range.end, "the file holds the range");
        let Cached {
            source,
            path,
            store,
            ..
        } = &cached_store(bytes);
        assert!(store.is_untouched(path, &range), "a cold file");
        source.range(island, PAGE).await.expect("warm");
        assert!(!store.is_local(path, &range), "the ends are cold");
        assert!(!store.is_untouched(path, &range), "the middle is cached");
        assert!(store.is_untouched(path, &(0..OBJECT_STORE_COALESCE_DEFAULT)));
    }

    #[test]
    fn nothing_is_untouched_without_a_cache_that_tracks_blocks() {
        // A source with no cache can't say no byte is local, so its files keep
        // the store's own merges and are never read through.
        let (bytes, _) = wide_file(WIDE_ROWS, WIDE_ROWS);
        let size = bytes.len() as u64;
        let source: Arc<dyn LazyByteSource> = Superfile::new(bytes, false);
        let path = ObjPath::from("t/sf.parquet");
        let store = store_over(&path, source);
        assert!(!store.is_local(&path, &(0..size)), "nothing is local");
        assert!(!store.is_untouched(&path, &(0..size)));
    }

    #[tokio::test]
    async fn a_single_read_never_looks_ahead() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[3]).await;
        settle(&reader).await;
        assert_eq!(budget.used(), 0);
        assert!(!touched(&superfile.reads(), &meta, 4));
    }

    #[tokio::test]
    async fn a_read_narrowed_to_some_pages_does_not_look_ahead() {
        let (_superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0]).await;
        let half: Vec<_> = chunks(&meta, 1)
            .into_iter()
            .map(|r| r.start..r.start + (r.end - r.start) / 2)
            .collect();
        reader.get_byte_ranges(half).await.expect("rg 1 pages");
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn a_read_taking_most_of_each_chunk_still_looks_ahead() {
        let (_superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0]).await;
        // Two page reads per chunk that skip a tenth of it.
        let pages: Vec<_> = chunks(&meta, 1)
            .into_iter()
            .flat_map(|r| {
                let len = r.end - r.start;
                [
                    r.start..r.start + len / 2,
                    r.start + len / 2 + len / 10..r.end,
                ]
            })
            .collect();
        reader.get_byte_ranges(pages).await.expect("rg 1 pages");
        assert!(budget.used() > 0);
    }

    #[tokio::test]
    async fn one_narrowed_chunk_is_enough_to_not_look_ahead() {
        let (_superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0]).await;
        let [a, c]: [Range<u64>; 2] = chunks(&meta, 1).try_into().expect("two chunks");
        reader
            .get_byte_ranges(vec![a, c.start..c.start + (c.end - c.start) / 2])
            .await
            .expect("rg 1");
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn row_groups_the_plan_skips_are_not_fetched_and_keep_the_order() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut plan = ParquetAccessPlan::new_all(GROUPS);
        plan.skip(2);
        let mut reader = scan(&store, &budget, &[]).reader(
            0,
            partitioned(&path, &meta, Some(plan), None),
            Arc::clone(&meta),
        );
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(!touched(&reads, &meta, 2));
        assert!(touched(&reads, &meta, 3) && touched(&reads, &meta, 4));

        // 1 then 3 is in order once 2 is skipped: 3 is served, not fetched.
        superfile.clear();
        read_row_groups(&mut reader, &meta, &[3]).await;
        settle(&reader).await;
        assert!(!touched(&superfile.reads(), &meta, 3));
    }

    /// `fetched_ranges` gives what Parquet fetches: the dictionary and the
    /// selected pages, else the whole chunk; nothing while pages are unknown.
    #[test]
    fn fetched_ranges_are_the_pages_parquet_fetches() {
        /// The row group the selection is on.
        const RG: usize = 2;
        /// The pages whose rows it selects, apart from each other.
        const SELECTED_PAGES: [usize; 2] = [1, 4];
        let (_, meta) = wide_file(WIDE_ROWS, WIDE_PAGE_ROWS);
        let mut selectors = Vec::new();
        let mut next = 0;
        for page in SELECTED_PAGES {
            selectors.push(RowSelector::skip((page - next) * WIDE_PAGE_ROWS));
            selectors.push(RowSelector::select(WIDE_PAGE_ROWS));
            next = page + 1;
        }
        selectors.push(RowSelector::skip(WIDE_ROWS - next * WIDE_PAGE_ROWS));
        let mut plan = ParquetAccessPlan::new_all(GROUPS);
        plan.scan_selection(RG, RowSelection::from(selectors));
        let order = |plan: &ParquetAccessPlan, pages_known| Order {
            spans: Vec::new(),
            plan: plan.clone(),
            elsewhere: Vec::new(),
            pages_known,
        };
        let selected = order(&plan, true);
        let whole = order(&ParquetAccessPlan::new_all(GROUPS), true);
        let whole_unknown = order(&ParquetAccessPlan::new_all(GROUPS), false);
        let bare = (*meta).clone().into_builder().set_page_index(None).build();
        let page_index = meta.page_index_for_row_group(RG);
        let mut dictionaries = 0;
        for c in 0..meta.row_group(RG).num_columns() {
            let chunk = chunk_range(meta.row_group(RG), c);
            let pages = page_index
                .offset_index(c)
                .expect("offset index")
                .page_locations();
            let mut expected = Vec::new();
            let dictionary = chunk.start..page_range(&pages[0]).start;
            if !dictionary.is_empty() {
                dictionaries += 1;
                expected.push(dictionary);
            }
            expected.extend(SELECTED_PAGES.map(|page| page_range(&pages[page])));
            assert_eq!(
                selected.fetched_ranges(&meta, RG, from_ref(&c)),
                Some(expected),
                "column {c}"
            );
            for (name, order, meta) in [
                ("no selection", &whole, &*meta),
                ("no selection, pages unknown", &whole_unknown, &*meta),
                ("no offset index", &selected, &bare),
            ] {
                assert_eq!(
                    order.fetched_ranges(meta, RG, from_ref(&c)),
                    Some(vec![chunk.clone()]),
                    "column {c}, {name}: the whole chunk"
                );
            }
        }
        assert_eq!(
            order(&plan, false).fetched_ranges(&meta, RG, &[0]),
            None,
            "pages unknown: the row group is left to the scan"
        );
        assert!(
            dictionaries > 0,
            "a column with a dictionary page is covered"
        );
    }

    /// A row group read in part while its pages aren't known is left to the
    /// scan, and nothing past it is fetched until the scan has read it.
    #[tokio::test]
    async fn a_row_group_read_in_part_is_left_to_the_scan_while_its_pages_are_unknown() {
        for cause in ["row filter", "moved filter", "limit"] {
            let (superfile, store, path, meta) = setup(false);
            let budget = ConnectionMemoryBudget::measured();
            let scan = scan(&store, &budget, &[]);
            let filter = filter_on_a();
            let row_filter = cause == "row filter";
            scan.set_predicate(
                Arc::clone(&filter) as Arc<dyn PhysicalExpr>,
                None,
                row_filter,
            );
            if cause == "limit" {
                scan.set_may_stop_early();
            }
            let mut plan = ParquetAccessPlan::new_all(GROUPS);
            plan.scan_selection(
                2,
                RowSelection::from(vec![
                    RowSelector::select(1),
                    RowSelector::skip(ROWS_PER_GROUP - 1),
                ]),
            );
            let mut reader = scan.reader(
                0,
                partitioned(&path, &meta, Some(plan), None),
                Arc::clone(&meta),
            );
            if cause == "moved filter" {
                filter
                    .update(predicate(&lit(true), schema()))
                    .expect("update");
            }
            read_row_groups(&mut reader, &meta, &[0, 1]).await;
            settle(&reader).await;
            let reads = superfile.reads();
            assert!(!touched(&reads, &meta, 2), "{cause}: the scan reads 2");
            assert!(!touched(&reads, &meta, 3), "{cause}: nothing past 2");

            superfile.clear();
            read_row_groups(&mut reader, &meta, &[2]).await;
            settle(&reader).await;
            assert!(
                touched(&superfile.reads(), &meta, 3),
                "{cause}: 3 follows once the scan read 2"
            );
        }
    }

    /// Two cold selected pages of one chunk, apart by more than the store
    /// merges and up to the read-through distance, come down in one read.
    #[tokio::test]
    async fn a_batch_reads_through_between_selected_pages_as_the_scan_does() {
        /// Rows per page of the text column `b`: under 1 MiB, so a page isn't
        /// split.
        const PAGE_ROWS: usize = 14_000;
        /// Pages per row group; the first and last are selected.
        const PAGES: usize = 4;
        /// The text column, whose pages are wide.
        const B: usize = 1;
        /// Row groups: the scan reads the first two, the batch takes the third.
        const ROW_GROUPS: usize = 3;
        /// The row group narrowed to its first and last pages.
        const SELECTED: usize = ROW_GROUPS - 1;
        let (bytes, meta) = write_groups(PAGES * PAGE_ROWS, Some(PAGE_ROWS), true, ROW_GROUPS);
        // Behind the disk cache, which is what tells a gap is cold: without
        // one nothing is read through.
        let Cached {
            superfile,
            path,
            store,
            ..
        } = &cached_store(bytes);
        let mut plan = ParquetAccessPlan::new_all(ROW_GROUPS);
        plan.scan_selection(
            SELECTED,
            RowSelection::from(vec![
                RowSelector::select(PAGE_ROWS),
                RowSelector::skip((PAGES - 2) * PAGE_ROWS),
                RowSelector::select(PAGE_ROWS),
            ]),
        );
        let scan = Arc::new(ScanReadAhead::new(
            Arc::clone(store),
            ConnectionMemoryBudget::measured(),
            schema(),
        ));
        let mut reader = scan.reader(
            0,
            partitioned(path, &meta, Some(plan), None),
            Arc::clone(&meta),
        );
        for rg in 0..SELECTED {
            reader
                .get_byte_ranges(vec![chunk_range(meta.row_group(rg), B)])
                .await
                .expect("read");
        }
        settle(&reader).await;
        let page_index = meta.page_index_for_row_group(SELECTED);
        let pages = page_index
            .offset_index(B)
            .expect("offset index")
            .page_locations();
        assert_eq!(pages.len(), PAGES, "the fixture's pages");
        let gap =
            pages[PAGES - 1].offset - (pages[0].offset + pages[0].compressed_page_size as i64);
        assert!(
            (OBJECT_STORE_COALESCE_DEFAULT as i64) < gap && gap <= PAGE_READ_THROUGH_BYTES as i64,
            "the fixture's gap: {gap}"
        );
        let chunk = chunk_range(meta.row_group(SELECTED), B);
        let reads: Vec<Range<u64>> = superfile
            .reads()
            .into_iter()
            .filter(|r| r.start < chunk.end && chunk.start < r.end)
            .collect();
        assert_eq!(
            reads.len(),
            1,
            "one read through the skipped pages: {reads:?}"
        );

        // The scan's read of the two pages is served from the batch, copied
        // out of the span, so the pages don't keep the skipped ones alive.
        let wanted = vec![page_range(&pages[0]), page_range(&pages[PAGES - 1])];
        let held = Arc::clone(&reader.batches.first().expect("a batch").held);
        let all_reads = superfile.reads().len();
        let got = reader.get_byte_ranges(wanted.clone()).await.expect("read");
        assert_eq!(superfile.reads().len(), all_reads, "served, not fetched");
        assert_eq!(got, superfile.slices(&wanted));
        let held = lock(&held).bytes.clone().expect("downloaded");
        for (range, piece) in wanted.iter().zip(&got) {
            assert!(
                !held
                    .iter()
                    .any(|span| span.as_ptr_range().contains(&piece.as_ptr())),
                "{range:?} is copied, not a slice of the span"
            );
        }
    }

    /// A batch of narrowed row groups fits the cap by what the cache downloads
    /// for it: one small page per row group, each in its own cache window.
    #[tokio::test]
    async fn a_batch_of_few_selected_pages_fits_its_downloads_in_the_cap() {
        /// Rows per page: a row group's `a` reads far less than a window, and
        /// its text column spaces row groups further apart than one reaches.
        const PAGE_ROWS: usize = 1_000;
        /// Pages per row group; only the first is selected past `READ`.
        const PAGES: usize = 16;
        /// The integer column, whose one selected page per row group is small.
        const A: usize = 0;
        /// Row groups in the file.
        const ROW_GROUPS: usize = 8;
        /// Row groups the scan reads whole before the rest, narrowed.
        const READ: usize = ENTERED_ORDER_ROW_GROUPS;
        let (bytes, meta) = write_groups(PAGES * PAGE_ROWS, Some(PAGE_ROWS), true, ROW_GROUPS);
        let Cached { path, store, .. } = &cached_store(bytes);
        let blocks = store.cache_blocks(path).expect("cached");
        // Half of it, the batch's share, is one cache window.
        let cap = READ_AHEAD_BATCHES_IN_FLIGHT * blocks.min_get_bytes as usize;
        let mut plan = ParquetAccessPlan::new_all(ROW_GROUPS);
        for rg in READ..ROW_GROUPS {
            plan.scan_selection(
                rg,
                RowSelection::from(vec![
                    RowSelector::select(PAGE_ROWS),
                    RowSelector::skip((PAGES - 1) * PAGE_ROWS),
                ]),
            );
        }
        let budget = ConnectionMemoryBudget::measured();
        let scan = Arc::new(
            ScanReadAhead::new(Arc::clone(store), Arc::clone(&budget), schema())
                .with_reader_cap(cap),
        );
        let mut reader = scan.reader(
            0,
            partitioned(path, &meta, Some(plan), None),
            Arc::clone(&meta),
        );
        for rg in 0..READ {
            reader
                .get_byte_ranges(vec![chunk_range(meta.row_group(rg), A)])
                .await
                .expect("read");
        }
        settle(&reader).await;
        let batch = reader.batches.first().expect("a batch");
        let spans: u64 = batch.spans.iter().map(Span::len).sum();
        assert!(
            spans < blocks.min_get_bytes,
            "the fixture's pages are smaller than a window: {spans}"
        );
        let next = reader.walk_ahead(READ - 1, READ, from_ref(&A), Some(blocks));
        assert_eq!(
            next.len(),
            READ_AHEAD_MIN_ROW_GROUPS,
            "the walk stops once the row groups' downloads fill the batch's share"
        );
        for b in &reader.batches {
            assert!(
                b.reserved <= cap / READ_AHEAD_BATCHES_IN_FLIGHT || b.row_groups.len() == 1,
                "{} reserved past the batch's share",
                b.reserved
            );
        }
        let reserved: usize = reader.batches.iter().map(|b| b.reserved).sum();
        assert!(reserved <= cap, "{reserved} reserved past the cap {cap}");
        assert!(
            budget.used() <= cap,
            "{} held past the cap {cap}",
            budget.used()
        );
    }

    /// A second reader of a file keeps the generation it opened at; the next
    /// file a partition opens, and another partition, take it as it is now.
    #[test]
    fn a_file_keeps_the_filter_generation_it_opened_at() {
        let (_, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let scan = scan(&store, &budget, &[]);
        let filter = filter_on_a();
        scan.set_predicate(Arc::clone(&filter) as Arc<dyn PhysicalExpr>, None, false);
        let whole = partitioned(&path, &meta, None, None);
        let opened = scan.reader(0, whole.clone(), Arc::clone(&meta)).generation;
        filter
            .update(predicate(&lit(true), schema()))
            .expect("update");
        let now = scan.generation();
        assert_ne!(opened, now, "the filter moved");
        let generation =
            |partition, file| scan.reader(partition, file, Arc::clone(&meta)).generation;
        assert_eq!(
            generation(0, whole.clone()),
            opened,
            "the second reader of the file"
        );
        assert_eq!(generation(1, whole.clone()), now, "another partition");
        let part = partitioned(&path, &meta, None, Some(FileRange { start: 0, end: 1 }));
        assert_eq!(generation(0, part), now, "the partition's next file");
    }

    /// A row group whose selection keeps no row is skipped, as Parquet skips
    /// it: nothing of it is fetched, and the batch goes on past it in order.
    #[tokio::test]
    async fn a_row_group_selecting_no_row_is_skipped() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut plan = ParquetAccessPlan::new_all(GROUPS);
        plan.scan_selection(
            2,
            RowSelection::from(vec![RowSelector::skip(ROWS_PER_GROUP)]),
        );
        let mut reader = scan(&store, &budget, &[]).reader(
            0,
            partitioned(&path, &meta, Some(plan), None),
            Arc::clone(&meta),
        );
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(!touched(&reads, &meta, 2), "nothing of 2");
        assert!(touched(&reads, &meta, 3), "the batch goes on past 2");

        // 1 then 3 is in order: 3 is served, not fetched.
        superfile.clear();
        read_row_groups(&mut reader, &meta, &[3]).await;
        settle(&reader).await;
        assert!(!touched(&superfile.reads(), &meta, 3));
    }

    #[tokio::test]
    async fn a_row_group_read_in_part_is_read_ahead_by_the_pages_the_scan_reads() {
        // Row group 2 selects only the rows of its first page: the batch takes
        // that page (and any dictionary page) of each column, none of the
        // other pages, and goes on to 3.
        let (bytes, meta) = wide_file(WIDE_ROWS, WIDE_PAGE_ROWS);
        let superfile = Superfile::new(bytes, false);
        let path = ObjPath::from("t/sf.parquet");
        let store = store_over(&path, Arc::clone(&superfile) as Arc<dyn LazyByteSource>);
        let mut plan = ParquetAccessPlan::new_all(GROUPS);
        plan.scan_selection(
            2,
            RowSelection::from(vec![
                RowSelector::select(WIDE_PAGE_ROWS),
                RowSelector::skip(WIDE_ROWS - WIDE_PAGE_ROWS),
            ]),
        );
        // A cap sized for this file's row groups, not the small file's.
        let scan = Arc::new(
            ScanReadAhead::new(store, ConnectionMemoryBudget::measured(), schema())
                .with_reader_cap(two_row_groups_cap_for(&meta)),
        );
        let mut reader = scan.reader(
            0,
            partitioned(&path, &meta, Some(plan), None),
            Arc::clone(&meta),
        );
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        // Per projected column: the bytes before the first data page (the
        // dictionary, if any) and the first data page.
        let page_index = meta.page_index_for_row_group(2);
        let first_pages: Vec<Range<u64>> = PROJECTED
            .iter()
            .map(|&c| {
                let pages = page_index.offset_index(c).expect("offset index");
                let first = page_range(&pages.page_locations()[0]);
                chunk_range(meta.row_group(2), c).start..first.end
            })
            .collect();
        let reads = superfile.reads();
        let span = row_group_span(meta.row_group(2));
        let in_two: Vec<&Range<u64>> = reads
            .iter()
            .filter(|r| r.start < span.end && span.start < r.end)
            .collect();
        assert!(!in_two.is_empty(), "the selected pages are read ahead");
        assert!(
            in_two.iter().all(|r| first_pages
                .iter()
                .any(|p| p.start <= r.start && r.end <= p.end)),
            "only the selected pages: {in_two:?} within {first_pages:?}"
        );
        assert!(touched(&reads, &meta, 3), "the batch goes on past 2");

        // The scan's own read of 2's selected pages is served, not fetched,
        // and, taking all of them, starts the next batch.
        let past = reader
            .batches
            .iter()
            .flat_map(|b| b.row_groups.iter().map(|(rg, _)| rg + 1))
            .max()
            .expect("a batch");
        superfile.clear();
        reader
            .get_byte_ranges(first_pages.clone())
            .await
            .expect("rg 2 pages");
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(!touched(&reads, &meta, 2));
        assert!(touched(&reads, &meta, past), "the next batch starts");
    }

    #[tokio::test]
    async fn row_groups_the_statistics_prune_are_not_fetched() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        // `a < 2000` keeps row groups 0 and 1 only.
        let kept = (2 * ROWS_PER_GROUP) as i64;
        let mut reader = reader_of(
            &scan(&store, &budget, &[col("a").lt(lit(kept))]),
            &path,
            &meta,
        );
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        assert_eq!(budget.used(), 0);
        assert!(!touched(&superfile.reads(), &meta, 2));
    }

    #[tokio::test]
    async fn a_partition_reads_ahead_only_within_its_byte_range() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        // This partition holds row groups 0 to 2: the rest start at or past its end.
        let range = FileRange {
            start: 0,
            end: row_group_span(meta.row_group(3)).start as i64,
        };
        let mut reader = scan(&store, &budget, &[]).reader(
            0,
            partitioned(&path, &meta, None, Some(range)),
            Arc::clone(&meta),
        );
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(touched(&reads, &meta, 2));
        assert!(
            !touched(&reads, &meta, 3),
            "row group 3 is another partition's"
        );
    }

    #[tokio::test]
    async fn leaving_the_planned_order_turns_it_off_and_lets_go() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        assert!(budget.used() > 0, "row groups 2 and 3 are held");
        // The scan skipped 2 to 4 for a reason this reader can't see.
        read_row_groups(&mut reader, &meta, &[5]).await;
        assert_eq!(budget.used(), 0, "nothing held after leaving the order");
        superfile.clear();
        read_row_groups(&mut reader, &meta, &[6]).await;
        settle(&reader).await;
        assert!(
            !touched(&superfile.reads(), &meta, 7),
            "off for the rest of the file"
        );
    }

    #[tokio::test]
    async fn a_reclaimed_scan_never_looks_ahead() {
        let (_superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let scan = scan(&store, &budget, &[]);
        scan.reclaim();
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1, 2]).await;
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn a_local_file_is_never_planned() {
        let (_superfile, store, path, meta) = setup(true);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1, 2]).await;
        assert_eq!(
            budget.used(),
            0,
            "nothing reserved, so nothing was fetched ahead"
        );
        assert!(reader.order.is_none(), "a warm file is never planned");
    }

    #[tokio::test]
    async fn nothing_is_fetched_ahead_while_the_cache_cannot_keep_it() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        superfile.has_room.store(false, Ordering::Relaxed);
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        assert!(
            !touched(&superfile.reads(), &meta, 2),
            "no batch while it cannot"
        );
        // Room again: the next row group reached in order looks ahead.
        superfile.has_room.store(true, Ordering::Relaxed);
        read_row_groups(&mut reader, &meta, &[2]).await;
        settle(&reader).await;
        assert!(touched(&superfile.reads(), &meta, 3));
    }

    #[tokio::test]
    async fn a_clusters_short_spans_make_the_gets_one_after_another_does() {
        // Three spans of two cache blocks, seven blocks apart, in one cluster:
        // each is a short miss, so the cache grows its download to a window
        // that reaches into the next span. Downloaded one after another, the
        // next span finds the blocks the first window brought and grows its
        // own window from past them. This test pins that a batch makes the
        // GETs reading the spans in order makes. Started together, each span
        // would plan its window while the one before is still downloading,
        // and trim it short: more GETs.
        let bytes = Bytes::from(vec![7u8; SHORT_SPANS_FILE_BYTES]);
        let spans: Vec<Range<u64>> = (0..SHORT_SPANS)
            .map(|i| {
                let start = i * SHORT_SPAN_GAP_BLOCKS * BLOCK;
                start..start + SHORT_SPAN_BLOCKS * BLOCK
            })
            .collect();
        let path = ObjPath::from("t/sf.parquet");
        let in_order = {
            let superfile = Superfile::with_latency(bytes.clone(), SLOW_DOWNLOAD);
            let dir = tempdir().expect("tempdir");
            let (_cache, source) = block_cached(&superfile, dir.path());
            for span in &spans {
                source
                    .range_ahead(span.start, span.end - span.start)
                    .await
                    .expect("one after another");
            }
            superfile.reads().len()
        };
        let superfile = Superfile::with_latency(bytes, SLOW_DOWNLOAD);
        let dir = tempdir().expect("tempdir");
        let (_cache, source) = block_cached(&superfile, dir.path());
        let store = store_over(&path, source);
        let got = store
            .get_spans_ahead(&path, from_ref(&spans))
            .await
            .expect("batch");
        assert_eq!(got.len(), spans.len());
        assert!(
            in_order < spans.len(),
            "one after another, the windows reach the next span: {in_order} GETs for {} spans",
            spans.len()
        );
        assert_eq!(
            superfile.reads().len(),
            in_order,
            "the batch made {:?}, one after another made {in_order} GETs",
            superfile.reads()
        );
    }

    #[tokio::test]
    async fn a_top_k_that_stops_early_wastes_at_most_the_batches_in_flight() {
        // A top-k reads row groups 0 and 1, read-ahead starts on 2 and 3, then
        // the top-k's filter rules out every later row and the scan drops the
        // reader.
        //  - nothing past the batch in flight was fetched;
        //  - the batch's memory is given back;
        //  - a reader created after the filter tightened prunes the later row
        //    groups and fetches nothing ahead.
        // This test pins what read-ahead can waste under a `LIMIT` or top-k:
        // what the reader holds unread when the scan stops, no more row groups
        // than it had read (here the one batch in flight).
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        // With the shipped cap every row group left fits one batch, so the
        // first batch's size comes only from what the scan has read.
        let scan = Arc::new(ScanReadAhead::new(
            Arc::clone(&store),
            Arc::clone(&budget),
            schema(),
        ));
        let top_k = filter_on_a();
        scan.set_predicate(Arc::clone(&top_k) as Arc<dyn PhysicalExpr>, None, false);
        scan.set_may_stop_early();
        let read = [0, 1];
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &read).await;
        let kept = (read.len() * ROWS_PER_GROUP) as i64;
        top_k
            .update(predicate(&col("a").lt(lit(kept)), schema()))
            .expect("update");
        settle(&reader).await;
        drop(reader);
        let reads = superfile.reads();
        let past_batch = read.len() + READ_AHEAD_MIN_ROW_GROUPS;
        assert!(
            (past_batch..GROUPS).all(|rg| !touched(&reads, &meta, rg)),
            "nothing past the batch in flight"
        );
        assert_eq!(budget.used(), 0, "the unread batch is given back");
        superfile.clear();
        let mut late = reader_of(&scan, &path, &meta);
        read_row_groups(&mut late, &meta, &read).await;
        settle(&late).await;
        assert!(
            !touched(&superfile.reads(), &meta, read.len()),
            "the filter prunes the next row group"
        );
        drop(late);
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn a_batch_the_scan_jumps_over_is_given_back_and_reading_ahead_goes_on() {
        // A top-k reads row groups 0 and 1 and read-ahead starts on 2 and 3.
        // The top-k's filter then rules out 2 to 4, so the scan jumps to 5:
        // the batch it jumped over is given back, and read-ahead goes on past
        // 5 rather than waiting on a batch the scan will never reach.
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let scan = Arc::new(ScanReadAhead::new(
            Arc::clone(&store),
            Arc::clone(&budget),
            schema(),
        ));
        let top_k = filter_on_a();
        scan.set_predicate(Arc::clone(&top_k) as Arc<dyn PhysicalExpr>, None, false);
        scan.set_may_stop_early();
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        assert!(reader.batches.iter().any(|b| b.position(2).is_some()));
        let rows = |rg: usize| (rg * ROWS_PER_GROUP) as i64;
        top_k
            .update(predicate(
                &col("a").lt(lit(rows(2))).or(col("a").gt_eq(lit(rows(5)))),
                schema(),
            ))
            .expect("update");
        read_row_groups(&mut reader, &meta, &[5]).await;
        settle(&reader).await;
        assert!(
            reader
                .batches
                .iter()
                .all(|b| b.position(2).is_none() && b.position(3).is_none()),
            "the batch jumped over is given back"
        );
        assert!(
            touched(&superfile.reads(), &meta, GROUPS - 1),
            "read-ahead goes on past the jump"
        );
        read_row_groups(&mut reader, &meta, &[6, 7]).await;
        drop(reader);
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn a_fetch_that_would_pass_the_budget_share_is_not_made() {
        let (_superfile, store, path, meta) = setup(false);
        // The budget has room for one batch, but read-ahead's half of it
        // doesn't.
        let budget = ConnectionMemoryBudget::with_limit(span_bytes(&meta, &[2, 3]) as u64 * 3 / 2);
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1, 2]).await;
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn bytes_held_ahead_are_charged_and_given_back() {
        let (_superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        assert_eq!(budget.used(), span_bytes(&meta, &[2, 3]));
        // Reading 2 leaves 3 held and fetches 4 and 5 ahead.
        read_row_groups(&mut reader, &meta, &[2]).await;
        assert_eq!(
            budget.used(),
            span_bytes(&meta, &[2, 3]) + span_bytes(&meta, &[4, 5])
        );
        // Reading 3 empties the first batch, which gives its bytes back.
        read_row_groups(&mut reader, &meta, &[3]).await;
        assert_eq!(budget.used(), span_bytes(&meta, &[4, 5]));
        drop(reader);
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn a_reader_dropped_while_its_batch_downloads_gives_the_bytes_back_at_once() {
        let (_superfile, store, path, meta) = setup_slow();
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        assert!(
            reader.batches.iter().any(Batch::unreached),
            "the batch is still downloading"
        );
        assert!(budget.used() > 0);
        drop(reader);
        assert_eq!(
            budget.used(),
            0,
            "given back without waiting for the download"
        );
    }

    // -- Giving memory back --------------------------------------------------

    /// A budget this many batches big: read-ahead's half of it fits one batch,
    /// with room to spare.
    const BUDGET_BATCHES: u64 = 4;
    /// Rows per row group in a file big enough that the cache downloads more
    /// than a batch's spans.
    const WIDE_ROWS: usize = 20_000;
    /// Rows per page of the wide file in the page-selection test: ten pages
    /// per column chunk.
    const WIDE_PAGE_ROWS: usize = WIDE_ROWS / 10;
    /// Bytes on each side of where a batch's bytes start, in the short-gap
    /// test.
    const GAP_BYTES: u64 = 10;

    /// The bytes of `rg`'s projected chunks as `reader` serves them, checked
    /// against the file.
    async fn read_and_check(reader: &mut ReadAhead, superfile: &Superfile, rg: usize) {
        let meta = Arc::clone(&reader.meta);
        let got = reader
            .get_byte_ranges(chunks(&meta, rg))
            .await
            .expect("read");
        assert_eq!(got, superfile.slices(&chunks(&meta, rg)), "row group {rg}");
    }

    #[tokio::test]
    async fn a_reservation_that_does_not_fit_takes_back_what_read_ahead_holds() {
        // A batch is held when something else, a join's build side say, wants
        // more than is left.
        let (superfile, store, path, meta) = setup(false);
        let batch = span_bytes(&meta, &[2, 3]);
        let budget = ConnectionMemoryBudget::with_limit(batch as u64 * BUDGET_BATCHES);
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        assert_eq!(budget.used(), batch);
        let wanted = budget.limit().expect("bounded") - batch / 2;
        let build = budget
            .try_reserve(wanted)
            .expect("fits once read-ahead gives its batch back");
        assert_eq!(budget.used(), wanted, "nothing held ahead");

        // The scan reads 2 and 3 itself, the same bytes. Nothing more is read
        // ahead for the rest of the scan, even once the memory is free again.
        drop(build);
        superfile.clear();
        read_and_check(&mut reader, &superfile, 2).await;
        read_and_check(&mut reader, &superfile, 3).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(touched(&reads, &meta, 2) && touched(&reads, &meta, 3));
        assert!(!touched(&reads, &meta, 4), "off for the rest of the scan");
        assert!(reader.batches.is_empty(), "no batch even set up");
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn a_batch_given_back_while_downloading_frees_its_memory_at_once() {
        let (superfile, store, path, meta) = setup_slow();
        let budget = ConnectionMemoryBudget::measured();
        let scan = scan(&store, &budget, &[]);
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        assert!(reader.batches.iter().any(Batch::unreached));
        scan.reclaim();
        assert_eq!(budget.used(), 0, "without waiting for the download");
        read_and_check(&mut reader, &superfile, 2).await;
        read_and_check(&mut reader, &superfile, 3).await;
    }

    #[tokio::test]
    async fn a_batch_given_back_after_part_of_it_was_read_leaves_the_rest_to_the_scan() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let scan = scan(&store, &budget, &[]);
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        // 2 comes from memory, and starts 4 and 5 ahead.
        read_and_check(&mut reader, &superfile, 2).await;
        settle(&reader).await;
        scan.reclaim();
        assert_eq!(budget.used(), 0);
        superfile.clear();
        read_and_check(&mut reader, &superfile, 3).await;
        read_and_check(&mut reader, &superfile, 4).await;
        assert!(touched(&superfile.reads(), &meta, 3), "3 read again");
    }

    #[tokio::test]
    async fn a_batch_set_up_while_read_ahead_turns_off_is_given_back() {
        // A reader reserves its batch, everything is taken back before it
        // tracks the batch, and then it tracks it.
        let (_superfile, store, _path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let scan = scan(&store, &budget, &[]);
        let hold = scan.reserve(span_bytes(&meta, &[2, 3])).expect("room");
        let download = spawn(async {});
        let held = Arc::new(Mutex::new(Held {
            bytes: None,
            hold: Some(hold),
            download: download.abort_handle(),
        }));
        scan.reclaim();
        scan.track(&held);
        assert!(lock(&held).hold.is_none());
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn every_scan_on_the_connection_gives_back() {
        let (_a, store_a, path_a, meta) = setup(false);
        let (_b, store_b, path_b, _) = setup(false);
        let batch = span_bytes(&meta, &[2, 3]);
        let budget = ConnectionMemoryBudget::with_limit(batch as u64 * BUDGET_BATCHES * 2);
        let mut a = plain_reader(&store_a, &budget, &path_a, &meta);
        let mut b = plain_reader(&store_b, &budget, &path_b, &meta);
        read_row_groups(&mut a, &meta, &[0, 1]).await;
        read_row_groups(&mut b, &meta, &[0, 1]).await;
        assert_eq!(budget.used(), batch * 2);
        let wanted = budget.limit().expect("bounded") - batch / 2;
        let _build = budget
            .try_reserve(wanted)
            .expect("fits once both give back");
        assert_eq!(budget.used(), wanted);
    }

    #[tokio::test]
    async fn a_batch_reserves_the_cache_downloads_for_its_spans() {
        // The cache downloads whole blocks, and a read of a whole download is
        // served as a slice of it, which keeps all of it alive.
        let (bytes, meta) = wide_file(WIDE_ROWS, WIDE_ROWS);
        let Cached { path, store, .. } = &cached_store(bytes);
        let budget = ConnectionMemoryBudget::measured();
        // The wide file's row groups are bigger than the small file's, so
        // the cap that pins two of them is its own.
        let scan = Arc::new(
            ScanReadAhead::new(Arc::clone(store), Arc::clone(&budget), schema())
                .with_reader_cap(two_row_groups_cap_for(&meta)),
        );
        let mut reader = reader_of(&scan, path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        let batch = reader.batches.first().expect("a batch");
        let blocks = store.cache_blocks(path).expect("cached");
        let downloads = download_bytes(batch.spans.iter(), blocks) as usize;
        let spans: u64 = batch.spans.iter().map(Span::len).sum();
        assert!(downloads > spans as usize, "the cache downloads more");
        assert_eq!(batch.reserved, downloads);
        assert_eq!(budget.used(), downloads);
    }

    #[tokio::test]
    async fn a_gap_that_comes_back_short_is_an_error_not_shifted_bytes() {
        // A request that starts before what the batch holds: a gap, then held
        // bytes. Superfiles never change, so a short gap can't happen today.
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let held = reader.batches[0].spans[0].bytes.start;
        let gap = held - GAP_BYTES;
        *superfile.short_at.lock().expect("short_at") = Some(gap);
        let request = gap..held + GAP_BYTES;
        reader
            .serve(2, 0, from_ref(&request))
            .await
            .expect_err("a short gap");
    }

    #[tokio::test]
    async fn a_request_partly_fetched_ahead_gets_the_rest_from_the_store() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        superfile.clear();
        let [a, c]: [Range<u64>; 2] = chunks(&meta, 2).try_into().expect("two chunks");
        // Bytes past the batch (row groups 2 and 3): from the end of row group
        // 3's last projected column into row group 4.
        let batch_end = chunks(&meta, 3)[1].end;
        let unread = batch_end..batch_end + 64;
        // Part of a, part of c, and bytes the fetch did not cover.
        let ranges = vec![a.start + 1..a.end - 1, c.start..c.end - 1, unread.clone()];
        let got = reader.get_byte_ranges(ranges.clone()).await.expect("rg 2");
        assert_eq!(got, superfile.slices(&ranges));
        assert_eq!(
            superfile.reads(),
            vec![unread],
            "only the uncovered range is read"
        );
    }

    #[tokio::test]
    async fn a_failed_fetch_ahead_is_fetched_again() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        *superfile.fail_at.lock().expect("fail_at") = Some(chunks(&meta, 2)[0].start);
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        let got = reader
            .get_byte_ranges(chunks(&meta, 2))
            .await
            .expect("rg 2");
        assert_eq!(got, superfile.slices(&chunks(&meta, 2)));
    }

    #[tokio::test]
    async fn page_reads_count_the_same_with_or_without_read_ahead() {
        let mut counts = Vec::new();
        for resident in [false, true] {
            let (_superfile, store, path, meta) = setup(resident);
            let budget = ConnectionMemoryBudget::measured();
            let mut reader = plain_reader(&store, &budget, &path, &meta);
            read_row_groups(&mut reader, &meta, &(0..GROUPS).collect::<Vec<_>>()).await;
            let stats = store.op_stats().expect("collector").snapshot();
            counts.push((stats.sql_page_bytes, stats.planned_read_ranges));
        }
        assert_eq!(
            counts[0], counts[1],
            "cold (read ahead) and local count alike"
        );
    }

    #[tokio::test]
    async fn two_reads_of_the_first_row_group_keep_the_plan() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut plan = ParquetAccessPlan::new_all(GROUPS);
        plan.skip(2);
        let mut reader = scan(&store, &budget, &[]).reader(
            0,
            partitioned(&path, &meta, Some(plan), None),
            Arc::clone(&meta),
        );
        // A row filter reads the filter's column first, then the rest.
        let [a, c]: [Range<u64>; 2] = chunks(&meta, 0).try_into().expect("two chunks");
        reader.get_byte_ranges(vec![a]).await.expect("rg 0, a");
        reader.get_byte_ranges(vec![c]).await.expect("rg 0, c");
        read_row_groups(&mut reader, &meta, &[1]).await;
        settle(&reader).await;
        let reads = superfile.reads();
        assert!(!touched(&reads, &meta, 2), "the plan skips row group 2");
        assert!(touched(&reads, &meta, 3) && touched(&reads, &meta, 4));
    }

    #[tokio::test]
    async fn a_first_read_outside_every_row_group_does_not_count() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        let end = row_group_span(meta.row_group(GROUPS - 1)).end;
        reader
            .get_bytes(end..end + 8)
            .await
            .expect("bytes past the last row group");
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        assert!(touched(&superfile.reads(), &meta, 2));
    }

    #[tokio::test]
    async fn leaving_the_order_onto_a_held_row_group_serves_it() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let mut reader = plain_reader(&store, &budget, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        superfile.clear();
        // The scan skipped 2 for a reason this reader can't see; 3 is held.
        let got = reader
            .get_byte_ranges(chunks(&meta, 3))
            .await
            .expect("rg 3");
        assert_eq!(got, superfile.slices(&chunks(&meta, 3)));
        assert!(!touched(&superfile.reads(), &meta, 3), "served from memory");
        assert_eq!(budget.used(), 0, "off: nothing else held");
    }

    #[tokio::test]
    async fn statistics_pruning_reads_the_files_own_columns() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        // The table dropped `b`, which this file still holds between `a` and `c`.
        let table = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("c", DataType::Int64, false),
        ]));
        // `c < 7 * 2000` keeps row groups 0 and 1 only.
        let kept = (7 * 2 * ROWS_PER_GROUP) as i64;
        let scan = scan_over(&store, &budget, &[col("c").lt(lit(kept))], table);
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
        assert_eq!(budget.used(), 0);
        assert!(!touched(&superfile.reads(), &meta, 2));
    }

    #[tokio::test]
    async fn a_filter_on_a_column_added_after_the_file_was_written_plans_the_file() {
        let (_superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        // The table added `d` after this file was written; the file has no `d`.
        let table = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Int64, false),
            Field::new("d", DataType::Int64, true),
        ]));
        let scan = scan_over(
            &store,
            &budget,
            &[col("d").is_null().or(col("a").gt(lit(5i64)))],
            table,
        );
        let mut reader = reader_of(&scan, &path, &meta);
        read_row_groups(&mut reader, &meta, &[0, 1]).await;
        settle(&reader).await;
    }

    #[tokio::test]
    async fn a_dynamic_filter_prunes_with_its_values_when_the_file_is_planned() {
        let (superfile, store, path, meta) = setup(false);
        let budget = ConnectionMemoryBudget::measured();
        let scan = Arc::new(ScanReadAhead::new(
            Arc::clone(&store),
            Arc::clone(&budget),
            schema(),
        ));
        // A join's filter on `a`: nothing known when the plan is made.
        let dynamic = filter_on_a();
        scan.set_predicate(Arc::clone(&dynamic) as Arc<dyn PhysicalExpr>, None, false);
        // A file planned before the filter knows anything prunes nothing.
        let mut early = reader_of(&scan, &path, &meta);
        read_row_groups(&mut early, &meta, &[0, 1]).await;
        settle(&early).await;
        assert!(touched(&superfile.reads(), &meta, 2), "nothing pruned yet");
        drop(early);
        // Once the join's build side fills in `a`'s range (row groups 0 and 1
        // only), a file planned after that prunes with it.
        let kept = (2 * ROWS_PER_GROUP) as i64;
        dynamic
            .update(predicate(&col("a").lt(lit(kept)), schema()))
            .expect("update");
        superfile.clear();
        let mut late = reader_of(&scan, &path, &meta);
        read_row_groups(&mut late, &meta, &[0, 1]).await;
        settle(&late).await;
        assert!(
            !touched(&superfile.reads(), &meta, 2),
            "the filter prunes 2"
        );
        drop(late);
        assert_eq!(budget.used(), 0);
    }
}
