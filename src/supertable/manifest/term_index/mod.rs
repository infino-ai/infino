// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Table-level term index: for every `(column, term)`, the superfiles that
//! contain it, with the term's `df` in each, an upper bound on the score it
//! can reach there, and where its postings sit in that superfile.
//!
//! One artifact answers three questions — *which superfiles hold this term*,
//! *how often it occurs table-wide*, and *where its postings are* — and is
//! looked into, not loaded.
//!
//! **Shape.** A small *root* stays resident: the covered superfiles (postings
//! name them by ordinal) and, per layer, the key range and content hash of
//! every *slice*. A slice is one contiguous range of `field_id \x1F term`
//! keys ([`FieldId::term_key`]; columns are named by id so a rename leaves
//! the index valid),
//! a few MB, holding a front-coded block dictionary (`utils::terms`) over a
//! postings region; a lookup binary-searches the root for the one slice that
//! can hold the key, fetches it, and reads one block. Prefix scans touch one
//! slice or a few adjacent ones. See `format` for the byte layout.
//!
//! **Validity.** A posting is followed only if its superfile is live in the
//! current manifest; postings for removed superfiles are simply ignored. So
//! a removal never invalidates the artifact, and the reference carries
//! forward across every commit. A superfile with no postings in any layer
//! is uncovered and is probed directly.
//!
//! **Content addressing.** Root and slices are named by the blake3 of their
//! bytes (`term-index/root-<hash>.bin`, `term-index/slice-<hash>.bin`), so a
//! write is idempotent, a manifest pins an exact version, and GC keeps every
//! object a manifest inside the safety gap still names.

pub(crate) mod build;
#[cfg(test)]
mod fold_tool;
pub(crate) mod format;
pub(crate) mod level_head;
#[cfg(test)]
mod level_head_build_tests;
pub(crate) mod tier;

use std::{
    borrow::Cow,
    cell::Cell,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt, fs,
    future::Future,
    io,
    iter::repeat_n,
    mem,
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering as AtomicOrdering},
    },
    time::{Duration, Instant},
};

#[cfg(test)]
use build::merge_layers;
pub(crate) use build::{
    BuildPolicy, BuiltBytes, Contribution, ContributionWriter, HEAD_DEPTH, HEAD_DEPTH_MAX,
    HeadSink, LazyScoring, ScoringSource, SliceFile, SliceSource, SuperfileScoring, build_onto,
    scratch_dir, tier_path,
};
#[cfg(test)]
pub(crate) use build::{
    Built, build, contribution_heads, contribution_keys, first_contribution_difference,
};
use build::{
    BuiltLayer, MERGE_RANGE_MIN_BYTES, SLICE_TARGET_BYTES, build_layer, merge_layers_into,
    rebase_run,
};
use bytes::Bytes;
use format::{Layer, SliceHeader, SliceIndex, SliceRef};
pub(crate) use format::{Location, Posting, Root, Run, Slice, legacy_bound_as_key};
use futures::{StreamExt, TryStreamExt, future::try_join_all, stream};
use level_head::decode_segment;
pub(crate) use level_head::{BucketMaxTf, LevelBlock, LevelRef};
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustc_hash::FxHashSet;
use tempfile::TempDir;
use thiserror::Error;
pub(crate) use tier::{BLOCK_ENTRIES, ColumnScoring, TierChunkRef, TierDirectory, TierEntry};
use tokio::{
    fs as async_fs,
    io::AsyncWriteExt,
    join,
    runtime::Handle,
    select,
    sync::{
        Notify, OnceCell, Semaphore, SemaphorePermit,
        mpsc::{UnboundedReceiver, unbounded_channel},
    },
    task,
    task::JoinSet,
    try_join,
};
use tracing::{Instrument, debug, warn};
use uuid::Uuid;

use crate::{
    runtime_bridge::run_on_pool,
    runtime_metrics::rss::available_memory_bytes,
    storage::{StorageError, StorageProvider, permission_denied_in_chain},
    superfile::{
        FtsError,
        fts::{
            bm25::BOUND_ROUNDING_SLACK,
            fuzzy_term::{FuzzyTerm, FuzzyWalker},
            json_path::listed_in_term_index,
            reader::BoolMode,
        },
        lazy_source::RangeCoalescePlan,
    },
    supertable::{
        error::QueryError,
        manifest::{
            ManifestSnapshot, RoutingRef, SuperfileEntry, disk_cache::MetadataDiskCache,
            part::ContentHash,
        },
        optimize::compact::MERGE_MEMORY_RESERVE_PERCENT,
        query::prune::PruneLeaf,
        schema::FieldId,
        writer,
    },
    utils::{disk::disk_space, trace::detail_span},
};

/// Object-store directory prefix for term-index objects, sibling to the
/// superfile data and manifest-parts prefixes.
pub(crate) const STORAGE_PREFIX: &str = "term-index/";

/// How long a retry trusts its own uploads before [`refresh_old_copies`] checks them. Longer than
/// [`writer::REUSABLE_COPY_AGE`], so a commit that waits its turn does not upload its layer
/// twice. Short enough to leave the commit about half of the reclaim grace to land.
const LAYER_RECHECK_AGE: Duration = Duration::from_secs(2 * 60);

/// Bytes of slices kept resident per table, whole or as block indexes,
/// least recently used first out: about 64 whole slices, or the block
/// indexes of thousands. Tier chunks and head levels each get a budget this
/// size too, so a table holds up to three times this.
const RESIDENT_SLICE_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// Most bytes one ranged read of a tier takes: a term's chunks lie back to
/// back in the tier object and a merge wants them all, so a miss reads a
/// run of them at once; a longer run is read in pieces this big.
const TIER_READ_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// A stored bound is exact, but a ceiling reaches the query through a
/// handful of roundings — the idf ratio, its product with the bound, a
/// phrase's idf recovery — that the score itself does not go through, so
/// the two can differ by a few ulps in either direction. A ceiling an ulp
/// below a real score would skip the superfile holding it; widening by
/// this factor keeps every ceiling an upper bound and prunes no less in
/// practice.
const CEILING_SLACK: f32 = 1.0 + BOUND_ROUNDING_SLACK;

/// Relative error, in units of `f32::EPSILON` per summed term, by which two
/// sums of the same non-negative terms in different orders can differ. A
/// ceiling adds its terms in index order while a kernel adds the scores in
/// cursor order, so the ceiling widens by this much per term it sums.
const REASSOCIATION_ULPS_PER_TERM: f32 = 2.0;

/// Decoded posting runs kept per loaded index, keyed by `column \x1F term`.
/// A ranked query asks for the same term's postings several times — to
/// choose parts, to select superfiles, for ceilings, for locations — and
/// the second and later asks are answered here without reopening a slice.
/// Runs are small (one posting per containing superfile), so this is a
/// count bound, not a byte budget.
const RESIDENT_RUNS: usize = 4096;

/// Whole slices over [`SMALL_SLICE_BYTES`] one batched lookup reads at once,
/// from local disk or the object store. Each is hashed on a blocking thread
/// and held until its terms are decoded. A small slice is one short request,
/// so it waits for a request turn instead.
const WHOLE_SLICES_AT_ONCE: usize = 8;

/// Room per whole slice beyond the target size. A build cuts a slice by its
/// runs, dictionary and block index, so the header and the checks take it a
/// little over. A slice of one run longer than the target is bigger still,
/// and its read takes the whole budget.
const SLICE_OVERSHOOT_BYTES: usize = SLICE_TARGET_BYTES / 8;

/// Slice bytes one batched lookup holds at once: a ranged read until it is
/// decoded, a whole slice until its terms are decoded.
const SLICE_FETCH_BUDGET_BYTES: u32 =
    (WHOLE_SLICES_AT_ONCE * (SLICE_TARGET_BYTES + SLICE_OVERSHOOT_BYTES)) as u32;

/// Requests one batched lookup has in flight at once: ranged reads, from
/// local disk or the object store, and whole reads of small slices. Pieces
/// are small, so the byte budget alone would allow thousands.
const SLICE_REQUESTS_AT_ONCE: usize = 64;

/// Slices one table reads whole at once in the background, after reading
/// them by range, to keep them resident and, with a disk cache, on local
/// disk. As many as one lookup reads whole at once.
const SLICE_PROMOTION_CONCURRENCY: usize = WHOLE_SLICES_AT_ONCE;

/// Slices one batched lookup works on at once. A slice read by range holds
/// a few small pieces, so far more fit than whole slices; [`FetchBudget`]
/// bounds what they read.
const SLICE_LOOKUP_CONCURRENCY: usize = 64;

/// A checked slice this small is read whole, in one request. By range it
/// would take one request for its header and block index, and one or two
/// more for its blocks and runs.
const SMALL_SLICE_BYTES: u64 = 256 * 1024;

/// Small objects [`fetch_to_use`] saves to the local disk at once without
/// their readers waiting: at most this many times [`SMALL_SLICE_BYTES`] held
/// for it, 16 MiB.
const BACKGROUND_SAVES: usize = 64;

/// The turns of [`BACKGROUND_SAVES`], shared by every table of the process.
static BACKGROUND_SAVE_TURNS: Semaphore = Semaphore::const_new(BACKGROUND_SAVES);

/// Most slices remembered in each of `read_whole` and `unpromotable`
/// ([`TierChunks`]), at about 100 bytes each, so about 6 MiB per set when
/// full.
const READ_WHOLE_SLICES: usize = 1 << 16;

/// Most bytes of slice block indexes [`TermIndex::preload_block_indexes`] reads at open: an
/// eighth of the resident budget they are kept under, so a table whose indexes are larger than
/// that leaves them to the lookups that need them rather than crowd out what the lookups keep.
const PRELOADED_INDEX_MAX_BYTES: u64 = (RESIDENT_SLICE_BUDGET_BYTES / 8) as u64;

/// Rounds of [`SLICE_REQUESTS_AT_ONCE`] reads [`TermIndex::preload_block_indexes`] may take at open.
const PRELOADED_INDEX_ROUNDS: usize = 4;

/// Most slices whose block indexes [`TermIndex::preload_block_indexes`] reads at open:
/// [`PRELOADED_INDEX_ROUNDS`] rounds of [`SLICE_REQUESTS_AT_ONCE`] reads. Every cold lookup through
/// a slice whose index is not read reads it first, a round trip before its blocks: on a table of a
/// hundred and fifty slices, each first query paid that round for every slice its terms fell in.
/// An open of such a table now reads them all, a few round trips once. A table with more leaves
/// them to the lookups that need them, as one with more bytes of them does, so an open costs at
/// most a few rounds of reads however many slices the table has.
const PRELOADED_INDEX_MAX_SLICES: usize = SLICE_REQUESTS_AT_ONCE * PRELOADED_INDEX_ROUNDS;

/// Most bytes of a term's head one read takes: the level a query asks for
/// and the levels stored after it, while they all fit. Levels grow eightfold,
/// so this holds the first four of a common term's head (about 110 KiB) and
/// spares a query reading down to them three round trips; a deeper level is
/// read on its own when a query reaches it.
const HEAD_LEVELS_READ_BYTES: u64 = 128 * 1024;

/// Largest span of runs a lookup reads beside the dictionary block that
/// holds them, rather than after it. A block's terms' runs of a few hundred
/// bytes each span a few tens of KiB, which one request reads in about the
/// time of its first byte. The span is read before the lookup knows whether
/// its term is in the block, and whole though it wants one run, so this also
/// bounds what a lookup reads for nothing; a block holding a long run is read
/// first, and the term's run alone after it.
const BLOCK_RUNS_READ_MAX_BYTES: u64 = 64 * 1024;

/// A prefix walk reads a slice by range when the prefix's blocks are at most one part in this
/// many of the slice's bytes: past that, the two ranged rounds (blocks, then runs) cost more than
/// reading the slice whole saves.
const PREFIX_RANGED_MAX_SHARE: u64 = 2;

/// Largest gap between two pieces of a slice that one read spans. Reading
/// 256 KiB more costs less than the first byte of another request, so
/// neighbouring terms share a read.
const SLICE_READ_MERGE_GAP_BYTES: usize = 256 * 1024;

/// Most bytes a merged read of a slice fetches beyond the pieces it serves.
const SLICE_READ_MERGE_OVERFETCH_BYTES: usize = 1024 * 1024;

/// Objects a merge downloads at once. A rebuild at a billion documents
/// reads over a hundred gigabytes of slices and tier objects, and at eight
/// in flight the transfer ran at a fraction of the host's bandwidth; at
/// sixteen a fold of fifty layers still spent four seconds awaiting reads
/// for every second it merged, with 3,600 ranged reads of 80 ms each. The
/// client keeps far more warm connections than this. Each task holds one
/// object at a time, so this many of the largest tier object bounds the
/// transfer's memory.
pub(crate) const LAYER_FETCH_CONCURRENCY: usize = 64;

/// Objects of one kind a build writes at once; the write-side twin of
/// [`LAYER_FETCH_CONCURRENCY`]. A build writes its tier objects and its
/// slices side by side, so twice this many are in flight in all, and twice
/// this many of the largest bound the upload's memory: a spilled object is
/// read back only as its upload starts. At sixteen, a fold's four hundred
/// slices and as many tier objects took half a minute of 400 ms PUTs,
/// longer than the merge that made them. At 64, an optimize's final layer
/// of 10 GB in 1,088 objects spent its last second and a half with a
/// handful of large PUTs in flight; at 128 the wave is shorter by that.
const SLICE_WRITE_CONCURRENCY: usize = 2 * LAYER_FETCH_CONCURRENCY;

/// Fan-out of the tiered fold a commit applies to its root's layers (see
/// [`tail_folds`]). A lookup opens one slice per layer, so a root that only
/// ever appended would cost one slice per commit since the last optimize;
/// folding every run of this many layers of one size level into one keeps
/// fewer than this many per level, a logarithmic number in all, while a
/// commit pays a fold only once per this many commits at each level. Eight
/// keeps a 200-commit root to about twenty layers and a 10k-commit root to
/// about forty.
const FOLD_FAN_OUT: usize = 8;

/// Memory a fold holds per input layer and key range: a tier read window
/// and a decoded batch of terms, with room for long runs in merged layers.
const FOLD_CURSOR_BYTES: u64 = 2 * 1024 * 1024;

/// Memory each key range of a fold holds besides its cursors: the slice and
/// tier it is writing, and a batch of entries being encoded.
const FOLD_RANGE_BYTES: u64 = 64 * 1024 * 1024;

/// Key ranges an optimize fold cuts per merge thread.
pub(crate) const FOLD_RANGES_PER_THREAD: usize = 4;

/// Memory a fold holds whatever its shape: the key marks it cuts ranges at,
/// the objects being downloaded, and those uploading beside its merge.
const FOLD_FIXED_BYTES: u64 = 1536 * 1024 * 1024;

/// Memory an optimize fold is planned in when the host reports none.
const FOLD_FALLBACK_MEMORY_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Cursors an optimize fold opens at most when the host reports no limit
/// on open files or mappings: each holds a tier file and a mapped slice.
const FOLD_FALLBACK_CURSORS: usize = 16 * 1024;

/// Share of the process's open-file and mapping limits one fold's cursors
/// may take, so queries and writes running beside it keep theirs.
const FOLD_CURSOR_LIMIT_SHARE: usize = 4;

/// Layers one optimize fold of a run reads at most: the merge keeps its
/// speed per byte up to about this many and slows past it.
const FOLD_LAYERS_MAX: usize = 512;

/// Layers a fold aims to read before it narrows its key ranges, so a tight
/// budget still folds in a few passes.
const FOLD_LAYERS_TARGET: usize = 64;

/// Layers, read or dropped unread, one optimize run spans at most: bounds
/// the planner's scan of a root of many dead layers.
const FOLD_RUN_LAYERS_MAX: usize = FOLD_LAYERS_MAX * FOLD_FAN_OUT;

/// What a fold's fixed costs (its root publish and object round trips)
/// weigh against the bytes it reads, when optimize picks between runs.
const FOLD_OVERHEAD_BYTES: u64 = 1024 * 1024 * 1024;

/// Thousandths in one: the unit local bytes per slice byte are measured in.
const THOUSANDTHS: u64 = 1000;

/// Local bytes per slice byte assumed for a fold's inputs, in thousandths,
/// until a fold of the call has measured them: tier objects run up to a few
/// times their slices.
const FOLD_DISK_PER_SLICE_MILLI: u64 = 4_000;

/// Share of the scratch filesystem left free under every fold, as a divisor.
const SCRATCH_FLOOR_DIVISOR: u64 = 10;

/// Folds [`output_reread`] simulates at most.
const REREAD_LOOKAHEAD_FOLDS: usize = 256;

/// New objects past which [`check_objects`] lists the index's objects once
/// rather than asking about each: a listing page answers for a thousand.
const CHECK_LIST_MIN_OBJECTS: usize = 2048;

/// How far below the largest layer of a fold's group a layer may lie and
/// still fold with it, in levels, a level being a factor of [`FOLD_FAN_OUT`]
/// in size. Three quarters of a level, the span Lucene's LogMergePolicy
/// groups its levels by: a fold of [`FOLD_FAN_OUT`] layers of one size
/// lands a whole level up, past the span, so it does not fold again with the
/// group it came from.
const FOLD_LEVEL_SPAN: f64 = 0.75;

/// Errors from building, storing or reading the term index.
#[derive(Debug, Error)]
pub enum TermIndexError {
    /// Object storage failed.
    #[error("term-index storage error: {0}")]
    Storage(StorageError),
    /// Bytes did not parse as the layout `format` describes.
    #[error("term-index artifact malformed: {0}")]
    Malformed(String),
    /// The artifact was written in a layout version this engine does not
    /// read. Maintenance rebuilds it from the superfiles.
    #[error(
        "the table's term index ({what}) is at layout version {found} and this engine reads \
         version {expected}; run optimize() or reindex() on the table to rebuild it"
    )]
    UnsupportedVersion {
        what: &'static str,
        found: u32,
        expected: u32,
    },
    /// Fetched bytes do not hash to what the manifest references.
    #[error("term-index artifact hash mismatch")]
    HashMismatch,
    /// The build's inputs were inconsistent.
    #[error("term-index build error: {0}")]
    Build(String),
    /// Opening a superfile to read its terms failed.
    #[error("term-index open: {0}")]
    Open(#[source] QueryError),
    /// Reading a superfile's dictionary failed; `what` names the read.
    #[error("term-index {what} failed: {source}")]
    Read {
        what: &'static str,
        source: FtsError,
    },
    /// A spill file could not be written or read.
    #[error("term-index spill I/O: {0}")]
    Io(#[from] io::Error),
}

impl From<StorageError> for TermIndexError {
    fn from(e: StorageError) -> Self {
        Self::Storage(e)
    }
}

impl TermIndexError {
    /// True when the backend refused the credentials in use.
    pub(crate) fn is_permission_denied(&self) -> bool {
        match self {
            Self::Storage(e) => e.is_permission_denied(),
            Self::Open(e) => e.is_permission_denied(),
            other => permission_denied_in_chain(other),
        }
    }

    /// Whether the object will never load as it is: absent, unparseable,
    /// not the bytes its hash promises, or in a layout this engine no
    /// longer reads. Only these are repaired by rebuilding; a commit that
    /// meets any other failure keeps the reference and waits.
    pub(crate) fn calls_for_rebuild(&self) -> bool {
        self.as_permanent().is_some()
    }

    /// Whether the object is gone from storage.
    pub(crate) fn is_not_found(&self) -> bool {
        matches!(self, Self::Storage(StorageError::NotFound { .. }))
    }

    /// Whether the artifact is in a layout this engine no longer reads.
    pub(crate) fn is_unsupported_version(&self) -> bool {
        matches!(self, Self::UnsupportedVersion { .. })
    }

    /// This error as a [`PermanentLoadFailure`], when it is one.
    pub(crate) fn as_permanent(&self) -> Option<PermanentLoadFailure> {
        match self {
            Self::Storage(StorageError::NotFound { uri }) => {
                Some(PermanentLoadFailure::NotFound(uri.clone()))
            }
            Self::Malformed(m) => Some(PermanentLoadFailure::Malformed(m.clone())),
            Self::UnsupportedVersion {
                what,
                found,
                expected,
            } => Some(PermanentLoadFailure::UnsupportedVersion {
                what,
                found: *found,
                expected: *expected,
            }),
            Self::HashMismatch => Some(PermanentLoadFailure::HashMismatch),
            _ => None,
        }
    }
}

/// A load failure that every later attempt would repeat: the object is
/// absent, unparseable, not the bytes its hash promises, or in a layout this
/// engine no longer reads. Kept so a broken root is fetched once per
/// handle.
#[derive(Debug, Clone)]
pub(crate) enum PermanentLoadFailure {
    NotFound(String),
    Malformed(String),
    UnsupportedVersion {
        what: &'static str,
        found: u32,
        expected: u32,
    },
    HashMismatch,
}

impl From<PermanentLoadFailure> for TermIndexError {
    fn from(f: PermanentLoadFailure) -> Self {
        match f {
            PermanentLoadFailure::NotFound(uri) => Self::Storage(StorageError::NotFound { uri }),
            PermanentLoadFailure::Malformed(m) => Self::Malformed(m),
            PermanentLoadFailure::UnsupportedVersion {
                what,
                found,
                expected,
            } => Self::UnsupportedVersion {
                what,
                found,
                expected,
            },
            PermanentLoadFailure::HashMismatch => Self::HashMismatch,
        }
    }
}

fn object_uri(kind: &str, hash: &ContentHash) -> String {
    format!("{STORAGE_PREFIX}{kind}-{}.bin", hash.to_hex())
}

/// Storage URI of the slice with this content hash.
pub(crate) fn slice_uri(hash: &ContentHash) -> String {
    object_uri("slice", hash)
}

/// The term-index objects reads through one handle found gone from storage,
/// by URI. Every root a commit writes after such a read still names the
/// object (it carries the layers before it), so a handle that knew it only
/// per root failed the first read of every new root. Objects are named by
/// their bytes, and a rebuild can store one again under the same name, so
/// this is a hint checked against storage, never a verdict.
#[derive(Clone, Default)]
pub(crate) struct GoneObjects(Arc<Mutex<HashSet<String>>>);

impl GoneObjects {
    fn set(&self) -> MutexGuard<'_, HashSet<String>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Record that a read found `uri` gone.
    pub(crate) fn note(&self, uri: &str) {
        self.set().insert(uri.to_owned());
    }

    /// The first object `root` names that a read found gone and storage
    /// still does not hold. One storage holds again is forgotten. Asks
    /// storage only about objects a read found gone, so it costs nothing
    /// while none has been.
    pub(crate) async fn still_gone(
        &self,
        storage: &dyn StorageProvider,
        root: &Root,
    ) -> Result<Option<String>, TermIndexError> {
        let named: Vec<String> = {
            let set = self.set();
            if set.is_empty() {
                return Ok(None);
            }
            object_uris(root).filter(|uri| set.contains(uri)).collect()
        };
        for uri in named {
            match storage.head(&uri).await {
                Ok(_) => {
                    self.set().remove(&uri);
                }
                Err(StorageError::NotFound { .. }) => return Ok(Some(uri)),
                Err(error) => return Err(error.into()),
            }
        }
        Ok(None)
    }

    /// Drop from `seen` the objects a read found gone, so the check that
    /// trusts `seen` asks storage about them again (see [`check_objects`]).
    pub(crate) fn forget_seen(&self, seen: &Mutex<HashSet<ContentHash>>) {
        forget_seen_objects(seen, self.set().iter());
    }
}

/// Drop from `seen` the slices and tier objects among `uris`, so the check that trusts `seen`
/// asks storage about them again (see [`check_objects`]). The rest of `seen` stays trusted.
pub(crate) fn forget_seen_objects<'a>(
    seen: &Mutex<HashSet<ContentHash>>,
    uris: impl IntoIterator<Item = &'a String>,
) {
    let hashes: HashSet<ContentHash> = uris
        .into_iter()
        .filter_map(|uri| object_hash(uri))
        .collect();
    if hashes.is_empty() {
        return;
    }
    seen.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|hash| !hashes.contains(hash));
}

/// The content hash a slice or tier object's URI names, or `None` for any other URI.
fn object_hash(uri: &str) -> Option<ContentHash> {
    let (stem, _extension) = uri.rsplit_once('.')?;
    let (_kind, hex) = stem.rsplit_once('-')?;
    let hash = ContentHash::from_hex(hex)?;
    (slice_uri(&hash) == uri || tier_uri(&hash) == uri).then_some(hash)
}

/// Storage URIs of every slice and tier object `root` names.
pub(crate) fn object_uris(root: &Root) -> impl Iterator<Item = String> + '_ {
    objects(root).map(|(uri, _)| uri)
}

/// [`object_uris`], each with its content hash.
fn objects(root: &Root) -> impl Iterator<Item = (String, ContentHash)> + '_ {
    root.layers
        .iter()
        .flat_map(|layer| &layer.slices)
        .flat_map(|slice| {
            [
                Some((slice_uri(&slice.content_hash), slice.content_hash)),
                slice.tier.as_ref().map(|tier| (tier_uri(tier), *tier)),
            ]
            .into_iter()
            .flatten()
        })
}

/// Storage URI of a slice's tier object with this content hash.
/// One chunk of a tier as a merge reads it: its directory and every
/// block's body, in block order.
pub(crate) struct TierChunkData {
    pub(crate) dir: Arc<TierDirectory>,
    pub(crate) bodies: Vec<Bytes>,
}

impl TierChunkData {
    /// Bytes the chunk holds resident: its bodies (the directory is small
    /// beside them).
    fn weight(data: &Arc<Self>) -> usize {
        data.bodies.iter().map(Bytes::len).sum()
    }
}

/// What a table's term index keeps resident: tier chunks, head levels and
/// slices (whole or as block indexes). All are content-addressed, so the
/// cache is shared across the roots a table goes through. A std mutex:
/// nothing awaits while it is held, and each hold is a few map operations, so
/// an async mutex would only add a scheduler round trip per lookup.
pub(crate) type TierChunkCache = Arc<Mutex<TierChunks>>;

/// The term index's resident objects. Tier chunks a read in flight is about
/// to put here count as resident: a query of a term whose chunks another
/// query is reading waits for that read rather than overlapping its opens.
pub(crate) struct TierChunks {
    resident: Resident<(ContentHash, u64), Arc<TierChunkData>>,
    in_flight: HashSet<(ContentHash, u64)>,
    /// Decoded head levels, keyed by object and the level's offset in it.
    head_levels: Resident<(ContentHash, u64), Arc<Vec<LevelBlock>>>,
    /// Slices by content hash, each whole or as its block index, under one
    /// byte budget. Kept across roots, like tier chunks and head levels.
    slices: Resident<ContentHash, ResidentSlice>,
    /// Checked slices to read whole from now on, because a piece failed its
    /// check. Kept apart from `slices`, so eviction there does not bring back
    /// ranged reads.
    read_whole: Resident<ContentHash, ()>,
    /// Slices being read whole in the background after a read by range.
    promotions: Arc<Promotions>,
    /// Slices whose whole copy failed its hash or is larger than the whole
    /// disk cache, so later ranged reads do not promote them again.
    unpromotable: Resident<ContentHash, ()>,
    /// Slices being read whole from local disk, one read per slice shared by
    /// the lookups racing for it (see [`SharedRead`]).
    disk_reads: SharedReads<Bytes>,
    /// Block indexes being read for the first time, one read per slice shared
    /// the same way.
    index_reads: SharedReads<IndexRead>,
    /// Slices whose block index an open read before any lookup did
    /// ([`TermIndex::preload_block_indexes`]), until a lookup through it has
    /// finished. Such an index is resident without the slice having been asked
    /// for, so the lookups through it until then count as first reads, not
    /// reuses: promotion reads a slice whole only once lookups come back to it.
    /// As many as [`READ_WHOLE_SLICES`], like the sets above.
    preloaded: Resident<ContentHash, ()>,
    /// A slice's terms under a prefix read by range, with their runs, by slice and the prefix's
    /// key: a query that routes by a prefix and then expands it walks the prefix twice, and the
    /// second walk reads nothing. Query data, like the slices kept whole.
    prefix_walks: Resident<(ContentHash, Vec<u8>), PrefixTerms>,
}

/// A slice's terms under a prefix, in key order, each with its run (ordinals relative to the
/// slice's layer).
type PrefixTerms = Arc<Vec<(Vec<u8>, Run)>>;

/// What a slice's terms under a prefix weigh against the resident budget.
fn prefix_terms_weight(terms: &PrefixTerms) -> usize {
    terms
        .iter()
        .map(|(key, run)| key.len() + run.decoded_bytes())
        .sum::<usize>()
        .max(1)
}

impl TierChunks {
    /// Drop what lookups read from the index's data for earlier queries: the
    /// tier chunks, and the slices kept whole (the per-term entries they
    /// hold). The head levels and the slices' block indexes stay, as do the
    /// records of slices that failed a check; a slice an open preloaded the
    /// index of counts as first read again, which it is.
    pub(crate) fn forget_query_data(&mut self) {
        let budget = self.resident.budget;
        self.resident = Resident::new(budget, TierChunkData::weight);
        let whole: Vec<ContentHash> = self
            .slices
            .map
            .iter()
            .filter(|(_, (slice, _))| matches!(slice, ResidentSlice::Whole(_)))
            .map(|(hash, _)| *hash)
            .collect();
        for hash in whole {
            self.slices.remove(&hash);
        }
        let walks = self.prefix_walks.budget;
        self.prefix_walks = Resident::new(walks, prefix_terms_weight);
    }

    /// Bytes of tier chunks kept, of slices kept whole, and of prefix walks read by range, which
    /// [`Self::forget_query_data`] drops.
    #[cfg(test)]
    pub(crate) fn query_data_bytes(&self) -> (usize, usize, usize) {
        let whole: usize = self
            .slices
            .map
            .values()
            .filter_map(|(slice, _)| match slice {
                ResidentSlice::Whole(bytes) => Some(bytes.len().max(1)),
                ResidentSlice::Index(_) => None,
            })
            .sum();
        let walks = self.prefix_walks.total + self.prefix_walks.map.len();
        (self.resident.total + self.resident.map.len(), whole, walks)
    }

    /// The slice `hash` resident whole, if it is.
    fn whole(&mut self, hash: &ContentHash) -> Option<Bytes> {
        match self.slices.get(hash) {
            Some(ResidentSlice::Whole(bytes)) => Some(bytes),
            _ => None,
        }
    }

    /// Keep `bytes` as slice `hash` whole, unless a whole copy is resident
    /// already: then that copy, so lookups racing for the slice hold one.
    /// Returns the copy kept and what left the set, for the caller to free
    /// after releasing the lock.
    fn keep_whole(&mut self, hash: ContentHash, bytes: Bytes) -> (Bytes, Vec<ResidentSlice>) {
        match self.whole(&hash) {
            Some(kept) => (kept, Vec::new()),
            None => (
                bytes.clone(),
                self.slices.replace(hash, ResidentSlice::Whole(bytes)),
            ),
        }
    }

    /// Room the resident set has for slice `hash` whole: its free room, plus
    /// what the slice's block index frees once the whole copy replaces it.
    fn room_for(&self, hash: &ContentHash) -> usize {
        self.slices.room() + self.slices.weight_of(hash)
    }

    /// [`Self::keep_whole`] for a background read: only into free room, never
    /// pushing anything out, so a working set too big for whole copies keeps
    /// its block indexes instead of trading them for whole copies in turn.
    /// Returns what to free after releasing the lock: what it replaced, or the
    /// copy itself when it is not kept.
    fn keep_whole_in_room(&mut self, hash: ContentHash, bytes: Bytes) -> Vec<ResidentSlice> {
        let fits = self.room_for(&hash) >= bytes.len();
        match self.whole(&hash).is_none() && fits {
            true => self.slices.replace(hash, ResidentSlice::Whole(bytes)),
            false => vec![ResidentSlice::Whole(bytes)],
        }
    }
}

/// Reads of one kind in flight, one per slice.
type SharedReads<T> = HashMap<ContentHash, Arc<OnceCell<T>>>;

/// The disk reads in `chunks`, for [`SharedRead::join`].
fn disk_reads(chunks: &mut TierChunks) -> &mut SharedReads<Bytes> {
    &mut chunks.disk_reads
}

/// The block index reads in `chunks`, for [`SharedRead::join`].
fn index_reads(chunks: &mut TierChunks) -> &mut SharedReads<IndexRead> {
    &mut chunks.index_reads
}

/// How a shared first read of a slice's block index ended. A failure is
/// shared too, so the lookups waiting on it fall back at once instead of
/// each trying the read again in turn: as its [`PermanentLoadFailure`], or
/// `None` for one a retry might not repeat.
type IndexRead = Result<Arc<SliceIndex>, Option<PermanentLoadFailure>>;

/// A lookup's place in a shared read of a slice: the lookups racing for the
/// slice join one [`OnceCell`] rather than each reading it.
/// - A read that is cancelled, or fails without recording the failure in the
///   cell, passes to the next waiter.
/// - On drop it takes the read out of its map once the read has ended, or
///   when it was the read's last lookup, so a later lookup reads afresh
///   rather than finding a failed or abandoned read. A lookup that gives up
///   while others wait leaves the read to them and to newcomers.
struct SharedRead<T: 'static> {
    tier_chunks: TierChunkCache,
    hash: ContentHash,
    /// Taken in `drop` while the lock is held, so the count there is exact.
    read: Option<Arc<OnceCell<T>>>,
    reads: fn(&mut TierChunks) -> &mut SharedReads<T>,
}

impl<T> SharedRead<T> {
    /// Join the read of `hash` in flight in `reads`, or start one.
    fn join(
        tier_chunks: &TierChunkCache,
        hash: ContentHash,
        reads: fn(&mut TierChunks) -> &mut SharedReads<T>,
    ) -> Self {
        let read = Arc::clone(
            reads(&mut tier_chunks.lock().expect("tier chunk cache lock"))
                .entry(hash)
                .or_default(),
        );
        SharedRead {
            tier_chunks: Arc::clone(tier_chunks),
            hash,
            read: Some(read),
            reads,
        }
    }

    /// The read the lookups share.
    fn cell(&self) -> &OnceCell<T> {
        self.read.as_deref().expect("invariant: taken only in drop")
    }
}

impl<T> Drop for SharedRead<T> {
    fn drop(&mut self) {
        let Some(read) = self.read.take() else {
            return;
        };
        let mut chunks = self
            .tier_chunks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let reads = (self.reads)(&mut chunks);
        let ours = reads.get(&self.hash).is_some_and(|r| Arc::ptr_eq(r, &read));
        // Lookups join and leave under this lock, so two (the map's and this
        // one's) means no other lookup waits.
        let last = Arc::strong_count(&read) == 2;
        if ours && (read.initialized() || last) {
            reads.remove(&self.hash);
        }
        // Let go before unlocking, so the next lookup to leave counts right.
        drop(read);
    }
}

/// What the resident set keeps of a slice.
#[derive(Clone)]
enum ResidentSlice {
    /// The whole slice, read and hash-checked.
    Whole(Bytes),
    /// A checked slice's block index; a lookup then reads only the term's
    /// block and run.
    Index(Arc<SliceIndex>),
}

/// What the root records of a slice: its length, and where a checked
/// slice's header and block index end. Each is `None` when the root does not
/// record it.
#[derive(Debug, Clone, Copy)]
struct SliceSpan {
    len: Option<u64>,
    index_end: Option<u64>,
}

/// A slice's length when the root records it, else the target size: what a
/// whole read of it is budgeted at.
fn len_or_target(len: Option<u64>) -> u64 {
    len.unwrap_or(SLICE_TARGET_BYTES as u64)
}

impl SliceSpan {
    fn of(slice: &SliceRef) -> Self {
        Self {
            len: (slice.len > 0).then_some(slice.len),
            index_end: (slice.index_end > 0).then_some(slice.index_end),
        }
    }
}

/// The term of index key `key`, past its column's `head` bytes; `None` for
/// a key that is not UTF-8 there.
fn term_of(key: &[u8], head: usize) -> Option<&str> {
    key.get(head..).and_then(|term| str::from_utf8(term).ok())
}

/// The longest whole-character start of `bytes`: a shared prefix of keys
/// can end inside a character.
fn utf8_prefix(bytes: &[u8]) -> &str {
    match str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => str::from_utf8(&bytes[..error.valid_up_to()]).unwrap_or_default(),
    }
}

/// Words [`TermIndex::matching_costs_more`] looks up first; each later step takes twice as many, so
/// a long list still takes few rounds of reads.
const COUNTED_WORDS_AT_FIRST: usize = 256;

/// Terms looked up in one slice from which the lookup runs on the pool: that many take tens of
/// microseconds, more than the hop to a pool thread and back.
const POOLED_LOOKUP_MIN_TERMS: usize = 128;

/// The runs of `keys[i]` for each of `wanted`, by ascending key, in a whole slice's `bytes`. A
/// term the slice lacks is left out.
async fn runs_in(
    bytes: Bytes,
    keys: &Arc<Vec<Vec<u8>>>,
    wanted: Vec<usize>,
    pool: Option<&ThreadPool>,
) -> Result<Vec<(usize, Run)>, TermIndexError> {
    let look_up = |bytes: &[u8], keys: &[Vec<u8>], wanted: Vec<usize>| {
        let asked = wanted.iter().map(|&i| keys[i].as_slice());
        let runs = Slice::open(bytes)?.runs_ascending(asked)?;
        Ok(wanted
            .into_iter()
            .zip(runs)
            .filter_map(|(i, run)| Some((i, run?)))
            .collect())
    };
    if wanted.len() < POOLED_LOOKUP_MIN_TERMS {
        return look_up(&bytes, keys, wanted);
    }
    let keys = Arc::clone(keys);
    run_on_pool(pool, "term-index lookup", move || {
        look_up(&bytes, &keys, wanted)
    })
    .await
    .map_err(|e| TermIndexError::Build(e.to_string()))?
}

/// The terms one batched lookup wants of a slice.
struct WantedOfSlice {
    /// The position of the slice's layer in the root.
    layer: usize,
    tier_object: Option<ContentHash>,
    span: SliceSpan,
    /// Indexes of the terms, by ascending key.
    terms: Vec<usize>,
}

/// Limits on what one batched lookup has in flight: slice bytes, requests
/// (ranged reads, and whole reads of small slices) and whole reads of larger
/// slices. A read takes its bytes first and its turn second. A read holding a
/// turn waits only on its own read, or on another whole read of the same
/// slice from local disk (by another lookup, or by this one for a second
/// layer naming the slice), which already holds every permit it needs. A
/// lookup waiting on another's first read of a block index holds nothing. So
/// the limits cannot deadlock.
struct FetchBudget {
    bytes: Semaphore,
    most_bytes: u32,
    requests: Semaphore,
    wholes: Semaphore,
}

impl FetchBudget {
    fn new(bytes: u32, requests: usize) -> Self {
        Self {
            bytes: Semaphore::new(bytes as usize),
            most_bytes: bytes,
            requests: Semaphore::new(requests),
            wholes: Semaphore::new(WHOLE_SLICES_AT_ONCE),
        }
    }

    /// Hold `len` bytes of the budget, or all of it for a larger read.
    async fn hold(&self, len: u64) -> SemaphorePermit<'_> {
        let permits = len.clamp(1, u64::from(self.most_bytes)) as u32;
        self.bytes
            .acquire_many(permits)
            .await
            .expect("a lookup's budget is never closed")
    }

    /// A turn for one ranged read, or one whole read of a small slice.
    async fn request(&self) -> SemaphorePermit<'_> {
        self.requests
            .acquire()
            .await
            .expect("a lookup's budget is never closed")
    }

    /// A turn to read one whole slice over [`SMALL_SLICE_BYTES`], from local
    /// disk or the object store.
    async fn whole(&self) -> SemaphorePermit<'_> {
        self.wholes
            .acquire()
            .await
            .expect("a lookup's budget is never closed")
    }
}

/// Which slices read by range are then read whole in the background, off
/// the query path, and kept as a whole read keeps them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Promote {
    /// A disk cache is attached: every slice, when the resident set has room
    /// for it ([`TermIndex::promote_slice`]). One not on disk yet is
    /// downloaded and also written there; one on disk is read from there, its
    /// hash checked once. Later lookups then read it from memory.
    Disk,
    /// No disk cache: a slice read by range a second time, while its block
    /// index is still resident, when the resident set has room for it. So a
    /// hot slice ends up whole in memory, as when every slice was read whole,
    /// and the resident budget bounds what stays, whatever the index's size.
    Resident,
    /// None: for a test that counts a lookup's reads without background
    /// ones, and for a table that keeps only metadata between queries, where
    /// a slice read whole and kept would serve later queries' lookups.
    Never,
}

impl Promote {
    /// The rule for a table with the manifest `disk_cache`, or none.
    fn for_cache(disk_cache: Option<&Arc<MetadataDiskCache>>) -> Self {
        match disk_cache {
            Some(_) => Self::Disk,
            None => Self::Resident,
        }
    }
}

/// Slices being read whole in the background, one read per slice, a few at once.
#[derive(Debug)]
struct Promotions {
    queued: Mutex<Queued>,
    permits: Semaphore,
}

/// Slices queued for, or in, a background whole read: each one's length,
/// and their total.
#[derive(Debug, Default)]
struct Queued {
    slices: HashMap<ContentHash, u64>,
    bytes: u64,
}

/// A slice's place in [`Promotions::queued`], given up on drop: when its
/// read ends or is cancelled.
struct Promoting {
    promotions: Arc<Promotions>,
    hash: ContentHash,
}

impl Drop for Promoting {
    fn drop(&mut self) {
        let mut queued = self
            .promotions
            .queued
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(len) = queued.slices.remove(&self.hash) {
            queued.bytes -= len;
        }
    }
}

impl ResidentSlice {
    /// Bytes held resident.
    fn weight(&self) -> usize {
        match self {
            Self::Whole(bytes) => bytes.len(),
            Self::Index(index) => index.weight(),
        }
    }
}

/// Bytes a decoded head level holds resident.
fn head_level_weight(blocks: &Arc<Vec<LevelBlock>>) -> usize {
    blocks
        .iter()
        .map(|b| size_of::<LevelBlock>() + b.entries.len() * size_of::<TierEntry>())
        .sum()
}

/// A tier chunk cache of the resident byte budget.
pub(crate) fn new_tier_chunk_cache() -> TierChunkCache {
    tier_chunk_cache(RESIDENT_SLICE_BUDGET_BYTES)
}

/// A tier chunk cache whose resident sets each hold `budget` bytes.
fn tier_chunk_cache(budget: usize) -> TierChunkCache {
    Arc::new(Mutex::new(TierChunks {
        resident: Resident::new(budget, TierChunkData::weight),
        in_flight: HashSet::new(),
        head_levels: Resident::new(budget, head_level_weight),
        slices: Resident::new(budget, ResidentSlice::weight),
        read_whole: Resident::new(READ_WHOLE_SLICES, |_| 1),
        promotions: Arc::new(Promotions {
            queued: Mutex::new(Queued::default()),
            permits: Semaphore::new(SLICE_PROMOTION_CONCURRENCY),
        }),
        unpromotable: Resident::new(READ_WHOLE_SLICES, |_| 1),
        disk_reads: HashMap::new(),
        index_reads: HashMap::new(),
        preloaded: Resident::new(READ_WHOLE_SLICES, |_| 1),
        prefix_walks: Resident::new(budget, prefix_terms_weight),
    }))
}

pub(crate) fn tier_uri(hash: &ContentHash) -> String {
    object_uri("tier", hash)
}

#[cfg(test)]
async fn put_content_addressed(
    storage: &dyn StorageProvider,
    kind: &str,
    bytes: Vec<u8>,
) -> Result<RoutingRef, TermIndexError> {
    Ok(writer::put_content_addressed(storage, |hash| object_uri(kind, hash), bytes.into()).await?)
}

/// Persist the root; idempotent by content hash. Call after every slice it
/// names is written, so a manifest never references a root whose slices
/// are not all present.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(skip_all, fields(superfiles = root.superfiles.len()))
)]
pub(crate) async fn write_root(
    storage: &dyn StorageProvider,
    root: &Root,
) -> Result<RoutingRef, TermIndexError> {
    RootToWrite::new(root).write(storage).await
}

/// A root encoded but not yet written, with the reference it is written
/// under. Every object it names is already written, so it can be written
/// at the same time as anything else that must land before the pointer
/// swap: a commit writes it beside its manifest list.
pub(crate) struct RootToWrite {
    reference: RoutingRef,
    bytes: Bytes,
}

impl RootToWrite {
    fn new(root: &Root) -> Self {
        let bytes = Bytes::from(root.encode());
        let content_hash = ContentHash::of(&bytes);
        Self {
            reference: RoutingRef {
                uri: object_uri("root", &content_hash),
                content_hash,
            },
            bytes,
        }
    }

    /// The reference a manifest records for this root.
    pub(crate) fn reference(&self) -> &RoutingRef {
        &self.reference
    }

    /// The root as the object its write uploads: its URI and bytes.
    pub(crate) fn object(&self) -> (String, Bytes) {
        (self.reference.uri.clone(), self.bytes.clone())
    }

    /// Write the root; idempotent by content hash.
    pub(crate) async fn write(
        &self,
        storage: &dyn StorageProvider,
    ) -> Result<RoutingRef, TermIndexError> {
        Ok(writer::put_content_fresh(storage, self.reference.clone(), self.bytes.clone()).await?)
    }

    /// Keep the root in `disk_cache` once a manifest naming it is published:
    /// the next commit, and the queries that read this root, find it there
    /// instead of fetching back what this process just wrote. Not before, so
    /// a commit that loses its swap does not cache a root nothing reads.
    pub(crate) async fn keep_in(self, disk_cache: &Arc<MetadataDiskCache>) {
        disk_cache
            .put(self.reference.content_hash, self.bytes)
            .await;
    }
}

/// Persist every slice of a build; idempotent by content hash.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(skip_all, fields(slices = slices.len()))
)]
pub(crate) async fn write_slices(
    storage: &Arc<dyn StorageProvider>,
    slices: Vec<(ContentHash, BuiltBytes)>,
) -> Result<(), TermIndexError> {
    write_objects(storage, "slice", slices).await
}

/// Persist every tier chunk and tier list of a build; idempotent by
/// content hash. Written before the slices that name them, like slices
/// before the root.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(skip_all, fields(tiers = tiers.len()))
)]
pub(crate) async fn write_tiers(
    storage: &Arc<dyn StorageProvider>,
    tiers: Vec<(ContentHash, BuiltBytes)>,
) -> Result<(), TermIndexError> {
    write_objects(storage, "tier", tiers).await
}

/// Persist a build's tier objects and slices side by side. A slice names
/// its tier object and the root names the slices, and the root is written
/// only after both, so nothing reads either before it is durable; one
/// kind after the other was two serial rounds of small PUTs.
async fn write_tiers_and_slices(
    storage: &Arc<dyn StorageProvider>,
    tiers: Vec<(ContentHash, BuiltBytes)>,
    slices: Vec<(ContentHash, BuiltBytes)>,
) -> Result<(), TermIndexError> {
    try_join!(write_tiers(storage, tiers), write_slices(storage, slices))?;
    Ok(())
}

async fn write_objects(
    storage: &Arc<dyn StorageProvider>,
    kind: &'static str,
    mut objects: Vec<(ContentHash, BuiltBytes)>,
) -> Result<(), TermIndexError> {
    // Largest first. A tier object for a common term is a thousand times
    // the size of one for a rare term, and one PUT moves bytes over one
    // connection, so the wave ends when its last large object does: a
    // large object started in the final round stretched the wave by its
    // whole upload while the other slots sat empty. Started first, the
    // large ones run the whole wave and the small ones fill in around them.
    objects.sort_by_key(|(_, built)| Reverse(built.len()));
    let jobs = objects
        .into_iter()
        .map(|(hash, built)| put_built(Arc::clone(storage), kind, hash, built, false));
    run_bounded(SLICE_WRITE_CONCURRENCY, "object write", jobs).await
}

/// The most slice bytes one fold may read so that its inputs fit the free
/// space of the filesystem holding `dir` above a tenth of it, at the local
/// bytes per slice byte `measured` holds. `held` bytes already on that disk,
/// which a fold reads in place, count as room. `None` when the filesystem
/// cannot be read.
pub(crate) fn fold_disk_bound(dir: &Path, measured: &AtomicU64, held: u64) -> Option<u64> {
    let (free, total) = disk_space(dir)?;
    Some(disk_bound(
        free,
        total,
        measured.load(AtomicOrdering::Relaxed),
        held,
    ))
}

/// Local bytes per slice byte, in thousandths, for a measured `milli`:
/// [`FOLD_DISK_PER_SLICE_MILLI`] while none is measured (zero), and never
/// under one local byte per slice byte.
fn local_per_slice_milli(milli: u64) -> u64 {
    match milli {
        0 => FOLD_DISK_PER_SLICE_MILLI,
        milli => milli.max(THOUSANDTHS),
    }
}

/// [`fold_disk_bound`] for `free` of `total` bytes, a measured `milli`
/// local bytes per slice byte (zero meaning none measured yet) and `held`
/// bytes a fold reads in place.
fn disk_bound(free: u64, total: u64, milli: u64, held: u64) -> u64 {
    let room = free
        .saturating_add(held)
        .saturating_sub(total / SCRATCH_FLOOR_DIVISOR);
    let per_slice = local_per_slice_milli(milli);
    room.saturating_mul(THOUSANDTHS) / per_slice
}

/// Delete every object kept in `dir`, all of which storage still holds, so
/// a fold short of room has it; a later fold fetches what it needs. The
/// bytes freed.
pub(crate) fn evict_kept(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let meta = entry.metadata().ok().filter(|meta| meta.is_file())?;
            fs::remove_file(entry.path()).ok().map(|()| meta.len())
        })
        .sum()
}

/// Store one built object of `kind`, reading it back from disk when it
/// was spilled. A spilled file goes once stored, so its pages are dropped
/// before they are written back to the disk. A stored copy of an object the
/// current root names (`named`) is reused whatever its age: a commit that
/// drops it moves the pointer, so this publish cannot land on it.
async fn put_built(
    storage: Arc<dyn StorageProvider>,
    kind: &'static str,
    hash: ContentHash,
    built: BuiltBytes,
    named: bool,
) -> Result<(), TermIndexError> {
    let (bytes, spilled) = match built {
        BuiltBytes::Resident(bytes) => (bytes, None),
        BuiltBytes::Spilled { path, .. } => (async_fs::read(&path).await?, Some(path)),
    };
    let content_hash = ContentHash::of(&bytes);
    debug_assert_eq!(content_hash, hash);
    let uri = object_uri(kind, &content_hash);
    let reference = RoutingRef { uri, content_hash };
    match named {
        true => writer::put_content_at(storage.as_ref(), reference, bytes.into()).await?,
        false => writer::put_content_fresh(storage.as_ref(), reference, bytes.into()).await?,
    };
    if let Some(path) = spilled {
        let _ = async_fs::remove_file(path).await;
    }
    Ok(())
}

/// Store the objects a merge or a build hands over as it cuts them, at most the tier
/// and slice waves of [`write_tiers_and_slices`] at once. `named` holds the
/// objects the current root names (see [`put_built`]). The first
/// error stops the uploads still running and closes the stream.
async fn upload_objects(
    storage: Arc<dyn StorageProvider>,
    mut objects: UnboundedReceiver<(&'static str, ContentHash, BuiltBytes)>,
    reuse: Option<PathBuf>,
    tier_lens: Arc<Mutex<HashMap<ContentHash, u64>>>,
    named: HashSet<ContentHash>,
) -> Result<(), TermIndexError> {
    let mut running: JoinSet<Result<(), TermIndexError>> = JoinSet::new();
    let outcome = async {
        loop {
            // A finished put is looked at before the next object, so a
            // failure ends the upload and the merge's next send sees it.
            let next = select! {
                biased;
                Some(joined) = running.join_next(), if !running.is_empty() => {
                    joined.map_err(|e| TermIndexError::Build(format!("object write: {e}")))??;
                    continue;
                }
                next = objects.recv() => next,
            };
            let Some((kind, hash, built)) = next else {
                break;
            };
            while running.len() >= 2 * SLICE_WRITE_CONCURRENCY {
                join_one(&mut running, "object write").await?;
            }
            if kind == "tier" {
                tier_lens
                    .lock()
                    .expect("tier lengths")
                    .insert(hash, built.len() as u64);
            }
            let kept = match (&reuse, &built) {
                (Some(reuse), BuiltBytes::Spilled { path, .. }) => path
                    .file_name()
                    .map(|name| (path.clone(), reuse.join(name))),
                _ => None,
            };
            let storage = Arc::clone(&storage);
            let is_named = named.contains(&hash);
            running.spawn(async move {
                // Linked before the put: the put drops the object's last
                // hold on its spill directory, which then goes.
                if let Some((from, to)) = kept {
                    let _ = async_fs::hard_link(from, to).await;
                }
                put_built(storage, kind, hash, built, is_named).await
            });
        }
        while !running.is_empty() {
            join_one(&mut running, "object write").await?;
        }
        Ok(())
    }
    .await;
    if outcome.is_err() {
        running.shutdown().await;
    }
    outcome
}

/// Build a layer and upload its tier objects and slices as its key ranges
/// cut them, rather than all of them after the last range: the uploads of
/// what is cut early run beside the ranges still building. An optimize's
/// final layer built for 4.6 s and then uploaded for 5 more; streamed, the
/// upload ends 2.6 s after the build.
///
/// The build is synchronous and takes seconds, so a caller running as a
/// task hands it to a blocking thread rather than hold a runtime worker
/// that queries and uploads share; it runs in place when the caller blocks
/// on this future from its own thread, where no worker waits under it.
/// Either way it runs off the build pool's threads, so it waits for its
/// own ranges and nothing else (see `run_ranges`). [`upload_objects`] runs
/// on the runtime's workers and takes each object as it is cut; the built
/// layer keeps its own handles on them, as a reserved layer must. The root
/// is written by the caller only after every upload here has landed.
async fn build_and_write_layer(
    storage: &Arc<dyn StorageProvider>,
    contributions: &[Contribution],
    policy: &BuildPolicy,
) -> Result<BuiltLayer, TermIndexError> {
    let (sink, objects) = unbounded_channel();
    let uploads = task::spawn(upload_objects(
        Arc::clone(storage),
        objects,
        None,
        Arc::default(),
        HashSet::new(),
    ));
    let span = detail_span!(
        "term_index.build_layer",
        inputs = contributions.len(),
        bytes = tracing::field::Empty,
        ranges = tracing::field::Empty,
    );
    // The sink goes with the build, which closes the uploader's stream.
    let built = match task::try_id() {
        None => span.in_scope(move || build_layer(contributions, policy, Some(&sink))),
        Some(_) => {
            let contributions = contributions.to_vec();
            let policy = policy.clone();
            task::spawn_blocking(move || {
                span.in_scope(|| build_layer(&contributions, &policy, Some(&sink)))
            })
            .await
            .unwrap_or_else(|e| Err(TermIndexError::Build(format!("term-index build: {e}"))))
        }
    };
    let uploaded = uploads.await;
    // An upload that failed first is the cause; the build saw only a closed sink.
    uploaded.map_err(|e| TermIndexError::Build(format!("term-index upload: {e}")))??;
    built
}

/// Run `jobs` as spawned tasks, at most `limit` at once, so they spread
/// over the runtime's workers: polled from the one thread that blocks on
/// a merge's future, as a stream of them would be, they moved bytes at
/// half the rate. The first error ends the run: no further job starts and
/// the tasks still running are stopped before it returns, so none writes
/// into a scratch directory the caller is about to remove.
async fn run_bounded<I, F>(limit: usize, what: &'static str, jobs: I) -> Result<(), TermIndexError>
where
    I: IntoIterator<Item = F>,
    F: Future<Output = Result<(), TermIndexError>> + Send + 'static,
{
    let mut running: JoinSet<Result<(), TermIndexError>> = JoinSet::new();
    let outcome = async {
        for job in jobs {
            while running.len() >= limit {
                join_one(&mut running, what).await?;
            }
            running.spawn(job);
        }
        while !running.is_empty() {
            join_one(&mut running, what).await?;
        }
        Ok(())
    }
    .await;
    if outcome.is_err() {
        running.shutdown().await;
    }
    outcome
}

/// Wait for one task of `running` and surface its result; a task that
/// panicked is reported as a build error.
async fn join_one(
    running: &mut JoinSet<Result<(), TermIndexError>>,
    what: &'static str,
) -> Result<(), TermIndexError> {
    match running.join_next().await {
        Some(Ok(result)) => result,
        Some(Err(e)) => Err(TermIndexError::Build(format!("{what}: {e}"))),
        None => Ok(()),
    }
}

/// Write one fetched object to `path` through the runtime's file I/O,
/// chunk by chunk, so a task stopped by `run_bounded` stops between
/// chunks rather than finishing the write on a blocking thread after the
/// caller has removed the directory. `write_all` hands the bytes over in
/// pieces; nothing copies the object whole first.
async fn write_object(path: PathBuf, bytes: Bytes) -> Result<(), TermIndexError> {
    let mut file = async_fs::File::create(&path).await?;
    file.write_all(&bytes).await?;
    file.flush().await?;
    Ok(())
}

/// Persist a finished build — slices first, then the root — and return
/// the root's reference for the manifest.
#[cfg(test)]
pub(crate) async fn write_built(
    storage: &Arc<dyn StorageProvider>,
    built: Built,
) -> Result<RoutingRef, TermIndexError> {
    write_tiers_and_slices(storage, built.tiers, built.slices).await?;
    write_root(storage.as_ref(), &built.root).await
}

/// [`prepare_delta`] with its root written, for a test that publishes a
/// layer on its own.
#[cfg(test)]
pub(crate) async fn append_delta(
    storage: &Arc<dyn StorageProvider>,
    prior: Option<Root>,
    contributions: &[Contribution],
    policy: &BuildPolicy,
    pool: Option<&ThreadPool>,
) -> Result<RoutingRef, TermIndexError> {
    prepare_delta(storage, prior, contributions, policy, pool)
        .await?
        .write(storage.as_ref())
        .await
}

/// Prepare this commit's superfiles as a delta layer appended to `prior`
/// (the root the current manifest references, or none): write the new
/// slices and fold a new root naming the prior layers plus this one, but
/// do not write it. A commit writes the root beside its manifest list, both
/// before the pointer swap that publishes them. Ordinals continue from the
/// prior root's superfile count, so earlier postings keep their meaning.
/// Content-addressed throughout: a retry after a lost CAS re-derives the
/// same slice hashes and re-PUTs them as no-ops. A fold the root's layers
/// call for merges on `pool` ([`fold_for_publish`]).
pub(crate) async fn prepare_delta(
    storage: &Arc<dyn StorageProvider>,
    prior: Option<Root>,
    contributions: &[Contribution],
    policy: &BuildPolicy,
    pool: Option<&ThreadPool>,
) -> Result<RootToWrite, TermIndexError> {
    let prior = prior.unwrap_or_default();
    let named = prior.layers.len();
    let built = build_onto(prior, contributions, policy)?;
    write_tiers_and_slices(storage, built.tiers, built.slices).await?;
    Ok(fold_for_publish(storage, built.root, named, policy, pool).await)
}

/// A delta layer built and written once, numbered from the length of the
/// root it was built against. A commit that loses its race to a commit
/// that left the root's list as it was appends the same layer to the
/// winner's root; the layer stores its ordinals relative to a base the
/// root gives it when it is placed, so a longer list only places it
/// further along. The root is never padded on its account.
pub(crate) struct ReservedLayer {
    superfiles: Vec<Uuid>,
    id_mins: Vec<i128>,
    layer: Layer,
    /// The layer's slice and tier bytes, whose spilled copies go once the
    /// layer is replaced.
    bytes: Arc<LayerBytes>,
    /// When its stored objects were last known to be recent; see [`Self::refresh`].
    checked_at: Instant,
}

/// Upload the object at `uri` again from its stored copy when that copy is old. An error when the
/// copy is gone, or is not the bytes `hash` names.
async fn refresh_old_copy(
    storage: &dyn StorageProvider,
    uri: &str,
    hash: &ContentHash,
) -> Result<(), TermIndexError> {
    if writer::is_old_copy(&storage.head(uri).await?) {
        let bytes = fetch_verified(storage, None, uri, hash).await?;
        writer::overwrite_content(storage, uri, bytes).await?;
    }
    Ok(())
}

/// Upload again those of a retry's own `objects` that are old enough for another process's sweep to
/// delete before a commit names them. `false` when one is gone, damaged or cannot be checked, and
/// they have to be built again. Objects checked within [`LAYER_RECHECK_AGE`] are not checked again.
async fn refresh_old_copies(
    storage: &Arc<dyn StorageProvider>,
    checked_at: &mut Instant,
    objects: impl Iterator<Item = (String, ContentHash)>,
) -> bool {
    if checked_at.elapsed() < LAYER_RECHECK_AGE {
        return true;
    }
    let now = Instant::now();
    let jobs = objects.map(|(uri, hash)| {
        let storage = Arc::clone(storage);
        async move { refresh_old_copy(storage.as_ref(), &uri, &hash).await }
    });
    match run_bounded(SLICE_WRITE_CONCURRENCY, "object refresh", jobs).await {
        Ok(()) => {
            *checked_at = now;
            true
        }
        Err(error) => {
            warn!(%error, "term index: could not refresh a retry's old objects; building them again");
            false
        }
    }
}

/// A fold kept across its publish's retries: the root it was made of, and the folded root.
pub(crate) struct KeptFold {
    pub(crate) prior: Root,
    pub(crate) folded: Root,
    /// True when the fold rebuilt the superfile list without the removed superfiles, which moves
    /// every superfile to a new position in it.
    pub(crate) renumbers: bool,
    /// When the fold's own objects were last known to be recent.
    pub(crate) checked_at: Instant,
}

/// Why a fold that lost to commits can't be reused and has to be made again.
#[derive(Debug)]
pub(crate) enum Refold {
    /// Commits folded a layer the fold read, so it no longer fits the index.
    NoLongerApplies,
    /// One of the fold's own files could not be uploaded again.
    ObjectsNotRefreshed,
}

impl KeptFold {
    /// The fold applied to `current`, the index commits published since (see [`apply_fold`]),
    /// with its own older files uploaded again.
    pub(crate) async fn apply_to(
        mut self,
        storage: &Arc<dyn StorageProvider>,
        current: &Root,
    ) -> Result<Self, Refold> {
        let folded = apply_fold(&self.folded, &self.prior, current, self.renumbers)
            .ok_or(Refold::NoLongerApplies)?;
        // What the current root names is live, so no sweep deletes it.
        let live: HashSet<String> = object_uris(current).collect();
        let own = objects(&folded).filter(|(uri, _)| !live.contains(uri));
        if !refresh_old_copies(storage, &mut self.checked_at, own).await {
            return Err(Refold::ObjectsNotRefreshed);
        }
        Ok(Self {
            prior: current.clone(),
            folded,
            renumbers: self.renumbers,
            checked_at: self.checked_at,
        })
    }
}

/// The slice and tier objects of a layer, by content hash.
struct LayerBytes {
    slices: Vec<(ContentHash, BuiltBytes)>,
    tiers: Vec<(ContentHash, BuiltBytes)>,
}

impl ReservedLayer {
    /// Content hashes of every slice and tier object this layer wrote.
    pub(crate) fn written_objects(&self) -> impl Iterator<Item = ContentHash> + '_ {
        self.bytes
            .slices
            .iter()
            .chain(&self.bytes.tiers)
            .map(|(hash, _)| *hash)
    }

    /// [`refresh_old_copies`] of the layer's objects.
    async fn refresh(&mut self, storage: &Arc<dyn StorageProvider>) -> bool {
        let slices = self.bytes.slices.iter().map(|(h, _)| (slice_uri(h), *h));
        let tiers = self.bytes.tiers.iter().map(|(h, _)| (tier_uri(h), *h));
        refresh_old_copies(storage, &mut self.checked_at, slices.chain(tiers)).await
    }

    /// Whether it was built from `contributions`, in their order.
    fn built_from(&self, contributions: &[Contribution]) -> bool {
        self.superfiles.len() == contributions.len()
            && self
                .superfiles
                .iter()
                .zip(contributions)
                .all(|(id, c)| *id == c.superfile_id)
    }
}

/// Build `contributions` into a layer and write its slices, for a later
/// [`append_reserved`] to place.
pub(crate) async fn reserve_layer(
    storage: &Arc<dyn StorageProvider>,
    contributions: &[Contribution],
    policy: &BuildPolicy,
) -> Result<ReservedLayer, TermIndexError> {
    // Before the first upload, so the oldest object is no older than this says.
    let checked_at = Instant::now();
    let built = build_and_write_layer(storage, contributions, policy).await?;
    Ok(ReservedLayer {
        checked_at,
        superfiles: built.superfiles,
        id_mins: built.id_mins,
        layer: built.layer,
        bytes: Arc::new(LayerBytes {
            slices: built.slices,
            tiers: built.tiers,
        }),
    })
}

/// A delta layer ([`prepare_delta`]) for a commit that may retry: the layer is built once,
/// numbered from `prior`'s length, and kept in `reserved`. A call at that
/// length appends it, writing only the root unless the root's layers make a
/// run [`tail_folds`] picks, merged on `pool`. When `prior`'s list has grown since,
/// the layer is moved to its length and the moved slices written; it is
/// built again only when it cannot be moved, or the contributions are not
/// the ones it was built from.
///
/// Like every delta, it names only ordinals at or past the length of the
/// root it extends, and the root it appends to is never padded.
pub(crate) async fn append_reserved(
    storage: &Arc<dyn StorageProvider>,
    prior: Option<Root>,
    contributions: &[Contribution],
    policy: &BuildPolicy,
    reserved: &mut Option<ReservedLayer>,
    pool: Option<&ThreadPool>,
) -> Result<RoutingRef, TermIndexError> {
    let mut run = [ReservedSegment {
        contributions: contributions.len(),
        layer: reserved.take(),
    }];
    let result = append_reserved_run(storage, prior, contributions, policy, &mut run, pool).await;
    let [segment] = run;
    *reserved = segment.layer;
    result
}

/// One append's share of a publish: how many of the publish's
/// contributions, in order, are its own, and the layer reserved for them,
/// if one was. A publish that took on the appends queued behind it carries
/// one per append.
pub(crate) struct ReservedSegment {
    pub(crate) contributions: usize,
    pub(crate) layer: Option<ReservedLayer>,
}

/// [`append_reserved`] for a run of segments: each segment's layer is
/// appended to `prior` after the one before it, numbered from where that
/// one ends — reused as built when its reserved base is that length, moved
/// or built again when not — and the root is written once for all of them.
/// Appends that publish together pay the root write once this way, and
/// their layers are the ones they would have appended one turn at a time.
pub(crate) async fn append_reserved_run(
    storage: &Arc<dyn StorageProvider>,
    prior: Option<Root>,
    contributions: &[Contribution],
    policy: &BuildPolicy,
    run: &mut [ReservedSegment],
    pool: Option<&ThreadPool>,
) -> Result<RoutingRef, TermIndexError> {
    prepare_reserved_run(storage, prior, contributions, policy, run, pool)
        .await?
        .write(storage.as_ref())
        .await
}

/// [`append_reserved_run`] up to the root: the layer's objects are written
/// and the root is folded, but not written, as for [`prepare_delta`].
pub(crate) async fn prepare_reserved_run(
    storage: &Arc<dyn StorageProvider>,
    prior: Option<Root>,
    contributions: &[Contribution],
    policy: &BuildPolicy,
    run: &mut [ReservedSegment],
    pool: Option<&ThreadPool>,
) -> Result<RootToWrite, TermIndexError> {
    let mut root = prior.unwrap_or_default();
    let named = root.layers.len();
    let mut rest = contributions;
    for segment in run.iter_mut() {
        if segment.contributions > rest.len() {
            return Err(TermIndexError::Build(
                "a publish's segments cover more contributions than it carries".into(),
            ));
        }
        let (own, after) = rest.split_at(segment.contributions);
        rest = after;
        // An append that indexed nothing adds nothing to the root: on its
        // own it would not have touched the root, and an empty layer would
        // only bring the next fold forward.
        if own.is_empty() {
            continue;
        }
        let base = root.superfiles.len() as u32;
        let reusable = match &mut segment.layer {
            Some(reserved) if reserved.built_from(own) => reserved.refresh(storage).await,
            _ => false,
        };
        if !reusable {
            let next = reserve_layer(storage, own, policy).await?;
            // The replaced layer's objects are written; its spilled copies
            // are read by nothing again.
            if let Some(replaced) = segment.layer.replace(next) {
                remove_spilled(&replaced.bytes.slices);
                remove_spilled(&replaced.bytes.tiers);
            }
        }
        let reserved = segment.layer.as_ref().expect("reserved above");
        let mut layer = reserved.layer.clone();
        layer.place_at(base, reserved.superfiles.len() as u32);
        root.superfiles.extend_from_slice(&reserved.superfiles);
        root.id_mins.extend_from_slice(&reserved.id_mins);
        root.layers.push(layer);
    }
    // A contribution no segment claims would be listed by the manifest and
    // routed to by nothing.
    if !rest.is_empty() {
        return Err(TermIndexError::Build(
            "a publish carries contributions no segment claims".into(),
        ));
    }
    Ok(fold_for_publish(storage, root, named, policy, pool).await)
}

/// Delete the spilled copies among `objects`; a resident object has none.
fn remove_spilled(objects: &[(ContentHash, BuiltBytes)]) {
    for (_, built) in objects {
        if let BuiltBytes::Spilled { path, .. } = built {
            // Best effort: a copy left behind is scratch, swept with it.
            let _ = fs::remove_file(path);
        }
    }
}

/// Fold `root`'s layers where they have piled up, and encode it for the
/// write that publishes it. What every delta writer ends with. A fold is only
/// an optimisation, so one that fails is logged and the root published as
/// far as the folds before it took it, every layer still in it: the
/// commit it is part of never fails on its account.
///
/// The first `named` of `root`'s layers are the ones the root it replaces
/// named; the rest were written by this publish (see [`tail_folds`]).
async fn fold_for_publish(
    storage: &Arc<dyn StorageProvider>,
    mut root: Root,
    named: usize,
    policy: &BuildPolicy,
    pool: Option<&ThreadPool>,
) -> RootToWrite {
    let (runs, folded) = tail_folds(&root.layers, named, policy);
    if !runs.is_empty() {
        let folds = async {
            let fold_policy = scoring_for_folds(&root, &folded, policy).await?;
            fold_runs(storage, &mut root, &runs, &fold_policy, pool).await
        };
        if let Err(error) = folds.await {
            warn!(
                %error,
                "term index: folding layers at commit failed; publishing the root unfolded"
            );
        }
    }
    RootToWrite::new(&root)
}

/// The runs of `layers` a commit's publish folds, each merged into one
/// ([`fold_runs`]), as [`next_fold`] picks them until it picks none. Sizes
/// are the slice bytes the root records, so no slice is read to decide.
/// Ordinals are unchanged: a fold is the same postings in fewer slices, and
/// its run is consecutive, so every reader of the folded root answers as it
/// did, in the same order.
///
/// This is what keeps a lookup cheap on a table taking a stream of
/// commits: each commit appends one layer and a lookup opens one slice per
/// layer. Folded this way the count of small layers stays logarithmic in the bytes
/// committed, whatever mix of sizes the commits come in, and optimize folds the larger ones; the
/// merge work a commit pays is amortized to the same logarithm, as each posting is
/// rewritten about once per level it climbs.
///
/// Commits only fold layers up to [`commit_layer_max`], and never across a bigger one.
///
/// Only the first `named` layers, the ones the root this publish replaces
/// named, are folded, and a layer a fold made here is not folded again.
/// The others' slices were written by this publish and no root names them
/// yet: a fold that retired them would leave objects no root ever named,
/// which the commit's sweep, reading what retired roots named, could not
/// find. A publish that carries several appends adds a layer for each.
///
/// So the runs follow from the recorded sizes alone, with nothing merged.
/// Returned in fold order, each indexing the layers as the runs before it
/// left them, with the ordinal range of every layer they fold.
fn tail_folds(
    layers: &[Layer],
    named: usize,
    policy: &BuildPolicy,
) -> (Vec<Range<usize>>, Vec<Option<Range<u32>>>) {
    // Most commits fold nothing, so the layers are copied only once a run
    // is found. A merged layer never folds again here, so a placeholder
    // stands in for it: its size is never read.
    let mut layers = Cow::Borrowed(layers);
    // A layer bigger than `commit_layer_max` is optimize's: a commit never folds it, or across it.
    let commit_max = commit_layer_max(policy.slice_target_bytes);
    let mut foldable: Vec<bool> = (0..layers.len())
        .map(|i| i < named && layer_bytes(&layers[i]) <= commit_max)
        .collect();
    let (mut runs, mut folded) = (Vec::new(), Vec::new());
    while let Some(run) = next_fold(&layers, &foldable, policy) {
        folded.extend(
            layers[run.clone()]
                .iter()
                .map(|layer| layer.ordinals.clone()),
        );
        let planned = layers.to_mut();
        planned.drain(run.clone());
        planned.insert(run.start, Layer::default());
        foldable.drain(run.clone());
        foldable.insert(run.start, false);
        runs.push(run);
    }
    (runs, folded)
}

/// Merge each of `runs` ([`tail_folds`]) of `root`'s layers into one, the
/// merge on `pool`. `root` changes only once a fold's merged slices are
/// written, so a fold that fails leaves it as the last one that succeeded
/// made it.
async fn fold_runs(
    storage: &Arc<dyn StorageProvider>,
    root: &mut Root,
    runs: &[Range<usize>],
    policy: &BuildPolicy,
    pool: Option<&ThreadPool>,
) -> Result<(), TermIndexError> {
    // Every ordinal keeps its place: the fold renumbers nothing.
    let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
    for run in runs {
        let merged = fold_layers(
            storage,
            &root.layers[run.clone()],
            &ordinals,
            policy,
            &FoldIo::default(),
            &HashSet::new(),
            pool,
        )
        .await?;
        root.layers.drain(run.clone());
        root.layers.insert(run.start, merged);
    }
    Ok(())
}

/// `policy` with the scoring the folds of `root` key the tiers they rewrite
/// by, laid out by `root`'s ordinals. A commit's policy knows its
/// superfiles' scoring by id, as the ordinals are this root's; one that
/// already carries the ordinal table keeps it. A superfile of a folded
/// layer (`folded`, each layer's ordinal range, `None` for any) that the
/// policy leaves out is asked of its [`BuildPolicy::scoring_source`].
async fn scoring_for_folds(
    root: &Root,
    folded: &[Option<Range<u32>>],
    policy: &BuildPolicy,
) -> Result<BuildPolicy, TermIndexError> {
    if !policy.scoring_by_ordinal.is_empty() {
        return Ok(policy.clone());
    }
    let known: &SuperfileScoring = &policy.scoring_by_superfile;
    let mut asked = HashMap::new();
    if let Some(source) = &policy.scoring_source {
        let every = 0..root.superfiles.len() as u32;
        let ordinals: BTreeSet<u32> = folded
            .iter()
            .flat_map(|range| range.clone().unwrap_or_else(|| every.clone()))
            .collect();
        // An ordinal past a malformed root's superfiles is skipped rather
        // than panicking the commit.
        let superfiles: Vec<(Uuid, i128)> = ordinals
            .iter()
            .filter_map(|&o| {
                let id = *root.superfiles.get(o as usize)?;
                let id_min = *root.id_mins.get(o as usize)?;
                (!id.is_nil() && !known.contains_key(&id)).then_some((id, id_min))
            })
            .collect();
        if !superfiles.is_empty() {
            asked = source.scoring_of(&superfiles).await?;
        }
    }
    let scoring_by_ordinal = root
        .superfiles
        .iter()
        .map(|id| {
            known
                .get(id)
                .or_else(|| asked.get(id))
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    Ok(BuildPolicy {
        scoring_by_ordinal: Arc::new(scoring_by_ordinal),
        ..policy.clone()
    })
}

/// One fold optimize makes of a root (see [`plan_fold_at_optimize`]): the
/// run of layers it merges, and the list of the root it folds into.
pub(crate) struct OptimizeFold {
    run: Range<usize>,
    /// Each of the root's ordinals as the folded root numbers it; `None`
    /// drops its postings.
    ordinals: Vec<Option<u32>>,
    /// The folded root's superfiles and their smallest doc ids.
    superfiles: Vec<Uuid>,
    id_mins: Vec<i128>,
    /// Whether it numbers the live superfiles afresh.
    renumbers: bool,
    /// Key ranges the merge is cut into, as the budget sized the fold.
    ranges: usize,
}

impl OptimizeFold {
    /// The superfiles the folded root lists, by ordinal: what the merge
    /// keys the tiers it rewrites by.
    pub(crate) fn superfiles(&self) -> &[Uuid] {
        &self.superfiles
    }

    /// Whether it folds every layer and numbers the live superfiles afresh.
    pub(crate) fn renumbers(&self) -> bool {
        self.renumbers
    }

    /// The layers it folds, by index in the root.
    pub(crate) fn run(&self) -> Range<usize> {
        self.run.clone()
    }

    /// Key ranges its merge is cut into.
    pub(crate) fn ranges(&self) -> usize {
        self.ranges
    }
}

/// What one optimize fold may use: bytes of memory, the key ranges it
/// merges at once (one per thread), and cursors (one per layer it reads and
/// key range, each an open file and a mapping).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FoldBudget {
    pub(crate) memory_bytes: u64,
    pub(crate) ranges: usize,
    pub(crate) cursors: usize,
    /// Memory the process may still take, which the page cache can hold a
    /// downloaded fold's inputs in.
    pub(crate) cache_bytes: u64,
}

impl FoldBudget {
    /// The memory the process may still take (the cgroup's room where it
    /// has a limit) less the reserve compaction keeps, over `threads` merge threads,
    /// with a share of the open-file and mapping limits.
    pub(crate) fn for_host(threads: usize) -> Self {
        let available = available_memory_bytes().unwrap_or(FOLD_FALLBACK_MEMORY_BYTES);
        let cursors = cursor_limit().map_or(FOLD_FALLBACK_CURSORS, |limit| {
            limit / FOLD_CURSOR_LIMIT_SHARE
        });
        Self {
            memory_bytes: available.saturating_mul(100 - MERGE_MEMORY_RESERVE_PERCENT) / 100,
            ranges: threads,
            cursors,
            cache_bytes: available,
        }
    }

    /// Whether memory holds more layers than a fold of a run reads, so the
    /// next fold's inputs can wait in the page cache beside this one's
    /// without pushing them out. The open-file and mapping limits bound the
    /// fold, not what the page cache holds, so they are not counted.
    pub(crate) fn prefetches(&self) -> bool {
        self.layers_in_memory(self.shape().1) > FOLD_LAYERS_MAX
    }

    /// Layers a fold in `ranges` key ranges holds in memory alone.
    fn layers_in_memory(&self, ranges: usize) -> usize {
        let room = self
            .memory_bytes
            .saturating_sub(FoldBudget::fold_bytes(0, ranges));
        (room / (ranges as u64 * FOLD_CURSOR_BYTES)) as usize
    }

    /// Whether a fold of `layers`, cut into `ranges` key ranges and merged on
    /// `threads` threads, streams its inputs from storage. It does when the
    /// inputs, at `local_milli` local bytes per slice byte (zero when none is
    /// measured), outgrow the page cache, its ranges are cut at one mark per
    /// slice at `per_range` slices per range, and memory holds a streamed
    /// cursor per layer for each thread.
    pub(crate) fn streams(
        &self,
        layers: &[Layer],
        threads: usize,
        ranges: usize,
        local_milli: u64,
        per_range: usize,
    ) -> bool {
        let per_slice = local_per_slice_milli(local_milli);
        let local = layers
            .iter()
            .map(layer_bytes)
            .fold(0u64, |sum, size| sum.saturating_add(size))
            .saturating_mul(per_slice)
            / THOUSANDTHS;
        local > self.cache_bytes
            && build::one_mark_per_slice(
                &layers
                    .iter()
                    .map(|layer| (layer.slices.len(), layer_bytes(layer)))
                    .collect::<Vec<_>>(),
                ranges,
                per_range,
            )
            && Self::stream_bytes(layers.len(), threads) <= self.memory_bytes
    }

    /// Memory a streamed fold of `layers` layers on `threads` threads holds.
    fn stream_bytes(layers: usize, threads: usize) -> u64 {
        (layers as u64)
            .saturating_mul(threads as u64)
            .saturating_mul(STREAM_CURSOR_BYTES)
            .saturating_add((threads as u64).saturating_mul(FOLD_RANGE_BYTES))
            .saturating_add(FOLD_FIXED_BYTES)
    }

    /// Memory a fold reading `layers` layers in `ranges` key ranges is
    /// planned to hold.
    pub(crate) fn fold_bytes(layers: usize, ranges: usize) -> u64 {
        (layers as u64)
            .saturating_mul(ranges as u64)
            .saturating_mul(FOLD_CURSOR_BYTES)
            .saturating_add((ranges as u64).saturating_mul(FOLD_RANGE_BYTES))
            .saturating_add(FOLD_FIXED_BYTES)
    }

    /// The most layers one fold reads, and its merge threads: every thread,
    /// narrowed until [`FOLD_LAYERS_TARGET`] layers fit in memory and
    /// cursors, or failing that [`FOLD_FAN_OUT`]. A fold of the fan-out in
    /// one range runs whatever the budget, as small as a commit's fold.
    pub(crate) fn shape(&self) -> (usize, usize) {
        let layers_at = |ranges: usize| self.layers_in_memory(ranges).min(self.cursors / ranges);
        let widest = self.ranges.max(1);
        let widest_holding = |layers: usize| (1..=widest).rev().find(|&r| layers_at(r) >= layers);
        let ranges = widest_holding(FOLD_LAYERS_TARGET)
            .or_else(|| widest_holding(FOLD_FAN_OUT))
            .unwrap_or(1);
        (layers_at(ranges).max(FOLD_FAN_OUT), ranges)
    }
}

/// The lower of the process's open-file soft limit and the host's mapping
/// limit, `None` where neither is readable.
fn cursor_limit() -> Option<usize> {
    let files = fs::read_to_string("/proc/self/limits")
        .ok()
        .and_then(|limits| {
            limits
                .lines()
                .find(|line| line.starts_with("Max open files"))?
                .split_whitespace()
                .nth(3)?
                .parse::<usize>()
                .ok()
        });
    let maps = fs::read_to_string("/proc/sys/vm/max_map_count")
        .ok()
        .and_then(|count| count.trim().parse::<usize>().ok());
    files.into_iter().chain(maps).min()
}

/// The fold optimize makes of `root` next, or `None` when it makes none.
///
/// A fold reads at most the layers `budget` holds in memory and cursors
/// ([`FoldBudget::shape`]), at most `max_bytes` of them together (the
/// scratch space the fold downloads into). A layer whose every superfile
/// is dead counts toward neither: the fold drops it unread. Among the runs
/// that fit, it takes the one [`fold_window`] picks, so layers of like size
/// fold together and a fold's output is not read again until the layers
/// beside it have grown to its size.
///
/// A fold of every layer numbers the live superfiles afresh when `renumber`
/// allows it and some are dead: it rewrites every layer it keeps anyway,
/// and an ordinal names postings in every layer, so only then can the list
/// shrink. When `renumber` allows it and at least half of the list is dead
/// (padding, superfiles `live` does not hold, a superfile's later
/// listings), every layer folds into one even if their sizes differ, once
/// the budget holds them all. A fold that does not renumber drops its run's dead
/// postings but keeps their ordinals, so no layer outside the run is
/// rewritten.
///
/// With `commit_tail_max`, it leaves out the newest layers up to that size, which commits fold,
/// so commits rarely fold a layer it reads (if one does, the fold is made again). It folds every
/// layer into one only when there are none.
pub(crate) fn plan_fold_at_optimize(
    root: &Root,
    live: &HashSet<Uuid>,
    max_bytes: u64,
    budget: FoldBudget,
    renumber: bool,
    commit_tail_max: Option<u64>,
) -> Option<OptimizeFold> {
    let (max_layers, ranges) = budget.shape();
    let mut claimed: HashSet<Uuid> = HashSet::new();
    let kept: Vec<bool> = root
        .superfiles
        .iter()
        .map(|id| live.contains(id) && claimed.insert(*id))
        .collect();
    let dead = kept.iter().filter(|keep| !**keep).count();
    let ordinals: Vec<Option<u32>> = kept
        .iter()
        .enumerate()
        .map(|(i, &keep)| keep.then_some(i as u32))
        .collect();
    let costs: Vec<FoldCost> = root
        .layers
        .iter()
        .map(|layer| match layer_keeps_postings(layer, &ordinals) {
            true => FoldCost {
                bytes: layer_bytes(layer),
                read: true,
            },
            false => FoldCost {
                bytes: 0,
                read: false,
            },
        })
        .collect();
    let n = root.layers.len();
    let whole = FoldCost::sum(&costs);
    // A fold of every layer is held to the budget alone, not to
    // `FOLD_LAYERS_MAX`: renumbering takes every layer in one fold, slower
    // per byte than runs but done once.
    let whole_fits = n > 0 && whole.0 <= max_layers && whole.1 <= max_bytes;
    let mostly_dead = dead > 0 && 2 * dead >= kept.len();
    let tail = commit_tail_max.map_or(0, |max| commit_tail(&root.layers, max));
    let run = match (whole_fits && renumber && mostly_dead && tail == 0, n - tail) {
        (true, _) => 0..n,
        (false, 0..=1) => return None,
        (false, ahead) => fold_window(&costs[..ahead], max_layers.min(FOLD_LAYERS_MAX), max_bytes)?,
    };
    if renumber && dead > 0 && run == (0..n) {
        let mut fold = OptimizeFold {
            run,
            ordinals: Vec::with_capacity(kept.len()),
            superfiles: Vec::new(),
            id_mins: Vec::new(),
            renumbers: true,
            ranges,
        };
        for ((&keep, id), id_min) in kept.iter().zip(&root.superfiles).zip(&root.id_mins) {
            fold.ordinals
                .push(keep.then_some(fold.superfiles.len() as u32));
            if keep {
                fold.superfiles.push(*id);
                fold.id_mins.push(*id_min);
            }
        }
        return Some(fold);
    }
    // A lone layer folds only to renumber.
    if run.len() < 2 {
        return None;
    }
    Some(OptimizeFold {
        run,
        ordinals,
        superfiles: root.superfiles.clone(),
        id_mins: root.id_mins.clone(),
        renumbers: false,
        ranges,
    })
}

/// What one layer adds to a fold: its slice bytes, and whether the fold
/// reads it (a layer of dead superfiles only is dropped unread).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FoldCost {
    bytes: u64,
    read: bool,
}

impl FoldCost {
    /// The layers read and the bytes of `costs` together.
    fn sum(costs: &[FoldCost]) -> (usize, u64) {
        costs.iter().fold((0, 0u64), |(read, bytes), cost| {
            (
                read + usize::from(cost.read),
                bytes.saturating_add(cost.bytes),
            )
        })
    }
}

/// The run of layers optimize folds next: among runs of consecutive layers
/// reading at most `max_layers` and `max_bytes` together, whose largest
/// layer holds no more than the others together, the one that removes the
/// most layers per byte it reads, a fold's fixed cost counted as
/// [`FOLD_OVERHEAD_BYTES`]; the longest among equals. A run holds at least
/// [`FOLD_FAN_OUT`] layers, or `max_layers` when that is fewer, so the few
/// layers commits append call for no write. `None` when no run qualifies.
///
/// This is size-tiered merging: long runs of small layers fold first, a
/// large layer is read again only once the layers beside it match it, and
/// layers of dead superfiles, read for nothing, ride along with any fold.
fn fold_window(costs: &[FoldCost], max_layers: usize, max_bytes: u64) -> Option<Range<usize>> {
    let shortest = FOLD_FAN_OUT.min(max_layers).max(2);
    // (layers removed, bytes weighed) of the best run so far.
    let mut best: Option<((u128, u128), Range<usize>)> = None;
    for start in 0..costs.len() {
        let (mut read, mut total, mut largest) = (0usize, 0u64, 0u64);
        for (end, cost) in costs.iter().enumerate().skip(start) {
            if end - start >= FOLD_RUN_LAYERS_MAX {
                break;
            }
            read += usize::from(cost.read);
            total = total.saturating_add(cost.bytes);
            if read > max_layers || total > max_bytes {
                break;
            }
            largest = largest.max(cost.bytes);
            let len = end + 1 - start;
            if len < shortest || largest > total - largest {
                continue;
            }
            let score = (
                (len - 1) as u128,
                (total as u128) + FOLD_OVERHEAD_BYTES as u128,
            );
            let better = best.as_ref().is_none_or(|((removed, weight), run)| {
                let (lhs, rhs) = (score.0 * weight, removed * score.1);
                lhs > rhs || (lhs == rhs && len > run.len())
            });
            if better {
                best = Some((score, start..end + 1));
            }
        }
    }
    best.map(|(_, run)| run)
}

/// The layers the fold after `fold` is planned to read, once `fold` is made
/// of `root`, with the same bounds; empty when none is due or `fold`
/// renumbers, which changes every layer's ordinals. `fold`'s output, not yet
/// written, stands in at its place with its inputs' bytes and is not
/// returned; nor is a layer that fold would drop unread.
pub(crate) fn layers_after(
    root: &Root,
    fold: &OptimizeFold,
    live: &HashSet<Uuid>,
    max_bytes: u64,
    budget: FoldBudget,
    renumber: bool,
    commit_tail_max: Option<u64>,
) -> Vec<Layer> {
    if fold.renumbers {
        return Vec::new();
    }
    let mut predicted = root.clone();
    let output = stand_in(ContentHash::of(b""), run_bytes(root, fold));
    let at = fold.run.start;
    predicted.layers.splice(fold.run.clone(), [output]);
    let Some(next) = plan_fold_at_optimize(
        &predicted,
        live,
        max_bytes,
        budget,
        renumber,
        commit_tail_max,
    ) else {
        return Vec::new();
    };
    next.run
        .clone()
        .filter(|&i| i != at)
        .map(|i| &predicted.layers[i])
        .filter(|layer| layer_keeps_postings(layer, &next.ordinals))
        .cloned()
        .collect()
}

/// The slice bytes the layers of `fold`'s run hold.
pub(crate) fn run_bytes(root: &Root, fold: &OptimizeFold) -> u64 {
    root.layers[fold.run.clone()]
        .iter()
        .map(layer_bytes)
        .fold(0u64, |sum, size| sum.saturating_add(size))
}

/// A fold's output not yet written, as the planner weighs it: one slice of
/// `bytes` named `hash`.
fn stand_in(hash: ContentHash, bytes: u64) -> Layer {
    Layer {
        slices: vec![SliceRef {
            first_key: Vec::new(),
            last_key: Vec::new(),
            content_hash: hash,
            tier: None,
            len: bytes,
            index_end: 0,
        }],
        ordinals: None,
        base: 0,
    }
}

/// Whether a later fold of this call is planned to read `fold`'s output:
/// the plan runs on, with the same bounds, over a root in which each output
/// not yet written stands in with its inputs' bytes. A fold that renumbers
/// or takes every layer is never reread.
pub(crate) fn output_reread(
    root: &Root,
    fold: &OptimizeFold,
    live: &HashSet<Uuid>,
    max_bytes: u64,
    budget: FoldBudget,
    renumber: bool,
    commit_tail_max: Option<u64>,
) -> bool {
    if fold.renumbers || fold.run == (0..root.layers.len()) {
        return false;
    }
    let ours = ContentHash::of(b"this fold's output");
    let theirs = ContentHash::of(b"a later fold's output");
    let mut predicted = root.clone();
    predicted
        .layers
        .splice(fold.run.clone(), [stand_in(ours, run_bytes(root, fold))]);
    for _ in 0..REREAD_LOOKAHEAD_FOLDS {
        let Some(next) = plan_fold_at_optimize(
            &predicted,
            live,
            max_bytes,
            budget,
            renumber,
            commit_tail_max,
        ) else {
            return false;
        };
        if predicted.layers[next.run.clone()]
            .iter()
            .any(|layer| layer.slices.iter().any(|slice| slice.content_hash == ours))
        {
            return true;
        }
        let bytes = run_bytes(&predicted, &next);
        predicted
            .layers
            .splice(next.run.clone(), [stand_in(theirs, bytes)]);
    }
    false
}

/// Delete each slice or tier object in `dir` that no layer of `root` names
/// any more: read by a fold already, or fetched for a fold the plan
/// dropped. The bytes of the objects it keeps.
pub(crate) fn retain_kept(dir: &Path, root: &Root) -> u64 {
    let named: HashSet<String> = root
        .layers
        .iter()
        .flat_map(|layer| &layer.slices)
        .flat_map(|slice| [Some(slice.content_hash), slice.tier])
        .flatten()
        .map(|hash| hash.to_hex())
        .collect();
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let meta = entry.metadata().ok().filter(|meta| meta.is_file())?;
            let path = entry.path();
            let stem = path.file_stem()?.to_str()?;
            match named.contains(stem) {
                true => Some(meta.len()),
                false => {
                    let _ = fs::remove_file(&path);
                    None
                }
            }
        })
        .sum()
}

/// Fetch `layers` into `reuse_dir` once `downloaded` is told, through a
/// directory of its own whose files are renamed into `reuse` only when all
/// landed: a fold reading `reuse` meanwhile never meets a partial file, and
/// a rename leaves the files it links to as they were. Best effort: a
/// failed fetch leaves the next fold to fetch for itself.
pub(crate) async fn prefetch_layers(
    storage: Arc<dyn StorageProvider>,
    layers: Vec<Layer>,
    reuse_dir: Arc<TempDir>,
    downloaded: Arc<Notify>,
    measured: Arc<AtomicU64>,
    kept_bytes: u64,
) {
    downloaded.notified().await;
    let reuse = reuse_dir.path().to_path_buf();
    // The next fold's inputs fit beside what the current fold keeps.
    let wanted = layers
        .iter()
        .map(layer_bytes)
        .fold(0u64, |sum, size| sum.saturating_add(size));
    let fits = fold_disk_bound(&reuse, &measured, 0)
        .is_some_and(|bound| bound >= wanted.saturating_add(kept_bytes));
    if layers.is_empty() || !fits {
        return;
    }
    let Ok(staging) = TempDir::new_in(&reuse) else {
        return;
    };
    let dir = staging.path().to_path_buf();
    let jobs = objects_once(&layers).into_iter().map(|(hash, tier)| {
        let (storage, dir, reuse) = (Arc::clone(&storage), dir.clone(), reuse.clone());
        async move {
            // An earlier fold's output may be kept here already.
            let kept = async |path: PathBuf| async_fs::try_exists(path).await.unwrap_or(false);
            let hash = match hash {
                Some(hash) if !kept(slice_file_path(&reuse, &hash)).await => Some(hash),
                _ => None,
            };
            let tier = match tier {
                Some(tier) if !kept(tier_path(&reuse, &tier)).await => Some(tier),
                _ => None,
            };
            fetch_slice_and_tier(storage.as_ref(), &dir, hash.as_ref(), tier.as_ref()).await
        }
    });
    if run_bounded(LAYER_FETCH_CONCURRENCY, "layer prefetch", jobs)
        .instrument(detail_span!("fold.prefetch", layers = layers.len()))
        .await
        .is_err()
    {
        return;
    }
    let Ok(mut entries) = async_fs::read_dir(staging.path()).await else {
        return;
    };
    while let Ok(Some(entry)) = entries.next_entry().await {
        let _ = async_fs::rename(entry.path(), reuse.join(entry.file_name())).await;
    }
}

/// What an optimize fold shares with the other folds of its call.
#[derive(Debug, Clone, Default)]
pub(crate) struct FoldIo {
    /// Where the call keeps the objects its folds upload, so a later fold
    /// links them in place of fetching them.
    pub(crate) reuse_dir: Option<PathBuf>,
    /// Whether this fold keeps what it uploads in `reuse_dir`; it links from
    /// and cleans up `reuse_dir` either way.
    pub(crate) keep_uploads: bool,
    /// Local bytes a fold's inputs took per slice byte, in thousandths, the
    /// most any fold of the call has measured; the planner sizes the next
    /// fold's disk use by it.
    pub(crate) disk_per_slice_milli: Option<Arc<AtomicU64>>,
    /// Told once this fold's inputs are on local disk, so the next fold's
    /// prefetch starts when this one stops downloading.
    pub(crate) downloaded: Option<Arc<Notify>>,
    /// What decides whether this fold reads its inputs straight from
    /// storage instead of downloading them first, over the layers it merges
    /// once the ones it moves whole or drops unread are set aside (see
    /// [`FoldBudget::streams`]); `None` always downloads.
    pub(crate) stream: Option<FoldBudget>,
    /// Lengths of the tier objects the call's folds stored, by hash, so a
    /// streamed fold of their outputs need not ask storage.
    pub(crate) tier_lens: Arc<Mutex<HashMap<ContentHash, u64>>>,
}

/// `root` with `fold` made: its run merged into one layer on `pool`,
/// spilling to disk as it goes, and the merged slices written. `policy`
/// keys the tiers it rewrites by the folded root's ordinals
/// ([`OptimizeFold::superfiles`]). Every layer of the run is one the
/// published root names, so the slices a fold retires are the sweep's to
/// reclaim.
pub(crate) async fn fold_at_optimize(
    storage: &Arc<dyn StorageProvider>,
    root: &Root,
    fold: OptimizeFold,
    policy: &BuildPolicy,
    io: &FoldIo,
    pool: Option<&ThreadPool>,
) -> Result<Root, TermIndexError> {
    // Nothing is kept, so every posting would be dropped.
    if fold.superfiles.is_empty() {
        return Ok(Root::default());
    }
    let run = &root.layers[fold.run.clone()];
    // Ranges cut by bytes differ in merge cost; a large fold cuts more ranges
    // than threads so one slow range does not leave the others idle.
    let input_bytes: u64 = run.iter().map(layer_bytes).sum();
    let ranges = fold.ranges * FOLD_RANGES_PER_THREAD;
    // A pool of the fold's own, as wide as the writer pool it was sized by:
    // a streamed fold's merge threads block on fetches, which would stall
    // the writer pool's other work.
    let merge_pool = ThreadPoolBuilder::new()
        .num_threads(fold.ranges)
        .thread_name(|i| format!("term-index-fold-{i}"))
        .build()
        .map_err(|e| TermIndexError::Build(format!("fold pool: {e}")))?;
    let policy = &BuildPolicy {
        merge_ranges: (input_bytes >= MERGE_RANGE_MIN_BYTES.saturating_mul(ranges as u64))
            .then_some(ranges),
        merge_ranges_max: Some(fold.ranges),
        pool: Some(Arc::new(merge_pool)),
        ..policy.clone()
    };
    // A layer whose every posting survives, renumbered by one shift, is
    // already what merging would make of it, and merging it in rewrites
    // its every byte to save a lookup one slice. Where it holds at least
    // half of what the fold keeps, that rewrite is most of the fold, so it
    // moves instead: its base and range shift and its objects stay. The
    // rest merge into one layer as before. After an optimize this is the
    // pass's own layer, whole by construction, beside the postings of the
    // few inputs the plan left out, which a small merge drops the dead
    // from. A layer under one slice is merged whatever its share: the
    // rewrite it would save is one slice, and a small index folds to one
    // layer as it always did.
    let kept_bytes: u64 = run
        .iter()
        .filter(|layer| layer_keeps_postings(layer, &fold.ordinals))
        .map(layer_bytes)
        .fold(0u64, |sum, size| sum.saturating_add(size));
    let moves = |layer: &Layer| -> Option<(u32, Range<u32>)> {
        let bytes = layer_bytes(layer);
        (bytes >= policy.slice_target_bytes as u64 && bytes.saturating_mul(2) >= kept_bytes)
            .then(|| shifted_whole(layer, &fold.ordinals))
            .flatten()
    };
    let mut folded: Vec<Layer> = Vec::new();
    let mut merging: Vec<Layer> = Vec::new();
    for layer in run {
        match moves(layer) {
            Some((base, range)) => {
                let mut moved = layer.clone();
                moved.base = base;
                moved.ordinals = Some(range);
                folded.push(moved);
            }
            None => merging.push(layer.clone()),
        }
    }
    if folded.is_empty()
        || merging
            .iter()
            .any(|layer| layer_keeps_postings(layer, &fold.ordinals))
    {
        // One tier object can serve slices of several layers, so what the
        // layers left in place name stays kept when the merged ones go.
        let in_place: HashSet<ContentHash> = root.layers[..fold.run.start]
            .iter()
            .chain(&root.layers[fold.run.end..])
            .chain(&folded)
            .flat_map(|layer| &layer.slices)
            .flat_map(|slice| [Some(slice.content_hash), slice.tier])
            .flatten()
            .collect();
        folded.push(
            fold_layers(
                storage,
                &merging,
                &fold.ordinals,
                policy,
                io,
                &in_place,
                pool,
            )
            .await?,
        );
    }
    let mut layers = root.layers.clone();
    layers.splice(fold.run.clone(), folded);
    Ok(Root {
        superfiles: fold.superfiles,
        id_mins: fold.id_mins,
        layers,
    })
}

/// Merge `layers` into one on `pool`, numbering each posting through
/// `ordinals` (by its ordinal in the root the layers belong to; `None`
/// drops it), write the merged slices and tier objects, and return the
/// merged layer. The layers are downloaded to a scratch directory and
/// merged from there. The copies kept of their objects go after, except
/// those named in `in_place`, by layers the fold leaves as they are.
async fn fold_layers(
    storage: &Arc<dyn StorageProvider>,
    layers: &[Layer],
    ordinals: &[Option<u32>],
    policy: &BuildPolicy,
    io: &FoldIo,
    in_place: &HashSet<ContentHash>,
    pool: Option<&ThreadPool>,
) -> Result<Layer, TermIndexError> {
    // A layer whose every ordinal the fold drops holds nothing the merged
    // layer keeps, so it is neither fetched nor read: after a compaction the
    // root's commit layers name only replaced superfiles, and they were
    // most of what the fold moved.
    let kept: Vec<Layer> = layers
        .iter()
        .filter(|layer| layer_keeps_postings(layer, ordinals))
        .cloned()
        .collect();
    let merged_ordinals = merged_ordinals(&kept, ordinals);
    if kept.is_empty() {
        return Ok(Layer {
            slices: Vec::new(),
            ordinals: merged_ordinals,
            base: 0,
        });
    }
    let scratch = scratch_dir(policy.scratch_root.as_deref())?;
    let reuse = io.reuse_dir.as_deref();
    let streams = io.stream.is_some_and(|budget| {
        let threads = policy
            .pool
            .as_deref()
            .map_or_else(rayon::current_num_threads, ThreadPool::current_num_threads);
        budget.streams(
            &kept,
            threads,
            policy.merge_ranges.unwrap_or(threads),
            io.disk_per_slice_milli
                .as_ref()
                .map_or(0, |milli| milli.load(AtomicOrdering::Relaxed)),
            policy.one_mark_slices_per_range,
        )
    });
    let sources = match streams {
        true => {
            stream_sources(storage, &kept, reuse, &io.tier_lens)
                .instrument(detail_span!("fold.stream_sources", layers = kept.len()))
                .await?
        }
        false => {
            download_layers(storage, &kept, scratch.path(), reuse)
                .instrument(detail_span!(
                    "fold.download",
                    layers = kept.len(),
                    dropped = layers.len() - kept.len()
                ))
                .await?
        }
    };
    if let Some(downloaded) = &io.downloaded {
        downloaded.notify_one();
    }
    if let Some(measured) = &io.disk_per_slice_milli {
        let slice_bytes = kept
            .iter()
            .map(layer_bytes)
            .fold(0u64, |sum, size| sum.saturating_add(size));
        let local_bytes: u64 = fs::read_dir(scratch.path())
            .map(|entries| {
                entries
                    .flatten()
                    .filter_map(|entry| entry.metadata().ok())
                    .map(|meta| meta.len())
                    .sum()
            })
            .unwrap_or(0);
        if let Some(per_slice) = local_bytes
            .saturating_mul(THOUSANDTHS)
            .checked_div(slice_bytes)
        {
            measured.fetch_max(per_slice, AtomicOrdering::Relaxed);
        }
    }
    let ordinals = ordinals.to_vec();
    let policy = policy.clone();
    let named = layers
        .iter()
        .flat_map(|layer| &layer.slices)
        .flat_map(|slice| [Some(slice.content_hash), slice.tier])
        .flatten()
        .collect();
    // Each slice and tier object uploads as the merge cuts it; the root that
    // names them is written after all land.
    let (sink, objects) = unbounded_channel();
    let uploads = task::spawn(upload_objects(
        Arc::clone(storage),
        objects,
        io.reuse_dir.clone().filter(|_| io.keep_uploads),
        Arc::clone(&io.tier_lens),
        named,
    ));
    // The kept layers are merged away, so the copies kept of them can go.
    let consumed: Vec<(ContentHash, Option<ContentHash>)> = match reuse {
        Some(_) => kept
            .iter()
            .flat_map(|layer| &layer.slices)
            .map(|slice| (slice.content_hash, slice.tier))
            .collect(),
        None => Vec::new(),
    };
    let reuse = reuse.map(Path::to_path_buf);
    let merged = run_on_pool(pool, "term-index fold", move || {
        let merged = merge_layers_into(&sources, &ordinals, &policy, Some(&sink));
        // The slice files are read; the scratch directory can go with the
        // task rather than outlive the fold.
        drop(scratch);
        merged
    })
    .instrument(detail_span!("fold.merge"))
    .await;
    let uploaded = uploads.instrument(detail_span!("fold.upload_tail")).await;
    // An upload that failed first is the cause; the merge saw only a closed sink.
    uploaded.map_err(|e| TermIndexError::Build(format!("term-index upload: {e}")))??;
    let merged = merged.map_err(|e| TermIndexError::Build(e.to_string()))??;
    debug_assert!(merged.tiers.is_empty() && merged.slices.is_empty());
    // An output slice or tier byte for byte an input's is the same object,
    // and when this fold keeps its uploads the copy kept is its output now.
    // Each is named by its own hash, so each is kept or dropped on its own.
    let mut stays = in_place.clone();
    if io.keep_uploads {
        stays.extend(
            merged
                .layer
                .slices
                .iter()
                .flat_map(|slice| [Some(slice.content_hash), slice.tier])
                .flatten(),
        );
    }
    // One blocking task for all removals: a round trip to the blocking pool
    // per file costs tens of seconds on a fold of tens of thousands of slices.
    if let Some(reuse) = reuse {
        let _ = task::spawn_blocking(move || {
            for (slice, tier) in consumed {
                if !stays.contains(&slice) {
                    let _ = fs::remove_file(slice_file_path(&reuse, &slice));
                }
                if let Some(tier) = tier.filter(|tier| !stays.contains(tier)) {
                    let _ = fs::remove_file(tier_path(&reuse, &tier));
                }
            }
        })
        .await;
    }
    let mut layer = merged.layer;
    layer.ordinals = merged_ordinals;
    Ok(layer)
}

/// Whether a fold renumbering through `ordinals` keeps any posting of
/// `layer`: any ordinal of its range maps to one, or its range is unknown.
fn layer_keeps_postings(layer: &Layer, ordinals: &[Option<u32>]) -> bool {
    match &layer.ordinals {
        None => true,
        Some(range) => range
            .clone()
            .any(|ordinal| ordinals.get(ordinal as usize).is_some_and(Option::is_some)),
    }
}

/// Where `layer` lands when `ordinals` keeps every one of its postings and
/// renumbers them by one shift: its new base and range. `None` when a
/// posting is dropped, the renumbering is not one shift, the layer's range
/// is unknown, or the shift would carry its base below zero (a layer whose
/// stored ordinals count from a base behind its range).
fn shifted_whole(layer: &Layer, ordinals: &[Option<u32>]) -> Option<(u32, Range<u32>)> {
    let range = layer.ordinals.clone()?;
    let first = (*ordinals.get(range.start as usize)?)?;
    for (offset, ordinal) in range.clone().enumerate() {
        match ordinals.get(ordinal as usize) {
            Some(Some(renumbered)) if *renumbered == first.checked_add(offset as u32)? => {}
            _ => return None,
        }
    }
    // Stored ordinals are relative to the base, so the shift the
    // renumbering applies to the range applies to the base as well.
    let base = layer.base.checked_add(first)?.checked_sub(range.start)?;
    Some((base, first..first + range.len() as u32))
}

/// The ordinals a fold of `layers` through `ordinals` may name: the
/// inputs' ranges renumbered, or unknown when an input's is.
fn merged_ordinals(layers: &[Layer], ordinals: &[Option<u32>]) -> Option<Range<u32>> {
    let mut range: Option<Range<u32>> = None;
    for layer in layers {
        for ordinal in layer.ordinals.clone()? {
            let Some(Some(renumbered)) = ordinals.get(ordinal as usize) else {
                continue;
            };
            range = Some(match range {
                None => *renumbered..*renumbered + 1,
                Some(r) => r.start.min(*renumbered)..r.end.max(*renumbered + 1),
            });
        }
    }
    Some(range.unwrap_or(0..0))
}

/// The run of layers [`tail_folds`] picks next: [`FOLD_FAN_OUT`]
/// consecutive layers of one size level whose bytes together fit one
/// slice of `policy`'s target size. `None` when there is no such run.
///
/// Levels group as Lucene's LogMergePolicy groups them, so a mixed stream
/// of commit sizes folds as a uniform one does. From the oldest layer on,
/// the largest level left sets a group that runs to the last layer within
/// [`FOLD_LEVEL_SPAN`] of it, the smaller layers between included; the
/// group folds [`FOLD_FAN_OUT`] at a time from its oldest, and the next
/// group starts after it. Once folded, each group holds fewer than the
/// fan-out, and the groups fall by more than the span, so the count is
/// logarithmic.
///
/// The bound keeps a fold, which downloads, merges and uploads inside the
/// commit before its fence check, to the slice a cold lookup reads: a
/// larger fold would be commit latency and a wider window for a concurrent
/// writer to win, so a run past it is left to optimize ([`fold_at_optimize`]).
///
/// A run lies within one stretch of consecutive `foldable` layers, the
/// ones the root this publish replaces named, so the slices a fold retires
/// are exactly the ones the sweep reclaims from that root (see
/// [`tail_folds`]), and holds no layer bigger than [`commit_layer_max`].
fn next_fold(layers: &[Layer], foldable: &[bool], policy: &BuildPolicy) -> Option<Range<usize>> {
    let mut start = 0;
    while start < layers.len() {
        if !foldable[start] {
            start += 1;
            continue;
        }
        let end = (start..layers.len())
            .find(|&i| !foldable[i])
            .unwrap_or(layers.len());
        if let Some(run) = fold_run(&layers[start..end], policy.slice_target_bytes as u64) {
            return Some(start + run.start..start + run.end);
        }
        start = end;
    }
    None
}

/// The first run of [`FOLD_FAN_OUT`] consecutive `layers` of one size level
/// whose bytes together are at most `bound`, grouped as [`next_fold`]
/// describes; `None` when there is no such run.
fn fold_run(layers: &[Layer], bound: u64) -> Option<Range<usize>> {
    let sizes: Vec<u64> = layers.iter().map(layer_bytes).collect();
    let levels: Vec<f64> = layers.iter().map(layer_level).collect();
    let mut start = 0;
    while start < layers.len() {
        let top = levels[start..]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let end = 1
            + (start..layers.len())
                .rev()
                .find(|&i| levels[i] >= top - FOLD_LEVEL_SPAN)?;
        let mut first = start;
        while first + FOLD_FAN_OUT <= end {
            let run = first..first + FOLD_FAN_OUT;
            let bytes = sizes[run.clone()]
                .iter()
                .fold(0u64, |sum, &size| sum.saturating_add(size));
            if bytes <= bound {
                return Some(run);
            }
            first += FOLD_FAN_OUT;
        }
        start = end;
    }
    None
}

/// What [`check_objects`] found of the objects a root names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RootObjects {
    /// Every slice and tier object is on storage. `sized` when a slice's
    /// length, which a root written before lengths were recorded lacks, was
    /// filled in from storage.
    Present { sized: bool },
    /// Some slice or tier object will never load.
    Missing,
}

/// Whether every slice and tier object `root` names is on storage, filling
/// in each slice length `root` lacks from what storage reports, and whether
/// some layer holds a slice of the layout before tiers. Objects in `seen`
/// were found before and are not asked about again: they are
/// content-addressed and the sweep keeps every object a live root names.
/// Past [`CHECK_LIST_MIN_OBJECTS`] new objects one listing answers for them
/// all, else one request each. One build writes all of a layer's slices,
/// so its first slice's first bytes tell the layer's layout. A layer whose
/// superfiles are all gone is dropped unread by the next fold and not
/// checked. (Whether a slice names a tier object does not tell its layout:
/// a slice whose terms' tiers are small keeps them inline and names none.)
#[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
pub(crate) async fn check_objects(
    storage: &Arc<dyn StorageProvider>,
    root: &mut Root,
    seen: &Mutex<HashSet<ContentHash>>,
    live: &HashSet<Uuid>,
) -> Result<RootObjects, TermIndexError> {
    check_objects_listing_past(storage, root, seen, live, CHECK_LIST_MIN_OBJECTS).await
}

/// [`check_objects`], listing once past `list_min` new objects.
async fn check_objects_listing_past(
    storage: &Arc<dyn StorageProvider>,
    root: &mut Root,
    seen: &Mutex<HashSet<ContentHash>>,
    live: &HashSet<Uuid>,
    list_min: usize,
) -> Result<RootObjects, TermIndexError> {
    let names_live = |layer: &Layer| match &layer.ordinals {
        None => true,
        Some(range) => range.clone().any(|o| {
            root.superfiles
                .get(o as usize)
                .is_some_and(|id| live.contains(id))
        }),
    };
    // Each layer's first slice whose layout is unknown, and every object
    // not found before, by its storage URI.
    let (layouts, objects) = {
        let seen = seen.lock().expect("term-index objects seen");
        let mut layouts: HashSet<ContentHash> = HashSet::new();
        let mut objects: HashMap<String, ContentHash> = HashMap::new();
        for layer in root.layers.iter().filter(|layer| names_live(layer)) {
            if let Some(first) = layer.slices.first()
                && !seen.contains(&first.content_hash)
            {
                layouts.insert(first.content_hash);
            }
            for slice in &layer.slices {
                if slice.len == 0 || !seen.contains(&slice.content_hash) {
                    objects.insert(slice_uri(&slice.content_hash), slice.content_hash);
                }
                if let Some(tier) = slice.tier.filter(|tier| !seen.contains(tier)) {
                    objects.insert(tier_uri(&tier), tier);
                }
            }
        }
        (layouts, objects)
    };
    let listed = match objects.len() > list_min {
        true => list_objects(storage).await?,
        false => HashMap::new(),
    };
    // A store whose listing is empty answers object by object.
    let sizes: HashMap<String, u64> = match listed.is_empty() {
        false => {
            let mut sizes = HashMap::with_capacity(objects.len());
            for uri in objects.keys() {
                let Some(&size) = listed.get(uri) else {
                    return Ok(RootObjects::Missing);
                };
                sizes.insert(uri.clone(), size);
            }
            sizes
        }
        true => {
            let mut heads = stream::iter(objects.keys().cloned())
                .map(|uri| async move {
                    let head = storage.head(&uri).await;
                    (uri, head)
                })
                .buffer_unordered(LAYER_FETCH_CONCURRENCY);
            let mut sizes = HashMap::with_capacity(objects.len());
            while let Some((uri, head)) = heads.next().await {
                match head.map_err(TermIndexError::Storage) {
                    Ok(meta) => {
                        sizes.insert(uri, meta.size);
                    }
                    Err(e) if e.calls_for_rebuild() => return Ok(RootObjects::Missing),
                    Err(e) => return Err(e),
                }
            }
            sizes
        }
    };
    let mut prefixes = stream::iter(layouts)
        .map(|hash| async move {
            let layout = storage
                .get_range(&slice_uri(&hash), 0..format::SLICE_VERSION_PREFIX_LEN)
                .await
                .map_err(TermIndexError::Storage)
                .and_then(|prefix| format::slice_predates_heads(&prefix));
            (hash, layout)
        })
        .buffer_unordered(LAYER_FETCH_CONCURRENCY);
    // A live layer from before level heads names documents by row, which a
    // fold cannot turn into the superfiles' own ids: the index is built
    // again from the superfiles, once, and serves through the tiers until
    // then.
    while let Some((_, layout)) = prefixes.next().await {
        match layout {
            Ok(true) => return Ok(RootObjects::Missing),
            Ok(false) => {}
            Err(e) if e.calls_for_rebuild() => return Ok(RootObjects::Missing),
            Err(e) => return Err(e),
        }
    }
    seen.lock()
        .expect("term-index objects seen")
        .extend(objects.values().copied());
    let mut sized = false;
    for slice in root
        .layers
        .iter_mut()
        .flat_map(|layer| &mut layer.slices)
        .filter(|slice| slice.len == 0)
    {
        if let Some(&size) = sizes.get(&slice_uri(&slice.content_hash)) {
            slice.len = size;
            sized = true;
        }
    }
    Ok(RootObjects::Present { sized })
}

/// Every object under the index's prefix, by storage URI, with its size.
/// One listing: providers list by path, so it cannot be split by key.
async fn list_objects(
    storage: &Arc<dyn StorageProvider>,
) -> Result<HashMap<String, u64>, TermIndexError> {
    Ok(storage
        .list_with_prefix_metadata(STORAGE_PREFIX)
        .await
        .map_err(TermIndexError::Storage)?
        .into_iter()
        .map(|(uri, meta)| (uri, meta.size))
        .collect())
}

/// The delta layers committed on top of `prior` to reach `current`, or
/// `None` when `current` was not built on `prior` (e.g. another optimize
/// replaced it, or a commit folded layers `prior` holds).
///
/// Those deltas name superfiles only by ordinals at or past `prior`'s
/// length. The checks below cannot see posting ordinals; it holds because
/// the delta writers, `prepare_delta` and `append_reserved`, number from at
/// or past the length of the root they extend. A new root writer must keep
/// it.
fn layers_since<'a>(prior: &Root, current: &'a Root) -> Option<&'a [Layer]> {
    (current.superfiles.starts_with(&prior.superfiles)
        && current.id_mins.starts_with(&prior.id_mins)
        && current.layers.starts_with(&prior.layers))
    .then(|| &current.layers[prior.layers.len()..])
}

/// `base`, a renumbering fold optimize made of `prior`, with the layers commits added on top of
/// `prior` to reach `current` appended as they are. No slice is read or written, so a retry costs
/// one root.
///
/// The deltas name ordinals at or past `prior`'s length (see
/// [`layers_since`]), so `base` is padded with nil entries up to that
/// length and `current`'s superfiles past it are carried over. `None` when
/// `current` was not built on `prior`, or when `base` lists more superfiles
/// than `prior` and its ordinals would collide with the deltas'.
fn rebase(base: &Root, prior: &Root, current: &Root) -> Option<Root> {
    let deltas = layers_since(prior, current)?;
    let len = prior.superfiles.len();
    if base.superfiles.len() > len {
        return None;
    }
    // Nothing landed on top of `prior`: the fold stands alone, unpadded.
    if deltas.is_empty() && current.superfiles.len() == len {
        return Some(base.clone());
    }
    let padding = len - base.superfiles.len();
    let mut root = base.clone();
    root.superfiles.extend(repeat_n(Uuid::nil(), padding));
    root.superfiles
        .extend_from_slice(&current.superfiles[len..]);
    root.id_mins.extend(repeat_n(0, padding));
    root.id_mins.extend_from_slice(&current.id_mins[len..]);
    root.layers.extend_from_slice(deltas);
    Some(root)
}

/// The biggest layer a commit folds: an eighth of a slice (1 MiB by default), as a commit folds
/// 8 layers into one slice. 8 like-sized layers fit a slice only when each is at most this, so
/// like-sized commits fold exactly as they would with no limit.
///
/// ```text
///  oldest                                                    newest
///  [ 40 MiB ][ 12 MiB ][ 3 MiB ]  |  [ 900 KiB ][ 120 KiB ][ 8 KiB ]
///  <------ optimize folds ------>    <-------- commits fold -------->
/// ```
///
/// - A commit never folds a layer above the line, or across one; its folds that come out
///   above the line are optimize's from then on.
/// - While commits race optimize, optimize leaves them the newest layers below the line (see
///   [`commit_tail`]), so neither folds a layer the other is reading.
/// - With no commits racing, optimize folds every layer.
pub(crate) fn commit_layer_max(slice_target_bytes: usize) -> u64 {
    (slice_target_bytes / FOLD_FAN_OUT) as u64
}

/// How many of the newest `layers` are at most `max` bytes each: the ones optimize leaves to
/// commits while they race it.
fn commit_tail(layers: &[Layer], max: u64) -> usize {
    layers
        .iter()
        .rev()
        .take_while(|layer| layer_bytes(layer) <= max)
        .count()
}

/// Tables where commits raced optimize, keyed by the first superfile in their index, with the index
/// root the last such optimize saw. Kept for the process, not on the table handle, as an optimizer
/// opens the table again every pass. Superfile ids are random, so two tables never share a key.
static RACING_COMMITS: LazyLock<Mutex<HashMap<Uuid, String>>> = LazyLock::new(Mutex::default);

/// Past this many tables, one is forgotten for each new one; that table then loses one fold.
const RACING_COMMITS_MAX: usize = 4096;

/// Whether commits raced this table's last optimize. If its index root is still at `at`, the one
/// last seen, no commit landed since: the table is quiet, so it is forgotten. Else `at` is noted.
pub(crate) fn commits_racing(root: &Root, at: Option<&str>) -> bool {
    let (Some(table), Some(at)) = (racing_key(root), at) else {
        return false;
    };
    let mut racing = RACING_COMMITS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    match racing.get_mut(&table) {
        None => false,
        Some(noted) if noted == at => {
            racing.remove(&table);
            false
        }
        Some(noted) => {
            at.clone_into(noted);
            true
        }
    }
}

/// Remembers that commits race this table, as of its index root at `at` (see [`commits_racing`]).
pub(crate) fn note_commits_racing(root: &Root, at: &str) {
    let Some(table) = racing_key(root) else {
        return;
    };
    let mut racing = RACING_COMMITS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if racing.len() >= RACING_COMMITS_MAX
        && !racing.contains_key(&table)
        && let Some(&forgotten) = racing.keys().next()
    {
        racing.remove(&forgotten);
    }
    racing.insert(table, at.to_owned());
}

/// The table's key: the first superfile in its index. `None` when that is a blank (nil) slot, which
/// every index rebuilt from an empty fold starts with, so those would all share one key.
fn racing_key(root: &Root) -> Option<Uuid> {
    root.superfiles.first().copied().filter(|id| !id.is_nil())
}

/// `base`, a fold optimize made of `prior`, applied to `current`, the index commits published
/// since: as an edit ([`fold_as_edit`]), or for a renumbering fold with the commits' layers
/// appended ([`rebase`]). `None` when it no longer applies and has to be made again.
fn apply_fold(base: &Root, prior: &Root, current: &Root, renumbers: bool) -> Option<Root> {
    match renumbers {
        true => rebase(base, prior, current),
        false => fold_as_edit(base, prior, current),
    }
}

/// The fold as an edit: its output replaces the layers it folded wherever they now sit in
/// `current`, and every layer commits added or folded around them stays.
///
/// ```text
///  prior:    [0][1][2][3]          the fold took 1 and 2 -> F
///  current:  [0][1][2][3][4][5]    commits added 4 and 5
///  result:   [0][F][3][4][5]
/// ```
///
/// The superfile list is `current`'s, as commits only append to it. `None` when a folded layer is
/// gone from `current` or no longer next to the others; layers are compared whole, so any change
/// counts as gone.
fn fold_as_edit(base: &Root, prior: &Root, current: &Root) -> Option<Root> {
    if !current.superfiles.starts_with(&prior.superfiles)
        || !current.id_mins.starts_with(&prior.id_mins)
    {
        return None;
    }
    let head = prior
        .layers
        .iter()
        .zip(&base.layers)
        .take_while(|(was, is)| was == is)
        .count();
    let tail = prior.layers[head..]
        .iter()
        .rev()
        .zip(base.layers[head..].iter().rev())
        .take_while(|(was, is)| was == is)
        .count();
    let replaced = &prior.layers[head..prior.layers.len() - tail];
    let output = &base.layers[head..base.layers.len() - tail];
    if replaced.is_empty() {
        return output.is_empty().then(|| current.clone());
    }
    let at = current
        .layers
        .windows(replaced.len())
        .position(|run| run == replaced)?;
    let mut root = current.clone();
    root.layers
        .splice(at..at + replaced.len(), output.iter().cloned());
    Some(root)
}

/// The slice bytes `layer` holds, as the root records them.
fn layer_bytes(layer: &Layer) -> u64 {
    layer.slices.iter().map(|slice| slice.len).sum()
}

/// `layer`'s size level: its bytes as a power of [`FOLD_FAN_OUT`].
fn layer_level(layer: &Layer) -> f64 {
    (layer_bytes(layer).max(1) as f64).log(FOLD_FAN_OUT as f64)
}

/// Download every slice of `layers` into `dir`, verified against its
/// hash, [`LAYER_FETCH_CONCURRENCY`] at a time, and return each layer's
/// slice files in key order. A slice or tier object two layers share is
/// fetched once. Each slice's tier object lands in `dir` too, named by
/// [`tier_path`], so a merge finds it beside the slice. The bytes skip the manifest
/// disk cache: a merge reads each object once, and filling the cache with
/// the whole index would evict what queries use.
pub(crate) async fn download_layers(
    storage: &Arc<dyn StorageProvider>,
    layers: &[Layer],
    dir: &Path,
    reuse: Option<&Path>,
) -> Result<Vec<Vec<SliceFile>>, TermIndexError> {
    let jobs = objects_once(layers).into_iter().map(|(hash, tier)| {
        let storage = Arc::clone(storage);
        let (dir, reuse) = (dir.to_path_buf(), reuse.map(Path::to_path_buf));
        async move {
            if let Some(reuse) = reuse
                && link_reused(&reuse, &dir, hash.as_ref(), tier.as_ref()).await
            {
                return Ok(());
            }
            fetch_slice_and_tier(storage.as_ref(), &dir, hash.as_ref(), tier.as_ref()).await
        }
    });
    run_bounded(LAYER_FETCH_CONCURRENCY, "layer fetch", jobs).await?;
    Ok(slice_files(dir, layers))
}

/// The slices and tier objects `layers` name, each once, as `(slice, tier)`
/// pairs with an object already listed left out. A slice's hash does not
/// cover its tier, so two layers can name one slice over different tiers;
/// each object is listed by its own hash.
fn objects_once(layers: &[Layer]) -> Vec<(Option<ContentHash>, Option<ContentHash>)> {
    let (mut slices, mut tiers) = (HashSet::new(), HashSet::new());
    layers
        .iter()
        .flat_map(|layer| &layer.slices)
        .map(|slice| {
            (
                slices
                    .insert(slice.content_hash)
                    .then_some(slice.content_hash),
                slice.tier.filter(|tier| tiers.insert(*tier)),
            )
        })
        .filter(|(hash, tier)| hash.is_some() || tier.is_some())
        .collect()
}

/// Link the slice named by `hash` and the tier object `tier`, each when
/// given, from `reuse` into `dir`; false, leaving neither, when `reuse`
/// lacks either.
async fn link_reused(
    reuse: &Path,
    dir: &Path,
    hash: Option<&ContentHash>,
    tier: Option<&ContentHash>,
) -> bool {
    let path = hash.map(|hash| slice_file_path(dir, hash));
    let linked = match (hash, &path) {
        (Some(hash), Some(path)) => async_fs::hard_link(slice_file_path(reuse, hash), path)
            .await
            .is_ok(),
        _ => true,
    } && match tier {
        Some(tier) => async_fs::hard_link(tier_path(reuse, tier), tier_path(dir, tier))
            .await
            .is_ok(),
        None => true,
    };
    if !linked && let Some(path) = path {
        let _ = async_fs::remove_file(path).await;
    }
    linked
}

/// Fetch the slice named by `hash` and the tier object `tier`, each when
/// given, into `dir`, each verified against its hash. One object is
/// resident at a time: the slice is on disk before the tier is fetched.
async fn fetch_slice_and_tier(
    storage: &dyn StorageProvider,
    dir: &Path,
    hash: Option<&ContentHash>,
    tier: Option<&ContentHash>,
) -> Result<(), TermIndexError> {
    if let Some(hash) = hash {
        let bytes = fetch_verified(storage, None, &slice_uri(hash), hash).await?;
        write_object(slice_file_path(dir, hash), bytes).await?;
    }
    if let Some(tier) = tier {
        let bytes = fetch_verified(storage, None, &tier_uri(tier), tier).await?;
        write_object(tier_path(dir, tier), bytes).await?;
    }
    Ok(())
}

/// Where `download_layers` puts the slice named by `hash` under `dir`.
fn slice_file_path(dir: &Path, hash: &ContentHash) -> PathBuf {
    dir.join(format!("{}.slice", hash.to_hex()))
}

/// Bytes a merge first reads from a streamed tier object at a time.
pub(crate) const REMOTE_TIER_WINDOW_BYTES: u64 = 8 * 1024 * 1024;

/// Bytes a streamed tier window grows to while a merge reads the object
/// front to back, so a hot term's tier is read in large requests.
pub(crate) const REMOTE_TIER_WINDOW_MAX_BYTES: u64 = 32 * 1024 * 1024;

/// Most bytes a streamed tier window the merge reads holds: a window
/// fetched ahead joined to the tail of the one before it, which is shorter
/// than a window.
const REMOTE_TIER_JOINED_WINDOW_BYTES: u64 = 2 * REMOTE_TIER_WINDOW_MAX_BYTES;

/// Memory a streamed cursor holds: the slice it reads and the next one
/// being fetched; the tier window it reads, joined at most; the next one
/// being fetched; and the window before, which terms queued for encoding
/// still hold.
const STREAM_CURSOR_BYTES: u64 = 2 * build::SLICE_TARGET_BYTES as u64
    + REMOTE_TIER_JOINED_WINDOW_BYTES
    + REMOTE_TIER_WINDOW_MAX_BYTES
    + REMOTE_TIER_JOINED_WINDOW_BYTES;

/// HEAD requests in flight when a streamed fold sizes its tier objects.
const TIER_HEAD_CONCURRENCY: usize = 256;

/// A slice a fold streams from storage instead of downloading: the merge
/// fetches it, and windows of its tier object, as it reaches them. A slice
/// is checked against its hash; a tier window's chunks are checked against
/// their blocks' CRCs as the merge reads them, as the hash covers only the
/// whole object.
#[derive(Clone)]
pub(crate) struct RemoteSlice {
    storage: Arc<dyn StorageProvider>,
    runtime: Handle,
    hash: ContentHash,
    tier: Option<ContentHash>,
    pub(crate) len: u64,
    /// The tier object's length; zero when the slice names none.
    pub(crate) tier_len: u64,
}

impl fmt::Debug for RemoteSlice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteSlice")
            .field("hash", &self.hash)
            .finish()
    }
}

impl RemoteSlice {
    /// Start fetching the whole slice on the runtime.
    pub(crate) fn spawn_fetch(&self) -> task::JoinHandle<Result<Bytes, TermIndexError>> {
        let (storage, hash) = (Arc::clone(&self.storage), self.hash);
        self.runtime.spawn(async move {
            fetch_verified(storage.as_ref(), None, &slice_uri(&hash), &hash).await
        })
    }

    /// Wait, from a thread outside the runtime, for a fetch
    /// [`RemoteSlice::spawn_fetch`] started.
    pub(crate) fn wait(
        &self,
        fetch: task::JoinHandle<Result<Bytes, TermIndexError>>,
    ) -> Result<Bytes, TermIndexError> {
        self.runtime
            .block_on(fetch)
            .map_err(|e| TermIndexError::Build(format!("slice fetch: {e}")))?
    }

    /// Start fetching bytes `range` of the tier object on the runtime.
    pub(crate) fn spawn_tier_range(
        &self,
        range: Range<u64>,
    ) -> task::JoinHandle<Result<Bytes, TermIndexError>> {
        let (storage, tier) = (Arc::clone(&self.storage), self.tier);
        self.runtime.spawn(async move {
            let tier = tier.ok_or_else(|| {
                TermIndexError::Build("tier read of a slice that names none".into())
            })?;
            storage
                .get_range(&tier_uri(&tier), range)
                .await
                .map_err(TermIndexError::Storage)
        })
    }
}

/// `layers`' slices as a streamed fold reads them: from `reuse` where an
/// earlier fold of the call kept one, else from storage. Each tier object's
/// length comes from `tier_lens`, which holds what the call's folds stored;
/// the rest are asked of storage once, by one listing when there are many.
async fn stream_sources(
    storage: &Arc<dyn StorageProvider>,
    layers: &[Layer],
    reuse: Option<&Path>,
    tier_lens: &Mutex<HashMap<ContentHash, u64>>,
) -> Result<Vec<Vec<SliceFile>>, TermIndexError> {
    // A slice kept in `reuse` is read there only with its tier object
    // beside it; a kept slice whose tier is gone is streamed whole. One
    // blocking task checks them all: a round trip to the blocking pool per
    // file costs tens of seconds on a fold of tens of thousands of slices.
    let kept: HashMap<(ContentHash, Option<ContentHash>), PathBuf> = match reuse {
        Some(reuse) => {
            let (reuse, wanted) = (
                reuse.to_path_buf(),
                layers
                    .iter()
                    .flat_map(|layer| &layer.slices)
                    .map(|slice| (slice.content_hash, slice.tier))
                    .collect::<Vec<_>>(),
            );
            task::spawn_blocking(move || {
                wanted
                    .into_iter()
                    .filter(|(_, tier)| tier.is_none_or(|tier| tier_path(&reuse, &tier).exists()))
                    .map(|pair| (pair, slice_file_path(&reuse, &pair.0)))
                    .filter(|(_, path)| path.exists())
                    .collect()
            })
            .await
            .map_err(|e| TermIndexError::Build(format!("kept inputs: {e}")))?
        }
        None => HashMap::new(),
    };
    let missing: Vec<ContentHash> = {
        let known = tier_lens.lock().expect("tier lengths");
        layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .filter(|slice| !kept.contains_key(&(slice.content_hash, slice.tier)))
            .filter_map(|slice| slice.tier)
            .filter(|tier| !known.contains_key(tier))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect()
    };
    let listed = match missing.len() > CHECK_LIST_MIN_OBJECTS {
        true => list_objects(storage).await?,
        false => HashMap::new(),
    };
    // A store whose listing is empty answers tier by tier.
    let found: Vec<(ContentHash, u64)> = match listed.is_empty() {
        false => {
            missing
                .iter()
                .map(|tier| {
                    listed
                        .get(&tier_uri(tier))
                        .map(|&len| (*tier, len))
                        // Absent as a HEAD finds it absent: a lost object
                        // the index is rebuilt over.
                        .ok_or_else(|| {
                            TermIndexError::Storage(StorageError::NotFound {
                                uri: tier_uri(tier),
                            })
                        })
                })
                .collect::<Result<_, _>>()?
        }
        true => {
            stream::iter(missing.into_iter().map(|tier| {
                let storage = Arc::clone(storage);
                async move {
                    storage
                        .head(&tier_uri(&tier))
                        .await
                        .map(|meta| (tier, meta.size))
                        .map_err(TermIndexError::Storage)
                }
            }))
            .buffer_unordered(TIER_HEAD_CONCURRENCY)
            .try_collect()
            .await?
        }
    };
    let lens = {
        let mut lens = tier_lens.lock().expect("tier lengths");
        lens.extend(found);
        lens.clone()
    };
    let runtime = Handle::current();
    Ok(layers
        .iter()
        .map(|layer| {
            layer
                .slices
                .iter()
                .map(|slice| {
                    let kept = kept.get(&(slice.content_hash, slice.tier)).cloned();
                    SliceFile {
                        source: match kept {
                            Some(path) => SliceSource::Local(path),
                            None => SliceSource::Remote(RemoteSlice {
                                storage: Arc::clone(storage),
                                runtime: runtime.clone(),
                                hash: slice.content_hash,
                                tier: slice.tier,
                                len: slice.len,
                                tier_len: slice
                                    .tier
                                    .and_then(|tier| lens.get(&tier).copied())
                                    .unwrap_or(0),
                            }),
                        },
                        first_key: slice.first_key.clone(),
                        last_key: slice.last_key.clone(),
                        base: layer.base,
                        tier: slice.tier,
                    }
                })
                .collect()
        })
        .collect())
}

/// `layers`' slices as the files `download_layers` places under
/// `dir`, each with the key range its layer entry records.
pub(crate) fn slice_files(dir: &Path, layers: &[Layer]) -> Vec<Vec<SliceFile>> {
    layers
        .iter()
        .map(|layer| {
            layer
                .slices
                .iter()
                .map(|slice| SliceFile {
                    source: SliceSource::Local(slice_file_path(dir, &slice.content_hash)),
                    first_key: slice.first_key.clone(),
                    last_key: slice.last_key.clone(),
                    base: layer.base,
                    tier: slice.tier,
                })
                .collect()
        })
        .collect()
}

/// Write freshly built slices into `dir`, each with the key range its
/// layer entry in `refs` records, so a merge finds them where
/// [`download_layers`] would have put them.
#[cfg(test)]
pub(crate) fn spill_slices(
    dir: &Path,
    layer: &Layer,
    slices: Vec<(ContentHash, BuiltBytes)>,
) -> Result<Vec<SliceFile>, TermIndexError> {
    let refs: HashMap<ContentHash, &SliceRef> =
        layer.slices.iter().map(|r| (r.content_hash, r)).collect();
    slices
        .into_iter()
        .map(|(hash, built)| {
            let r = refs.get(&hash).ok_or_else(|| {
                TermIndexError::Build("a built slice its layer does not list".into())
            })?;
            let path = dir.join(format!("{}.slice", hash.to_hex()));
            place_built(&path, built)?;
            Ok(SliceFile {
                source: SliceSource::Local(path),
                base: layer.base,
                first_key: r.first_key.clone(),
                last_key: r.last_key.clone(),
                tier: r.tier,
            })
        })
        .collect()
}

/// Put `built` at `path`: a resident object is written, a spilled one is
/// linked or copied from where the build left it.
#[cfg(test)]
fn place_built(path: &Path, built: BuiltBytes) -> Result<(), TermIndexError> {
    match built {
        BuiltBytes::Resident(bytes) => fs::write(path, bytes)?,
        BuiltBytes::Spilled { path: from, .. } => {
            if from != path && fs::hard_link(&from, path).is_err() {
                fs::copy(&from, path)?;
            }
        }
    }
    Ok(())
}

/// One ranged read of a tier object: the chunks of `refs`, which lie in
/// `start..end` back to back, parsed and every block verified on the pool.
/// Returns the bytes fetched and the chunks, each with its place among
/// the run's chunks.
async fn read_span(
    storage: Arc<dyn StorageProvider>,
    uri: &str,
    start: u64,
    end: Option<u64>,
    refs: Vec<(usize, TierChunkRef)>,
) -> Result<(u64, Vec<(usize, Arc<TierChunkData>)>), TermIndexError> {
    let end = end.ok_or_else(|| TermIndexError::Malformed("tier chunk range".into()))?;
    let bytes = storage.get_range(uri, start..end).await?;
    if bytes.len() as u64 != end - start {
        return Err(TermIndexError::Malformed("short tier read".into()));
    }
    let fetched = bytes.len() as u64;
    let chunks = run_on_pool(None, "tier chunk verify", move || {
        let mut out = Vec::with_capacity(refs.len());
        for (i, chunk) in refs {
            let at = (chunk.offset - start) as usize;
            let chunk_bytes = bytes.slice(at..at + chunk.len as usize);
            let dir = Arc::new(TierDirectory::parse(&chunk_bytes, chunk.n_blocks)?);
            if dir.chunk_len() as u64 != chunk.len {
                return Err(TermIndexError::Malformed(
                    "tier chunk directory does not match the run's chunk length".into(),
                ));
            }
            let mut bodies = Vec::with_capacity(dir.n_blocks());
            for b in 0..dir.n_blocks() {
                let body = chunk_bytes.slice(dir.block_range(b));
                dir.verify_block(b, &body)?;
                bodies.push(body);
            }
            out.push((i, Arc::new(TierChunkData { dir, bodies })));
        }
        Ok::<_, TermIndexError>(out)
    })
    .await
    .map_err(|e| TermIndexError::Open(QueryError::Internal(e.to_string())))??;
    Ok((fetched, chunks))
}

/// Write freshly built tier objects into `dir`, each named by its own hash
/// beside the spilled slices of `slices` that name it, so a merge finds
/// them where [`download_layers`] would have put them.
#[cfg(test)]
pub(crate) fn spill_tiers(
    dir: &Path,
    slices: &[format::SliceRef],
    tiers: Vec<(ContentHash, BuiltBytes)>,
) -> Result<(), TermIndexError> {
    let named: HashSet<ContentHash> = slices.iter().filter_map(|s| s.tier).collect();
    for (hash, built) in tiers {
        if !named.contains(&hash) {
            return Err(TermIndexError::Build(
                "a built tier object no slice names".into(),
            ));
        }
        place_built(&tier_path(dir, &hash), built)?;
    }
    Ok(())
}

/// Fetch a content-addressed object, through the manifest disk cache when
/// one is attached: a hit is served from local disk, already verified by
/// the cache; a miss is fetched, hash-verified, and written back
/// best-effort. The hash check is the only integrity check either tier
/// gets.
async fn fetch_verified(
    storage: &dyn StorageProvider,
    disk_cache: Option<&Arc<MetadataDiskCache>>,
    uri: &str,
    hash: &ContentHash,
) -> Result<Bytes, TermIndexError> {
    if let Some(cache) = disk_cache
        && let Some(cached) = cache.get(hash).await
    {
        return Ok(Bytes::from(cached));
    }
    let bytes = fetch_from_storage(storage, uri, hash).await?;
    if let Some(cache) = disk_cache {
        cache.put(*hash, bytes.clone()).await;
    }
    Ok(bytes)
}

/// [`fetch_verified`] for a caller about to use the bytes, which does not
/// wait for the copy of a small object ([`SMALL_SLICE_BYTES`]) to be written
/// and synced to the local disk. Every commit writes a new root and, for a few
/// rows, a small slice, so the first read or write after one always misses
/// the disk cache. The copy is saved by a task of its own, and the cache
/// answers from memory until it lands. Past
/// [`BACKGROUND_SAVES`] at once, and for a larger object, the caller waits.
async fn fetch_to_use(
    storage: &dyn StorageProvider,
    disk_cache: Option<&Arc<MetadataDiskCache>>,
    uri: &str,
    hash: &ContentHash,
) -> Result<Bytes, TermIndexError> {
    let Some(cache) = disk_cache else {
        return fetch_from_storage(storage, uri, hash).await;
    };
    if let Some(cached) = cache.get(hash).await {
        return Ok(Bytes::from(cached));
    }
    let bytes = fetch_from_storage(storage, uri, hash).await?;
    let turn = match bytes.len() as u64 <= SMALL_SLICE_BYTES {
        true => BACKGROUND_SAVE_TURNS.try_acquire().ok(),
        false => None,
    };
    match turn {
        Some(turn) => {
            if let Ok(saving) = cache.begin_put(*hash, bytes.clone()) {
                task::spawn(async move {
                    let _ = saving.await;
                    drop(turn);
                });
            }
        }
        None => {
            cache.put(*hash, bytes.clone()).await;
        }
    }
    Ok(bytes)
}

/// Fetch a content-addressed object from storage and check its hash.
async fn fetch_from_storage(
    storage: &dyn StorageProvider,
    uri: &str,
    hash: &ContentHash,
) -> Result<Bytes, TermIndexError> {
    let (bytes, _meta) = storage.get(uri).await?;
    // Hashing a slice of several megabytes on the async worker would
    // stall every other unit that worker polls, so it runs off-thread.
    let expected = *hash;
    let to_check = bytes.clone();
    let matches =
        tokio::task::spawn_blocking(move || ContentHash::of(to_check.as_ref()) == expected)
            .await
            .map_err(|e| TermIndexError::Build(format!("hash task: {e}")))?;
    if !matches {
        return Err(TermIndexError::HashMismatch);
    }
    Ok(bytes)
}

/// Fetch, hash-verify and parse the root a manifest references.
#[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
pub(crate) async fn load_root(
    storage: &dyn StorageProvider,
    reference: &RoutingRef,
) -> Result<Root, TermIndexError> {
    load_root_through(storage, None, reference).await
}

/// [`load_root`] through the manifest disk cache, when one is attached.
pub(crate) async fn load_root_through(
    storage: &dyn StorageProvider,
    disk_cache: Option<&Arc<MetadataDiskCache>>,
    reference: &RoutingRef,
) -> Result<Root, TermIndexError> {
    let bytes = fetch_to_use(storage, disk_cache, &reference.uri, &reference.content_hash).await?;
    Root::decode(&bytes)
}

/// A term's run from one slice, with the slice's tier object when the
/// slice has one: what a run's chunk offsets are relative to.
#[derive(Debug, Clone)]
#[cfg_attr(test, derive(PartialEq))]
pub(crate) struct SliceRun {
    pub(crate) tier_object: Option<ContentHash>,
    /// The run, its postings' and inline tier entries' ordinals made
    /// absolute by its layer's base; the tier chunks the run names store
    /// ordinals relative to `base` still.
    pub(crate) run: Run,
    pub(crate) base: u32,
}

/// A term's postings across its runs, in layer order.
pub(crate) fn postings_of(runs: &[SliceRun]) -> impl Iterator<Item = &Posting> {
    runs.iter().flat_map(|r| r.run.postings.iter())
}

/// The resident half of the index, plus the slices kept in its tier chunk
/// cache, whole or as block indexes. Slices are immutable and
/// content-addressed, so nothing kept goes stale.
pub(crate) struct TermIndex {
    root: Root,
    /// The root's storage URI — the identity a manifest pins, and what a
    /// cache compares to decide whether a loaded index is still current.
    root_uri: String,
    /// Every superfile the root lists, with its smallest doc id. A live
    /// superfile absent from it was committed before the index existed
    /// and is routed the old way.
    indexed: HashMap<Uuid, i128>,
    storage: Arc<dyn StorageProvider>,
    disk_cache: Option<Arc<MetadataDiskCache>>,
    /// What this index keeps resident, shared with the indexes of the roots
    /// before and after it: slices (whole or as block indexes), tier chunks
    /// by `(tier object, chunk offset)`, and decoded head levels, each under
    /// a budget of [`RESIDENT_SLICE_BUDGET_BYTES`]. A tier chunk is the unit
    /// so a merge's reads cost a lookup per region, not per block.
    tier_chunks: TierChunkCache,
    /// Decoded runs by key; see [`RESIDENT_RUNS`]. A std mutex: nothing
    /// awaits while it is held.
    runs: std::sync::Mutex<Resident<Vec<u8>, Arc<Vec<SliceRun>>>>,
    /// Checked slices up to this size are read whole; see [`SMALL_SLICE_BYTES`].
    small_slice_bytes: u64,
    /// Most block-index bytes an open reads ahead; see [`PRELOADED_INDEX_MAX_BYTES`].
    preload_max_bytes: u64,
    /// Most slices whose block indexes an open reads ahead; see [`PRELOADED_INDEX_MAX_SLICES`].
    preload_max_slices: usize,
    /// Largest span of runs read beside its block; see [`BLOCK_RUNS_READ_MAX_BYTES`].
    block_runs_max_bytes: u64,
    /// Which slices read by range are read whole in the background.
    promote: Promote,
    /// Bytes of each batched lookup's [`FetchBudget`].
    fetch_budget_bytes: u32,
    /// Requests each batched lookup has in flight at most; see
    /// [`SLICE_REQUESTS_AT_ONCE`].
    requests_at_once: usize,
    /// Where long lookups decode slices; `None` is the global pool.
    lookup_pool: Option<Arc<ThreadPool>>,
    /// The first object of this index a read found gone from storage. Objects
    /// are content-addressed and never rewritten, so one gone stays gone: the
    /// index cannot answer for what it routes through that object, and the
    /// manifest stops handing it out (see `ManifestPartLoader::term_index`).
    missing: Arc<OnceLock<String>>,
    /// Where every object a read finds gone is also noted, shared with the
    /// handle's loaders, so the roots after this one are read around too.
    gone: GoneObjects,
}

/// `result` of reading `asked`, which a `NotFound` keeps in `missing` and
/// notes in `gone`. It is `asked`, not the key the error names: storage under
/// a prefix (a companion table's) names the prefixed key, and the root names
/// its objects without one.
fn note_missing<T>(
    missing: &OnceLock<String>,
    gone: &GoneObjects,
    asked: &str,
    result: Result<T, TermIndexError>,
) -> Result<T, TermIndexError> {
    if let Err(TermIndexError::Storage(StorageError::NotFound { .. })) = &result {
        gone.note(asked);
        let _ = missing.set(asked.to_owned());
    }
    result
}

/// The first tick a use of a [`Resident`] entry takes. Entries taken in
/// ahead of any use ([`Resident::insert_unused`]) count up from 0 below it, so
/// every one of them is older than every entry used, and the first taken in is
/// the oldest of them.
const RESIDENT_FIRST_USE_TICK: u64 = 1 << 62;

/// A bounded resident set, least recently used first out: `weigh` gives
/// each value's cost against `budget`, and a read refreshes recency, so a
/// burst that cycles through more than fits keeps what it keeps touching.
pub(crate) struct Resident<K, V> {
    map: HashMap<K, (V, u64)>,
    by_use: std::collections::BTreeMap<u64, K>,
    tick: u64,
    /// The tick the next entry taken in ahead of any use takes.
    unused_tick: u64,
    total: usize,
    budget: usize,
    weigh: fn(&V) -> usize,
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> Resident<K, V> {
    fn new(budget: usize, weigh: fn(&V) -> usize) -> Self {
        Self {
            map: HashMap::new(),
            by_use: std::collections::BTreeMap::new(),
            tick: RESIDENT_FIRST_USE_TICK,
            unused_tick: 0,
            total: 0,
            budget,
            weigh,
        }
    }

    /// Budget left before an insert has to push something out.
    fn room(&self) -> usize {
        self.budget.saturating_sub(self.total)
    }

    /// What `key` weighs against the budget, or 0 when it is not held.
    fn weight_of(&self, key: &K) -> usize {
        self.map
            .get(key)
            .map_or(0, |(value, _)| (self.weigh)(value))
    }

    /// Whether `key` is held, without counting a use.
    fn holds(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    fn get(&mut self, key: &K) -> Option<V> {
        let (value, used) = self.map.get_mut(key)?;
        self.tick += 1;
        self.by_use.remove(used);
        *used = self.tick;
        self.by_use.insert(self.tick, key.clone());
        Some(value.clone())
    }

    /// Insert `value` for `key`, replacing what `key` held, and return every
    /// value that left the set.
    fn replace(&mut self, key: K, value: V) -> Vec<V> {
        let mut gone: Vec<V> = self.remove(&key).into_iter().collect();
        gone.extend(self.insert(key, value));
        gone
    }

    /// Take `key` out if resident.
    fn remove(&mut self, key: &K) -> Option<V> {
        let (gone, used) = self.map.remove(key)?;
        self.by_use.remove(&used);
        self.total -= (self.weigh)(&gone);
        Some(gone)
    }

    /// Insert unless resident, evicting least recently used until it fits.
    /// Returns the evicted values, so a caller holding a lock over the set can
    /// free them after releasing it.
    fn insert(&mut self, key: K, value: V) -> Vec<V> {
        let mut evicted = Vec::new();
        if self.map.contains_key(&key) {
            return evicted;
        }
        let weight = (self.weigh)(&value);
        while self.total + weight > self.budget
            && let Some((_, old)) = self.by_use.pop_first()
            && let Some((gone, _)) = self.map.remove(&old)
        {
            self.total -= (self.weigh)(&gone);
            evicted.push(gone);
        }
        self.total += weight;
        self.tick += 1;
        self.by_use.insert(self.tick, key.clone());
        self.map.insert(key, (value, self.tick));
        evicted
    }

    /// Insert `value` for `key`, unless resident, as an entry no read has used
    /// yet: older than every used entry, so the first to go, and never pushing
    /// one of those out. It evicts only other unused entries to fit, the
    /// oldest first, and is left out, evicting nothing, when they cannot make
    /// room. A read of it ([`Self::get`]) makes it used. Returns the evicted
    /// values.
    fn insert_unused(&mut self, key: K, value: V) -> Vec<V> {
        let mut evicted = Vec::new();
        if self.map.contains_key(&key) || self.unused_tick == RESIDENT_FIRST_USE_TICK {
            return evicted;
        }
        let weight = (self.weigh)(&value);
        // The oldest unused entries that make room, before any is evicted.
        let mut room = self.room();
        let mut out = Vec::new();
        for (_, old) in self.by_use.range(..RESIDENT_FIRST_USE_TICK) {
            if room >= weight {
                break;
            }
            room += self.weight_of(old);
            out.push(old.clone());
        }
        if room < weight {
            return evicted;
        }
        for old in out {
            evicted.extend(self.remove(&old));
        }
        self.total += weight;
        self.by_use.insert(self.unused_tick, key.clone());
        self.map.insert(key, (value, self.unused_tick));
        self.unused_tick += 1;
        evicted
    }
}

/// Whether the term index can answer `leaf`: a non-empty term list or a
/// UTF-8 prefix on a column the table has, or an `OR` whose every branch
/// holds such a leaf. A branch without one could match anywhere.
pub(crate) fn routable(leaf: &PruneLeaf, snapshot: &ManifestSnapshot) -> bool {
    match leaf {
        PruneLeaf::TermPresence { column, terms, .. } => {
            !terms.is_empty() && snapshot.field_id(column).is_some() && all_listed(terms)
        }
        PruneLeaf::Prefix { column, prefix } => {
            snapshot.field_id(column).is_some()
                && str::from_utf8(prefix).is_ok()
                && listed_in_term_index(prefix)
        }
        PruneLeaf::AnyOf(branches) => branches
            .iter()
            .all(|branch| branch.iter().any(|leaf| routable(leaf, snapshot))),
        _ => false,
    }
}

/// A routable term leaf's column, terms and mode; `None` for any other leaf.
fn term_leaf<'a>(
    leaf: &'a PruneLeaf,
    snapshot: &ManifestSnapshot,
) -> Option<(FieldId, &'a [String], BoolMode)> {
    match leaf {
        PruneLeaf::TermPresence {
            column,
            terms,
            mode,
        } if !terms.is_empty() && all_listed(terms) => {
            Some((snapshot.field_id(column)?, terms, *mode))
        }
        _ => None,
    }
}

/// Whether the index lists every one of `terms` where a superfile holds
/// it; a leaf naming one it may not list is not routed (see
/// [`listed_in_term_index`]).
fn all_listed(terms: &[String]) -> bool {
    terms
        .iter()
        .all(|term| listed_in_term_index(term.as_bytes()))
}

/// `sets` joined under `mode`: their union for `Or`, their intersection
/// for `And`. Empty when there are no sets. A superfile listed twice may post
/// a term at one listing only, so an `And` of ordinals can miss it: only an
/// estimate takes one; pruning intersects ids ([`TermIndex::holders`]).
fn combine<'a>(
    sets: impl IntoIterator<Item = &'a FxHashSet<u32>>,
    mode: BoolMode,
) -> FxHashSet<u32> {
    let mut sets: Vec<_> = sets.into_iter().collect();
    // An intersection is no larger than its smallest set.
    sets.sort_unstable_by_key(|set| set.len());
    let mut sets = sets.into_iter();
    let mut out = sets.next().cloned().unwrap_or_default();
    for set in sets {
        match mode {
            BoolMode::Or => out.extend(set),
            BoolMode::And => out.retain(|ordinal| set.contains(ordinal)),
        }
    }
    out
}

impl TermIndex {
    /// Wrap a loaded root.
    pub(crate) fn new(
        root: Root,
        root_uri: String,
        storage: Arc<dyn StorageProvider>,
        disk_cache: Option<Arc<MetadataDiskCache>>,
    ) -> Self {
        let indexed = root
            .superfiles
            .iter()
            .copied()
            .zip(root.id_mins.iter().copied())
            .collect();
        let promote = Promote::for_cache(disk_cache.as_ref());
        Self {
            root,
            root_uri,
            indexed,
            storage,
            disk_cache,
            tier_chunks: new_tier_chunk_cache(),
            runs: std::sync::Mutex::new(Resident::new(RESIDENT_RUNS, |_| 1)),
            small_slice_bytes: SMALL_SLICE_BYTES,
            preload_max_bytes: PRELOADED_INDEX_MAX_BYTES,
            preload_max_slices: PRELOADED_INDEX_MAX_SLICES,
            block_runs_max_bytes: BLOCK_RUNS_READ_MAX_BYTES,
            promote,
            fetch_budget_bytes: SLICE_FETCH_BUDGET_BYTES,
            requests_at_once: SLICE_REQUESTS_AT_ONCE,
            lookup_pool: None,
            missing: Arc::default(),
            gone: GoneObjects::default(),
        }
    }

    /// The layers a lookup of one term may read.
    pub(crate) fn layers(&self) -> usize {
        self.root.layers.len()
    }

    /// This index decoding long lookups on `pool`.
    pub(crate) fn with_lookup_pool(mut self, pool: Arc<ThreadPool>) -> Self {
        self.lookup_pool = Some(pool);
        self
    }

    /// The first object of this index a read found gone from storage.
    pub(crate) fn missing_object(&self) -> Option<&str> {
        self.missing.get().map(String::as_str)
    }

    /// Whether a slice of length `len` is small enough to read whole in one
    /// request; see [`SMALL_SLICE_BYTES`].
    fn is_small(&self, len: Option<u64>) -> bool {
        len.is_some_and(|len| len <= self.small_slice_bytes)
    }

    /// This index reading spans of runs of at most `bytes` beside their
    /// blocks, so a test can put a block's runs over the limit.
    #[cfg(test)]
    fn with_block_runs_max_bytes(mut self, bytes: u64) -> Self {
        self.block_runs_max_bytes = bytes;
        self
    }

    /// This index reading at most `bytes` of block indexes at open, so a test
    /// can put a table's indexes over the limit.
    #[cfg(test)]
    fn with_preload_max_bytes(mut self, bytes: u64) -> Self {
        self.preload_max_bytes = bytes;
        self
    }

    /// This index reading the block indexes of at most `slices` slices at open, so a test can
    /// put a table's slices over the limit.
    #[cfg(test)]
    fn with_preload_max_slices(mut self, slices: usize) -> Self {
        self.preload_max_slices = slices;
        self
    }

    /// This index reading checked slices up to `bytes` whole, so a test's
    /// small slices can be read by range.
    #[cfg(test)]
    fn with_small_slice_bytes(mut self, bytes: u64) -> Self {
        self.small_slice_bytes = bytes;
        self
    }

    /// This index's lookups holding at most `bytes` at once, so a test fills
    /// the budget with small slices.
    #[cfg(test)]
    fn with_fetch_budget_bytes(mut self, bytes: u32) -> Self {
        self.fetch_budget_bytes = bytes;
        self
    }

    /// This index's lookups having at most `reads` requests in flight (see
    /// [`SLICE_REQUESTS_AT_ONCE`]), so a test reaches the cap with few slices.
    #[cfg(test)]
    fn with_requests_at_once(mut self, reads: usize) -> Self {
        self.requests_at_once = reads;
        self
    }

    /// This index promoting as `promote` says, whatever its disk cache, so a
    /// test can count a lookup's reads without background ones.
    #[cfg(test)]
    fn with_promote(mut self, promote: Promote) -> Self {
        self.promote = promote;
        self
    }

    /// This index reading no slice whole in the background, for a table that
    /// keeps only metadata between queries.
    pub(crate) fn without_promotion(mut self) -> Self {
        self.promote = Promote::Never;
        self
    }

    /// Drop the decoded runs this index kept: each term's postings per
    /// superfile and their document counts, looked up for earlier queries.
    pub(crate) fn forget_runs(&self) {
        let mut runs = self.runs.lock().unwrap_or_else(PoisonError::into_inner);
        let budget = runs.budget;
        let weigh = runs.weigh;
        *runs = Resident::new(budget, weigh);
    }

    /// How many decoded runs this index keeps.
    #[cfg(test)]
    pub(crate) fn kept_runs(&self) -> usize {
        self.runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .map
            .len()
    }

    /// This index reading tier chunks through `cache`, shared with the
    /// indexes of the roots before and after it.
    pub(crate) fn with_tier_chunk_cache(mut self, cache: TierChunkCache) -> Self {
        self.tier_chunks = cache;
        self
    }

    /// This index noting the objects its reads find gone in `gone` as well.
    pub(crate) fn noting_gone_in(mut self, gone: GoneObjects) -> Self {
        self.gone = gone;
        self
    }

    /// Fetch, verify and parse the root a manifest references, through the
    /// manifest disk cache when one is attached.
    pub(crate) async fn load(
        storage: Arc<dyn StorageProvider>,
        disk_cache: Option<Arc<MetadataDiskCache>>,
        reference: &RoutingRef,
    ) -> Result<Self, TermIndexError> {
        let bytes = fetch_to_use(
            storage.as_ref(),
            disk_cache.as_ref(),
            &reference.uri,
            &reference.content_hash,
        )
        .await?;
        let root = Root::decode(&bytes)?;
        Ok(Self::new(root, reference.uri.clone(), storage, disk_cache))
    }

    /// The root URI this index was loaded from.
    pub(crate) fn root_uri(&self) -> &str {
        &self.root_uri
    }

    /// Whether the root lists `superfile` — i.e. whether its postings are
    /// in this index at all.
    pub(crate) fn is_indexed(&self, superfile: &Uuid) -> bool {
        self.indexed.contains_key(superfile)
    }

    /// The smallest doc id of a listed superfile — the key that finds its
    /// manifest part from the part's recorded id range.
    pub(crate) fn id_min_of(&self, superfile: &Uuid) -> Option<i128> {
        self.indexed.get(superfile).copied()
    }

    /// The superfiles a term or prefix leaf, or an `OR` of them, routes to.
    /// `None` when the index cannot answer the leaf (see [`routable`]); the
    /// caller then keeps its summary-based answer. A lookup that fails is
    /// an error.
    pub(crate) async fn route_leaf(
        &self,
        leaf: &PruneLeaf,
        snapshot: &ManifestSnapshot,
    ) -> Result<Option<HashSet<Uuid>>, TermIndexError> {
        match leaf {
            PruneLeaf::TermPresence {
                column,
                terms,
                mode,
            } if !terms.is_empty() && all_listed(terms) => {
                let Some(column) = snapshot.field_id(column) else {
                    return Ok(None);
                };
                let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
                self.route(column, &refs, *mode).await.map(Some)
            }
            PruneLeaf::Prefix { column, prefix } if listed_in_term_index(prefix) => {
                let Some(column) = snapshot.field_id(column) else {
                    return Ok(None);
                };
                let Ok(prefix) = std::str::from_utf8(prefix) else {
                    return Ok(None);
                };
                self.route_prefix(column, prefix).await.map(Some)
            }
            // An `OR`: the union over branches of what each branch's routable
            // leaves all allow. Checked up front so an unroutable branch
            // costs no index reads. The branches' terms are looked up first,
            // all together, so an `OR` of many values (an `IN` list of
            // multi-token ids) waits on one round of slice reads, not one
            // round per value.
            PruneLeaf::AnyOf(branches) if routable(leaf, snapshot) => {
                let sets = self.branch_term_sets(branches, snapshot).await?;
                let mut union = HashSet::new();
                for branch in branches {
                    let mut kept: Option<HashSet<Uuid>> = None;
                    for leaf in branch {
                        let routed = match term_leaf(leaf, snapshot) {
                            Some((column, terms, mode)) => {
                                let found = terms.iter().map(|term| {
                                    sets.get(&column.term_key(term))
                                        .expect("every branch term was looked up")
                                });
                                Some(self.holders(found, mode))
                            }
                            None => Box::pin(self.route_leaf(leaf, snapshot)).await?,
                        };
                        let Some(routed) = routed else {
                            continue;
                        };
                        match &mut kept {
                            None => kept = Some(routed),
                            Some(kept) => kept.retain(|id| routed.contains(id)),
                        }
                    }
                    let Some(kept) = kept else {
                        return Ok(None);
                    };
                    union.extend(kept);
                    // Every indexed superfile is kept: later branches can add none.
                    if union.len() == self.indexed.len() {
                        break;
                    }
                }
                Ok(Some(union))
            }
            _ => Ok(None),
        }
    }

    /// The superfiles that can match `terms` in `column` under `mode`:
    /// the union of the terms' posting sets for `Or`, their intersection
    /// for `And`. Exact for indexed superfiles; the caller decides what to
    /// do with live superfiles the root does not list. Ordinals that no
    /// longer resolve are skipped.
    pub(crate) async fn route(
        &self,
        column: FieldId,
        terms: &[&str],
        mode: BoolMode,
    ) -> Result<HashSet<Uuid>, TermIndexError> {
        let sets = self.term_sets(column, terms).await?;
        Ok(self.holders(&sets, mode))
    }

    /// The superfiles `sets` of ordinals allow under `mode`. An `And` intersects
    /// superfile ids, not ordinals, as a superfile listed twice may post a term
    /// at only one of its listings.
    fn holders<'a>(
        &self,
        sets: impl IntoIterator<Item = &'a FxHashSet<u32>>,
        mode: BoolMode,
    ) -> HashSet<Uuid> {
        match mode {
            BoolMode::Or => self.superfile_ids(combine(sets, mode)),
            BoolMode::And => {
                let mut sets: Vec<_> = sets.into_iter().collect();
                // An intersection is no larger than its smallest set.
                sets.sort_unstable_by_key(|set| set.len());
                let mut sets = sets.into_iter();
                let mut out = sets
                    .next()
                    .map(|set| self.superfile_ids(set.clone()))
                    .unwrap_or_default();
                for set in sets {
                    if out.is_empty() {
                        break;
                    }
                    let ids = self.superfile_ids(set.clone());
                    out.retain(|id| ids.contains(id));
                }
                out
            }
        }
    }

    /// The superfiles `ordinals` name. Those that no longer resolve are
    /// skipped.
    fn superfile_ids(&self, ordinals: FxHashSet<u32>) -> HashSet<Uuid> {
        ordinals
            .into_iter()
            .filter_map(|ordinal| self.superfile_id(ordinal))
            .collect()
    }

    /// For each of `terms` in `column`, in order, the ordinals of the
    /// superfiles that hold it.
    async fn term_sets(
        &self,
        column: FieldId,
        terms: &[&str],
    ) -> Result<Vec<FxHashSet<u32>>, TermIndexError> {
        Ok(self
            .runs_many(column, terms)
            .await?
            .iter()
            .map(|runs| postings_of(runs).map(|p| p.superfile).collect())
            .collect())
    }

    /// The ordinals of the superfiles holding each term that the term leaves of `branches`
    /// name, keyed by term key: one [`Self::runs_many`] per column, so the
    /// slice reads of every branch go out together. Leaves nested inside a
    /// branch's own `OR` are left to that `OR`.
    async fn branch_term_sets(
        &self,
        branches: &[Vec<PruneLeaf>],
        snapshot: &ManifestSnapshot,
    ) -> Result<HashMap<Vec<u8>, FxHashSet<u32>>, TermIndexError> {
        let mut by_column: BTreeMap<FieldId, BTreeSet<&str>> = BTreeMap::new();
        for (column, terms, _) in branches
            .iter()
            .flatten()
            .filter_map(|leaf| term_leaf(leaf, snapshot))
        {
            by_column
                .entry(column)
                .or_default()
                .extend(terms.iter().map(String::as_str));
        }
        let mut sets = HashMap::new();
        for (column, terms) in by_column {
            let terms: Vec<&str> = terms.into_iter().collect();
            let found = self.term_sets(column, &terms).await?;
            sets.extend(terms.iter().map(|term| column.term_key(term)).zip(found));
        }
        Ok(sets)
    }

    /// Per-superfile score ceilings for a query: for each entry, the sum
    /// over `terms` of the term's bound in that superfile, rescaled from
    /// the superfile's own idf to the idf the query scores with, plus for
    /// each phrase the cursor's own phrase ceiling — the members' idf sum
    /// times the smallest member bound in idf-scaled form — so a phrase is
    /// bounded by its rarest member. A superfile lacking a term contributes
    /// nothing for it; one the root does not list gets `+∞`, so it is
    /// opened first and unconditionally. `idf_used(term, local_idf)` is the
    /// idf the query scores `term` with given the superfile's own.
    ///
    /// **Precondition: the query scores with each column's declared `k1`
    /// and `b`.** The stored bounds were baked at those parameters and are
    /// rescaled here by idf alone, never by the factor an override would
    /// need (`bound_scale`), so under an override they are not upper
    /// bounds and must not order or skip anything. The ranked path keeps
    /// an override on the unordered fan-out for exactly this reason; a new
    /// caller must do the same or rescale first.
    pub(crate) async fn query_ceilings(
        &self,
        column_id: FieldId,
        terms: &[&str],
        phrases: &[Vec<&str>],
        entries: &[Arc<SuperfileEntry>],
        idf_used: &(dyn Fn(&str) -> f32 + Sync),
    ) -> Result<HashMap<Uuid, f32>, TermIndexError> {
        // A layer of the layout before tiers stores a bound as a score
        // at the superfile's own idf: each superfile's scored document
        // count turns it into the key the current layout stores.
        let scored_docs = |id: Uuid| -> u64 {
            entries
                .iter()
                .find(|e| e.superfile_id == id)
                .map_or(0, |e| {
                    e.fts_summary
                        .get(&column_id)
                        .and_then(|s| s.length_stats.as_ref().map(|l| l.n_scored_docs))
                        .unwrap_or(e.n_docs)
                })
        };
        // Per phrase member: superfile → the key of its best document there.
        let mut per_term: HashMap<&str, HashMap<Uuid, f32>> = HashMap::new();
        let members: HashSet<&str> = phrases.iter().flatten().copied().collect();
        let mut all_terms: Vec<&str> = terms.to_vec();
        all_terms.extend(members.iter().copied());
        all_terms.sort_unstable();
        all_terms.dedup();
        // A bare term repeated in the query weighs as many times as it appears.
        let mut bare: HashMap<&str, f32> = HashMap::new();
        for term in terms {
            *bare.entry(term).or_insert(0.0) += 1.0;
        }
        // A superfile the root lists more than once sums under its first
        // ordinal, so a posting at any of its listings reaches its ceiling.
        let mut ordinal: HashMap<Uuid, usize> = HashMap::with_capacity(self.root.superfiles.len());
        let canonical: Vec<usize> = self
            .root
            .superfiles
            .iter()
            .enumerate()
            .map(|(i, id)| *ordinal.entry(*id).or_insert(i))
            .collect();
        // Bare terms sum straight into a per-ordinal ceiling, so the work is
        // one pass over their postings rather than a lookup per term per
        // superfile, which a prefix's thousands of expansions make large.
        let n = self.root.superfiles.len();
        let mut term_ceiling = vec![0.0f32; n];
        let mut last_term = vec![usize::MAX; n];
        let mut before = vec![0.0f32; n];
        let runs = self.runs_many(column_id, &all_terms).await?;
        for (ti, (term, runs)) in all_terms.into_iter().zip(runs).enumerate() {
            let is_member = members.contains(term);
            let idf = bare.get(term).map(|count| idf_used(term) * count);
            let mut by_sf = HashMap::new();
            for slice_run in runs.iter() {
                for p in &slice_run.run.postings {
                    let Some(id) = self.superfile_id(p.superfile) else {
                        continue;
                    };
                    let key = match slice_run.run.legacy_bound {
                        true => legacy_bound_as_key(p.bound, p.df, scored_docs(id)),
                        false => p.bound,
                    };
                    if let Some(idf) = idf {
                        let o = canonical[p.superfile as usize];
                        // A later posting for the superfile replaces an
                        // earlier one's.
                        if last_term[o] != ti {
                            last_term[o] = ti;
                            before[o] = term_ceiling[o];
                        }
                        term_ceiling[o] = before[o] + key * idf;
                    }
                    if is_member {
                        by_sf.insert(id, key);
                    }
                }
            }
            if is_member {
                per_term.insert(term, by_sf);
            }
        }
        let summed = terms.len() + phrases.len();
        let reassociation = 1.0 + REASSOCIATION_ULPS_PER_TERM * summed as f32 * f32::EPSILON;
        let mut out: HashMap<Uuid, f32> = HashMap::with_capacity(entries.len());
        for e in entries {
            let id = e.superfile_id;
            if !self.is_indexed(&id) {
                out.insert(id, f32::INFINITY);
                continue;
            }
            let mut ceiling = ordinal.get(&id).map_or(0.0, |&o| term_ceiling[o]);
            for phrase in phrases {
                let mut idf_sum = 0.0f32;
                let mut min_scaled = f32::INFINITY;
                let mut complete = true;
                for member in phrase {
                    match per_term.get(member).and_then(|m| m.get(&id)) {
                        Some(bound) => {
                            idf_sum += idf_used(member);
                            min_scaled = min_scaled.min(*bound);
                        }
                        None => {
                            complete = false;
                            break;
                        }
                    }
                }
                // Every member carries the placeholder that bounds nothing:
                // the phrase is unbounded here, not absent.
                if complete {
                    ceiling += match min_scaled.is_finite() {
                        true => idf_sum * min_scaled,
                        false => f32::INFINITY,
                    };
                }
            }
            out.insert(id, ceiling * CEILING_SLACK * reassociation);
        }
        Ok(out)
    }

    /// For each indexed superfile among `entries`, the `(term, df,
    /// location)` of every one of `terms` it holds, in the order of `terms`:
    /// what a reader needs to build its cursors without reading the
    /// superfile's dictionary.
    pub(crate) async fn locations(
        &self,
        column: FieldId,
        terms: &[&str],
        entries: &[Arc<SuperfileEntry>],
    ) -> Result<HashMap<Uuid, Vec<(String, u64, Location)>>, TermIndexError> {
        let live: HashSet<Uuid> = entries
            .iter()
            .map(|e| e.superfile_id)
            .filter(|id| self.is_indexed(id))
            .collect();
        let mut out: HashMap<Uuid, Vec<(String, u64, Location)>> = HashMap::new();
        // No file to place a term in: a statement whose files were all ruled out
        // reads nothing of the index.
        if live.is_empty() {
            return Ok(out);
        }
        let runs = self.runs_many(column, terms).await?;
        for (term, runs) in terms.iter().zip(runs) {
            for p in postings_of(&runs) {
                let Some(id) = self.superfile_id(p.superfile) else {
                    continue;
                };
                if live.contains(&id) {
                    out.entry(id)
                        .or_default()
                        .push(((*term).to_owned(), p.df, p.location));
                }
            }
        }
        Ok(out)
    }

    /// Every term of `column` starting with `prefix` that one of `live`
    /// holds, each once, in byte order: a prefix query's expansion read
    /// from the index rather than from every superfile's dictionary. A
    /// term only superfiles outside `live` hold — removed from the table,
    /// their postings not yet folded away — is left out.
    pub(crate) async fn prefix_terms(
        &self,
        column: FieldId,
        prefix: &str,
        live: &HashSet<Uuid>,
    ) -> Result<BTreeSet<Vec<u8>>, TermIndexError> {
        let head = column.term_key("").len();
        let mut out = BTreeSet::new();
        self.for_each_prefix(column, prefix, |key, run| {
            let held = run.iter().any(|p| {
                self.superfile_id(p.superfile)
                    .is_some_and(|id| live.contains(&id))
            });
            if held && let Some(term) = key.get(head..) {
                out.insert(term.to_vec());
            }
            true
        })
        .await?;
        Ok(out)
    }

    /// Every term of `column` that a superfile in `live` holds and that lies
    /// within `fuzzy`'s edits of its target, with its edits: a fuzzy term's
    /// expansion over the superfiles the index covers. Each slice holding the
    /// column is walked on its own ([`Self::similar_in_slice`]); a term two
    /// layers hold comes once from each.
    pub(crate) async fn similar_terms(
        &self,
        column: FieldId,
        fuzzy: &FuzzyTerm,
        live: &HashSet<Uuid>,
    ) -> Result<Vec<(String, u32)>, TermIndexError> {
        let key_prefix = column.term_key("");
        let head = key_prefix.len();
        let budget = FetchBudget::new(self.fetch_budget_bytes, self.requests_at_once);
        let found = try_join_all(self.root.based_slices_for_prefix(&key_prefix).map(
            |(base, slice)| {
                let (key_prefix, budget) = (&key_prefix, &budget);
                async move {
                    let terms = self
                        .similar_in_slice(slice, key_prefix, fuzzy, budget)
                        .await?;
                    Ok::<_, TermIndexError>((base, terms))
                }
            },
        ))
        .await?;
        let mut out = Vec::new();
        for (base, terms) in found {
            for (key, edits, postings) in terms {
                let held = postings.iter().any(|p| {
                    self.superfile_id(p.superfile + base)
                        .is_some_and(|id| live.contains(&id))
                });
                if held && let Some(term) = term_of(&key, head) {
                    out.push((term.to_owned(), edits));
                }
            }
        }
        Ok(out)
    }

    /// The keys of slice `slice` starting with `key_prefix` whose terms lie
    /// within `fuzzy`'s edits, each with its edits and postings (ordinals
    /// relative to the slice's layer).
    /// - A checked slice read by range, as a lookup reads it (see
    ///   [`Self::slice_runs`]): of its blocks holding the column, only those
    ///   whose keys' shared prefix some match may start
    ///   ([`FuzzyWalker::may_extend`]), then the runs of the terms that
    ///   match. Not promoted to a whole read after: a walk touching a few
    ///   blocks says nothing about the rest of the slice.
    /// - Otherwise, or when a ranged read fails, read whole; postings are
    ///   decoded for the matching terms only.
    async fn similar_in_slice(
        &self,
        slice: &SliceRef,
        key_prefix: &[u8],
        fuzzy: &FuzzyTerm,
        budget: &FetchBudget,
    ) -> Result<Vec<(Vec<u8>, u32, Vec<Posting>)>, TermIndexError> {
        let ranged = self
            .try_ranged(slice, budget, |index| async move {
                self.similar_ranged(&slice.content_hash, &index, key_prefix, fuzzy, budget)
                    .await
                    .map(Some)
            })
            .await;
        if let Some(found) = ranged {
            return Ok(found);
        }
        let hash = &slice.content_hash;
        let span = SliceSpan::of(slice);
        let (bytes, _held) = self.whole_slice(hash, span.len, budget).await?;
        let head = key_prefix.len();
        let mut walker = FuzzyWalker::new(fuzzy);
        let edits = Cell::new(None);
        let mut found = Vec::new();
        Slice::open(&bytes)?.for_each_prefix_where(
            key_prefix,
            |key| {
                edits.set(term_of(key, head).and_then(|term| walker.edits(term)));
                edits.get().is_some()
            },
            |key, postings| {
                if let Some(edits) = edits.get() {
                    found.push((key.to_vec(), edits, postings));
                }
                true
            },
        )?;
        Ok(found)
    }

    /// [`Self::similar_in_slice`] by range, given checked slice `hash`'s
    /// block `index`: the blocks some match may lie in, read together, then
    /// the matching terms' runs.
    async fn similar_ranged(
        &self,
        hash: &ContentHash,
        index: &SliceIndex,
        key_prefix: &[u8],
        fuzzy: &FuzzyTerm,
        budget: &FetchBudget,
    ) -> Result<Vec<(Vec<u8>, u32, Vec<Posting>)>, TermIndexError> {
        let Some(blocks) = index.prefix_blocks(key_prefix) else {
            return Ok(Vec::new());
        };
        let head = key_prefix.len();
        let mut walker = FuzzyWalker::new(fuzzy);
        // A block whose keys share less than the column's prefix may hold
        // another column's keys too, and is read.
        let kept: Vec<usize> = blocks
            .filter(
                |&b| match index.block_shared_prefix(b).strip_prefix(key_prefix) {
                    Some(shared) => walker.may_extend(utf8_prefix(shared)),
                    None => true,
                },
            )
            .collect();
        let found = self
            .prefix_ranged(hash, index, key_prefix, &kept, budget, |key| {
                term_of(key, head).and_then(|term| walker.edits(term))
            })
            .await?;
        Ok(found
            .into_iter()
            .map(|(key, edits, run)| (key, edits, run.postings))
            .collect())
    }

    /// The keys of checked slice `hash` starting with `key_prefix` in its blocks `blocks`, read
    /// together through its block `index`, each that `keep` takes with what `keep` gave and its
    /// run, read together after.
    async fn prefix_ranged<T>(
        &self,
        hash: &ContentHash,
        index: &SliceIndex,
        key_prefix: &[u8],
        blocks: &[usize],
        budget: &FetchBudget,
        mut keep: impl FnMut(&[u8]) -> Option<T>,
    ) -> Result<Vec<(Vec<u8>, T, Run)>, TermIndexError> {
        let block_ranges = blocks
            .iter()
            .map(|&b| {
                index
                    .block_byte_range(b)
                    .ok_or_else(|| TermIndexError::Malformed("slice block past the index".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let entries = self
            .read_merged(hash, &block_ranges, budget, |k, bytes| {
                index
                    .block(blocks[k], bytes)?
                    .runs_where(|key| key.starts_with(key_prefix))
            })
            .await?;
        let (matched, run_ranges): (Vec<(Vec<u8>, T)>, Vec<Range<u64>>) = entries
            .into_iter()
            .flatten()
            .filter_map(|(key, run)| {
                let kept = keep(&key)?;
                Some(((key, kept), run))
            })
            .unzip();
        let runs = self
            .read_merged(hash, &run_ranges, budget, |_, bytes| {
                index.decode_run(bytes)
            })
            .await?;
        Ok(matched
            .into_iter()
            .zip(runs)
            .map(|((key, kept), run)| (key, kept, run))
            .collect())
    }

    /// `ranged`'s answer from checked slice `slice`'s block index, when the slice is read by
    /// range: it records where its index ends, is neither resident whole, small nor marked to be
    /// read whole, and its index is resident or reads. `None` when the slice is to be read whole:
    /// then, and when `ranged` declines (`Ok(None)`) or fails. A slice failing its checks is
    /// marked to be read whole from then on.
    async fn try_ranged<'a, T, Fut>(
        &'a self,
        slice: &'a SliceRef,
        budget: &'a FetchBudget,
        ranged: impl FnOnce(Arc<SliceIndex>) -> Fut,
    ) -> Option<T>
    where
        Fut: Future<Output = Result<Option<T>, TermIndexError>> + 'a,
    {
        let hash = &slice.content_hash;
        let span = SliceSpan::of(slice);
        let (resident, read_whole) = {
            let mut chunks = self.tier_chunks.lock().expect("tier chunk cache lock");
            (
                chunks.slices.get(hash),
                chunks.read_whole.get(hash).is_some(),
            )
        };
        let index_end = span.index_end?;
        if matches!(resident, Some(ResidentSlice::Whole(_)))
            || read_whole
            || self.is_small(span.len)
        {
            return None;
        }
        let index = match resident {
            Some(ResidentSlice::Index(index)) => Ok(index),
            _ => self.shared_index(hash, span.len, index_end, budget).await,
        };
        match index {
            Ok(index) => match ranged(index).await {
                Ok(found) => found,
                Err(error @ (TermIndexError::Malformed(_) | TermIndexError::HashMismatch)) => {
                    self.read_whole_from_now_on(hash, &error);
                    None
                }
                Err(error) => {
                    warn!(%error, slice = %hash, "term index: a ranged slice read failed");
                    None
                }
            },
            Err(error @ (TermIndexError::Malformed(_) | TermIndexError::HashMismatch)) => {
                self.read_whole_from_now_on(hash, &error);
                None
            }
            Err(error) => {
                warn!(%error, slice = %hash, "term index: a ranged slice read failed");
                None
            }
        }
    }

    /// The runs of `wanted` of `keys` in slice `hash` from the prefix walks this query read of it
    /// by range, when they cover every one: a key a walk under its prefix did not find is not in
    /// the slice. `None` when some wanted key lies under no walk kept for the slice.
    fn walked_runs(
        &self,
        hash: &ContentHash,
        keys: &[Vec<u8>],
        wanted: &[usize],
    ) -> Option<Vec<(usize, Option<Run>)>> {
        let chunks = self.tier_chunks.lock().expect("tier chunk cache lock");
        if chunks.prefix_walks.map.is_empty() {
            return None;
        }
        let walks: Vec<(&[u8], &PrefixTerms)> = chunks
            .prefix_walks
            .map
            .iter()
            .filter(|((walked, _), _)| walked == hash)
            .map(|((_, prefix), (terms, _))| (prefix.as_slice(), terms))
            .collect();
        wanted
            .iter()
            .map(|&at| {
                let key = keys.get(at)?;
                let (_, terms) = walks.iter().find(|(prefix, _)| key.starts_with(prefix))?;
                let run = terms
                    .binary_search_by(|(term, _)| term.as_slice().cmp(key))
                    .ok()
                    .map(|i| terms[i].1.clone());
                Some((at, run))
            })
            .collect()
    }

    /// Mark slice `hash`, which failed its checks with `error`, to be read whole from now on.
    fn read_whole_from_now_on(&self, hash: &ContentHash, error: &TermIndexError) {
        warn!(
            %error, slice = %hash,
            "term index: a slice failed its checks; reading it whole from now on"
        );
        self.tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .read_whole
            .insert(*hash, ());
    }

    /// The superfiles holding any term with `prefix` in `column`.
    pub(crate) async fn route_prefix(
        &self,
        column: FieldId,
        prefix: &str,
    ) -> Result<HashSet<Uuid>, TermIndexError> {
        let mut out = HashSet::new();
        self.for_each_prefix(column, prefix, |_, run| {
            out.extend(run.iter().filter_map(|p| self.superfile_id(p.superfile)));
            true
        })
        .await?;
        Ok(out)
    }

    /// The resident root.
    pub(crate) fn root(&self) -> &Root {
        &self.root
    }

    /// The superfile a posting's ordinal names.
    pub(crate) fn superfile_id(&self, ordinal: u32) -> Option<Uuid> {
        self.root.superfiles.get(ordinal as usize).copied()
    }

    /// The runs of `keys[i]` for each of `wanted` in slice `hash`, whose root
    /// entry is `span`.
    /// - Resident whole: read from memory.
    /// - Checked and over [`SMALL_SLICE_BYTES`]: read by range, from local
    ///   disk when it is there, else from the object store: header and block
    ///   index (kept, one read however many lookups race for it), then the
    ///   terms' blocks, then their runs, each checked by its crc. Then read
    ///   whole in the background as [`Promote`] says.
    /// - An older layout, a small slice, or one that once failed its checks:
    ///   read whole, from local disk when it is there, its hash checked.
    /// - A piece failing its checks marks the slice to be read whole from then
    ///   on; a storage error falls back to one whole read and marks nothing.
    async fn slice_runs(
        &self,
        hash: &ContentHash,
        span: SliceSpan,
        keys: &Arc<Vec<Vec<u8>>>,
        wanted: Vec<usize>,
        budget: &FetchBudget,
    ) -> Result<Vec<(usize, Run)>, TermIndexError> {
        let (resident, read_whole) = {
            let mut chunks = self.tier_chunks.lock().expect("tier chunk cache lock");
            (
                chunks.slices.get(hash),
                chunks.read_whole.get(hash).is_some(),
            )
        };
        if let Some(ResidentSlice::Whole(bytes)) = &resident {
            return runs_in(bytes.clone(), keys, wanted, self.lookup_pool.as_deref()).await;
        }
        if let Some(found) = self.walked_runs(hash, keys, &wanted) {
            return Ok(found
                .into_iter()
                .filter_map(|(i, run)| Some((i, run?)))
                .collect());
        }
        let small = self.is_small(span.len);
        if let Some(index_end) = span.index_end
            && !read_whole
            && !small
        {
            // An index an open read is a first read until a lookup has used it:
            // the mark stays until a lookup through it has finished, so lookups
            // in flight together all count as first reads, and one dropped
            // midway uses nothing up.
            let preloaded = self
                .tier_chunks
                .lock()
                .expect("tier chunk cache lock")
                .preloaded
                .get(hash)
                .is_some();
            let (ranged, reused) = match &resident {
                Some(ResidentSlice::Index(index)) => (
                    self.ranged_runs(hash, index, keys, &wanted, budget).await,
                    !preloaded,
                ),
                _ => (
                    self.first_read_runs(hash, span.len, index_end, keys, &wanted, budget)
                        .await,
                    false,
                ),
            };
            match ranged {
                Ok(runs) => {
                    if preloaded {
                        self.tier_chunks
                            .lock()
                            .expect("tier chunk cache lock")
                            .preloaded
                            .remove(hash);
                    }
                    self.promote_slice(hash, span.len, reused);
                    return Ok(runs
                        .into_iter()
                        .filter_map(|(i, run)| Some((i, run?)))
                        .collect());
                }
                Err(error @ (TermIndexError::Malformed(_) | TermIndexError::HashMismatch)) => {
                    warn!(
                        %error, slice = %hash,
                        "term index: a slice failed its checks; reading it whole from now on"
                    );
                    self.tier_chunks
                        .lock()
                        .expect("tier chunk cache lock")
                        .read_whole
                        .insert(*hash, ());
                }
                Err(error) => {
                    warn!(%error, slice = %hash, "term index: a ranged slice read failed");
                }
            }
        }
        let (bytes, _decoding) = self.whole_slice(hash, span.len, budget).await?;
        runs_in(bytes, keys, wanted, self.lookup_pool.as_deref()).await
    }

    /// [`Self::slice_runs`] for checked slice `hash` with nothing resident:
    /// read its block index once however many lookups race for it (see
    /// `index_reads` in [`TierChunks`]), keep it, then read its
    /// terms by range.
    async fn first_read_runs(
        &self,
        hash: &ContentHash,
        len: Option<u64>,
        index_end: u64,
        keys: &[Vec<u8>],
        wanted: &[usize],
        budget: &FetchBudget,
    ) -> Result<Vec<(usize, Option<Run>)>, TermIndexError> {
        let index = self.shared_index(hash, len, index_end, budget).await?;
        self.ranged_runs(hash, &index, keys, wanted, budget).await
    }

    /// Checked slice `hash`'s block index, read once however many lookups race for it (see
    /// `index_reads` in [`TierChunks`]) and kept resident.
    async fn shared_index(
        &self,
        hash: &ContentHash,
        len: Option<u64>,
        index_end: u64,
        budget: &FetchBudget,
    ) -> Result<Arc<SliceIndex>, TermIndexError> {
        if len.is_some_and(|len| index_end >= len) {
            return Err(TermIndexError::Malformed(
                "slice block index ends past the slice".into(),
            ));
        }
        let reading = SharedRead::join(&self.tier_chunks, *hash, index_reads);
        // This lookup's own error, when it made the read: the shared outcome
        // keeps only what a waiter needs.
        let mut own = None;
        let outcome = reading
            .cell()
            .get_or_init(|| async {
                self.read_index(hash, index_end, budget)
                    .await
                    .map_err(|error| {
                        let shared = error.as_permanent();
                        own = Some(error);
                        shared
                    })
            })
            .await
            .clone();
        drop(reading);
        match (outcome, own) {
            (_, Some(error)) => Err(error),
            (Ok(index), None) => Ok(index),
            (Err(Some(failure)), None) => Err(failure.into()),
            (Err(None), None) => Err(TermIndexError::Io(io::Error::other(
                "another lookup's read of the slice's block index failed",
            ))),
        }
    }

    /// Reads the block index of every slice a lookup would read by range, and keeps them resident,
    /// so each lookup after reads only its terms' blocks and the runs beside them: one round trip
    /// per slice instead of two. Reads nothing when the indexes would take more than
    /// [`PRELOADED_INDEX_MAX_BYTES`] or there are more than [`PRELOADED_INDEX_MAX_SLICES`] of
    /// them, which leaves each to the first lookup that needs it, as before. A read that fails is
    /// left to that lookup too, which reads it again.
    pub(crate) async fn preload_block_indexes(&self) {
        let ranged: Vec<(ContentHash, Option<u64>, u64)> = {
            let mut chunks = self.tier_chunks.lock().expect("tier chunk cache lock");
            self.root
                .layers
                .iter()
                .flat_map(|layer| &layer.slices)
                .filter_map(|slice| {
                    let span = SliceSpan::of(slice);
                    let index_end = span.index_end?;
                    let ranged = !self.is_small(span.len)
                        && chunks.read_whole.get(&slice.content_hash).is_none()
                        && chunks.slices.get(&slice.content_hash).is_none();
                    ranged.then_some((slice.content_hash, span.len, index_end))
                })
                .collect()
        };
        let bytes: u64 = ranged.iter().map(|(_, _, index_end)| index_end).sum();
        if bytes > self.preload_max_bytes {
            debug!(bytes, "term index: block indexes too large to read at open");
            return;
        }
        if ranged.len() > self.preload_max_slices {
            debug!(
                slices = ranged.len(),
                "term index: too many block indexes to read at open"
            );
            return;
        }
        let budget = &FetchBudget::new(self.fetch_budget_bytes, self.requests_at_once);
        stream::iter(ranged)
            .for_each_concurrent(self.requests_at_once, |(hash, len, index_end)| async move {
                // Marked before the read, so a lookup that joins it is told apart.
                let evicted = self
                    .tier_chunks
                    .lock()
                    .expect("tier chunk cache lock")
                    .preloaded
                    .insert(hash, ());
                drop(evicted);
                if let Err(error) = self.shared_index(&hash, len, index_end, budget).await {
                    self.tier_chunks
                        .lock()
                        .expect("tier chunk cache lock")
                        .preloaded
                        .remove(&hash);
                    debug!(%error, slice = %hash, "term index: block index unread at open");
                }
            })
            .await;
    }

    /// Reads checked slice `hash`'s header and block index, its first
    /// `index_end` bytes, and keeps the index resident.
    async fn read_index(
        &self,
        hash: &ContentHash,
        index_end: u64,
        budget: &FetchBudget,
    ) -> Result<Arc<SliceIndex>, TermIndexError> {
        let index = self
            .read_exact(hash, 0..index_end, budget, |head| {
                let header = SliceHeader::decode(head)?;
                let range = header
                    .index_range()
                    .filter(|range| range.end == index_end)
                    .ok_or_else(|| {
                        TermIndexError::Malformed(
                            "slice block index differs from the root's".into(),
                        )
                    })?;
                Ok(Arc::new(SliceIndex::open(
                    &header,
                    &head[range.start as usize..range.end as usize],
                )?))
            })
            .await?;
        let evicted = self
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .slices
            .insert(*hash, ResidentSlice::Index(Arc::clone(&index)));
        drop(evicted);
        Ok(index)
    }

    /// The runs of `keys[i]` for each of `wanted` in slice `hash`, given its
    /// block `index`: the terms' blocks, and with them, where the slice says
    /// where each block's runs lie ([`SliceIndex::block_runs`]), the span of
    /// runs each block holds, so the terms' runs arrive with their blocks. A
    /// term whose block has no such span, or one over the index's limit
    /// ([`BLOCK_RUNS_READ_MAX_BYTES`]), has its run read after its block. Each
    /// piece is read once and nearby ones share a request.
    async fn ranged_runs(
        &self,
        hash: &ContentHash,
        index: &SliceIndex,
        keys: &[Vec<u8>],
        wanted: &[usize],
        budget: &FetchBudget,
    ) -> Result<Vec<(usize, Option<Run>)>, TermIndexError> {
        let mut out = Vec::with_capacity(wanted.len());
        let mut by_block: BTreeMap<usize, (Range<u64>, Vec<usize>)> = BTreeMap::new();
        for &i in wanted {
            match index.block_for(&keys[i]) {
                None => out.push((i, None)),
                Some((b, range)) => by_block.entry(b).or_insert((range, Vec::new())).1.push(i),
            }
        }
        let blocks: Vec<(usize, Range<u64>, Vec<usize>)> = by_block
            .into_iter()
            .map(|(b, (range, terms))| (b, range, terms))
            .collect();
        let block_ranges: Vec<Range<u64>> = blocks.iter().map(|(_, r, _)| r.clone()).collect();
        let spans: Vec<Range<u64>> = blocks
            .iter()
            .filter_map(|(b, _, _)| index.block_runs(*b))
            .filter(|span| span.end - span.start <= self.block_runs_max_bytes)
            .collect();
        // Both reads run to the end even when one fails, so a slice whose
        // pieces fail their checks costs one wave of reads, whichever lands
        // first, before the lookup reads it whole.
        let (found, span_bytes) = join!(
            self.read_merged(hash, &block_ranges, budget, |k, bytes| {
                let (b, _, terms) = &blocks[k];
                let block = index.block(*b, bytes)?;
                let runs = block.run_ranges(terms.iter().map(|&i| keys[i].as_slice()))?;
                Ok(terms.iter().copied().zip(runs).collect::<Vec<_>>())
            }),
            self.read_merged(hash, &spans, budget, |_, bytes| {
                Ok(Bytes::copy_from_slice(bytes))
            }),
        );
        let (found, span_bytes) = (found?, span_bytes?);
        let mut runs = Vec::new();
        for (i, range) in found.into_iter().flatten() {
            let Some(range) = range else {
                out.push((i, None));
                continue;
            };
            // Blocks ascend, and so do the runs of their terms.
            let at = spans.partition_point(|span| span.start <= range.start);
            let within = at
                .checked_sub(1)
                .map(|at| (&spans[at], &span_bytes[at]))
                .filter(|(span, _)| range.end <= span.end);
            match within {
                Some((span, bytes)) => {
                    let at = (range.start - span.start) as usize..(range.end - span.start) as usize;
                    out.push((i, Some(index.decode_run(&bytes[at])?)));
                }
                None => runs.push((i, range)),
            }
        }
        let run_ranges: Vec<Range<u64>> = runs.iter().map(|(_, r)| r.clone()).collect();
        let decoded = self
            .read_merged(hash, &run_ranges, budget, |_, bytes| {
                index.decode_run(bytes)
            })
            .await?;
        out.extend(
            runs.iter()
                .zip(decoded)
                .map(|((i, _), run)| (*i, Some(run))),
        );
        Ok(out)
    }

    /// Bytes `range` of slice `hash`: from its copy on local disk when there,
    /// or from memory while that copy is being written, else from the object
    /// store. The caller checks them by their crc, so the disk copy is not
    /// hashed whole for one piece.
    /// - A copy evicted meanwhile, or unreadable: read from the object store.
    /// - A copy cut short: also dropped from the disk cache, so the next lookup
    ///   doesn't pay for it again and a promotion writes it back sound.
    async fn slice_range(
        &self,
        hash: &ContentHash,
        range: Range<u64>,
    ) -> Result<Bytes, TermIndexError> {
        let cache = self.disk_cache.as_ref();
        if let Some(bytes) = cache.and_then(|c| c.saving_range(hash, &range)) {
            return Ok(bytes);
        }
        if let Some(cache) = cache.filter(|c| c.contains(hash)) {
            let (cache, key, at) = (Arc::clone(cache), *hash, range.clone());
            let len = (at.end - at.start) as usize;
            let read = task::spawn_blocking(move || {
                let read = cache.read_range(&key, at.start, len);
                // A copy too short for the range is no use to the next lookup
                // either. Other errors (a busy process out of file handles,
                // say) leave a sound copy alone.
                if read
                    .as_ref()
                    .is_err_and(|e| e.kind() == io::ErrorKind::UnexpectedEof)
                {
                    cache.remove(&key);
                }
                read
            })
            .await;
            if let Ok(Ok(bytes)) = read {
                return Ok(Bytes::from(bytes));
            }
        }
        let uri = slice_uri(hash);
        let read = self.storage.get_range(&uri, range).await;
        note_missing(
            &self.missing,
            &self.gone,
            &uri,
            read.map_err(TermIndexError::from),
        )
    }

    /// Reads bytes `range` of slice `hash` and returns `decode` of them, run
    /// while the read still holds `budget`. A short read is an error: the
    /// slice is shorter than the root says.
    async fn read_exact<T>(
        &self,
        hash: &ContentHash,
        range: Range<u64>,
        budget: &FetchBudget,
        decode: impl FnOnce(&[u8]) -> Result<T, TermIndexError>,
    ) -> Result<T, TermIndexError> {
        let len = range.end - range.start;
        let _reading = budget.hold(len).await;
        let bytes = {
            let _turn = budget.request().await;
            self.slice_range(hash, range).await?
        };
        match bytes.len() as u64 == len {
            true => decode(&bytes),
            false => Err(TermIndexError::Malformed("short slice read".into())),
        }
    }

    /// `decode` of each of `ranges` of slice `hash`, given the range's index
    /// and bytes, in the order of `ranges`. Nearby ranges share one read (see
    /// [`SLICE_READ_MERGE_GAP_BYTES`]); `decode` runs while that read holds
    /// `budget`.
    async fn read_merged<T>(
        &self,
        hash: &ContentHash,
        ranges: &[Range<u64>],
        budget: &FetchBudget,
        decode: impl Fn(usize, &[u8]) -> Result<T, TermIndexError>,
    ) -> Result<Vec<T>, TermIndexError> {
        let ranges: Vec<Range<usize>> = ranges
            .iter()
            .map(|r| r.start as usize..r.end as usize)
            .collect();
        let plan = RangeCoalescePlan::new(
            &ranges,
            SLICE_READ_MERGE_GAP_BYTES,
            SLICE_READ_MERGE_OVERFETCH_BYTES,
        );
        let decode = &decode;
        let taken = try_join_all(plan.fetch_ranges().iter().zip(plan.members()).map(
            |(fetch, members)| {
                self.read_exact(
                    hash,
                    fetch.start as u64..fetch.end as u64,
                    budget,
                    move |bytes| {
                        members
                            .into_iter()
                            .map(|(i, piece)| Ok((i, decode(i, &bytes[piece])?)))
                            .collect::<Result<Vec<_>, TermIndexError>>()
                    },
                )
            },
        ))
        .await?;
        let mut out: Vec<Option<T>> = (0..ranges.len()).map(|_| None).collect();
        for (i, value) in taken.into_iter().flatten() {
            out[i] = Some(value);
        }
        out.into_iter()
            .collect::<Option<Vec<T>>>()
            .ok_or_else(|| TermIndexError::Malformed("a merged slice read missed a range".into()))
    }

    /// Slice `hash` (`len` bytes, when known) read whole: from local disk when
    /// there, else from the object store and written to the disk cache, its
    /// hash checked; then kept resident. Holds its size of `budget` until the
    /// caller drops the returned permit.
    async fn whole_slice<'b>(
        &self,
        hash: &ContentHash,
        len: Option<u64>,
        budget: &'b FetchBudget,
    ) -> Result<(Bytes, SemaphorePermit<'b>), TermIndexError> {
        let held = budget.hold(len_or_target(len)).await;
        // A small slice is one short request, so it goes as many at once as
        // ranged reads do; WHOLE_SLICES_AT_ONCE at a time would cost a table of
        // many small layers a wave of requests per that many slices.
        let _turn = match self.is_small(len) {
            true => budget.request().await,
            false => budget.whole().await,
        };
        // Checked after the turn is taken: another lookup may have kept the
        // slice meanwhile.
        let resident = self
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .whole(hash);
        if let Some(bytes) = resident {
            return Ok((bytes, held));
        }
        let uri = slice_uri(hash);
        let fetch = || fetch_to_use(self.storage.as_ref(), self.disk_cache.as_ref(), &uri, hash);
        let bytes = match self.disk_cache.as_ref().is_some_and(|c| c.contains(hash)) {
            // Lookups racing for a slice on local disk wait for one read of it
            // rather than each holding a copy.
            true => {
                let reading = SharedRead::join(&self.tier_chunks, *hash, disk_reads);
                let read = reading.cell().get_or_try_init(fetch).await.cloned();
                drop(reading);
                note_missing(&self.missing, &self.gone, &uri, read)?
            }
            false => note_missing(&self.missing, &self.gone, &uri, fetch().await)?,
        };
        let (kept, evicted) = self
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .keep_whole(*hash, bytes);
        // Free evicted slices after releasing the lock, so no lookup waits on it.
        drop(evicted);
        Ok((kept, held))
    }

    /// After slice `hash` (`len` bytes) is read by range, start a background
    /// whole read of it as [`Promote`] says and keep the result resident; the
    /// lookup never waits for it. `reused` says its block index was resident.
    /// - Only into free room: it is queued only if the resident set's free
    ///   room, plus what its own block index frees, minus what promotions
    ///   already queued hold, fits it. That room is held against other
    ///   promotions until it lands or gives up, so they never queue more than
    ///   fits; a lookup can still take it meanwhile, and then the copy is not
    ///   kept ([`TierChunks::keep_whole_in_room`]). A copy never pushes block
    ///   indexes out, so a working set too big for whole copies stays on its
    ///   block indexes.
    /// - Known limit: nothing else frees room in the resident set, so once it
    ///   holds only block indexes no promotion queues again, and a hot slice
    ///   stays ranged; freeing room for hot slices is left to a later change.
    /// - Skipped too when a read of it is already queued, or an earlier whole
    ///   read failed its hash or could never fit on disk.
    fn promote_slice(&self, hash: &ContentHash, len: Option<u64>, reused: bool) {
        let wanted = match self.promote {
            Promote::Disk => true,
            Promote::Resident => reused,
            Promote::Never => false,
        };
        if !wanted {
            return;
        }
        let len = len_or_target(len);
        let promotions = {
            let mut chunks = self.tier_chunks.lock().expect("tier chunk cache lock");
            if chunks.unpromotable.get(hash).is_some() {
                return;
            }
            let room = chunks.room_for(hash) as u64;
            let promotions = Arc::clone(&chunks.promotions);
            // Taken while the cache is locked, so the room it reserves against
            // is the room it saw.
            let mut queued = promotions.queued.lock().expect("promotions lock");
            if queued.slices.contains_key(hash) || queued.bytes.saturating_add(len) > room {
                return;
            }
            queued.slices.insert(*hash, len);
            queued.bytes += len;
            drop(queued);
            promotions
        };
        let promoting = Promoting {
            promotions,
            hash: *hash,
        };
        let (storage, disk_cache) = (Arc::clone(&self.storage), self.disk_cache.clone());
        let tier_chunks = Arc::clone(&self.tier_chunks);
        task::spawn(async move {
            let Ok(_permit) = promoting.promotions.permits.acquire().await else {
                return;
            };
            let hash = promoting.hash;
            // Another read may have kept it whole while this one waited.
            let kept = tier_chunks
                .lock()
                .expect("tier chunk cache lock")
                .whole(&hash);
            if kept.is_some() {
                return;
            }
            let read = fetch_verified(
                storage.as_ref(),
                disk_cache.as_ref(),
                &slice_uri(&hash),
                &hash,
            )
            .await;
            // A storage error leaves the slice to a later read. A disk cache too
            // full to take it leaves it off disk, kept in memory if its room is
            // still free, until a later promotion writes it. A slice failing its
            // hash, or larger than the whole disk cache, would fail again, so it
            // is marked unpromotable.
            let mut chunks = tier_chunks.lock().expect("tier chunk cache lock");
            let unkept = match read {
                Ok(bytes) => {
                    if disk_cache.as_ref().is_some_and(|c| {
                        !c.contains(&hash) && bytes.len() as u64 > c.budget_bytes()
                    }) {
                        chunks.unpromotable.insert(hash, ());
                    }
                    // Its room was reserved, but a lookup's block index may
                    // have taken it meanwhile: then it stays a block index.
                    chunks.keep_whole_in_room(hash, bytes)
                }
                Err(error) => {
                    if matches!(error, TermIndexError::HashMismatch) {
                        chunks.unpromotable.insert(hash, ());
                    }
                    debug!(%error, slice = %hash, "term index: a slice promotion failed");
                    Vec::new()
                }
            };
            drop(chunks);
            drop(unkept);
        });
    }

    /// Every posting for `term` in `column`, across all layers, in the
    /// order the layers were written. Empty when no layer holds the
    /// term. The caller filters to superfiles live in its manifest.
    pub(crate) async fn postings(
        &self,
        column: FieldId,
        term: &str,
    ) -> Result<Vec<Posting>, TermIndexError> {
        let mut runs = self.runs_many(column, &[term]).await?;
        Ok(postings_of(&runs.pop().expect("one run per term asked"))
            .cloned()
            .collect())
    }

    /// Whether `term`'s runs in `column` are resident, so a lookup of it reads nothing.
    #[cfg(test)]
    pub(crate) fn run_resident(&self, column: FieldId, term: &str) -> bool {
        self.runs
            .lock()
            .expect("resident runs lock")
            .get(&column.term_key(term))
            .is_some()
    }

    /// [`Self::postings`] for each of `terms`, in the same order.
    ///
    /// Terms the resident runs miss are grouped by slice and each slice read once
    /// ([`Self::slice_runs`]), many at a time, within one [`FetchBudget`]. One by
    /// one, terms would wait on their slice reads in series.
    pub(crate) async fn runs_many(
        &self,
        column: FieldId,
        terms: &[&str],
    ) -> Result<Vec<Arc<Vec<SliceRun>>>, TermIndexError> {
        let keys: Vec<Vec<u8>> = terms.iter().map(|t| column.term_key(t)).collect();
        let mut out: Vec<Option<Arc<Vec<SliceRun>>>> = {
            let mut resident = self.runs.lock().expect("resident runs lock");
            keys.iter().map(|k| resident.get(k)).collect()
        };
        // Per distinct slice, its layer's position and the missing terms it can hold. Keyed by
        // the slice and its layer's base: two layers whose content is the same relative to their
        // bases share one object, and each layer's run of it names different superfiles.
        let mut by_slice: HashMap<(ContentHash, u32), WantedOfSlice> = HashMap::new();
        // By key, so each slice is read in one pass over its terms.
        let mut missing: Vec<usize> = (0..keys.len()).filter(|&i| out[i].is_none()).collect();
        missing.sort_unstable_by(|&a, &b| keys[a].cmp(&keys[b]));
        for &i in &missing {
            for (layer, base, r) in self.root.based_slices_for_key(&keys[i]) {
                let of_slice =
                    by_slice
                        .entry((r.content_hash, base))
                        .or_insert_with(|| WantedOfSlice {
                            layer,
                            tier_object: r.tier,
                            span: SliceSpan::of(r),
                            terms: Vec::new(),
                        });
                if of_slice.terms.last() != Some(&i) {
                    of_slice.terms.push(i);
                }
            }
        }
        if missing.is_empty() {
            // Every term was resident: nothing to fetch, decode or cache.
            return Ok(out
                .into_iter()
                .map(|run| run.expect("every term was resident"))
                .collect());
        }
        let keys = &Arc::new(keys);
        let budget = &FetchBudget::new(self.fetch_budget_bytes, self.requests_at_once);
        let mut found: Vec<(usize, Vec<(usize, SliceRun)>)> = stream::iter(by_slice)
            .map(|((hash, base), wanted)| async move {
                let WantedOfSlice {
                    layer,
                    tier_object,
                    span,
                    terms,
                } = wanted;
                let runs = self.slice_runs(&hash, span, keys, terms, budget).await?;
                let mut found = Vec::with_capacity(runs.len());
                for (i, mut run) in runs {
                    rebase_run(&mut run, base);
                    let chunked = run.tier.as_ref().is_some_and(|t| !t.chunks.is_empty());
                    if chunked && tier_object.is_none() {
                        return Err(TermIndexError::Malformed(
                            "a run has tier chunks but its slice names no tier object".into(),
                        ));
                    }
                    let run = SliceRun {
                        tier_object,
                        run,
                        base,
                    };
                    found.push((i, run));
                }
                Ok::<_, TermIndexError>((layer, found))
            })
            .buffer_unordered(SLICE_LOOKUP_CONCURRENCY)
            .try_collect()
            .await?;
        // Slices in layer order leave each term's runs in layer order.
        found.sort_unstable_by_key(|(layer, _)| *layer);
        let mut runs_of: Vec<Vec<SliceRun>> = keys.iter().map(|_| Vec::new()).collect();
        for (i, run) in found.into_iter().flat_map(|(_, found)| found) {
            runs_of[i].push(run);
        }
        let mut resident = self.runs.lock().expect("resident runs lock");
        for i in missing {
            let runs = Arc::new(mem::take(&mut runs_of[i]));
            resident.insert(keys[i].clone(), Arc::clone(&runs));
            out[i] = Some(runs);
        }
        Ok(out
            .into_iter()
            .map(|run| run.expect("every term resolved above"))
            .collect())
    }

    /// Whether `costs_more(lookups, pairs)` holds once at least `min_holders` of `among` may hold
    /// one of `values`, each the words a row must hold. Pairs are projected from the values looked
    /// up so far, so a high guess can only send the values to a scan.
    pub(crate) async fn matching_costs_more(
        &self,
        column: FieldId,
        values: &[&[String]],
        among: &[Arc<SuperfileEntry>],
        min_holders: usize,
        costs_more: impl Fn(u64, u64) -> bool,
    ) -> Result<bool, TermIndexError> {
        let words: BTreeSet<&str> = values
            .iter()
            .flat_map(|v| v.iter().map(String::as_str))
            .collect();
        let lookups = words
            .iter()
            .map(|word| {
                self.root
                    .based_slices_for_key(&column.term_key(word))
                    .count() as u64
            })
            .sum();
        let among: HashSet<Uuid> = among.iter().map(|entry| entry.superfile_id).collect();
        let mut files_of: HashMap<&str, FxHashSet<u32>> = HashMap::new();
        let mut holders: FxHashSet<u32> = FxHashSet::default();
        let total_words: usize = values.iter().map(|value| value.len()).sum();
        let (mut seen_words, mut at_once, mut rest) = (0, COUNTED_WORDS_AT_FIRST, values);
        while !rest.is_empty() {
            let mut words = 0;
            let taken = rest.iter().take_while(|value| {
                let under = words < at_once;
                words += value.len();
                under
            });
            let (values, after) = rest.split_at(taken.count());
            seen_words += values.iter().map(|value| value.len()).sum::<usize>();
            let asked: BTreeSet<&str> = values
                .iter()
                .flat_map(|value| value.iter().map(String::as_str))
                .filter(|word| !files_of.contains_key(word))
                .collect();
            let asked: Vec<&str> = asked.into_iter().collect();
            let sets = self.term_sets(column, &asked).await?;
            files_of.extend(asked.into_iter().zip(sets));
            for value in values {
                let files = value.iter().map(|word| &files_of[word.as_str()]);
                holders.extend(combine(files, BoolMode::And).into_iter().filter(|&file| {
                    self.superfile_id(file)
                        .is_some_and(|id| among.contains(&id))
                }));
            }
            let project = |count: u64| count.saturating_mul(total_words as u64) / seen_words as u64;
            if holders.len() >= min_holders {
                let read = |files: &FxHashSet<u32>| files.intersection(&holders).count() as u64;
                if costs_more(lookups, project(files_of.values().map(read).sum())) {
                    return Ok(true);
                }
            }
            (rest, at_once) = (after, at_once * 2);
        }
        Ok(false)
    }

    /// The chunks of one term's tier — each its parsed directory and every
    /// block's body — with the bytes the call fetched. Chunks not resident
    /// are read in as few ranged reads as their layout allows: the chunks
    /// of a term lie back to back, so a whole tier is one read of up to
    /// [`TIER_READ_MAX_BYTES`]. Every directory is verified by its own CRC
    /// and every block by its own, and all of it is resident afterwards.
    /// Whether every one of `chunks` in `object` is in memory or being
    /// read into it, so a read of them costs no storage round trip of this
    /// query's own.
    pub(crate) async fn tier_chunks_resident(
        &self,
        object: &ContentHash,
        chunks: &[TierChunkRef],
    ) -> bool {
        let cache = self.tier_chunks.lock().expect("tier chunk cache lock");
        chunks.iter().all(|c| {
            let key = (*object, c.offset);
            cache.resident.holds(&key) || cache.in_flight.contains(&key)
        })
    }

    pub(crate) async fn tier_chunks(
        &self,
        object: &ContentHash,
        chunks: &[TierChunkRef],
    ) -> Result<(Vec<Arc<TierChunkData>>, u64), TermIndexError> {
        let mut out: Vec<Option<Arc<TierChunkData>>> = Vec::with_capacity(chunks.len());
        {
            let mut cache = self.tier_chunks.lock().expect("tier chunk cache lock");
            for chunk in chunks {
                out.push(cache.resident.get(&(*object, chunk.offset)));
            }
        }
        if out.iter().all(Option::is_some) {
            return Ok((out.into_iter().flatten().collect(), 0));
        }
        // Spans of missing chunks that are contiguous in the object.
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            if out[i].is_some() {
                continue;
            }
            let end = chunk
                .offset
                .checked_add(chunk.len)
                .ok_or_else(|| TermIndexError::Malformed("tier chunk past its object".into()))?;
            match spans.last_mut() {
                Some((first, last))
                    if *last + 1 == i
                        && chunks[*last].offset.checked_add(chunks[*last].len)
                            == Some(chunk.offset)
                        && end - chunks[*first].offset <= TIER_READ_MAX_BYTES =>
                {
                    *last = i;
                }
                _ => spans.push((i, i)),
            }
        }
        // Each span: one ranged read, then its chunks parsed and every
        // block verified on the pool, off this task and off the lock. The
        // read runs as its own task and lands in the cache when it is done,
        // whether or not the query that asked still waits: a query whose
        // opens all finished first moves on, and the next query of the
        // term finds its chunks in memory.
        let uri = tier_uri(object);
        {
            let mut cache = self.tier_chunks.lock().expect("tier chunk cache lock");
            for &(first, last) in &spans {
                for c in &chunks[first..=last] {
                    cache.in_flight.insert((*object, c.offset));
                }
            }
        }
        let fetches: Vec<_> = spans
            .into_iter()
            .map(|(first, last)| {
                let uri = uri.clone();
                let refs: Vec<(usize, TierChunkRef)> = chunks
                    .iter()
                    .enumerate()
                    .take(last + 1)
                    .skip(first)
                    .map(|(i, c)| (i, c.clone()))
                    .collect();
                let start = chunks[first].offset;
                let end = chunks[last].offset.checked_add(chunks[last].len);
                let storage = Arc::clone(&self.storage);
                let cache = Arc::clone(&self.tier_chunks);
                let missing = Arc::clone(&self.missing);
                let gone = self.gone.clone();
                let object = *object;
                let keys: Vec<(ContentHash, u64)> =
                    refs.iter().map(|(_, c)| (object, c.offset)).collect();
                task::spawn(async move {
                    let read = note_missing(
                        &missing,
                        &gone,
                        &uri,
                        read_span(storage, &uri, start, end, refs).await,
                    );
                    let mut cache = cache.lock().expect("tier chunk cache lock");
                    for key in &keys {
                        cache.in_flight.remove(key);
                    }
                    let (fetched, chunks) = read?;
                    let mut evicted = Vec::new();
                    for (key, (_, data)) in keys.iter().zip(&chunks) {
                        evicted.extend(cache.resident.insert(*key, Arc::clone(data)));
                    }
                    drop(cache);
                    drop(evicted);
                    Ok::<_, TermIndexError>((fetched, chunks))
                })
            })
            .collect();
        let mut fetched = 0u64;
        for handle in fetches {
            let (bytes, span_chunks) = handle
                .await
                .map_err(|e| TermIndexError::Open(QueryError::Internal(e.to_string())))??;
            fetched += bytes;
            for (i, data) in span_chunks {
                out[i] = Some(data);
            }
        }
        Ok((out.into_iter().flatten().collect(), fetched))
    }

    /// The first of `levels`, a term's head from the level a query reads next,
    /// decoded: its blocks in head order, each block's entries in
    /// `(ordinal, row)` order with ordinals as the layer stores them. Read with
    /// one ranged read of the slice's object, each level's CRC verified;
    /// resident afterwards. With the bytes the call fetched.
    ///
    /// The levels after it that the object stores right after it come in the
    /// same read while they all fit [`HEAD_LEVELS_READ_BYTES`], and are kept
    /// resident too: a query that reads deeper finds its next levels in
    /// memory rather than waiting a round trip for each.
    pub(crate) async fn head_level(
        &self,
        object: &ContentHash,
        levels: &[LevelRef],
    ) -> Result<(Arc<Vec<LevelBlock>>, u64), TermIndexError> {
        let Some(level) = levels.first() else {
            return Err(TermIndexError::Malformed(
                "a head read with no level".into(),
            ));
        };
        let key = (*object, level.offset);
        let ahead = {
            let mut chunks = self.tier_chunks.lock().expect("tier chunk cache lock");
            if let Some(blocks) = chunks.head_levels.get(&key) {
                return Ok((blocks, 0));
            }
            let mut ahead = vec![*level];
            let mut end = level
                .offset
                .checked_add(level.len)
                .ok_or_else(|| TermIndexError::Malformed("head level past its object".into()))?;
            for next in &levels[1..] {
                let Some(next_end) = next.offset.checked_add(next.len) else {
                    break;
                };
                if next.offset != end
                    || next_end - level.offset > HEAD_LEVELS_READ_BYTES
                    || chunks.head_levels.holds(&(*object, next.offset))
                {
                    break;
                }
                ahead.push(*next);
                end = next_end;
            }
            ahead
        };
        let mut ahead = ahead;
        let end = ahead
            .last()
            .map_or(level.offset, |last| last.offset + last.len);
        let uri = tier_uri(object);
        let read = self.storage.get_range(&uri, level.offset..end).await;
        let bytes = note_missing(
            &self.missing,
            &self.gone,
            &uri,
            read.map_err(TermIndexError::from),
        )?;
        // A read shorter than the level asked for fails it. One that ends in a
        // level read ahead keeps the levels that arrived whole: the rest are
        // read, and fail, only when a query reaches them.
        if (bytes.len() as u64) < level.len {
            return Err(TermIndexError::Malformed("short head level read".into()));
        }
        let arrived = level.offset + bytes.len() as u64;
        ahead.retain(|l| l.offset + l.len <= arrived);
        let fetched = bytes.len() as u64;
        debug!(
            bytes = fetched,
            levels = ahead.len(),
            entries = level.n_entries,
            "head level read"
        );
        let start = level.offset;
        // The level asked for must decode. A level read ahead that does not is
        // left out, so it fails only a query that reaches it, which reads it
        // again then.
        let decoded = run_on_pool(None, "head level decode", move || {
            let decode = |l: &LevelRef| {
                let at = (l.offset - start) as usize..(l.offset - start + l.len) as usize;
                let mut blocks = Vec::new();
                decode_segment(&bytes[at], &mut blocks).map(|()| (l.offset, Arc::new(blocks)))
            };
            let first = decode(&ahead[0])?;
            let mut decoded = vec![first];
            for next in &ahead[1..] {
                match decode(next) {
                    Ok(level) => decoded.push(level),
                    Err(error) => {
                        debug!(%error, "head level read ahead is unusable; read when reached");
                        break;
                    }
                }
            }
            Ok::<_, TermIndexError>(decoded)
        })
        .await
        .map_err(|e| TermIndexError::Open(QueryError::Internal(e.to_string())))??;
        let first = Arc::clone(&decoded[0].1);
        // The level asked for is kept as used. Those read ahead are kept as unused until a query
        // reaches them: a deeper level holds about eight times the entries of the one before, so
        // kept as used they would push out the first levels of many other terms' heads, which
        // every ranked query of those terms reads.
        let evicted: Vec<_> = {
            let mut chunks = self.tier_chunks.lock().expect("tier chunk cache lock");
            let mut levels = decoded.into_iter();
            let mut evicted = Vec::new();
            if let Some((offset, blocks)) = levels.next() {
                evicted.extend(chunks.head_levels.insert((*object, offset), blocks));
            }
            for (offset, blocks) in levels {
                evicted.extend(chunks.head_levels.insert_unused((*object, offset), blocks));
            }
            evicted
        };
        drop(evicted);
        Ok((first, fetched))
    }

    /// Visit every term in `column` with `prefix`, with its postings, until
    /// `visit` returns `false`. Terms arrive in key order within a layer.
    pub(crate) async fn for_each_prefix(
        &self,
        column: FieldId,
        prefix: &str,
        mut visit: impl FnMut(&[u8], Vec<Posting>) -> bool,
    ) -> Result<(), TermIndexError> {
        let key_prefix = column.term_key(prefix);
        // Every term of the column is the whole of its slices' share: read whole.
        let by_range = !prefix.is_empty();
        let refs: Vec<(u32, SliceRef)> = self
            .root
            .based_slices_for_prefix(&key_prefix)
            .map(|(base, r)| (base, r.clone()))
            .collect();
        let mut keep_going = true;
        let budget = FetchBudget::new(self.fetch_budget_bytes, self.requests_at_once);
        // The slices the prefix reaches are read together, in order, within the
        // budget, rather than one after another: a prefix spanning a layer of
        // each of several levels otherwise waits a round trip per slice. Each
        // read holds its share of the budget until its slice is visited; the
        // budget hands its bytes out first come, so the next slice in order
        // always gets them, and the visit frees them for the reads behind it.
        let bases: Vec<u32> = refs.iter().map(|(base, _)| *base).collect();
        let mut reads = Vec::with_capacity(refs.len());
        for (_, r) in &refs {
            reads.push(self.prefix_in_slice(r, &key_prefix, by_range, &budget));
        }
        let mut fetched = stream::iter(reads).buffered(refs.len().max(1));
        for base in bases {
            if !keep_going {
                break;
            }
            let Some(read) = fetched.next().await else {
                break;
            };
            match read? {
                PrefixRead::Whole(bytes, _decoding) => {
                    let slice = Slice::open(&bytes)?;
                    slice.for_each_prefix(&key_prefix, |k, mut run| {
                        for p in &mut run {
                            p.superfile += base;
                        }
                        keep_going = visit(k, run);
                        keep_going
                    })?;
                }
                PrefixRead::Ranged(found) => {
                    for (k, run) in found.iter() {
                        let mut run = run.postings.clone();
                        for p in &mut run {
                            p.superfile += base;
                        }
                        keep_going = visit(k, run);
                        if !keep_going {
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Slice `slice`'s terms starting with `key_prefix`: by range when `by_range` allows, the
    /// slice can be read that way ([`Self::try_ranged`]) and the prefix's blocks are at most
    /// [`PREFIX_RANGED_MAX_SHARE`] of the slice's bytes: its blocks, then their terms' runs, rather
    /// than the whole slice in one read, kept for the query's next walk of the prefix. Otherwise
    /// the slice whole.
    async fn prefix_in_slice<'b>(
        &self,
        slice: &SliceRef,
        key_prefix: &[u8],
        by_range: bool,
        budget: &'b FetchBudget,
    ) -> Result<PrefixRead<'b>, TermIndexError> {
        let span = SliceSpan::of(slice);
        let walked = (slice.content_hash, key_prefix.to_vec());
        if by_range
            && let Some(found) = self
                .tier_chunks
                .lock()
                .expect("tier chunk cache lock")
                .prefix_walks
                .get(&walked)
        {
            return Ok(PrefixRead::Ranged(found));
        }
        if by_range {
            let ranged = self
                .try_ranged(slice, budget, |index| async move {
                    let Some(blocks) = index.prefix_blocks(key_prefix) else {
                        return Ok(Some(Vec::new()));
                    };
                    let blocks: Vec<usize> = blocks.collect();
                    let bytes: u64 = blocks
                        .iter()
                        .filter_map(|&b| index.block_byte_range(b))
                        .map(|r| r.end - r.start)
                        .sum();
                    if span
                        .len
                        .is_some_and(|len| bytes.saturating_mul(PREFIX_RANGED_MAX_SHARE) > len)
                    {
                        return Ok(None);
                    }
                    self.prefix_ranged(
                        &slice.content_hash,
                        &index,
                        key_prefix,
                        &blocks,
                        budget,
                        |_| Some(()),
                    )
                    .await
                    .map(Some)
                })
                .await;
            if let Some(found) = ranged {
                let found: PrefixTerms =
                    Arc::new(found.into_iter().map(|(key, (), run)| (key, run)).collect());
                let evicted = self
                    .tier_chunks
                    .lock()
                    .expect("tier chunk cache lock")
                    .prefix_walks
                    .insert(walked, Arc::clone(&found));
                drop(evicted);
                return Ok(PrefixRead::Ranged(found));
            }
        }
        let (bytes, held) = self
            .whole_slice(&slice.content_hash, span.len, budget)
            .await?;
        Ok(PrefixRead::Whole(bytes, held))
    }
}

/// A slice's terms under a prefix: the slice read whole, holding its share of the fetch budget
/// until it is walked, or the terms read by range with their postings.
enum PrefixRead<'b> {
    Whole(Bytes, SemaphorePermit<'b>),
    Ranged(PrefixTerms),
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        fs,
        ops::Range,
        pin::pin,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, SystemTime},
    };

    use async_trait::async_trait;
    use futures::{
        future::{join, join_all, pending},
        poll,
    };
    use object_store::MultipartUpload;
    use rayon::ThreadPoolBuilder;
    use tempfile::TempDir;
    use tokio::{
        runtime::Runtime,
        time::{sleep, timeout},
    };

    use super::{
        build::{TIER_INLINE_MAX, key_ranges},
        format::{Layer, ROOT_MAGIC, SliceRef, slice_without_run_starts},
        level_head::{KeyedEntry, encode_segment},
        tier::TierEntry,
        *,
    };
    use crate::{
        Bm25SearchOptions, CompactionSettings, InfinoError, OptimizeOptions, OptimizeSteps,
        memory::ConnectionMemoryBudget,
        storage::{LocalFsStorageProvider, ObjectMeta, PrefixedStorageProvider},
        superfile::{
            LazyByteSource, SuperfileReader,
            fts::{
                bm25,
                reader::{QueryDict, test_util::AsyncOnlySource},
                short::SHORT_MAX_DF,
            },
        },
        supertable::{
            Supertable,
            manifest::{
                commit::{POINTER_PATH, read_pointer},
                list,
                options_hash::compute_options_hash,
            },
            optimize::compact::max_merge_input_bytes,
            query::{
                candidate::{BranchesByWord, CandidatePlan, TermMemos},
                fts::{IndexedSuperfile, plan_locations_for},
                prune::select_superfiles,
            },
            schema::{LegacyNames, TableSchema},
            writer::{
                CommitListMetadata, TERM_INDEX_BATCH_SUPERFILES, persist_list_metadata,
                stamp_with_retries,
            },
        },
        test_helpers::{
            copy_dir_recursive,
            fault_storage::{FaultKind, FaultOp, FaultStorage},
            fid, old_format_fts_fixture, open_old_format_fts_fixture,
            slow_storage::SlowStorage,
            stall::Stall,
        },
        utils::terms::{DictEntry, TERM_BLOCK_SIZE},
    };

    fn contribution(dir: &TempDir, id: u128, terms: &[(&str, &str, u64)]) -> Contribution {
        let keyed: Vec<(FieldId, &str, u64)> =
            terms.iter().map(|(c, t, df)| (fid(c), *t, *df)).collect();
        contribution_of(dir, id, &keyed)
    }

    /// [`contribution`] with each term's column given by its id.
    fn contribution_of(dir: &TempDir, id: u128, terms: &[(FieldId, &str, u64)]) -> Contribution {
        let mut w = ContributionWriter::create(dir.path(), Uuid::from_u128(id), id as i128 * 1000)
            .expect("create");
        let mut keyed: Vec<(Vec<u8>, u64)> = terms
            .iter()
            .map(|(c, t, df)| (c.term_key(t), *df))
            .collect();
        keyed.sort();
        for (i, (key, df)) in keyed.iter().enumerate() {
            let location = match *df {
                1 => Location::Inline {
                    doc_id: i as u32,
                    tf: 1,
                },
                d if d <= 128 => Location::Short {
                    offset: i as u64 * 100,
                    len: 50,
                },
                _ => Location::Pfor {
                    offset: i as u64 * 1000,
                    len: 800,
                    positions: None,
                },
            };
            w.push(key, *df, f32::INFINITY, location, 0.0, &[])
                .expect("push");
        }
        w.finish().expect("finish")
    }

    /// A contribution whose terms carry heads: `(column, term, docs)` with
    /// each doc `(row, weight)`; df is the doc count and the head is
    /// complete when `complete_up_to` covers it.
    /// The facts a fixture document of weight `w` is planted with: a term
    /// frequency of a hundred times the weight at length bucket zero, so
    /// the key orders like the weight.
    fn facts_of(w: f32) -> (u32, u8) {
        ((w * 100.0).round() as u32, 0)
    }

    /// The tier key of a fixture document of weight `w`, at the scoring
    /// the fixtures plant their heads at.
    fn key_of(w: f32) -> f32 {
        let (tf, len) = facts_of(w);
        ColumnScoring::default().key(tf, len)
    }

    fn contribution_with_heads(
        dir: &TempDir,
        id: u128,
        terms: &[(&str, &str, Vec<(u32, f32)>)],
        complete_up_to: usize,
    ) -> Contribution {
        let mut w = ContributionWriter::create(dir.path(), Uuid::from_u128(id), id as i128 * 1000)
            .expect("create");
        let mut keyed: Vec<(Vec<u8>, &str, &Vec<(u32, f32)>)> = terms
            .iter()
            .map(|(c, t, docs)| (fid(c).term_key(t), *c, docs))
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        for (key, column, docs) in keyed {
            w.set_scoring(fid(column), ColumnScoring::default());
            let mut sorted = docs.clone();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            let bound = sorted.first().map(|d| key_of(d.1)).unwrap_or(0.0);
            let complete = sorted.len() <= complete_up_to;
            let kept: Vec<(u32, u32, u8)> = sorted
                .iter()
                .take(complete_up_to)
                .map(|&(row, w)| {
                    let (tf, len) = facts_of(w);
                    (row, tf, len)
                })
                .collect();
            let tail = if complete {
                0.0
            } else {
                key_of(sorted[complete_up_to].1)
            };
            w.push(&key, docs.len() as u64, bound, Location::None, tail, &kept)
                .expect("push");
        }
        w.finish().expect("finish")
    }

    /// A built object's bytes, wherever the build kept them.
    fn bytes_of(built: &BuiltBytes) -> Vec<u8> {
        built.read().expect("built bytes")
    }

    /// The entries of `tier`: inline, or read from the first slice's tier
    /// object among `built_tiers` (these fixtures build one slice).
    fn tier_entries_of(
        layer: &Layer,
        built_tiers: &[(ContentHash, BuiltBytes)],
        tier: &format::TierRef,
    ) -> Vec<tier::TierEntry> {
        if tier.chunks.is_empty() {
            return tier.inline.clone();
        }
        let object = layer.slices[0]
            .tier
            .as_ref()
            .expect("the slice has a tier object");
        let bytes = bytes_of(
            &built_tiers
                .iter()
                .find(|(h, _)| h == object)
                .expect("the tier object is among the built")
                .1,
        );
        let mut out = Vec::new();
        for chunk in &tier.chunks {
            let range = chunk.offset as usize..(chunk.offset + chunk.len) as usize;
            tier::TierChunk::verify(&bytes[range.clone()], chunk.n_blocks).expect("crc");
            tier::TierChunk::open(&bytes[range], chunk.n_blocks)
                .expect("open chunk")
                .entries(&mut out)
                .expect("decode");
        }
        out
    }

    #[test]
    fn a_build_pools_the_heads_into_a_tier_and_raises_tails_when_it_truncates() {
        let dir = TempDir::new().expect("tempdir");
        // Three superfiles; "alpha" has three docs in each, "beta" one.
        let docs = |base: f32| vec![(1, base + 0.3), (5, base + 0.2), (9, base + 0.1)];
        let a = contribution_with_heads(
            &dir,
            1,
            &[
                ("body", "alpha", docs(1.0)),
                ("body", "beta", vec![(2, 0.5)]),
            ],
            8,
        );
        let b = contribution_with_heads(&dir, 2, &[("body", "alpha", docs(2.0))], 8);
        let c = contribution_with_heads(&dir, 3, &[("body", "alpha", docs(3.0))], 8);
        let policy = BuildPolicy {
            slice_target_bytes: usize::MAX,
            tier_entries_per_term: 4,
            ..BuildPolicy::default()
        };
        let built = build(&[a, b, c], &policy).expect("build");
        let slice_bytes = bytes_of(&built.slices[0].1);
        let slice = Slice::open(&slice_bytes).expect("open");
        let alpha = slice
            .run(&fid("body").term_key("alpha"))
            .expect("run")
            .expect("alpha is indexed");
        let tier = alpha.tier.expect("alpha has a tier");
        // Nine entries over three superfiles against a budget of four: the
        // depth drops to one for every superfile alike, so each keeps its
        // best document and the tier holds three.
        assert_eq!(tier.inline.len(), 3, "one per superfile under the budget");
        assert!(
            alpha.postings.iter().all(|p| p.tail > 0.0),
            "a truncated tier leaves every superfile a tail"
        );
        let entries = tier_entries_of(&built.root.layers[0], &built.tiers, &tier);
        let mut ids: Vec<(u32, u32)> = entries.iter().map(|e| (e.superfile, e.doc_id)).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![(0, 1), (1, 1), (2, 1)], "each superfile's best");
        // Each superfile's tail is the key of the best document it dropped.
        let tail = |sf: u32| {
            alpha
                .postings
                .iter()
                .find(|p| p.superfile == sf)
                .expect("posting")
                .tail
        };
        assert_eq!(tail(0), key_of(1.2));
        assert_eq!(tail(1), key_of(2.2));
        assert_eq!(tail(2), key_of(3.2));
        let beta = slice
            .run(&fid("body").term_key("beta"))
            .expect("run")
            .expect("beta is indexed");
        let beta_tier = beta.tier.expect("beta has a tier");
        assert!(
            beta.postings.iter().all(|p| p.tail == 0.0),
            "one doc under the budget leaves no tail"
        );
        assert_eq!(
            tier_entries_of(&built.root.layers[0], &built.tiers, &beta_tier).len(),
            1
        );
        // Both tiers are a few entries: they ride in their runs. The slice's
        // object holds alpha's level head alone — nine entries, past what
        // rides inline — and beta's one-entry head rides in its run.
        assert!(tier.chunks.is_empty() && beta_tier.chunks.is_empty());
        let alpha_head = alpha.head.expect("alpha has a head");
        assert_eq!((alpha_head.levels.len(), alpha_head.n_entries()), (1, 9));
        let beta_head = beta.head.expect("beta has a head");
        assert_eq!((beta_head.inline.len(), beta_head.levels.len()), (1, 0));
        let layer = &built.root.layers[0];
        assert_eq!(layer.slices.len(), 1);
        assert!(
            layer.slices[0].tier.is_some(),
            "alpha's head is in the object"
        );
        assert_eq!(built.tiers.len(), 1);
    }

    /// Six hundred terms in one contribution, docs scored off `id`: with
    /// slices cut small there are many boundaries to range at, and heads
    /// both inline and chunked.
    fn range_contribution(dir: &TempDir, id: u128) -> Contribution {
        let terms: Vec<String> = (0..600).map(|i| format!("t{i:04}")).collect();
        let docs = |base: f32, n: u32| {
            (0..n)
                .map(|i| (i * 3, base + i as f32 * 0.01))
                .collect::<Vec<_>>()
        };
        let entries: Vec<(&str, &str, Vec<(u32, f32)>)> = terms
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (
                    "body",
                    t.as_str(),
                    docs(id as f32 + i as f32 * 0.001, 2 + (i % 20) as u32),
                )
            })
            .collect();
        contribution_with_heads(dir, id, &entries, 64)
    }

    /// The policy the range tests build and merge under: slices cut small.
    fn range_policy() -> BuildPolicy {
        BuildPolicy {
            slice_target_bytes: 2048,
            tier_entries_per_term: 100_000,
            ..BuildPolicy::default()
        }
    }

    /// Every term of a merged output: its postings and its tier's entries.
    fn merged_terms(
        m: &build::MergedLayer,
    ) -> Vec<(Vec<u8>, Vec<Posting>, Vec<(u32, u32, u32, u8)>)> {
        let mut out = Vec::new();
        for (i, (_, bytes)) in m.slices.iter().enumerate() {
            let bytes = bytes_of(bytes);
            let slice = Slice::open(&bytes).expect("open");
            for (key, run) in slice
                .terms_after(None, usize::MAX, usize::MAX)
                .expect("terms")
            {
                let mut entries: Vec<tier::TierEntry> = match &run.tier {
                    None => Vec::new(),
                    Some(t) if t.chunks.is_empty() => t.inline.clone(),
                    Some(t) => {
                        let object = m.layer.slices[i].tier.expect("a tier object");
                        let object = bytes_of(
                            &m.tiers
                                .iter()
                                .find(|(h, _)| *h == object)
                                .expect("the tier object is among the built")
                                .1,
                        );
                        let mut all = Vec::new();
                        for chunk in &t.chunks {
                            let range = chunk.offset as usize..(chunk.offset + chunk.len) as usize;
                            let mut block = Vec::new();
                            tier::TierChunk::open(&object[range], chunk.n_blocks)
                                .expect("chunk")
                                .entries(&mut block)
                                .expect("entries");
                            all.extend(block);
                        }
                        all
                    }
                };
                let mut entries: Vec<(u32, u32, u32, u8)> = entries
                    .drain(..)
                    .map(|e| (e.superfile, e.doc_id, e.tf, e.len))
                    .collect();
                entries.sort_unstable();
                out.push((key, run.postings, entries));
            }
        }
        out
    }

    /// A merge of `sources` in four ranges writes the terms the one-writer
    /// merge writes, each with the same postings and tier entries, in
    /// slices that follow each other in key order.
    fn assert_ranges_match_one_writer(
        sources: &[Vec<SliceFile>],
        ordinals: &[Option<u32>],
        policy: &BuildPolicy,
    ) {
        let merge = |ranges: usize| {
            let policy = BuildPolicy {
                merge_ranges: Some(ranges),
                ..policy.clone()
            };
            merge_layers(sources, ordinals, &policy).expect("merge")
        };
        let (one, many) = (merge(1), merge(4));
        assert!(
            many.layer.slices.len() >= 4,
            "{} slices from the ranges",
            many.layer.slices.len()
        );
        let ranges: Vec<(&[u8], &[u8])> = many
            .layer
            .slices
            .iter()
            .map(|s| (s.first_key.as_slice(), s.last_key.as_slice()))
            .collect();
        assert!(
            ranges.windows(2).all(|w| w[0].1 < w[1].0),
            "the ranges' slices follow each other in key order"
        );
        let (a, b) = (merged_terms(&one), merged_terms(&many));
        assert_eq!(a.len(), b.len(), "the same terms");
        assert_eq!(a, b, "the same postings and entries per term");
    }

    /// A build cut into key ranges at the contributions' marks writes the
    /// terms one writer writes: every key's postings and tier entries
    /// agree, and the ranges' slices follow each other in key order.
    #[test]
    fn a_build_in_key_ranges_writes_the_terms_one_writer_writes() {
        let dir = TempDir::new().expect("tempdir");
        let contributions: Vec<Contribution> =
            (1..=3).map(|id| range_contribution(&dir, id)).collect();
        assert!(
            contributions
                .iter()
                .all(|c| c.marks.first().map(|m| m.1) == Some(0) && c.marks.len() >= 8),
            "every contribution marks its first record, and enough others to cut four ranges"
        );
        let build_in = |ranges: usize| {
            let policy = BuildPolicy {
                merge_ranges: Some(ranges),
                ..range_policy()
            };
            let built = build_layer(&contributions, &policy, None).expect("build");
            build::MergedLayer {
                layer: built.layer,
                slices: built.slices,
                tiers: built.tiers,
            }
        };
        let (one, many) = (build_in(1), build_in(4));
        let bounds: Vec<(&[u8], &[u8])> = many
            .layer
            .slices
            .iter()
            .map(|s| (s.first_key.as_slice(), s.last_key.as_slice()))
            .collect();
        assert!(
            bounds.windows(2).all(|w| w[0].1 < w[1].0),
            "the ranges' slices follow each other in key order"
        );
        assert_ne!(
            one.layer.slices.len(),
            0,
            "the one-writer build writes slices"
        );
        let (a, b) = (merged_terms(&one), merged_terms(&many));
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len(), "the same terms");
        assert_eq!(a, b, "the same postings and entries per term");
    }

    /// Long enough for any prefix scan over a test index; a scan that waits on
    /// its own budget never finishes.
    const PREFIX_SCAN_DEADLINE: Duration = Duration::from_secs(30);

    /// Threads in the pool the pooled build and merge tests run on: more
    /// than one, so a build's ranges run side by side and a lone writer has
    /// threads to spread its batches over.
    const RANGE_POOL_THREADS: usize = 4;

    /// A pool for the pooled build and merge tests.
    fn range_pool() -> Arc<ThreadPool> {
        Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(RANGE_POOL_THREADS)
                .build()
                .expect("pool"),
        )
    }

    /// A build on a pool writes the terms a build without one writes,
    /// whether as one writer, which spreads its batches of terms over the
    /// pool, or in key ranges, each of which runs on a pool thread and
    /// encodes its batches there. A range that fanned its batches out on the
    /// pool it runs on would wait by running the build's other ranges; one
    /// that encodes on its own thread must still write the same terms.
    #[test]
    fn a_build_on_a_pool_writes_the_terms_a_build_without_one_writes() {
        let dir = TempDir::new().expect("tempdir");
        let contributions: Vec<Contribution> =
            (1..=3).map(|id| range_contribution(&dir, id)).collect();
        let build_with = |pool: Option<Arc<ThreadPool>>, ranges: usize| {
            let policy = BuildPolicy {
                merge_ranges: Some(ranges),
                pool,
                ..range_policy()
            };
            let built = build_layer(&contributions, &policy, None).expect("build");
            merged_terms(&build::MergedLayer {
                layer: built.layer,
                slices: built.slices,
                tiers: built.tiers,
            })
        };
        let plain = build_with(None, 1);
        assert!(!plain.is_empty());
        let pool = range_pool();
        for ranges in [1, RANGE_POOL_THREADS] {
            assert_eq!(
                build_with(Some(Arc::clone(&pool)), ranges),
                plain,
                "a pooled build in {ranges} range(s) writes the same terms"
            );
        }
    }

    /// The same for a merge of layers on a pool, the fold's path: in key
    /// ranges on the pool's threads it writes the terms one writer writes.
    #[test]
    fn a_merge_on_a_pool_writes_the_terms_one_writer_writes() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            pool: Some(range_pool()),
            ..range_policy()
        };
        let built = build(
            &[range_contribution(&dir, 1), range_contribution(&dir, 2)],
            &policy,
        )
        .expect("build");
        let layer = built.root.layers[0].clone();
        let scratch = TempDir::new().expect("scratch");
        spill_tiers(scratch.path(), &layer.slices, built.tiers).expect("place tiers");
        let sources =
            vec![spill_slices(scratch.path(), &layer, built.slices).expect("place slices")];
        assert_ranges_match_one_writer(&sources, &[Some(0), Some(1)], &policy);
    }

    /// A merge cut into key ranges writes the terms one writer over
    /// everything writes: every key's postings and tier entries agree, and
    /// the ranges' slices follow each other in key order.
    #[test]
    fn a_merge_in_key_ranges_writes_the_terms_one_writer_writes() {
        let dir = TempDir::new().expect("tempdir");
        let policy = range_policy();
        let built = build(
            &[range_contribution(&dir, 1), range_contribution(&dir, 2)],
            &policy,
        )
        .expect("build");
        let layer = built.root.layers[0].clone();
        assert!(layer.slices.len() >= 8, "{} slices", layer.slices.len());
        let scratch = TempDir::new().expect("scratch");
        spill_tiers(scratch.path(), &layer.slices, built.tiers).expect("place tiers");
        let sources =
            vec![spill_slices(scratch.path(), &layer, built.slices).expect("place slices")];
        assert_ranges_match_one_writer(&sources, &[Some(0), Some(1)], &policy);
    }

    /// A few slices of many dictionary blocks, at few marks per range, are
    /// weighed a group of blocks at a time, so a merge cuts more ranges than
    /// it has slices, some inside a slice, and still writes the terms one
    /// writer writes. With tier objects, each group's tier offset is read
    /// from its first runs; where only the last terms have tiers, a group
    /// whose first runs carry none joins the one before it.
    #[test]
    fn a_merge_cut_from_grouped_marks_writes_the_terms_one_writer_writes() {
        const RANGES: usize = 8;
        for (tier_entries_per_term, tiers_at_end_only) in
            [(100_000, false), (4, false), (100, true)]
        {
            let dir = TempDir::new().expect("tempdir");
            let contribution = |id: u128| match tiers_at_end_only {
                false => range_contribution(&dir, id),
                true => {
                    let terms: Vec<String> = (0..600).map(|i| format!("t{i:04}")).collect();
                    let entries: Vec<(&str, &str, Vec<(u32, f32)>)> = terms
                        .iter()
                        .enumerate()
                        .map(|(i, t)| {
                            let n = if i >= 590 { 40 } else { 2 };
                            let docs = (0..n)
                                .map(|d| (d * 3, id as f32 + d as f32 * 0.01))
                                .collect();
                            ("body", t.as_str(), docs)
                        })
                        .collect();
                    contribution_with_heads(&dir, id, &entries, 64)
                }
            };
            let built_under = BuildPolicy {
                slice_target_bytes: 1 << 20,
                tier_entries_per_term,
                ..BuildPolicy::default()
            };
            let built = build(&[contribution(1), contribution(2)], &built_under).expect("build");
            let policy = BuildPolicy {
                merge_ranges: Some(RANGES),
                merge_marks_per_range: 1,
                ..built_under
            };
            let layer = built.root.layers[0].clone();
            let scratch = TempDir::new().expect("scratch");
            spill_tiers(scratch.path(), &layer.slices, built.tiers).expect("place tiers");
            let sources =
                vec![spill_slices(scratch.path(), &layer, built.slices).expect("place slices")];
            let ranges = build::key_ranges(&sources, &policy).expect("ranges");
            match tiers_at_end_only {
                // Every group's first runs carry no tier chunk, so each joins
                // the one before it and the cuts fall where the slices start.
                true => assert!(ranges.len() <= layer.slices.len()),
                false => assert!(
                    ranges.len() > layer.slices.len(),
                    "{} ranges from {} slices (tiers {tier_entries_per_term})",
                    ranges.len(),
                    layer.slices.len()
                ),
            }
            let merge = |ranges: usize| {
                let policy = BuildPolicy {
                    merge_ranges: Some(ranges),
                    ..policy.clone()
                };
                merge_layers(&sources, &[Some(0), Some(1)], &policy).expect("merge")
            };
            assert_eq!(merged_terms(&merge(1)), merged_terms(&merge(RANGES)));
        }
    }

    /// The same over two source layers, a base and a delta built onto
    /// it, whose slices are cut at different keys: each range takes the
    /// slices of each layer that reach into it and interleaves them.
    #[test]
    fn a_merge_in_key_ranges_over_two_layers_writes_the_terms_one_writer_writes() {
        let dir = TempDir::new().expect("tempdir");
        let policy = range_policy();
        let base = build(&[range_contribution(&dir, 1)], &policy).expect("base");
        let delta = build_onto(
            base.root.clone(),
            &[range_contribution(&dir, 2), range_contribution(&dir, 3)],
            &policy,
        )
        .expect("delta");
        let (base_refs, delta_refs) = (&base.root.layers[0].slices, &delta.root.layers[1].slices);
        assert!(base_refs.len() >= 4 && delta_refs.len() >= 4);
        assert_ne!(
            base_refs.iter().map(|s| &s.first_key).collect::<Vec<_>>(),
            delta_refs.iter().map(|s| &s.first_key).collect::<Vec<_>>(),
            "the layers' slices are cut at different keys"
        );
        let scratch = TempDir::new().expect("scratch");
        spill_tiers(scratch.path(), base_refs, base.tiers).expect("place base tiers");
        spill_tiers(scratch.path(), delta_refs, delta.tiers).expect("place delta tiers");
        let sources = vec![
            spill_slices(scratch.path(), &base.root.layers[0], base.slices).expect("place base"),
            spill_slices(scratch.path(), &delta.root.layers[1], delta.slices).expect("place delta"),
        ];
        assert_ranges_match_one_writer(&sources, &[Some(0), Some(1), Some(2)], &policy);
    }

    /// A tier of more than a few entries is chunked into the slice's tier
    /// object; one of a few rides in the run. A merge keeps each where it
    /// belongs and renumbers the inline entries like the chunked ones.
    #[test]
    fn a_tier_of_a_few_entries_rides_in_the_run() {
        let dir = TempDir::new().expect("tempdir");
        let docs = |base: f32, n: u32| {
            (0..n)
                .map(|i| (i * 3, base + i as f32 * 0.01))
                .collect::<Vec<_>>()
        };
        let per_file = (TIER_INLINE_MAX / 2 + 1) as u32;
        let make = |id: u128| {
            contribution_with_heads(
                &dir,
                id,
                &[
                    ("body", "common", docs(id as f32, per_file)),
                    ("body", "rare", docs(0.5, 2)),
                ],
                1000,
            )
        };
        let policy = BuildPolicy {
            slice_target_bytes: usize::MAX,
            tier_entries_per_term: 1_000,
            ..BuildPolicy::default()
        };
        let built = build(&[make(1), make(2)], &policy).expect("build");
        let slice_bytes = bytes_of(&built.slices[0].1);
        let slice = Slice::open(&slice_bytes).expect("open");
        let run_of = |term: &str| {
            slice
                .run(&fid("body").term_key(term))
                .expect("run")
                .expect("indexed")
        };
        let common = run_of("common").tier.expect("tier");
        let rare = run_of("rare").tier.expect("tier");
        assert!(
            !common.chunks.is_empty() && common.inline.is_empty(),
            "more than a few entries are chunked"
        );
        assert!(
            rare.chunks.is_empty() && rare.inline.len() == 4,
            "a few entries ride in the run: {rare:?}"
        );
        assert!(
            run_of("rare")
                .postings
                .iter()
                .chain(run_of("common").postings.iter())
                .all(|p| p.tail == 0.0),
            "whole heads leave no tail"
        );
        let layer = &built.root.layers[0];
        assert_eq!(
            built.tiers.len(),
            1,
            "one tier object, for the chunked tier"
        );
        assert_eq!(
            tier_entries_of(layer, &built.tiers, &common).len(),
            2 * per_file as usize
        );
        let mut inline_ids: Vec<(u32, u32)> = rare
            .inline
            .iter()
            .map(|e| (e.superfile, e.doc_id))
            .collect();
        inline_ids.sort_unstable();
        assert_eq!(inline_ids, vec![(0, 0), (0, 3), (1, 0), (1, 3)]);

        // A merge that drops the first superfile renumbers the second to
        // ordinal 0 in the inline entries as in the chunked ones.
        let scratch = TempDir::new().expect("scratch");
        spill_tiers(scratch.path(), &layer.slices, built.tiers).expect("place tiers");
        let sources =
            vec![spill_slices(scratch.path(), layer, built.slices).expect("place slices")];
        let merged = merge_layers(&sources, &[None, Some(0)], &policy).expect("merge");
        let merged_bytes = bytes_of(&merged.slices[0].1);
        let merged_slice = Slice::open(&merged_bytes).expect("open");
        let rare = merged_slice
            .run(&fid("body").term_key("rare"))
            .expect("run")
            .expect("indexed")
            .tier
            .expect("tier");
        let mut ids: Vec<(u32, u32)> = rare
            .inline
            .iter()
            .map(|e| (e.superfile, e.doc_id))
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![(0, 0), (0, 3)]);
        let common = merged_slice
            .run(&fid("body").term_key("common"))
            .expect("run")
            .expect("indexed")
            .tier
            .expect("tier");
        assert_eq!(
            common.chunks.is_empty(),
            per_file as usize <= TIER_INLINE_MAX,
            "the merged tier is placed by its merged size"
        );
        let entries = tier_entries_of(&merged.layer, &merged.tiers, &common);
        assert!(entries.iter().all(|e| e.superfile == 0));
        assert_eq!(entries.len(), per_file as usize);
    }

    /// A build that spills writes each slice and tier object to a scratch
    /// file as it is cut and keeps none of their bytes; what it spills is
    /// byte for byte what a resident build keeps, and a merge over the
    /// spilled files reads them where it would find downloaded ones.
    #[test]
    fn a_spilling_build_writes_what_a_resident_build_keeps() {
        let dir = TempDir::new().expect("tempdir");
        let docs = |base: f32, n: u32| {
            (0..n)
                .map(|i| (i * 3, base + i as f32 * 0.01))
                .collect::<Vec<_>>()
        };
        let make = |id: u128, n: u32| {
            contribution_with_heads(
                &dir,
                id,
                &[
                    ("body", "alpha", docs(id as f32, n)),
                    ("body", "beta", docs(0.5, 2)),
                    ("body", "gamma", docs(1.5, n)),
                    ("body", "delta", docs(2.5, 3)),
                ],
                1000,
            )
        };
        let resident = BuildPolicy {
            slice_target_bytes: 48,
            tier_entries_per_term: 1_000,
            ..BuildPolicy::default()
        };
        let spilling = BuildPolicy {
            spill_to_disk: true,
            ..resident.clone()
        };
        let kept = build(&[make(1, 60), make(2, 60)], &resident).expect("resident build");
        let spilled = build(&[make(1, 60), make(2, 60)], &spilling).expect("spilling build");
        assert!(kept.slices.len() > 1, "several slices, so several files");
        assert_eq!(kept.slices, spilled.slices, "same slices, byte for byte");
        assert_eq!(
            kept.tiers, spilled.tiers,
            "same tier objects, byte for byte"
        );
        assert!(
            spilled
                .slices
                .iter()
                .chain(&spilled.tiers)
                .all(|(_, b)| matches!(b, BuiltBytes::Spilled { .. })),
            "every object of the spilling build is on disk"
        );
        assert!(
            kept.slices
                .iter()
                .chain(&kept.tiers)
                .all(|(_, b)| matches!(b, BuiltBytes::Resident(_))),
            "every object of the resident build is in memory"
        );
        // The spilled files feed a merge as downloaded ones would.
        let scratch = TempDir::new().expect("scratch");
        spill_tiers(
            scratch.path(),
            &spilled.root.layers[0].slices,
            spilled.tiers,
        )
        .expect("place tiers");
        let sources = vec![
            spill_slices(scratch.path(), &spilled.root.layers[0], spilled.slices)
                .expect("place slices"),
        ];
        let merged = merge_layers(&sources, &[Some(0), Some(1)], &resident).expect("merge");
        assert_eq!(
            merged.slices, kept.slices,
            "a merge of the spilled files rebuilds the same slices"
        );
    }

    /// Two slices whose terms keep the same entries cut the same tier
    /// bytes, one object under one name: a spilling build hands it over
    /// once, so storing it neither reads a file another store removed nor
    /// stores it twice.
    #[tokio::test]
    async fn slices_cutting_the_same_tier_hand_it_over_once() {
        /// Documents each of the two terms is in, the same ones for both.
        const DOCS: u32 = 60;
        /// Small enough that each term gets a slice of its own.
        const ONE_TERM_PER_SLICE: usize = 48;
        /// Large enough that no term's tier is cut shallower.
        const ALL_ENTRIES_TIERED: u64 = 1_000;
        /// Past every term's document count, so each head is complete.
        const COMPLETE_UP_TO: usize = 1_000;
        let dir = TempDir::new().expect("tempdir");
        let docs: Vec<(u32, f32)> = (0..DOCS).map(|i| (i * 3, 1.0 + i as f32 * 0.01)).collect();
        let contribution = contribution_with_heads(
            &dir,
            1,
            &[("body", "alpha", docs.clone()), ("body", "gamma", docs)],
            COMPLETE_UP_TO,
        );
        let policy = BuildPolicy {
            slice_target_bytes: ONE_TERM_PER_SLICE,
            tier_entries_per_term: ALL_ENTRIES_TIERED,
            spill_to_disk: true,
            ..BuildPolicy::default()
        };
        let built = build(&[contribution], &policy).expect("build");
        let named: Vec<ContentHash> = built.root.layers[0]
            .slices
            .iter()
            .filter_map(|slice| slice.tier)
            .collect();
        assert!(
            named.len() > 1 && named.iter().all(|tier| *tier == named[0]),
            "every slice names one tier: {named:?}"
        );
        assert_eq!(
            built
                .tiers
                .iter()
                .map(|(hash, _)| *hash)
                .collect::<Vec<_>>(),
            vec![named[0]],
            "the tier is handed over once"
        );
        let store = TempDir::new().expect("store");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store.path()).expect("local"));
        write_built(&storage, built).await.expect("write");
    }

    #[test]
    fn merging_layers_with_tiers_writes_what_a_fresh_build_writes() {
        let dir = TempDir::new().expect("tempdir");
        let docs = |base: f32, n: u32| {
            (0..n)
                .map(|i| (i * 3, base + i as f32 * 0.01))
                .collect::<Vec<_>>()
        };
        let make = |id: u128, n: u32| {
            contribution_with_heads(
                &dir,
                id,
                &[
                    ("body", "alpha", docs(id as f32, n)),
                    ("body", "gamma", docs(0.5, 2)),
                ],
                1000,
            )
        };
        // No source truncates at this budget, so the merge sees every entry
        // a fresh build would and must write the same bytes.
        let policy = BuildPolicy {
            slice_target_bytes: 4096,
            tier_entries_per_term: 1_000,
            ..BuildPolicy::default()
        };
        let base = build(&[make(1, 60), make(2, 60)], &policy).expect("base");
        let delta = build_onto(base.root.clone(), &[make(3, 90)], &policy).expect("delta");
        spill_tiers(dir.path(), &base.root.layers[0].slices, base.tiers.clone())
            .expect("spill base tiers");
        spill_tiers(
            dir.path(),
            &delta.root.layers[1].slices,
            delta.tiers.clone(),
        )
        .expect("spill delta tiers");
        let sources = vec![
            spill_slices(dir.path(), &base.root.layers[0], base.slices).expect("spill base"),
            spill_slices(dir.path(), &delta.root.layers[1], delta.slices).expect("spill delta"),
        ];
        // Drop the middle superfile; the merge renumbers the survivors.
        let merged = merge_layers(&sources, &[Some(0), None, Some(1)], &policy).expect("merge");
        let expected = build(&[make(1, 60), make(3, 90)], &policy).expect("survivors");
        assert_eq!(merged.slices, expected.slices, "slices are byte-identical");
        assert_eq!(
            merged.tiers, expected.tiers,
            "the tier objects are byte-identical"
        );
        assert_eq!(merged.layer, expected.root.layers[0]);
    }

    /// A source that already truncated cannot give a merge the entries it
    /// dropped, so a merge of truncated sources is not a fresh build; what
    /// it must still be is sound: every posting's tail bounds the keys of
    /// that superfile's documents the merged tier does not hold.
    #[test]
    fn merging_truncated_tiers_keeps_every_tail_an_upper_bound() {
        let dir = TempDir::new().expect("tempdir");
        let docs = |base: f32, n: u32| {
            (0..n)
                .map(|i| (i * 3, base + i as f32 * 0.01))
                .collect::<Vec<_>>()
        };
        let heads: Vec<(u128, Vec<(u32, f32)>)> =
            vec![(1, docs(1.0, 60)), (2, docs(2.0, 60)), (3, docs(1.5, 90))];
        let make = |id: u128| {
            let d = &heads.iter().find(|h| h.0 == id).expect("heads").1;
            contribution_with_heads(&dir, id, &[("body", "alpha", d.clone())], 1000)
        };
        let policy = BuildPolicy {
            slice_target_bytes: 4096,
            tier_entries_per_term: 40,
            ..BuildPolicy::default()
        };
        let base = build(&[make(1), make(2)], &policy).expect("base");
        let delta = build_onto(base.root.clone(), &[make(3)], &policy).expect("delta");
        spill_tiers(dir.path(), &base.root.layers[0].slices, base.tiers.clone())
            .expect("spill base tiers");
        spill_tiers(
            dir.path(),
            &delta.root.layers[1].slices,
            delta.tiers.clone(),
        )
        .expect("spill delta tiers");
        let sources = vec![
            spill_slices(dir.path(), &base.root.layers[0], base.slices).expect("spill base"),
            spill_slices(dir.path(), &delta.root.layers[1], delta.slices).expect("spill delta"),
        ];
        let merged = merge_layers(&sources, &[Some(0), None, Some(1)], &policy).expect("merge");
        let slice_bytes = bytes_of(&merged.slices[0].1);
        let slice = Slice::open(&slice_bytes).expect("open");
        let run = slice
            .run(&fid("body").term_key("alpha"))
            .expect("run")
            .expect("alpha");
        let tier = run.tier.expect("tier");
        assert!(
            run.postings.iter().any(|p| p.tail > 0.0),
            "a truncated tier leaves a tail"
        );
        let held: HashSet<(u32, u32)> = tier_entries_of(&merged.layer, &merged.tiers, &tier)
            .iter()
            .map(|e| (e.superfile, e.doc_id))
            .collect();
        assert_eq!(held.len(), 40);
        // New ordinal 0 is superfile 1, new ordinal 1 is superfile 3.
        for (ordinal, id) in [(0u32, 1u128), (1, 3)] {
            let posting = run
                .postings
                .iter()
                .find(|p| p.superfile == ordinal)
                .expect("posting");
            for &(row, w) in &heads.iter().find(|h| h.0 == id).expect("heads").1 {
                if !held.contains(&(ordinal, row)) {
                    assert!(
                        posting.tail >= key_of(w),
                        "superfile {id} row {row}: key {} above tail {}",
                        key_of(w),
                        posting.tail
                    );
                }
            }
        }
    }

    #[test]
    fn contribution_rejects_out_of_order_keys() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ContributionWriter::create(dir.path(), Uuid::from_u128(1), 0).expect("create");
        w.push(b"b", 1, 1.0, Location::None, 0.0, &[])
            .expect("first");
        assert!(matches!(
            w.push(b"a", 1, 1.0, Location::None, 0.0, &[]),
            Err(TermIndexError::Build(m)) if m.contains("ascending")
        ));
        assert!(
            w.push(b"b", 1, 1.0, Location::None, 0.0, &[]).is_err(),
            "equal keys are not ascending"
        );
    }

    /// The merge assigns superfile ordinals by contribution order, gathers
    /// every superfile's posting for a term into one run in ascending
    /// ordinal, and applies the location policy above the threshold.
    #[test]
    fn build_merges_contributions_into_runs_by_ordinal() {
        let dir = TempDir::new().expect("tempdir");
        let a = contribution(
            &dir,
            1,
            &[
                ("body", "alpha", 3),
                ("body", "beta", 1),
                ("title", "zed", 500),
            ],
        );
        let b = contribution(&dir, 2, &[("body", "alpha", 7), ("body", "gamma", 2)]);
        let c = contribution(&dir, 3, &[("body", "alpha", 1)]);
        let policy = BuildPolicy {
            slice_target_bytes: usize::MAX,
            ..BuildPolicy::default()
        };
        let built = build(&[a, b, c], &policy).expect("build");
        assert_eq!(
            built.root.superfiles,
            vec![Uuid::from_u128(1), Uuid::from_u128(2), Uuid::from_u128(3)]
        );
        assert_eq!(built.root.layers.len(), 1);
        assert_eq!(built.slices.len(), 1, "everything fits one slice");
        let slice_bytes = bytes_of(&built.slices[0].1);
        let slice = Slice::open(&slice_bytes).expect("open");

        let alpha = slice
            .postings(&fid("body").term_key("alpha"))
            .expect("ok")
            .expect("present");
        assert_eq!(
            alpha.iter().map(|p| p.superfile).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            alpha.iter().map(|p| p.df).collect::<Vec<_>>(),
            vec![3, 7, 1]
        );
        assert!(
            alpha.iter().all(|p| p.location != Location::None),
            "a term in every superfile keeps its location in each"
        );

        let beta = slice
            .postings(&fid("body").term_key("beta"))
            .expect("ok")
            .expect("present");
        assert_eq!(beta.len(), 1);
        assert_eq!(beta[0].superfile, 0);
        assert!(
            matches!(beta[0].location, Location::Inline { .. }),
            "below the threshold: location kept"
        );

        // `contribution` places a term's postings by its rank among the
        // contribution's keys, so the expectation ranks the same keys.
        let mut a_keys = vec![
            fid("body").term_key("alpha"),
            fid("body").term_key("beta"),
            fid("title").term_key("zed"),
        ];
        a_keys.sort();
        let zed_key = fid("title").term_key("zed");
        let zed_rank = a_keys.iter().position(|k| *k == zed_key).expect("zed") as u64;
        let zed = slice.postings(&zed_key).expect("ok").expect("present");
        assert!(matches!(
            zed[0].location,
            Location::Pfor { offset, len: 800, .. } if offset == zed_rank * 1000
        ));

        assert_eq!(
            slice.postings(&fid("body").term_key("delta")).expect("ok"),
            None
        );
        let s = &built.root.layers[0].slices[0];
        let mut all_keys = a_keys;
        all_keys.push(fid("body").term_key("gamma"));
        all_keys.sort();
        assert_eq!(s.first_key, all_keys[0]);
        assert_eq!(s.last_key, all_keys[3]);
        assert_eq!(
            s.content_hash,
            ContentHash::of(&bytes_of(&built.slices[0].1))
        );
    }

    /// Slices are cut at term boundaries once the target is reached, so
    /// every slice is a contiguous key range and the root routes each key
    /// to exactly one of them.
    #[test]
    fn build_cuts_contiguous_slices_the_root_routes_to() {
        let dir = TempDir::new().expect("tempdir");
        let terms: Vec<(String, String, u64)> = (0..200)
            .map(|i| ("body".to_owned(), format!("term{i:04}"), 1 + (i % 3) as u64))
            .collect();
        let refs: Vec<(&str, &str, u64)> = terms
            .iter()
            .map(|(c, t, d)| (c.as_str(), t.as_str(), *d))
            .collect();
        let a = contribution(&dir, 1, &refs);
        let policy = BuildPolicy {
            slice_target_bytes: 600,
            ..BuildPolicy::default()
        };
        let built = build(&[a], &policy).expect("build");
        let slices = &built.root.layers[0].slices;
        assert!(
            slices.len() > 3,
            "small target must cut several slices, got {}",
            slices.len()
        );
        for w in slices.windows(2) {
            assert!(
                w[0].last_key < w[1].first_key,
                "slices are disjoint and ordered"
            );
        }
        let by_hash: HashMap<_, _> = built
            .slices
            .iter()
            .map(|(h, b)| (*h, bytes_of(b)))
            .collect();
        for (c, t, d) in &terms {
            let key = fid(c).term_key(t);
            let hits: Vec<_> = built.root.slices_for_key(&key).collect();
            assert_eq!(hits.len(), 1, "exactly one slice can hold {t}");
            let slice = Slice::open(&by_hash[&hits[0].content_hash]).expect("open");
            let run = slice.postings(&key).expect("ok").expect("present");
            assert_eq!(run[0].df, *d);
        }
    }

    /// Merging layers while dropping a superfile and renumbering the rest
    /// writes exactly what building the survivors directly writes, slice
    /// cuts included.
    #[test]
    fn merging_layers_matches_building_the_survivors() {
        let dir = TempDir::new().expect("tempdir");
        let terms = |range: Range<u64>, step: usize| -> Vec<(String, u64)> {
            range
                .step_by(step)
                .map(|i| (format!("t{i:03}"), i % 200 + 1))
                .collect()
        };
        let make = |id: u128, owned: Vec<(String, u64)>| {
            let terms: Vec<(&str, &str, u64)> = owned
                .iter()
                .map(|(t, df)| ("body", t.as_str(), *df))
                .collect();
            contribution(&dir, id, &terms)
        };
        let first = make(1, terms(0..60, 1));
        let gone = make(2, terms(30..90, 1));
        let last = make(3, terms(0..90, 2));
        // Small slices, so the merge has to cut where the build cuts.
        let policy = BuildPolicy {
            slice_target_bytes: 256,
            ..BuildPolicy::default()
        };

        let base = build(&[first, gone], &policy).expect("base");
        let delta = build_onto(base.root.clone(), &[last], &policy).expect("delta");
        let sources = vec![
            spill_slices(dir.path(), &base.root.layers[0], base.slices).expect("spill base"),
            spill_slices(dir.path(), &delta.root.layers[1], delta.slices).expect("spill delta"),
        ];
        let merged = merge_layers(&sources, &[Some(0), None, Some(1)], &policy).expect("merge");
        let (layer, slices) = (merged.layer, merged.slices);

        let first = make(1, terms(0..60, 1));
        let last = make(3, terms(0..90, 2));
        let expected = build(&[first, last], &policy).expect("survivors");
        assert!(
            expected.slices.len() > 1,
            "the fixture spans several slices"
        );
        assert_eq!(layer, expected.root.layers[0]);
        assert_eq!(slices, expected.slices);
    }

    /// End to end through storage: write, reference, load, look up, scan a
    /// prefix across a slice boundary — and refuse a tampered object.
    #[tokio::test]
    async fn write_load_lookup_and_prefix_through_storage() {
        let dir = TempDir::new().expect("tempdir");
        let terms: Vec<(String, String, u64)> = (0..120)
            .map(|i| ("body".to_owned(), format!("ab{i:03}"), 2))
            .collect();
        let refs: Vec<(&str, &str, u64)> = terms
            .iter()
            .map(|(c, t, d)| (c.as_str(), t.as_str(), *d))
            .collect();
        let a = contribution(&dir, 7, &refs);
        let b = contribution(&dir, 8, &[("body", "ab005", 9), ("body", "zz", 1)]);
        let policy = BuildPolicy {
            slice_target_bytes: 800,
            ..BuildPolicy::default()
        };
        let built = build(&[a, b], &policy).expect("build");
        let n_slices = built.root.layers[0].slices.len();
        assert!(n_slices > 1);

        let store_dir = TempDir::new().expect("store dir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let reference = write_built(&storage, built).await.expect("write");
        assert!(reference.uri.starts_with("term-index/root-"));
        let root = load_root(storage.as_ref(), &reference).await.expect("load");
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        assert_eq!(
            index.root().superfiles,
            vec![Uuid::from_u128(7), Uuid::from_u128(8)]
        );

        let run = index.postings(fid("body"), "ab005").await.expect("ok");
        assert_eq!(run.len(), 2, "both superfiles hold ab005");
        assert_eq!((run[0].superfile, run[0].df), (0, 2));
        assert_eq!((run[1].superfile, run[1].df), (1, 9));
        assert_eq!(index.superfile_id(1), Some(Uuid::from_u128(8)));
        assert!(
            index
                .postings(fid("body"), "nope")
                .await
                .expect("ok")
                .is_empty()
        );
        assert!(
            index
                .postings(fid("title"), "ab005")
                .await
                .expect("ok")
                .is_empty(),
            "column is part of the key"
        );

        let mut seen = 0usize;
        index
            .for_each_prefix(fid("body"), "ab", |_, _| {
                seen += 1;
                true
            })
            .await
            .expect("scan");
        assert_eq!(
            seen, 120,
            "a prefix spanning several slices visits every term once"
        );

        let mut seen = 0usize;
        index
            .for_each_prefix(fid("body"), "ab", |_, _| {
                seen += 1;
                seen < 5
            })
            .await
            .expect("scan");
        assert_eq!(seen, 5, "the visitor can stop the scan");

        // A budget smaller than any slice: the slices are read together, each
        // holding the whole budget until it is visited, and the scan still
        // visits every term, in key order, rather than waiting on itself.
        let tight = TermIndex::new(
            load_root(storage.as_ref(), &reference).await.expect("load"),
            String::new(),
            Arc::clone(&storage),
            None,
        )
        .with_fetch_budget_bytes(1);
        let mut keys: Vec<Vec<u8>> = Vec::new();
        timeout(
            PREFIX_SCAN_DEADLINE,
            tight.for_each_prefix(fid("body"), "ab", |key, _| {
                keys.push(key.to_vec());
                true
            }),
        )
        .await
        .expect("the scan finishes")
        .expect("scan");
        assert_eq!(keys.len(), 120, "every term once under a tight budget");
        assert!(keys.is_sorted(), "slices visited in key order");

        // Tamper with the root object: the hash check refuses it.
        let mut bad = reference.clone();
        bad.content_hash = ContentHash::of(b"other");
        assert!(matches!(
            load_root(storage.as_ref(), &bad).await,
            Err(TermIndexError::HashMismatch)
        ));
    }
    const DOCS_PER_LAYER: usize = 40;
    const LAYERS: usize = 3;

    fn title_schema() -> Arc<arrow_schema::Schema> {
        use arrow_schema::{DataType, Field, Schema};
        Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]))
    }

    /// The id the table mints for `title_schema`'s one column.
    fn title_id() -> FieldId {
        TableSchema::from_user_schema(&title_schema())
            .id_of("title")
            .expect("title is a table column")
    }

    /// Options for an FTS table on `storage`, with a small writer pool.
    fn fresh_options(storage: &Arc<dyn StorageProvider>) -> crate::supertable::SupertableOptions {
        use crate::{superfile::builder::FtsConfig, supertable::SupertableOptions};
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .expect("pool"),
        );
        // Positions on, so phrase queries have something to verify against.
        SupertableOptions::new(
            title_schema(),
            vec![FtsConfig::new("title").positions(true)],
            Vec::new(),
        )
        .expect("options")
        .with_writer_pool(pool)
        .with_storage(Arc::clone(storage))
    }

    /// An empty FTS table on local-filesystem storage, its options adjusted
    /// by `customize`.
    fn table_with(
        customize: impl FnOnce(
            crate::supertable::SupertableOptions,
        ) -> crate::supertable::SupertableOptions,
    ) -> (
        TempDir,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
    ) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let options = customize(fresh_options(&storage));
        (
            dir,
            storage,
            crate::supertable::Supertable::create(options).expect("create"),
        )
    }

    /// An empty FTS table on local-filesystem storage.
    fn fresh_table() -> (
        TempDir,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
    ) {
        table_with(|o| o)
    }

    /// `docs` titles for one layer, e.g. `alpha shared s0d000`,
    /// `beta shared s0d001`. Every `layer + 2`-th title holds `alpha`.
    fn layer_titles(layer: usize, docs: usize) -> Vec<String> {
        let width = (docs - 1).to_string().len();
        (0..docs)
            .map(|i| {
                let topic = if i % (layer + 2) == 0 {
                    "alpha"
                } else {
                    "beta"
                };
                format!("{topic} shared s{layer}d{i:0width$}")
            })
            .collect()
    }

    /// Commit one layer: every title holds `shared`; layer `s` holds
    /// `alpha` in the titles whose index is a multiple of `s + 2`. Returns
    /// the layer's `alpha` count.
    fn commit_layer(st: &crate::supertable::Supertable, layer: usize) -> u64 {
        use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};
        let titles = layer_titles(layer, DOCS_PER_LAYER);
        let alpha = titles.iter().filter(|t| t.starts_with("alpha")).count() as u64;
        let arr: ArrayRef = Arc::new(LargeStringArray::from(
            titles.iter().map(String::as_str).collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(title_schema(), vec![arr]).expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        alpha
    }

    /// A term index written by the layout before tiers — a root at its
    /// version naming slices at theirs — serves ceilings as that layout
    /// did: each stored score over the superfile's own idf, times the
    /// query's idf. Nothing opens more than it did before the upgrade.
    #[test]
    fn a_term_index_of_the_layout_before_tiers_serves_ceilings_as_before() {
        let (_dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        commit_layer(&st, 1);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reader = st.reader().expect("reader");
        let entries: Vec<Arc<SuperfileEntry>> = reader.manifest().get_all_superfiles().to_vec();
        assert_eq!(entries.len(), 2);
        let key = title_id().term_key("shared");
        let slice = format::encode_legacy_slice(&[(
            key.clone(),
            vec![(0, 5, 2.5, Location::None), (1, 7, 1.9, Location::None)],
        )]);
        let hash = ContentHash::of(&slice);
        rt.block_on(put_content_addressed(
            storage.as_ref(),
            "slice",
            slice.clone(),
        ))
        .expect("slice stored");
        let root = Root {
            superfiles: entries.iter().map(|e| e.superfile_id).collect(),
            id_mins: entries.iter().map(|e| e.id_min).collect(),
            layers: vec![Layer {
                base: 0,
                ordinals: None,
                slices: vec![format::SliceRef {
                    first_key: key.clone(),
                    last_key: key.clone(),
                    content_hash: hash,
                    tier: None,
                    len: 0,
                    index_end: 0,
                }],
            }],
        };
        let root = Root::decode(&format::encode_legacy_root(&root, &[slice.len() as u64]))
            .expect("a legacy root decodes");
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let idf_used = |_: &str| 1.7f32;
        let ceilings = rt
            .block_on(index.query_ceilings(title_id(), &["shared"], &[], &entries, &idf_used))
            .expect("ceilings");
        for (e, (df, bound)) in entries.iter().zip([(5u64, 2.5f32), (7, 1.9)]) {
            let n = e
                .fts_summary
                .get(&title_id())
                .and_then(|s| s.length_stats.as_ref().map(|l| l.n_scored_docs))
                .unwrap_or(e.n_docs);
            let expected = bound / bm25::idf(n, df.min(n)) * 1.7 * CEILING_SLACK;
            let got = ceilings[&e.superfile_id];
            assert!(
                (got - expected).abs() <= expected * 1e-5,
                "superfile {}: ceiling {got}, expected {expected}",
                e.superfile_id
            );
        }
        // Its runs serve postings and are not mistaken for tiers.
        let runs = rt
            .block_on(index.runs_many(title_id(), &["shared"]))
            .expect("runs")
            .remove(0);
        assert!(runs.len() == 1 && runs[0].run.legacy_bound && runs[0].tier_object.is_none());
    }

    /// A superfile the root lists twice keeps the bound posted at either
    /// listing: one posted only at its first ordinal is not lost to the
    /// second, which holds none.
    #[test]
    fn a_superfile_listed_twice_keeps_the_ceiling_of_its_first_listing() {
        let (_dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reader = st.reader().expect("reader");
        let entries: Vec<Arc<SuperfileEntry>> = reader.manifest().get_all_superfiles().to_vec();
        assert_eq!(entries.len(), 1);
        let e = &entries[0];
        let key = title_id().term_key("shared");
        let (df, bound) = (5u64, 2.5f32);
        let slice =
            format::encode_legacy_slice(&[(key.clone(), vec![(0, df, bound, Location::None)])]);
        let hash = ContentHash::of(&slice);
        rt.block_on(put_content_addressed(
            storage.as_ref(),
            "slice",
            slice.clone(),
        ))
        .expect("slice stored");
        let root = Root {
            superfiles: vec![e.superfile_id, e.superfile_id],
            id_mins: vec![e.id_min, e.id_min],
            layers: vec![Layer {
                base: 0,
                ordinals: None,
                slices: vec![format::SliceRef {
                    first_key: key.clone(),
                    last_key: key.clone(),
                    content_hash: hash,
                    tier: None,
                    len: 0,
                    index_end: 0,
                }],
            }],
        };
        let root = Root::decode(&format::encode_legacy_root(&root, &[slice.len() as u64]))
            .expect("a legacy root decodes");
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let idf_used = |_: &str| 1.7f32;
        let ceilings = rt
            .block_on(index.query_ceilings(title_id(), &["shared"], &[], &entries, &idf_used))
            .expect("ceilings");
        let n = e
            .fts_summary
            .get(&title_id())
            .and_then(|s| s.length_stats.as_ref().map(|l| l.n_scored_docs))
            .unwrap_or(e.n_docs);
        let expected = bound / bm25::idf(n, df.min(n)) * 1.7 * CEILING_SLACK;
        let got = ceilings[&e.superfile_id];
        assert!(
            (got - expected).abs() <= expected * 1e-5,
            "ceiling {got}, expected {expected}"
        );
    }

    #[test]
    fn a_superfile_listed_twice_holds_terms_posted_at_different_listings() {
        let (_dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reader = st.reader().expect("reader");
        let e = Arc::clone(&reader.manifest().get_all_superfiles()[0]);
        let (fox, quick) = (title_id().term_key("fox"), title_id().term_key("quick"));
        let slice = format::encode_legacy_slice(&[
            (fox.clone(), vec![(0, 1, 1.0, Location::None)]),
            (quick.clone(), vec![(1, 1, 1.0, Location::None)]),
        ]);
        let hash = ContentHash::of(&slice);
        rt.block_on(put_content_addressed(
            storage.as_ref(),
            "slice",
            slice.clone(),
        ))
        .expect("slice stored");
        let root = Root {
            superfiles: vec![e.superfile_id, e.superfile_id],
            id_mins: vec![e.id_min, e.id_min],
            layers: vec![Layer {
                base: 0,
                ordinals: None,
                slices: vec![format::SliceRef {
                    first_key: fox,
                    last_key: quick,
                    content_hash: hash,
                    tier: None,
                    len: 0,
                    index_end: 0,
                }],
            }],
        };
        let root = Root::decode(&format::encode_legacy_root(&root, &[slice.len() as u64]))
            .expect("a legacy root decodes");
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let held = rt
            .block_on(index.route(title_id(), &["quick", "fox"], BoolMode::And))
            .expect("routed");
        assert!(held.contains(&e.superfile_id), "both terms are in the file");
    }

    #[test]
    fn a_root_mixing_old_and_checked_layers_answers_from_every_layer() {
        // A root of four layers, as a table upgraded mid-life holds: two of
        // checked slices, one of a slice before checks and one of a slice
        // before tiers. Run with and without the old slices' lengths recorded,
        // and with the checked slices read by range or whole as small slices.
        //  - every lookup answers from all four layers, the pre-tier one's
        //    bound marked as a legacy bound;
        //  - every answer equals the one whole-slice reads give.
        // This test pins that older layers keep answering beside checked ones.
        let (_dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        commit_layer(&st, 1);
        let reader = st.reader().expect("reader");
        let index = reader
            .block_on(reader.manifest().term_index())
            .expect("the index loads")
            .expect("the table has an index");
        let key = title_id().term_key("shared");
        let current = reader
            .block_on(index.runs_many(title_id(), &["shared"]))
            .expect("runs")
            .remove(0);
        let old = [
            format::encode_unchecked_slice(&[(key.clone(), current[0].run.postings.clone())]),
            format::encode_legacy_slice(&[(key.clone(), vec![(0, 5, 2.5, Location::None)])]),
        ];
        for slice in &old {
            reader
                .block_on(put_content_addressed(
                    storage.as_ref(),
                    "slice",
                    slice.clone(),
                ))
                .expect("slice stored");
        }
        for recorded in [false, true] {
            let mut root = index.root().clone();
            for slice in &old {
                root.layers.push(Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![SliceRef {
                        first_key: key.clone(),
                        last_key: key.clone(),
                        content_hash: ContentHash::of(slice),
                        tier: None,
                        len: if recorded { slice.len() as u64 } else { 0 },
                        index_end: 0,
                    }],
                });
            }
            let lookup = |storage: Arc<dyn StorageProvider>, small: u64| {
                reader
                    .block_on(
                        TermIndex::new(root.clone(), String::new(), storage, None)
                            .with_small_slice_bytes(small)
                            .runs_many(title_id(), &["shared"]),
                    )
                    .expect("runs")
                    .remove(0)
            };
            let whole_only = FaultStorage::wrap(Arc::clone(&storage));
            whole_only.fail(FaultOp::GetRange, SLICE_URI_FRAGMENT, usize::MAX);
            let whole = lookup(whole_only, NO_SMALL_SLICES);
            for small in [NO_SMALL_SLICES, SMALL_SLICE_BYTES] {
                let mixed = lookup(Arc::clone(&storage), small);
                let case = format!("lengths recorded {recorded}, small slices up to {small}");
                assert_eq!(mixed.len(), 4, "a run from every layer, {case}");
                assert_eq!(
                    mixed.iter().filter(|r| r.run.legacy_bound).count(),
                    1,
                    "{case}"
                );
                assert_eq!(
                    postings_of(&mixed).cloned().collect::<Vec<_>>(),
                    postings_of(&whole).cloned().collect::<Vec<_>>(),
                    "{case}"
                );
            }
        }
    }

    /// A merge cursor's decoded batch stays within the memory a fold plans
    /// per cursor, however many superfiles each of its terms spans.
    #[test]
    fn a_merge_cursor_batch_fits_the_fold_budget_per_cursor() {
        const SUPERFILES: u128 = 64;
        const TERMS: usize = 4096;
        let dir = TempDir::new().expect("tempdir");
        let names: Vec<String> = (0..TERMS).map(|t| format!("t{t:05}")).collect();
        let terms: Vec<(&str, &str, u64)> = names.iter().map(|t| ("body", t.as_str(), 2)).collect();
        let contributions: Vec<Contribution> = (0..SUPERFILES)
            .map(|id| contribution(&dir, id, &terms))
            .collect();
        let policy = BuildPolicy::default();
        let built = build(&contributions, &policy).expect("build");
        let files: Vec<build::SliceFile> = built.root.layers[0]
            .slices
            .iter()
            .map(|slice| {
                let (_, bytes) = built
                    .slices
                    .iter()
                    .find(|(hash, _)| *hash == slice.content_hash)
                    .expect("the build holds the slice");
                let path = dir
                    .path()
                    .join(format!("{}.slice", slice.content_hash.to_hex()));
                fs::write(&path, bytes_of(bytes)).expect("place slice");
                build::SliceFile {
                    source: build::SliceSource::Local(path),
                    first_key: slice.first_key.clone(),
                    last_key: slice.last_key.clone(),
                    base: 0,
                    tier: slice.tier,
                }
            })
            .collect();
        let mut cursor = build::LayerCursor::new(&files, None, None, &policy);
        let (mut seen, mut peak) = (0, 0);
        while cursor.next().expect("next").is_some() {
            seen += 1;
            peak = peak.max(cursor.decoded_bytes());
        }
        assert_eq!(seen, TERMS);
        assert!(
            peak as u64 <= FOLD_CURSOR_BYTES,
            "a batch held {peak} bytes decoded"
        );
    }

    /// A merge that rewrites a layer of the layout before tiers writes
    /// its bounds as the keys the current layout stores, through each
    /// superfile's scored document count.
    #[test]
    fn a_merge_writes_a_legacy_layers_bounds_as_keys() {
        let key = title_id().term_key("shared");
        let slice = format::encode_legacy_slice(&[(
            key.clone(),
            vec![(0, 5, 2.5, Location::None), (1, 7, 1.9, Location::None)],
        )]);
        let scratch = TempDir::new().expect("scratch");
        let path = scratch.path().join("legacy.slice");
        fs::write(&path, &slice).expect("place slice");
        let sources = vec![vec![build::SliceFile {
            source: build::SliceSource::Local(path),
            base: 0,
            first_key: key.clone(),
            last_key: key.clone(),
            tier: None,
        }]];
        let scoring = |n: u64| {
            std::collections::BTreeMap::from([(
                title_id(),
                tier::ColumnScoring {
                    scored_docs: n,
                    ..tier::ColumnScoring::default()
                },
            )])
        };
        let policy = BuildPolicy {
            scoring_by_ordinal: Arc::new(vec![scoring(100), scoring(1000)]),
            ..BuildPolicy::default()
        };
        let merged = merge_layers(&sources, &[Some(0), Some(1)], &policy).expect("merge");
        let bytes = bytes_of(&merged.slices[0].1);
        let run = Slice::open(&bytes)
            .expect("open")
            .run(&key)
            .expect("run")
            .expect("indexed");
        assert!(!run.legacy_bound, "written on in the current layout");
        let keys: Vec<f32> = run.postings.iter().map(|p| p.bound).collect();
        assert_eq!(
            keys,
            vec![
                legacy_bound_as_key(2.5, 5, 100),
                legacy_bound_as_key(1.9, 7, 1000)
            ]
        );
        assert!(
            run.postings.iter().all(|p| p.tail == f32::INFINITY),
            "nothing below a legacy bound is known"
        );
    }

    #[tokio::test]
    async fn a_fold_reads_the_slices_the_layout_before_checks_wrote() {
        // The committed fixture's term index, written before slices had checks
        // (root version 6, slice version 3 with tiers and heads), folded into
        // one layer.
        //  - the old slices name tier objects and their runs carry level heads;
        //  - the fold writes slices of the current layout;
        //  - each term's folded postings are its postings across the old
        //    layers.
        // This test pins the first fold an older table runs after an upgrade.
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/pre_checked_term_index_table");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(&fixture).expect("fixture"));
        let latest = fs::read_dir(fixture.join("manifest"))
            .expect("manifests")
            .map(|entry| entry.expect("manifest entry").path())
            .max()
            .expect("a manifest");
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(latest).expect("manifest")).expect("manifest json");
        let uri = manifest["term_index_uri"].as_str().expect("a term index");
        let root = Root::decode(&fs::read(fixture.join(uri)).expect("root")).expect("decode root");
        assert!(root.layers.len() >= 2, "several layers to fold");
        let dir = TempDir::new().expect("download dir");
        let sources = download_layers(&storage, &root.layers, dir.path(), None)
            .await
            .expect("download");
        let mut old: BTreeMap<Vec<u8>, Vec<(u32, u64)>> = BTreeMap::new();
        let mut headed = false;
        for layer in &root.layers {
            for slice in &layer.slices {
                let bytes =
                    fs::read(slice_file_path(dir.path(), &slice.content_hash)).expect("slice");
                assert_eq!(
                    bytes[VERSION_BYTES],
                    format::HEADS_SLICE_FORMAT_VERSION.to_le_bytes(),
                    "a slice before checks"
                );
                for (key, run) in Slice::open(&bytes)
                    .expect("open")
                    .terms_from(None, usize::MAX, usize::MAX)
                    .expect("terms")
                {
                    headed |= run.head.is_some();
                    old.entry(key).or_default().extend(
                        run.postings
                            .iter()
                            .map(|p| (p.superfile + layer.base, p.df)),
                    );
                }
            }
        }
        let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
        let merged = merge_layers(&sources, &ordinals, &BuildPolicy::default()).expect("fold");
        let tiered = root
            .layers
            .iter()
            .flat_map(|l| &l.slices)
            .any(|s| s.tier.is_some());
        assert!(tiered && headed, "the old slices carry tiers and heads");
        let folded: Vec<Vec<u8>> = merged.slices.iter().map(|(_, b)| bytes_of(b)).collect();
        for bytes in &folded {
            assert_eq!(
                bytes[VERSION_BYTES],
                format::SLICE_FORMAT_VERSION.to_le_bytes(),
                "written in the current layout"
            );
        }
        for (key, postings) in &old {
            let run = folded
                .iter()
                .find_map(|bytes| Slice::open(bytes).expect("open").run(key).expect("run"))
                .expect("every term folded");
            let got: Vec<(u32, u64)> = run.postings.iter().map(|p| (p.superfile, p.df)).collect();
            assert_eq!(&got, postings, "{}", String::from_utf8_lossy(key));
        }
    }

    /// Optimize options that merge nothing: the maintenance passes alone.
    fn maintenance_only_options() -> OptimizeOptions {
        OptimizeOptions::compact(CompactionSettings {
            min_fill_percent: 100,
            min_superfiles_for_merge: u64::MAX,
            ..CompactionSettings::default()
        })
    }

    /// Compaction-free optimize: the maintenance passes alone.
    fn maintenance_only_optimize(st: &crate::supertable::Supertable) {
        st.optimize(&maintenance_only_options()).expect("optimize");
    }

    /// The live superfile ids and the root's covered set, for comparison.
    /// The list the table's pointer names right now, decoded.
    fn current_list(
        storage: &Arc<dyn StorageProvider>,
        legacy: &LegacyNames,
        rt: &tokio::runtime::Runtime,
    ) -> list::Manifest {
        rt.block_on(async {
            let (pointer, _) = read_pointer(storage.as_ref())
                .await
                .expect("pointer")
                .expect("the table has a pointer");
            let (bytes, _) = storage
                .get(&pointer.manifest_uri)
                .await
                .expect("list bytes");
            list::decode(&bytes, legacy).expect("decode")
        })
    }

    fn live_and_covered(
        st: &crate::supertable::Supertable,
        storage: &Arc<dyn StorageProvider>,
        rt: &tokio::runtime::Runtime,
    ) -> (std::collections::HashSet<Uuid>, Root) {
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let live = manifest
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        let reference = manifest
            .term_index_ref()
            .cloned()
            .expect("a term-index reference");
        let root = rt
            .block_on(load_root(storage.as_ref(), &reference))
            .expect("root");
        (live, root)
    }

    /// A fragmented three-layer FTS table, optimized with compaction
    /// disabled so only the maintenance passes run. Returns the storage
    /// root, the table, and the per-layer `alpha` counts.
    fn optimized_fragmented_table() -> (
        TempDir,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
        Vec<u64>,
    ) {
        let (dir, storage, st) = fresh_table();
        let alpha_per_layer: Vec<u64> = (0..LAYERS).map(|s| commit_layer(&st, s)).collect();
        assert!(
            st.reader().expect("reader").n_superfiles() >= LAYERS,
            "fixture must stay fragmented"
        );
        maintenance_only_optimize(&st);
        (dir, storage, st, alpha_per_layer)
    }

    /// Every commit publishes its superfiles' postings in the same manifest
    /// as the entries: after each commit the root covers exactly the live
    /// set, one delta layer per commit, with per-superfile `df` right. A
    /// later optimize, with nothing to index and fewer layers than a fold
    /// takes, leaves the index as the commits wrote it, answering the same.
    #[test]
    fn commit_publishes_postings_with_the_manifest() {
        let (_dir, storage, st) = fresh_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let mut alphas = Vec::new();
        for layer in 0..LAYERS {
            alphas.push(commit_layer(&st, layer));
            let (live, root) = live_and_covered(&st, &storage, &rt);
            let covered: std::collections::HashSet<Uuid> =
                root.superfiles.iter().copied().collect();
            assert_eq!(
                covered, live,
                "after commit {layer}: every visible superfile has postings, and only those"
            );
            assert_eq!(root.layers.len(), layer + 1, "one delta layer per commit");
            let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
            let shared = rt
                .block_on(index.postings(title_id(), "shared"))
                .expect("lookup");
            assert_eq!(
                shared.len(),
                live.len(),
                "`shared` posts once per live superfile"
            );
            let n_docs: HashMap<Uuid, u64> = st
                .reader()
                .expect("reader")
                .manifest()
                .get_all_superfiles()
                .iter()
                .map(|e| (e.superfile_id, e.n_docs))
                .collect();
            for p in shared.iter() {
                let id = index
                    .superfile_id(p.superfile)
                    .expect("ordinal resolves across deltas");
                assert_eq!(p.df, n_docs[&id]);
            }
        }
        // Optimize leaves the commits' layers as they are, with the same answers.
        let (_, root_before) = live_and_covered(&st, &storage, &rt);
        let before: Vec<u64> = {
            let index = TermIndex::new(
                root_before.clone(),
                String::new(),
                Arc::clone(&storage),
                None,
            );
            let mut v: Vec<u64> = rt
                .block_on(index.postings(title_id(), "alpha"))
                .expect("lookup")
                .iter()
                .map(|p| p.df)
                .collect();
            v.sort_unstable();
            v
        };
        maintenance_only_optimize(&st);
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(root, root_before, "nothing to index and no run to fold");
        assert_eq!(
            root.superfiles
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>(),
            live
        );
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let mut after: Vec<u64> = rt
            .block_on(index.postings(title_id(), "alpha"))
            .expect("lookup")
            .iter()
            .map(|p| p.df)
            .collect();
        after.sort_unstable();
        alphas.sort_unstable();
        assert_eq!(after, before, "the fold changes layout, not answers");
        assert_eq!(after, alphas, "and the answers are the fixture's");
    }

    /// Optimize publishes a term index over every live superfile, one
    /// contribution per superfile, with the artifact's `df` per superfile
    /// equal to what the fixture put there — checked without opening a
    /// superfile.
    #[test]
    fn optimize_publishes_a_term_index_over_every_superfile() {
        let (_dir, storage, st, mut alpha_per_layer) = optimized_fragmented_table();
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let reference = manifest
            .term_index_ref()
            .cloned()
            .expect("optimize must publish a term-index reference");
        assert!(reference.uri.starts_with(STORAGE_PREFIX));

        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        let covered: std::collections::HashSet<Uuid> = root.superfiles.iter().copied().collect();
        assert_eq!(
            covered, live,
            "every live superfile contributes, and nothing else"
        );
        assert!(manifest.term_index_complete());

        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let shared = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("lookup");
        assert_eq!(shared.len(), live.len(), "`shared` is in every superfile");
        let n_docs_by_id: HashMap<Uuid, u64> = manifest
            .get_all_superfiles()
            .iter()
            .map(|e| (e.superfile_id, e.n_docs))
            .collect();
        for p in shared.iter() {
            let id = index.superfile_id(p.superfile).expect("ordinal resolves");
            assert_eq!(
                p.df, n_docs_by_id[&id],
                "`shared` df is that superfile's doc count"
            );
            assert!(
                p.bound.is_finite() && p.bound > 0.0,
                "every posting carries a real ceiling"
            );
            assert_ne!(
                p.location,
                Location::None,
                "few superfiles: locations are carried"
            );
        }
        let mut alpha: Vec<u64> = rt
            .block_on(index.postings(title_id(), "alpha"))
            .expect("lookup")
            .iter()
            .map(|p| p.df)
            .collect();
        alpha.sort_unstable();
        alpha_per_layer.sort_unstable();
        assert_eq!(
            alpha, alpha_per_layer,
            "per-superfile df for `alpha` matches the fixture"
        );
        assert!(
            rt.block_on(index.postings(title_id(), "absent"))
                .expect("lookup")
                .is_empty()
        );
    }
    /// GC keeps the referenced root and every slice it names, and sweeps
    /// a slice nothing references. The live set is read from the root, so
    /// the slices survive even though the manifest never lists them.
    #[test]
    fn gc_keeps_the_term_index_and_sweeps_an_orphan_slice() {
        use std::{fs, time::Duration};

        let (dir, storage, st, _) = optimized_fragmented_table();
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("reference");
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let root = rt
            .block_on(load_root(storage.as_ref(), &reference))
            .expect("root");
        let slice_paths: Vec<_> = root
            .layers
            .iter()
            .flat_map(|s| s.slices.iter())
            .map(|s| dir.path().join(slice_uri(&s.content_hash)))
            .collect();
        assert!(!slice_paths.is_empty());
        let orphan = dir
            .path()
            .join(slice_uri(&ContentHash::of(b"nothing references me")));
        fs::write(&orphan, b"stray slice bytes").expect("plant orphan");

        let report = st.gc(Duration::ZERO).expect("gc");

        assert!(
            dir.path().join(&reference.uri).exists(),
            "the referenced root survives"
        );
        for p in &slice_paths {
            assert!(
                p.exists(),
                "a slice the root names survives: {}",
                p.display()
            );
        }
        assert!(!orphan.exists(), "an unreferenced slice is swept");
        assert!(report.objects_deleted >= 1);
    }
    /// Compaction commits through the same path: the merged superfile's
    /// postings publish as a delta in the commit that removes its inputs.
    /// The root's superfile list is append-only, so the removed inputs stay
    /// listed — a reader ignores postings for superfiles no longer live —
    /// while every live superfile, the merged one included, is covered.
    #[test]
    fn compaction_publishes_the_merged_superfile_as_a_delta() {
        use crate::CompactionSettings;

        let (_dir, storage, st) = fresh_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let (live_before, root_before) = live_and_covered(&st, &storage, &rt);
        assert!(live_before.len() >= LAYERS);
        let layers_before = root_before.layers.len();
        // `s0d00` names one title in layer 0 — a superfile compaction
        // removes; `alpha` spans every layer.
        let before: Vec<Vec<String>> = ["alpha", "s0d00"]
            .iter()
            .map(|q| ranked_titles(&st, q))
            .collect();
        assert_eq!(before[1].len(), 1);

        st.compact(&CompactionSettings {
            min_fill_percent: 1,
            min_superfiles_for_merge: 2,
            ..CompactionSettings::default()
        })
        .expect("compact");

        let (live_after, root_after) = live_and_covered(&st, &storage, &rt);
        assert!(
            live_after.len() < live_before.len(),
            "compaction must have merged"
        );
        let covered: std::collections::HashSet<Uuid> =
            root_after.superfiles.iter().copied().collect();
        assert!(
            live_after.is_subset(&covered),
            "every live superfile — the merged one included — has postings"
        );
        assert!(
            covered.is_superset(&live_before),
            "removed inputs stay listed; readers filter them by liveness"
        );
        assert_eq!(
            root_after.layers.len(),
            layers_before + 1,
            "the compaction commit appended one delta"
        );

        // The merged superfile's postings are right, and the removed
        // inputs' postings are still there to be filtered out by liveness.
        let index = TermIndex::new(root_after, String::new(), Arc::clone(&storage), None);
        let shared = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("lookup");
        let n_docs: HashMap<Uuid, u64> = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| (e.superfile_id, e.n_docs))
            .collect();
        let live_postings: Vec<_> = shared
            .iter()
            .filter(|p| live_after.contains(&index.superfile_id(p.superfile).expect("ordinal")))
            .collect();
        assert_eq!(live_postings.len(), live_after.len());
        for p in live_postings {
            assert_eq!(
                p.df,
                n_docs[&index.superfile_id(p.superfile).expect("ordinal")]
            );
        }
        assert!(
            shared.len() > live_after.len(),
            "the removed inputs' postings remain until the next fold"
        );

        // Through the query path, a posting is followed only if its
        // superfile is live: the removed inputs' stale postings route
        // nowhere, the merged superfile's fresh ones route to it, and
        // every row comes back.
        let after: Vec<Vec<String>> = ["alpha", "s0d00"]
            .iter()
            .map(|q| ranked_titles(&st, q))
            .collect();
        assert_eq!(after, before, "the same rows rank after compaction");
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let routed = rt
            .block_on(select_superfiles(
                manifest,
                &[PruneLeaf::TermPresence {
                    column: "title".into(),
                    terms: vec!["s0d00".into()],
                    mode: BoolMode::Or,
                }],
            ))
            .expect("select");
        assert_eq!(
            routed.len(),
            1,
            "a removed input's token routes to one superfile"
        );
        assert!(
            live_after.contains(&routed[0].superfile_id),
            "and that superfile is the live, merged one"
        );
    }

    /// Superfiles a writer that keeps no index commits in the batch tests:
    /// one past a batch, so indexing them takes two.
    const UNINDEXED_SUPERFILES: usize = TERM_INDEX_BATCH_SUPERFILES + 1;

    /// A table on fault-injectable storage whose first
    /// [`UNINDEXED_SUPERFILES`] superfiles were committed by a writer that
    /// keeps no term index, reopened with the index on.
    fn table_with_unindexed_superfiles() -> (
        TempDir,
        Arc<FaultStorage>,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
    ) {
        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let faults = FaultStorage::wrap(inner);
        let storage: Arc<dyn StorageProvider> = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let unindexed =
            crate::supertable::Supertable::create(fresh_options(&storage).with_term_index(false))
                .expect("create");
        for layer in 0..UNINDEXED_SUPERFILES {
            commit_layer(&unindexed, layer);
        }
        drop(unindexed);
        let st = crate::supertable::Supertable::open(fresh_options(&storage)).expect("open");
        (dir, faults, storage, st)
    }

    /// The superfiles `shared` routes to through `root`.
    fn shared_superfiles(
        root: Root,
        storage: &Arc<dyn StorageProvider>,
        rt: &tokio::runtime::Runtime,
    ) -> HashSet<Uuid> {
        let index = TermIndex::new(root, String::new(), Arc::clone(storage), None);
        rt.block_on(index.postings(title_id(), "shared"))
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .collect()
    }

    /// Optimize indexes the superfiles the index does not list a batch at a
    /// time, each published as a commit publishes its own: more than one
    /// batch's worth takes a layer per batch, and the index ends complete.
    #[test]
    fn optimize_indexes_missing_superfiles_a_batch_at_a_time() {
        let (_dir, _faults, storage, st) = table_with_unindexed_superfiles();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        maintenance_only_optimize(&st);
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(live.len(), UNINDEXED_SUPERFILES);
        assert_eq!(root.layers.len(), 2, "one layer per batch");
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        assert_eq!(shared_superfiles(root, &storage, &rt), live);
    }

    /// A pass that stops after its first batch keeps it: the index lists
    /// that batch and stays incomplete, and the next optimize indexes only
    /// the rest.
    #[test]
    fn a_stopped_pass_keeps_the_batches_it_published() {
        let (_dir, faults, storage, st) = table_with_unindexed_superfiles();
        // Once the first batch's root is written, every slice write fails,
        // so the second batch cannot publish.
        let hook_faults = Arc::clone(&faults);
        faults.before(FaultOp::PutAtomic, "term-index/root-", move || {
            hook_faults.fail(FaultOp::PutAtomic, "term-index/slice-", usize::MAX);
        });
        assert!(st.optimize(&maintenance_only_options()).is_err());
        faults.clear();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(
            root.superfiles.len(),
            TERM_INDEX_BATCH_SUPERFILES,
            "the first batch is kept"
        );
        assert!(
            !st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        let first = root.layers.clone();

        maintenance_only_optimize(&st);
        let (_, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(
            root.layers[..first.len()],
            first[..],
            "the kept batch is built on"
        );
        assert_eq!(root.superfiles.len(), live.len());
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        assert_eq!(shared_superfiles(root, &storage, &rt), live);
    }
    /// Titles ranked for `query`, in result order, over the whole table.
    fn ranked_titles(st: &crate::supertable::Supertable, query: &str) -> Vec<String> {
        use arrow_array::{Array, LargeStringArray};

        use crate::Bm25SearchOptions;
        let reader = st.reader().expect("reader");
        let batches = reader
            .bm25_search(
                "title",
                query,
                DOCS_PER_LAYER * LAYERS,
                Bm25SearchOptions::new(),
                Some(&["title"]),
            )
            .expect("search");
        let mut out = Vec::new();
        for b in &batches {
            let titles = b
                .column(0)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("title");
            for i in 0..b.num_rows() {
                out.push(titles.value(i).to_owned());
            }
        }
        out
    }
    /// A row update replaces its rows with a fresh superfile through the
    /// update pipeline rather than the append path. Its postings publish
    /// with its entry all the same, so on a lazily loaded table — where
    /// part selection trusts a complete index — the replacement rows are
    /// found through it.
    #[test]
    fn updates_publish_the_replacement_superfile_into_the_index() {
        use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};
        use datafusion::prelude::{col, lit};

        use crate::{Bm25SearchOptions, supertable::Supertable};

        let (_dir, storage, st) = table_with(|o| {
            o.with_eager_load_threshold(0)
                .with_target_superfiles_per_part(1)
        });
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        let replacement: ArrayRef = Arc::new(LargeStringArray::from(vec!["zeta shared s0d00"]));
        let batch = RecordBatch::try_new(title_schema(), vec![replacement]).expect("batch");
        let stats = st
            .update(col("title").eq(lit("alpha shared s0d00")), &batch)
            .expect("update");
        assert_eq!(stats.matched(), 1);

        let consumer =
            Supertable::open(fresh_options(&storage).with_eager_load_threshold(0)).expect("open");
        let reader = consumer.reader().expect("reader");
        let manifest = reader.manifest();
        assert!(
            manifest.term_index_complete(),
            "a replacement with postings keeps the index complete"
        );
        let index = reader
            .block_on(manifest.term_index())
            .expect("the index loads")
            .expect("the table has an index");
        let unindexed: Vec<Uuid> = reader
            .block_on(manifest.get_all_superfiles_loaded())
            .expect("entries")
            .iter()
            .map(|e| e.superfile_id)
            .filter(|id| !index.is_indexed(id))
            .collect();
        assert!(
            unindexed.is_empty(),
            "every live superfile is indexed: {unindexed:?}"
        );
        let batches = reader
            .bm25_search(
                "title",
                "zeta",
                10,
                Bm25SearchOptions::new(),
                Some(&["_id", "score"]),
            )
            .expect("search");
        assert_eq!(
            hits_of(&batches).len(),
            1,
            "the replacement row is found through the index"
        );
    }

    /// A manifest entry for a superfile no commit built postings for.
    fn unindexed_entry() -> Arc<SuperfileEntry> {
        use crate::supertable::manifest::{SuperfileUri, VectorLayout};

        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: Uuid::new_v4(),
            uri: SuperfileUri::new_v4(),
            n_docs: 1,
            id_min: 1_000_000,
            id_max: 1_000_000,
            scalar_stats: Default::default(),
            fts_summary: Default::default(),
            vector_summary: Default::default(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// Commit a membership change that carries no postings: `add` joins
    /// the table, `remove` leaves it.
    fn commit_without_postings(
        st: &crate::supertable::Supertable,
        storage: &Arc<dyn StorageProvider>,
        add: Vec<Arc<SuperfileEntry>>,
        remove: &[Arc<SuperfileEntry>],
    ) -> Arc<crate::supertable::manifest::ManifestSnapshot> {
        use crate::supertable::writer::{CommitListMetadata, persist_commit_async};

        st.block_on_query(persist_commit_async(
            st.inner(),
            Arc::clone(storage),
            add,
            remove,
            Vec::new(),
            Vec::new(),
            CommitListMetadata::empty(),
            Vec::new(),
        ))
        .expect("commit")
    }

    /// A commit that publishes a superfile without postings — one whose
    /// path built no contribution — leaves the index unable to route to
    /// it, so the index must stop claiming to list every live superfile.
    #[test]
    fn a_superfile_published_without_postings_marks_the_index_incomplete() {
        let (_dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        let committed = commit_without_postings(&st, &storage, vec![unindexed_entry()], &[]);
        assert!(
            committed.term_index_ref().is_some(),
            "the prior root is carried forward"
        );
        assert!(
            !committed.term_index_complete(),
            "an unindexed live superfile makes the index incomplete"
        );
    }

    /// An index marked incomplete that already lists every live superfile
    /// is marked complete by the next maintenance rebuild, even though the
    /// rebuild produces the very root the manifest already references.
    ///
    /// The rebuild's root is content-addressed, so "nothing changed" and
    /// "the flag is still wrong" look the same from the reference alone. A
    /// rebuild that stopped there would leave the table routing by part
    /// summaries, and gathering global idf by opening superfiles, for as
    /// long as its membership stayed put.
    #[test]
    fn a_rebuild_matching_the_current_root_marks_the_index_complete() {
        let (_dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("the first commit publishes a root");

        // An unindexed superfile marks the index incomplete; removing it
        // leaves the index listing every live superfile while still marked
        // incomplete, with the root unchanged throughout.
        let entry = unindexed_entry();
        commit_without_postings(&st, &storage, vec![Arc::clone(&entry)], &[]);
        let stuck = commit_without_postings(&st, &storage, Vec::new(), &[entry]);
        // A direct commit does not advance the handle; adopt it, as a later
        // open would.
        st.block_on_query(st.refresh()).expect("refresh");
        assert_eq!(stuck.term_index_ref(), Some(&reference));
        assert!(!stuck.term_index_complete());
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        let covered: std::collections::HashSet<Uuid> = root.superfiles.iter().copied().collect();
        assert_eq!(
            covered, live,
            "the index already lists every live superfile"
        );

        maintenance_only_optimize(&st);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        assert_eq!(
            manifest.term_index_ref(),
            Some(&reference),
            "the rebuild reproduces the root it found"
        );
        assert!(
            manifest.term_index_complete(),
            "a rebuild over the whole membership marks the index complete"
        );
    }

    /// An empty FTS table whose storage can fail chosen operations.
    fn fault_table() -> (
        TempDir,
        Arc<FaultStorage>,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
    ) {
        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let faults = FaultStorage::wrap(inner);
        let storage: Arc<dyn StorageProvider> = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let st = crate::supertable::Supertable::create(fresh_options(&storage)).expect("create");
        (dir, faults, storage, st)
    }

    /// Run a compaction-free optimize with term-index writes failing, and
    /// return whether it tried to write one: a batch of postings, a fold,
    /// or a root. Every one of them writes, even when it reproduces the
    /// same content-addressed objects.
    fn optimize_writes_term_index(
        st: &crate::supertable::Supertable,
        faults: &FaultStorage,
    ) -> bool {
        let fired_before = faults.fired();
        faults.fail(FaultOp::PutAtomic, STORAGE_PREFIX, 1);
        let result = st.optimize(&maintenance_only_options());
        faults.clear();
        let wrote = faults.fired() > fired_before;
        if !wrote {
            result.expect("optimize");
        }
        wrote
    }

    /// A fragmented table, optimized once.
    fn optimized_fault_table() -> (
        TempDir,
        Arc<FaultStorage>,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
    ) {
        let (dir, faults, storage, st) = fault_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        maintenance_only_optimize(&st);
        (dir, faults, storage, st)
    }

    /// A second optimize over an unchanged table finds nothing to index and
    /// nothing to fold, and writes nothing.
    #[test]
    fn a_repeat_optimize_writes_no_term_index() {
        let (_dir, faults, _storage, st) = optimized_fault_table();
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned();
        assert!(
            !optimize_writes_term_index(&st, &faults),
            "nothing changed, so nothing is written"
        );
        assert_eq!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_ref()
                .cloned(),
            reference
        );
    }

    /// Maintenance-only optimizes over an unchanged table with one superfile
    /// per manifest part keep the root, even from a freshly opened handle
    /// and after a compaction left replaced superfiles in it.
    #[test]
    fn repeat_maintenance_over_single_superfile_parts_keeps_the_root() {
        const COMMITS: usize = 40;
        const PASSES: usize = 4;
        const MERGE_MIN_SUPERFILES: u64 = 4;
        let (_dir, storage, _) = fresh_table();
        let options = || fresh_options(&storage).with_target_superfiles_per_part(1);
        let st = Supertable::open(options()).expect("open");
        for layer in 0..COMMITS {
            commit_layer(&st, layer);
        }
        st.optimize(&OptimizeOptions::compact(CompactionSettings {
            min_superfiles_for_merge: MERGE_MIN_SUPERFILES,
            ..CompactionSettings::default()
        }))
        .expect("compacting optimize");
        for layer in 0..COMMITS {
            commit_layer(&st, layer);
        }
        let maintenance = maintenance_only_options().with_steps(OptimizeSteps {
            drain_hidden_cells: false,
            compact: false,
            ..OptimizeSteps::default()
        });
        st.optimize(&maintenance)
            .expect("first maintenance optimize");
        drop(st);
        let term_index = |st: &Supertable| {
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_ref()
                .cloned()
        };
        for pass in 0..PASSES {
            let st = Supertable::open(options().with_eager_load_threshold(0)).expect("open");
            let before = term_index(&st);
            st.optimize(&maintenance).expect("optimize");
            assert_eq!(term_index(&st), before, "pass {pass} changed the root");
        }
    }

    /// An append after the last optimize publishes its own delta layer, so
    /// the next optimize, with fewer layers than a fold takes, has nothing
    /// to index or fold and writes nothing.
    #[test]
    fn an_appended_delta_layer_needs_no_term_index_write() {
        let (_dir, faults, storage, st) = optimized_fault_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, before) = live_and_covered(&st, &storage, &rt);
        commit_layer(&st, LAYERS);
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(
            root.layers.len(),
            before.layers.len() + 1,
            "the append added a delta"
        );
        assert!(live.iter().all(|id| root.superfiles.contains(id)));
        assert!(!optimize_writes_term_index(&st, &faults));
    }

    #[test]
    fn optimize_keeps_the_delta_layer_when_the_refresh_step_is_off() {
        let (_dir, _faults, storage, st) = optimized_fault_table();
        commit_layer(&st, LAYERS);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, before) = live_and_covered(&st, &storage, &rt);
        let steps = OptimizeSteps {
            refresh_term_index: false,
            ..OptimizeSteps::default()
        };
        st.optimize(&maintenance_only_options().with_steps(steps))
            .expect("optimize");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(
            root, before,
            "the index must be left as the commits wrote it"
        );
    }

    /// An incomplete index is completed by indexing only the superfiles it
    /// does not list, and a commit that lands while a batch publishes is
    /// kept: the retry indexes the batch on top of the root that commit
    /// published.
    #[test]
    fn a_commit_while_an_incomplete_index_is_completed_is_kept() {
        let (dir, faults, storage, st) = fault_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        // With its root gone, the next commit restarts the index from its
        // own superfile alone.
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("the commits publish a root");
        st.block_on_query(storage.delete(&reference.uri))
            .expect("delete root");
        commit_layer(&st, LAYERS);
        assert!(
            !st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );

        // Another process commits just before the batch publishes.
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let other = crate::supertable::Supertable::open(fresh_options(&local)).expect("open");
        faults.before(FaultOp::PutAtomic, "term-index/root-", move || {
            thread::spawn(move || commit_layer(&other, LAYERS + 1))
                .join()
                .expect("peer commit");
        });
        maintenance_only_optimize(&st);

        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(root.superfiles.len(), live.len(), "each listed once");
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let found: HashSet<Uuid> = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .collect();
        assert_eq!(found, live, "`shared` is found in every live superfile");
    }

    /// Small slices, so 600 titles make a layer too big for commits to fold, and 2 a small one.
    const RACING_SLICE_BYTES: usize = 32 << 10;

    /// Commits one small layer: two titles, both holding `shared`.
    fn commit_small(st: &crate::supertable::Supertable, tag: &str) {
        commit_titles(st, &[format!("shared {tag}a"), format!("shared {tag}b")]);
    }

    #[test]
    fn an_optimize_fold_lands_while_commits_keep_folding_their_layers() {
        // 8 big layers and 8 small ones; another process lands 9 small commits each time optimize
        // writes a fold, before its root is published:
        //  - the 9th commit folds the 8 small layers before it,
        //  - so a fold that read those can never land, and retries until it gives up,
        //  - the first fold loses once; the next leaves the small layers out, and lands.
        // This test pins that optimize lands under nonstop commits and the index answers as before.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let storage: Arc<dyn StorageProvider> = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let options = |storage: &Arc<dyn StorageProvider>| {
            let mut options = fresh_options(storage);
            options.term_index_slice_target_bytes = Some(RACING_SLICE_BYTES);
            options
        };
        let st = crate::supertable::Supertable::create(options(&storage)).expect("create");
        // 8 layers too big for commits to fold, then 8 small ones.
        for layer in 0..FOLD_FAN_OUT {
            let titles: Vec<String> = (0..600)
                .map(|doc| format!("shared big{layer}w{doc} big{layer}x{doc} big{layer}y{doc}"))
                .collect();
            commit_titles(&st, &titles);
        }
        for layer in 0..FOLD_FAN_OUT {
            commit_small(&st, &format!("s{layer}"));
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, before) = live_and_covered(&st, &storage, &rt);
        let commit_max = commit_layer_max(RACING_SLICE_BYTES);
        let large = |root: &Root| {
            root.layers
                .iter()
                .filter(|layer| layer_bytes(layer) > commit_max)
                .count()
        };
        assert_eq!(before.layers.len(), 2 * FOLD_FAN_OUT, "no commit folded");
        assert_eq!(
            large(&before),
            FOLD_FAN_OUT,
            "{:?}",
            before.layers.iter().map(layer_bytes).collect::<Vec<_>>()
        );

        let other = Arc::new(crate::supertable::Supertable::open(options(&local)).expect("open"));
        // Slice files on storage: a fold writes new ones, reapplying a kept fold writes none.
        let slices = {
            let dir = dir.path().to_path_buf();
            move || slice_objects(&dir)
        };
        let seen = Arc::new(Mutex::new(slices()));
        let folds = Arc::new(AtomicUsize::new(0));
        let racing = Arc::new(AtomicBool::new(true));
        // More rounds than a fold that keeps losing needs to run out of retries.
        let retries = options(&local).max_commit_retries as usize;
        for _ in 0..8 * retries {
            let (other, seen, folds, racing, slices) = (
                Arc::clone(&other),
                Arc::clone(&seen),
                Arc::clone(&folds),
                Arc::clone(&racing),
                slices.clone(),
            );
            faults.before(FaultOp::PutAtomic, "term-index/root-", move || {
                let mut seen = seen.lock().expect("seen");
                if !racing.load(Ordering::SeqCst) || slices().is_subset(&seen) {
                    return;
                }
                let round = folds.fetch_add(1, Ordering::SeqCst);
                thread::spawn(move || {
                    for layer in 0..=FOLD_FAN_OUT {
                        commit_small(&other, &format!("r{round}l{layer}"));
                    }
                })
                .join()
                .expect("peer commits");
                *seen = slices();
            });
        }
        maintenance_only_optimize(&st);

        let (live, root) = live_and_covered(&st, &storage, &rt);
        // The first fold loses to the commits, the next one lands.
        let made = folds.load(Ordering::SeqCst);
        assert!((2..=3).contains(&made), "{made} folds");
        assert!(
            large(&root) < FOLD_FAN_OUT,
            "the fold of the large layers landed: {:?}",
            root.layers.iter().map(layer_bytes).collect::<Vec<_>>()
        );
        assert_eq!(root.superfiles.len(), live.len(), "each listed once");
        assert_eq!(
            term_superfiles(&root, &storage, &rt, "shared"),
            live,
            "`shared` is found in every live superfile"
        );
        // A term of each large layer is found where it was before the race.
        for layer in 0..FOLD_FAN_OUT {
            let term = format!("big{layer}w7");
            assert_eq!(
                term_superfiles(&root, &storage, &rt, &term),
                term_superfiles(&before, &storage, &rt, &term),
                "`{term}`"
            );
            assert_eq!(
                term_superfiles(&root, &storage, &rt, &term).len(),
                1,
                "`{term}`"
            );
        }
        // And a term committed during the race, in the superfile it landed in.
        let raced = term_superfiles(&root, &storage, &rt, "r0l0a");
        assert_eq!(raced.len(), 1, "`r0l0a`");
        assert!(raced.is_subset(&live));

        // Reopen, as the optimizer does each pass, and add 8 big then 8 small layers again. The next
        // optimize still knows commits race this table, so its first fold leaves them the small
        // layers and lands with none refused; without that memory it takes them and loses.
        drop(st);
        let st = crate::supertable::Supertable::open(options(&storage)).expect("reopen");
        for layer in FOLD_FAN_OUT..2 * FOLD_FAN_OUT {
            let titles: Vec<String> = (0..600)
                .map(|doc| format!("shared big{layer}w{doc} big{layer}x{doc} big{layer}y{doc}"))
                .collect();
            commit_titles(&st, &titles);
        }
        for layer in 0..FOLD_FAN_OUT {
            commit_small(&st, &format!("t{layer}"));
        }
        *seen.lock().expect("seen") = slices();
        folds.store(0, Ordering::SeqCst);
        maintenance_only_optimize(&st);
        assert_eq!(folds.load(Ordering::SeqCst), 1, "the fold that knew lands");
        // Take the key now: a later quiet fold may renumber and change the first superfile.
        let table = live_and_covered(&st, &storage, &rt).1.superfiles[0];
        let remembered = || {
            RACING_COMMITS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains_key(&table)
        };
        assert!(remembered(), "commits raced the fold");
        // Commits stop after one more:
        //  - the next optimize still treats the table as racing and, with only their layers due,
        //    folds nothing,
        //  - the one after sees no commit since, so the table is quiet and forgotten.
        racing.store(false, Ordering::SeqCst);
        commit_small(&st, "last");
        let at = |st: &crate::supertable::Supertable| {
            st.inner()
                .manifest
                .load()
                .term_index_ref()
                .map(|at| at.uri.clone())
        };
        let last = at(&st);
        maintenance_only_optimize(&st);
        assert_eq!(at(&st), last, "only the commits' layers were due");
        assert!(remembered(), "still racing");
        maintenance_only_optimize(&st);
        assert!(!remembered(), "a quiet table forgets the race");
    }

    /// Superfile objects end with this, whatever their stem.
    const SUPERFILE_SUFFIX: &str = ".sf.parquet";

    /// A fault-injectable table of [`LAYERS`] commits with every superfile
    /// but the last removed: more than half the root's list is dead, so the
    /// next optimize folds every layer into one and numbers the live
    /// superfile afresh.
    fn table_due_a_renumbering_fold() -> (
        TempDir,
        Arc<FaultStorage>,
        Arc<dyn StorageProvider>,
        Supertable,
    ) {
        let (dir, faults, storage, st) = fault_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let reader = st.reader().expect("reader");
        let entries = reader.manifest().get_all_superfiles();
        commit_without_postings(&st, &storage, Vec::new(), &entries[..LAYERS - 1]);
        st.block_on_query(st.refresh()).expect("refresh");
        (dir, faults, storage, st)
    }

    /// The superfiles `term` routes to through `root`.
    fn term_superfiles(
        root: &Root,
        storage: &Arc<dyn StorageProvider>,
        rt: &tokio::runtime::Runtime,
        term: &str,
    ) -> HashSet<Uuid> {
        let index = TermIndex::new(root.clone(), String::new(), Arc::clone(storage), None);
        rt.block_on(index.postings(title_id(), term))
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .collect()
    }

    /// An optimize fold whose merged tiers a sweep deletes before the fold's
    /// root is published is given up and built again: the retry uploads what
    /// it publishes, so the index is whole and answers as before. No manifest
    /// names a fold's new objects until its root lands, so a sweep with no
    /// grace takes them, as the one here does. A retry that kept the fold it
    /// had built only wrote its root again, naming the deleted tiers on every
    /// attempt until it ran out of them.
    #[test]
    fn a_fold_writes_its_tiers_again_after_a_sweep_deleted_them() {
        let (dir, faults, storage, st) = fault_table();
        for layer in 0..FOLD_FAN_OUT {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let alpha = st
            .reader()
            .expect("reader")
            .count("title", "alpha", BoolMode::Or)
            .expect("count");
        let (_, live_root) = live_and_covered(&st, &storage, &rt);
        let live_root_uri = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .expect("a term index")
            .uri
            .clone();
        let live: HashSet<String> = object_uris(&live_root).chain([live_root_uri]).collect();
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));

        let fence = Arc::clone(&st.inner().reclaim_fence);
        let swept = Arc::new(Mutex::new(HashSet::new()));
        let hook_swept = Arc::clone(&swept);
        faults.before(FaultOp::PutAtomic, ROOT_URI_FRAGMENT, move || {
            let deleted = thread::spawn(move || {
                tokio::runtime::Runtime::new()
                    .expect("runtime")
                    .block_on(async {
                        let mut sweeping = fence.sweep().await;
                        let unnamed: HashSet<String> = local
                            .list_with_prefix(STORAGE_PREFIX)
                            .await
                            .expect("list")
                            .into_iter()
                            .filter(|key| !live.contains(key))
                            .collect();
                        sweeping.deleting(Arc::new(unnamed.clone()));
                        for key in &unnamed {
                            local.delete(key).await.expect("delete an unnamed object");
                        }
                        unnamed
                    })
            })
            .join()
            .expect("sweep");
            *hook_swept.lock().expect("swept") = deleted;
        });
        maintenance_only_optimize(&st);

        let (_, root) = live_and_covered(&st, &storage, &rt);
        let swept = swept.lock().expect("swept").clone();
        assert!(
            object_uris(&root).any(|uri| swept.contains(&uri)),
            "the fold names a tier the sweep deleted: swept {swept:?}, named {:?}",
            object_uris(&root).collect::<Vec<_>>()
        );
        for uri in object_uris(&root) {
            assert!(
                dir.path().join(&uri).exists(),
                "the root names {uri}, which is gone"
            );
        }
        let reader = st.reader().expect("reader");
        assert!(
            st.block_on_query(reader.manifest().term_index())
                .expect("the index loads")
                .is_some(),
            "reads go through the index"
        );
        assert_eq!(
            reader.count("title", "alpha", BoolMode::Or).expect("count"),
            alpha
        );
    }

    /// An optimize that indexes a batch of superfiles, whose new layer a
    /// sweep deletes before the batch's root is published, uploads the layer
    /// again on the retry, so the index is whole and answers as before. The
    /// index here is rebuilt with every object of the old one gone, so the
    /// batch writes each slice anew, which no manifest names until its root
    /// lands. A retry that kept the layer it had reserved only wrote its root
    /// again, naming the deleted slices on every attempt.
    #[test]
    fn an_indexed_batch_writes_its_layer_again_after_a_sweep_deleted_it() {
        let (dir, faults, storage, st) = fault_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let alpha = st
            .reader()
            .expect("reader")
            .count("title", "alpha", BoolMode::Or)
            .expect("count");
        drop(st);
        fs::remove_dir_all(dir.path().join(STORAGE_PREFIX)).expect("remove the index");
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));

        // No root loads, so the sweep finds every term-index object unnamed.
        let fence = Arc::clone(&st.inner().reclaim_fence);
        let swept = Arc::new(Mutex::new(HashSet::new()));
        let hook_swept = Arc::clone(&swept);
        faults.before(FaultOp::PutAtomic, ROOT_URI_FRAGMENT, move || {
            let deleted = thread::spawn(move || {
                tokio::runtime::Runtime::new()
                    .expect("runtime")
                    .block_on(async {
                        let mut sweeping = fence.sweep().await;
                        let unnamed: HashSet<String> = local
                            .list_with_prefix(STORAGE_PREFIX)
                            .await
                            .expect("list")
                            .into_iter()
                            .collect();
                        sweeping.deleting(Arc::new(unnamed.clone()));
                        for key in &unnamed {
                            local.delete(key).await.expect("delete an unnamed object");
                        }
                        unnamed
                    })
            })
            .join()
            .expect("sweep");
            *hook_swept.lock().expect("swept") = deleted;
        });
        maintenance_only_optimize(&st);

        let (_, root) = live_and_covered(&st, &storage, &rt);
        let swept = swept.lock().expect("swept").clone();
        assert!(
            object_uris(&root).any(|uri| swept.contains(&uri)),
            "the batch names a slice the sweep deleted: swept {swept:?}, named {:?}",
            object_uris(&root).collect::<Vec<_>>()
        );
        for uri in object_uris(&root) {
            assert!(
                dir.path().join(&uri).exists(),
                "the root names {uri}, which is gone"
            );
        }
        let reader = st.reader().expect("reader");
        assert!(
            st.block_on_query(reader.manifest().term_index())
                .expect("the index loads")
                .is_some(),
            "reads go through the index"
        );
        assert_eq!(
            reader.count("title", "alpha", BoolMode::Or).expect("count"),
            alpha
        );
    }

    /// A commit that lands while optimize folds the index is stacked on the
    /// fold as it was committed, not merged in: the retry writes no slice,
    /// the delta's ordinals still name its superfile, and the removed
    /// superfiles leave padding until the next optimize's fold drops it.
    #[test]
    fn a_commit_during_a_fold_is_stacked_on_it() {
        let (dir, faults, storage, st) = table_due_a_renumbering_fold();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (before, prior) = live_and_covered(&st, &storage, &rt);

        // Another process commits just before the fold publishes. From then
        // on a slice write fails, so the retry must not write one.
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let other = Supertable::open(fresh_options(&local)).expect("open");
        let peer_ref = Arc::new(Mutex::new(None));
        let hook_peer_ref = Arc::clone(&peer_ref);
        let hook_faults = Arc::clone(&faults);
        faults.before(FaultOp::PutAtomic, ROOT_URI_FRAGMENT, move || {
            let reference = thread::spawn(move || {
                commit_layer(&other, LAYERS);
                other
                    .reader()
                    .expect("reader")
                    .manifest()
                    .term_index_ref()
                    .cloned()
            })
            .join()
            .expect("peer commit");
            *hook_peer_ref.lock().expect("peer ref") = reference;
            hook_faults.fail(FaultOp::PutAtomic, "term-index/slice-", usize::MAX);
        });
        maintenance_only_optimize(&st);
        faults.clear();
        assert_eq!(faults.fired(), 0, "the retry wrote no slice");

        let (live, root) = live_and_covered(&st, &storage, &rt);
        let listed: HashSet<Uuid> = root
            .superfiles
            .iter()
            .copied()
            .filter(|id| !id.is_nil())
            .collect();
        assert_eq!(listed, live, "every live superfile, and nothing removed");
        assert_eq!(
            root.superfiles.len(),
            prior.superfiles.len() + 1,
            "the fold is padded to the root it was made of, the commit's superfile after"
        );
        assert_eq!(root.layers.len(), 2, "the fold, then the commit's delta");
        let peer_ref = peer_ref
            .lock()
            .expect("peer ref")
            .clone()
            .expect("the peer published a root");
        let peer_root = rt
            .block_on(load_root(storage.as_ref(), &peer_ref))
            .expect("peer root");
        assert_eq!(
            root.layers.last(),
            peer_root.layers.last(),
            "the delta is stacked as the peer committed it"
        );
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        assert_eq!(term_superfiles(&root, &storage, &rt, "shared"), live);
        // A term only the peer's superfile holds resolves to it alone, so
        // its delta's ordinal names the right superfile.
        let peer: HashSet<Uuid> = live.difference(&before).copied().collect();
        assert_eq!(peer.len(), 1, "the peer added one superfile");
        assert_eq!(
            term_superfiles(&root, &storage, &rt, &format!("s{LAYERS}d00")),
            peer,
            "the peer's own term resolves to its superfile"
        );

        maintenance_only_optimize(&st);
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(root.layers.len(), 1, "the next optimize folds every layer");
        assert_eq!(root.superfiles.len(), live.len(), "and drops the padding");
    }

    /// Arm `faults` so that a peer commits layer `next`, then `next + 1`,
    /// and so on, before each of the next `rounds` root writes: every publish
    /// in that window loses its race. A slice write after the first of them
    /// fails.
    fn commit_before_each_root_write(
        faults: &Arc<FaultStorage>,
        peer: Supertable,
        next: usize,
        rounds: usize,
    ) {
        if rounds == 0 {
            return;
        }
        let hook_faults = Arc::clone(faults);
        faults.before(FaultOp::PutAtomic, ROOT_URI_FRAGMENT, move || {
            let committer = peer.clone();
            thread::spawn(move || commit_layer(&committer, next))
                .join()
                .expect("peer commit");
            hook_faults.fail(FaultOp::PutAtomic, "term-index/slice-", usize::MAX);
            commit_before_each_root_write(&hook_faults, peer, next + 1, rounds - 1);
        });
    }

    /// Commits landing before every publish do not starve the fold: each
    /// retry stacks what landed and writes only a root, and the index it
    /// finally publishes resolves every commit's terms.
    #[test]
    fn a_fold_publishes_while_commits_keep_landing() {
        /// Commits that land, one before each publish of the fold.
        const ROUNDS: usize = 4;
        let (dir, faults, storage, st) = table_due_a_renumbering_fold();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, prior) = live_and_covered(&st, &storage, &rt);
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let other = Supertable::open(fresh_options(&local)).expect("open");
        commit_before_each_root_write(&faults, other, LAYERS, ROUNDS);
        maintenance_only_optimize(&st);
        faults.clear();
        assert_eq!(faults.fired(), 0, "no retry wrote a slice");

        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(
            root.layers.len(),
            1 + ROUNDS,
            "the fold, then each commit's delta"
        );
        assert_eq!(
            root.superfiles.len(),
            prior.superfiles.len() + ROUNDS,
            "the fold is padded to the root it was made of"
        );
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        assert_eq!(term_superfiles(&root, &storage, &rt, "shared"), live);
        for layer in LAYERS..LAYERS + ROUNDS {
            let found = term_superfiles(&root, &storage, &rt, &format!("s{layer}d00"));
            assert_eq!(
                found.len(),
                1,
                "layer {layer}'s own term is in one superfile"
            );
            assert!(found.is_subset(&live), "and it is a live one");
        }
    }

    /// A slice whose bytes no longer match its hash fails the fold that
    /// reads it, so optimize indexes every superfile again from an empty
    /// root rather than failing on every pass.
    #[test]
    fn a_corrupt_slice_a_fold_reads_is_repaired_by_indexing_again() {
        let (dir, _faults, storage, st) = table_due_a_renumbering_fold();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let path = dir
            .path()
            .join(slice_uri(&root.layers[0].slices[0].content_hash));
        let mut bytes = fs::read(&path).expect("read slice");
        let last = bytes.len() - 1;
        bytes[last] ^= u8::MAX;
        fs::write(&path, bytes).expect("corrupt slice");

        maintenance_only_optimize(&st);
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(
            root.superfiles.len(),
            live.len(),
            "indexed again from empty"
        );
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        assert_eq!(term_superfiles(&root, &storage, &rt, "shared"), live);
    }

    /// A root written before slice lengths were recorded is written again
    /// by optimize with each slice's length read from storage, so folds
    /// size its layers by their bytes.
    #[test]
    fn optimize_writes_an_unsized_root_again_with_its_slice_lengths() {
        let (_dir, storage, st, _) = optimized_fragmented_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, sized) = live_and_covered(&st, &storage, &rt);
        let bytes = format::encode_unsized_root(&sized);
        let store = &storage;
        st.block_on_query(stamp_with_retries(
            st.inner(),
            store,
            "unsized root",
            |old, _| {
                let bytes = bytes.clone();
                async move {
                    let reference = put_content_addressed(store.as_ref(), "root", bytes).await?;
                    Ok(Some(old.with_term_index(reference, true)))
                }
            },
        ))
        .expect("publish the unsized root");
        let (_, planted) = live_and_covered(&st, &storage, &rt);
        assert!(
            planted
                .layers
                .iter()
                .flat_map(|layer| &layer.slices)
                .all(|slice| slice.len == 0),
            "the planted root records no lengths"
        );

        maintenance_only_optimize(&st);
        let (_, mut root) = live_and_covered(&st, &storage, &rt);
        // The planted root is from before ordinal ranges and bases and the
        // rewrite keeps its layers as they are, so neither is compared. It
        // also predates block index ends, so its slices stay read whole until
        // a fold rewrites them.
        let mut sized = sized;
        for layer in root.layers.iter_mut().chain(&mut sized.layers) {
            layer.ordinals = None;
            layer.base = 0;
        }
        for slice in sized.layers.iter_mut().flat_map(|layer| &mut layer.slices) {
            slice.index_end = 0;
        }
        assert_eq!(root, sized, "every length is filled in from storage");
    }

    /// Arm `faults` so that, before each of the next `rounds` batches writes
    /// its slices, a peer that keeps no term index commits
    /// [`UNINDEXED_SUPERFILES`] superfiles, from layer `next` on: more than
    /// a batch indexes.
    fn commit_unindexed_before_each_batch(
        faults: &Arc<FaultStorage>,
        peer: Supertable,
        next: usize,
        rounds: usize,
    ) {
        if rounds == 0 {
            return;
        }
        let hook_faults = Arc::clone(faults);
        faults.before(FaultOp::PutAtomic, "term-index/slice-", move || {
            let committer = peer.clone();
            thread::spawn(move || {
                for layer in next..next + UNINDEXED_SUPERFILES {
                    commit_layer(&committer, layer);
                }
            })
            .join()
            .expect("peer commits");
            commit_unindexed_before_each_batch(
                &hook_faults,
                peer,
                next + UNINDEXED_SUPERFILES,
                rounds - 1,
            );
        });
    }

    /// Rounds of commits the peer in the pass-bound test makes: more than
    /// the passes the first one allows, so that without the bound the call
    /// would run on until the peer stops and the index is whole.
    const PEER_ROUNDS: usize = 8;

    /// A writer that adds superfiles without postings faster than a batch
    /// indexes them does not keep optimize going: it stops after the passes
    /// the index first called for, leaving the rest for the next optimize.
    #[test]
    fn optimize_stops_after_the_passes_the_index_first_called_for() {
        let (dir, faults, storage, st) = table_with_unindexed_superfiles();
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let peer = Supertable::open(fresh_options(&local).with_term_index(false)).expect("open");
        commit_unindexed_before_each_batch(&faults, peer, UNINDEXED_SUPERFILES, PEER_ROUNDS);
        maintenance_only_optimize(&st);

        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert!(
            !st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete(),
            "superfiles were still being added when it stopped"
        );
        assert!(root.superfiles.len() < live.len());
    }

    /// Optimize reads no superfile when the index already lists every live
    /// one: after a removal there is nothing to index, so with every
    /// superfile read failing it still completes, and every live superfile
    /// is found.
    #[test]
    fn optimize_reads_no_superfile_when_every_one_is_indexed() {
        let (_dir, faults, storage, st) = fault_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let reader = st.reader().expect("reader");
        let entries = reader.manifest().get_all_superfiles();
        commit_without_postings(&st, &storage, Vec::new(), &entries[..1]);
        drop(reader);
        drop(st);
        // A fresh handle holds no superfile in memory, so indexing one would
        // read it from storage.
        let st = crate::supertable::Supertable::open(fresh_options(&storage)).expect("open");
        faults.fail(FaultOp::Get, SUPERFILE_SUFFIX, usize::MAX);
        faults.fail(FaultOp::GetRange, SUPERFILE_SUFFIX, usize::MAX);
        maintenance_only_optimize(&st);
        faults.clear();
        assert_eq!(faults.fired(), 0, "no superfile was read");

        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let posted: HashSet<Uuid> = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .collect();
        assert!(posted.is_superset(&live), "every live superfile is found");
    }

    /// A slice the root names that is gone leaves the index unusable, so
    /// optimize indexes every superfile again from an empty root, a batch
    /// at a time, and publishes a whole index.
    #[test]
    fn a_missing_slice_falls_back_to_walking_every_superfile() {
        let (dir, storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let slice = &root.layers[0].slices[0];
        fs::remove_file(dir.path().join(slice_uri(&slice.content_hash))).expect("remove slice");

        maintenance_only_optimize(&st);
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert_eq!(root.layers.len(), 1);
        assert_eq!(root.superfiles.len(), live.len());
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let found: HashSet<Uuid> = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .collect();
        assert_eq!(found, live, "`shared` is found in every live superfile");
    }

    /// A commit that only removes superfiles appends no layer and leaves
    /// the index complete, with the removed superfile still listed. That
    /// calls for no term-index write: its postings are followed by nothing,
    /// and every live superfile is still found.
    #[test]
    fn a_removal_only_commit_calls_for_no_term_index_write() {
        let (_dir, faults, storage, st) = optimized_fault_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, before) = live_and_covered(&st, &storage, &rt);
        let reader = st.reader().expect("reader");
        let entries = reader.manifest().get_all_superfiles();
        commit_without_postings(&st, &storage, Vec::new(), &entries[..1]);
        // A direct commit does not advance the handle; adopt it.
        st.block_on_query(st.refresh()).expect("refresh");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        assert_eq!(root, before, "a removal appends no delta");
        assert_eq!(
            root.superfiles.len(),
            live.len() + 1,
            "the removed one is still listed"
        );

        assert!(!optimize_writes_term_index(&st, &faults));
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let posted: HashSet<Uuid> = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .collect();
        assert!(posted.is_superset(&live), "every live superfile is found");
    }

    /// An index marked incomplete whose root already lists every live
    /// superfile is marked complete, with no term-index object written.
    #[test]
    fn an_incomplete_index_listing_every_superfile_is_marked_complete() {
        let (_dir, faults, storage, st) = fault_table();
        commit_layer(&st, 0);
        // Adding then removing an unindexed superfile leaves the root as it
        // was but the index marked incomplete.
        let entry = unindexed_entry();
        commit_without_postings(&st, &storage, vec![Arc::clone(&entry)], &[]);
        commit_without_postings(&st, &storage, Vec::new(), &[entry]);
        st.block_on_query(st.refresh()).expect("refresh");
        assert!(
            !st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        assert!(!optimize_writes_term_index(&st, &faults));
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
    }

    /// A root that is gone is rebuilt.
    #[test]
    fn an_unloadable_root_triggers_the_rebuild() {
        let (dir, faults, storage, st) = optimized_fault_table();
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("reference");
        drop(st);
        fs::remove_file(dir.path().join(&reference.uri)).expect("remove root");
        // A fresh handle, so no loaded index is cached in memory.
        let st = crate::supertable::Supertable::open(fresh_options(&storage)).expect("open");
        assert!(optimize_writes_term_index(&st, &faults));
    }

    /// Every ceiling the index computes is an upper bound on the score any
    /// document actually receives — for single terms, multi-term unions
    /// and phrases under table-wide statistics, where the stored bound is
    /// rescaled from the superfile's own idf to the query's.
    /// A ceiling sums its terms in index order and a kernel sums the same
    /// scores in cursor order: the reassociation slack keeps the ceiling at
    /// or above the score for any order, up to a hundred terms and more.
    #[test]
    fn ceiling_slack_covers_summing_in_another_order() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            let n = 2 + (next() % 100) as usize;
            let terms: Vec<f32> = (0..n)
                .map(|_| (next() % 1_000_000) as f32 / 37_000.0 * (1 + next() % 3) as f32)
                .collect();
            let mut shuffled = terms.clone();
            for i in (1..n).rev() {
                shuffled.swap(i, (next() % (i as u64 + 1)) as usize);
            }
            let ceiling = terms.iter().sum::<f32>()
                * (1.0 + REASSOCIATION_ULPS_PER_TERM * n as f32 * f32::EPSILON);
            let score: f32 = shuffled.iter().sum();
            assert!(
                ceiling >= score,
                "{n} terms: ceiling {ceiling} under score {score}"
            );
        }
    }

    #[test]
    fn query_ceilings_bound_real_scores_for_terms_and_phrases() {
        use crate::Bm25SearchOptions;

        let (_dir, storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let reader = st.reader().expect("reader");
        let title = reader.manifest().field_id("title").expect("title id");
        let entries = reader.manifest().get_all_superfiles().to_vec();
        let ranges: Vec<(Uuid, i128, i128)> = entries
            .iter()
            .map(|e| (e.superfile_id, e.id_min, e.id_max))
            .collect();
        let superfile_of = |id: i128| -> Uuid {
            ranges
                .iter()
                .find(|(_, lo, hi)| *lo <= id && id <= *hi)
                .map(|(sf, _, _)| *sf)
                .expect("every hit falls in one superfile's id range")
        };
        // Table-wide idf per term, as the query scores with: N is the
        // scored-document total, df the sum
        // over every live superfile's posting.
        let scored_total: u64 = entries
            .iter()
            .map(|e| {
                e.fts_summary
                    .get(&title)
                    .and_then(|s| s.length_stats.as_ref().map(|l| l.n_scored_docs))
                    .unwrap_or(e.n_docs)
            })
            .sum();
        let global_idf: HashMap<&str, f32> = ["alpha", "beta", "shared", "s1d02"]
            .into_iter()
            .map(|term| {
                let df: u64 = rt
                    .block_on(index.postings(title_id(), term))
                    .expect("postings")
                    .iter()
                    .map(|p| p.df)
                    .sum();
                (term, bm25::idf(scored_total, df))
            })
            .collect();
        // (query, plain terms, phrases)
        let queries: [(&str, &[&str], &[&[&str]]); 6] = [
            ("alpha", &["alpha"], &[]),
            // A repeated term scores once per occurrence.
            ("alpha alpha", &["alpha", "alpha"], &[]),
            ("alpha shared", &["alpha", "shared"], &[]),
            ("\"alpha shared\"", &[], &[&["alpha", "shared"]]),
            (
                "shared \"alpha shared\"",
                &["shared"],
                &[&["alpha", "shared"]],
            ),
            ("beta \"shared s1d02\"", &["beta"], &[&["shared", "s1d02"]]),
        ];
        for (query, terms, phrases) in &queries {
            let phrases: Vec<Vec<&str>> = phrases.iter().map(|p| p.to_vec()).collect();
            let idf_used = |term: &str| global_idf[term];
            let ceilings = rt
                .block_on(index.query_ceilings(title, terms, &phrases, &entries, &idf_used))
                .expect("ceilings");
            let batches = reader
                .bm25_search(
                    "title",
                    query,
                    DOCS_PER_LAYER * LAYERS,
                    Bm25SearchOptions::new(),
                    Some(&["_id", "score"]),
                )
                .expect("search");
            let hits = hits_of(&batches);
            assert!(!hits.is_empty(), "{query}: the fixture has hits");
            for (id, score) in hits {
                let sf = superfile_of(id);
                let ceiling = ceilings[&sf];
                assert!(
                    score <= ceiling,
                    "{query} in {sf}: score {score} exceeds ceiling {ceiling}"
                );
                assert!(
                    ceiling.is_finite(),
                    "{query}: a real ceiling, not the placeholder"
                );
            }
        }
    }

    /// A phrase whose members all carry the placeholder bound is unbounded
    /// in that superfile, not absent: its ceiling is `+∞`, so the superfile
    /// is opened unconditionally rather than skipped.
    #[test]
    fn a_phrase_of_unbounded_members_has_an_unbounded_ceiling() {
        use crate::supertable::manifest::{SuperfileUri, VectorLayout};

        let dir = TempDir::new().expect("tempdir");
        // The `contribution` helper records the `+inf` placeholder bound.
        let c = contribution(&dir, 1, &[("title", "alpha", 5), ("title", "shared", 9)]);
        let built = build(&[c], &BuildPolicy::default()).expect("build");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reference = rt.block_on(write_built(&storage, built)).expect("write");
        let index = rt
            .block_on(TermIndex::load(Arc::clone(&storage), None, &reference))
            .expect("load");
        let entry = Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: Uuid::from_u128(1),
            uri: SuperfileUri::new_v4(),
            n_docs: 10,
            id_min: 0,
            id_max: 9,
            scalar_stats: Default::default(),
            fts_summary: Default::default(),
            vector_summary: Default::default(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        });
        let entries = vec![entry];
        let local = |_: &str| 1.0f32;
        // The contribution keyed `title` by the test's stable id; the entry
        // has no summary, so that id reads the same as any other there.
        let title = fid("title");
        let ceilings = rt
            .block_on(index.query_ceilings(
                title,
                &[],
                &[vec!["alpha", "shared"]],
                &entries,
                &local,
            ))
            .expect("ceilings");
        assert_eq!(ceilings[&Uuid::from_u128(1)], f32::INFINITY);
        let ceilings = rt
            .block_on(index.query_ceilings(title, &["alpha"], &[], &entries, &local))
            .expect("ceilings");
        assert_eq!(ceilings[&Uuid::from_u128(1)], f32::INFINITY);
    }

    /// A superfile whose best document ties the running k-th score is still
    /// opened: the stable `_id` order decides ties, so skipping it would
    /// return the wrong document. Two things keep it open, and this test
    /// exercises both together: the skip only fires for a ceiling strictly
    /// below the floor (`ceiling_can_compete`, pinned at exact equality by
    /// its own unit test), and the ceiling the query sees is widened by
    /// [`CEILING_SLACK`], so a real score that rounding put an ulp above
    /// its stored bound still cannot fall below it.
    #[test]
    fn a_superfile_whose_ceiling_ties_the_floor_is_still_opened() {
        use crate::{
            Bm25SearchOptions,
            runtime_metrics::op_stats::{self, with_op_stats},
        };

        let (_dir, _storage, st) = fresh_table_with_open_window_no_tiers(1);
        // Every title is three tokens, so length normalization is identical
        // everywhere and `alpha shared x` scores the same in both superfiles
        // under table-wide statistics. The second superfile's tf-2 title
        // gives it the higher ceiling, so it opens first; the first
        // superfile's ceiling then equals the k-th score exactly.
        commit_titles(&st, &["alpha shared x".to_owned()]);
        commit_titles(
            &st,
            &["alpha alpha x".to_owned(), "alpha shared x".to_owned()],
        );
        let run = |k: usize| -> (Vec<(i128, f32)>, u64) {
            with_op_stats(|| {
                let reader = st.reader().expect("reader");
                let batches = reader
                    .bm25_search(
                        "title",
                        "alpha",
                        k,
                        Bm25SearchOptions::new(),
                        Some(&["_id", "score"]),
                    )
                    .expect("search");
                let opened = op_stats::current()
                    .expect("metered")
                    .score_pruning_survived();
                (hits_of(&batches), opened)
            })
            .0
        };
        let (all, _) = run(3);
        assert_eq!(all.len(), 3);
        assert_eq!(
            all[1].1, all[2].1,
            "the two `alpha shared x` titles tie on score"
        );
        assert!(all[1].0 < all[2].0, "ties resolve to the lower id");
        let (top2, opened) = run(2);
        assert_eq!(opened, 2, "the tying superfile is opened");
        assert_eq!(
            top2,
            all[..2].to_vec(),
            "and its lower-id document wins the tie"
        );
    }

    /// Ceiling-ordered opening changes only which superfiles are opened,
    /// never the answer: a multi-term query with a phrase returns the same
    /// `(id, score)` list at every window width, and the same as the
    /// unordered path (which a scoring override selects).
    #[test]
    fn ceiling_ordered_results_match_at_every_window_and_the_unordered_path() {
        use crate::{Bm25SearchOptions, superfile::fts::bm25::Bm25Params};

        let query = "alpha beta \"alpha shared\"";
        let k = 7;
        let mut results: Vec<Vec<(i128, f32)>> = Vec::new();
        for window in [1usize, 2, 64] {
            let (_dir, _storage, st) = fresh_table_with_open_window(window);
            for layer in 0..LAYERS {
                commit_layer(&st, layer);
            }
            let reader = st.reader().expect("reader");
            let ordered = reader
                .bm25_search(
                    "title",
                    query,
                    k,
                    Bm25SearchOptions::new(),
                    Some(&["_id", "score"]),
                )
                .expect("search");
            let defaults = Bm25Params::default();
            let unordered = reader
                .bm25_search(
                    "title",
                    query,
                    k,
                    Bm25SearchOptions::new().with_bm25(defaults.k1, defaults.b),
                    Some(&["_id", "score"]),
                )
                .expect("search");
            let ordered = hits_of(&ordered);
            assert_eq!(ordered.len(), k);
            assert_eq!(
                ordered,
                hits_of(&unordered),
                "window {window}: the ordered and unordered paths agree"
            );
            results.push(ordered);
        }
        // Ids are minted per table, so across tables the scores are what
        // must agree; within a table the `(id, score)` lists already did.
        let scores: Vec<Vec<f32>> = results
            .iter()
            .map(|r| r.iter().map(|(_, s)| *s).collect())
            .collect();
        assert!(
            scores.iter().all(|s| *s == scores[0]),
            "every window returns the same ranking: {results:?}"
        );
    }

    /// A memo that covers only some of a query's terms serves those and
    /// leaves the rest to the dictionary: the hits are identical to a run
    /// with no memo and to a run whose memo covers every term.
    #[test]
    fn a_partial_memo_falls_back_to_the_dictionary_for_the_terms_it_lacks() {
        use crate::superfile::{
            SuperfileReader,
            fts::reader::{ClauseLists, QueryIdf, ScoringView},
        };

        let (dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let entries = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        assert_eq!(entries.len(), 1);
        let bytes = std::fs::read(dir.path().join(entries[0].uri.storage_path())).expect("bytes");
        let sf = SuperfileReader::open(Bytes::from(bytes)).expect("open");
        let memo_for = |terms: &[&str]| {
            let by_sf = rt
                .block_on(index.locations(title_id(), terms, &entries))
                .expect("locations");
            let pairs: Vec<(&str, u64, DictEntry)> = by_sf[&entries[0].superfile_id]
                .iter()
                .filter_map(|(t, df, l)| l.to_dict_value().map(|v| (t.as_str(), *df, v)))
                .collect();
            assert_eq!(pairs.len(), terms.len(), "every asked term has a location");
            rt.block_on(sf.term_memo_from_dict_values(&pairs))
                .expect("memo")
        };
        let run = |memo: Option<&crate::superfile::fts::reader::FetchedTermMemo>| {
            let prep = rt
                .block_on(sf.prepare_clauses(
                    "title",
                    ClauseLists {
                        musts: &["alpha", "shared"],
                        shoulds: &[],
                        negatives: &[],
                        must_phrases: &[],
                        should_phrases: &[],
                        negative_phrases: &[],
                        idf: QueryIdf::ThisFile,
                        prefetched: memo,
                        live_floor: None,
                        allow: None,
                        exact_count: false,
                    },
                    DOCS_PER_LAYER,
                    f32::NEG_INFINITY,
                    &ScoringView::default(),
                ))
                .expect("prepare");
            let mut hits = sf.run_prepared(prep, &ScoringView::default()).expect("run");
            hits.sort_by_key(|hit| hit.0);
            hits
        };
        let plain = run(None);
        assert!(!plain.is_empty());
        let partial = memo_for(&["shared"]);
        assert_eq!(
            run(Some(&partial)),
            plain,
            "a memo missing `alpha` still finds it"
        );
        let full = memo_for(&["alpha", "shared"]);
        assert_eq!(run(Some(&full)), plain, "a memo covering both terms agrees");
    }

    /// A lazily loaded handle reloads the index when its own commit
    /// publishes a new root: rows committed after the first query are
    /// found through the index, which lists the new superfile.
    #[test]
    fn a_lazy_handle_reloads_the_index_after_its_own_commit() {
        use crate::Bm25SearchOptions;

        let (_dir, _storage, st) = table_with(|o| {
            o.with_eager_load_threshold(0)
                .with_target_superfiles_per_part(1)
        });
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let search = |term: &str| -> usize {
            let reader = st.reader().expect("reader");
            let batches = reader
                .bm25_search(
                    "title",
                    term,
                    10,
                    Bm25SearchOptions::new(),
                    Some(&["_id", "score"]),
                )
                .expect("search");
            hits_of(&batches).len()
        };
        assert!(search("alpha") > 0, "the first query loads the index");
        let first_root = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("reference");
        commit_titles(&st, &["zeta shared extra".to_owned()]);
        assert_eq!(search("zeta"), 1, "the new row is found after the commit");
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let reference = manifest.term_index_ref().cloned().expect("reference");
        assert_ne!(reference, first_root, "the commit published a new root");
        let index = reader
            .block_on(manifest.term_index())
            .expect("the index loads")
            .expect("the table has an index");
        assert_eq!(
            index.root_uri(),
            reference.uri,
            "the loaded index is the new root's"
        );
        let newest = manifest
            .get_all_superfiles()
            .iter()
            .max_by_key(|e| e.id_min)
            .expect("entries")
            .superfile_id;
        assert!(index.is_indexed(&newest), "the new superfile is listed");
    }

    #[tokio::test]
    async fn a_root_load_does_not_wait_for_its_copy_on_local_disk() {
        // A root loaded from the object store with an empty disk cache.
        //  - the load returns before the copy is on local disk: this runtime
        //    runs one task at a time, and the load ends without letting the
        //    one that saves the copy run;
        //  - a load that comes before it lands is answered from memory;
        //  - the copy lands by itself, and the next load reads it from there.
        // This test pins that the first read or write after a commit does not
        // wait for a sync of the local disk.
        let (_dir, storage, reference) = task::spawn_blocking(|| {
            let (dir, storage, st) = fresh_table();
            commit_layer(&st, 0);
            let reader = st.reader().expect("reader");
            let reference = reader.manifest().term_index_ref().cloned();
            (dir, storage, reference.expect("a root"))
        })
        .await
        .expect("table");
        let cache_dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(cache_dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let faults = FaultStorage::wrap(storage);
        let load = || load_root_through(faults.as_ref(), Some(&disk), &reference);
        load().await.expect("load from storage");
        assert!(!disk.contains(&reference.content_hash), "not waited for");
        faults.fail(FaultOp::Get, ROOT_URI_FRAGMENT, usize::MAX);
        load().await.expect("load from the copy being saved");
        for _ in 0..PROMOTION_WAIT_POLLS {
            if disk.contains(&reference.content_hash) {
                break;
            }
            sleep(PROMOTION_WAIT_POLL).await;
        }
        assert!(disk.contains(&reference.content_hash), "the copy lands");
        // Reads the file only, never the bytes in memory.
        disk.read_range(&reference.content_hash, 0, 1)
            .expect("the copy is on disk");
        load().await.expect("load from local disk");
    }

    #[tokio::test]
    async fn a_range_of_a_slice_being_saved_is_read_from_memory() {
        // A slice fetched whole, its copy not on local disk yet: this runtime
        // runs one task at a time, and nothing here lets the one that saves
        // the copy run. With storage refusing ranged reads:
        //  - a range within the slice is answered from memory;
        //  - one past its end is not, and goes to storage.
        let (_dir, storage, reference) = task::spawn_blocking(|| {
            let (dir, storage, st) = fresh_table();
            commit_layer(&st, 0);
            let reader = st.reader().expect("reader");
            let reference = reader.manifest().term_index_ref().cloned();
            (dir, storage, reference.expect("a root"))
        })
        .await
        .expect("table");
        let root = load_root(storage.as_ref(), &reference).await.expect("root");
        let hash = root.layers[0].slices[0].content_hash;
        let cache_dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(cache_dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let faults = FaultStorage::wrap(storage);
        faults.fail(FaultOp::GetRange, SLICE_URI_FRAGMENT, usize::MAX);
        let whole = fetch_to_use(faults.as_ref(), Some(&disk), &slice_uri(&hash), &hash)
            .await
            .expect("whole slice");
        let index = TermIndex::new(root, String::new(), faults, Some(Arc::clone(&disk)));
        let len = whole.len() as u64;
        let range = index.slice_range(&hash, 1..len).await;
        assert_eq!(range.expect("from memory"), whole.slice(1..));
        assert!(!disk.contains(&hash), "the copy is not on disk yet");
        let past_end = index.slice_range(&hash, 1..len + 1).await;
        assert!(matches!(past_end, Err(TermIndexError::Storage(_))));
    }

    /// A slice fetched whole once (its ranged reads failing) is served from
    /// the manifest disk cache afterwards, before any ranged read: with the
    /// object gone from storage, a fresh index over the same cache still
    /// answers, and one without the cache does not.
    #[test]
    fn slices_are_served_from_the_metadata_disk_cache_once_fetched() {
        let (dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let rt = Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let cache_dir = TempDir::new().expect("cache dir");
        let cache = MetadataDiskCache::new(cache_dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let whole_only = FaultStorage::wrap(Arc::clone(&storage));
        whole_only.fail(FaultOp::GetRange, SLICE_URI_FRAGMENT, usize::MAX);
        let warm = TermIndex::new(
            root.clone(),
            String::new(),
            whole_only,
            Some(Arc::clone(&cache)),
        );
        let first = rt
            .block_on(warm.postings(title_id(), "shared"))
            .expect("fetch through storage");
        assert!(!first.is_empty());
        for slice in root.layers.iter().flat_map(|s| s.slices.iter()) {
            fs::remove_file(dir.path().join(slice_uri(&slice.content_hash))).expect("remove slice");
        }
        let cached = TermIndex::new(
            root.clone(),
            String::new(),
            Arc::clone(&storage),
            Some(cache),
        );
        let again = rt
            .block_on(cached.postings(title_id(), "shared"))
            .expect("served from the disk cache");
        assert_eq!(*again, *first);
        let uncached = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        assert!(
            matches!(
                rt.block_on(uncached.postings(title_id(), "shared")),
                Err(TermIndexError::Storage(_))
            ),
            "without the cache the missing object is a storage error"
        );
    }

    /// The tier objects under `dir`, by name.
    fn tier_objects(dir: &TempDir) -> HashSet<String> {
        fs::read_dir(dir.path().join(STORAGE_PREFIX))
            .map(|entries| {
                entries
                    .map(|e| {
                        e.expect("dir entry")
                            .file_name()
                            .to_string_lossy()
                            .into_owned()
                    })
                    .filter(|name| name.starts_with("tier-"))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// What the current root names: every slice, tier list and tier chunk.
    fn objects_named_by(root: &Root) -> HashSet<String> {
        let mut named: HashSet<String> = root
            .layers
            .iter()
            .flat_map(|s| s.slices.iter())
            .map(|s| {
                slice_uri(&s.content_hash)
                    .trim_start_matches(STORAGE_PREFIX)
                    .to_string()
            })
            .collect();
        named.extend(
            root.layers
                .iter()
                .flat_map(|s| s.slices.iter())
                .filter_map(|s| s.tier.as_ref())
                .map(|t| format!("tier-{}.bin", t.to_hex())),
        );
        named
    }

    /// Every commit writes its layer's slice objects — the level heads'
    /// levels — and names them from the root; optimize, with nothing to
    /// index or fold, keeps them as they are; a sweep past the gap keeps
    /// what the current root names and nothing a replaced root named.
    #[test]
    fn commits_write_tiers_optimize_keeps_and_the_sweep_respects() {
        let (dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        commit_layer(&st, 1);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let current_ref = || {
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_ref()
                .cloned()
                .expect("a term-index reference")
        };
        let root = rt
            .block_on(load_root(storage.as_ref(), &current_ref()))
            .expect("root");
        assert_eq!(root.layers.len(), 2, "two deltas");
        assert!(
            root.layers
                .iter()
                .all(|s| s.slices.iter().any(|slice| slice.tier.is_some())),
            "each delta has a slice object"
        );
        let after_commits = tier_objects(&dir);
        let named = objects_named_by(&root);
        let with_tier = root
            .layers
            .iter()
            .flat_map(|s| s.slices.iter())
            .filter(|s| s.tier.is_some())
            .count();
        assert!(
            after_commits.iter().all(|o| named.contains(o)) && after_commits.len() == with_tier,
            "every tier object on disk is a slice's and named: {after_commits:?}"
        );
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let runs = rt
            .block_on(index.runs_many(title_id(), &["shared"]))
            .expect("runs")
            .remove(0);
        assert_eq!(runs.len(), 2, "one run per delta");
        let mut held = 0;
        for SliceRun {
            tier_object, run, ..
        } in runs.iter()
        {
            assert!(run.tier.is_none(), "commits keep no tiers");
            let head = run.head.as_ref().expect("a term in every title has a head");
            assert!(
                tier_object.is_some(),
                "its levels sit in the slice's object"
            );
            assert_eq!(head.floor, 0.0, "a whole list leaves nothing out");
            held += head.n_entries();
        }
        assert_eq!(
            held,
            2 * DOCS_PER_LAYER as u64,
            "the deltas' heads cover every document"
        );

        st.optimize(&maintenance_only_options()).expect("optimize");
        let kept_root = rt
            .block_on(load_root(storage.as_ref(), &current_ref()))
            .expect("root");
        assert_eq!(
            objects_named_by(&kept_root),
            named,
            "optimize keeps the tier objects the commits wrote"
        );

        st.gc(Duration::ZERO).expect("gc");
        let kept = tier_objects(&dir);
        let named: HashSet<String> = rt
            .block_on(async { objects_named_by(&kept_root) })
            .into_iter()
            .filter(|o| o.starts_with("tier-"))
            .collect();
        assert_eq!(
            kept, named,
            "the sweep keeps exactly the tier objects the current root names"
        );
    }

    /// A commit against a table whose pointer is gone refuses before it
    /// writes any term-index object: the pointer fence runs first, so a
    /// purged table gains no orphans.
    #[test]
    fn a_purged_table_refuses_the_commit_before_writing_index_objects() {
        use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};

        use crate::supertable::manifest::commit::POINTER_PATH;

        let (dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let objects = |dir: &TempDir| -> usize {
            std::fs::read_dir(dir.path().join(STORAGE_PREFIX))
                .expect("term-index dir")
                .count()
        };
        let before = objects(&dir);
        assert!(before >= 2, "a root and at least one slice");
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        rt.block_on(storage.delete(POINTER_PATH))
            .expect("delete pointer");
        let arr: ArrayRef = Arc::new(LargeStringArray::from(vec!["gamma shared late"]));
        let batch = RecordBatch::try_new(title_schema(), vec![arr]).expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        assert!(w.commit().is_err(), "the commit refuses");
        assert_eq!(objects(&dir), before, "no term-index object was written");
    }

    /// A prior root that cannot be read does not fail the commit: the
    /// index restarts from this commit's superfiles and is marked
    /// incomplete, and the next maintenance rebuild makes it whole again.
    #[test]
    fn an_unreadable_prior_root_restarts_the_index_incomplete() {
        let (dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live_before, _) = live_and_covered(&st, &storage, &rt);
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("reference");
        std::fs::remove_file(dir.path().join(&reference.uri)).expect("remove root");

        commit_layer(&st, 1);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        assert!(
            !manifest.term_index_complete(),
            "the restarted index does not list the earlier superfile"
        );
        let (live, root) = live_and_covered(&st, &storage, &rt);
        let covered: std::collections::HashSet<Uuid> = root.superfiles.iter().copied().collect();
        assert!(
            covered.is_disjoint(&live_before),
            "the earlier superfile is not listed"
        );
        assert_eq!(
            covered.len(),
            live.len() - live_before.len(),
            "this commit's superfiles are"
        );

        maintenance_only_optimize(&st);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        assert!(
            manifest.term_index_complete(),
            "a maintenance rebuild makes it whole"
        );
        let (live, root) = live_and_covered(&st, &storage, &rt);
        let covered: std::collections::HashSet<Uuid> = root.superfiles.iter().copied().collect();
        assert_eq!(covered, live);
    }

    /// GC with an unreadable root sweeps nothing: the live set cannot be
    /// derived, so the sweep errors rather than deleting slices it can no
    /// longer prove referenced.
    #[test]
    fn gc_refuses_to_sweep_when_the_root_is_unreadable() {
        use std::{fs, time::Duration};

        let (dir, storage, st, _) = optimized_fragmented_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("reference");
        let orphan = dir
            .path()
            .join(slice_uri(&ContentHash::of(b"nothing references me")));
        fs::write(&orphan, b"stray slice bytes").expect("plant orphan");
        fs::remove_file(dir.path().join(&reference.uri)).expect("remove root");

        assert!(st.gc(Duration::ZERO).is_err(), "the sweep refuses");
        assert!(orphan.exists(), "nothing was deleted, the orphan included");
        for slice in root.layers.iter().flat_map(|s| s.slices.iter()) {
            assert!(dir.path().join(slice_uri(&slice.content_hash)).exists());
        }
    }

    /// A commit's delta publishes a new root and leaves the previous one
    /// unreferenced. GC keeps it while it is younger than the safety gap,
    /// then sweeps it; the slices the new root still names survive both.
    #[test]
    fn gc_sweeps_a_superseded_root_and_keeps_the_slices_the_new_root_names() {
        use std::time::Duration;

        let (dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let first = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("first root");
        commit_layer(&st, 1);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let second = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("second root");
        assert_ne!(first, second);
        let first_path = dir.path().join(&first.uri);
        assert!(first_path.exists());

        st.gc(Duration::from_secs(3600)).expect("gc within the gap");
        assert!(first_path.exists(), "younger than the safety gap: kept");

        st.gc(Duration::ZERO).expect("gc");
        assert!(!first_path.exists(), "the superseded root is swept");
        assert!(dir.path().join(&second.uri).exists());
        for slice in root.layers.iter().flat_map(|s| s.slices.iter()) {
            assert!(
                dir.path().join(slice_uri(&slice.content_hash)).exists(),
                "a slice the current root names survives"
            );
        }
    }

    /// Optimize on an empty table publishes no index, and a repeat over an
    /// unchanged membership publishes nothing new — the same reference is
    /// found and no successor manifest is written.
    #[test]
    fn optimize_on_an_empty_table_publishes_no_index_and_a_repeat_is_a_no_op() {
        let (_dir, _storage, st) = fresh_table();
        maintenance_only_optimize(&st);
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_ref()
                .is_none(),
            "nothing to index"
        );
        commit_layer(&st, 0);
        maintenance_only_optimize(&st);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let reference = manifest.term_index_ref().cloned().expect("reference");
        let id = manifest.get_manifest_id();
        maintenance_only_optimize(&st);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        assert_eq!(manifest.term_index_ref(), Some(&reference));
        assert_eq!(
            manifest.get_manifest_id(),
            id,
            "no successor for an unchanged index"
        );
    }

    /// A slice with bytes past its declared sections is refused loudly,
    /// never read as a shorter but valid slice.
    #[test]
    fn a_slice_with_trailing_bytes_is_refused() {
        let dir = TempDir::new().expect("tempdir");
        let c = contribution(&dir, 1, &[("title", "alpha", 5)]);
        let built = build(&[c], &BuildPolicy::default()).expect("build");
        let mut bytes = bytes_of(&built.slices[0].1);
        assert!(Slice::open(&bytes).is_ok());
        bytes.push(0);
        assert!(
            matches!(Slice::open(&bytes), Err(TermIndexError::Malformed(m)) if m.contains("trailing")),
            "trailing bytes are malformed"
        );
    }

    /// An exact-match query resolves each superfile's terms from the
    /// index's postings locations: the docs are the ones the dictionary
    /// would give, and the table-level query plans exactly the reads the
    /// memo-fed superfile call plans — one fewer per superfile than a
    /// dictionary-first resolution.
    #[test]
    fn exact_match_reads_no_dictionary_when_the_index_knows_the_locations() {
        use crate::{
            runtime_metrics::op_stats::with_op_stats,
            superfile::{SuperfileReader, fts::reader::BoolMode},
        };

        let (dir, storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let reader = st.reader().expect("reader");
        let entries = reader.manifest().get_all_superfiles().to_vec();
        let terms = ["alpha", "shared"];
        let by_sf = rt
            .block_on(index.locations(title_id(), &terms, &entries))
            .expect("locations");

        let mut planned_with_memo = 0u64;
        let mut docs_total = 0usize;
        for e in &entries {
            let bytes =
                std::fs::read(dir.path().join(e.uri.storage_path())).expect("superfile bytes");
            let sf = SuperfileReader::open(Bytes::from(bytes)).expect("open");
            let pairs: Vec<(&str, u64, DictEntry)> = by_sf[&e.superfile_id]
                .iter()
                .filter_map(|(t, df, l)| l.to_dict_value().map(|v| (t.as_str(), *df, v)))
                .collect();
            let memo = rt
                .block_on(sf.term_memo_from_dict_values(&pairs))
                .expect("memo");
            let (plain, plain_work) = rt
                .block_on(sf.token_match("title", &terms, BoolMode::And))
                .expect("dictionary path");
            let (memoed, memo_work) = rt
                .block_on(sf.token_match_prefetched(
                    "title",
                    &terms,
                    BoolMode::And,
                    Some(&memo),
                    &QueryDict::default(),
                ))
                .expect("memo path");
            assert_eq!(memoed, plain, "same docs either way");
            assert_eq!(
                memo_work.planned_ranges + 1,
                plain_work.planned_ranges,
                "the memo path plans one read fewer: the dictionary"
            );
            planned_with_memo += memo_work.planned_ranges;
            docs_total += plain.len();
        }

        let ((hits, planned), _) = with_op_stats(|| {
            let reader = st.reader().expect("reader");
            let hits = reader
                .token_match("title", "alpha shared", BoolMode::And)
                .expect("token_match");
            let planned = crate::runtime_metrics::op_stats::current()
                .expect("metered")
                .snapshot()
                .planned_read_ranges;
            (hits, planned)
        });
        assert_eq!(hits.len(), docs_total);
        assert_eq!(
            planned, planned_with_memo,
            "the table-level query resolved every superfile from the index's locations"
        );
    }

    /// On a table wider than sixty-four superfiles whose index one
    /// maintenance rebuild covers in a single layer, a term in every
    /// superfile still resolves from the index's locations: each
    /// superfile's memo covers every query term, so the ranked walk never
    /// reads a dictionary.
    #[test]
    fn a_wide_folded_index_resolves_every_superfile_from_locations() {
        use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};

        use crate::{
            superfile::SuperfileReader,
            supertable::query::fts::{index_locations_for, memo_from_locations},
        };

        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .expect("pool"),
        );
        let (dir, _storage, st) =
            table_with(|o| o.with_writer_pool(pool).with_superfile_buffer_split_mb(0));
        // Nine commits of eight superfiles each: 72, past the width at
        // which locations were once dropped.
        for c in 0..9 {
            let titles: Vec<String> = (0..400)
                .map(|i| format!("shared common{} c{c}d{i:03}", i % 3))
                .collect();
            let arr: ArrayRef = Arc::new(LargeStringArray::from(
                titles.iter().map(String::as_str).collect::<Vec<_>>(),
            ));
            let batch = RecordBatch::try_new(title_schema(), vec![arr]).expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        st.refresh_term_index_sync(max_merge_input_bytes(&CompactionSettings::default()))
            .expect("maintenance refresh");
        let rt = tokio::runtime::Runtime::new().expect("rt");
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entries = manifest.get_all_superfiles().to_vec();
        assert!(entries.len() > 64, "wide table: {}", entries.len());
        let index = rt
            .block_on(manifest.term_index())
            .expect("index")
            .expect("indexed");
        assert!(
            index.root().layers.len() < 9,
            "the commits' layers folded: {}",
            index.root().layers.len()
        );
        let run = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("postings");
        assert_eq!(run.len(), entries.len());
        assert!(
            run.iter().all(|p| p.location != Location::None),
            "a term in every superfile keeps every location"
        );
        let terms = ["shared", "common1", "absent"];
        let locations = rt
            .block_on(index_locations_for(manifest, "title", &terms, &entries))
            .expect("locations");
        for e in &entries {
            let bytes =
                std::fs::read(dir.path().join(e.uri.storage_path())).expect("superfile bytes");
            let sf = SuperfileReader::open(Bytes::from(bytes)).expect("open");
            let memo = rt
                .block_on(memo_from_locations(&sf, &locations, e.superfile_id))
                .expect("a memo for an indexed superfile");
            assert!(
                memo.covers(&terms),
                "every query term is resolved, present or absent, without the dictionary"
            );
        }
    }

    /// A candidate plan — what a SQL `WHERE` on a text column and a filtered
    /// vector search resolve — reads no dictionary for the terms the index
    /// located: same rows as the dictionary path, one planned read fewer
    /// per superfile, and nothing changes for a column the memos lack.
    #[test]
    fn candidate_plans_resolve_from_the_index_locations() {
        use crate::{
            superfile::SuperfileReader,
            supertable::query::{
                candidate::CandidatePlan,
                fts::{memos_from_plan_locations, plan_locations_for},
            },
        };

        let (dir, _storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let entries = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        let plan = CandidatePlan::And(vec![
            CandidatePlan::TermsAll {
                column: "title".into(),
                field: None,
                tokens: vec!["alpha".into(), "shared".into()],
            },
            CandidatePlan::TermsAny {
                column: "title".into(),
                field: None,
                terms: vec!["s0d00".into(), "s1d02".into(), "absent".into()],
            },
        ]);
        let requests = plan.term_requests();
        assert_eq!(
            requests["title"],
            vec!["absent", "alpha", "s0d00", "s1d02", "shared"],
            "every exact-match term, once, per column"
        );
        // The real helpers: locations per column from the table's index,
        // then one memo per column per superfile — with the terms the index
        // shows absent from a superfile recorded as resolved misses.
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let locations = rt
            .block_on(plan_locations_for(manifest, &plan, &entries))
            .expect("locations");
        assert_eq!(locations.len(), 1, "one column");
        let mut total_rows = 0u64;
        for e in &entries {
            let bytes =
                std::fs::read(dir.path().join(e.uri.storage_path())).expect("superfile bytes");
            // Opened as from object storage, since only a downloaded dictionary is kept.
            let source: Arc<dyn LazyByteSource> = Arc::new(AsyncOnlySource(Bytes::from(bytes)));
            let sf = rt
                .block_on(SuperfileReader::open_lazy(source))
                .expect("open");
            let memos = rt.block_on(memos_from_plan_locations(&sf, &locations, e.superfile_id));
            assert!(
                memos.contains_key("title"),
                "an indexed superfile gets a memo"
            );
            let budget = ConnectionMemoryBudget::with_room();
            let dict = QueryDict::with_budget(&budget);
            let (plain, plain_work) = rt
                .block_on(plan.evaluate(&sf, None, &TermMemos::new(), &dict))
                .expect("dictionary path");
            assert!(budget.used() > 0, "the dictionary is kept");
            drop(dict);
            assert_eq!(budget.used(), 0, "and given back with its `QueryDict`");
            let (unkept, unkept_work) = rt
                .block_on(plan.evaluate(&sf, None, &TermMemos::new(), &QueryDict::default()))
                .expect("dictionary path, nothing kept");
            let (memoed, memo_work) = rt
                .block_on(plan.evaluate(&sf, None, &memos, &QueryDict::default()))
                .expect("memo path");
            assert_eq!(memoed, plain, "same rows either way");
            assert_eq!(unkept, plain, "same rows with nothing kept");
            // Without memos the two exact-match nodes share one dictionary read when it is kept,
            // read the dictionary's index and the blocks their terms fall in when it is not (more
            // ranges, each a block), and with memos read none.
            assert_eq!(memo_work.planned_ranges + 1, plain_work.planned_ranges);
            assert!(
                unkept_work.planned_ranges > plain_work.planned_ranges,
                "blocks, not the whole dictionary: {} vs {}",
                unkept_work.planned_ranges,
                plain_work.planned_ranges
            );
            total_rows += plain.map_or(0, |b| b.len());
        }
        assert!(total_rows > 0, "the fixture matches the plan");
    }

    /// Docs per superfile in the estimate test: 3x the short-posting limit,
    /// so common words like `shared` are stored in the long (PFOR) form.
    const WIDE_DOCS_PER_LAYER: usize = 3 * SHORT_MAX_DF;

    /// Commit one layer of [`WIDE_DOCS_PER_LAYER`] titles. `shared` is stored
    /// long, `alpha` short in layers 1 and 2, each `s{layer}d{i}` inline.
    fn commit_wide_layer(st: &Supertable, layer: usize) {
        commit_titles(st, &layer_titles(layer, WIDE_DOCS_PER_LAYER));
    }

    #[test]
    fn the_estimate_reads_no_superfile_for_terms_the_index_located() {
        // Three indexed layers, plus one from a writer with the index off.
        //  - an indexed superfile takes each word's `df` from the index and
        //    reads nothing.
        //  - the unindexed superfile reads its dictionary as before.
        //  - a word the index was never asked about also reads the dictionary.
        // This test pins that both paths give the same estimate, for every
        // posting form.
        let (dir, storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_wide_layer(&st, layer);
        }
        drop(st);
        let peer = Supertable::open(fresh_options(&storage).with_term_index(false)).expect("peer");
        commit_wide_layer(&peer, LAYERS);
        drop(peer);
        let st = Supertable::open(fresh_options(&storage)).expect("reopen");

        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entries = manifest.get_all_superfiles().to_vec();
        let index = rt
            .block_on(manifest.term_index())
            .expect("index")
            .expect("the table keeps an index");
        // What `title IN (...)` becomes (an OR of one AND per title), plus a
        // plain OR of single words.
        let title = |tokens: &[&str]| CandidatePlan::TermsAll {
            column: "title".into(),
            field: None,
            tokens: tokens.iter().map(|t| (*t).to_owned()).collect(),
        };
        let plan = CandidatePlan::And(vec![
            CandidatePlan::Or(vec![
                title(&["alpha", "shared", "s0d000"]),
                title(&["beta", "shared", "s1d003"]),
                title(&["alpha", "absent"]),
            ]),
            CandidatePlan::TermsAny {
                column: "title".into(),
                field: None,
                terms: vec!["shared".into(), "s2d004".into(), "absent".into()],
            },
        ]);
        let locations = rt
            .block_on(plan_locations_for(manifest, &plan, &entries))
            .expect("locations");
        // The fixture holds all three posting forms.
        let located = rt
            .block_on(index.locations(title_id(), &["alpha", "beta", "s0d000"], &entries))
            .expect("located");
        let forms = located.values().flatten().map(|(_, _, l)| l);
        let forms: Vec<&Location> = forms.collect();
        assert!(forms.iter().any(|l| matches!(l, Location::Pfor { .. })));
        assert!(forms.iter().any(|l| matches!(l, Location::Short { .. })));
        assert!(forms.iter().any(|l| matches!(l, Location::Inline { .. })));
        // `s0d001` is not in `plan`, so the index was never asked about it.
        let unasked = title(&["alpha", "s0d001"]);
        let plan = Arc::new(plan);
        let branches = BranchesByWord::new(&plan, &locations);
        let (mut matched, mut unindexed) = (0u64, 0usize);
        for e in &entries {
            let bytes = fs::read(dir.path().join(e.uri.storage_path())).expect("superfile bytes");
            let sf = SuperfileReader::open(Bytes::from(bytes)).expect("open");
            let here = IndexedSuperfile {
                locations: &locations,
                superfile: e.superfile_id,
            };
            let located = Some(here);
            let estimate = |plan: &CandidatePlan, located| {
                rt.block_on(plan.estimate(&sf, None, located, &QueryDict::default(), u64::MAX))
                    .expect("estimate")
            };
            let (from_dict, dict_work) = estimate(&plan, None);
            let (from_index, index_work) = estimate(&plan, located);
            assert_eq!(
                from_index, from_dict,
                "the index gives the dictionary's estimate"
            );
            assert!(dict_work.planned_ranges > 0, "the dictionary path reads");
            match index.is_indexed(&e.superfile_id) {
                true => assert_eq!(
                    (index_work.planned_ranges, index_work.postings_bytes),
                    (0, 0),
                    "every leaf answered from the index, nothing read"
                ),
                false => {
                    unindexed += 1;
                    assert_eq!(
                        index_work.planned_ranges, dict_work.planned_ranges,
                        "an unlisted superfile reads its dictionary as before"
                    );
                }
            }
            // Narrowed to the branches the superfile may match, the plan finds the same rows. An
            // `OR` left with `most` branches bounds nothing, so it admits more.
            let rows = |plan: &CandidatePlan| {
                rt.block_on(plan.evaluate(&sf, None, &TermMemos::new(), &QueryDict::default()))
                    .expect("evaluate")
                    .0
                    .expect("bounded")
            };
            let narrowed = |most| plan.for_superfile(&branches, here, most);
            assert_eq!(rows(&narrowed(u64::MAX)), rows(&plan));
            assert!(rows(&plan).is_subset(&rows(&narrowed(1))));
            assert_eq!(
                *narrowed(u64::MAX) != *plan,
                index.is_indexed(&e.superfile_id),
                "only an indexed superfile drops the branch of an absent word"
            );
            let (fallback, fallback_work) = estimate(&unasked, located);
            assert_eq!(fallback, estimate(&unasked, None).0);
            assert!(
                fallback_work.planned_ranges > 0,
                "an unasked term reads the dictionary"
            );
            matched += from_dict;
        }
        assert_eq!(unindexed, 1, "the peer's superfile is not indexed");
        assert!(matched > 0, "the fixture holds the plan's terms");
    }

    /// A term in every one of many superfiles keeps a location in each:
    /// there is no width past which locations are dropped. Without them a
    /// query on such a term reads every opened superfile's whole dictionary
    /// — megabytes each — for postings that are kilobytes.
    #[test]
    fn locations_are_kept_however_many_superfiles_hold_the_term() {
        let dir = TempDir::new().expect("tempdir");
        let n = 130;
        let contributions: Vec<Contribution> = (1..=n)
            .map(|i| {
                let mut w =
                    ContributionWriter::create(dir.path(), Uuid::from_u128(i as u128), i as i128)
                        .expect("create");
                w.push(
                    &fid("body").term_key("common"),
                    7,
                    1.5,
                    Location::Pfor {
                        offset: 100 * i as u64,
                        len: 64,
                        positions: None,
                    },
                    0.0,
                    &[],
                )
                .expect("push");
                w.finish().expect("finish")
            })
            .collect();
        let built = build(&contributions, &BuildPolicy::default()).expect("build");
        let run: Vec<Posting> = built
            .slices
            .iter()
            .filter_map(|(_, built)| {
                Slice::open(&bytes_of(built))
                    .expect("open")
                    .postings(&fid("body").term_key("common"))
                    .expect("ok")
            })
            .flatten()
            .collect();
        assert_eq!(run.len(), n);
        for (i, p) in run.iter().enumerate() {
            assert_eq!(
                p.location,
                Location::Pfor {
                    offset: 100 * (i as u64 + 1),
                    len: 64,
                    positions: None,
                },
                "superfile {} keeps its location",
                i + 1
            );
        }
    }

    /// Routing is exact: `Or` is the union of the terms' posting sets and
    /// `And` their intersection, term by term, on random corpora.
    #[test]
    fn routing_is_exact_on_random_corpora() {
        use proptest::prelude::*;

        let alphabet: Vec<String> = (0..12).map(|i| format!("t{i:02}")).collect();
        proptest!(ProptestConfig::with_cases(64), |(
            corpus in prop::collection::vec(prop::collection::btree_set(0usize..12, 0..8), 1..6),
        )| {
            let dir = TempDir::new().expect("tempdir");
            let contributions: Vec<Contribution> = corpus
                .iter()
                .enumerate()
                .map(|(i, terms)| {
                    let mut w = ContributionWriter::create(dir.path(), Uuid::from_u128(i as u128 + 1), i as i128).expect("create");
                    for t in terms {
                        w.push(&fid("body").term_key(&alphabet[*t]), 1 + *t as u64, f32::INFINITY, Location::None, 0.0, &[]).expect("push");
                    }
                    w.finish().expect("finish")
                })
                .collect();
            let policy = BuildPolicy {
            slice_target_bytes: 512 ,
            ..BuildPolicy::default()
        };
            let built = build(&contributions, &policy).expect("build");
            let store_dir = TempDir::new().expect("store dir");
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
            let rt = tokio::runtime::Runtime::new().expect("runtime");
            let reference = rt.block_on(write_built(&storage, built)).expect("write");
            let index = rt.block_on(TermIndex::load(Arc::clone(&storage), None, &reference)).expect("load");
            let holders = |t: usize| -> HashSet<Uuid> {
                corpus.iter().enumerate().filter(|(_, s)| s.contains(&t)).map(|(i, _)| Uuid::from_u128(i as u128 + 1)).collect()
            };
            for a in 0..12 {
                let single = rt.block_on(index.route(fid("body"), &[&alphabet[a]], BoolMode::Or)).expect("route");
                prop_assert_eq!(&single, &holders(a));
                for b in 0..12 {
                    let pair = [alphabet[a].as_str(), alphabet[b].as_str()];
                    let or = rt.block_on(index.route(fid("body"), &pair, BoolMode::Or)).expect("route");
                    let and = rt.block_on(index.route(fid("body"), &pair, BoolMode::And)).expect("route");
                    prop_assert_eq!(&or, &holders(a).union(&holders(b)).copied().collect::<HashSet<_>>());
                    prop_assert_eq!(&and, &holders(a).intersection(&holders(b)).copied().collect::<HashSet<_>>());
                }
            }
            let prefixed = rt.block_on(index.route_prefix(fid("body"), "t0")).expect("prefix");
            let expect: HashSet<Uuid> = (0..10).flat_map(holders).collect();
            prop_assert_eq!(prefixed, expect);
            // A prefix's terms, as only the even superfiles hold them: a
            // term the others alone hold is no longer in the table.
            let live: HashSet<Uuid> = (0..corpus.len())
                .filter(|i| i % 2 == 0)
                .map(|i| Uuid::from_u128(i as u128 + 1))
                .collect();
            let terms = rt.block_on(index.prefix_terms(fid("body"), "t0", &live)).expect("terms");
            let expect: BTreeSet<Vec<u8>> = (0..10)
                .filter(|&t| holders(t).iter().any(|id| live.contains(id)))
                .map(|t| alphabet[t].as_bytes().to_vec())
                .collect();
            prop_assert_eq!(terms, expect);
            prop_assert!(rt.block_on(index.route(fid("body"), &["nope"], BoolMode::Or)).expect("route").is_empty());
        });
    }

    /// Through the query path: superfile selection for a term is exactly
    /// the set of live superfiles whose dictionary holds it — no more (the
    /// bloom's false positives are gone) and no less.
    #[test]
    fn selection_routes_exactly_through_the_index() {
        use crate::supertable::query::prune::{PruneLeaf, select_superfiles};

        let (_dir, _storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        assert!(
            rt.block_on(manifest.term_index()).expect("loads").is_some(),
            "the snapshot exposes its index"
        );
        let select = |terms: &[&str], mode: BoolMode| -> HashSet<Uuid> {
            let leaf = PruneLeaf::TermPresence {
                column: "title".to_owned(),
                terms: terms.iter().map(|t| (*t).to_owned()).collect(),
                mode,
            };
            rt.block_on(select_superfiles(
                manifest.as_ref(),
                std::slice::from_ref(&leaf),
            ))
            .expect("select")
            .iter()
            .map(|e| e.superfile_id)
            .collect()
        };
        let live: HashSet<Uuid> = manifest
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        // Every title holds `shared` and `alpha` is in every layer.
        assert_eq!(select(&["shared"], BoolMode::Or), live);
        assert_eq!(select(&["alpha", "shared"], BoolMode::And), live);
        // A term in no superfile: exact routing returns nothing, where a
        // summary could only say "maybe".
        assert!(select(&["absent"], BoolMode::Or).is_empty());
        assert!(select(&["absent", "shared"], BoolMode::And).is_empty());
        assert_eq!(select(&["absent", "shared"], BoolMode::Or), live);
        // A layer-specific token (`s1d00` is only in layer 1's titles).
        let s1: HashSet<Uuid> = select(&["s1d00"], BoolMode::Or);
        assert_eq!(s1.len(), 1, "one superfile holds the token");
        let prefix = PruneLeaf::Prefix {
            column: "title".to_owned(),
            prefix: b"s1d".to_vec(),
        };
        let by_prefix: HashSet<Uuid> = rt
            .block_on(select_superfiles(
                manifest.as_ref(),
                std::slice::from_ref(&prefix),
            ))
            .expect("select")
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert_eq!(
            by_prefix, s1,
            "a prefix routes through the slices to the same superfile"
        );
        // An `OR` of routed terms keeps each branch's superfile. The second
        // branch sees only the superfiles the first did not keep, so its
        // routed answer must line up with that narrowed list.
        let term = |t: &str| {
            vec![PruneLeaf::TermPresence {
                column: "title".to_owned(),
                terms: vec![t.to_owned()],
                mode: BoolMode::Or,
            }]
        };
        let select_or = |branches: Vec<Vec<PruneLeaf>>| -> HashSet<Uuid> {
            let leaf = PruneLeaf::any_of(branches).expect("two non-empty branches");
            rt.block_on(select_superfiles(
                manifest.as_ref(),
                std::slice::from_ref(&leaf),
            ))
            .expect("select")
            .iter()
            .map(|e| e.superfile_id)
            .collect()
        };
        let s2 = select(&["s2d00"], BoolMode::Or);
        assert_eq!(
            select_or(vec![term("s1d00"), term("s2d00")]),
            &s1 | &s2,
            "each branch keeps the superfile its term routes to"
        );
        assert_eq!(
            select_or(vec![term("absent"), term("s1d00")]),
            s1,
            "a branch whose term is nowhere keeps nothing"
        );
        // The index routes an `OR` too, which is what lets a manifest loaded
        // part by part load only the parts its branches route to.
        let index = rt
            .block_on(manifest.term_index())
            .expect("loads")
            .expect("indexed");
        let route = |branches: Vec<Vec<PruneLeaf>>| {
            let leaf = PruneLeaf::any_of(branches).expect("two non-empty branches");
            rt.block_on(index.route_leaf(&leaf, manifest.as_ref()))
                .expect("route")
        };
        assert_eq!(
            route(vec![term("s1d00"), term("s2d00")]),
            Some(&s1 | &s2),
            "an OR routes to the union of its branches"
        );
        let unroutable = || {
            vec![PruneLeaf::NullCheck {
                column: "title".to_owned(),
                want_null: true,
            }]
        };
        assert_eq!(
            route(vec![term("s1d00"), unroutable()]),
            None,
            "a branch the index cannot answer leaves the OR unrouted"
        );
        let mixed = term("s1d00").into_iter().chain(unroutable()).collect();
        assert_eq!(
            route(vec![mixed, term("s2d00")]),
            Some(&s1 | &s2),
            "a branch's unanswerable leaf constrains nothing, its term still routes"
        );
        let inner = PruneLeaf::any_of(vec![term("s1d00"), term("s2d00")]).expect("inner OR");
        let s0 = select(&["s0d00"], BoolMode::Or);
        assert_eq!(
            route(vec![vec![inner], term("s0d00")]),
            Some(&(&s1 | &s2) | &s0),
            "a nested OR routes to the union of all its branches"
        );
    }

    /// Slice reads `lookup` has started on a fresh ranged index over `root`
    /// once it stalls with every slice read held.
    fn slice_reads_started<F, Fut>(
        rt: &Runtime,
        storage: &Arc<dyn StorageProvider>,
        root: &Root,
        lookup: F,
    ) -> usize
    where
        F: FnOnce(Arc<TermIndex>) -> Fut,
        Fut: Future<Output = ()>,
    {
        let slow = SlowStorage::wrap(Arc::clone(storage), Duration::ZERO);
        slow.hold_reads_of(SLICE_URI_FRAGMENT);
        let index = Arc::new(ranged_index(
            root,
            Arc::clone(&slow) as Arc<dyn StorageProvider>,
        ));
        rt.block_on(async {
            let mut lookup = pin!(lookup(index));
            for _ in 0..RACE_POLLS {
                assert!(poll!(lookup.as_mut()).is_pending(), "slice reads are held");
                task::yield_now().await;
            }
            let started = slow.reads_of(SLICE_URI_FRAGMENT);
            slow.release_reads();
            lookup.await;
            started
        })
    }

    /// A routed `OR` of one-value branches, as an `IN` list of multi-token
    /// ids becomes, looks up every branch's terms together: with slice reads
    /// held it has started as many as one lookup of all its terms, not only
    /// those of its first branch. Routed branch by branch, a cold `IN` list
    /// waited on one round of slice reads per value.
    #[test]
    fn a_routed_or_reads_every_branch_slice_at_once() {
        // The table only names the column; the index is one layer of small
        // slices over its terms, so the first and last term are far apart.
        let (_dir, _storage, st) = fresh_table();
        commit_layer(&st, 0);
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let snapshot: &ManifestSnapshot = manifest.as_ref();
        let rt = Runtime::new().expect("runtime");
        let dir = TempDir::new().expect("tempdir");
        let terms: Vec<String> = (0..BATCH_TERMS).map(|i| format!("k{i:04}")).collect();
        let planted: Vec<(FieldId, &str, u64)> =
            terms.iter().map(|t| (title_id(), t.as_str(), 2)).collect();
        let policy = BuildPolicy {
            slice_target_bytes: BATCH_SLICE_TARGET_BYTES,
            ..BuildPolicy::default()
        };
        let store_dir = TempDir::new().expect("store dir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let built = build(&[contribution_of(&dir, 1, &planted)], &policy).expect("build");
        let root = built.root.clone();
        rt.block_on(write_built(&storage, built)).expect("write");
        let ends = [terms[0].as_str(), terms[BATCH_TERMS - 1].as_str()];
        let leaf = PruneLeaf::any_of(
            ends.iter()
                .map(|term| {
                    vec![PruneLeaf::TermPresence {
                        column: "title".to_owned(),
                        terms: vec![(*term).to_owned()],
                        mode: BoolMode::And,
                    }]
                })
                .collect(),
        )
        .expect("one branch per term");
        let first = [ends[0]];
        let together = slice_reads_started(&rt, &storage, &root, |index| async move {
            index.runs_many(title_id(), &ends).await.expect("lookup");
        });
        let first_only = slice_reads_started(&rt, &storage, &root, |index| async move {
            index.runs_many(title_id(), &first).await.expect("lookup");
        });
        assert!(
            first_only < together,
            "the two terms sit in different slices"
        );
        let routed = slice_reads_started(&rt, &storage, &root, |index| async move {
            index
                .route_leaf(&leaf, snapshot)
                .await
                .expect("route")
                .expect("routable");
        });
        assert_eq!(routed, together, "every branch's slice reads start at once");
    }
    /// Every posting's bound is a true ceiling: for each term, the highest
    /// score any document in that superfile actually receives under the
    /// superfile's own statistics does not exceed the artifact's bound for
    /// it. The oracle is each superfile searched on its own, so its scores
    /// are in the scale the bounds were baked in.
    #[test]
    fn bounds_are_upper_bounds_on_real_scores() {
        use crate::superfile::SuperfileReader;

        let (dir, storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let reader = st.reader().expect("reader");
        let superfiles: Vec<(Uuid, SuperfileReader)> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| {
                let bytes =
                    std::fs::read(dir.path().join(e.uri.storage_path())).expect("superfile bytes");
                let sf = SuperfileReader::open(Bytes::from(bytes)).expect("open");
                (e.superfile_id, sf)
            })
            .collect();
        let n_docs: HashMap<Uuid, u64> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| (e.superfile_id, e.n_docs))
            .collect();
        for term in ["shared", "alpha", "beta", "s1d00", "s2d04"] {
            let postings = rt
                .block_on(index.postings(title_id(), term))
                .expect("lookup");
            assert!(!postings.is_empty(), "{term} is indexed");
            // A posting's bound is a key; at the superfile's own idf it
            // bounds the superfile's own scores, an ulp of rounding aside.
            let bounds: HashMap<Uuid, f32> = postings
                .iter()
                .map(|p| {
                    let sf = index.superfile_id(p.superfile).expect("ordinal");
                    let ceiling = p.bound * bm25::idf(n_docs[&sf], p.df) * CEILING_SLACK;
                    (sf, ceiling)
                })
                .collect();
            for (sf, b) in &bounds {
                assert!(
                    b.is_finite(),
                    "{term} in {sf}: bound is a real ceiling, not the +inf placeholder"
                );
            }
            let mut observed_any = false;
            for (sf, superfile) in &superfiles {
                let hits = rt
                    .block_on(superfile.bm25_search_pretokenized(
                        "title",
                        &[term],
                        DOCS_PER_LAYER,
                        BoolMode::Or,
                    ))
                    .expect("search");
                let Some(observed) = hits.iter().map(|(_, s)| *s).reduce(f32::max) else {
                    continue;
                };
                observed_any = true;
                let bound = bounds
                    .get(sf)
                    .copied()
                    .unwrap_or_else(|| panic!("{term}: a superfile with hits has a posting"));
                assert!(
                    observed <= bound,
                    "{term} in {sf}: observed max {observed} exceeds bound {bound}"
                );
            }
            assert!(observed_any, "{term}: the fixture has hits");
        }
    }

    /// Like [`fresh_table`] with a ceiling-ordered open window of `window`
    /// superfiles (1 = strictly sequential, so skipping is observable).
    fn fresh_table_with_open_window(
        window: usize,
    ) -> (
        TempDir,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
    ) {
        table_with(|o| o.with_bound_ordered_open_window(window))
    }

    /// A table whose index keeps no tiers, so a ranked query takes the
    /// ceiling-ordered path and opens superfiles: what the open-count tests
    /// of that path exercise. With tiers the same queries are answered from
    /// the index without opening anything.
    fn fresh_table_with_open_window_no_tiers(
        window: usize,
    ) -> (
        TempDir,
        Arc<dyn StorageProvider>,
        crate::supertable::Supertable,
    ) {
        table_with(|o| {
            o.with_bound_ordered_open_window(window)
                .with_term_tier_entries_per_term(0)
        })
    }

    fn commit_titles(st: &crate::supertable::Supertable, titles: &[String]) {
        use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};
        let arr: ArrayRef = Arc::new(LargeStringArray::from(
            titles.iter().map(String::as_str).collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(title_schema(), vec![arr]).expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }

    /// `(_id, score)` per hit, in result order.
    fn hits_of(batches: &[arrow_array::RecordBatch]) -> Vec<(i128, f32)> {
        use arrow_array::{Array, Decimal128Array, Float32Array, Int64Array};
        let mut out = Vec::new();
        for b in batches {
            let scores = b
                .column(1)
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("score");
            let ids = b.column(0);
            for i in 0..b.num_rows() {
                let id: i128 = if let Some(a) = ids.as_any().downcast_ref::<Decimal128Array>() {
                    a.value(i)
                } else {
                    ids.as_any()
                        .downcast_ref::<Int64Array>()
                        .expect("_id")
                        .value(i) as i128
                };
                out.push((id, scores.value(i)));
            }
        }
        out
    }

    /// With superfiles opened in ceiling order and a strictly sequential
    /// window, a top-k query opens only the superfiles that can still place
    /// a document: the first open sets the floor, and a superfile whose
    /// ceiling is below it is never opened. Results are identical to the
    /// full walk (the same query with k large enough that nothing is
    /// skipped), and opening every superfile is what a large k still does.
    #[test]
    fn bound_ordered_opening_skips_superfiles_that_cannot_compete() {
        use crate::{
            Bm25SearchOptions,
            runtime_metrics::op_stats::{self, with_op_stats},
        };

        let (_dir, _storage, st) = fresh_table_with_open_window_no_tiers(1);
        // Layer 0 carries `alpha` three times per title — a clearly higher
        // ceiling than the single occurrence in layers 1 and 2.
        for layer in 0..3 {
            let word = if layer == 0 {
                "alpha alpha alpha"
            } else {
                "alpha"
            };
            let titles: Vec<String> = (0..DOCS_PER_LAYER)
                .map(|i| format!("{word} shared s{layer}d{i:02}"))
                .collect();
            commit_titles(&st, &titles);
        }
        let run = |k: usize| -> (Vec<(i128, f32)>, u64) {
            with_op_stats(|| {
                let reader = st.reader().expect("reader");
                let batches = reader
                    .bm25_search(
                        "title",
                        "alpha",
                        k,
                        Bm25SearchOptions::new(),
                        Some(&["_id", "score"]),
                    )
                    .expect("search");
                let opened = op_stats::current()
                    .expect("metered")
                    .score_pruning_survived();
                (hits_of(&batches), opened)
            })
            .0
        };
        let (all, opened_all) = run(3 * DOCS_PER_LAYER);
        assert_eq!(
            opened_all, 3,
            "a k that needs every document opens every superfile"
        );
        assert_eq!(all.len(), 3 * DOCS_PER_LAYER);

        let (top1, opened_1) = run(1);
        assert_eq!(top1, all[..1].to_vec(), "identical to the full walk");
        assert_eq!(
            opened_1, 1,
            "the highest-ceiling superfile alone decides the top 1"
        );

        let (top5, opened_5) = run(5);
        assert_eq!(top5, all[..5].to_vec());
        assert_eq!(
            opened_5, 1,
            "five hits all sit in the tf-3 superfile; the others' ceilings stay below the floor"
        );
    }
    /// A memo built from the index's locations resolves exactly what the
    /// superfile's own dictionary would: same `df`, same form, same postings
    /// bytes — with the dictionary never consulted.
    #[test]
    fn memo_from_index_locations_matches_the_dictionary() {
        use crate::superfile::{SuperfileReader, fts::reader::FetchedTermSlot};

        let (dir, storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let reader = st.reader().expect("reader");
        let entries = reader.manifest().get_all_superfiles().to_vec();
        let terms = ["shared", "alpha", "beta", "s1d00", "absent"];
        let by_sf = rt
            .block_on(index.locations(title_id(), &terms, &entries))
            .expect("locations");
        assert_eq!(
            by_sf.len(),
            entries.len(),
            "every indexed superfile has locations"
        );
        for e in &entries {
            let bytes =
                std::fs::read(dir.path().join(e.uri.storage_path())).expect("superfile bytes");
            let sf = SuperfileReader::open(Bytes::from(bytes)).expect("open");
            let locs = &by_sf[&e.superfile_id];
            assert!(
                locs.iter().all(|(t, _, _)| t != "absent"),
                "an absent term has no location"
            );
            let pairs: Vec<(&str, u64, DictEntry)> = locs
                .iter()
                .filter_map(|(t, df, l)| l.to_dict_value().map(|v| (t.as_str(), *df, v)))
                .collect();
            let memo = rt
                .block_on(sf.term_memo_from_dict_values(&pairs))
                .expect("memo");
            let names: Vec<&str> = pairs.iter().map(|(t, _, _)| *t).collect();
            let (dfs, _) = rt.block_on(sf.term_dfs("title", &names)).expect("dfs");
            let facts = rt
                .block_on(sf.term_index_facts("title", &names))
                .expect("facts");
            for ((name, df), fact) in names.iter().zip(dfs).zip(facts) {
                let fact = fact.expect("dictionary has it");
                assert_eq!(fact.df, df, "{name}: the cursor's df is the header's df");
                assert_eq!(
                    memo.df(name),
                    df,
                    "{name}: df from the index equals the dictionary's"
                );
                let slot = memo.lookup(name).expect("in memo").expect("present");
                match (slot, fact.entry) {
                    (
                        FetchedTermSlot::Inline { doc_id, tf },
                        DictEntry::Inline { doc_id: d, tf: t },
                    ) => {
                        assert_eq!((doc_id, tf), (d, t));
                    }
                    (
                        FetchedTermSlot::Pfor { bytes, short, .. },
                        DictEntry::Pfor {
                            postings_length,
                            short: s,
                            ..
                        },
                    ) => {
                        assert_eq!(short, s);
                        assert_eq!(
                            bytes.len() as u32,
                            postings_length,
                            "{name}: fetched exactly the postings range"
                        );
                    }
                    (_, value) => panic!("{name}: form mismatch against {value:?}"),
                }
            }
        }
    }
    /// A superfile committed with the term index carries no per-superfile
    /// term bloom, and the list carries no per-part union of them; term and
    /// prefix selection is still exact through the index, and with the index
    /// unavailable the absent bloom keeps every superfile — conservative,
    /// never wrong.
    #[test]
    fn committed_superfiles_carry_no_term_bloom_and_still_route_exactly() {
        use crate::supertable::query::{
            prune::{PruneLeaf, select_superfiles},
            skip::fts_bloom_skip,
        };

        let (_dir, _storage, st) = fresh_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entries = manifest.get_all_superfiles();
        let title = manifest.field_id("title").expect("title id");
        for e in entries {
            let summary = e.fts_summary.get(&title).expect("summary");
            assert!(
                summary.term_bloom.is_none(),
                "no per-superfile bloom is written"
            );
            assert!(
                summary.term_range.is_some(),
                "the term range is still recorded"
            );
            assert!(
                summary.length_stats.is_some(),
                "scoring statistics are still recorded"
            );
        }
        for part in manifest.get_all_list_entries() {
            if let Some(agg) = part.fts_summary_agg.get(&title) {
                assert!(agg.term_bloom.is_none(), "no per-part union bloom either");
            }
        }
        // The manifest-summary answer alone keeps everything (no information).
        let all_kept = fts_bloom_skip(entries, title, &["absent"], BoolMode::Or);
        assert!(all_kept.iter().all(|k| *k));
        // The index makes it exact.
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let leaf = PruneLeaf::TermPresence {
            column: "title".to_owned(),
            terms: vec!["absent".to_owned()],
            mode: BoolMode::Or,
        };
        assert!(
            rt.block_on(select_superfiles(
                manifest.as_ref(),
                std::slice::from_ref(&leaf)
            ))
            .expect("select")
            .is_empty()
        );
    }
    /// A committed superfile's open blob carries the parquet tail plus the
    /// two tiny FTS ranges a cold open reads — the header and the
    /// doc-lengths directory — and never the dictionary or the length
    /// arrays, which only a query that needs them reads.
    #[test]
    fn open_blob_inlines_the_fts_header_and_directory_but_not_the_dictionary() {
        let (_dir, _storage, st) = fresh_table();
        commit_layer(&st, 0);
        let reader = st.reader().expect("reader");
        for e in reader.manifest().get_all_superfiles() {
            let offsets = e.subsection_offsets.as_ref().expect("offsets recorded");
            assert_eq!(
                offsets.fts_open_ranges.len(),
                2,
                "the header and the directory: {:?}",
                offsets.fts_open_ranges
            );
            for &(off, len) in &offsets.fts_open_ranges {
                assert!(
                    len < 1024,
                    "an FTS open range is a few hundred bytes, never a dictionary: {len}"
                );
                assert!(
                    offsets
                        .open_blob
                        .iter()
                        .any(|(b_off, b)| *b_off == off && b.len() as u64 == len),
                    "each FTS open range is inlined"
                );
            }
            assert_eq!(
                offsets.open_blob.len(),
                1 + offsets.fts_open_ranges.len(),
                "the parquet tail plus the FTS open ranges"
            );
        }
    }
    /// The old format keeps working under the new reader, and mixes with
    /// the new format without changing an answer. The fixture is a table
    /// written by the engine before the term index existed: blooms in its
    /// parts, bloom unions in its list, no index.
    ///
    /// Four states of the same rows must answer every query identically:
    /// the fixture as written (blooms route); the fixture after the current
    /// writer appends a layer (index present but incomplete, so parts
    /// still route by summaries and only the new superfile is indexed);
    /// the fixture after a maintenance rebuild (index complete, blooms
    /// ignored); and a fresh table holding the same rows written entirely
    /// by the current writer.
    /// Recursive copy of a checked-in fixture into a scratch directory.
    /// Open a table written by the engine before the term index existed
    /// (the fixture's schema: one FTS column, no positions), with its options
    /// adjusted by `customize`.
    fn open_old_format(
        dir: &std::path::Path,
        customize: impl FnOnce(
            crate::supertable::SupertableOptions,
        ) -> crate::supertable::SupertableOptions,
    ) -> (Arc<dyn StorageProvider>, crate::supertable::Supertable) {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .expect("pool"),
        );
        open_old_format_fts_fixture(dir, |o| customize(o.with_writer_pool(pool)))
    }

    /// An upgraded table whose manifest is loaded lazily: the parts that
    /// mix superfiles written before the index (bloom-bearing) and after it
    /// (bloom-less) must keep no part-level bloom, or the part prune would
    /// treat the old superfiles' bloom as authoritative and drop terms that
    /// live only in the new superfiles.
    /// A superfile written before field ids names its columns only by
    /// name. The index keys by id, so the build resolves each such column
    /// through the table's schema: the index built over the old fixture
    /// answers for `title`'s id.
    #[test]
    fn superfiles_without_field_ids_are_keyed_by_the_id_their_name_resolves_to() {
        let fixture = old_format_fts_fixture();
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&fixture, dir.path());
        let (storage, st) = open_old_format(dir.path(), |o| o);
        maintenance_only_optimize(&st);

        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let title = manifest.field_id("title").expect("title is a table column");
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live, root) = live_and_covered(&st, &storage, &rt);
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let shared = rt
            .block_on(index.postings(title, "shared"))
            .expect("lookup");
        assert_eq!(
            shared.len(),
            live.len(),
            "`shared` is in every fixture superfile, filed under `title`'s id"
        );
    }

    /// A table written before the list carried the schema leaves that
    /// state on its first commit under this engine: the list it writes is
    /// at the current format, carries the schema document (the fixture's
    /// one column, minted id 1), bears a commit token, and is stamped with
    /// the identity hash rather than the creation-record hash it opened
    /// under.
    #[test]
    fn an_old_table_s_first_commit_writes_the_schema_into_the_list() {
        let fixture = old_format_fts_fixture();
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&fixture, dir.path());
        let (storage, st) = open_old_format(dir.path(), |o| o);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let options = Arc::clone(st.reader().expect("reader").options());
        let legacy = options.legacy_names();

        let before = current_list(&storage, &legacy, &rt);
        assert!(
            before.format_version.starts_with("1."),
            "the fixture's list predates the schema slot: {}",
            before.format_version
        );
        assert!(before.schema.is_none());
        assert!(before.commit_token.is_nil());

        commit_layer(&st, 3);

        let after = current_list(&storage, &legacy, &rt);
        assert_eq!(after.format_version, list::FORMAT_VERSION);
        let schema = after
            .schema
            .as_ref()
            .expect("the first commit fills the schema slot");
        assert_eq!(schema.id_of("title"), Some(FieldId(1)));
        assert_eq!(schema.schema_id(), 1);
        assert!(!after.commit_token.is_nil());
        assert_eq!(
            after.options_hash,
            compute_options_hash(&options, &after.partition_strategy)
        );
        assert_ne!(
            after.options_hash, before.options_hash,
            "the identity hash replaces the creation-record hash"
        );
    }

    #[test]
    fn upgraded_lazy_tables_find_terms_that_only_new_superfiles_hold() {
        use crate::Bm25SearchOptions;

        let fixture = old_format_fts_fixture();
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&fixture, dir.path());
        let (_storage, st) = open_old_format(dir.path(), |o| o.with_eager_load_threshold(0));
        for layer in 3..6 {
            commit_layer(&st, layer);
        }
        // Reopen lazily so part selection is what finds the rows.
        let (_storage, consumer) = open_old_format(dir.path(), |o| o.with_eager_load_threshold(0));
        let reader = consumer.reader().expect("reader");
        for token in ["s3d00", "s4d01", "s5d02"] {
            let batches = reader
                .bm25_search(
                    "title",
                    token,
                    10,
                    Bm25SearchOptions::new(),
                    Some(&["_id", "score"]),
                )
                .expect("search");
            assert_eq!(
                hits_of(&batches).len(),
                1,
                "{token} lives only in a superfile written after the index and must be found"
            );
        }
    }

    /// A read of the prior root that fails for a reason other than the
    /// object being gone or corrupt — a transient storage error — must not
    /// restart the index: the commit keeps the reference it had, marks the
    /// index incomplete (this commit's superfiles are not listed), and the
    /// next maintenance rebuild makes it whole. Only an absent or corrupt
    /// root restarts it.
    #[test]
    fn a_transient_read_of_the_prior_root_keeps_the_index_and_marks_it_incomplete() {
        let (_dir, faults, storage, st) = fault_table();
        commit_layer(&st, 0);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (live_before, root_before) = live_and_covered(&st, &storage, &rt);
        let first = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("reference");

        faults.fail(FaultOp::Get, "term-index/root-", 1);
        commit_layer(&st, 1);
        assert_eq!(faults.fired(), 1, "the prior-root read hit the fault");
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        assert_eq!(
            manifest.term_index_ref(),
            Some(&first),
            "the reference is carried forward, not restarted"
        );
        assert!(
            !manifest.term_index_complete(),
            "this commit's superfiles are not listed"
        );
        let (_, root_after) = live_and_covered(&st, &storage, &rt);
        assert_eq!(root_after, root_before, "the accumulated layers are intact");
        let covered: std::collections::HashSet<Uuid> =
            root_after.superfiles.iter().copied().collect();
        assert_eq!(covered, live_before);

        maintenance_only_optimize(&st);
        let reader = st.reader().expect("reader");
        assert!(
            reader.manifest().term_index_complete(),
            "maintenance makes it whole"
        );
        let (live, root) = live_and_covered(&st, &storage, &rt);
        let covered: std::collections::HashSet<Uuid> = root.superfiles.iter().copied().collect();
        assert_eq!(covered, live);
    }

    #[test]
    fn old_format_tables_read_and_mix_with_the_new_format() {
        use std::path::Path;

        use crate::{Bm25SearchOptions, supertable::Supertable};

        fn open(dir: &Path) -> (Arc<dyn StorageProvider>, Supertable) {
            open_old_format(dir, |o| o)
        }
        let queries: [(&str, BoolMode); 6] = [
            ("shared", BoolMode::Or),
            ("alpha", BoolMode::Or),
            ("alpha shared", BoolMode::And),
            ("beta s1d00", BoolMode::Or),
            ("s2d04", BoolMode::Or),
            ("absent", BoolMode::Or),
        ];
        // Rows are matched by title, not `_id`: ids are minted at write time,
        // so the fresh table's differ from the fixture's by construction.
        fn titled_hits(batches: &[arrow_array::RecordBatch]) -> Vec<(String, f32)> {
            use arrow_array::{Array, Float32Array, LargeStringArray};
            let mut out = Vec::new();
            for b in batches {
                let titles = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("title");
                let scores = b
                    .column(1)
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .expect("score");
                for i in 0..b.num_rows() {
                    out.push((titles.value(i).to_owned(), scores.value(i)));
                }
            }
            out
        }
        let answers = |st: &Supertable| -> Vec<Vec<(String, f32)>> {
            let reader = st.reader().expect("reader");
            queries
                .iter()
                .map(|(q, mode)| {
                    let batches = reader
                        .bm25_search(
                            "title",
                            q,
                            DOCS_PER_LAYER * (LAYERS + 1),
                            Bm25SearchOptions::new().with_mode(*mode),
                            Some(&["title", "score"]),
                        )
                        .expect("search");
                    let mut hits = titled_hits(&batches);
                    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    hits
                })
                .collect()
        };

        let fixture = old_format_fts_fixture();
        let work = TempDir::new().expect("tempdir");
        copy_dir_recursive(&fixture, work.path());

        // Cell 1: the old table as written. Blooms present, no index.
        let (_storage, st) = open(work.path());
        {
            let reader = st.reader().expect("reader");
            let manifest = reader.manifest();
            assert_eq!(manifest.get_all_superfiles().len(), LAYERS);
            assert!(
                manifest.term_index_ref().is_none(),
                "the fixture predates the index"
            );
            for e in manifest.get_all_superfiles() {
                assert!(
                    e.fts_summary[&manifest.field_id("title").expect("title id")]
                        .term_bloom
                        .is_some(),
                    "old entries carry blooms"
                );
            }
        }
        let old_answers = answers(&st);
        assert!(
            old_answers[0].len() == LAYERS * DOCS_PER_LAYER,
            "`shared` hits every row"
        );
        assert!(old_answers[5].is_empty());

        // Cell 2: the current writer appends a layer. An index appears,
        // covering only the new superfile; the list marks it incomplete;
        // the old superfiles keep routing by their blooms.
        commit_layer(&st, LAYERS);
        {
            let reader = st.reader().expect("reader");
            let manifest = reader.manifest();
            assert_eq!(manifest.get_all_superfiles().len(), LAYERS + 1);
            assert!(
                manifest.term_index_ref().is_some(),
                "the commit published an index"
            );
            assert!(
                !manifest.term_index_complete(),
                "an upgraded table's first index is incomplete"
            );
            let rt = tokio::runtime::Runtime::new().expect("runtime");
            let index = rt
                .block_on(manifest.term_index())
                .expect("index loads")
                .expect("indexed");
            let indexed = manifest
                .get_all_superfiles()
                .iter()
                .filter(|e| index.is_indexed(&e.superfile_id))
                .count();
            assert_eq!(indexed, 1, "only the new superfile is indexed");
        }
        let mixed_answers = answers(&st);
        // At a pruning k: an index that does not list every superfile
        // serves no tier, and the rebuilt one answers the same. (The old
        // superfiles record no baked average length, so the merge declines
        // them even then: a bound needs the average a head was keyed at.)
        let probe = |st: &Supertable| {
            crate::runtime_metrics::op_stats::with_op_stats(|| {
                st.reader()
                    .expect("reader")
                    .bm25_hits(
                        "title",
                        "alpha shared",
                        10,
                        Bm25SearchOptions::new().with_mode(BoolMode::And),
                    )
                    .expect("search")
                    .iter()
                    .map(|h| (h.superfile, h.local_doc_id, h.score))
                    .collect::<Vec<_>>()
            })
        };
        let (mixed_top, mixed_stats) = probe(&st);
        assert!(!mixed_top.is_empty());
        assert_eq!(
            mixed_stats.tier_entries, 0,
            "an index that does not cover the table serves no tier"
        );

        // Cell 3: a maintenance rebuild covers everything and flips the flag.
        maintenance_only_optimize(&st);
        {
            let manifest = st.reader().expect("reader").manifest().clone();
            assert!(
                manifest.term_index_complete(),
                "the rebuild lists every live superfile"
            );
        }
        let rebuilt_answers = answers(&st);
        let (rebuilt_top, _) = probe(&st);
        assert_eq!(rebuilt_top, mixed_top, "the same answer at a pruning k");

        // Cell 4: the same rows written entirely by the current writer.
        let (_d, _s, fresh) = fresh_table();
        for layer in 0..=LAYERS {
            commit_layer(&fresh, layer);
        }
        let fresh_answers = answers(&fresh);

        // The old three layers answer identically in every state; the
        // four-layer states answer identically to each other and to the
        // fresh table. Scores compare bitwise: the same rows, the same
        // global statistics, the same arithmetic.
        for (i, (q, _)) in queries.iter().enumerate() {
            assert_eq!(
                mixed_answers[i], rebuilt_answers[i],
                "{q}: mixed vs rebuilt"
            );
            assert_eq!(
                rebuilt_answers[i], fresh_answers[i],
                "{q}: rebuilt vs fresh"
            );
            let old_titles: Vec<&str> = old_answers[i].iter().map(|(t, _)| t.as_str()).collect();
            let surviving = mixed_answers[i]
                .iter()
                .filter(|(t, _)| old_titles.contains(&t.as_str()))
                .count();
            assert_eq!(
                surviving,
                old_titles.len(),
                "{q}: every old hit survives the append"
            );
        }
    }
    /// An entry taken in ahead of any use goes before every used entry, never pushes one out,
    /// and is kept like any other once read.
    #[test]
    fn resident_entries_taken_in_unused_go_first_and_push_nothing_used_out() {
        let h = |n: u8| ContentHash([n; 32]);
        // Three of these fit the budget; four do not.
        let size = RESIDENT_SLICE_BUDGET_BYTES / 4 + 1;
        let block = || Bytes::from(vec![0u8; size]);
        let mut set: Resident<ContentHash, Bytes> =
            Resident::new(RESIDENT_SLICE_BUDGET_BYTES, Bytes::len);
        set.insert(h(1), block());
        set.insert(h(2), block());
        set.insert_unused(h(3), block());
        // A used entry pushes out the unused one, not the older used one.
        set.insert(h(4), block());
        assert!(!set.holds(&h(3)), "the unused entry went first");
        assert!(set.holds(&h(1)) && set.holds(&h(2)) && set.holds(&h(4)));
        // With every slot used, an unused entry is left out rather than pushing one out.
        set.insert_unused(h(5), block());
        assert!(!set.holds(&h(5)), "nothing used was pushed out for it");
        assert!(set.holds(&h(1)) && set.holds(&h(2)) && set.holds(&h(4)));
        // An unused entry pushes out an older unused one.
        assert!(set.remove(&h(4)).is_some());
        set.insert_unused(h(6), block());
        set.insert(h(7), block());
        assert!(set.holds(&h(1)) && set.holds(&h(2)) && set.holds(&h(7)));
        assert!(!set.holds(&h(6)), "the unused entry made room");
        // Read once, an entry taken in unused is kept as used.
        assert!(set.remove(&h(7)).is_some());
        set.insert_unused(h(8), block());
        assert!(set.get(&h(8)).is_some());
        set.insert(h(9), block());
        assert!(set.holds(&h(8)), "read, it is used");
        assert!(!set.holds(&h(1)), "the least recently used entry went");
        assert!(set.total <= RESIDENT_SLICE_BUDGET_BYTES);
    }

    /// Unused entries go oldest first, and one that cannot fit evicts nothing.
    #[test]
    fn resident_unused_entries_go_oldest_first_and_one_too_big_evicts_none() {
        let h = |n: u8| ContentHash([n; 32]);
        // Three of these fit the budget; four do not.
        let size = RESIDENT_SLICE_BUDGET_BYTES / 4 + 1;
        let block = |slots: usize| Bytes::from(vec![0u8; slots * size]);
        //  - used 1, then unused 2, 3 and 4: 4 pushes out 2, the oldest read-ahead.
        let mut set: Resident<ContentHash, Bytes> =
            Resident::new(RESIDENT_SLICE_BUDGET_BYTES, Bytes::len);
        set.insert(h(1), block(1));
        set.insert_unused(h(2), block(1));
        set.insert_unused(h(3), block(1));
        set.insert_unused(h(4), block(1));
        assert!(!set.holds(&h(2)), "the oldest unused entry went");
        assert!(set.holds(&h(1)) && set.holds(&h(3)) && set.holds(&h(4)));
        //  - used 1 and 2, unused 3: an unused entry two slots wide cannot fit even with 3
        //    gone, so it is left out and 3 stays.
        let mut set: Resident<ContentHash, Bytes> =
            Resident::new(RESIDENT_SLICE_BUDGET_BYTES, Bytes::len);
        set.insert(h(1), block(1));
        set.insert(h(2), block(1));
        set.insert_unused(h(3), block(1));
        assert!(
            set.insert_unused(h(4), block(2)).is_empty(),
            "nothing evicted"
        );
        assert!(!set.holds(&h(4)), "too big to fit");
        assert!(set.holds(&h(3)), "the unused entry stays");
    }

    /// The resident set evicts least recently used against its budget —
    /// bytes for slices, a count for runs — and a read refreshes recency,
    /// so a burst that cycles through more than fits keeps what it keeps
    /// touching. Re-inserting a resident key is a no-op.
    #[test]
    fn resident_sets_evict_least_recently_used_within_budget() {
        let h = |n: u8| ContentHash([n; 32]);
        // Two of these fit the byte budget; three do not.
        let big = RESIDENT_SLICE_BUDGET_BYTES / 3 + 1;
        let mut slices: Resident<ContentHash, Bytes> =
            Resident::new(RESIDENT_SLICE_BUDGET_BYTES, Bytes::len);
        slices.insert(h(1), Bytes::from(vec![0u8; big]));
        slices.insert(h(2), Bytes::from(vec![0u8; big]));
        assert!(
            slices.get(&h(1)).is_some(),
            "touch 1: it is now most recent"
        );
        slices.insert(h(3), Bytes::from(vec![0u8; big]));
        assert!(
            slices.get(&h(2)).is_none(),
            "2 was least recently used and went first"
        );
        assert!(slices.get(&h(1)).is_some(), "1 was refreshed and survives");
        assert!(slices.get(&h(3)).is_some());
        assert!(slices.total <= RESIDENT_SLICE_BUDGET_BYTES);
        slices.insert(h(3), Bytes::from(vec![0u8; big]));
        assert_eq!(
            slices.total,
            2 * big,
            "re-inserting a resident slice is a no-op"
        );

        // Counted: the map never exceeds the bound, the oldest untouched
        // key goes first, and a fresh key is always admitted.
        let bound = 4;
        let mut runs: Resident<Vec<u8>, Arc<Vec<Posting>>> = Resident::new(bound, |_| 1);
        for n in 0..bound {
            runs.insert(vec![n as u8], Arc::new(Vec::new()));
        }
        assert!(runs.get(&vec![0u8]).is_some(), "touch 0");
        runs.insert(vec![bound as u8], Arc::new(Vec::new()));
        assert_eq!(runs.map.len(), bound, "the bound holds");
        assert!(
            runs.get(&vec![1u8]).is_none(),
            "1 was the least recently used"
        );
        assert!(runs.get(&vec![0u8]).is_some(), "0 was refreshed");
        assert!(
            runs.get(&vec![bound as u8]).is_some(),
            "the newest key is resident"
        );
        runs.insert(
            vec![0u8],
            Arc::new(vec![Posting {
                superfile: 0,
                df: 1,
                bound: 1.0,
                tail: 1.0,
                location: Location::None,
            }]),
        );
        assert!(
            runs.get(&vec![0u8]).expect("resident").is_empty(),
            "re-inserting a resident key keeps the first value"
        );
    }
    /// A term's decoded run is served from the resident set on later asks:
    /// the same allocation comes back, so the several consultations a
    /// ranked query makes cost one slice open, not four.
    #[test]
    fn repeated_postings_lookups_share_one_decoded_run() {
        let (_dir, storage, st) = fresh_table();
        commit_layer(&st, 0);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let ask = |term: &str| {
            rt.block_on(index.runs_many(title_id(), &[term]))
                .expect("runs")
                .remove(0)
        };
        let (a, b) = (ask("shared"), ask("shared"));
        assert!(Arc::ptr_eq(&a, &b), "the second ask is the resident run");
        let absent = ask("absent");
        assert!(absent.is_empty());
        let again = ask("absent");
        assert!(
            Arc::ptr_eq(&absent, &again),
            "an absent term is remembered too"
        );
    }

    /// How long the slow store holds each read open, so reads issued
    /// together are seen overlapping.
    const SLOW_GET_DELAY: Duration = Duration::from_millis(20);
    /// Terms in the batched-lookup test, enough to span many small slices.
    const BATCH_TERMS: usize = 400;
    /// Slice target for the batched-lookup test: small, so the terms cut
    /// into many slices.
    const BATCH_SLICE_TARGET_BYTES: usize = 300;
    /// Random-key slice test: keys per build, and the slice target they cut
    /// against.
    const RANDOM_KEYS: usize = 20_000;
    const RANDOM_SLICE_TARGET_BYTES: usize = 64 * 1024;
    /// How far from the target a finished random-key slice may land: one
    /// term is under a hundred bytes, so this is generous, yet far below
    /// the 2x overshoot of an estimated cut.
    const RANDOM_SLICE_TOLERANCE_BYTES: usize = 4 * 1024;
    /// Hex digits in a random key — a 32-byte digest, the shape of a
    /// content-hash record key.
    const RANDOM_KEY_HEX_DIGITS: usize = 64;

    /// Where slices sit in storage, for faults aimed at slice reads only.
    const SLICE_URI_FRAGMENT: &str = "term-index/slice-";

    /// No checked slice counts as small, so tests read small slices by range.
    const NO_SMALL_SLICES: u64 = 0;

    /// Entries per level of the head-read test's head: levels growing eightfold, as a build cuts them.
    const HEAD_TEST_LEVELS: [u32; 3] = [64, 512, 4096];
    /// Entries in a head level over [`HEAD_LEVELS_READ_BYTES`] encoded.
    const HEAD_TEST_LARGE_LEVEL: u32 = 200_000;

    /// Reads a ranged lookup makes of a slice with nothing of it resident:
    /// header and block index, blocks, runs.
    const COLD_RANGED_READS: usize = 3;

    /// A lookup budget far smaller than what a test index's lookup would read
    /// at once.
    const SMALL_BUDGET_BYTES: u32 = 4 * SliceHeader::MAX_LEN as u32;

    /// Reads of a slice written before run starts whose block index is
    /// resident: its blocks, then the runs they name.
    const OLD_LAYOUT_WARM_READS: usize = 2;

    /// Reads of a slice whose block index is resident: its blocks, and with
    /// them the runs they hold.
    const WARM_RANGED_READS: usize = 2;

    /// A disk cache every test index fits in.
    const DISK_CACHE_BYTES: u64 = 1 << 30;

    /// A disk cache no slice fits in.
    const TINY_DISK_CACHE_BYTES: u64 = 1;

    /// Where an object's format version sits: after its magic.
    const VERSION_BYTES: Range<usize> = 8..12;

    /// How often, and how many times, a test checks that background
    /// promotions are done.
    const PROMOTION_WAIT_POLL: Duration = Duration::from_millis(5);
    const PROMOTION_WAIT_POLLS: usize = 1000;

    /// Longer than any lookup of a test index takes; one that runs past it
    /// has deadlocked.
    const BUDGET_DEADLOCK_TIMEOUT: Duration = Duration::from_secs(20);

    /// An index over `root` read through `storage` that reads even small
    /// checked slices by range and promotes nothing.
    fn ranged_index(root: &Root, storage: Arc<dyn StorageProvider>) -> TermIndex {
        TermIndex::new(root.clone(), String::new(), storage, None)
            .with_small_slice_bytes(NO_SMALL_SLICES)
            .with_promote(Promote::Never)
    }

    /// Each lookup's runs, whole: postings, tier refs, level heads, tier
    /// object and base, so a ranged read that decoded any of them wrong
    /// differs from a whole one.
    fn found(runs: &[Arc<Vec<SliceRun>>]) -> Vec<Vec<SliceRun>> {
        runs.iter().map(|r| r.as_ref().clone()).collect()
    }

    /// How long [`WatchedReads`] holds each slice read open, so reads issued
    /// together overlap.
    const WATCHED_READ_HOLD: Duration = Duration::from_millis(1);

    /// A lookup budget that fits a few of a test index's slice reads.
    const FEW_READS_BUDGET_BYTES: u32 = 4 * BATCH_SLICE_TARGET_BYTES as u32;
    /// Terms in one slice: enough that its first, middle and last terms'
    /// blocks and runs are too far apart to share a read.
    const SEPARATED_TERMS: usize = 90_000;
    /// The small-slice size the default lookup is meant to use, written out so
    /// a test pins [`SMALL_SLICE_BYTES`] to it.
    const PINNED_SMALL_SLICE_BYTES: u64 = 256 * 1024;
    /// Terms in one slice just under [`PINNED_SMALL_SLICE_BYTES`].
    const UNDER_SMALL_SLICE_TERMS: usize = 8_000;
    /// Terms in one slice just over [`PINNED_SMALL_SLICE_BYTES`].
    const OVER_SMALL_SLICE_TERMS: usize = 9_000;

    /// A provider that records, for slice reads: the most in flight at once,
    /// the most bytes they ask for together, and the most bytes that ranged
    /// reads already returned still hold when another starts, on top of those
    /// in flight. With `spoil` it flips, and counts, the first byte of every
    /// ranged slice read past the header, so a checked slice's pieces fail
    /// their checks while whole reads stay sound.
    #[derive(Debug)]
    struct WatchedReads {
        inner: Arc<dyn StorageProvider>,
        spoil: bool,
        spoiled: AtomicUsize,
        requests: AtomicUsize,
        most_requests: AtomicUsize,
        bytes: AtomicU64,
        most_bytes: AtomicU64,
        /// Bytes of ranged reads returned and not yet dropped.
        live: Arc<AtomicU64>,
        most_held: AtomicU64,
        /// The largest block or run read: any read not from the slice's start.
        most_len_past_head: AtomicU64,
        /// The most bytes held or in flight when a block or run read starts.
        most_held_past_head: AtomicU64,
        /// Block and run reads made.
        reads_past_head: AtomicUsize,
        /// Slice reads made, of any part.
        total_reads: AtomicUsize,
        /// Bytes asked for by every slice read, of any part.
        total_bytes: AtomicU64,
        /// Set to return the next block or run read one byte short, as a cloud
        /// store returns a range of a truncated object.
        cut_next: AtomicBool,
    }

    /// The bytes of one ranged read, counted in [`WatchedReads::live`] until
    /// dropped.
    struct LiveBytes {
        bytes: Bytes,
        live: Arc<AtomicU64>,
    }

    impl AsRef<[u8]> for LiveBytes {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }

    impl Drop for LiveBytes {
        fn drop(&mut self) {
            self.live
                .fetch_sub(self.bytes.len() as u64, Ordering::SeqCst);
        }
    }

    impl WatchedReads {
        fn wrap(inner: Arc<dyn StorageProvider>, spoil: bool) -> Arc<Self> {
            Arc::new(Self {
                inner,
                spoil,
                spoiled: AtomicUsize::new(0),
                requests: AtomicUsize::new(0),
                most_requests: AtomicUsize::new(0),
                bytes: AtomicU64::new(0),
                most_bytes: AtomicU64::new(0),
                live: Arc::new(AtomicU64::new(0)),
                most_held: AtomicU64::new(0),
                most_len_past_head: AtomicU64::new(0),
                most_held_past_head: AtomicU64::new(0),
                reads_past_head: AtomicUsize::new(0),
                total_reads: AtomicUsize::new(0),
                total_bytes: AtomicU64::new(0),
                cut_next: AtomicBool::new(false),
            })
        }

        /// `read` of `len` bytes from `start`, counted as one request in
        /// flight while it runs.
        async fn watch<T>(&self, start: u64, len: u64, read: impl Future<Output = T>) -> T {
            self.total_reads.fetch_add(1, Ordering::SeqCst);
            self.total_bytes.fetch_add(len, Ordering::SeqCst);
            let requests = self.requests.fetch_add(1, Ordering::SeqCst) + 1;
            self.most_requests.fetch_max(requests, Ordering::SeqCst);
            let bytes = self.bytes.fetch_add(len, Ordering::SeqCst) + len;
            self.most_bytes.fetch_max(bytes, Ordering::SeqCst);
            let held = bytes + self.live.load(Ordering::SeqCst);
            self.most_held.fetch_max(held, Ordering::SeqCst);
            if start > 0 {
                self.reads_past_head.fetch_add(1, Ordering::SeqCst);
                self.most_len_past_head.fetch_max(len, Ordering::SeqCst);
                self.most_held_past_head.fetch_max(held, Ordering::SeqCst);
            }
            sleep(WATCHED_READ_HOLD).await;
            let out = read.await;
            self.requests.fetch_sub(1, Ordering::SeqCst);
            self.bytes.fetch_sub(len, Ordering::SeqCst);
            out
        }
    }

    /// Slice reads `watched` has made, of any part.
    fn slice_reads(watched: &WatchedReads) -> usize {
        watched.total_reads.load(Ordering::SeqCst)
    }

    #[async_trait]
    impl StorageProvider for WatchedReads {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.inner.head(uri).await
        }
        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            if !uri.contains(SLICE_URI_FRAGMENT) {
                return self.inner.get(uri).await;
            }
            let len = self.inner.head(uri).await?.size;
            self.watch(0, len, self.inner.get(uri)).await
        }
        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
            if !uri.contains(SLICE_URI_FRAGMENT) {
                return self.inner.get_range(uri, range).await;
            }
            let start = range.start;
            let len = range.end - range.start;
            let mut bytes = self
                .watch(start, len, self.inner.get_range(uri, range))
                .await?;
            if start != 0 && !bytes.is_empty() && self.cut_next.swap(false, Ordering::SeqCst) {
                bytes.truncate(bytes.len() - 1);
            }
            if self.spoil && start != 0 && !bytes.is_empty() {
                self.spoiled.fetch_add(1, Ordering::SeqCst);
                let mut spoiled = bytes.to_vec();
                spoiled[0] ^= 1;
                bytes = Bytes::from(spoiled);
            }
            self.live.fetch_add(bytes.len() as u64, Ordering::SeqCst);
            Ok(Bytes::from_owner(LiveBytes {
                bytes,
                live: Arc::clone(&self.live),
            }))
        }
        async fn put_atomic(
            &self,
            uri: &str,
            bytes: Bytes,
        ) -> Result<Option<String>, StorageError> {
            self.inner.put_atomic(uri, bytes).await
        }
        async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
            self.inner.put_overwrite(uri, bytes).await
        }
        async fn put_if_match(
            &self,
            uri: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<Option<String>, StorageError> {
            self.inner.put_if_match(uri, bytes, expected_etag).await
        }
        async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
            self.inner.put_multipart(uri).await
        }
        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.inner.delete(uri).await
        }
    }

    /// A two-layer index of checked slices over local storage, and its terms.
    /// The base layer holds every term; the delta every third term again.
    async fn two_layer_checked_index() -> (Arc<dyn StorageProvider>, Root, Vec<String>, TempDir) {
        let dir = TempDir::new().expect("tempdir");
        let terms: Vec<String> = (0..BATCH_TERMS).map(|i| format!("k{i:04}")).collect();
        let base: Vec<(&str, &str, u64)> = terms.iter().map(|t| ("body", t.as_str(), 2)).collect();
        let delta: Vec<(&str, &str, u64)> = terms
            .iter()
            .step_by(3)
            .map(|t| ("body", t.as_str(), 5))
            .collect();
        let policy = BuildPolicy {
            slice_target_bytes: BATCH_SLICE_TARGET_BYTES,
            ..BuildPolicy::default()
        };
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let built = build(&[contribution(&dir, 1, &base)], &policy).expect("build");
        let prior = built.root.clone();
        write_built(&local, built).await.expect("write base");
        let reference = append_delta(
            &local,
            Some(prior),
            &[contribution(&dir, 2, &delta)],
            &policy,
            None,
        )
        .await
        .expect("append delta");
        let root = load_root(local.as_ref(), &reference).await.expect("load");
        (local, root, terms, store_dir)
    }

    /// Syllables the fuzzy-expansion test builds its terms from: shared
    /// starts, so a block's keys share prefixes as real words' do.
    const FUZZY_SYLLABLES: [&str; 12] = [
        "con", "nec", "tion", "ser", "vice", "or", "der", "fail", "ed", "pay", "ment", "s",
    ];
    /// Terms the fuzzy-expansion test builds, before duplicates drop.
    const FUZZY_TERMS: usize = 6_000;
    /// Slice target for the fuzzy-expansion test: several slices, each of
    /// many blocks.
    const FUZZY_SLICE_TARGET_BYTES: usize = 32 * 1024;
    /// Most of the slices' bytes a ranged fuzzy walk of a target sharing
    /// little with most terms may read: a small share of them.
    const FUZZY_RANGED_MAX_SHARE: f64 = 0.25;

    /// A two-layer index for the fuzzy-expansion test: every term under
    /// `body` in superfile 1, every third also in superfile 2, and each also
    /// under `title`, so a walk must keep to its column. Returns the
    /// `body` terms.
    async fn fuzzy_index() -> (Arc<dyn StorageProvider>, Root, Vec<String>, TempDir) {
        let dir = TempDir::new().expect("tempdir");
        let mut terms: Vec<String> = (0..FUZZY_TERMS)
            .map(|mut i| {
                let mut term = String::new();
                for _ in 0..1 + i % 4 {
                    term.push_str(FUZZY_SYLLABLES[i % FUZZY_SYLLABLES.len()]);
                    i /= FUZZY_SYLLABLES.len();
                    i += 7;
                }
                term
            })
            .chain(["connection", "connections", "conection", "collection"].map(String::from))
            .collect();
        terms.sort();
        terms.dedup();
        let entries = |step: usize, df: u64| -> Vec<(&str, &str, u64)> {
            terms
                .iter()
                .step_by(step)
                .flat_map(|t| [("body", t.as_str(), df), ("title", t.as_str(), df)])
                .collect()
        };
        let policy = BuildPolicy {
            slice_target_bytes: FUZZY_SLICE_TARGET_BYTES,
            ..BuildPolicy::default()
        };
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let built = build(&[contribution(&dir, 1, &entries(1, 2))], &policy).expect("build");
        let prior = built.root.clone();
        write_built(&local, built).await.expect("write base");
        let reference = append_delta(
            &local,
            Some(prior),
            &[contribution(&dir, 2, &entries(3, 5))],
            &policy,
            None,
        )
        .await
        .expect("append delta");
        let root = load_root(local.as_ref(), &reference).await.expect("load");
        (local, root, terms, store_dir)
    }

    #[tokio::test]
    async fn a_fuzzy_walk_reads_only_the_blocks_a_match_may_lie_in() {
        // Fuzzy terms of 0 to 2 edits, for targets present, near and absent,
        // expanded over a two-layer index of checked slices by range, and read
        // whole, with every superfile live and with superfile 2 alone:
        //  - by range and read whole, each finds exactly the terms within the
        //    edits that a live superfile holds, with their edits, by brute
        //    force over every term;
        //  - by range, a target sharing little with most terms reads a small
        //    share of the slices' bytes.
        // This test pins that skipping blocks never drops a match.
        let (local, root, terms, _store) = fuzzy_index().await;
        let every: HashSet<Uuid> = root.superfiles.iter().copied().collect();
        let second: HashSet<Uuid> = [Uuid::from_u128(2)].into();
        let second_terms: HashSet<&str> = terms.iter().step_by(3).map(String::as_str).collect();
        let slice_bytes: u64 = root
            .layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .map(|slice| slice.len)
            .sum();
        for (target, edits) in [
            ("connection", 2),
            ("connection", 1),
            ("conection", 2),
            ("servicer", 1),
            ("paymentss", 2),
            ("xyzzy", 2),
            ("ordered", 0),
            ("", 1),
        ] {
            let fuzzy = FuzzyTerm::new(target, edits);
            for (live, held) in [(&every, None), (&second, Some(&second_terms))] {
                let mut expected: Vec<(String, u32)> = terms
                    .iter()
                    .filter(|t| held.is_none_or(|h| h.contains(t.as_str())))
                    .filter_map(|t| Some((t.clone(), fuzzy.edits(t)?)))
                    .collect();
                expected.sort();
                let watched = WatchedReads::wrap(Arc::clone(&local), false);
                let ranged = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>);
                let mut got = ranged
                    .similar_terms(fid("body"), &fuzzy, live)
                    .await
                    .expect("ranged");
                got.sort();
                got.dedup();
                assert_eq!(got, expected, "by range: {target}~{edits}");
                if target == "xyzzy" {
                    let read = watched.total_bytes.load(Ordering::SeqCst);
                    assert!(
                        (read as f64) < slice_bytes as f64 * FUZZY_RANGED_MAX_SHARE,
                        "read {read} of {slice_bytes} bytes"
                    );
                }
                let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
                    .with_small_slice_bytes(u64::MAX)
                    .with_promote(Promote::Never);
                let mut got = whole
                    .similar_terms(fid("body"), &fuzzy, live)
                    .await
                    .expect("whole");
                got.sort();
                got.dedup();
                assert_eq!(got, expected, "read whole: {target}~{edits}");
            }
        }
    }

    #[tokio::test]
    async fn a_prefix_walk_reads_only_the_blocks_its_prefix_lies_in() {
        // Prefixes present, absent, one character long and empty, expanded over a two-layer index
        // of checked slices by range and read whole, with every superfile live and with superfile
        // 2 alone:
        //  - by range and read whole, each finds exactly the terms with the prefix that a live
        //    superfile holds, by brute force over every term;
        //  - by range, a long prefix reads a small share of the slices' bytes.
        // This test pins that reading a prefix's blocks never drops a term.
        let (local, root, terms, _store) = fuzzy_index().await;
        let every: HashSet<Uuid> = root.superfiles.iter().copied().collect();
        let second: HashSet<Uuid> = [Uuid::from_u128(2)].into();
        let second_terms: HashSet<&str> = terms.iter().step_by(3).map(String::as_str).collect();
        let slice_bytes: u64 = root
            .layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .map(|slice| slice.len)
            .sum();
        for prefix in ["conn", "connection", "pay", "xyzzy", "c", ""] {
            for (live, held) in [(&every, None), (&second, Some(&second_terms))] {
                let expected: BTreeSet<Vec<u8>> = terms
                    .iter()
                    .filter(|t| held.is_none_or(|h| h.contains(t.as_str())))
                    .filter(|t| t.starts_with(prefix))
                    .map(|t| t.as_bytes().to_vec())
                    .collect();
                let watched = WatchedReads::wrap(Arc::clone(&local), false);
                let ranged = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>);
                let got = ranged
                    .prefix_terms(fid("body"), prefix, live)
                    .await
                    .expect("ranged");
                assert_eq!(got, expected, "by range: {prefix}");
                if prefix == "connection" {
                    let read = watched.total_bytes.load(Ordering::SeqCst);
                    assert!(
                        (read as f64) < slice_bytes as f64 * FUZZY_RANGED_MAX_SHARE,
                        "read {read} of {slice_bytes} bytes"
                    );
                }
                let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
                    .with_small_slice_bytes(u64::MAX)
                    .with_promote(Promote::Never);
                let got = whole
                    .prefix_terms(fid("body"), prefix, live)
                    .await
                    .expect("whole");
                assert_eq!(got, expected, "read whole: {prefix}");
            }
        }
    }

    #[tokio::test]
    async fn a_prefix_walked_again_reads_nothing_until_the_query_data_goes() {
        // A two-layer index of checked slices read by range, walked for `conn` three times: twice
        // in a row, then once after the index forgets its query data.
        //  - the second walk reads nothing and finds the first's terms, and a lookup of a term
        //    under the prefix and of one the index lacks reads nothing and equals a whole read's;
        //  - the walks leave query data, which forgetting drops, and the third walk reads again.
        // This test pins the prefix walks kept within a query and dropped after it.
        let (local, root, _terms, _store) = fuzzy_index().await;
        let every: HashSet<Uuid> = root.superfiles.iter().copied().collect();
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let index = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>);
        let first = index
            .prefix_terms(fid("body"), "conn", &every)
            .await
            .expect("first");
        assert!(!first.is_empty(), "the fixture has terms under the prefix");
        let read = watched.total_bytes.load(Ordering::SeqCst);
        assert!(read > 0);
        let again = index
            .prefix_terms(fid("body"), "conn", &every)
            .await
            .expect("again");
        assert_eq!(again, first);
        assert_eq!(
            watched.total_bytes.load(Ordering::SeqCst),
            read,
            "read nothing again"
        );
        // A lookup of terms under the prefix, one held and one not, is answered from the walks.
        let held_term =
            String::from_utf8(first.iter().next().expect("a term").clone()).expect("utf8");
        let asked = [held_term.as_str(), "connzzzz"];
        let looked = index.runs_many(fid("body"), &asked).await.expect("lookup");
        assert_eq!(
            watched.total_bytes.load(Ordering::SeqCst),
            read,
            "the lookup read nothing"
        );
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .with_promote(Promote::Never);
        let expected = whole.runs_many(fid("body"), &asked).await.expect("whole");
        assert_eq!(found(&looked), found(&expected));
        assert!(!looked[0].is_empty() && looked[1].is_empty());
        let held = |index: &TermIndex| index.tier_chunks.lock().expect("lock").query_data_bytes().2;
        assert!(held(&index) > 0, "the walks are query data");
        index.tier_chunks.lock().expect("lock").forget_query_data();
        assert_eq!(held(&index), 0);
        let third = index
            .prefix_terms(fid("body"), "conn", &every)
            .await
            .expect("third");
        assert_eq!(third, first);
        assert!(
            watched.total_bytes.load(Ordering::SeqCst) > read,
            "read again"
        );
    }

    #[tokio::test]
    async fn a_lookup_reads_checked_slices_by_range_and_falls_back_to_whole_slices() {
        // A two-layer index of checked slices, looked up with whole-slice reads
        // failing, then with ranged reads failing.
        //  - with whole reads failing, every term is answered by range, as a
        //    default index answers it;
        //  - with ranged reads failing, every term is answered the same from
        //    whole slices.
        // This test pins the ranged read and its fallback to the whole slice.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let mut asked: Vec<&str> = terms.iter().map(String::as_str).collect();
        asked.push("absent");
        let expected = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .runs_many(fid("body"), &asked)
            .await
            .expect("expected");
        for failing in [FaultOp::Get, FaultOp::GetRange] {
            let faults = FaultStorage::wrap(Arc::clone(&local));
            faults.fail(failing, SLICE_URI_FRAGMENT, usize::MAX);
            let runs = ranged_index(&root, Arc::clone(&faults) as Arc<dyn StorageProvider>)
                .runs_many(fid("body"), &asked)
                .await
                .unwrap_or_else(|e| panic!("{failing:?} failing: {e}"));
            assert_eq!(found(&runs), found(&expected), "{failing:?} failing");
        }
    }

    #[tokio::test]
    async fn block_indexes_stay_resident_for_the_next_roots_index() {
        // Two indexes over one root sharing one tier chunk cache, as the
        // indexes of successive roots do, each looking up a term in both layers.
        //  - the first reads each slice's header and block index, block and run;
        //  - the second reads only the block and the run.
        // This test pins block indexes kept across commits, like tier chunks
        // and head levels.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let lookup = || async {
            ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>)
                .with_tier_chunk_cache(Arc::clone(&cache))
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup")
        };
        let first = lookup().await;
        let first_reads = slow.reads_of(SLICE_URI_FRAGMENT);
        let second = lookup().await;
        let second_reads = slow.reads_of(SLICE_URI_FRAGMENT) - first_reads;
        assert_eq!(found(&second), found(&first));
        assert_eq!(root.layers.len(), 2);
        assert_eq!(first_reads, COLD_RANGED_READS * root.layers.len());
        assert_eq!(second_reads, WARM_RANGED_READS * root.layers.len());
    }

    /// A head object of levels holding `sizes` entries each, back to back, put
    /// in `storage`, and the levels' places in it.
    async fn head_object(
        storage: &Arc<dyn StorageProvider>,
        object: &ContentHash,
        sizes: &[u32],
    ) -> (Vec<LevelRef>, Vec<Vec<u8>>) {
        let mut bytes = Vec::new();
        let mut levels = Vec::new();
        let mut segments = Vec::new();
        let mut doc = 0u32;
        for &n in sizes {
            let entries: Vec<KeyedEntry> = (0..n)
                .map(|i| {
                    doc += 1;
                    KeyedEntry {
                        entry: TierEntry {
                            superfile: 0,
                            doc_id: doc,
                            tf: 1,
                            len: 1,
                        },
                        key: 1.0 / (doc + i) as f32,
                    }
                })
                .collect();
            let segment = encode_segment(&entries);
            levels.push(LevelRef {
                offset: bytes.len() as u64,
                len: segment.len() as u64,
                n_entries: n,
            });
            bytes.extend_from_slice(&segment);
            segments.push(segment);
        }
        storage
            .put_atomic(&tier_uri(object), Bytes::from(bytes))
            .await
            .expect("put head object");
        (levels, segments)
    }

    /// Whether each of `levels` is held as used, rather than as read ahead of any use.
    fn levels_used(index: &TermIndex, object: &ContentHash, levels: &[LevelRef]) -> Vec<bool> {
        let chunks = index.tier_chunks.lock().expect("tier chunk cache lock");
        levels
            .iter()
            .map(|level| {
                let (_, tick) = &chunks.head_levels.map[&(*object, level.offset)];
                *tick > RESIDENT_FIRST_USE_TICK
            })
            .collect()
    }

    fn decoded(segment: &[u8]) -> Vec<LevelBlock> {
        let mut blocks = Vec::new();
        decode_segment(segment, &mut blocks).expect("decode");
        blocks
    }

    #[tokio::test]
    async fn a_head_level_read_brings_the_levels_after_it() {
        // A head of three levels growing eightfold, all within the read size.
        //  - reading the first level reads the object once, all three levels;
        //  - the next two are then answered from memory, with nothing fetched;
        //  - each level decodes as its own segment does.
        // This test pins one round trip for the levels a deepening query reads.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let object = ContentHash([7; 32]);
        let (levels, segments) = head_object(&local, &object, &HEAD_TEST_LEVELS).await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let index = ranged_index(
            &Root::default(),
            Arc::clone(&slow) as Arc<dyn StorageProvider>,
        );
        let (first, fetched) = index.head_level(&object, &levels).await.expect("level 0");
        assert_eq!(*first, decoded(&segments[0]));
        assert_eq!(fetched, levels.iter().map(|l| l.len).sum::<u64>());
        assert_eq!(slow.reads_of("tier-"), 1);
        // The level asked for is kept as used, those read ahead as unused, first to go.
        assert_eq!(levels_used(&index, &object, &levels), [true, false, false]);
        for at in 1..levels.len() {
            let (blocks, fetched) = index
                .head_level(&object, &levels[at..])
                .await
                .expect("deeper level");
            assert_eq!(*blocks, decoded(&segments[at]), "level {at}");
            assert_eq!(fetched, 0, "level {at} from memory");
        }
        assert_eq!(slow.reads_of("tier-"), 1, "no read after the first");
    }

    #[tokio::test]
    async fn a_head_level_read_stops_at_a_level_read_ahead_and_leaves_it_unused() {
        // A head of three levels, the first read, so the two after it are held as read ahead;
        // then the first level dropped from memory.
        //  - reading the first level again reads it alone, stopping at the second, held;
        //  - the levels read ahead are still held as unused: finding one held is not a use.
        // This test pins that the read-ahead's check for a held level does not count as a use.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let object = ContentHash([9; 32]);
        let (levels, segments) = head_object(&local, &object, &HEAD_TEST_LEVELS).await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let index = ranged_index(
            &Root::default(),
            Arc::clone(&slow) as Arc<dyn StorageProvider>,
        );
        index.head_level(&object, &levels).await.expect("level 0");
        assert!(
            index
                .tier_chunks
                .lock()
                .expect("tier chunk cache lock")
                .head_levels
                .remove(&(object, levels[0].offset))
                .is_some()
        );
        let (first, fetched) = index.head_level(&object, &levels).await.expect("level 0");
        assert_eq!(*first, decoded(&segments[0]));
        assert_eq!(fetched, levels[0].len, "the first level alone");
        assert_eq!(slow.reads_of("tier-"), 2);
        assert_eq!(levels_used(&index, &object, &levels), [true, false, false]);
    }

    #[tokio::test]
    async fn a_head_level_read_ahead_that_fails_its_check_fails_only_when_reached() {
        // A head of three levels whose second fails its crc32c.
        //  - reading the first level answers it;
        //  - the second, read when a query reaches it, fails;
        //  - the third, read when reached, answers.
        // This test pins that a bad level read ahead fails no query that stops
        // above it.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let object = ContentHash([8; 32]);
        let (levels, segments) = head_object(&local, &object, &HEAD_TEST_LEVELS).await;
        let (mut bytes, _) = local.get(&tier_uri(&object)).await.expect("object");
        let mut spoiled = bytes.to_vec();
        spoiled[(levels[1].offset + levels[1].len - 1) as usize] ^= 1;
        bytes = Bytes::from(spoiled);
        local
            .put_overwrite(&tier_uri(&object), bytes)
            .await
            .expect("spoil level 1");
        let index = ranged_index(&Root::default(), Arc::clone(&local));
        let (first, _) = index.head_level(&object, &levels).await.expect("level 0");
        assert_eq!(*first, decoded(&segments[0]));
        assert!(index.head_level(&object, &levels[1..]).await.is_err());
        let (third, _) = index
            .head_level(&object, &levels[2..])
            .await
            .expect("level 2");
        assert_eq!(*third, decoded(&segments[2]));
    }

    #[tokio::test]
    async fn a_head_object_cut_short_in_a_level_read_ahead_answers_the_level_asked_for() {
        // A head of three levels whose object ends halfway through the second.
        //  - reading the first level answers it;
        //  - the second, read when a query reaches it, fails as cut short.
        // This test pins that a short read fails only the levels it cut.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let object = ContentHash([6; 32]);
        let (levels, segments) = head_object(&local, &object, &HEAD_TEST_LEVELS).await;
        let (bytes, _) = local.get(&tier_uri(&object)).await.expect("object");
        let cut = (levels[1].offset + levels[1].len / 2) as usize;
        local
            .put_overwrite(&tier_uri(&object), bytes.slice(..cut))
            .await
            .expect("cut the object short");
        let index = ranged_index(&Root::default(), Arc::clone(&local));
        let (first, _) = index.head_level(&object, &levels).await.expect("level 0");
        assert_eq!(*first, decoded(&segments[0]));
        assert!(index.head_level(&object, &levels[1..]).await.is_err());
    }

    #[tokio::test]
    async fn a_head_level_past_the_read_size_is_read_when_reached() {
        // A head whose second level alone is over the read size.
        //  - reading the first level reads it alone;
        //  - the second is read when a query reaches it.
        // This test pins the cap on what a head read takes ahead.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let object = ContentHash([9; 32]);
        let (levels, _) = head_object(&local, &object, &[64, HEAD_TEST_LARGE_LEVEL]).await;
        assert!(
            levels[1].len > HEAD_LEVELS_READ_BYTES,
            "the second level is over the cap"
        );
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let index = ranged_index(
            &Root::default(),
            Arc::clone(&slow) as Arc<dyn StorageProvider>,
        );
        let (_, fetched) = index.head_level(&object, &levels).await.expect("level 0");
        assert_eq!(fetched, levels[0].len);
        let (_, fetched) = index
            .head_level(&object, &levels[1..])
            .await
            .expect("level 1");
        assert_eq!(fetched, levels[1].len);
        assert_eq!(slow.reads_of("tier-"), 2);
    }

    /// `root`'s slices rewritten in `storage` as the layout before run starts
    /// wrote them, and the root naming them.
    async fn without_run_starts(storage: &Arc<dyn StorageProvider>, root: &Root) -> Root {
        let mut old = root.clone();
        for slice in old
            .layers
            .iter_mut()
            .flat_map(|layer| layer.slices.iter_mut())
        {
            let (bytes, _) = storage
                .get(&slice_uri(&slice.content_hash))
                .await
                .expect("read slice");
            let (bytes, index_end) = slice_without_run_starts(&bytes);
            slice.content_hash = ContentHash::of(&bytes);
            slice.len = bytes.len() as u64;
            slice.index_end = index_end;
            storage
                .put_atomic(&slice_uri(&slice.content_hash), Bytes::from(bytes))
                .await
                .expect("write slice");
        }
        old
    }

    #[tokio::test]
    async fn slices_written_before_run_starts_answer_as_the_current_layout_does() {
        // The two-layer index rewritten as the layout before run starts wrote
        // it, looked up for every term:
        //  - by range with nothing read ahead, after a preload, and read whole,
        //    each answers as the current layout does;
        //  - by range it reads each slice's index, then its block, then its run,
        //    as that layout always did; after a preload, the block and then the
        //    run, never the two at once.
        // This test pins that the current reader reads slices older builds
        // wrote.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let asked: Vec<&str> = terms.iter().map(String::as_str).collect();
        let expected = found(
            &ranged_index(&root, Arc::clone(&local))
                .runs_many(fid("body"), &asked)
                .await
                .expect("current layout"),
        );
        let old = without_run_starts(&local, &root).await;
        let one = [terms[0].as_str()];

        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let ranged = ranged_index(&old, Arc::clone(&watched) as Arc<dyn StorageProvider>);
        let runs = ranged.runs_many(fid("body"), &one).await.expect("ranged");
        assert_eq!(slice_reads(&watched), COLD_RANGED_READS * old.layers.len());
        assert_eq!(found(&runs), expected[..1]);
        let all = ranged
            .runs_many(fid("body"), &asked)
            .await
            .expect("ranged, every term");
        assert_eq!(found(&all), expected, "by range");

        // Read ahead through one index, then looked up through another sharing
        // its cache, so the watched reads are the lookup's alone.
        let cache = new_tier_chunk_cache();
        ranged_index(&old, Arc::clone(&local))
            .with_tier_chunk_cache(Arc::clone(&cache))
            .preload_block_indexes()
            .await;
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let runs = ranged_index(&old, Arc::clone(&watched) as Arc<dyn StorageProvider>)
            .with_tier_chunk_cache(cache)
            .runs_many(fid("body"), &one)
            .await
            .expect("preloaded");
        assert_eq!(found(&runs), expected[..1]);
        assert_eq!(
            slice_reads(&watched),
            OLD_LAYOUT_WARM_READS * old.layers.len()
        );
        assert_eq!(
            watched.most_requests.load(Ordering::SeqCst),
            old.layers.len(),
            "each slice's block, then its run"
        );

        let whole = TermIndex::new(old, String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .with_promote(Promote::Never);
        let all = whole.runs_many(fid("body"), &asked).await.expect("whole");
        assert_eq!(found(&all), expected, "read whole");
    }

    #[tokio::test]
    async fn a_preloaded_index_leaves_a_lookup_one_read_per_slice() {
        // Block indexes read ahead, as an open reads them, then a lookup of a term in both
        // layers, every read watched.
        //  - the preload reads every slice's header and block index, and nothing else;
        //  - the lookup reads no index, only each slice's block and the runs beside it;
        //  - it answers as a lookup with nothing read ahead.
        // This test pins the lookup an open leaves a text query: one wave per slice.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let expected = found(
            &ranged_index(&root, Arc::clone(&local))
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup"),
        );
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let index = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>);
        index.preload_block_indexes().await;
        assert_eq!(
            watched.reads_past_head.load(Ordering::SeqCst),
            0,
            "only indexes read"
        );
        let preloaded = slice_reads(&watched);
        let slices = root
            .layers
            .iter()
            .map(|layer| layer.slices.len())
            .sum::<usize>();
        assert_eq!(preloaded, slices, "one index read per slice");
        let runs = index
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        assert_eq!(found(&runs), expected);
        assert_eq!(
            watched.reads_past_head.load(Ordering::SeqCst),
            WARM_RANGED_READS * root.layers.len(),
            "each slice's block and runs"
        );
        assert_eq!(
            slice_reads(&watched) - preloaded,
            WARM_RANGED_READS * root.layers.len(),
            "no index read by the lookup"
        );
    }

    #[tokio::test]
    async fn a_preloaded_index_is_not_a_reuse_until_a_lookup_uses_it() {
        // Indexes sharing one tier chunk cache, promoting reused slices: block
        // indexes read ahead, then a term looked up twice.
        //  - the first lookup promotes nothing: the index was read ahead, not
        //    asked for;
        //  - the second promotes each slice it read, a reuse;
        //  - both answer the same.
        // This test pins promotion counting lookups, not what an open read.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let cache = new_tier_chunk_cache();
        let index = || {
            ranged_index(&root, Arc::clone(&local))
                .with_promote(Promote::Resident)
                .with_tier_chunk_cache(Arc::clone(&cache))
        };
        index().preload_block_indexes().await;
        let lookup = || async {
            found(
                &index()
                    .runs_many(fid("body"), &[terms[0].as_str()])
                    .await
                    .expect("lookup"),
            )
        };
        let first = lookup().await;
        promotions_settle(&cache).await;
        assert_eq!(kept(&cache).await.0, 0, "the first lookup promotes nothing");
        assert_eq!(lookup().await, first);
        promotions_settle(&cache).await;
        assert_eq!(
            kept(&cache).await.0,
            root.layers.len(),
            "the second promotes each slice it read"
        );
    }

    #[tokio::test]
    async fn lookups_in_flight_together_through_a_preloaded_index_are_first_reads() {
        // Block indexes read ahead, then two lookups of a term run together over
        // slowed storage, promoting reused slices, then a third.
        //  - the two together promote nothing: neither came back to a slice a
        //    finished lookup had used;
        //  - the third promotes each slice it read.
        // This test pins that the read-ahead mark lasts until a lookup through
        // it has finished, not until one has started.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let cache = new_tier_chunk_cache();
        ranged_index(&root, Arc::clone(&local))
            .with_tier_chunk_cache(Arc::clone(&cache))
            .preload_block_indexes()
            .await;
        let slow = SlowStorage::wrap(Arc::clone(&local), SLOW_GET_DELAY);
        let lookup = || {
            let index = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>)
                .with_promote(Promote::Resident)
                .with_tier_chunk_cache(Arc::clone(&cache));
            let term = terms[0].clone();
            async move {
                found(
                    &index
                        .runs_many(fid("body"), &[term.as_str()])
                        .await
                        .expect("lookup"),
                )
            }
        };
        let (first, second) = join!(lookup(), lookup());
        assert_eq!(first, second);
        promotions_settle(&cache).await;
        assert_eq!(kept(&cache).await.0, 0, "two first lookups promote nothing");
        assert_eq!(lookup().await, first);
        promotions_settle(&cache).await;
        assert_eq!(
            kept(&cache).await.0,
            root.layers.len(),
            "a lookup after a finished one promotes each slice it read"
        );
    }

    #[tokio::test]
    async fn a_span_of_runs_over_the_limit_is_read_after_its_block() {
        // The resident-index lookup of the run-span test, with the span limit
        // under any block's runs.
        //  - each slice's block is read, and then its run: never two reads of
        //    one slice at once;
        //  - it answers as the lookup reading the span does.
        // This test pins the fallback for a block holding a long run.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let cache = new_tier_chunk_cache();
        let expected = found(
            &ranged_index(&root, Arc::clone(&local))
                .with_tier_chunk_cache(Arc::clone(&cache))
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup reading the span"),
        );
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let runs = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>)
            .with_tier_chunk_cache(cache)
            .with_block_runs_max_bytes(0)
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        assert_eq!(found(&runs), expected);
        assert_eq!(slice_reads(&watched), WARM_RANGED_READS * root.layers.len());
        assert_eq!(
            watched.most_requests.load(Ordering::SeqCst),
            root.layers.len(),
            "one read per slice at a time"
        );
    }

    #[tokio::test]
    async fn block_indexes_over_the_preload_limit_are_left_to_the_lookups() {
        // The same index with its preload limit one byte under its block indexes.
        //  - the preload reads nothing;
        //  - a lookup then reads each slice's index, block and runs, and answers.
        // This test pins that a table too large to read ahead costs no more than before.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let indexes: u64 = root
            .layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .map(|slice| slice.index_end)
            .sum();
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let index = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>)
            .with_preload_max_bytes(indexes - 1);
        index.preload_block_indexes().await;
        assert_eq!(slice_reads(&watched), 0, "nothing read ahead");
        let runs = index
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        assert!(!found(&runs).concat().is_empty());
        assert_eq!(slice_reads(&watched), COLD_RANGED_READS * root.layers.len());
    }

    #[tokio::test]
    async fn locating_terms_in_no_file_reads_nothing() {
        // A term the index holds, located in no file: a statement whose files were all ruled
        // out.
        //  - it locates nothing;
        //  - and reads no slice.
        // This test pins that ruling every file out spares the term index lookup.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let index = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>);
        let located = index
            .locations(fid("body"), &[terms[0].as_str()], &[])
            .await
            .expect("locations");
        assert!(located.is_empty());
        assert_eq!(slice_reads(&watched), 0, "no slice read");
    }

    #[tokio::test]
    async fn block_indexes_of_more_slices_than_the_preload_limit_are_left_to_the_lookups() {
        // The same index with its preload limit one slice under its slices, its bytes well in.
        //  - the preload reads nothing;
        //  - a lookup then reads each slice's index, block and runs, and answers.
        // This test pins that an open reads block indexes only up to its limit, however many
        // slices a table has.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let slices = root
            .layers
            .iter()
            .map(|layer| layer.slices.len())
            .sum::<usize>();
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let index = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>)
            .with_preload_max_slices(slices - 1);
        index.preload_block_indexes().await;
        assert_eq!(slice_reads(&watched), 0, "nothing read ahead");
        let runs = index
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        assert!(!found(&runs).concat().is_empty());
        assert_eq!(slice_reads(&watched), COLD_RANGED_READS * root.layers.len());

        // At the limit, every slice's index is read ahead.
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let index = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>)
            .with_preload_max_slices(slices);
        index.preload_block_indexes().await;
        assert_eq!(slice_reads(&watched), slices, "one read per slice");
    }

    /// Slices of the table the default preload is sized for: a hundred and fifty, a 100M-row log
    /// table's.
    const PRELOAD_SIZED_FOR_SLICES: usize = 150;
    /// Most rounds of reads an open may spend on the preload.
    const PRELOAD_MOST_ROUNDS: usize = 4;

    #[test]
    fn the_default_preload_reads_a_hundred_and_fifty_slice_table_in_four_rounds_at_most() {
        // The default preload limit, against SLICE_REQUESTS_AT_ONCE reads a round:
        //  - it reaches every slice of a PRELOAD_SIZED_FOR_SLICES-slice table;
        //  - it reaches no further than PRELOAD_MOST_ROUNDS rounds.
        // This test pins the rounds an open reads ahead, which the preload tests set their own;
        // a limit off them fails to build.
        const {
            assert!(PRELOADED_INDEX_MAX_SLICES >= PRELOAD_SIZED_FOR_SLICES);
            assert!(
                PRELOADED_INDEX_MAX_SLICES.div_ceil(SLICE_REQUESTS_AT_ONCE) <= PRELOAD_MOST_ROUNDS
            );
        }
    }

    #[tokio::test]
    async fn a_preload_of_more_slices_than_one_round_reads_every_block_index() {
        // The same index, its preload limit at its slices but one request at a time, so the
        // preload takes a round per slice.
        //  - every slice's index is read ahead, one read each;
        //  - a lookup then reads only its terms' blocks and runs, no index.
        // This test pins a preload of several rounds reading every index it is allowed.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let slices = root
            .layers
            .iter()
            .map(|layer| layer.slices.len())
            .sum::<usize>();
        assert!(slices > 1, "more slices than one request at a time");
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let index = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>)
            .with_preload_max_slices(slices)
            .with_requests_at_once(1);
        index.preload_block_indexes().await;
        assert_eq!(slice_reads(&watched), slices, "one read per slice");
        let runs = index
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        assert!(!found(&runs).concat().is_empty());
        assert_eq!(
            slice_reads(&watched),
            slices + (COLD_RANGED_READS - 1) * root.layers.len(),
            "the lookup reads its blocks and runs, no block index"
        );
    }

    #[tokio::test]
    async fn a_lookup_reads_a_terms_block_and_runs_together() {
        // Two indexes over one root sharing one tier chunk cache. The first
        // looks a term up in both layers, leaving the block indexes resident;
        // the second looks it up again, its reads watched.
        //  - the second has every slice's block and runs in flight at once;
        //  - both answer the same.
        // This test pins a lookup of a resident index as one wave of reads per
        // slice, not a block read and then a run read.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let cache = new_tier_chunk_cache();
        let lookup = |storage: Arc<dyn StorageProvider>| {
            let index = ranged_index(&root, storage).with_tier_chunk_cache(Arc::clone(&cache));
            let term = terms[0].clone();
            async move {
                index
                    .runs_many(fid("body"), &[term.as_str()])
                    .await
                    .expect("lookup")
            }
        };
        let cold = found(&lookup(Arc::clone(&local)).await);
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let warm = found(&lookup(Arc::clone(&watched) as Arc<dyn StorageProvider>).await);
        assert_eq!(warm, cold);
        assert_eq!(root.layers.len(), 2);
        assert_eq!(
            watched.most_requests.load(Ordering::SeqCst),
            WARM_RANGED_READS * root.layers.len(),
            "each slice's block and runs in flight together"
        );
    }

    #[tokio::test]
    async fn a_slice_failing_its_checks_is_read_whole_from_then_on() {
        // Three indexes sharing one tier chunk cache look up a term in both
        // layers. The first reads sound storage; for the other two every ranged
        // slice read comes back spoiled, and the resident slices are dropped
        // before the third.
        //  - the second, its block indexes resident, gets one spoiled wave of
        //    reads per slice (its block and the runs read beside it), then
        //    reads each slice whole;
        //  - the third, with nothing resident, tries no ranged read;
        //  - all three answer the same.
        // This test pins one failed attempt per bad slice, not one per lookup.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let corrupt = WatchedReads::wrap(Arc::clone(&local), true);
        let cache = new_tier_chunk_cache();
        let terms = &terms;
        let lookup = |storage: Arc<dyn StorageProvider>| {
            let index = ranged_index(&root, storage).with_tier_chunk_cache(Arc::clone(&cache));
            async move {
                index
                    .runs_many(fid("body"), &[terms[0].as_str()])
                    .await
                    .expect("lookup")
            }
        };
        let sound = found(&lookup(Arc::clone(&local)).await);
        assert!(!sound.concat().is_empty());
        assert_eq!(
            found(&lookup(Arc::clone(&corrupt) as Arc<dyn StorageProvider>).await),
            sound
        );
        let attempts = corrupt.spoiled.load(Ordering::SeqCst);
        assert_eq!(
            attempts,
            WARM_RANGED_READS * root.layers.len(),
            "one spoiled wave of reads per slice"
        );
        cache.lock().expect("tier chunk cache lock").slices =
            Resident::new(RESIDENT_SLICE_BUDGET_BYTES, ResidentSlice::weight);
        assert_eq!(
            found(&lookup(Arc::clone(&corrupt) as Arc<dyn StorageProvider>).await),
            sound
        );
        assert_eq!(
            corrupt.spoiled.load(Ordering::SeqCst),
            attempts,
            "no ranged read again"
        );
    }

    #[tokio::test]
    async fn a_storage_error_falls_back_once_and_marks_nothing() {
        // Ranged slice reads fail with a storage error for one lookup, then
        // storage recovers.
        //  - the failing lookup answers from whole slices;
        //  - the next index, sharing the cache, reads by range again.
        // This test pins that a transient error does not leave a sound slice
        // read whole for good.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let faults = FaultStorage::wrap(Arc::clone(&local));
        faults.fail(FaultOp::GetRange, SLICE_URI_FRAGMENT, root.layers.len());
        let cache = new_tier_chunk_cache();
        let failing = ranged_index(&root, Arc::clone(&faults) as Arc<dyn StorageProvider>)
            .with_tier_chunk_cache(Arc::clone(&cache))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("failing");
        cache.lock().expect("tier chunk cache lock").slices =
            Resident::new(RESIDENT_SLICE_BUDGET_BYTES, ResidentSlice::weight);
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        let recovered = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>)
            .with_tier_chunk_cache(Arc::clone(&cache))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("recovered");
        assert_eq!(found(&recovered), found(&failing));
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            COLD_RANGED_READS * root.layers.len()
        );
    }

    #[tokio::test]
    async fn neighbouring_terms_share_block_and_run_requests() {
        // Every term of a two-layer index looked up at once, so each slice
        // holds many asked terms, close together in its dictionary and postings.
        //  - each slice costs the three reads one term would: header and block
        //    index, blocks, runs;
        //  - the answers equal those of whole-slice reads.
        // This test pins merged block and run reads, not one request per term.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let asked: Vec<&str> = terms.iter().map(String::as_str).collect();
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let ranged = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>)
            .runs_many(fid("body"), &asked)
            .await
            .expect("ranged");
        let whole_only = FaultStorage::wrap(local);
        whole_only.fail(FaultOp::GetRange, SLICE_URI_FRAGMENT, usize::MAX);
        let whole = ranged_index(&root, whole_only)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        assert_eq!(found(&ranged), found(&whole));
        let slices: usize = root.layers.iter().map(|l| l.slices.len()).sum();
        assert!(slices > 2, "the index spans several slices");
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            COLD_RANGED_READS * slices
        );
    }

    #[tokio::test]
    async fn the_root_names_each_slices_block_index_end() {
        // A two-layer index loaded from storage; a term in both layers looked
        // up by range.
        //  - each slice's recorded index end matches its header;
        //  - each slice costs three reads: header and block index, block, run.
        // This test pins one exact first read per slice, sized by the root.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        for slice in root.layers.iter().flat_map(|layer| &layer.slices) {
            let (bytes, _) = local
                .get(&slice_uri(&slice.content_hash))
                .await
                .expect("slice");
            let header = SliceHeader::decode(&bytes).expect("header");
            let range = header.index_range().expect("a checked slice");
            assert_eq!(slice.index_end, range.end);
            assert!(
                slice.len > slice.index_end,
                "the slice holds more than its index"
            );
        }
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>)
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            COLD_RANGED_READS * root.layers.len()
        );
    }

    #[tokio::test]
    async fn a_root_without_index_ends_reads_checked_slices_whole() {
        // A two-layer index whose root is rewritten at the version before index
        // ends, so it names checked slices without them; a term in both layers
        // looked up.
        //  - each slice costs one whole read;
        //  - the answer equals the current root's.
        // This test pins that a root before index ends reads its slices whole.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let mut older = root.clone();
        for slice in older.layers.iter_mut().flat_map(|layer| &mut layer.slices) {
            slice.index_end = 0;
        }
        let older = Root::decode(&format::encode_unindexed_root(&older)).expect("older root");
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let old = ranged_index(&older, Arc::clone(&slow) as Arc<dyn StorageProvider>)
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("older root");
        let expected = ranged_index(&root, local)
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("root");
        assert_eq!(found(&old), found(&expected));
        assert_eq!(slow.reads_of(SLICE_URI_FRAGMENT), root.layers.len());
    }

    #[tokio::test]
    async fn a_root_naming_the_wrong_index_end_answers_from_whole_slices() {
        // A two-layer index whose root names each slice's block index end one
        // byte short, one byte long, or past the slice's end; a term in both
        // layers looked up.
        //  - each lookup answers as the sound root does;
        //  - each slice holding the term is read whole from then on;
        //  - an index end off by a byte costs a first read and a whole read;
        //    one past the slice's end costs the whole read alone.
        // This test pins that a root disagreeing with its slices never routes
        // to fewer superfiles, and an index end past the slice wastes no request.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let expected = found(
            &ranged_index(&root, Arc::clone(&local))
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("root"),
        );
        let key = fid("body").term_key(&terms[0]);
        let holding = root.slices_for_key(&key).count();
        let shifts: [(fn(&SliceRef) -> u64, usize); 3] = [
            (|slice| slice.index_end - 1, 2),
            (|slice| slice.index_end + 1, 2),
            (|slice| slice.len + 1, 1),
        ];
        for (shift, reads_per_slice) in shifts {
            let mut wrong = root.clone();
            for slice in wrong.layers.iter_mut().flat_map(|layer| &mut layer.slices) {
                slice.index_end = shift(slice);
            }
            let cache = new_tier_chunk_cache();
            let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
            let answered = ranged_index(&wrong, Arc::clone(&slow) as Arc<dyn StorageProvider>)
                .with_tier_chunk_cache(Arc::clone(&cache))
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup");
            assert_eq!(found(&answered), expected);
            assert_eq!(slow.reads_of(SLICE_URI_FRAGMENT), reads_per_slice * holding);
            let mut chunks = cache.lock().expect("tier chunk cache lock");
            for slice in wrong.slices_for_key(&key) {
                assert!(
                    chunks.read_whole.get(&slice.content_hash).is_some(),
                    "the slice is read whole from then on"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_small_slice_is_read_whole_in_one_request() {
        // Small checked slices looked up at the default small-slice size.
        //  - each slice costs one read, hash-checked and kept whole;
        //  - a second index sharing the cache reads nothing.
        // This test pins one request for a small slice.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        let cache = new_tier_chunk_cache();
        for _ in 0..2 {
            TermIndex::new(
                root.clone(),
                String::new(),
                Arc::clone(&slow) as Arc<dyn StorageProvider>,
                None,
            )
            .with_tier_chunk_cache(Arc::clone(&cache))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        }
        assert_eq!(slow.reads_of(SLICE_URI_FRAGMENT), root.layers.len());
    }

    #[tokio::test]
    async fn a_default_lookup_reads_a_slice_whole_or_by_range_by_its_size() {
        // Two one-slice indexes, one just under the small-slice size and one
        // just over, looked up at the default settings with ranged reads
        // failing on the small one and whole reads on the large one.
        //  - both answer as whole reads do, and no fault fires: the small
        //    slice is read whole, the large one by range.
        // This test pins the size up to which a lookup reads a slice whole.
        assert_eq!(SMALL_SLICE_BYTES, PINNED_SMALL_SLICE_BYTES);
        for (n, refused) in [
            (UNDER_SMALL_SLICE_TERMS, FaultOp::GetRange),
            (OVER_SMALL_SLICE_TERMS, FaultOp::Get),
        ] {
            let (local, root, terms, _store) = one_slice_index(n).await;
            let len = root.layers[0].slices[0].len;
            let small = matches!(refused, FaultOp::GetRange);
            assert_eq!(
                len <= PINNED_SMALL_SLICE_BYTES,
                small,
                "a slice of {len} bytes"
            );
            let faults = FaultStorage::wrap(Arc::clone(&local));
            faults.fail(refused, SLICE_URI_FRAGMENT, usize::MAX);
            let asked = [terms[0].as_str(), terms[n - 1].as_str()];
            let runs = TermIndex::new(
                root.clone(),
                String::new(),
                Arc::clone(&faults) as Arc<dyn StorageProvider>,
                None,
            )
            .with_promote(Promote::Never)
            .runs_many(fid("body"), &asked)
            .await
            .expect("lookup");
            assert_eq!(
                faults.fired(),
                0,
                "a slice of {len} bytes read the other way"
            );
            let whole = TermIndex::new(root, String::new(), local, None)
                .with_small_slice_bytes(u64::MAX)
                .runs_many(fid("body"), &asked)
                .await
                .expect("whole");
            assert_eq!(found(&runs), found(&whole));
        }
    }

    #[tokio::test]
    async fn a_corrupt_or_truncated_slice_is_an_error_never_absent() {
        // The base layer's slice holding a term is replaced in storage, once
        // with a byte of its first dictionary block flipped and once cut in
        // half. The term is looked up by range, and whole as a small slice.
        //  - every lookup fails loudly; none answers the term as absent.
        // This test pins that bytes failing their checks never route to fewer
        // superfiles.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let key = fid("body").term_key(&terms[0]);
        let (_, _, slice) = root.based_slices_for_key(&key).next().expect("a slice");
        let uri = slice_uri(&slice.content_hash);
        let (sound, _) = local.get(&uri).await.expect("slice");
        let header = SliceHeader::decode(&sound).expect("header");
        let mut flipped = sound.to_vec();
        flipped[header.index_range().expect("a checked slice").end as usize + 1] ^= 1;
        let cut = sound.slice(..sound.len() / 2).to_vec();
        for (what, bytes) in [("flipped", flipped), ("cut", cut)] {
            local
                .put_overwrite(&uri, Bytes::from(bytes))
                .await
                .expect("replace");
            for small in [NO_SMALL_SLICES, SMALL_SLICE_BYTES] {
                let looked_up =
                    TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
                        .with_small_slice_bytes(small)
                        .runs_many(fid("body"), &[terms[0].as_str()])
                        .await;
                assert!(
                    looked_up.is_err(),
                    "{what} slice, small slices up to {small}: {looked_up:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_slice_reused_by_range_is_kept_whole_in_the_background() {
        // With no disk cache (the default), three indexes sharing one tier chunk
        // cache, as the indexes of successive roots do, look up a term in both
        // layers in turn, once on the index as built and once with its root also
        // listing a slice no lookup reaches, past the resident budget:
        //  - the first reads each slice by range;
        //  - the second finds the block indexes resident, reads by range again,
        //    and starts one background whole read of each slice;
        //  - once those land, the third reads no slice at all.
        // This test pins promotion on reuse at any index size: repeated lookups
        // end up reading nothing, as whole reads of a hot slice always did.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let layers = root.layers.len();
        let mut past_budget = root.clone();
        past_budget.layers.push(Layer {
            slices: vec![SliceRef {
                first_key: vec![u8::MAX; 8],
                last_key: vec![u8::MAX; 8],
                content_hash: ContentHash([u8::MAX; 32]),
                tier: None,
                len: RESIDENT_SLICE_BUDGET_BYTES as u64,
                index_end: 0,
            }],
            ..Layer::default()
        });
        for (what, root) in [("as built", &root), ("past the budget", &past_budget)] {
            let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
            let cache = new_tier_chunk_cache();
            let index = || {
                let storage = Arc::clone(&slow) as Arc<dyn StorageProvider>;
                TermIndex::new(root.clone(), String::new(), storage, None)
                    .with_small_slice_bytes(NO_SMALL_SLICES)
                    .with_tier_chunk_cache(Arc::clone(&cache))
            };
            index()
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("first");
            assert_eq!(
                slow.reads_of(SLICE_URI_FRAGMENT),
                COLD_RANGED_READS * layers,
                "{what}"
            );
            index()
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("second");
            promotions_settle(&cache).await;
            let promoted = slow.reads_of(SLICE_URI_FRAGMENT);
            assert_eq!(
                promoted,
                (COLD_RANGED_READS + WARM_RANGED_READS + 1) * layers,
                "{what}: one whole read per slice in the background"
            );
            let third = index()
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("third");
            assert!(!third[0].is_empty(), "{what}");
            assert_eq!(
                slow.reads_of(SLICE_URI_FRAGMENT),
                promoted,
                "{what}: no slice read"
            );
        }
    }

    #[tokio::test]
    async fn a_background_whole_read_never_pushes_out_block_indexes() {
        // No disk cache, and a resident set that holds the block indexes one
        // term's lookup reads but no byte more; the term looked up three times
        // by indexes sharing that set.
        //  - the second lookup reuses the block indexes, but starts no whole
        //    read: a whole copy would only fit by pushing indexes out;
        //  - the third still finds every block index, and reads a block and a
        //    run per slice.
        // This test pins that a working set too big for whole copies stays on
        // its block indexes, instead of trading them for whole copies in turn.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let layers = root.layers.len();
        let probe = new_tier_chunk_cache();
        ranged_index(&root, Arc::clone(&local))
            .with_tier_chunk_cache(Arc::clone(&probe))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("probe");
        let indexes = probe.lock().expect("tier chunk cache lock").slices.total;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let cache = tier_chunk_cache(indexes);
        let lookup = || {
            TermIndex::new(
                root.clone(),
                String::new(),
                Arc::clone(&slow) as Arc<dyn StorageProvider>,
                None,
            )
            .with_small_slice_bytes(NO_SMALL_SLICES)
            .with_tier_chunk_cache(Arc::clone(&cache))
        };
        for _ in 0..3 {
            lookup()
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup");
            promotions_settle(&cache).await;
        }
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            (COLD_RANGED_READS + 2 * WARM_RANGED_READS) * layers,
            "no whole read, and every block index still resident"
        );
        assert_eq!(kept(&cache).await, (0, layers), "block indexes only");
    }

    /// The resident weight of the block indexes one lookup of `term` reads in
    /// `root`, and the largest slice it touches.
    async fn index_weight_and_largest_slice(
        root: &Root,
        local: &Arc<dyn StorageProvider>,
        term: &str,
    ) -> (usize, usize) {
        let probe = new_tier_chunk_cache();
        ranged_index(root, Arc::clone(local))
            .with_tier_chunk_cache(Arc::clone(&probe))
            .runs_many(fid("body"), &[term])
            .await
            .expect("probe");
        let indexes = probe.lock().expect("tier chunk cache lock").slices.total;
        let largest = root
            .slices_for_key(&fid("body").term_key(term))
            .map(|s| s.len as usize)
            .max()
            .expect("a slice");
        (indexes, largest)
    }

    #[tokio::test]
    async fn a_full_resident_set_downloads_no_whole_slice_even_for_the_disk_cache() {
        // A disk cache with room, and a resident set that holds the block
        // indexes one term reads and no byte more; the term looked up three
        // times by indexes sharing that set.
        //  - no lookup starts a whole download, even though the disk cache
        //    would take it: memory has no room to keep it;
        //  - each lookup after the first reads a block and a run per slice, and
        //    no slice reaches local disk.
        // This test pins that no whole read starts without room in memory.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let layers = root.layers.len();
        let (indexes, _) = index_weight_and_largest_slice(&root, &local, &terms[0]).await;
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let cache = tier_chunk_cache(indexes);
        for _ in 0..3 {
            disk_index(&root, slow.clone(), &disk, &cache)
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup");
            promotions_settle(&cache).await;
        }
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            (COLD_RANGED_READS + 2 * WARM_RANGED_READS) * layers,
            "no whole download"
        );
        assert_eq!(kept(&cache).await, (0, layers), "block indexes only");
        assert!(
            root.slices_for_key(&fid("body").term_key(&terms[0]))
                .all(|s| !disk.contains(&s.content_hash)),
            "nothing written to disk"
        );
    }

    #[tokio::test]
    async fn a_promotion_counts_the_room_its_own_block_index_frees() {
        // No disk cache, one slice, and a resident set exactly the slice's size,
        // so once its block index is resident the free room is the slice minus
        // that index; the slice's term looked up twice.
        //  - the second lookup reuses the block index and its whole read fits,
        //    because keeping the slice whole frees its block index;
        //  - the slice ends up whole.
        // This test pins the credit a promotion takes for its own block index,
        // without which a slice that exactly fits would never be kept whole.
        let (local, root, terms, _store) = one_slice_index(OVER_SMALL_SLICE_TERMS).await;
        let len = root.layers[0].slices[0].len as usize;
        let cache = tier_chunk_cache(len);
        let index = || {
            TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
                .with_small_slice_bytes(NO_SMALL_SLICES)
                .with_tier_chunk_cache(Arc::clone(&cache))
        };
        for _ in 0..2 {
            index()
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup");
            promotions_settle(&cache).await;
        }
        assert_eq!(kept(&cache).await, (1, 0), "the slice kept whole");
    }

    #[tokio::test]
    async fn a_whole_read_whose_room_was_taken_meanwhile_is_not_kept() {
        // No disk cache, one slice, and a resident set exactly the slice's size;
        // the term looked up twice, the second lookup's background read held
        // from starting, and meanwhile another object takes part of the room.
        //  - the whole read still runs once released, but its copy no longer
        //    fits, so it is dropped: the slice stays a block index and nothing
        //    already resident is pushed out.
        // This test pins the stated gap in the reservation: it holds room only
        // against other background reads, and a copy that lands without room
        // is not kept.
        let (local, root, terms, _store) = one_slice_index(OVER_SMALL_SLICE_TERMS).await;
        let hash = root.layers[0].slices[0].content_hash;
        let len = root.layers[0].slices[0].len as usize;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let cache = tier_chunk_cache(len);
        let index = || {
            TermIndex::new(
                root.clone(),
                String::new(),
                Arc::clone(&slow) as Arc<dyn StorageProvider>,
                None,
            )
            .with_small_slice_bytes(NO_SMALL_SLICES)
            .with_tier_chunk_cache(Arc::clone(&cache))
        };
        index()
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("first");
        let promotions = Arc::clone(&cache.lock().expect("tier chunk cache lock").promotions);
        let held = promotions
            .permits
            .acquire_many(SLICE_PROMOTION_CONCURRENCY as u32)
            .await
            .expect("permits");
        index()
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("second");
        assert_eq!(
            promotions
                .queued
                .lock()
                .expect("promotions lock")
                .slices
                .len(),
            1,
            "the whole read is queued"
        );
        let taker = ContentHash::of(b"another object");
        {
            let mut chunks = cache.lock().expect("tier chunk cache lock");
            let taken = chunks.slices.room().saturating_sub(1).max(1);
            let evicted = chunks
                .slices
                .insert(taker, ResidentSlice::Whole(Bytes::from(vec![0u8; taken])));
            assert!(evicted.is_empty(), "the taker fits in the free room");
        }
        let reads = slow.reads_of(SLICE_URI_FRAGMENT);
        drop(held);
        promotions_settle(&cache).await;
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            reads + 1,
            "the whole read ran"
        );
        let mut chunks = cache.lock().expect("tier chunk cache lock");
        assert!(
            matches!(chunks.slices.get(&hash), Some(ResidentSlice::Index(_))),
            "the slice stays a block index"
        );
        assert!(chunks.slices.get(&taker).is_some(), "nothing pushed out");
    }

    #[tokio::test]
    async fn queued_whole_reads_never_hold_more_than_the_free_room() {
        // No disk cache, and a resident set with room, past the block indexes,
        // for one whole slice of the two a term's lookup reads; the term looked
        // up twice, background reads held from starting.
        //  - the second lookup queues one whole read, not two: the first holds
        //    the room the second would need;
        //  - once released, that slice is kept whole and the other stays a
        //    block index.
        // This test pins that room is reserved when a read is queued, so queued
        // reads never add up to more than fits.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let layers = root.layers.len();
        assert_eq!(layers, 2, "two slices compete for the room");
        let (indexes, largest) = index_weight_and_largest_slice(&root, &local, &terms[0]).await;
        let cache = tier_chunk_cache(indexes + largest);
        let index = || {
            TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
                .with_small_slice_bytes(NO_SMALL_SLICES)
                .with_tier_chunk_cache(Arc::clone(&cache))
        };
        index()
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("first");
        let promotions = Arc::clone(&cache.lock().expect("tier chunk cache lock").promotions);
        let held = promotions
            .permits
            .acquire_many(SLICE_PROMOTION_CONCURRENCY as u32)
            .await
            .expect("permits");
        index()
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("second");
        let queued = promotions
            .queued
            .lock()
            .expect("promotions lock")
            .slices
            .len();
        assert_eq!(queued, 1, "one whole read queued, not two");
        drop(held);
        promotions_settle(&cache).await;
        assert_eq!(kept(&cache).await, (1, 1), "one slice whole, one an index");
    }

    #[tokio::test]
    async fn a_lookup_on_a_budget_smaller_than_it_needs_finishes() {
        // Two lookups on a budget smaller than they need:
        //  - every term of a two-layer index at once, so many slices wait for
        //    bytes and turns together;
        //  - a root of one slice before checks, larger than the budget, its
        //    length recorded.
        // Both finish, and answer as whole-slice reads do.
        // This test pins a budget that bounds bytes in flight without ever
        // deadlocking.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let asked: Vec<&str> = terms.iter().map(String::as_str).collect();
        let budget = SMALL_BUDGET_BYTES;
        let looked_up = timeout(
            BUDGET_DEADLOCK_TIMEOUT,
            ranged_index(&root, Arc::clone(&local))
                .with_fetch_budget_bytes(budget)
                .runs_many(fid("body"), &asked),
        )
        .await
        .expect("many slices on a small budget finish")
        .expect("lookup");
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        assert_eq!(found(&looked_up), found(&whole));

        let entries: Vec<(Vec<u8>, Vec<Posting>)> = terms
            .iter()
            .zip(&whole)
            .map(|(t, runs)| {
                (
                    fid("body").term_key(t),
                    postings_of(runs).cloned().collect(),
                )
            })
            .collect();
        let (first_key, last_key) = (entries[0].0.clone(), entries[entries.len() - 1].0.clone());
        let postings = entries[0].1.clone();
        let old = format::encode_unchecked_slice(&entries);
        assert!(old.len() as u32 > budget, "the slice outgrows the budget");
        put_content_addressed(local.as_ref(), "slice", old.clone())
            .await
            .expect("slice stored");
        let old_root = Root {
            layers: vec![Layer {
                slices: vec![SliceRef {
                    first_key,
                    last_key,
                    content_hash: ContentHash::of(&old),
                    tier: None,
                    len: old.len() as u64,
                    index_end: 0,
                }],
                ..Layer::default()
            }],
            ..root.clone()
        };
        let looked_up = timeout(
            BUDGET_DEADLOCK_TIMEOUT,
            ranged_index(&old_root, local)
                .with_fetch_budget_bytes(budget)
                .runs_many(fid("body"), &[terms[0].as_str()]),
        )
        .await
        .expect("a slice larger than the budget finishes")
        .expect("lookup");
        assert_eq!(
            postings_of(&looked_up[0]).cloned().collect::<Vec<_>>(),
            postings
        );
    }

    #[tokio::test]
    async fn whole_slices_and_block_indexes_share_one_budget() {
        // A lookup leaves two block indexes resident; then two whole slices,
        // each over half the budget, are kept in the same set.
        //  - the block indexes are evicted first to make room;
        //  - the set never passes the budget, so the two slices never fit
        //    together.
        // This test pins one resident budget for both kinds.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let cache = new_tier_chunk_cache();
        ranged_index(&root, local)
            .with_tier_chunk_cache(Arc::clone(&cache))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        let mut chunks = cache.lock().expect("tier chunk cache lock");
        let indexes = |c: &TierChunks| {
            c.slices
                .map
                .values()
                .filter(|(s, _)| matches!(s, ResidentSlice::Index(_)))
                .count()
        };
        assert_eq!(indexes(&chunks), 2, "a block index per layer's slice");
        let big = RESIDENT_SLICE_BUDGET_BYTES / 2 + 1;
        for n in [1u8, 2] {
            let whole = ResidentSlice::Whole(Bytes::from(vec![0u8; big]));
            chunks.slices.insert(ContentHash([n; 32]), whole);
            assert!(chunks.slices.total <= RESIDENT_SLICE_BUDGET_BYTES);
        }
        assert_eq!(indexes(&chunks), 0, "the block indexes were evicted first");
        assert_eq!(
            chunks.slices.map.len(),
            1,
            "two such slices do not fit together"
        );
    }

    /// Wait for `cache`'s background promotions to finish; panics if they
    /// take too long.
    async fn promotions_settle(cache: &TierChunkCache) {
        for _ in 0..PROMOTION_WAIT_POLLS {
            let promotions = Arc::clone(&cache.lock().expect("tier chunk cache lock").promotions);
            let (empty, held) = {
                let queued = promotions.queued.lock().expect("lock");
                (queued.slices.is_empty(), queued.bytes)
            };
            if empty {
                // Every finished or cancelled promotion gives its room back.
                assert_eq!(held, 0, "no room left held by a finished promotion");
                return;
            }
            sleep(PROMOTION_WAIT_POLL).await;
        }
        panic!("background promotions still in flight");
    }

    /// The slices `cache` keeps whole, and those it keeps as block indexes.
    async fn kept(cache: &TierChunkCache) -> (usize, usize) {
        let chunks = cache.lock().expect("tier chunk cache lock");
        let whole = chunks
            .slices
            .map
            .values()
            .filter(|(s, _)| matches!(s, ResidentSlice::Whole(_)))
            .count();
        (whole, chunks.slices.map.len() - whole)
    }

    /// Copy every slice `root` names from `storage` into `disk`, as `prepare`
    /// leaves its bytes.
    async fn put_slices_on_disk(
        root: &Root,
        storage: &Arc<dyn StorageProvider>,
        disk: &Arc<MetadataDiskCache>,
        prepare: impl Fn(&SliceRef, Vec<u8>) -> Vec<u8>,
    ) {
        for slice in root.layers.iter().flat_map(|l| &l.slices) {
            let (bytes, _) = storage
                .get(&slice_uri(&slice.content_hash))
                .await
                .expect("slice");
            let bytes = prepare(slice, bytes.to_vec());
            assert!(disk.put(slice.content_hash, Bytes::from(bytes)).await);
        }
    }

    /// Look up every term of `root` at once through `watched`, with a budget
    /// of `bytes` and at most `reads` ranged requests in flight. Asserts the
    /// lookup finishes and answers as whole-slice reads do.
    async fn look_up_watched(
        root: &Root,
        local: &Arc<dyn StorageProvider>,
        watched: &Arc<WatchedReads>,
        terms: &[String],
        bytes: u32,
        reads: usize,
    ) {
        let asked: Vec<&str> = terms.iter().map(String::as_str).collect();
        let looked_up = timeout(
            BUDGET_DEADLOCK_TIMEOUT,
            ranged_index(root, Arc::clone(watched) as Arc<dyn StorageProvider>)
                .with_fetch_budget_bytes(bytes)
                .with_requests_at_once(reads)
                .runs_many(fid("body"), &asked),
        )
        .await
        .expect("the lookup finishes")
        .expect("lookup");
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        assert_eq!(found(&looked_up), found(&whole));
    }

    #[tokio::test]
    async fn a_lookup_keeps_its_bytes_in_flight_within_its_budget() {
        // Every term of a two-layer index looked up at once on a budget that
        // fits a few slice reads, with no tighter cap on reads, on storage that
        // holds each read open a moment: first by range, then through a root
        // without index ends, whose slices are read whole.
        //  - the bytes in flight never pass the budget, by range or whole;
        //  - more than one read overlaps;
        //  - by range, the bytes in flight plus those already read and still
        //    held never pass it when a read starts.
        // This test pins the byte budget on both kinds of read.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let mut unindexed = root.clone();
        for slice in unindexed
            .layers
            .iter_mut()
            .flat_map(|l| l.slices.iter_mut())
        {
            slice.index_end = 0;
        }
        for (what, root) in [("ranged", &root), ("whole", &unindexed)] {
            let watched = WatchedReads::wrap(Arc::clone(&local), false);
            look_up_watched(
                root,
                &local,
                &watched,
                &terms,
                FEW_READS_BUDGET_BYTES,
                SLICE_REQUESTS_AT_ONCE,
            )
            .await;
            let most_bytes = watched.most_bytes.load(Ordering::SeqCst);
            assert!(
                most_bytes <= u64::from(FEW_READS_BUDGET_BYTES),
                "{what}: {most_bytes} bytes in flight"
            );
            assert!(
                watched.most_requests.load(Ordering::SeqCst) > 1,
                "{what}: reads overlap"
            );
        }
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        look_up_watched(
            &root,
            &local,
            &watched,
            &terms,
            FEW_READS_BUDGET_BYTES,
            SLICE_REQUESTS_AT_ONCE,
        )
        .await;
        let most_held = watched.most_held.load(Ordering::SeqCst);
        assert!(
            most_held <= u64::from(FEW_READS_BUDGET_BYTES),
            "{most_held} bytes held or in flight"
        );
    }

    /// An index of one checked slice of `n` terms, each in one superfile.
    async fn one_slice_index(n: usize) -> (Arc<dyn StorageProvider>, Root, Vec<String>, TempDir) {
        let dir = TempDir::new().expect("tempdir");
        let terms: Vec<String> = (0..n).map(|i| format!("k{i:06}")).collect();
        let rows: Vec<(&str, &str, u64)> = terms.iter().map(|t| ("body", t.as_str(), 2)).collect();
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let built = build(&[contribution(&dir, 1, &rows)], &BuildPolicy::default()).expect("build");
        let root = built.root.clone();
        write_built(&local, built).await.expect("write");
        (local, root, terms, store_dir)
    }

    /// Polls of a pinned lookup a test makes so every racing lookup reaches its
    /// first slice read.
    const RACE_POLLS: usize = 32;

    /// The fewest lookups holding any one of `hashes`' shared reads in
    /// `reads` of `cache`, so a racing test checks they all joined before it
    /// goes on.
    fn fewest_joined<T>(
        reads: fn(&mut TierChunks) -> &mut SharedReads<T>,
        cache: &TierChunkCache,
        hashes: &HashSet<ContentHash>,
    ) -> usize {
        let mut chunks = cache.lock().expect("tier chunk cache lock");
        let reads = reads(&mut chunks);
        hashes
            .iter()
            .map(|hash| {
                reads
                    .get(hash)
                    .map_or(0, |read| Arc::strong_count(read) - 1)
            })
            .min()
            .unwrap_or(0)
    }

    #[tokio::test]
    async fn lookups_racing_for_a_cold_slice_share_one_read_of_its_block_index() {
        // Sixteen lookups of one term at once, nothing resident, slice reads
        // held until all have started.
        //  - while held, one block index read per slice is in flight, not one
        //    per lookup;
        //  - once released, each lookup reads only its block and run, and every
        //    lookup answers as whole-slice reads do.
        // This test pins the shared first read of a block index.
        const LOOKUPS: usize = 16;
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        slow.hold_reads_of(SLICE_URI_FRAGMENT);
        let index = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>);
        let asked = [terms[0].as_str()];
        let hashes: HashSet<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect();
        let touched = hashes.len();
        let mut lookups = pin!(join_all(
            (0..LOOKUPS).map(|_| index.runs_many(fid("body"), &asked))
        ));
        for _ in 0..RACE_POLLS {
            assert!(poll!(lookups.as_mut()).is_pending(), "reads are held");
            task::yield_now().await;
        }
        assert!(
            fewest_joined(index_reads, &index.tier_chunks, &hashes) >= LOOKUPS,
            "every lookup waits on the shared reads"
        );
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            touched,
            "one block index read per slice"
        );
        slow.release_reads();
        let runs = timeout(BUDGET_DEADLOCK_TIMEOUT, lookups)
            .await
            .expect("the lookups finish");
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        for run in runs {
            assert_eq!(found(&run.expect("lookup")), found(&whole));
        }
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            touched * (1 + LOOKUPS * WARM_RANGED_READS),
            "then a block and a run read per lookup"
        );
        let left = index
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .index_reads
            .len();
        assert_eq!(left, 0, "no read left in the map");
    }

    #[tokio::test]
    async fn lookups_racing_for_a_block_index_read_that_fails_all_fall_back_at_once() {
        // Sixteen lookups of one term at once, nothing resident, on storage
        // where every ranged slice read fails; slice reads held until all have
        // started.
        //  - one block index read per slice is tried, not one per lookup in
        //    turn: the waiters share its failure;
        //  - every lookup falls back to whole reads and answers as they do.
        // This test pins that a failed shared read fails its waiters at once.
        const LOOKUPS: usize = 16;
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let faults = FaultStorage::wrap(Arc::clone(&local));
        faults.fail(FaultOp::GetRange, SLICE_URI_FRAGMENT, usize::MAX);
        let slow = SlowStorage::wrap(
            Arc::clone(&faults) as Arc<dyn StorageProvider>,
            Duration::ZERO,
        );
        slow.hold_reads_of(SLICE_URI_FRAGMENT);
        let index = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>);
        let asked = [terms[0].as_str()];
        let hashes: HashSet<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect();
        let touched = hashes.len();
        let mut lookups = pin!(join_all(
            (0..LOOKUPS).map(|_| index.runs_many(fid("body"), &asked))
        ));
        for _ in 0..RACE_POLLS {
            assert!(poll!(lookups.as_mut()).is_pending(), "reads are held");
            task::yield_now().await;
        }
        assert!(
            fewest_joined(index_reads, &index.tier_chunks, &hashes) >= LOOKUPS,
            "every lookup waits on the shared reads"
        );
        slow.release_reads();
        let runs = timeout(BUDGET_DEADLOCK_TIMEOUT, lookups)
            .await
            .expect("the lookups finish");
        assert_eq!(faults.fired(), touched, "one failed index read per slice");
        let left = index
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .index_reads
            .len();
        assert_eq!(left, 0, "no failed read left for later lookups to find");
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        for run in runs {
            assert_eq!(found(&run.expect("lookup")), found(&whole));
        }
    }

    #[tokio::test]
    async fn a_lookup_giving_up_on_a_shared_index_read_leaves_it_to_the_others() {
        // Two lookups of one term share the held first read of each slice's
        // block index; the second gives up, then a third lookup starts.
        //  - the third joins the same reads: still one block index read per
        //    slice;
        //  - once released, the first and third answer as whole reads do.
        // This test pins that a lookup giving up does not orphan the read the
        // others wait on.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        slow.hold_reads_of(SLICE_URI_FRAGMENT);
        let index = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>);
        let asked = [terms[0].as_str()];
        let hashes: HashSet<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect();
        let mut first = pin!(index.runs_many(fid("body"), &asked));
        let mut second = Box::pin(index.runs_many(fid("body"), &asked));
        for _ in 0..RACE_POLLS {
            assert!(poll!(first.as_mut()).is_pending(), "reads are held");
            assert!(poll!(second.as_mut()).is_pending(), "reads are held");
            task::yield_now().await;
        }
        assert!(
            fewest_joined(index_reads, &index.tier_chunks, &hashes) >= 2,
            "both wait on the reads"
        );
        drop(second);
        let mut third = pin!(index.runs_many(fid("body"), &asked));
        for _ in 0..RACE_POLLS {
            assert!(poll!(first.as_mut()).is_pending(), "reads are held");
            assert!(poll!(third.as_mut()).is_pending(), "reads are held");
            task::yield_now().await;
        }
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            hashes.len(),
            "one block index read per slice"
        );
        slow.release_reads();
        let (first, third) = timeout(BUDGET_DEADLOCK_TIMEOUT, join(first, third))
            .await
            .expect("the lookups finish");
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        for run in [first, third] {
            assert_eq!(found(&run.expect("lookup")), found(&whole));
        }
    }

    #[tokio::test]
    async fn a_short_ranged_read_reads_the_slice_whole_from_then_on() {
        // One slice, read by range on storage that returns its first block or
        // run read one byte short, as a cloud store does for a truncated object.
        //  - the lookup answers as a whole read does;
        //  - the slice is marked to be read whole, so a lookup of another term
        //    makes no ranged read.
        // This test pins the short-read arm, which local storage, erroring on a
        // range past the end, never reaches.
        let (local, root, terms, _store) = one_slice_index(SEPARATED_TERMS).await;
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        watched.cut_next.store(true, Ordering::SeqCst);
        let cache = new_tier_chunk_cache();
        let index = || {
            ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>)
                .with_tier_chunk_cache(Arc::clone(&cache))
        };
        let looked_up = index()
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("whole");
        assert!(!found(&whole).concat().is_empty());
        assert_eq!(found(&looked_up), found(&whole));
        assert!(!watched.cut_next.load(Ordering::SeqCst), "a read was cut");
        let hash = root.layers[0].slices[0].content_hash;
        let marked = cache
            .lock()
            .expect("tier chunk cache lock")
            .read_whole
            .get(&hash)
            .is_some();
        assert!(marked, "marked to be read whole");
        let ranged = watched.reads_past_head.load(Ordering::SeqCst);
        index()
            .runs_many(fid("body"), &[terms[SEPARATED_TERMS - 1].as_str()])
            .await
            .expect("another term");
        assert_eq!(
            watched.reads_past_head.load(Ordering::SeqCst),
            ranged,
            "no ranged read"
        );
    }

    #[tokio::test]
    async fn a_lookup_holds_each_ranged_read_within_its_budget_until_done_with_it() {
        // One slice; its first, middle and last terms looked up, each read apart.
        //  - first on a full budget, to learn the largest block or run read;
        //  - then on a budget of just that, each read held open a moment;
        //  - when a block or run read starts, it and every read still held fit
        //    the budget.
        // This test pins that a read's bytes are freed with its budget.
        let (local, root, terms, _store) = one_slice_index(SEPARATED_TERMS).await;
        let slices: usize = root.layers.iter().map(|l| l.slices.len()).sum();
        assert_eq!(slices, 1, "one slice");
        let asked = [
            terms[0].clone(),
            terms[SEPARATED_TERMS / 2].clone(),
            terms[SEPARATED_TERMS - 1].clone(),
        ];
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        look_up_watched(&root, &local, &watched, &asked, SLICE_FETCH_BUDGET_BYTES, 1).await;
        let largest = watched.most_len_past_head.load(Ordering::SeqCst);
        let reads = watched.reads_past_head.load(Ordering::SeqCst);
        assert_eq!(
            reads,
            2 * asked.len(),
            "each term's block and run read apart"
        );
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        look_up_watched(
            &root,
            &local,
            &watched,
            &asked,
            u32::try_from(largest).expect("a read fits a budget"),
            SLICE_REQUESTS_AT_ONCE,
        )
        .await;
        let most_held = watched.most_held_past_head.load(Ordering::SeqCst);
        assert!(
            most_held <= largest,
            "{most_held} bytes held or in flight on a budget of {largest}"
        );
    }

    #[tokio::test]
    async fn a_lookup_keeps_its_reads_in_flight_within_its_caps() {
        // Every term of a two-layer index looked up at once on the full byte
        // budget, on storage that holds each read open a moment: by range with
        // a cap of a few requests; through a root without index ends, whose
        // many slices are read whole; and with every slice small enough to be
        // read whole in one request.
        //  - ranged requests in flight stay within their cap, and overlap;
        //  - whole reads in flight stay within theirs, and overlap;
        //  - small slices go more at once than whole reads: they take request
        //    turns.
        // This test pins both caps, which the byte budget alone would not hold,
        // and that small slices are not held to the whole-read cap.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let requests = 3;
        look_up_watched(
            &root,
            &local,
            &watched,
            &terms,
            SLICE_FETCH_BUDGET_BYTES,
            requests,
        )
        .await;
        let most = watched.most_requests.load(Ordering::SeqCst);
        assert!((2..=requests).contains(&most), "{most} requests in flight");
        let mut unindexed = root.clone();
        for slice in unindexed
            .layers
            .iter_mut()
            .flat_map(|l| l.slices.iter_mut())
        {
            slice.index_end = 0;
        }
        let slices = unindexed
            .layers
            .iter()
            .map(|l| l.slices.len())
            .sum::<usize>();
        assert!(slices > WHOLE_SLICES_AT_ONCE, "{slices} slices");
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        look_up_watched(
            &unindexed,
            &local,
            &watched,
            &terms,
            SLICE_FETCH_BUDGET_BYTES,
            SLICE_REQUESTS_AT_ONCE,
        )
        .await;
        let most = watched.most_requests.load(Ordering::SeqCst);
        assert!(
            (2..=WHOLE_SLICES_AT_ONCE).contains(&most),
            "{most} whole reads in flight"
        );
        let watched = WatchedReads::wrap(Arc::clone(&local), false);
        let asked: Vec<&str> = terms.iter().map(String::as_str).collect();
        let small = ranged_index(&root, Arc::clone(&watched) as Arc<dyn StorageProvider>)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("small slices");
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        assert_eq!(found(&small), found(&whole));
        let most = watched.most_requests.load(Ordering::SeqCst);
        assert!(most > WHOLE_SLICES_AT_ONCE, "{most} small slices in flight");
    }

    #[tokio::test]
    async fn a_whole_read_waiting_for_its_turn_takes_a_slice_another_lookup_kept() {
        // A whole read of a slice waits for a turn while all its lookup's turns
        // are taken; meanwhile another lookup keeps that slice whole, then the
        // turns free up.
        //  - the waiting read answers with the kept slice and reads nothing
        //    from the store.
        // This test pins the check after the turn is taken: without it,
        // concurrent lookups would each read again what another already kept.
        let (local, root, _terms, _store) = two_layer_checked_index().await;
        let slice = &root.layers[0].slices[0];
        let hash = slice.content_hash;
        let (kept, _meta) = local.get(&slice_uri(&hash)).await.expect("slice");
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        let index = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>);
        let budget = FetchBudget::new(SLICE_FETCH_BUDGET_BYTES, SLICE_REQUESTS_AT_ONCE);
        let turns = budget
            .wholes
            .acquire_many(WHOLE_SLICES_AT_ONCE as u32)
            .await
            .expect("turns");
        let mut read = pin!(index.whole_slice(&hash, SliceSpan::of(slice).len, &budget));
        assert!(
            poll!(read.as_mut()).is_pending(),
            "the read waits for the turn"
        );
        index
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .slices
            .replace(hash, ResidentSlice::Whole(kept.clone()));
        drop(turns);
        let (bytes, _held) = read.await.expect("whole slice");
        assert_eq!(bytes, kept);
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            0,
            "no slice read from the store"
        );
    }

    #[tokio::test]
    async fn lookups_of_a_slice_on_local_disk_wait_for_one_read_of_it() {
        // Sixteen lookups of one term at once, its slices all in the local disk
        // cache, small enough to be read whole, and none in memory.
        //  - each slice is read from disk once, the other lookups waiting for
        //    that read;
        //  - every lookup answers as whole-slice reads do.
        // This test pins that lookups racing for a slice on disk hold one copy
        // of it, not one each.
        const LOOKUPS: usize = 16;
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        put_slices_on_disk(&root, &local, &disk, |_, bytes| bytes).await;
        let cache = new_tier_chunk_cache();
        let index =
            disk_index(&root, Arc::clone(&local), &disk, &cache).with_small_slice_bytes(u64::MAX);
        let asked = [terms[0].as_str()];
        let hits = disk.stats().n_hits;
        let runs = join_all((0..LOOKUPS).map(|_| index.runs_many(fid("body"), &asked))).await;
        let touched = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .count() as u64;
        assert_eq!(
            disk.stats().n_hits - hits,
            touched,
            "one disk read per slice"
        );
        let whole = TermIndex::new(root.clone(), String::new(), local, None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        for run in runs {
            assert_eq!(found(&run.expect("lookup")), found(&whole));
        }
    }

    #[tokio::test]
    async fn a_lookup_waiting_on_a_dropped_disk_read_reads_the_slice_itself() {
        // A lookup of one term whose slices are on local disk, small enough to
        // be read whole, each already being read whole by another lookup; then
        // those reads are dropped unfinished. The reads are made by hand, joined
        // to the shared reads and never finishing: a real one can land within
        // its first poll.
        //  - the lookup waits on the reads;
        //  - then it reads the slices itself and answers as whole-slice reads
        //    do.
        // This test pins that a cancelled shared read passes to a waiter, never
        // leaving it waiting.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        put_slices_on_disk(&root, &local, &disk, |_, bytes| bytes).await;
        let cache = new_tier_chunk_cache();
        let index =
            disk_index(&root, Arc::clone(&local), &disk, &cache).with_small_slice_bytes(u64::MAX);
        let asked = [terms[0].as_str()];
        // One read per slice object: layers may share one.
        let hashes: HashSet<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|slice| slice.content_hash)
            .collect();
        let joined: Vec<SharedRead<Bytes>> = hashes
            .iter()
            .map(|&hash| SharedRead::join(&cache, hash, disk_reads))
            .collect();
        let mut reads: Vec<_> = joined
            .iter()
            .map(|read| {
                Box::pin(
                    read.cell()
                        .get_or_try_init(pending::<Result<Bytes, TermIndexError>>),
                )
            })
            .collect();
        for read in &mut reads {
            assert!(poll!(read.as_mut()).is_pending(), "the read is in flight");
        }
        let hits = disk.stats().n_hits;
        let mut lookup = pin!(index.runs_many(fid("body"), &asked));
        assert!(poll!(lookup.as_mut()).is_pending(), "the lookup is pending");
        // The lookup holds a third clone of each read, beside the map's and the
        // hand-made one's.
        assert!(
            fewest_joined(disk_reads, &cache, &hashes) >= 2,
            "the lookup waits on the reads in flight"
        );
        assert_eq!(disk.stats().n_hits, hits, "nothing read while it waits");
        let touched = hashes.len() as u64;
        drop(reads);
        drop(joined);
        let runs = timeout(BUDGET_DEADLOCK_TIMEOUT, lookup)
            .await
            .expect("the lookup finishes")
            .expect("lookup");
        assert_eq!(
            disk.stats().n_hits - hits,
            touched,
            "it reads each slice itself"
        );
        assert!(
            (cache.lock().expect("tier chunk cache lock"))
                .disk_reads
                .is_empty(),
            "no read left registered"
        );
        let whole = TermIndex::new(root.clone(), String::new(), local, None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        assert_eq!(found(&runs), found(&whole));
    }

    #[tokio::test]
    async fn a_whole_read_landing_after_another_lookup_kept_the_slice_answers_with_that_copy() {
        // A whole read of a slice is in flight when another lookup keeps the
        // same slice whole in memory; then the read lands.
        //  - the read answers with the kept copy, which stays resident.
        // This test pins that a slice read twice at once is held once, not
        // once per lookup until its decode ends.
        let (local, root, _terms, _store) = two_layer_checked_index().await;
        let slice = &root.layers[0].slices[0];
        let hash = slice.content_hash;
        let (kept, _meta) = local.get(&slice_uri(&hash)).await.expect("slice");
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        slow.hold_reads_of(SLICE_URI_FRAGMENT);
        let index = ranged_index(&root, Arc::clone(&slow) as Arc<dyn StorageProvider>);
        let budget = FetchBudget::new(SLICE_FETCH_BUDGET_BYTES, SLICE_REQUESTS_AT_ONCE);
        let mut read = pin!(index.whole_slice(&hash, SliceSpan::of(slice).len, &budget));
        assert!(poll!(read.as_mut()).is_pending());
        assert_eq!(slow.in_flight(), 1, "the read is in flight");
        index
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .slices
            .replace(hash, ResidentSlice::Whole(kept.clone()));
        slow.release_reads();
        let (bytes, _held) = read.await.expect("whole slice");
        assert_eq!(bytes.as_ptr(), kept.as_ptr(), "answers with the kept copy");
        let resident = index
            .tier_chunks
            .lock()
            .expect("tier chunk cache lock")
            .slices
            .get(&hash);
        assert!(
            matches!(resident, Some(ResidentSlice::Whole(b)) if b.as_ptr() == kept.as_ptr()),
            "the kept copy stays resident"
        );
    }

    /// An index over `root` read through `storage`, with `disk` attached. It
    /// reads even small checked slices by range, and writes the slices it
    /// reads by range to `disk` in the background.
    fn disk_index(
        root: &Root,
        storage: Arc<dyn StorageProvider>,
        disk: &Arc<MetadataDiskCache>,
        cache: &TierChunkCache,
    ) -> TermIndex {
        TermIndex::new(root.clone(), String::new(), storage, Some(Arc::clone(disk)))
            .with_small_slice_bytes(NO_SMALL_SLICES)
            .with_tier_chunk_cache(Arc::clone(cache))
    }

    #[tokio::test]
    async fn a_slice_on_local_disk_is_read_by_range_from_there() {
        // A two-layer index whose slices are all in the local disk cache, every
        // term looked up.
        //  - no slice is read from the object store;
        //  - the answers equal whole-slice reads;
        //  - each slice is then read whole from disk in the background and
        //    kept, so the next lookup reads nothing from disk.
        // This test pins that a slice on disk is read from there by range, so a
        // lookup reads a few pieces of it, not the whole copy and its hash, and
        // that later lookups still read it from memory.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let asked: Vec<&str> = terms.iter().map(String::as_str).collect();
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        put_slices_on_disk(&root, &local, &disk, |_, bytes| bytes).await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let looked_up = disk_index(&root, slow.clone(), &disk, &cache)
            .runs_many(fid("body"), &asked)
            .await
            .expect("lookup");
        let whole = TermIndex::new(root.clone(), String::new(), local, None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        assert_eq!(found(&looked_up), found(&whole));
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            0,
            "no slice from the store"
        );
        promotions_settle(&cache).await;
        let slices = root.layers.iter().map(|l| l.slices.len()).sum::<usize>();
        assert_eq!(kept(&cache).await, (slices, 0), "every slice kept whole");
        let hits = disk.stats().n_hits;
        let again = disk_index(&root, slow.clone(), &disk, &cache)
            .runs_many(fid("body"), &asked)
            .await
            .expect("again");
        assert_eq!(found(&again), found(&whole));
        assert_eq!(disk.stats().n_hits, hits, "nothing read from disk");
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            0,
            "nothing from the store"
        );
    }

    #[tokio::test]
    async fn racing_lookups_of_a_slice_on_local_disk_each_read_only_its_pieces() {
        // Sixteen lookups of one term at once, its slices all in the local disk
        // cache and none in memory.
        //  - none reads a slice from the object store;
        //  - none holds a whole copy: each slice ends up resident as its block
        //    index, none whole;
        //  - every lookup answers as whole-slice reads do.
        // This test pins that lookups racing for a slice on disk read a few small
        // pieces each, never a whole copy each, which is what a shared whole
        // read used to bound. Background whole reads are off, so what is kept
        // is what the lookups read.
        const LOOKUPS: usize = 16;
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        put_slices_on_disk(&root, &local, &disk, |_, bytes| bytes).await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let index = disk_index(&root, slow.clone(), &disk, &cache).with_promote(Promote::Never);
        let asked = [terms[0].as_str()];
        let runs = join_all((0..LOOKUPS).map(|_| index.runs_many(fid("body"), &asked))).await;
        let whole = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None)
            .with_small_slice_bytes(u64::MAX)
            .runs_many(fid("body"), &asked)
            .await
            .expect("whole");
        for run in runs {
            assert_eq!(found(&run.expect("lookup")), found(&whole));
        }
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            0,
            "no slice from the store"
        );
        promotions_settle(&cache).await;
        let touched = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect::<HashSet<_>>()
            .len();
        assert_eq!(
            kept(&cache).await,
            (0, touched),
            "each slice resident as its block index"
        );
    }

    #[tokio::test]
    async fn a_slice_cut_short_on_local_disk_is_dropped() {
        // A two-layer index whose slices are in the local disk cache cut short
        // just past their block index, as a torn write leaves them; one term
        // looked up, background whole reads off, then another term.
        //  - the block read past the copy's end fails, so the copy is dropped
        //    from the disk cache and the read goes to the store; the answers
        //    equal sound ones;
        //  - the next lookup reads its blocks and runs from the store, a block
        //    and a run per slice, with no copy on disk left to fail.
        // This test pins that a short copy is dropped, not kept to fail every
        // lookup's disk read before its GET.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        put_slices_on_disk(&root, &local, &disk, |slice, mut bytes| {
            bytes.truncate(slice.index_end as usize);
            bytes
        })
        .await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let lookup = |term: &str| {
            let index = disk_index(&root, slow.clone(), &disk, &cache).with_promote(Promote::Never);
            let asked = [term.to_string()];
            async move {
                let asked: Vec<&str> = asked.iter().map(String::as_str).collect();
                index.runs_many(fid("body"), &asked).await.expect("lookup")
            }
        };
        let looked_up = lookup(&terms[0]).await;
        let sound = ranged_index(&root, Arc::clone(&local))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("sound");
        assert!(!found(&sound).concat().is_empty());
        assert_eq!(found(&looked_up), found(&sound));
        let touched: Vec<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect();
        assert!(
            touched.iter().all(|hash| !disk.contains(hash)),
            "every short copy dropped"
        );
        let from_store = slow.reads_of(SLICE_URI_FRAGMENT);
        lookup(&terms[3]).await;
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT) - from_store,
            WARM_RANGED_READS * touched.len(),
            "a block and a run per slice, from the store"
        );
    }

    #[tokio::test]
    async fn a_corrupt_slice_on_local_disk_is_read_again_from_the_store() {
        // A two-layer index whose slices are in the local disk cache with every
        // byte past their block index flipped; one term looked up.
        //  - each copy's block fails its crc, so the slice is read whole; the
        //    copy then fails its hash, so it is read from the store once and
        //    written back sound;
        //  - the answers equal those of sound slices.
        // This test pins that a bad copy on disk costs one whole read, never a
        // wrong answer.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        put_slices_on_disk(&root, &local, &disk, |slice, mut bytes| {
            for b in &mut bytes[slice.index_end as usize..] {
                *b ^= 1;
            }
            bytes
        })
        .await;
        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let looked_up = disk_index(&root, slow.clone(), &disk, &cache)
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("lookup");
        let sound = ranged_index(&root, Arc::clone(&local))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("sound");
        assert!(!found(&sound).concat().is_empty());
        assert_eq!(found(&looked_up), found(&sound));
        let touched: Vec<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect();
        assert_eq!(touched.len(), root.layers.len());
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            touched.len(),
            "one whole read from the store per slice"
        );
        for hash in &touched {
            let (stored, _) = local.get(&slice_uri(hash)).await.expect("slice");
            assert_eq!(
                disk.get(hash).await.map(Bytes::from),
                Some(stored),
                "written back"
            );
        }
    }

    #[tokio::test]
    async fn a_slice_read_by_range_is_written_to_disk_in_the_background() {
        // Three indexes sharing one tier chunk cache and one disk cache look up
        // one term in turn; the store fails the first whole read of each slice.
        //  - the first reads each slice by range, and its background whole
        //    reads fail, so nothing lands on disk;
        //  - the second reads by range again, and its background whole reads
        //    land on disk and in memory;
        //  - the third reads nothing from the store.
        // This test pins that disk and memory end up holding every slice a
        // lookup read, with no whole read on the query path.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let layers = root.layers.len();
        let faults = FaultStorage::wrap(Arc::clone(&local));
        faults.fail(FaultOp::Get, SLICE_URI_FRAGMENT, layers);
        let slow = SlowStorage::wrap(faults, Duration::ZERO);
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let cache = new_tier_chunk_cache();
        let lookup = || async {
            let index = disk_index(&root, slow.clone(), &disk, &cache);
            assert_eq!(index.promote, Promote::Disk);
            found(
                &index
                    .runs_many(fid("body"), &[terms[0].as_str()])
                    .await
                    .expect("lookup"),
            )
        };
        let touched: Vec<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect();
        let first = lookup().await;
        promotions_settle(&cache).await;
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            (COLD_RANGED_READS + 1) * layers
        );
        assert!(
            touched.iter().all(|h| !disk.contains(h)),
            "nothing on disk yet"
        );
        assert_eq!(lookup().await, first);
        promotions_settle(&cache).await;
        let written = (COLD_RANGED_READS + 1 + WARM_RANGED_READS + 1) * layers;
        assert_eq!(slow.reads_of(SLICE_URI_FRAGMENT), written);
        assert!(
            touched.iter().all(|h| disk.contains(h)),
            "every slice on disk"
        );
        assert_eq!(kept(&cache).await, (layers, 0), "every slice kept whole");
        assert_eq!(lookup().await, first);
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            written,
            "no slice from the store"
        );
    }

    #[tokio::test]
    async fn a_slice_read_by_range_waits_for_no_promotion_past_the_queue() {
        // A lookup with a disk cache attached while the table's background
        // queue already holds the whole resident budget.
        //  - the lookup reads each slice by range and queues no whole read, so
        //    none reaches disk;
        //  - once the queue is emptied, the next lookup writes them to disk.
        // This test pins the bound on background downloads, and that a skipped
        // slice is not marked unpromotable.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let layers = root.layers.len();
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let promotions = Arc::clone(&cache.lock().expect("tier chunk cache lock").promotions);
        {
            let mut queued = promotions.queued.lock().expect("lock");
            queued.slices.insert(
                ContentHash::of(b"queued"),
                RESIDENT_SLICE_BUDGET_BYTES as u64,
            );
            queued.bytes = RESIDENT_SLICE_BUDGET_BYTES as u64;
        }
        let lookup = || async {
            found(
                &disk_index(&root, slow.clone(), &disk, &cache)
                    .runs_many(fid("body"), &[terms[0].as_str()])
                    .await
                    .expect("lookup"),
            )
        };
        let first = lookup().await;
        {
            let queued = promotions.queued.lock().expect("lock");
            assert_eq!(
                (queued.slices.len(), queued.bytes),
                (1, RESIDENT_SLICE_BUDGET_BYTES as u64),
                "no whole read queued past the free room"
            );
        }
        *promotions.queued.lock().expect("lock") = Queued::default();
        promotions_settle(&cache).await;
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            COLD_RANGED_READS * layers
        );
        let touched: Vec<ContentHash> = root
            .slices_for_key(&fid("body").term_key(&terms[0]))
            .map(|s| s.content_hash)
            .collect();
        assert!(touched.iter().all(|h| !disk.contains(h)), "nothing queued");
        assert_eq!(lookup().await, first);
        promotions_settle(&cache).await;
        assert!(
            touched.iter().all(|h| disk.contains(h)),
            "promoted on the next read"
        );
    }

    #[tokio::test]
    async fn a_slice_failing_its_hash_in_the_background_is_not_promoted_again() {
        // One slice whose stored copy has its last byte flipped, far from the
        // first term's block and run, and a disk cache; the first term looked up
        // twice by indexes sharing one tier chunk cache.
        //  - the first lookup reads by range and answers right; its background
        //    whole read fails the hash, so nothing reaches disk and the slice is
        //    marked unpromotable;
        //  - the second reads by range again and starts no whole read.
        // This test pins that a slice corrupt outside a term's pieces costs one
        // whole download, not one per lookup.
        let (local, root, terms, _store) = one_slice_index(SEPARATED_TERMS).await;
        let hash = root.layers[0].slices[0].content_hash;
        let (stored, _) = local.get(&slice_uri(&hash)).await.expect("slice");
        let sound = ranged_index(&root, Arc::clone(&local))
            .runs_many(fid("body"), &[terms[0].as_str()])
            .await
            .expect("sound");
        let mut corrupt = stored.to_vec();
        *corrupt.last_mut().expect("a slice byte") ^= 1;
        local
            .put_overwrite(&slice_uri(&hash), Bytes::from(corrupt))
            .await
            .expect("corrupt the slice");
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let lookup = || async {
            let looked_up = disk_index(&root, slow.clone(), &disk, &cache)
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup");
            promotions_settle(&cache).await;
            found(&looked_up)
        };
        assert_eq!(lookup().await, found(&sound));
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            COLD_RANGED_READS + 1,
            "ranged reads and one whole read"
        );
        assert!(!disk.contains(&hash), "nothing on disk");
        let unpromotable = cache
            .lock()
            .expect("tier chunk cache lock")
            .unpromotable
            .get(&hash)
            .is_some();
        assert!(unpromotable, "marked unpromotable");
        assert_eq!(lookup().await, found(&sound));
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            COLD_RANGED_READS + 1 + WARM_RANGED_READS,
            "no whole read again"
        );
    }

    #[tokio::test]
    async fn a_slice_larger_than_the_disk_cache_is_not_promoted_again() {
        // Two indexes sharing one tier chunk cache, and a disk cache too small
        // for any slice, look up one term in turn.
        //  - the first lookup's background reads read each slice whole; the
        //    disk refuses it, and it is kept in memory;
        //  - once memory drops those, the second lookup reads by range and
        //    starts no whole read again.
        // This test pins that a slice that can never fit costs one whole read,
        // not one per lookup.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), TINY_DISK_CACHE_BYTES, None)
            .expect("cache");
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        let cache = new_tier_chunk_cache();
        let lookup = || async {
            found(
                &disk_index(&root, slow.clone(), &disk, &cache)
                    .runs_many(fid("body"), &[terms[0].as_str()])
                    .await
                    .expect("lookup"),
            )
        };
        let first = lookup().await;
        promotions_settle(&cache).await;
        let layers = root.layers.len();
        let refused = slow.reads_of(SLICE_URI_FRAGMENT);
        assert_eq!(refused, (COLD_RANGED_READS + 1) * layers);
        assert_eq!(kept(&cache).await, (layers, 0), "kept in memory");
        cache.lock().expect("tier chunk cache lock").slices =
            Resident::new(RESIDENT_SLICE_BUDGET_BYTES, ResidentSlice::weight);
        assert_eq!(lookup().await, first);
        promotions_settle(&cache).await;
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            refused + COLD_RANGED_READS * layers,
            "no whole read again"
        );
    }

    #[tokio::test]
    async fn background_promotions_read_a_few_slices_whole_at_once() {
        // More slices than may be read whole in the background at once, each
        // queued for the local disk cache, on storage that holds every slice
        // read open.
        //  - while held, only the cap's worth of whole reads start;
        //  - once released, the rest are read too and every slice lands on disk.
        // This test pins the cap on background whole reads, which the queue's
        // byte bound alone would not hold.
        let (local, root, _terms, _store) = two_layer_checked_index().await;
        let slices: HashMap<ContentHash, Option<u64>> = root
            .layers
            .iter()
            .flat_map(|l| &l.slices)
            .map(|slice| (slice.content_hash, SliceSpan::of(slice).len))
            .collect();
        assert!(
            slices.len() > SLICE_PROMOTION_CONCURRENCY,
            "{} slices",
            slices.len()
        );
        let dir = TempDir::new().expect("cache dir");
        let disk = MetadataDiskCache::new(dir.path().to_path_buf(), DISK_CACHE_BYTES, None)
            .expect("cache");
        let slow = SlowStorage::wrap(local, Duration::ZERO);
        slow.hold_reads_of(SLICE_URI_FRAGMENT);
        let cache = new_tier_chunk_cache();
        let index = disk_index(&root, slow.clone(), &disk, &cache);
        assert_eq!(index.promote, Promote::Disk);
        for (hash, len) in &slices {
            index.promote_slice(hash, *len, false);
        }
        for _ in 0..PROMOTION_WAIT_POLLS {
            if slow.in_flight() >= SLICE_PROMOTION_CONCURRENCY {
                break;
            }
            sleep(PROMOTION_WAIT_POLL).await;
        }
        // Give any whole read past the cap the chance to start.
        sleep(PROMOTION_WAIT_POLL).await;
        assert_eq!(
            slow.in_flight(),
            SLICE_PROMOTION_CONCURRENCY,
            "whole reads in flight"
        );
        assert_eq!(
            slow.reads_of(SLICE_URI_FRAGMENT),
            SLICE_PROMOTION_CONCURRENCY
        );
        slow.release_reads();
        promotions_settle(&cache).await;
        assert_eq!(slow.reads_of(SLICE_URI_FRAGMENT), slices.len());
        assert!(
            slices.keys().all(|hash| disk.contains(hash)),
            "every slice on disk"
        );
    }

    #[tokio::test]
    async fn a_promotion_failing_on_storage_is_tried_again() {
        // Four indexes sharing one tier chunk cache, promoting reused slices,
        // look up one term in turn; the store fails the first whole read of
        // each slice.
        //  - the second lookup's promotions fail, and no slice is kept whole;
        //  - the third lookup's promotions run again and land, so each slice
        //    is kept whole;
        //  - every lookup answers the same.
        // This test pins that a transient error does not leave a slice read by
        // range for good.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        let faults = FaultStorage::wrap(Arc::clone(&local));
        faults.fail(FaultOp::Get, SLICE_URI_FRAGMENT, root.layers.len());
        let cache = new_tier_chunk_cache();
        let lookup = || async {
            ranged_index(&root, Arc::clone(&faults) as Arc<dyn StorageProvider>)
                .with_promote(Promote::Resident)
                .with_tier_chunk_cache(Arc::clone(&cache))
                .runs_many(fid("body"), &[terms[0].as_str()])
                .await
                .expect("lookup")
        };
        let first = found(&lookup().await);
        assert_eq!(found(&lookup().await), first);
        promotions_settle(&cache).await;
        assert_eq!(
            kept(&cache).await.0,
            0,
            "the failed promotions kept nothing"
        );
        assert_eq!(found(&lookup().await), first);
        promotions_settle(&cache).await;
        assert_eq!(
            kept(&cache).await.0,
            root.layers.len(),
            "each slice kept whole on the next reuse"
        );
        assert_eq!(found(&lookup().await), first);
    }

    /// A batched lookup answers exactly what one-by-one lookups do (runs
    /// concatenated across layers in layer order, absent terms empty, a
    /// repeated term answered twice), while reading each slice's block index
    /// once and many slices at a time. Looked up one by one, a query over many
    /// keys waited on one whole-slice fetch per key in series.
    #[tokio::test]
    async fn batched_postings_match_single_lookups_and_fetch_slices_together() {
        // The delta holds every third term again, so those runs span both
        // layers.
        let (local, root, terms, _store) = two_layer_checked_index().await;
        assert_eq!(root.layers.len(), 2);

        // Interleave the terms so neighbours in the ask sit in different
        // slices, and add an absent term and a repeat.
        let mut asked: Vec<&str> = terms.iter().step_by(2).map(String::as_str).collect();
        asked.extend(terms.iter().skip(1).step_by(2).map(String::as_str));
        asked.push("absent");
        asked.push(terms[0].as_str());

        let slow = SlowStorage::wrap(Arc::clone(&local), SLOW_GET_DELAY);
        let batched_index = ranged_index(&root, slow.clone());
        let batched = batched_index
            .runs_many(fid("body"), &asked)
            .await
            .expect("batched");
        let single_index = TermIndex::new(root.clone(), String::new(), Arc::clone(&local), None);
        for (term, runs) in asked.iter().zip(&batched) {
            let one = single_index
                .postings(fid("body"), term)
                .await
                .expect("single");
            assert_eq!(
                postings_of(runs).cloned().collect::<Vec<_>>(),
                one,
                "{term}"
            );
        }
        let spans_both = batched_index
            .postings(fid("body"), &terms[0])
            .await
            .expect("ok");
        assert_eq!(
            spans_both.iter().map(|p| p.df).collect::<Vec<_>>(),
            vec![2, 5],
            "base posting first, then the delta's"
        );
        assert!(batched[asked.len() - 2].is_empty(), "absent term");

        let needed: HashSet<ContentHash> = asked
            .iter()
            .flat_map(|t| {
                root.slices_for_key(&fid("body").term_key(t))
                    .map(|r| r.content_hash)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert!(
            needed.len() > WHOLE_SLICES_AT_ONCE,
            "test spans many slices"
        );
        // Per needed slice: one request for its header and block index, one for
        // its blocks, and one for its runs unless only the absent term falls in
        // it. Never the index again per term, never a request per term.
        let (fewest, most) = (2 * needed.len(), COLD_RANGED_READS * needed.len());
        assert!(
            (fewest..=most).contains(&slow.reads()),
            "{} reads for {} slices",
            slow.reads(),
            needed.len()
        );
        assert!(
            slow.max_objects_in_flight_of(SLICE_URI_FRAGMENT) > WHOLE_SLICES_AT_ONCE,
            "slices are read together, more of them than whole reads allow"
        );
        assert!(slow.max_objects_in_flight_of(SLICE_URI_FRAGMENT) <= SLICE_LOOKUP_CONCURRENCY);
    }

    /// Random keys share almost no prefix, so front-coding keeps nearly all
    /// of each key and the dictionary is most of a slice. Slices are cut by
    /// their measured size, so they still land at the target rather than
    /// at the multiple of it a fixed per-key guess produced.
    #[test]
    fn random_keys_cut_slices_at_the_target_size() {
        let dir = TempDir::new().expect("tempdir");
        let keys: Vec<String> = (0..RANDOM_KEYS as u64)
            .map(|i| {
                let hex = ContentHash::of(&i.to_le_bytes()).to_hex();
                hex[..RANDOM_KEY_HEX_DIGITS].to_owned()
            })
            .collect();
        let terms: Vec<(&str, &str, u64)> =
            keys.iter().map(|k| ("record_key", k.as_str(), 1)).collect();
        let policy = BuildPolicy {
            slice_target_bytes: RANDOM_SLICE_TARGET_BYTES,
            ..BuildPolicy::default()
        };
        let built = build(&[contribution(&dir, 1, &terms)], &policy).expect("build");
        let slices = &built.root.layers[0].slices;
        assert!(slices.len() > 2, "the keys fill several slices");
        // Every slice but the last was cut when the next term would not
        // fit, so it is within one term of the target, above or below.
        let bytes_by_hash = |s: &SliceRef| {
            bytes_of(
                &built
                    .slices
                    .iter()
                    .find(|(h, _)| *h == s.content_hash)
                    .expect("slice bytes")
                    .1,
            )
            .len()
        };
        for s in &slices[..slices.len() - 1] {
            let len = bytes_by_hash(s);
            assert!(
                len <= RANDOM_SLICE_TARGET_BYTES + RANDOM_SLICE_TOLERANCE_BYTES,
                "slice of {len} bytes overshoots the {RANDOM_SLICE_TARGET_BYTES}-byte target"
            );
            assert!(
                len >= RANDOM_SLICE_TARGET_BYTES - RANDOM_SLICE_TOLERANCE_BYTES,
                "slice of {len} bytes was cut well short of the target"
            );
        }
    }

    /// The slice objects under `dir`, by name.
    fn slice_objects(dir: &Path) -> HashSet<String> {
        fs::read_dir(dir.join(STORAGE_PREFIX))
            .map(|entries| {
                entries
                    .map(|e| {
                        e.expect("dir entry")
                            .file_name()
                            .to_string_lossy()
                            .into_owned()
                    })
                    .filter(|name| name.starts_with("slice-"))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Superfile ids whose postings for `term` the root names, in order.
    async fn posted_superfiles(
        root: &Root,
        storage: &Arc<dyn StorageProvider>,
        term: &str,
    ) -> Vec<Uuid> {
        let index = TermIndex::new(root.clone(), String::new(), Arc::clone(storage), None);
        index
            .postings(fid("body"), term)
            .await
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .collect()
    }

    /// A local store with one base layer over superfile 1.
    async fn store_with_base(
        dir: &TempDir,
        policy: &BuildPolicy,
    ) -> (TempDir, Arc<dyn StorageProvider>, Root) {
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let built =
            build(&[contribution(dir, 1, &[("body", "shared", 2)])], policy).expect("build");
        let root = built.root.clone();
        write_built(&local, built).await.expect("write base");
        (store_dir, local, root)
    }

    /// Terms a large commit holds beyond the shared one and its own: enough
    /// to make its layer tens of times a small commit's, about two
    /// levels up.
    const LARGE_COMMIT_TERMS: usize = 200;
    /// Commits in a stream of mixed sizes: past the fan-out squared, so the
    /// folds fold again.
    const MIXED_COMMITS: u128 = 80;
    /// A slice target below any slice's size, so the bound on what a commit
    /// folds refuses every run.
    const TINY_SLICE_TARGET_BYTES: usize = 64;

    /// Commit ids beyond any stream's, for a reserved layer's superfile.
    const RESERVED_ID: u128 = 99;

    /// Append superfile `id`'s delta to `root` through `storage` and read
    /// back the root it published: every commit holds `shared` and its own
    /// term, and a large one [`LARGE_COMMIT_TERMS`] more of its own.
    async fn commit_delta(
        dir: &TempDir,
        storage: &Arc<dyn StorageProvider>,
        root: Root,
        id: u128,
        large: bool,
        policy: &BuildPolicy,
    ) -> Root {
        let own = format!("own{id}");
        let extra: Vec<String> = match large {
            true => (0..LARGE_COMMIT_TERMS)
                .map(|t| format!("big{id}x{t}"))
                .collect(),
            false => Vec::new(),
        };
        let mut terms: Vec<(&str, &str, u64)> =
            vec![("body", "shared", 2), ("body", own.as_str(), 1)];
        terms.extend(extra.iter().map(|t| ("body", t.as_str(), 1)));
        let reference = append_delta(
            storage,
            Some(root),
            &[contribution(dir, id, &terms)],
            policy,
            None,
        )
        .await
        .expect("append");
        load_root(storage.as_ref(), &reference).await.expect("root")
    }

    /// The most layers a root folded to rest can hold, as the fold
    /// guarantees it: fewer than the fan-out in each level group beneath the
    /// newest layer, and each group's largest level more than
    /// [`FOLD_LEVEL_SPAN`] below the one before, so no more groups than the
    /// span fits into the levels the layers cover. One layer per commit,
    /// what appending alone leaves, is far past it.
    fn folded_count_bound(root: &Root) -> usize {
        let (lowest, highest) = root
            .layers
            .iter()
            .map(layer_level)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), level| {
                (lo.min(level), hi.max(level))
            });
        let groups = ((highest - lowest) / FOLD_LEVEL_SPAN).floor() as usize + 1;
        (FOLD_FAN_OUT - 1) * groups + 1
    }

    /// `root` routes every term as appending alone would have: `shared` to
    /// superfiles `1..=last` in commit order, each commit's own term to that
    /// commit alone.
    async fn assert_routes_every_commit(
        root: &Root,
        storage: &Arc<dyn StorageProvider>,
        last: u128,
    ) {
        assert_eq!(
            root.superfiles.len(),
            last as usize,
            "ordinals are untouched"
        );
        let expected: Vec<Uuid> = (1..=last).map(Uuid::from_u128).collect();
        assert_eq!(
            posted_superfiles(root, storage, "shared").await,
            expected,
            "a term in every commit routes to every superfile in commit order"
        );
        for id in 2..=last {
            assert_eq!(
                posted_superfiles(root, storage, &format!("own{id}")).await,
                [Uuid::from_u128(id)],
                "a term of one commit routes to that superfile alone"
            );
        }
    }

    /// A stream of like-sized delta commits folds its layers as they pile
    /// up, so the root holds a logarithmic number of them rather than one
    /// per commit, and every term still routes to exactly the superfiles
    /// that hold it, in commit order. Folds happen at the fan-out, so the
    /// count is checked just before and just after one.
    #[tokio::test]
    async fn delta_commits_fold_their_layers_and_route_the_same() {
        /// Enough commits for a fold of folds: past the fan-out squared.
        const COMMITS: u128 = (FOLD_FAN_OUT * FOLD_FAN_OUT + 3) as u128;
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let mut root = base;
        let mut layers_before_first_fold = 0;
        for id in 2..=COMMITS {
            root = commit_delta(&dir, &local, root, id, false, &policy).await;
            let appended = id as usize; // layers so far: the base plus the deltas
            if appended == FOLD_FAN_OUT {
                layers_before_first_fold = root.layers.len();
            }
            if appended == FOLD_FAN_OUT + 1 {
                assert_eq!(
                    layers_before_first_fold, FOLD_FAN_OUT,
                    "nothing folds before a run of the fan-out lies beneath the newest layer"
                );
                assert_eq!(
                    root.layers.len(),
                    2,
                    "the first run folds into one layer beneath the newest"
                );
            }
        }
        assert!(
            root.layers.len() <= folded_count_bound(&root),
            "{COMMITS} commits left {} layers",
            root.layers.len()
        );
        assert_routes_every_commit(&root, &local, COMMITS).await;
    }

    /// A stream of commits of mixed sizes folds as a uniform one does:
    /// small and large commits alternating, and one large commit in four,
    /// each keep the root to a few layers per level, where folding only
    /// runs of like-sized neighbours left one layer per commit.
    #[tokio::test]
    async fn mixed_commit_sizes_fold_as_uniform_ones_do() {
        /// One large commit in this many, for each stream.
        const LARGE_EVERY: [u128; 2] = [2, 4];
        for every in LARGE_EVERY {
            let dir = TempDir::new().expect("tempdir");
            let policy = BuildPolicy::default();
            let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
            let mut root = base;
            for id in 2..=MIXED_COMMITS {
                let large = id % every == 0;
                root = commit_delta(&dir, &local, root, id, large, &policy).await;
            }
            assert!(
                root.layers.len() <= folded_count_bound(&root),
                "one large commit in {every}: {MIXED_COMMITS} commits left {} layers, past {}",
                root.layers.len(),
                folded_count_bound(&root)
            );
            assert_routes_every_commit(&root, &local, MIXED_COMMITS).await;
        }
    }

    /// A run whose bytes pass one slice of the build's target size is not
    /// folded at commit: the commit appends its layer as it did before
    /// folding, and the run is left for optimize's rebuild.
    #[tokio::test]
    async fn a_run_past_one_slice_is_left_for_optimize() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: TINY_SLICE_TARGET_BYTES,
            ..BuildPolicy::default()
        };
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let mut root = base;
        let commits = (2 * FOLD_FAN_OUT) as u128;
        for id in 2..=commits {
            root = commit_delta(&dir, &local, root, id, false, &policy).await;
        }
        assert_eq!(
            root.layers.len(),
            commits as usize,
            "no run fits one slice, so every commit keeps its layer"
        );
        assert_routes_every_commit(&root, &local, commits).await;
    }

    /// The superfile the optimize-fold test treats as removed: one whose
    /// layer is in the run the fold rewrites.
    const REMOVED_ID: u128 = 3;

    /// Optimize folds a run a commit left for being past one slice, and
    /// drops the postings of a superfile no longer live from the layers it
    /// rewrites. Ordinals are untouched, so every other term routes as it
    /// did. A run past the bound it is given is left as it is.
    #[tokio::test]
    async fn optimize_folds_the_runs_commits_leave_and_drops_removed_superfiles() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: TINY_SLICE_TARGET_BYTES,
            ..BuildPolicy::default()
        };
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let mut root = base;
        let commits = FOLD_FAN_OUT as u128;
        for id in 2..=commits {
            root = commit_delta(&dir, &local, root, id, false, &policy).await;
        }
        assert_eq!(root.layers.len(), FOLD_FAN_OUT, "no commit folded");
        let run_bytes = root_bytes(&root);
        let removed = Uuid::from_u128(REMOVED_ID);
        let live: HashSet<Uuid> = root
            .superfiles
            .iter()
            .copied()
            .filter(|id| *id != removed)
            .collect();
        assert!(
            plan_fold_at_optimize(&root, &live, 1, budget_for(FOLD_FAN_OUT), false, None).is_none(),
            "a run past the byte bound waits"
        );
        let fold = plan_fold_at_optimize(
            &root,
            &live,
            run_bytes,
            budget_for(FOLD_FAN_OUT),
            false,
            None,
        )
        .expect("a fold is due");
        let listed = root.superfiles.clone();

        let root = fold_at_optimize(&local, &root, fold, &policy, &FoldIo::default(), None)
            .await
            .expect("fold");

        assert_eq!(root.layers.len(), 1, "the run folds into one layer");
        assert!(
            plan_fold_at_optimize(
                &root,
                &live,
                run_bytes,
                budget_for(FOLD_FAN_OUT),
                false,
                None
            )
            .is_none()
        );
        assert_eq!(root.superfiles, listed, "ordinals are untouched");
        let expected: Vec<Uuid> = (1..=commits)
            .map(Uuid::from_u128)
            .filter(|id| *id != removed)
            .collect();
        assert_eq!(
            posted_superfiles(&root, &local, "shared").await,
            expected,
            "a term in every commit routes to every live superfile in commit order"
        );
        assert!(
            posted_superfiles(&root, &local, &format!("own{REMOVED_ID}"))
                .await
                .is_empty(),
            "the removed superfile's postings are dropped"
        );
        for id in (2..=commits).filter(|&id| id != REMOVED_ID) {
            assert_eq!(
                posted_superfiles(&root, &local, &format!("own{id}")).await,
                [Uuid::from_u128(id)],
                "a term of one commit routes to that superfile alone"
            );
        }
    }

    /// Superfiles the renumbering test keeps live: fewer than half of the
    /// fan-out's commits, so at least half the root's list is dead.
    const LIVE_AFTER_REMOVALS: u128 = 3;

    /// Once at least half of the root's list is dead, optimize folds every
    /// layer into one and numbers the live superfiles afresh, so the list
    /// shrinks to them and every live term routes as before. An index past
    /// the byte bound is neither renumbered nor folded.
    #[tokio::test]
    async fn optimize_renumbers_a_mostly_dead_root_into_one_layer() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: TINY_SLICE_TARGET_BYTES,
            ..BuildPolicy::default()
        };
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let mut root = base;
        let commits = FOLD_FAN_OUT as u128;
        for id in 2..=commits {
            root = commit_delta(&dir, &local, root, id, false, &policy).await;
        }
        let index_bytes = root_bytes(&root);
        let kept: Vec<Uuid> = (1..=LIVE_AFTER_REMOVALS).map(Uuid::from_u128).collect();
        let live: HashSet<Uuid> = kept.iter().copied().collect();
        assert!(
            plan_fold_at_optimize(&root, &live, 1, budget_for(FOLD_FAN_OUT), true, None).is_none(),
            "an index past the byte bound is neither renumbered nor folded"
        );
        let run = plan_fold_at_optimize(
            &root,
            &live,
            index_bytes,
            budget_for(FOLD_FAN_OUT),
            false,
            None,
        )
        .expect("a run is due");
        assert!(
            !run.renumbers(),
            "without leave to renumber, the run folds alone"
        );
        let fold = plan_fold_at_optimize(
            &root,
            &live,
            index_bytes,
            budget_for(FOLD_FAN_OUT),
            true,
            None,
        )
        .expect("a fold is due");
        assert!(fold.renumbers());
        assert_eq!(
            fold.superfiles(),
            &kept[..],
            "the live superfiles, in order"
        );

        let root = fold_at_optimize(&local, &root, fold, &policy, &FoldIo::default(), None)
            .await
            .expect("fold");

        assert_eq!(root.layers.len(), 1, "every layer folds into one");
        assert_eq!(
            root.superfiles, kept,
            "the list holds the live superfiles alone"
        );
        assert!(
            plan_fold_at_optimize(
                &root,
                &live,
                index_bytes,
                budget_for(FOLD_FAN_OUT),
                true,
                None
            )
            .is_none()
        );
        assert_eq!(posted_superfiles(&root, &local, "shared").await, kept);
        for id in 2..=commits {
            let expected: Vec<Uuid> = match id <= LIVE_AFTER_REMOVALS {
                true => vec![Uuid::from_u128(id)],
                false => Vec::new(),
            };
            assert_eq!(
                posted_superfiles(&root, &local, &format!("own{id}")).await,
                expected,
                "a live commit's term routes to it alone; a removed one's is dropped"
            );
        }
    }

    /// `check_objects` finds every object a root names and fills in the
    /// slice lengths a root written before they were recorded lacks, asking
    /// again only about those; an object gone from storage makes the root
    /// missing.
    #[tokio::test]
    async fn check_objects_fills_in_slice_lengths_and_finds_a_missing_object() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, base) = store_with_base(&dir, &policy).await;
        let root = commit_delta(&dir, &local, base, 2, false, &policy).await;
        let seen = Mutex::new(HashSet::new());
        let mut unsized_root = root.clone();
        for slice in unsized_root
            .layers
            .iter_mut()
            .flat_map(|layer| &mut layer.slices)
        {
            slice.len = 0;
        }
        assert_eq!(
            check_all_objects(&local, &mut unsized_root, &seen)
                .await
                .expect("check"),
            RootObjects::Present { sized: true }
        );
        assert_eq!(unsized_root, root, "each length is the slice's on storage");
        let mut sized_root = root.clone();
        assert_eq!(
            check_all_objects(&local, &mut sized_root, &seen)
                .await
                .expect("check"),
            RootObjects::Present { sized: false }
        );

        let slice = &root.layers[0].slices[0];
        fs::remove_file(store_dir.path().join(slice_uri(&slice.content_hash))).expect("remove");
        let mut root = root.clone();
        assert_eq!(
            check_all_objects(&local, &mut root, &Mutex::new(HashSet::new()))
                .await
                .expect("check"),
            RootObjects::Missing
        );
    }

    /// A slice lost past the first of its layer makes the root missing,
    /// whether a listing or one request per object finds it.
    #[tokio::test]
    async fn check_objects_finds_a_lost_slice_past_a_layers_first() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: 64,
            ..BuildPolicy::default()
        };
        let (store_dir, local, base) = store_with_base(&dir, &policy).await;
        let root = commit_delta(&dir, &local, base, 2, false, &policy).await;
        let layer = root
            .layers
            .iter()
            .find(|layer| layer.slices.len() > 1)
            .expect("a layer of several slices");
        let live: HashSet<Uuid> = root.superfiles.iter().copied().collect();
        let listed = list_objects(&local).await.expect("list");
        assert!(listed.contains_key(&slice_uri(&layer.slices[0].content_hash)));
        for list_min in [0, usize::MAX] {
            let mut checked = root.clone();
            let present = check_objects_listing_past(
                &local,
                &mut checked,
                &Mutex::new(HashSet::new()),
                &live,
                list_min,
            )
            .await
            .expect("check");
            assert!(
                matches!(present, RootObjects::Present { .. }),
                "list_min {list_min}"
            );
        }
        let last = layer.slices.last().expect("slice");
        fs::remove_file(store_dir.path().join(slice_uri(&last.content_hash))).expect("remove");
        for list_min in [0, usize::MAX] {
            let mut checked = root.clone();
            assert_eq!(
                check_objects_listing_past(
                    &local,
                    &mut checked,
                    &Mutex::new(HashSet::new()),
                    &live,
                    list_min,
                )
                .await
                .expect("check"),
                RootObjects::Missing,
                "list_min {list_min}"
            );
        }
    }

    /// A one-slice layer, told apart by `tag`.
    fn tagged_layer(tag: u8) -> Layer {
        Layer {
            base: 0,
            ordinals: None,
            slices: vec![format::SliceRef {
                first_key: vec![tag],
                last_key: vec![tag],
                content_hash: ContentHash::of(&[tag]),
                tier: None,
                len: 0,
                index_end: 0,
            }],
        }
    }

    /// A layer of one slice of `bytes`, for the fold-run tests.
    fn sized_layer(bytes: u64) -> Layer {
        Layer {
            base: 0,
            ordinals: None,
            slices: vec![format::SliceRef {
                first_key: vec![0],
                last_key: vec![0],
                content_hash: ContentHash::of(&bytes.to_le_bytes()),
                tier: None,
                len: bytes,
                index_end: 0,
            }],
        }
    }

    /// [`check_objects`] with every superfile of the root live, as a root
    /// before any compaction has them.
    async fn check_all_objects(
        storage: &Arc<dyn StorageProvider>,
        root: &mut Root,
        seen: &Mutex<HashSet<ContentHash>>,
    ) -> Result<RootObjects, TermIndexError> {
        let live: HashSet<Uuid> = root.superfiles.iter().copied().collect();
        check_objects(storage, root, seen, &live).await
    }

    /// A layer whose every ordinal the fold drops is left unread; one with
    /// a live ordinal, or no recorded range, is merged; the merged layer's
    /// range is the inputs' through the renumbering.
    #[test]
    fn a_fold_skips_a_layer_whose_ordinals_it_all_drops() {
        let layer = |ordinals: Option<Range<u32>>| Layer {
            base: 0,
            slices: Vec::new(),
            ordinals,
        };
        // Ordinals 0..4 die; 4..6 survive as 0..2.
        let renumbering = [None, None, None, None, Some(0), Some(1)];
        assert!(!layer_keeps_postings(&layer(Some(0..4)), &renumbering));
        assert!(layer_keeps_postings(&layer(Some(3..5)), &renumbering));
        assert!(layer_keeps_postings(&layer(None), &renumbering));
        assert_eq!(
            merged_ordinals(&[layer(Some(3..5)), layer(Some(5..6))], &renumbering),
            Some(0..2)
        );
        assert_eq!(
            merged_ordinals(&[layer(Some(0..2))], &renumbering),
            Some(0..0)
        );
        assert_eq!(
            merged_ordinals(&[layer(None), layer(Some(4..6))], &renumbering),
            None,
            "an input of unknown range leaves the fold's unknown"
        );
    }

    /// A whole layer of at least a slice holding at least half of what the
    /// fold keeps moves to its new place without a read or a write:
    /// optimize hands it back with its slices as they were, over a store
    /// that holds nothing. A layer that loses a posting, is shifted
    /// unevenly, or is small beside the rest is merged, which the empty
    /// store cannot serve.
    #[tokio::test]
    async fn an_optimize_fold_moves_a_whole_layer_that_is_most_of_what_it_keeps() {
        let dir = TempDir::new().expect("tempdir");
        let empty: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let policy = BuildPolicy::default();
        let layer = |bytes: u64, base: u32, ordinals: Range<u32>| Layer {
            base,
            ordinals: Some(ordinals),
            ..sized_layer(bytes)
        };
        let ids: Vec<Uuid> = (1..=7).map(Uuid::from_u128).collect();
        let root = |layers: Vec<Layer>| Root {
            superfiles: ids.clone(),
            id_mins: (1..=7).collect(),
            layers,
        };
        // Superfiles 0..4 are replaced; 4..7 survive as 0..3.
        let fold = || OptimizeFold {
            run: 0..2,
            ordinals: vec![None, None, None, None, Some(0), Some(1), Some(2)],
            superfiles: ids[4..].to_vec(),
            id_mins: (5..=7).collect(),
            renumbers: true,
            ranges: 1,
        };
        // Sizes in slices of the policy's target: a layer under one slice
        // is merged whatever its share.
        let slice = policy.slice_target_bytes as u64;
        let dead = layer(slice, 0, 0..4);
        let whole = layer(10 * slice, 4, 4..7);

        let folded = fold_at_optimize(
            &empty,
            &root(vec![dead.clone(), whole.clone()]),
            fold(),
            &policy,
            &FoldIo::default(),
            None,
        )
        .await
        .expect("a whole layer moves without the store");
        assert_eq!(
            folded.layers.len(),
            1,
            "the dead layer is dropped, the whole one moved"
        );
        assert_eq!(
            folded.layers[0].slices, whole.slices,
            "the slices are the layer's own"
        );
        assert_eq!(
            (folded.layers[0].base, folded.layers[0].ordinals.clone()),
            (0, Some(0..3))
        );
        assert_eq!(folded.superfiles, ids[4..]);

        // A whole layer small beside a partial one is merged with it: here
        // a merge, which the empty store fails.
        let partial = layer(30 * slice, 3, 3..7);
        let mut three = fold();
        three.run = 0..3;
        assert!(
            fold_at_optimize(
                &empty,
                &root(vec![dead.clone(), whole.clone(), partial]),
                three,
                &policy,
                &FoldIo::default(),
                None
            )
            .await
            .is_err()
        );
        // A posting dropped from the large layer: a merge as well.
        let mut dropped = fold();
        dropped.ordinals = vec![None, None, None, None, Some(0), None, Some(1)];
        dropped.superfiles = vec![ids[4], ids[6]];
        dropped.id_mins = vec![5, 7];
        assert!(
            fold_at_optimize(
                &empty,
                &root(vec![dead, whole]),
                dropped,
                &policy,
                &FoldIo::default(),
                None
            )
            .await
            .is_err()
        );

        // The shift alone: a layer whose stored ordinals count from behind
        // its range moves its base by the same shift, and one that would
        // fall below zero does not move.
        let behind = layer(slice, 2, 4..7);
        let renumbering = [None, None, None, None, Some(0), Some(1), Some(2)];
        assert_eq!(shifted_whole(&behind, &renumbering), None);
        let by_one = [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)];
        assert_eq!(shifted_whole(&behind, &by_one), Some((1, 3..6)));
        let uneven = [None, None, None, None, Some(0), Some(2), Some(3)];
        assert_eq!(shifted_whole(&layer(slice, 4, 4..7), &uneven), None);
    }

    /// Each of `layers` as a fold reads it.
    fn read_costs(layers: &[Layer]) -> Vec<FoldCost> {
        costs_of(&layers.iter().map(layer_bytes).collect::<Vec<_>>())
    }

    /// Costs of layers of `sizes` bytes, every one read.
    fn costs_of(sizes: &[u64]) -> Vec<FoldCost> {
        sizes
            .iter()
            .map(|&bytes| FoldCost { bytes, read: true })
            .collect()
    }

    #[test]
    fn an_optimize_fold_takes_a_whole_level_where_a_commit_fold_takes_eight() {
        // Fifty-two layers of one size level, as a commit-heavy table leaves
        // behind: a commit's fold takes the first eight; optimize takes them
        // all while the bytes and layers allow, and fewer once they don't.
        let layers: Vec<Layer> = (0..52).map(|_| sized_layer(1 << 20)).collect();
        let costs = read_costs(&layers);
        assert_eq!(fold_run(&layers, 1 << 40), Some(0..FOLD_FAN_OUT));
        assert_eq!(fold_window(&costs, usize::MAX, 1 << 40), Some(0..52));
        // A bound of twenty layers' bytes, or of twenty layers: the run stops there.
        assert_eq!(fold_window(&costs, usize::MAX, 20 << 20), Some(0..20));
        assert_eq!(fold_window(&costs, 20, 1 << 40), Some(0..20));
        // Fewer than a fan-out's worth within the bound: nothing to fold here.
        assert_eq!(fold_window(&costs, usize::MAX, 3 << 20), None);
        // Two size levels: the small layers fold among themselves first.
        let mut mixed: Vec<Layer> = (0..10).map(|_| sized_layer(1 << 30)).collect();
        mixed.extend((0..10).map(|_| sized_layer(1 << 10)));
        assert_eq!(
            fold_window(&read_costs(&mixed), usize::MAX, 1 << 40),
            Some(10..20)
        );
    }

    /// A budget that holds a fold of `layers` layers in one key range.
    fn budget_for(layers: usize) -> FoldBudget {
        FoldBudget {
            memory_bytes: FoldBudget::fold_bytes(layers, 1),
            ranges: 1,
            cache_bytes: u64::MAX,
            cursors: usize::MAX,
        }
    }

    /// Folds `sizes` the way optimize's passes would, one window at a time,
    /// and returns the layers left and the bytes read.
    fn fold_sizes(mut sizes: Vec<u64>, max_layers: usize) -> (Vec<u64>, u64) {
        let mut read = 0u64;
        loop {
            let Some(run) = fold_window(&costs_of(&sizes), max_layers, u64::MAX) else {
                return (sizes, read);
            };
            let merged: u64 = sizes[run.clone()].iter().sum();
            read += merged;
            sizes.splice(run, [merged]);
        }
    }

    /// Layers of a 100B-row load fold in a few rounds to fewer than the
    /// fan-out, each byte read at most three times, whether they start as
    /// the load left them or as one large layer then seven small ones.
    #[test]
    fn optimize_folds_a_large_index_to_a_few_layers_in_a_few_rounds() {
        const SMALL: u64 = 107_000_000;
        let loaded = vec![SMALL; 11_209];
        let total: u64 = loaded.iter().sum();
        let (left, read) = fold_sizes(loaded, 254);
        assert!(left.len() < FOLD_FAN_OUT, "{} layers left", left.len());
        assert!(read <= 3 * total, "read {read} of {total}");

        let mut locked = Vec::new();
        for _ in 0..135 {
            locked.push(2_500_000_000);
            locked.extend([SMALL; 7]);
        }
        let total: u64 = locked.iter().sum();
        let (left, read) = fold_sizes(locked, 254);
        assert!(left.len() < FOLD_FAN_OUT, "{} layers left", left.len());
        assert!(read <= 3 * total, "read {read} of {total}");
    }

    /// A layer larger than the others together stays out of their fold,
    /// and layers the fold drops unread count toward no bound.
    #[test]
    fn optimize_leaves_a_large_layer_out_and_counts_only_layers_it_reads() {
        let mut sizes = vec![1000];
        sizes.extend([10; 9]);
        assert_eq!(fold_window(&costs_of(&sizes), 64, u64::MAX), Some(1..10));
        assert_eq!(
            fold_window(&costs_of(&[1000, 10, 10, 10, 10, 10, 10, 10]), 64, u64::MAX),
            None,
            "a few small layers beside a large one wait"
        );
        assert_eq!(
            fold_window(&costs_of(&[10; 4]), 3, u64::MAX),
            Some(0..3),
            "at most the budget's layers"
        );
        let mut dead_then_live = vec![
            FoldCost {
                bytes: 0,
                read: false
            };
            20
        ];
        dead_then_live.extend(costs_of(&[10; 3]));
        assert_eq!(
            fold_window(&dead_then_live, 3, u64::MAX),
            Some(0..23),
            "dead layers ride free"
        );
    }

    /// A tight budget narrows the key ranges before it folds fewer than
    /// the target's layers; a wide one takes every thread it is given; few
    /// open files bound the layers as memory does; the fan-out always folds.
    #[test]
    fn fold_budget_narrows_ranges_before_layers() {
        let tight = FoldBudget {
            memory_bytes: FoldBudget::fold_bytes(FOLD_LAYERS_TARGET, 4),
            ranges: 32,
            cache_bytes: u64::MAX,
            cursors: usize::MAX,
        };
        assert_eq!(tight.shape(), (FOLD_LAYERS_TARGET, 4));
        let wide = FoldBudget {
            memory_bytes: FoldBudget::fold_bytes(1000, 88),
            ranges: 88,
            cache_bytes: u64::MAX,
            cursors: usize::MAX,
        };
        assert_eq!(wide.shape(), (1000, 88));
        let few_files = FoldBudget {
            cursors: 64 * 88,
            ..wide
        };
        assert_eq!(few_files.shape(), (64, 88));
        assert_eq!(
            budget_for(1).shape(),
            (FOLD_FAN_OUT, 1),
            "a fold of the fan-out runs whatever the budget"
        );
    }

    /// A root of `layers` layers with no slices over superfiles 1..=`superfiles`.
    fn bare_root(layers: usize, superfiles: u128) -> Root {
        Root {
            superfiles: (1..=superfiles).map(Uuid::from_u128).collect(),
            id_mins: vec![0; superfiles as usize],
            layers: vec![Layer::default(); layers],
        }
    }

    /// A fold of every layer renumbers once any superfile is dead; a lone
    /// layer with every superfile live is left as it is.
    #[test]
    fn optimize_renumbers_a_whole_fold_and_rewrites_a_lone_old_layer() {
        let root = bare_root(FOLD_FAN_OUT, 8);
        let live: HashSet<Uuid> = (2..=8).map(Uuid::from_u128).collect();
        let fold =
            plan_fold_at_optimize(&root, &live, u64::MAX, budget_for(FOLD_FAN_OUT), true, None)
                .expect("a fold is due");
        assert_eq!(fold.run(), 0..FOLD_FAN_OUT);
        assert!(
            fold.renumbers(),
            "one dead superfile, every layer rewritten"
        );

        let lone = bare_root(1, 2);
        let all: HashSet<Uuid> = lone.superfiles.iter().copied().collect();
        assert!(plan_fold_at_optimize(&lone, &all, u64::MAX, budget_for(2), false, None).is_none());
    }

    /// A root listing `ids` (each its own `id_min`; `0` is padding) over
    /// one tagged layer per `tags`.
    fn tagged_root(ids: &[u128], tags: &[u8]) -> Root {
        Root {
            superfiles: ids.iter().map(|&id| Uuid::from_u128(id)).collect(),
            id_mins: ids.iter().map(|&id| id as i128).collect(),
            layers: tags.iter().map(|&tag| tagged_layer(tag)).collect(),
        }
    }

    /// The layers committed on top of `prior` are the ones `current` adds;
    /// none when nothing was committed.
    #[test]
    fn layers_since_are_the_deltas_committed_on_top_of_prior() {
        let prior = tagged_root(&[1, 2, 3, 4], &[0, 1]);
        // Two commits since: 5 at ordinal 4, 6 at ordinal 5.
        let current = tagged_root(&[1, 2, 3, 4, 5, 6], &[0, 1, 2, 3]);
        assert_eq!(
            layers_since(&prior, &current),
            Some(&[tagged_layer(2), tagged_layer(3)][..])
        );
        assert_eq!(layers_since(&prior, &prior), Some(&[][..]));
    }

    /// A root not built on `prior` has no deltas on top of it.
    #[test]
    fn layers_since_refuses_a_root_not_built_on_prior() {
        let prior = tagged_root(&[1, 2], &[0]);
        let rebuilt_elsewhere = tagged_root(&[1, 3], &[7, 8]);
        assert_eq!(layers_since(&prior, &rebuilt_elsewhere), None);

        let mut id_mins_differ = tagged_root(&[1, 2, 4], &[0, 1]);
        id_mins_differ.id_mins[0] += 1;
        assert_eq!(layers_since(&prior, &id_mins_differ), None);
    }

    /// The fold is padded to `prior`'s length and the deltas committed
    /// since go on top as they are, so their ordinals still name their
    /// superfiles.
    #[test]
    fn rebase_stacks_the_deltas_on_the_padded_fold() {
        let prior = tagged_root(&[1, 2, 3, 4], &[0, 1]);
        // The fold renumbered, dropping 1 and 4, which were removed.
        let base = tagged_root(&[2, 3], &[9]);
        // Two commits since: 5 at ordinal 4, 6 at ordinal 5.
        let current = tagged_root(&[1, 2, 3, 4, 5, 6], &[0, 1, 2, 3]);
        assert_eq!(
            rebase(&base, &prior, &current),
            Some(tagged_root(&[2, 3, 0, 0, 5, 6], &[9, 2, 3]))
        );
    }

    /// With nothing committed on top of `prior`, the fold stands as it is.
    #[test]
    fn rebase_without_new_commits_is_the_fold() {
        let prior = tagged_root(&[1, 2, 3], &[0, 1]);
        let base = tagged_root(&[2, 3], &[9]);
        assert_eq!(rebase(&base, &prior, &prior), Some(base));
    }

    /// No rebase onto a root not built on `prior`, nor of a fold listing
    /// more superfiles than `prior`, whose ordinals would collide with the
    /// deltas'.
    #[test]
    fn rebase_refuses_what_it_cannot_stack() {
        let prior = tagged_root(&[1, 2], &[0]);
        let base = tagged_root(&[1, 2], &[9]);
        let rebuilt_elsewhere = tagged_root(&[1, 3], &[7, 8]);
        assert_eq!(rebase(&base, &prior, &rebuilt_elsewhere), None);

        let longer = tagged_root(&[1, 2, 7], &[9]);
        let current = tagged_root(&[1, 2, 5], &[0, 1]);
        assert_eq!(rebase(&longer, &prior, &current), None);
    }

    #[test]
    fn a_fold_applies_as_an_edit_around_what_commits_added_and_folded() {
        // A fold of layers 1 and 2 into 9, applied after commits changed the index around them.
        // This test pins that only 1 and 2 are replaced, whatever commits did around them.
        let prior = tagged_root(&[1, 2, 3, 4], &[0, 1, 2, 3]);
        // The fold took layers 1 and 2.
        let base = tagged_root(&[1, 2, 3, 4], &[0, 9, 3]);
        // Commits added 4 and 5 since.
        let added = tagged_root(&[1, 2, 3, 4, 5, 6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(
            apply_fold(&base, &prior, &added, false),
            Some(tagged_root(&[1, 2, 3, 4, 5, 6], &[0, 9, 3, 4, 5]))
        );
        // Commits folded 3, 4 and 5 into 8, past the fold's layers.
        let folded_after = tagged_root(&[1, 2, 3, 4, 5, 6], &[0, 1, 2, 8]);
        assert_eq!(
            apply_fold(&base, &prior, &folded_after, false),
            Some(tagged_root(&[1, 2, 3, 4, 5, 6], &[0, 9, 8]))
        );
        // Commits folded 0 into 7 before the fold's layers.
        let folded_before = tagged_root(&[1, 2, 3, 4, 5], &[7, 1, 2, 3, 4]);
        assert_eq!(
            apply_fold(&base, &prior, &folded_before, false),
            Some(tagged_root(&[1, 2, 3, 4, 5], &[7, 9, 3, 4]))
        );
        // Nothing committed: the fold as it is.
        assert_eq!(apply_fold(&base, &prior, &prior, false), Some(base));
    }

    #[test]
    fn a_fold_applies_as_an_edit_of_only_the_layers_it_changed() {
        // A fold that left its first layer as it was and dropped a layer of removed superfiles.
        // This test pins that only the dropped layer goes.
        let prior = tagged_root(&[1, 2, 3, 4], &[0, 1, 2, 3]);
        // The fold kept layer 1 as it was and dropped layer 2.
        let base = tagged_root(&[1, 2, 3, 4], &[0, 1, 3]);
        let added = tagged_root(&[1, 2, 3, 4, 5], &[0, 1, 2, 3, 4]);
        assert_eq!(
            apply_fold(&base, &prior, &added, false),
            Some(tagged_root(&[1, 2, 3, 4, 5], &[0, 1, 3, 4]))
        );
        // Commits folded 3 and 4 into 8 since: layer 2 still goes.
        let folded_after = tagged_root(&[1, 2, 3, 4, 5], &[0, 1, 2, 8]);
        assert_eq!(
            apply_fold(&base, &prior, &folded_after, false),
            Some(tagged_root(&[1, 2, 3, 4, 5], &[0, 1, 8]))
        );
    }

    #[test]
    fn a_fold_does_not_apply_once_commits_folded_its_layers() {
        // This test pins that a fold is made again once its layers are gone, split, or the
        // superfile list was rebuilt.
        let prior = tagged_root(&[1, 2, 3, 4], &[0, 1, 2, 3]);
        let base = tagged_root(&[1, 2, 3, 4], &[0, 9, 3]);
        // Commits folded 2 and 3 into 8: layer 2, one the fold read, is gone.
        let took_ours = tagged_root(&[1, 2, 3, 4, 5], &[0, 1, 8]);
        assert_eq!(apply_fold(&base, &prior, &took_ours, false), None);
        // 1 and 2 still there, but no longer next to each other.
        let split = tagged_root(&[1, 2, 3, 4, 5], &[0, 1, 7, 2, 3]);
        assert_eq!(apply_fold(&base, &prior, &split, false), None);
        // The superfile list was rebuilt rather than appended to.
        let rebuilt = tagged_root(&[1, 3, 4, 5], &[0, 1, 2, 3]);
        assert_eq!(apply_fold(&base, &prior, &rebuilt, false), None);
    }

    #[test]
    fn a_renumbering_fold_applies_with_the_commits_layers_after_it() {
        // A renumbering fold gets the commits' layers appended, its superfile list padded with
        // blanks so their positions still point at the right superfiles.
        let prior = tagged_root(&[1, 2, 3, 4], &[0, 1]);
        let base = tagged_root(&[2, 3], &[9]);
        let current = tagged_root(&[1, 2, 3, 4, 5, 6], &[0, 1, 2, 3]);
        assert_eq!(
            apply_fold(&base, &prior, &current, true),
            Some(tagged_root(&[2, 3, 0, 0, 5, 6], &[9, 2, 3]))
        );
        // Commits folded a layer it read: it no longer applies.
        let folded = tagged_root(&[1, 2, 3, 4, 5], &[7, 2]);
        assert_eq!(apply_fold(&base, &prior, &folded, true), None);
    }

    #[test]
    fn commits_never_fold_a_layer_past_the_commit_size() {
        // 7 small layers and one just above `commit_layer_max`, which together fit one slice.
        // This test pins that commits fold up to the line and never above or across it.
        let policy = BuildPolicy::default();
        let max = commit_layer_max(policy.slice_target_bytes);
        let small = |i: u64| sized_layer(1024 + i);
        let mut behind_large: Vec<Layer> = (0..7).map(small).collect();
        behind_large.push(sized_layer(max + 1));
        let (runs, _) = tail_folds(&behind_large, behind_large.len(), &policy);
        assert!(
            runs.is_empty(),
            "a commit folded a layer past {max} bytes: {runs:?}"
        );
        // The same layers with the last at the size line: a commit folds them.
        let mut at_line: Vec<Layer> = (0..7).map(small).collect();
        at_line.push(sized_layer(max));
        let (runs, _) = tail_folds(&at_line, at_line.len(), &policy);
        assert_eq!(runs, vec![0..FOLD_FAN_OUT]);
        // Small layers on both sides of a bigger one: 8 after it fold, 4 and 4 do not.
        let mut eight_after = vec![sized_layer(max + 1)];
        eight_after.extend((0..8).map(small));
        let (runs, _) = tail_folds(&eight_after, eight_after.len(), &policy);
        assert_eq!(runs, vec![1..1 + FOLD_FAN_OUT]);
        let mut split: Vec<Layer> = (0..4).map(small).collect();
        split.push(sized_layer(max + 1));
        split.extend((4..8).map(small));
        let (runs, _) = tail_folds(&split, split.len(), &policy);
        assert!(
            runs.is_empty(),
            "a commit folded across a larger layer: {runs:?}"
        );
    }

    #[test]
    fn like_sized_commits_fold_as_without_a_size_limit() {
        // 2000 commits of one size, for sizes below, at and above `commit_layer_max`.
        //  - after every commit, the layers match folding with no size limit,
        //  - the small layers left to commits stay at most 8 per size level.
        // This test pins that the limit changes nothing for like-sized commits.
        let policy = BuildPolicy::default();
        let max = commit_layer_max(policy.slice_target_bytes);
        // The fold `tail_folds` makes without the size limit.
        let unlimited = |layers: &mut Vec<Layer>| {
            let named = layers.len() - 1;
            let mut foldable: Vec<bool> = (0..layers.len()).map(|i| i < named).collect();
            while let Some(run) = next_fold(layers, &foldable, &policy) {
                let bytes = layers[run.clone()].iter().map(layer_bytes).sum();
                layers.splice(run.clone(), [sized_layer(bytes)]);
                foldable.splice(run.clone(), [false]);
            }
        };
        let limited = |layers: &mut Vec<Layer>| {
            let (runs, _) = tail_folds(layers, layers.len() - 1, &policy);
            for run in runs {
                let bytes = layers[run.clone()].iter().map(layer_bytes).sum();
                layers.splice(run, [sized_layer(bytes)]);
            }
        };
        for commit in [
            1 << 10,
            20 << 10,
            100 << 10,
            130 << 10,
            max,
            max + 1,
            3 << 20,
        ] {
            let (mut with, mut without) = (Vec::new(), Vec::new());
            // Size levels commits fold: each holds up to 8 layers, plus the commit's own layer.
            let levels = (0..).take_while(|&k| commit << (3 * k) <= max).count();
            for _ in 0..2000 {
                with.push(sized_layer(commit));
                without.push(sized_layer(commit));
                limited(&mut with);
                unlimited(&mut without);
                let sizes = |layers: &[Layer]| layers.iter().map(layer_bytes).collect::<Vec<_>>();
                assert_eq!(sizes(&with), sizes(&without), "commits of {commit} bytes");
                let tail = commit_tail(&with, max);
                assert!(
                    tail <= FOLD_FAN_OUT * levels + 1,
                    "{tail} layers left to commits of {commit} bytes"
                );
            }
        }
    }

    #[test]
    fn an_optimize_fold_racing_commits_leaves_them_their_layers() {
        // 10 big layers, then 12 small ones.
        // This test pins that optimize folds only the big ones while commits race it.
        let max = commit_layer_max(SLICE_TARGET_BYTES);
        let mut layers: Vec<Layer> = (0..10).map(|i| sized_layer(max + 1 + i)).collect();
        layers.extend((0..12).map(|i| sized_layer(1024 + i)));
        let root = Root {
            superfiles: vec![Uuid::from_u128(1)],
            id_mins: vec![1],
            layers,
        };
        let live: HashSet<Uuid> = root.superfiles.iter().copied().collect();
        let budget = budget_for(FOLD_LAYERS_MAX);
        let racing = plan_fold_at_optimize(&root, &live, u64::MAX, budget, false, Some(max))
            .expect("a fold is due");
        assert_eq!(racing.run, 0..10);
        // With no commits racing, it may take the small layers too.
        let alone = plan_fold_at_optimize(&root, &live, u64::MAX, budget, false, None)
            .expect("a fold is due");
        assert!(alone.run.end > 10, "{:?}", alone.run);
    }

    /// The slice bytes all of `root`'s layers hold.
    fn root_bytes(root: &Root) -> u64 {
        root.layers.iter().map(layer_bytes).sum()
    }
    /// A fold that cannot read the slices it would merge does not fail the
    /// commit: the root is published unfolded, every layer in it, and
    /// routes as before.
    #[tokio::test]
    async fn a_fold_that_fails_publishes_the_root_unfolded() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let mut root = base;
        let unfolded = FOLD_FAN_OUT as u128;
        for id in 2..=unfolded {
            root = commit_delta(&dir, &local, root, id, false, &policy).await;
        }
        assert_eq!(root.layers.len(), FOLD_FAN_OUT, "nothing folded yet");
        // The next commit makes a run, and every slice read it would merge
        // fails.
        let faults = FaultStorage::wrap(Arc::clone(&local));
        faults.fail(FaultOp::Get, "slice-", usize::MAX);
        let faulty = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let root = commit_delta(&dir, &faulty, root, unfolded + 1, false, &policy).await;
        assert!(faults.fired() > 0, "the fold tried to read its run");
        assert_eq!(
            root.layers.len(),
            FOLD_FAN_OUT + 1,
            "the root is published with every layer unfolded"
        );
        assert_routes_every_commit(&root, &local, unfolded + 1).await;
    }

    /// A [`ScoringSource`] whose every ask fails, counting the asks.
    #[derive(Debug, Default)]
    struct FailingScoring {
        asks: AtomicUsize,
    }

    #[async_trait]
    impl ScoringSource for FailingScoring {
        async fn scoring_of(
            &self,
            _superfiles: &[(Uuid, i128)],
        ) -> Result<HashMap<Uuid, BTreeMap<FieldId, ColumnScoring>>, TermIndexError> {
            self.asks.fetch_add(1, Ordering::SeqCst);
            Err(TermIndexError::Build("scoring unavailable".into()))
        }
    }

    /// A fold whose scoring cannot be read does not fail the commit either:
    /// the root is published unfolded, every layer in it, and routes as
    /// before.
    #[tokio::test]
    async fn a_fold_whose_scoring_cannot_be_read_publishes_the_root_unfolded() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let mut root = base;
        let unfolded = FOLD_FAN_OUT as u128;
        for id in 2..=unfolded {
            root = commit_delta(&dir, &local, root, id, false, &policy).await;
        }
        assert_eq!(root.layers.len(), FOLD_FAN_OUT, "nothing folded yet");
        // The next commit makes a run, and the scoring of the superfiles it
        // would merge is known only to a source that fails.
        let source = Arc::new(FailingScoring::default());
        let asking = BuildPolicy {
            scoring_source: Some(Arc::clone(&source) as Arc<dyn ScoringSource>),
            ..policy.clone()
        };
        let root = commit_delta(&dir, &local, root, unfolded + 1, false, &asking).await;
        assert_eq!(source.asks.load(Ordering::SeqCst), 1, "the fold asked");
        assert_eq!(
            root.layers.len(),
            FOLD_FAN_OUT + 1,
            "the root is published with every layer unfolded"
        );
        assert_routes_every_commit(&root, &local, unfolded + 1).await;
    }

    /// A retry that appends its reserved layer onto a winner's root folds
    /// the run beneath it like any delta: the reserved layer, moved to the
    /// winner's length, stays newest, the root is not padded, and every
    /// term routes to its superfile.
    #[tokio::test]
    async fn a_fold_on_the_retry_path_keeps_the_reserved_layer_newest() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        // Two short of a run beneath the newest, so neither the first
        // attempt nor the winner folds, and the retry does.
        let mut prior = base;
        let last_prior = (FOLD_FAN_OUT - 1) as u128;
        for id in 2..=last_prior {
            prior = commit_delta(&dir, &local, prior, id, false, &policy).await;
        }
        let reserved_own = format!("own{RESERVED_ID}");
        let retried = [contribution(
            &dir,
            RESERVED_ID,
            &[("body", "shared", 3), ("body", reserved_own.as_str(), 1)],
        )];
        let mut reserved = None;
        append_reserved(
            &local,
            Some(prior.clone()),
            &retried,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("first attempt");
        let winner_id = last_prior + 1;
        let winner = commit_delta(&dir, &local, prior, winner_id, false, &policy).await;
        assert_eq!(winner.layers.len(), FOLD_FAN_OUT, "the winner did not fold");

        let reference = append_reserved(
            &local,
            Some(winner.clone()),
            &retried,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("retry");
        let root = load_root(local.as_ref(), &reference).await.expect("root");
        let layer = &reserved.as_ref().expect("reserved").layer;
        assert_eq!(root.layers.len(), 2, "the run beneath the retry folded");
        let placed = root.layers.last().expect("the reserved layer");
        assert_eq!(
            placed.slices, layer.slices,
            "the reserved layer is appended as it was built"
        );
        assert_eq!(
            placed.base as usize,
            winner.superfiles.len(),
            "placed at the winner's length"
        );
        assert!(!root.superfiles.contains(&Uuid::nil()), "no padding");
        let mut expected: Vec<Uuid> = (1..=winner_id).map(Uuid::from_u128).collect();
        expected.push(Uuid::from_u128(RESERVED_ID));
        assert_eq!(posted_superfiles(&root, &local, "shared").await, expected);
        assert_eq!(
            posted_superfiles(&root, &local, &reserved_own).await,
            [Uuid::from_u128(RESERVED_ID)]
        );
    }

    /// A retry that lost to a commit which left the root's list as it was —
    /// one that only removed superfiles — appends the layer it already
    /// built: no slice is written again, nothing is padded, and every
    /// posting names the right superfile.
    #[tokio::test]
    async fn append_reserved_reuses_its_layer_on_an_unchanged_list() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let merged = [contribution(
            &dir,
            9,
            &[("body", "shared", 3), ("body", "merged", 1)],
        )];
        let mut reserved = None;
        append_reserved(
            &local,
            Some(prior.clone()),
            &merged,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("first attempt");
        let slices_before_retry = slice_objects(store_dir.path());

        let reference = append_reserved(
            &local,
            Some(prior.clone()),
            &merged,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("retry");

        assert_eq!(
            slice_objects(store_dir.path()),
            slices_before_retry,
            "the retry writes no slice"
        );
        let root = load_root(local.as_ref(), &reference).await.expect("root");
        let base = prior.superfiles.len();
        assert_eq!(root.superfiles.len(), base + 1);
        assert_eq!(root.superfiles[base], Uuid::from_u128(9));
        assert!(!root.superfiles.contains(&Uuid::nil()), "no padding");
        assert_eq!(
            posted_superfiles(&root, &local, "shared").await,
            [1, 9].map(Uuid::from_u128),
            "base, then the reserved layer"
        );
        assert_eq!(
            posted_superfiles(&root, &local, "merged").await,
            [Uuid::from_u128(9)]
        );
    }

    /// Key ranges, contributions and distinct terms of the streamed-reserve
    /// test: enough terms that each range holds several slices' worth.
    const RESERVE_TEST_RANGES: usize = 4;
    const RESERVE_TEST_CONTRIBUTIONS: u128 = 4;
    const RESERVE_TEST_TERMS: usize = 4_000;

    /// Contributions with [`RESERVE_TEST_TERMS`] terms between them, the
    /// `id`th holding every `id`th term, each term with a head deep enough
    /// that its tier is an object of its own rather than inline.
    fn reserve_test_contributions(dir: &TempDir) -> Vec<Contribution> {
        let terms: Vec<String> = (0..RESERVE_TEST_TERMS)
            .map(|t| format!("t{t:04}"))
            .collect();
        let docs = 2 * TIER_INLINE_MAX as u32;
        (1..=RESERVE_TEST_CONTRIBUTIONS)
            .map(|id| {
                let mine: Vec<(&str, &str, Vec<(u32, f32)>)> = terms
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| (*i as u128).is_multiple_of(id))
                    .map(|(i, t)| {
                        let head = (0..docs)
                            .map(|row| (row, 1.0 + ((i as u32 + row) % 7) as f32))
                            .collect();
                        ("body", t.as_str(), head)
                    })
                    .collect();
                contribution_with_heads(dir, id, &mine, docs as usize)
            })
            .collect()
    }

    /// Every file under `dir`, at any depth.
    fn files_under(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut todo = vec![dir.to_path_buf()];
        while let Some(at) = todo.pop() {
            for entry in std::fs::read_dir(&at).expect("read dir") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    todo.push(path);
                } else {
                    out.push(path);
                }
            }
        }
        out
    }

    /// How long a range of the streaming tests waits for what it expects
    /// to happen while it is still building, before calling it missing.
    const STALL_WAIT: Duration = Duration::from_secs(20);

    /// A build with a sink hands it every slice and tier object it keeps,
    /// each exactly once, across several key ranges, and keeps the same
    /// layer, byte for byte, that it builds without one.
    #[test]
    fn a_build_hands_its_sink_each_object_once() {
        let dir = TempDir::new().expect("tempdir");
        let ranges = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&ranges);
        let policy = BuildPolicy {
            merge_ranges: Some(RESERVE_TEST_RANGES),
            slice_target_bytes: 16 * 1024,
            after_range: Some(build::RangeHook(Arc::new(move || {
                counted.fetch_add(1, AtomicOrdering::SeqCst);
            }))),
            ..BuildPolicy::default()
        };
        let contributions = reserve_test_contributions(&dir);
        let (sink, mut objects) = unbounded_channel();
        let built = build_layer(&contributions, &policy, Some(&sink)).expect("build");
        drop(sink);
        assert!(ranges.load(AtomicOrdering::SeqCst) >= 2, "several ranges");

        let mut sent: Vec<(&'static str, ContentHash, Vec<u8>)> = Vec::new();
        while let Ok((kind, hash, bytes)) = objects.try_recv() {
            sent.push((kind, hash, bytes.read().expect("sent bytes")));
        }
        let mut kept: Vec<(&'static str, ContentHash, Vec<u8>)> = built
            .tiers
            .iter()
            .map(|o| ("tier", o))
            .chain(built.slices.iter().map(|o| ("slice", o)))
            .map(|(kind, (hash, bytes))| (kind, *hash, bytes.read().expect("kept bytes")))
            .collect();
        let distinct: HashSet<(&str, ContentHash)> =
            sent.iter().map(|(kind, hash, _)| (*kind, *hash)).collect();
        assert_eq!(distinct.len(), sent.len(), "no object is sent twice");
        sent.sort_by_key(|(kind, hash, _)| (*kind, hash.to_hex()));
        kept.sort_by_key(|(kind, hash, _)| (*kind, hash.to_hex()));
        assert!(
            kept.len() > 2 * RESERVE_TEST_RANGES,
            "several objects per range"
        );
        assert!(
            kept.iter().any(|(kind, ..)| *kind == "tier"),
            "tier objects too"
        );
        assert!(sent == kept, "the sink gets what the layer keeps");

        let plain = build_layer(&contributions, &policy, None).expect("build");
        assert_eq!(plain.layer.slices, built.layer.slices, "same slices");
        let bytes_of = |objects: &[(ContentHash, BuiltBytes)]| -> Vec<(ContentHash, Vec<u8>)> {
            objects
                .iter()
                .map(|(hash, bytes)| (*hash, bytes.read().expect("bytes")))
                .collect()
        };
        assert!(bytes_of(&plain.slices) == bytes_of(&built.slices));
        assert!(bytes_of(&plain.tiers) == bytes_of(&built.tiers));
    }

    /// A reserved layer whose slice or tier upload fails reports that
    /// failure, rather than hanging or returning a layer whose objects are
    /// not all written, and writes no root.
    #[tokio::test(flavor = "multi_thread")]
    async fn reserve_layer_fails_when_an_upload_fails() {
        for kind in ["slice-", "tier-"] {
            let dir = TempDir::new().expect("tempdir");
            let policy = BuildPolicy {
                merge_ranges: Some(RESERVE_TEST_RANGES),
                ..BuildPolicy::default()
            };
            let contributions = reserve_test_contributions(&dir);
            let store_dir = TempDir::new().expect("store dir");
            let local: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
            let faults = FaultStorage::wrap(local);
            faults.fail(
                FaultOp::PutAtomic,
                &format!("term-index/{kind}"),
                usize::MAX,
            );
            let storage: Arc<dyn StorageProvider> = faults.clone();
            let reserved = tokio::time::timeout(
                Duration::from_secs(60),
                task::spawn(async move { reserve_layer(&storage, &contributions, &policy).await }),
            )
            .await
            .expect("the reserve ends")
            .expect("the reserve task");
            let Err(err) = reserved else {
                panic!("a failed {kind} upload fails the reserve");
            };
            assert!(
                err.to_string().contains("injected fault"),
                "the upload's failure is the cause: {err}"
            );
            assert!(faults.fired() > 0, "a {kind} upload failed");
            assert!(
                !files_under(store_dir.path())
                    .iter()
                    .any(|path| path.to_string_lossy().contains("root-")),
                "no root written"
            );
        }
    }

    /// A reserved layer's uploads start while its key ranges still build:
    /// the first range to finish waits for an upload to land, which it
    /// would wait for in vain were the objects handed over only once the
    /// whole build was done.
    #[tokio::test(flavor = "multi_thread")]
    async fn reserve_layer_uploads_while_its_ranges_build() {
        let dir = TempDir::new().expect("tempdir");
        let uploaded = Stall::default();
        let before_upload = uploaded.hold();
        let missed = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&missed);
        let policy = BuildPolicy {
            merge_ranges: Some(RESERVE_TEST_RANGES),
            after_range: Some(build::RangeHook(Arc::new(move || {
                if !uploaded.wait_while_held_for(STALL_WAIT) {
                    flag.store(true, AtomicOrdering::SeqCst);
                }
            }))),
            ..BuildPolicy::default()
        };
        let contributions = reserve_test_contributions(&dir);
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let faults = FaultStorage::wrap(local);
        faults.before(FaultOp::PutAtomic, "term-index/", move || {
            drop(before_upload)
        });
        let storage: Arc<dyn StorageProvider> = faults;
        task::spawn(async move { reserve_layer(&storage, &contributions, &policy).await })
            .await
            .expect("the reserve task")
            .expect("reserve");
        assert!(
            !missed.load(AtomicOrdering::SeqCst),
            "an upload started before the first range was done"
        );
    }

    /// A reserved layer's build, awaited by a task, leaves the runtime's
    /// worker free: on a one-worker runtime another task runs while the
    /// build's first range waits for it.
    #[tokio::test(flavor = "current_thread")]
    async fn reserve_layer_builds_off_the_runtime_worker() {
        let dir = TempDir::new().expect("tempdir");
        let ran = Stall::default();
        let before_run = ran.hold();
        let missed = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&missed);
        let policy = BuildPolicy {
            merge_ranges: Some(RESERVE_TEST_RANGES),
            after_range: Some(build::RangeHook(Arc::new(move || {
                if !ran.wait_while_held_for(STALL_WAIT) {
                    flag.store(true, AtomicOrdering::SeqCst);
                }
            }))),
            ..BuildPolicy::default()
        };
        let contributions = reserve_test_contributions(&dir);
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let reserve =
            task::spawn(async move { reserve_layer(&local, &contributions, &policy).await });
        let other = task::spawn(async move { drop(before_run) });
        reserve.await.expect("the reserve task").expect("reserve");
        other.await.expect("the other task");
        assert!(
            !missed.load(AtomicOrdering::SeqCst),
            "another task ran while the layer built"
        );
    }

    /// A reserved layer streams its objects out as its key ranges finish,
    /// and has written every one of them, the ones the same build kept in
    /// hand would write, by the time it returns.
    #[tokio::test(flavor = "multi_thread")]
    async fn reserve_layer_writes_every_object_of_its_ranges() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            merge_ranges: Some(RESERVE_TEST_RANGES),
            ..BuildPolicy::default()
        };
        let contributions = reserve_test_contributions(&dir);
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));

        let reserved = reserve_layer(&local, &contributions, &policy)
            .await
            .expect("reserve");

        let expected = build_layer(&contributions, &policy, None).expect("build");
        let want: HashSet<ContentHash> = expected
            .slices
            .iter()
            .chain(&expected.tiers)
            .map(|(hash, _)| *hash)
            .collect();
        let got: HashSet<ContentHash> = reserved.written_objects().collect();
        assert_eq!(got, want, "the objects the build in hand makes");
        for (hash, _) in &expected.slices {
            local.head(&slice_uri(hash)).await.expect("slice written");
        }
        for (hash, _) in &expected.tiers {
            local.head(&tier_uri(hash)).await.expect("tier written");
        }
    }

    /// How old the tests make a stored copy: past any reclaim grace.
    const OLD_COPY_AGE: Duration = Duration::from_secs(60 * 60);

    /// Every slice and tier object of `layer`, by URI.
    fn layer_uris(layer: &ReservedLayer) -> Vec<String> {
        let slices = layer.bytes.slices.iter().map(|(hash, _)| slice_uri(hash));
        let tiers = layer.bytes.tiers.iter().map(|(hash, _)| tier_uri(hash));
        slices.chain(tiers).collect()
    }

    /// Date the stored copy of `uri` one hour back, and return that date.
    fn age_copy(store_dir: &TempDir, uri: &str) -> SystemTime {
        let old = SystemTime::now() - OLD_COPY_AGE;
        fs::File::options()
            .write(true)
            .open(store_dir.path().join(uri))
            .expect("open")
            .set_modified(old)
            .expect("age the copy");
        old
    }

    /// A publish that cuts an object already stored uploads it again when the copy is old, as
    /// another process may have dropped it and be about to delete it. It reuses a recent copy, and
    /// one the current root names whatever its age.
    #[tokio::test]
    async fn an_old_stored_copy_is_uploaded_again_and_a_recent_or_named_one_is_not() {
        let store_dir = TempDir::new().expect("store dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local fs"));
        let tier = b"the same tier".to_vec();
        let hash = ContentHash::of(&tier);
        let uri = tier_uri(&hash);
        let put = async |named: bool| {
            let built = BuiltBytes::Resident(tier.clone());
            put_built(Arc::clone(&local), "tier", hash, built, named)
                .await
                .expect("put");
            local.head(&uri).await.expect("stored").last_modified
        };

        let first = put(false).await;
        assert_eq!(put(false).await, first, "a recent copy is reused");

        let old = age_copy(&store_dir, &uri);
        assert_eq!(put(true).await, old, "a named copy is reused");
        assert!(
            put(false).await.elapsed().expect("age") < writer::REUSABLE_COPY_AGE,
            "an old copy is uploaded again"
        );
    }

    /// A retry that cannot check its kept layer builds the layer again instead of failing the
    /// commit.
    #[tokio::test]
    async fn a_retry_that_cannot_check_its_kept_layer_builds_it_again() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let own = [contribution(&dir, 9, &[("body", "kept", 1)])];
        let mut kept = reserve_layer(&local, &own, &policy).await.expect("layer");
        let uri = layer_uris(&kept).remove(0);
        age_copy(&store_dir, &uri);
        kept.checked_at = Instant::now()
            .checked_sub(OLD_COPY_AGE)
            .expect("the clock goes back");
        let mut reserved = Some(kept);
        let faults = FaultStorage::wrap(Arc::clone(&local));
        faults.fail(FaultOp::Head, &uri, 1);
        let faulty = Arc::clone(&faults) as Arc<dyn StorageProvider>;

        append_reserved(&faulty, Some(prior), &own, &policy, &mut reserved, None)
            .await
            .expect("the commit goes on");

        assert_eq!(faults.fired(), 1, "the check failed");
        let stored = local.head(&uri).await.expect("stored");
        assert!(!writer::is_old_copy(&stored), "written again");
    }

    /// An old stored copy of a root is uploaded again when a commit writes that root.
    #[tokio::test]
    async fn an_old_stored_root_is_uploaded_again() {
        let dir = TempDir::new().expect("tempdir");
        let (store_dir, local, root) = store_with_base(&dir, &BuildPolicy::default()).await;
        let reference = write_root(local.as_ref(), &root).await.expect("write");
        age_copy(&store_dir, &reference.uri);

        write_root(local.as_ref(), &root)
            .await
            .expect("write again");

        let stored = local.head(&reference.uri).await.expect("stored");
        assert!(
            !writer::is_old_copy(&stored),
            "the old root is uploaded again"
        );
    }

    /// A merge that cuts an object its inputs hold does not upload it again, however old the copy
    /// is: the current root names it.
    #[tokio::test]
    async fn a_merge_does_not_upload_an_object_the_current_root_names() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, base) = store_with_base(&dir, &policy).await;
        let root = commit_delta(&dir, &local, base.clone(), 2, false, &policy).await;
        assert_eq!(root.layers.len(), 2, "nothing folded yet");
        let old: Vec<(String, SystemTime)> = object_uris(&root)
            .map(|uri| {
                let old = age_copy(&store_dir, &uri);
                (uri, old)
            })
            .collect();

        // The second superfile is gone, so the merge cuts the first layer's objects again.
        let merged = fold_layers(
            &local,
            &root.layers,
            &[Some(0), None],
            &policy,
            &FoldIo::default(),
            &HashSet::new(),
            None,
        )
        .await
        .expect("merge");

        assert_eq!(merged.slices, base.layers[0].slices, "the same objects");
        for (uri, old) in old {
            let stored = local.head(&uri).await.expect("stored");
            assert_eq!(stored.last_modified, old, "{uri} was uploaded again");
        }
    }

    /// A fold whose publish is retried late uploads its own old objects again, not those the
    /// current root names, and is folded again when one is gone.
    #[tokio::test]
    async fn a_late_retry_refreshes_the_old_objects_of_its_kept_fold() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let own =
            build(&[contribution(&dir, 1, &[("body", "folded", 1)])], &policy).expect("build");
        let folded = own.root.clone();
        write_built(&local, own).await.expect("write the fold");
        let current = commit_delta(&dir, &local, prior.clone(), 2, false, &policy).await;
        let live: Vec<String> = object_uris(&current).collect();
        let own: Vec<String> = object_uris(&folded).collect();
        assert!(own.iter().all(|uri| !live.contains(uri)));
        let old: Vec<SystemTime> = live.iter().map(|uri| age_copy(&store_dir, uri)).collect();
        for uri in &own {
            age_copy(&store_dir, uri);
        }
        let renumbers = folded.superfiles != prior.superfiles;
        let retry = async |age| {
            let kept = KeptFold {
                prior: prior.clone(),
                folded: folded.clone(),
                renumbers,
                checked_at: Instant::now()
                    .checked_sub(age)
                    .expect("the clock goes back"),
            };
            kept.apply_to(&local, &current).await
        };

        retry(writer::REUSABLE_COPY_AGE * 2).await.expect("kept");
        for uri in &own {
            let stored = local.head(uri).await.expect("stored");
            assert!(writer::is_old_copy(&stored), "{uri} was checked too soon");
        }

        let applied = retry(OLD_COPY_AGE).await.expect("kept");
        assert_eq!(
            Some(&applied.folded),
            apply_fold(&folded, &prior, &current, renumbers).as_ref()
        );
        assert!(
            applied.checked_at.elapsed() < LAYER_RECHECK_AGE,
            "checked just now"
        );
        for uri in &own {
            let stored = local.head(uri).await.expect("stored");
            assert!(!writer::is_old_copy(&stored), "{uri} is uploaded again");
        }
        for (uri, old) in live.iter().zip(old) {
            let stored = local.head(uri).await.expect("stored");
            assert_eq!(stored.last_modified, old, "{uri} is live");
        }

        local.delete(&own[0]).await.expect("another sweep");
        assert!(
            matches!(retry(OLD_COPY_AGE).await, Err(Refold::ObjectsNotRefreshed)),
            "folded again"
        );
    }

    /// A commit that retries with the layer it kept uploads the layer's objects again once they are
    /// old, and builds the layer again when one is gone or damaged. A layer uploaded lately is not
    /// checked.
    #[tokio::test]
    async fn a_retry_refreshes_the_old_objects_of_its_kept_layer() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let own = [contribution(&dir, 9, &[("body", "kept", 1)])];
        let mut reserved = None;
        let attempt = async |reserved: &mut Option<ReservedLayer>| {
            append_reserved(&local, Some(prior.clone()), &own, &policy, reserved, None)
                .await
                .expect("attempt")
        };
        let ago = |age| {
            Instant::now()
                .checked_sub(age)
                .expect("the clock goes back")
        };
        let long_ago = ago(OLD_COPY_AGE);
        attempt(&mut reserved).await;
        let uris = layer_uris(reserved.as_ref().expect("kept"));
        assert!(!uris.is_empty(), "the layer has objects");

        // The commit waited its turn for longer than a found copy may be old.
        let old: Vec<SystemTime> = uris.iter().map(|uri| age_copy(&store_dir, uri)).collect();
        reserved.as_mut().expect("kept").checked_at = ago(writer::REUSABLE_COPY_AGE * 2);
        attempt(&mut reserved).await;
        for (uri, old) in uris.iter().zip(old) {
            let stored = local.head(uri).await.expect("stored");
            assert_eq!(
                stored.last_modified, old,
                "{uri} was uploaded for this layer lately"
            );
        }

        reserved.as_mut().expect("kept").checked_at = long_ago;
        attempt(&mut reserved).await;
        for uri in &uris {
            let stored = local.head(uri).await.expect("stored");
            assert!(
                stored.last_modified.elapsed().expect("age") < writer::REUSABLE_COPY_AGE,
                "{uri} is uploaded again"
            );
        }

        local.delete(&uris[0]).await.expect("another sweep");
        reserved.as_mut().expect("kept").checked_at = long_ago;
        attempt(&mut reserved).await;
        for uri in &uris {
            local.head(uri).await.expect("built and written again");
        }

        fs::write(store_dir.path().join(&uris[0]), b"damaged").expect("damage the copy");
        age_copy(&store_dir, &uris[0]);
        reserved.as_mut().expect("kept").checked_at = long_ago;
        attempt(&mut reserved).await;
        let (bytes, _) = local.get(&uris[0]).await.expect("stored");
        let hash = ContentHash::of(&bytes);
        assert!(
            [slice_uri(&hash), tier_uri(&hash)].contains(&uris[0]),
            "a damaged copy is replaced, not uploaded again"
        );
    }

    /// A root whose list grew since the layer was built places the layer
    /// at its length as it is — the layer's ordinals are relative to the
    /// base it is given, so nothing is written again; other contributions
    /// get one built again. Either way its postings name the right superfile.
    #[tokio::test]
    async fn append_reserved_places_its_layer_where_the_list_ends() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let merged = [contribution(&dir, 9, &[("body", "merged", 1)])];
        let mut reserved = None;
        append_reserved(
            &local,
            Some(prior.clone()),
            &merged,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("first attempt");

        // Commits landed first.
        let mut outgrown = prior.clone();
        let extra = LANDED_FIRST;
        outgrown.superfiles.extend(repeat_n(Uuid::nil(), extra));
        outgrown.id_mins.extend(repeat_n(0, extra));
        let slices_before = slice_objects(store_dir.path());
        let reference = append_reserved(
            &local,
            Some(outgrown.clone()),
            &merged,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("outgrown");
        assert_eq!(
            slice_objects(store_dir.path()),
            slices_before,
            "the layer is placed, not rewritten"
        );
        let root = load_root(local.as_ref(), &reference).await.expect("root");
        assert_eq!(root.superfiles.len(), outgrown.superfiles.len() + 1);
        assert_eq!(
            posted_superfiles(&root, &local, "merged").await,
            [Uuid::from_u128(9)]
        );

        // A batch that lost a job hands over other contributions.
        let other = [contribution(&dir, 10, &[("body", "other", 1)])];
        let reference = append_reserved(&local, Some(prior), &other, &policy, &mut reserved, None)
            .await
            .expect("other contributions");
        let root = load_root(local.as_ref(), &reference).await.expect("root");
        assert_eq!(
            posted_superfiles(&root, &local, "other").await,
            [Uuid::from_u128(10)]
        );
        assert!(posted_superfiles(&root, &local, "merged").await.is_empty());
    }

    /// In a run, an append that indexed nothing adds no layer, and a
    /// contribution no segment claims fails the publish rather than being
    /// listed and routed to by nothing.
    #[tokio::test]
    async fn a_run_adds_no_layer_for_an_unindexed_append_and_refuses_an_unclaimed_contribution() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let indexed = [contribution(&dir, 9, &[("body", "indexed", 1)])];
        let mut run = [
            ReservedSegment {
                contributions: 1,
                layer: None,
            },
            ReservedSegment {
                contributions: 0,
                layer: None,
            },
        ];
        let reference = append_reserved_run(
            &local,
            Some(prior.clone()),
            &indexed,
            &policy,
            &mut run,
            None,
        )
        .await
        .expect("run");
        let root = load_root(local.as_ref(), &reference).await.expect("root");
        assert_eq!(
            root.layers.len(),
            prior.layers.len() + 1,
            "one layer, for the indexed append"
        );
        assert_eq!(
            posted_superfiles(&root, &local, "indexed").await,
            [Uuid::from_u128(9)]
        );

        let mut short = [ReservedSegment {
            contributions: 0,
            layer: None,
        }];
        assert!(
            append_reserved_run(&local, Some(prior), &indexed, &policy, &mut short, None)
                .await
                .is_err(),
            "a contribution no segment claims"
        );
    }

    /// Appends in the grouped-publish fold test: past the fan-out, so a
    /// fold over the run's own layers would be due.
    const GROUPED_APPENDS: u128 = FOLD_FAN_OUT as u128 + 1;

    /// A publish that carries many appends adds a layer for each and folds
    /// none of them: no root names their slices yet, and a fold that
    /// retired them would leave objects only a listing sweep could find.
    /// Every slice on disk is named by the prior root or the new one.
    #[tokio::test]
    async fn a_grouped_publish_folds_none_of_its_own_layers() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let contributions: Vec<Contribution> = (2..2 + GROUPED_APPENDS)
            .map(|id| contribution(&dir, id, &[("body", &format!("own{id}"), 1)]))
            .collect();
        let mut run: Vec<ReservedSegment> = (0..GROUPED_APPENDS)
            .map(|_| ReservedSegment {
                contributions: 1,
                layer: None,
            })
            .collect();
        let reference = append_reserved_run(
            &local,
            Some(prior.clone()),
            &contributions,
            &policy,
            &mut run,
            None,
        )
        .await
        .expect("run");
        let root = load_root(local.as_ref(), &reference).await.expect("root");
        assert_eq!(
            root.layers.len(),
            prior.layers.len() + GROUPED_APPENDS as usize,
            "one layer per append, none folded"
        );
        let named: HashSet<String> = [&prior, &root]
            .iter()
            .flat_map(|r| r.layers.iter().flat_map(|l| l.slices.iter()))
            .map(|slice| {
                slice_uri(&slice.content_hash)
                    .trim_start_matches(STORAGE_PREFIX)
                    .to_string()
            })
            .collect();
        let on_disk = slice_objects(store_dir.path());
        assert!(
            on_disk.is_subset(&named),
            "slices no root names: {:?}",
            on_disk.difference(&named).collect::<Vec<_>>()
        );
        for id in 2..2 + GROUPED_APPENDS {
            assert_eq!(
                posted_superfiles(&root, &local, &format!("own{id}")).await,
                [Uuid::from_u128(id)]
            );
        }
    }

    /// Superfiles other commits list before a retry in the move tests.
    const LANDED_FIRST: usize = 3;
    /// Documents a superfile holds of the term every tier shape shares: past
    /// one block, and past the head the fixtures keep.
    const COMMON_DOCS: u32 = 130;
    /// Documents a fixture head keeps of that term.
    const COMMON_HEAD: usize = 100;

    /// Three superfiles whose terms take every shape a run has: a tier in
    /// chunks of several blocks with tails, an inline tier, no tier, and
    /// every location kind.
    fn mixed_contributions(dir: &TempDir) -> Vec<Contribution> {
        let common = |first: u32| -> Vec<(u32, f32)> {
            (0..COMMON_DOCS)
                .map(|i| (first + i, 1.0 + i as f32 / 10.0))
                .collect()
        };
        vec![
            contribution_with_heads(
                dir,
                1,
                &[
                    ("body", "common", common(0)),
                    ("body", "rare", vec![(5, 2.0)]),
                ],
                COMMON_HEAD,
            ),
            contribution_with_heads(
                dir,
                2,
                &[
                    ("body", "common", common(1_000)),
                    ("body", "rare", vec![(7, 3.0)]),
                ],
                COMMON_HEAD,
            ),
            contribution(
                dir,
                3,
                &[
                    ("body", "common", 400),
                    ("body", "plain", 1),
                    ("body", "short", 50),
                ],
            ),
        ]
    }

    /// A retry whose root's list grew places the layer it built rather than
    /// building it again: it succeeds with the contributions' spill gone,
    /// and publishes the layer a build placed at the new length would.
    #[tokio::test]
    async fn append_reserved_places_its_layer_without_its_contributions() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, prior) = store_with_base(&dir, &policy).await;
        let merged = mixed_contributions(&dir);
        let mut reserved = None;
        append_reserved(
            &local,
            Some(prior.clone()),
            &merged,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("first attempt");

        let mut outgrown = prior;
        outgrown
            .superfiles
            .extend(repeat_n(Uuid::nil(), LANDED_FIRST));
        outgrown.id_mins.extend(repeat_n(0, LANDED_FIRST));
        let mut expected = build_layer(&merged, &policy, None).expect("build at the new base");
        expected
            .layer
            .place_at(outgrown.superfiles.len() as u32, merged.len() as u32);
        for c in &merged {
            fs::remove_file(&c.path).expect("drop the contribution spill");
        }

        let reference = append_reserved(
            &local,
            Some(outgrown),
            &merged,
            &policy,
            &mut reserved,
            None,
        )
        .await
        .expect("placed without the contributions");
        let root = load_root(local.as_ref(), &reference).await.expect("root");
        assert_eq!(root.layers.last(), Some(&expected.layer));
        assert_eq!(
            posted_superfiles(&root, &local, "rare").await,
            [1, 2].map(Uuid::from_u128)
        );
    }

    /// A compaction that loses its commit to an ingest commit moves the
    /// term-index layer it already built to the winner's length, as an
    /// append does: the root carries no padding, the index stays complete,
    /// and the merged superfile's terms route to it.
    #[test]
    fn a_compaction_retry_moves_its_term_index_layer_without_padding() {
        let (dir, faults, storage, st) = fault_table();
        for layer in 0..LAYERS {
            commit_layer(&st, layer);
        }
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (before, _) = live_and_covered(&st, &storage, &rt);
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs"));
        let peer = crate::supertable::Supertable::open(fresh_options(&local)).expect("open");
        faults.before(FaultOp::PutIfMatch, POINTER_PATH, move || {
            thread::spawn(move || commit_layer(&peer, LAYERS))
                .join()
                .expect("peer commit");
        });

        st.compact(&CompactionSettings {
            min_fill_percent: 1,
            min_superfiles_for_merge: 2,
            ..CompactionSettings::default()
        })
        .expect("compact");

        let (live, root) = live_and_covered(&st, &storage, &rt);
        // The peer published first, so the compaction's first pointer swap
        // lost and its commit landed on a retry.
        assert_eq!(live.len(), 2, "the merged superfile and the peer's");
        assert!(live.is_disjoint(&before), "every input was merged");
        assert!(
            !root.superfiles.iter().any(Uuid::is_nil),
            "the root is not padded"
        );
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .term_index_complete()
        );
        let index = TermIndex::new(root, String::new(), Arc::clone(&storage), None);
        let found: HashSet<Uuid> = rt
            .block_on(index.postings(title_id(), "shared"))
            .expect("lookup")
            .iter()
            .map(|p| index.superfile_id(p.superfile).expect("ordinal resolves"))
            .filter(|id| live.contains(id))
            .collect();
        assert_eq!(found, live, "`shared` routes to every live superfile");
    }

    /// A root layout version older than the one this engine reads.
    const OLD_ROOT_VERSION: u32 = 2;
    /// Root GETs a test counts before it stops counting.
    const ROOT_GET_PROBES: usize = 4;
    /// The URI fragment every root object carries.
    const ROOT_URI_FRAGMENT: &str = "term-index/root-";

    /// Point the table at a copy of its root stamped with layout
    /// `version`, as an engine that wrote that layout would have left it.
    fn plant_root_at_version(st: &Supertable, storage: &Arc<dyn StorageProvider>, version: u32) {
        let reference = st
            .reader()
            .expect("reader")
            .manifest()
            .term_index_ref()
            .cloned()
            .expect("reference");
        let (bytes, _) = st
            .block_on_query(storage.get(&reference.uri))
            .expect("root bytes");
        let mut bytes = bytes.to_vec();
        let at = ROOT_MAGIC.len();
        bytes[at..at + size_of::<u32>()].copy_from_slice(&version.to_le_bytes());
        st.block_on_query(stamp_with_retries(
            st.inner(),
            storage,
            "old-layout root",
            |old, _| {
                let bytes = bytes.clone();
                async move {
                    let reference = put_content_addressed(storage.as_ref(), "root", bytes).await?;
                    Ok(Some(old.with_term_index(reference, true)))
                }
            },
        ))
        .expect("publish the old root");
    }

    /// A term leaf on `title`, as SQL pruning plans one.
    fn title_leaf(term: &str) -> PruneLeaf {
        PruneLeaf::TermPresence {
            column: "title".to_owned(),
            terms: vec![term.to_owned()],
            mode: BoolMode::Or,
        }
    }

    /// A root in a layout this engine no longer reads fails every read that
    /// routes through it, naming the repair. Optimize rebuilds it and the
    /// reads work again. Both handle kinds are covered: an eager one routes
    /// per superfile, a lazy one also chooses manifest parts through the
    /// index.
    #[test]
    fn a_root_in_an_old_layout_fails_reads_until_optimize_rebuilds_it() {
        for eager_load_threshold in [u32::MAX, 0] {
            let (_dir, storage, st, _) = optimized_fragmented_table();
            plant_root_at_version(&st, &storage, OLD_ROOT_VERSION);
            drop(st);
            let options =
                || fresh_options(&storage).with_eager_load_threshold(eager_load_threshold);
            let st = Supertable::open(options()).expect("open");
            let reader = st.reader().expect("reader");
            let failures = [
                reader
                    .bm25_search("title", "alpha", 10, Bm25SearchOptions::new(), None)
                    .err(),
                reader.token_match("title", "alpha", BoolMode::Or).err(),
                reader.count("title", "alpha", BoolMode::Or).err(),
                reader.exact_match("title", "alpha").err(),
                st.block_on_query(select_superfiles(reader.manifest(), &[title_leaf("alpha")]))
                    .err(),
            ];
            for failure in failures {
                let e = InfinoError::from(failure.expect("the read fails"));
                assert!(matches!(e, InfinoError::Unsupported(_)), "{e}");
                assert!(e.to_string().contains("optimize()"), "{e}");
            }
            assert!(
                st.gc(Duration::ZERO).is_err(),
                "gc cannot derive the live set either"
            );

            // A handle that loads parts on demand refuses to compact, so it
            // runs the maintenance passes with the compact step off.
            let maintenance = match eager_load_threshold {
                0 => maintenance_only_options().with_steps(OptimizeSteps {
                    compact: false,
                    ..OptimizeSteps::default()
                }),
                _ => maintenance_only_options(),
            };
            st.optimize(&maintenance).expect("optimize");
            let reader = st.reader().expect("reader");
            assert!(reader.count("title", "alpha", BoolMode::Or).expect("count") > 0);
            assert!(
                st.block_on_query(reader.manifest().term_index())
                    .expect("the rebuilt index loads")
                    .is_some()
            );
        }
    }

    /// A root GET that fails for now fails the read as retryable I/O and is
    /// not remembered: the next read loads the root. The open reads the root
    /// first, and its failure fails neither the open nor the reads after it.
    #[test]
    fn a_transient_root_failure_fails_the_read_and_the_next_one_loads_it() {
        let (_dir, faults, storage, st) = optimized_fault_table();
        drop(st);
        faults.fail(FaultOp::Get, ROOT_URI_FRAGMENT, 2);
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        assert_eq!(faults.fired(), 1, "the open read the root");
        let reader = st.reader().expect("reader");
        let e = InfinoError::from(
            reader
                .count("title", "alpha", BoolMode::Or)
                .expect_err("the read fails"),
        );
        assert!(matches!(e, InfinoError::Io(_)), "{e}");
        assert_eq!(faults.fired(), 2, "the failure is the injected one");
        assert!(reader.count("title", "alpha", BoolMode::Or).expect("count") > 0);
    }

    /// A root that can never load is fetched once per handle, not once per
    /// query: by the open, which reads the root, and by no query after it.
    #[test]
    fn a_root_that_never_loads_is_fetched_once() {
        let (_dir, faults, storage, st) = optimized_fault_table();
        plant_root_at_version(&st, &storage, OLD_ROOT_VERSION);
        drop(st);
        let gets = Arc::new(AtomicUsize::new(0));
        for _ in 0..ROOT_GET_PROBES {
            let gets = Arc::clone(&gets);
            faults.before(FaultOp::Get, ROOT_URI_FRAGMENT, move || {
                gets.fetch_add(1, Ordering::SeqCst);
            });
        }
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        let reader = st.reader().expect("reader");
        for _ in 0..ROOT_GET_PROBES {
            assert!(reader.count("title", "alpha", BoolMode::Or).is_err());
        }
        assert_eq!(gets.load(Ordering::SeqCst), 1, "one GET for the handle");
    }

    /// A root that fails to load for now fails the optimize and writes no
    /// index object; the next optimize, with the root readable, finds the
    /// appended delta already indexed and writes nothing either.
    #[test]
    fn a_transient_root_failure_fails_optimize_and_writes_nothing() {
        let (_dir, faults, storage, st) = optimized_fault_table();
        // An appended delta, so the next optimize has a root to load.
        commit_layer(&st, LAYERS);
        drop(st);
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        faults.fail(FaultOp::Get, ROOT_URI_FRAGMENT, 1);
        faults.fail(FaultOp::PutAtomic, STORAGE_PREFIX, 1);
        let fired_before = faults.fired();
        assert!(st.optimize(&maintenance_only_options()).is_err());
        faults.clear();
        assert_eq!(
            faults.fired(),
            fired_before + 1,
            "the root GET failed and no index object was written"
        );
        assert!(!optimize_writes_term_index(&st, &faults));
    }

    /// A slice the root names that is gone is read around: the index only
    /// narrows which superfiles a read opens, so reads answer as a table
    /// without one does, with the rows they had before the slice went. The
    /// read that finds it gone fails; every read after it works, and
    /// optimize rebuilds the index.
    #[test]
    fn a_missing_slice_is_read_around_until_optimize_rebuilds_it() {
        let (dir, storage, st, _) = optimized_fragmented_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let reader = st.reader().expect("reader");
        let count = reader.count("title", "alpha", BoolMode::Or).expect("count");
        let rows = reader
            .token_match("title", "alpha", BoolMode::Or)
            .expect("token match")
            .len();
        assert!(count > 0);
        drop(reader);
        drop(st);
        for slice in root.layers.iter().flat_map(|s| s.slices.iter()) {
            fs::remove_file(dir.path().join(slice_uri(&slice.content_hash))).expect("remove slice");
        }
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        let reader = st.reader().expect("reader");
        let first = reader
            .token_match("title", "alpha", BoolMode::Or)
            .expect_err("the read that finds a slice gone fails");
        assert!(first.to_string().contains("not found"), "{first}");
        assert_eq!(
            reader
                .token_match("title", "alpha", BoolMode::Or)
                .expect("the next read works")
                .len(),
            rows
        );
        assert_eq!(
            reader.count("title", "alpha", BoolMode::Or).expect("count"),
            count
        );
        drop(reader);

        maintenance_only_optimize(&st);
        let reader = st.reader().expect("reader");
        assert!(
            st.block_on_query(reader.manifest().term_index())
                .expect("the rebuilt index loads")
                .is_some()
        );
        assert_eq!(
            reader.count("title", "alpha", BoolMode::Or).expect("count"),
            count
        );
    }

    /// A commit after a read found a slice gone does not hand the slice on:
    /// it restarts the index from its own superfiles, so the first read
    /// through each later root works, with every row, and optimize rebuilds
    /// the rest. Carrying the gone slice into each new root failed the first
    /// read after every commit.
    #[test]
    fn commits_after_a_read_found_a_slice_gone_do_not_carry_it() {
        let (dir, storage, st, _) = optimized_fragmented_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let mut alpha = st
            .reader()
            .expect("reader")
            .count("title", "alpha", BoolMode::Or)
            .expect("count");
        drop(st);
        let gone: HashSet<String> = root
            .layers
            .iter()
            .flat_map(|layer| layer.slices.iter())
            .map(|slice| slice_uri(&slice.content_hash))
            .collect();
        for uri in &gone {
            fs::remove_file(dir.path().join(uri)).expect("remove slice");
        }
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        st.reader()
            .expect("reader")
            .token_match("title", "alpha", BoolMode::Or)
            .expect_err("the read that finds a slice gone fails");

        for layer in 0..LAYERS {
            alpha += commit_layer(&st, LAYERS + layer);
            let reader = st.reader().expect("reader");
            reader
                .token_match("title", "alpha", BoolMode::Or)
                .expect("the first read through the commit's root works");
            assert_eq!(
                reader.count("title", "alpha", BoolMode::Or).expect("count"),
                alpha
            );
            let (_, latest) = live_and_covered(&st, &storage, &rt);
            assert!(
                object_uris(&latest).all(|uri| !gone.contains(&uri)),
                "commit {layer} handed on a gone slice"
            );
            assert!(!reader.manifest().term_index_complete());
        }

        maintenance_only_optimize(&st);
        let reader = st.reader().expect("reader");
        assert!(reader.manifest().term_index_complete());
        assert_eq!(
            reader.count("title", "alpha", BoolMode::Or).expect("count"),
            alpha
        );
    }

    /// A commit that writes no term-index layer, here one carrying list
    /// metadata only, keeps what reads found gone: the root it carries is read
    /// around from the first read after it, and the next append does not hand
    /// the gone slice on. Each commit used to start its manifest with nothing
    /// noted, so the first read after it failed again.
    #[test]
    fn a_commit_with_no_layer_keeps_what_reads_found_gone() {
        let (dir, storage, st, _) = optimized_fragmented_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        let mut alpha = st
            .reader()
            .expect("reader")
            .count("title", "alpha", BoolMode::Or)
            .expect("count");
        drop(st);
        let gone: HashSet<String> = root
            .layers
            .iter()
            .flat_map(|layer| layer.slices.iter())
            .map(|slice| slice_uri(&slice.content_hash))
            .collect();
        for uri in &gone {
            fs::remove_file(dir.path().join(uri)).expect("remove slice");
        }
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        st.reader()
            .expect("reader")
            .token_match("title", "alpha", BoolMode::Or)
            .expect_err("the read that finds a slice gone fails");

        let before = st.inner().manifest.load().manifest_id;
        persist_list_metadata(st.inner(), CommitListMetadata::default()).expect("metadata commit");
        let reader = st.reader().expect("reader");
        assert!(reader.manifest().manifest_id > before, "the commit landed");
        reader
            .token_match("title", "alpha", BoolMode::Or)
            .expect("the first read after the commit works");
        assert_eq!(
            reader.count("title", "alpha", BoolMode::Or).expect("count"),
            alpha
        );

        alpha += commit_layer(&st, LAYERS);
        let (_, latest) = live_and_covered(&st, &storage, &rt);
        assert!(
            object_uris(&latest).all(|uri| !gone.contains(&uri)),
            "the append handed on a gone slice"
        );
        assert_eq!(
            st.reader()
                .expect("reader")
                .count("title", "alpha", BoolMode::Or)
                .expect("count"),
            alpha
        );
    }

    /// A read through storage under a prefix (a companion table's) notes a
    /// gone object as the root names it, not as the prefixed key storage
    /// reports, so a root that still names it is found out.
    #[test]
    fn a_gone_slice_read_under_a_prefix_is_noted_as_the_root_names_it() {
        let (dir, storage, st, _) = optimized_fragmented_table();
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let (_, root) = live_and_covered(&st, &storage, &rt);
        drop(st);
        let gone: HashSet<String> = root
            .layers
            .iter()
            .flat_map(|layer| layer.slices.iter())
            .map(|slice| slice_uri(&slice.content_hash))
            .collect();
        for uri in &gone {
            fs::remove_file(dir.path().join(uri)).expect("remove slice");
        }
        // The same objects, reached through the parent directory with the
        // table's directory as the prefix.
        let parent = dir.path().parent().expect("parent");
        let name = dir
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .expect("dir name");
        let prefixed: Arc<dyn StorageProvider> = Arc::new(PrefixedStorageProvider::new(
            Arc::new(LocalFsStorageProvider::new(parent).expect("provider")),
            name,
        ));
        let noted = GoneObjects::default();
        let index = TermIndex::new(root.clone(), String::new(), Arc::clone(&prefixed), None)
            .noting_gone_in(noted.clone());
        rt.block_on(index.postings(title_id(), "alpha"))
            .expect_err("a slice is gone");

        let found = rt
            .block_on(noted.still_gone(prefixed.as_ref(), &root))
            .expect("storage answers");
        assert!(
            found.is_some_and(|uri| gone.contains(&uri)),
            "the gone slice is noted by the name the root gives it"
        );
    }

    /// A commit on a table whose root is in an old layout succeeds: the
    /// index restarts from the commit's own superfiles, marked incomplete,
    /// and reads work again before any optimize.
    #[test]
    fn a_commit_over_an_old_layout_root_restarts_the_index() {
        let (_dir, storage, st, _) = optimized_fragmented_table();
        plant_root_at_version(&st, &storage, OLD_ROOT_VERSION);
        drop(st);
        let st = Supertable::open(fresh_options(&storage)).expect("open");
        commit_layer(&st, LAYERS);
        let reader = st.reader().expect("reader");
        assert!(
            !reader.manifest().term_index_complete(),
            "the restarted index lists only the new superfiles"
        );
        assert!(reader.count("title", "alpha", BoolMode::Or).expect("count") > 0);
    }

    /// Heads for `n` documents at descending keys from `base`.
    fn head_docs(base: f32, n: u32) -> Vec<(u32, f32)> {
        (0..n).map(|i| (i * 3, base + i as f32 * 0.01)).collect()
    }

    /// One of the three superfiles of [`tier_shapes`].
    fn tier_shape(dir: &TempDir, id: u128, alpha: u32, beta: u32, delta: u32) -> Contribution {
        contribution_with_heads(
            dir,
            id,
            &[
                ("body", "alpha", head_docs(id as f32, alpha)),
                ("body", "beta", head_docs(0.3, beta)),
                ("body", "gamma", head_docs(0.5, 2)),
                ("body", "delta", head_docs(0.7, delta)),
            ],
            1000,
        )
    }

    /// Three superfiles whose terms reach every shape a merge's tier can
    /// take: chunked groups of one and two ranks (`alpha`), exact multiples
    /// of a block (`delta`), one superfile inline beside one chunked
    /// (`beta`), and a term small enough to stay inline (`gamma`). Returns
    /// the merge sources — the base build over superfiles 1 and 2 and the
    /// delta over 3 — spilled under `dir`.
    fn tier_shapes(dir: &TempDir, policy: &BuildPolicy) -> Vec<Vec<SliceFile>> {
        let base = build(
            &[tier_shape(dir, 1, 60, 5, 64), tier_shape(dir, 2, 60, 2, 2)],
            policy,
        )
        .expect("base");
        let delta = build_onto(
            base.root.clone(),
            &[tier_shape(dir, 3, 90, 30, 128)],
            policy,
        )
        .expect("delta");
        spill_tiers(dir.path(), &base.root.layers[0].slices, base.tiers).expect("spill base tiers");
        spill_tiers(dir.path(), &delta.root.layers[1].slices, delta.tiers)
            .expect("spill delta tiers");
        vec![
            spill_slices(dir.path(), &base.root.layers[0], base.slices).expect("spill base"),
            spill_slices(dir.path(), &delta.root.layers[1], delta.slices).expect("spill delta"),
        ]
    }

    /// The merge of `sources` under `policy`, with and without splicing,
    /// must agree byte for byte: the splice is a shortcut for the
    /// decoding path, never a different result.
    fn assert_splice_matches_decoding(
        sources: &[Vec<SliceFile>],
        ordinals: &[Option<u32>],
        policy: &BuildPolicy,
    ) -> build::MergedLayer {
        let spliced = merge_layers(sources, ordinals, policy).expect("spliced merge");
        let decoding = merge_layers(
            sources,
            ordinals,
            &BuildPolicy {
                splice_tiers: false,
                ..policy.clone()
            },
        )
        .expect("decoding merge");
        assert_eq!(spliced.slices, decoding.slices, "slices agree");
        assert_eq!(spliced.tiers, decoding.tiers, "tier objects agree");
        assert_eq!(spliced.layer, decoding.layer, "layers agree");
        spliced
    }

    /// The entries of `term` in a merged output.
    fn entries_of(merged: &build::MergedLayer, term: &str) -> usize {
        merged_terms(merged)
            .iter()
            .find(|(key, _, _)| key == &fid("body").term_key(term))
            .map(|(_, _, entries)| entries.len())
            .expect("the term is in the merge")
    }

    /// Over every tier shape, a merge that splices writes what the
    /// decoding merge writes, which is what a fresh build over the
    /// surviving superfiles writes when no source was truncated.
    #[test]
    fn a_spliced_merge_writes_what_the_decoding_merge_writes() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: 4096,
            tier_entries_per_term: 1_000,
            ..BuildPolicy::default()
        };
        let sources = tier_shapes(&dir, &policy);
        let merged = assert_splice_matches_decoding(&sources, &[Some(0), None, Some(1)], &policy);
        let fresh = build(
            &[
                tier_shape(&dir, 1, 60, 5, 64),
                tier_shape(&dir, 3, 90, 30, 128),
            ],
            &policy,
        )
        .expect("fresh");
        assert_eq!(merged.slices, fresh.slices, "a fresh build's slices");
        assert_eq!(merged.tiers, fresh.tiers, "a fresh build's tier objects");
        assert_eq!(
            entries_of(&merged, "beta"),
            35,
            "the inline head of one superfile sits beside the chunked head of the other"
        );
    }

    /// A budget below what the groups hold, or a depth below a group's
    /// size, sends the term down the decoding path; the two paths still
    /// agree, and the merge cuts the tier to the policy.
    #[test]
    fn a_splice_declines_a_cut_and_the_paths_still_agree() {
        let wide = BuildPolicy {
            slice_target_bytes: 4096,
            tier_entries_per_term: 1_000,
            ..BuildPolicy::default()
        };
        for (policy, cap) in [
            (
                BuildPolicy {
                    tier_entries_per_term: 100,
                    ..wide.clone()
                },
                100,
            ),
            (
                BuildPolicy {
                    head_depth_per_superfile: 64,
                    ..wide.clone()
                },
                3 * 64,
            ),
        ] {
            let dir = TempDir::new().expect("tempdir");
            let sources = tier_shapes(&dir, &wide);
            let merged =
                assert_splice_matches_decoding(&sources, &[Some(0), Some(1), Some(2)], &policy);
            let held = entries_of(&merged, "alpha");
            assert!(
                held <= cap && held < 60 + 60 + 90,
                "the merge cut alpha's tier to the policy: {held} entries, cap {cap}"
            );
        }
    }

    /// A term chunked in its sources can hold eight entries or fewer once
    /// the merge drops superfiles; the decoding path then keeps the tier
    /// inline in the run, and the splice must step aside rather than write
    /// chunks for it.
    #[test]
    fn a_splice_declines_a_tier_that_shrinks_to_inline() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: 4096,
            tier_entries_per_term: 1_000,
            ..BuildPolicy::default()
        };
        let sources = tier_shapes(&dir, &policy);
        // Only superfile 2 survives: `delta` falls from 64 + 2 entries,
        // chunked in the base layer, to its 2.
        let merged = assert_splice_matches_decoding(&sources, &[None, Some(0), None], &policy);
        assert_eq!(entries_of(&merged, "delta"), 2);
        let bytes = bytes_of(&merged.slices[0].1);
        let run = Slice::open(&bytes)
            .expect("open")
            .run(&fid("body").term_key("delta"))
            .expect("run")
            .expect("delta is in the merge");
        assert!(
            run.tier
                .as_ref()
                .is_some_and(|t| t.chunks.is_empty() && t.inline.len() == 2),
            "the merged tier sits inline in the run: {:?}",
            run.tier
        );
    }

    /// A tier read in windows smaller than a chunk crosses a window on
    /// nearly every term and writes what the default window writes.
    #[test]
    fn tier_windows_of_any_size_read_the_same_bytes() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: 4096,
            tier_entries_per_term: 1_000,
            ..BuildPolicy::default()
        };
        let sources = tier_shapes(&dir, &policy);
        let ordinals = [Some(0), None, Some(1)];
        let wide = merge_layers(&sources, &ordinals, &policy).expect("merge");
        for window in [1u64, 64, 4096] {
            let narrow = merge_layers(
                &sources,
                &ordinals,
                &BuildPolicy {
                    tier_read_window_bytes: window,
                    ..policy.clone()
                },
            )
            .expect("merge");
            assert_eq!(narrow.slices, wide.slices, "window {window}: slices");
            assert_eq!(narrow.tiers, wide.tiers, "window {window}: tiers");
        }
    }

    /// A slice's dictionary, read apart from its postings, names every
    /// block in key order, with run and chunk offsets that rise with the
    /// keys.
    #[test]
    fn block_starts_cover_every_block_in_order() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            tier_entries_per_term: 100_000,
            ..BuildPolicy::default()
        };
        let built = build(&[range_contribution(&dir, 1)], &policy).expect("build");
        assert_eq!(built.slices.len(), 1, "one slice at the default target");
        let bytes = bytes_of(&built.slices[0].1);
        let terms = Slice::open(&bytes)
            .expect("open")
            .terms_after(None, usize::MAX, usize::MAX)
            .expect("terms");
        let header = SliceHeader::decode(&bytes).expect("header");
        let dictionary = format::SliceDictionary::open(header, &bytes).expect("dictionary");
        let starts = dictionary.block_starts().expect("starts");
        assert_eq!(starts.len(), terms.len().div_ceil(TERM_BLOCK_SIZE));
        for (i, start) in starts.iter().enumerate() {
            assert_eq!(
                start.key,
                terms[i * TERM_BLOCK_SIZE].0,
                "block {i} names its first key"
            );
        }
        assert!(
            starts
                .windows(2)
                .all(|w| w[0].postings_at < w[1].postings_at),
            "runs sit in key order"
        );
        let chunked: Vec<u64> = starts
            .iter()
            .filter_map(|start| {
                let at = (dictionary.postings_start() + start.postings_at) as usize;
                let run = &bytes[at..at + start.run_len as usize];
                dictionary.tier_at(run).expect("run")
            })
            .collect();
        assert!(!chunked.is_empty(), "some blocks start with a chunked tier");
        assert!(
            chunked.windows(2).all(|w| w[0] < w[1]),
            "chunks sit in key order"
        );
        assert!(
            starts
                .last()
                .is_some_and(|s| s.postings_at < dictionary.postings_len())
        );
    }

    /// Ranges are cut by the bytes they would merge, so a hot key range —
    /// terms carrying most of the tier bytes — is spread over ranges that
    /// hold fewer terms each, cut inside a slice, and the merge in key ranges
    /// still writes the terms the one-writer merge writes.
    #[test]
    fn range_cuts_fall_by_weight_not_by_slice() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: 8 << 10,
            tier_entries_per_term: 100_000,
            merge_ranges: Some(4),
            ..BuildPolicy::default()
        };
        let names: Vec<String> = (0..600).map(|i| format!("t{i:04}")).collect();
        let hot = |id: u128| {
            let entries: Vec<(&str, &str, Vec<(u32, f32)>)> = names
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let n = if (200..400).contains(&i) { 60 } else { 20 };
                    (
                        "body",
                        t.as_str(),
                        head_docs(id as f32 + i as f32 * 0.001, n),
                    )
                })
                .collect();
            contribution_with_heads(&dir, id, &entries, 1000)
        };
        // The build runs as one range, so its slices are cut by size alone:
        // a build in ranges weighs its contributions, which carry the heads
        // a merge weighs, and would cut its slices where the merge cuts.
        let built = build(
            &[hot(1), hot(2), hot(3)],
            &BuildPolicy {
                merge_ranges: Some(1),
                ..policy.clone()
            },
        )
        .expect("build");
        spill_tiers(dir.path(), &built.root.layers[0].slices, built.tiers).expect("spill tiers");
        let sources = vec![
            spill_slices(dir.path(), &built.root.layers[0], built.slices).expect("spill slices"),
        ];
        let ranges = key_ranges(&sources, &policy).expect("ranges");
        assert_eq!(ranges.len(), 4, "four ranges: {ranges:?}");
        let slice_starts: Vec<&[u8]> = sources[0].iter().map(|f| f.first_key.as_slice()).collect();
        let cuts: Vec<&[u8]> = ranges.iter().filter_map(|(s, _)| s.as_deref()).collect();
        assert!(
            cuts.iter().any(|c| !slice_starts.contains(c)),
            "a cut falls inside a slice: {cuts:?}"
        );
        let in_range = |t: &str, (s, e): &(Option<Vec<u8>>, Option<Vec<u8>>)| {
            let k = fid("body").term_key(t);
            s.as_ref().is_none_or(|s| *s <= k) && e.as_ref().is_none_or(|e| k < *e)
        };
        let counts: Vec<usize> = ranges
            .iter()
            .map(|r| names.iter().filter(|t| in_range(t, r)).count())
            .collect();
        let hot_range = ranges
            .iter()
            .position(|r| in_range("t0300", r))
            .expect("the hot range is in a range");
        let most = counts.iter().copied().max().unwrap_or(0);
        assert!(
            counts[hot_range] < most && counts[hot_range] * 2 < names.len(),
            "a hot range holds fewer terms than a cold one: {counts:?}"
        );
        let ordinals = [Some(0), Some(1), Some(2)];
        let many = merge_layers(&sources, &ordinals, &policy).expect("merge");
        let one = merge_layers(
            &sources,
            &ordinals,
            &BuildPolicy {
                merge_ranges: Some(1),
                ..policy.clone()
            },
        )
        .expect("merge");
        assert_eq!(merged_terms(&many), merged_terms(&one));
    }

    /// One failed object fails the whole transfer, download and upload
    /// alike, rather than a partial result.
    #[test]
    fn one_failed_object_fails_the_transfer() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy {
            slice_target_bytes: 2048,
            tier_entries_per_term: 100_000,
            ..BuildPolicy::default()
        };
        let built = build(&[range_contribution(&dir, 1)], &policy).expect("build");
        assert!(built.slices.len() >= 4, "{} slices", built.slices.len());
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let faulty = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let rt = tokio::runtime::Runtime::new().expect("runtime");

        faults.fail(FaultOp::PutAtomic, "term-index/slice-", 1);
        let put = rt.block_on(write_slices(&faulty, built.slices.clone()));
        assert!(put.is_err(), "a failed put fails the upload");
        assert_eq!(faults.fired(), 1);

        let reference = rt.block_on(write_built(&local, built)).expect("write");
        let root = rt
            .block_on(load_root(local.as_ref(), &reference))
            .expect("root");
        let scratch = TempDir::new().expect("scratch");
        faults.fail(FaultOp::Get, "term-index/slice-", 1);
        let got = rt.block_on(download_layers(&faulty, &root.layers, scratch.path(), None));
        assert!(got.is_err(), "a failed fetch fails the download");
        assert_eq!(faults.fired(), 2);
        let good = rt.block_on(download_layers(&local, &root.layers, scratch.path(), None));
        assert!(good.is_ok(), "the same download succeeds without the fault");

        // A fold uploads each range's objects as the range finishes; one
        // failed put still fails the fold, so no root names what did not land.
        // A refused put, not a transient one: the fold can write a slice this
        // store already holds, and a transient failure on a stored object is
        // taken as landed.
        faults.fail_with(
            FaultKind::PermissionDenied,
            FaultOp::PutAtomic,
            "term-index/slice-",
            1,
        );
        let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
        let ranged = BuildPolicy {
            merge_ranges: Some(4),
            ..policy.clone()
        };
        let folded = rt.block_on(fold_layers(
            &faulty,
            &root.layers,
            &ordinals,
            &ranged,
            &FoldIo::default(),
            &HashSet::new(),
            None,
        ));
        assert!(folded.is_err(), "a failed put fails the fold");
        assert_eq!(faults.fired(), 3);
        let folded = rt.block_on(fold_layers(
            &local,
            &root.layers,
            &ordinals,
            &ranged,
            &FoldIo::default(),
            &HashSet::new(),
            None,
        ));
        assert!(folded.is_ok(), "the same fold succeeds without the fault");
    }

    /// A slice kept in the reuse directory without its tier object, which a
    /// failed link or an eviction can leave, is streamed whole: the fold
    /// writes what a downloaded fold writes.
    #[test]
    fn a_kept_slice_without_its_tier_is_streamed() {
        let dir = TempDir::new().expect("tempdir");
        let policy = range_policy();
        let built = build(
            &[range_contribution(&dir, 1), range_contribution(&dir, 2)],
            &policy,
        )
        .expect("build");
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reference = rt.block_on(write_built(&local, built)).expect("write");
        let root = rt
            .block_on(load_root(local.as_ref(), &reference))
            .expect("root");
        let slices: Vec<&SliceRef> = root.layers.iter().flat_map(|layer| &layer.slices).collect();
        assert!(slices.iter().any(|slice| slice.tier.is_some()));
        let reuse = TempDir::new().expect("reuse");
        for slice in &slices {
            let bytes =
                fs::read(store_dir.path().join(slice_uri(&slice.content_hash))).expect("slice");
            fs::write(slice_file_path(reuse.path(), &slice.content_hash), bytes).expect("keep");
        }
        let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
        let ranged = BuildPolicy {
            merge_ranges: Some(4),
            one_mark_slices_per_range: 1,
            ..policy.clone()
        };
        let streamed = FoldIo {
            stream: Some(streams_whenever_cut_at_one_mark()),
            reuse_dir: Some(reuse.path().to_path_buf()),
            ..FoldIo::default()
        };
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let faulty = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let fold = |io: &FoldIo| {
            rt.block_on(fold_layers(
                &faulty,
                &root.layers,
                &ordinals,
                &ranged,
                io,
                &HashSet::new(),
                None,
            ))
            .expect("fold")
        };
        let ranged_tier = flag_tier_range_get(&faults);
        let downloaded = fold(&FoldIo::default());
        assert!(
            !ranged_tier.load(Ordering::SeqCst),
            "a download reads tiers whole"
        );
        assert_eq!(fold(&streamed), downloaded);
        assert!(ranged_tier.load(Ordering::SeqCst), "the tier is streamed");
    }

    /// A budget that streams every fold its policy cuts at one mark per
    /// slice, however small.
    fn streams_whenever_cut_at_one_mark() -> FoldBudget {
        FoldBudget {
            memory_bytes: u64::MAX,
            ranges: 1,
            cursors: usize::MAX,
            cache_bytes: 0,
        }
    }

    /// Fragment of every tier object's storage URI.
    const TIER_URI_FRAGMENT: &str = "term-index/tier-";

    /// A flag the first ranged read of a tier object through `faults` sets:
    /// what a streamed fold does and a downloaded one does not.
    fn flag_tier_range_get(faults: &FaultStorage) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&flag);
        faults.before(FaultOp::GetRange, TIER_URI_FRAGMENT, move || {
            set.store(true, Ordering::SeqCst)
        });
        flag
    }

    /// Two layers of several slices each, some with tier objects, stored in
    /// a local store: what a streamed fold reads. Returns the store's
    /// directory, the store and the root naming the layers.
    fn stored_two_layers(
        rt: &Runtime,
        policy: &BuildPolicy,
    ) -> (TempDir, Arc<dyn StorageProvider>, Root) {
        let dir = TempDir::new().expect("tempdir");
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let base = build(&[range_contribution(&dir, 1)], policy).expect("base");
        let base_root = base.root.clone();
        rt.block_on(write_built(&local, base)).expect("write base");
        let delta = build_onto(
            base_root,
            &[range_contribution(&dir, 2), range_contribution(&dir, 3)],
            policy,
        )
        .expect("delta");
        let reference = rt
            .block_on(write_built(&local, delta))
            .expect("write delta");
        let root = rt
            .block_on(load_root(local.as_ref(), &reference))
            .expect("root");
        assert_eq!(root.layers.len(), 2);
        assert!(root.layers.iter().all(|layer| layer.slices.len() >= 4));
        assert!(
            root.layers
                .iter()
                .flat_map(|layer| &layer.slices)
                .any(|slice| slice.tier.is_some())
        );
        (store_dir, local, root)
    }

    /// A fold that streams its inputs from storage writes the layer a fold
    /// that downloads them writes. Small windows make a streamed tier read
    /// span several of them, so the window fetched ahead, the join across
    /// windows and the doubling all run; two layers of several slices each
    /// make the key ranges cut at one mark per slice from remote weights.
    #[test]
    fn a_streamed_fold_writes_what_a_downloaded_fold_writes() {
        let policy = BuildPolicy {
            one_mark_slices_per_range: 2,
            remote_tier_window_bytes: 64,
            remote_tier_window_max_bytes: 256,
            tier_read_window_bytes: 64,
            ..range_policy()
        };
        let rt = Runtime::new().expect("runtime");
        let (_store_dir, local, root) = stored_two_layers(&rt, &policy);
        let ranged = BuildPolicy {
            merge_ranges: Some(4),
            ..policy
        };
        let sources = rt
            .block_on(stream_sources(
                &local,
                &root.layers,
                None,
                &Mutex::default(),
            ))
            .expect("sources");
        let firsts: HashSet<&[u8]> = root
            .layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .map(|slice| slice.first_key.as_slice())
            .collect();
        let ranges = build::key_ranges(&sources, &ranged).expect("ranges");
        assert!(ranges.len() > 1);
        assert!(
            ranges
                .iter()
                .filter_map(|(start, _)| start.as_deref())
                .all(|key| firsts.contains(key)),
            "cut at one mark per slice"
        );
        let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
        let streamed = FoldIo {
            stream: Some(streams_whenever_cut_at_one_mark()),
            ..FoldIo::default()
        };
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let faulty = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let fold = |io: &FoldIo| {
            rt.block_on(fold_layers(
                &faulty,
                &root.layers,
                &ordinals,
                &ranged,
                io,
                &HashSet::new(),
                None,
            ))
            .expect("fold")
        };
        let ranged_tier = flag_tier_range_get(&faults);
        let downloaded = fold(&FoldIo::default());
        assert!(
            !ranged_tier.load(Ordering::SeqCst),
            "a download reads tiers whole"
        );
        assert_eq!(fold(&streamed), downloaded);
        assert!(ranged_tier.load(Ordering::SeqCst), "tiers are streamed");
    }

    /// A streamed tier window is checked block by block, as a download
    /// checks the whole object: a flipped byte in a block body fails the
    /// fold as a mismatch, which calls for a rebuild, rather than merging
    /// altered entries under fresh CRCs.
    #[test]
    fn a_streamed_fold_refuses_a_corrupt_tier_block() {
        let rt = Runtime::new().expect("runtime");
        let policy = BuildPolicy {
            merge_ranges: Some(4),
            one_mark_slices_per_range: 1,
            ..range_policy()
        };
        let (store_dir, local, root) = stored_two_layers(&rt, &policy);
        // A tier object ends with its last chunk's last block body.
        for tier in root
            .layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .filter_map(|slice| slice.tier)
        {
            let path = store_dir.path().join(tier_uri(&tier));
            let mut bytes = fs::read(&path).expect("tier");
            *bytes.last_mut().expect("a non-empty tier") ^= 0xff;
            fs::write(&path, bytes).expect("corrupt");
        }
        let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
        let fold = |io: &FoldIo| {
            rt.block_on(fold_layers(
                &local,
                &root.layers,
                &ordinals,
                &policy,
                io,
                &HashSet::new(),
                None,
            ))
        };
        let streamed = FoldIo {
            stream: Some(streams_whenever_cut_at_one_mark()),
            ..FoldIo::default()
        };
        for (io, what) in [(&streamed, "streamed"), (&FoldIo::default(), "downloaded")] {
            match fold(io) {
                Err(TermIndexError::HashMismatch) => {}
                other => panic!("a {what} fold of a corrupt tier: {other:?}"),
            }
        }
    }

    /// A layer of `slices` one-key slices, each naming a tier object; no
    /// object is stored.
    fn tiered_layer(slices: usize) -> Layer {
        Layer {
            slices: (0..slices as u32)
                .map(|i| {
                    let key = i.to_be_bytes().to_vec();
                    SliceRef {
                        first_key: key.clone(),
                        last_key: key.clone(),
                        content_hash: ContentHash::of(&key),
                        tier: Some(ContentHash::of(&[key.as_slice(), b"tier"].concat())),
                        len: 1,
                        index_end: 0,
                    }
                })
                .collect(),
            ..Layer::default()
        }
    }

    /// A provider that forwards what it must to a local directory and
    /// leaves listing at the trait default, which lists nothing.
    #[derive(Debug)]
    struct Unlisted(LocalFsStorageProvider);

    #[async_trait]
    impl StorageProvider for Unlisted {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.0.head(uri).await
        }
        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            self.0.get(uri).await
        }
        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
            self.0.get_range(uri, range).await
        }
        async fn put_atomic(
            &self,
            uri: &str,
            bytes: Bytes,
        ) -> Result<Option<String>, StorageError> {
            self.0.put_atomic(uri, bytes).await
        }
        async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
            self.0.put_overwrite(uri, bytes).await
        }
        async fn put_if_match(
            &self,
            uri: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<Option<String>, StorageError> {
            self.0.put_if_match(uri, bytes, expected_etag).await
        }
        async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
            self.0.put_multipart(uri).await
        }
        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.0.delete(uri).await
        }
    }

    /// A tier object gone from storage when a streamed fold sizes it calls
    /// for a rebuild, as a download's miss does, whether a HEAD or, past
    /// [`CHECK_LIST_MIN_OBJECTS`] unknown lengths, a listing finds it gone.
    #[test]
    fn a_streamed_fold_missing_a_tier_calls_for_rebuild() {
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let rt = Runtime::new().expect("runtime");
        for slices in [1, CHECK_LIST_MIN_OBJECTS + 1] {
            match rt.block_on(stream_sources(
                &local,
                &[tiered_layer(slices)],
                None,
                &Mutex::default(),
            )) {
                Err(e) if e.calls_for_rebuild() => {}
                other => panic!("{slices} absent tiers: {other:?}"),
            }
        }
    }

    /// A failed HEAD ends the sizing of a streamed fold's tiers: the HEADs
    /// not yet sent are dropped, so an outage fails the fold after one wave
    /// instead of after every tier's retries.
    #[test]
    fn a_failed_tier_head_stops_the_rest() {
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let faults = FaultStorage::wrap(local);
        faults.fail(FaultOp::Head, TIER_URI_FRAGMENT, usize::MAX);
        let faulty = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let tiers = 4 * TIER_HEAD_CONCURRENCY;
        assert!(
            tiers <= CHECK_LIST_MIN_OBJECTS,
            "sized by HEADs, not a listing"
        );
        let rt = Runtime::new().expect("runtime");
        let sized = rt.block_on(stream_sources(
            &faulty,
            &[tiered_layer(tiers)],
            None,
            &Mutex::default(),
        ));
        assert!(sized.is_err());
        assert!(
            faults.fired() < tiers,
            "every tier was asked: {}",
            faults.fired()
        );
    }

    /// Past [`CHECK_LIST_MIN_OBJECTS`] unknown tier lengths, a store whose
    /// listing is empty is asked tier by tier, as
    /// [`check_objects_listing_past`] asks it, rather than read as having
    /// lost every tier; a tier truly gone still calls for a rebuild.
    #[test]
    fn a_streamed_fold_sizes_tiers_by_head_when_the_listing_is_empty() {
        let store_dir = TempDir::new().expect("store");
        let unlisted: Arc<dyn StorageProvider> = Arc::new(Unlisted(
            LocalFsStorageProvider::new(store_dir.path()).expect("local"),
        ));
        let rt = Runtime::new().expect("runtime");
        let layer = tiered_layer(CHECK_LIST_MIN_OBJECTS + 1);
        let tiers: Vec<ContentHash> = layer.slices.iter().filter_map(|s| s.tier).collect();
        let body = Bytes::from_static(b"tier");
        for tier in &tiers {
            rt.block_on(unlisted.put_overwrite(&tier_uri(tier), body.clone()))
                .expect("put tier");
        }
        let tier_lens = Mutex::default();
        let sources = rt
            .block_on(stream_sources(
                &unlisted,
                std::slice::from_ref(&layer),
                None,
                &tier_lens,
            ))
            .expect("every tier is stored");
        assert_eq!(sources[0].len(), tiers.len());
        assert!(
            tiers
                .iter()
                .all(|tier| tier_lens.lock().expect("lens").get(tier) == Some(&(body.len() as u64))),
            "each tier's length comes from its HEAD"
        );
        rt.block_on(unlisted.delete(&tier_uri(&tiers[0])))
            .expect("delete");
        match rt.block_on(stream_sources(&unlisted, &[layer], None, &Mutex::default())) {
            Err(e) if e.calls_for_rebuild() => {}
            other => panic!("a lost tier behind an empty listing: {other:?}"),
        }
    }

    /// A fold planned with a budget of many key ranges still writes a small
    /// run as one range: the budget caps the width, and the merge's size
    /// floor decides it.
    #[tokio::test]
    async fn a_small_fold_writes_one_slice_whatever_the_budget_width() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let mut root = base;
        for id in 2..=FOLD_FAN_OUT as u128 {
            root = commit_delta(&dir, &local, root, id, false, &policy).await;
        }
        let live: HashSet<Uuid> = root.superfiles.iter().copied().collect();
        let wide = FoldBudget {
            memory_bytes: FoldBudget::fold_bytes(FOLD_FAN_OUT, 8),
            ranges: 8,
            cursors: usize::MAX,
            cache_bytes: u64::MAX,
        };
        let fold = plan_fold_at_optimize(&root, &live, u64::MAX, wide, false, None)
            .expect("a fold is due");
        assert!(fold.ranges() > 1, "the budget allows more than one range");
        let root = fold_at_optimize(&local, &root, fold, &policy, &FoldIo::default(), None)
            .await
            .expect("fold");
        assert_eq!(root.layers.len(), 1);
        assert_eq!(root.layers[0].slices.len(), 1, "a small run is one range");
    }

    /// A failed put ends the upload while the merge still holds its sink
    /// open, so the merge's next send fails and the merge stops.
    #[test]
    fn a_failed_put_ends_the_upload_before_the_merge_finishes() {
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let faults = FaultStorage::wrap(local);
        let faulty = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        faults.fail(FaultOp::PutAtomic, STORAGE_PREFIX, 1);
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        rt.block_on(async {
            let (sink, objects) = unbounded_channel();
            let object = b"one object".to_vec();
            sink.send((
                "slice",
                ContentHash::of(&object),
                BuiltBytes::Resident(object),
            ))
            .expect("send");
            let uploaded = tokio::time::timeout(
                Duration::from_secs(30),
                upload_objects(faulty, objects, None, Arc::default(), HashSet::new()),
            )
            .await;
            assert!(
                matches!(uploaded, Ok(Err(_))),
                "the failed put ends the upload with the sink still open: {uploaded:?}"
            );
            let next = b"next object".to_vec();
            assert!(
                sink.send(("slice", ContentHash::of(&next), BuiltBytes::Resident(next)))
                    .is_err(),
                "the merge's next send sees the uploader gone"
            );
        });
        assert_eq!(faults.fired(), 1);
    }

    /// One mark per slice is taken only when each layer has about a slice
    /// per range: layers of one slice each, every one spanning the key
    /// space, would put every mark at the start.
    #[test]
    fn one_mark_per_slice_needs_slices_spread_over_each_layer() {
        let even = |layers: usize, slices: usize| vec![(slices, slices as u64 * 1000); layers];
        assert!(build::one_mark_per_slice(&even(4, 300), 4, 64));
        assert!(
            !build::one_mark_per_slice(&even(128, 2), 4, 64),
            "enough slices per range, but layers of two slices for four ranges"
        );
        assert!(
            !build::one_mark_per_slice(&even(2, 100), 4, 64),
            "layers spread, but too few slices per range"
        );
        let mut one_fine = vec![(1, 600_000); 7];
        one_fine.push((600, 600_000));
        assert!(
            !build::one_mark_per_slice(&one_fine, 4, 64),
            "one fine layer can't spread seven one-slice layers' bytes"
        );
        let mut small_coarse = even(4, 300);
        small_coarse.push((1, 1000));
        assert!(
            build::one_mark_per_slice(&small_coarse, 4, 64),
            "a coarse layer of little of the bytes still cuts at one mark"
        );
    }

    /// A fold streams only when its inputs are more than the page cache
    /// holds, it has enough slices to cut at one mark each, and memory holds
    /// the streamed cursors of the ranges its threads merge at once.
    #[test]
    fn a_fold_streams_only_what_the_page_cache_cannot_hold() {
        let layers: Vec<Layer> = (0..4)
            .map(|i| Layer {
                slices: (0..300)
                    .map(|j| SliceRef {
                        first_key: Vec::new(),
                        last_key: Vec::new(),
                        content_hash: ContentHash::of(format!("{i}/{j}").as_bytes()),
                        tier: None,
                        len: 1 << 20,
                        index_end: 0,
                    })
                    .collect(),
                ordinals: None,
                base: 0,
            })
            .collect();
        let local = 1200u64 << 20; // 1,200 slices of 1 MiB, one local byte per slice byte
        let budget = |cache_bytes: u64| FoldBudget {
            memory_bytes: 64 << 30,
            ranges: 4,
            cursors: usize::MAX,
            cache_bytes,
        };
        assert!(budget(local - 1).streams(
            &layers,
            4,
            4,
            THOUSANDTHS,
            build::ONE_MARK_SLICES_PER_RANGE
        ));
        assert!(
            !budget(local).streams(&layers, 4, 4, THOUSANDTHS, build::ONE_MARK_SLICES_PER_RANGE),
            "the cache holds it"
        );
        let few = Layer {
            slices: layers[0].slices[..100].to_vec(),
            ..layers[0].clone()
        };
        assert!(
            !budget(0).streams(&[few], 4, 4, THOUSANDTHS, build::ONE_MARK_SLICES_PER_RANGE),
            "too few slices to cut"
        );
        let small_memory = FoldBudget {
            memory_bytes: 1 << 30,
            ..budget(0)
        };
        assert!(
            !small_memory.streams(&layers, 4, 4, THOUSANDTHS, build::ONE_MARK_SLICES_PER_RANGE),
            "no memory for its cursors"
        );
        let four_threads = FoldBudget {
            memory_bytes: FoldBudget::stream_bytes(layers.len(), 4),
            ..budget(0)
        };
        assert!(
            four_threads.streams(
                &layers,
                4,
                16,
                THOUSANDTHS,
                build::ONE_MARK_SLICES_PER_RANGE
            ),
            "cursors are counted per thread, not per key range"
        );
        assert!(!four_threads.streams(
            &layers,
            5,
            16,
            THOUSANDTHS,
            build::ONE_MARK_SLICES_PER_RANGE
        ));
    }

    /// Objects a fold reads in place count as room, so a run prefetched onto
    /// a filling disk is folded where it lies: 100 GB of scratch at 14 GB
    /// free, holding 16 GB of the next run's inputs, still fits 5 GB of
    /// slices above the floor.
    #[test]
    fn objects_a_fold_reads_in_place_count_as_room() {
        const GB: u64 = 1_000_000_000;
        assert_eq!(disk_bound(14 * GB, 100 * GB, 0, 0), GB);
        assert_eq!(disk_bound(14 * GB, 100 * GB, 0, 16 * GB), 5 * GB);
    }

    /// Eviction empties the reuse directory and reports the bytes it freed,
    /// and the disk bound shrinks as each slice byte is measured to take more.
    #[test]
    fn eviction_frees_kept_objects_and_the_disk_bound_follows_the_measure() {
        let dir = TempDir::new().expect("dir");
        fs::write(dir.path().join("a.slice"), vec![0u8; 1000]).expect("write");
        fs::write(dir.path().join("a.tier"), vec![0u8; 500]).expect("write");
        assert_eq!(evict_kept(dir.path()), 1500);
        assert_eq!(fs::read_dir(dir.path()).expect("read").count(), 0);
        let (free, total) = (500_000_000, 1_000_000_000);
        // 400 MB above the floor at 4 local bytes per slice byte.
        assert_eq!(disk_bound(free, total, 0, 0), 100_000_000);
        assert_eq!(
            disk_bound(free, total, 2 * FOLD_DISK_PER_SLICE_MILLI, 0),
            50_000_000
        );
        assert_eq!(
            disk_bound(free, total, 500, 0),
            400_000_000,
            "never under one byte per slice byte"
        );
        assert_eq!(
            disk_bound(90_000_000, total, 0, 0),
            0,
            "nothing under the floor"
        );
        assert!(fold_disk_bound(dir.path(), &AtomicU64::new(0), 0).is_some());
    }

    /// The layers the fold after a planned one reads: the next run of small
    /// layers, without the planned fold's own output; none after a fold of
    /// every layer.
    #[test]
    fn layers_after_names_the_next_folds_inputs() {
        let root = Root {
            superfiles: Vec::new(),
            id_mins: Vec::new(),
            layers: (0..2 * FOLD_FAN_OUT)
                .map(|i| stand_in(ContentHash::of(format!("layer {i}").as_bytes()), 1000))
                .collect(),
        };
        let live = HashSet::new();
        let narrow = budget_for(FOLD_FAN_OUT);
        let fold = plan_fold_at_optimize(&root, &live, u64::MAX, narrow, false, None)
            .expect("a fold is due");
        assert_eq!(
            layers_after(&root, &fold, &live, u64::MAX, narrow, false, None),
            root.layers[FOLD_FAN_OUT..].to_vec()
        );
        let wide = budget_for(root.layers.len());
        let whole = plan_fold_at_optimize(&root, &live, u64::MAX, wide, false, None)
            .expect("a fold is due");
        assert!(layers_after(&root, &whole, &live, u64::MAX, wide, false, None).is_empty());
    }

    /// Two layers can name one slice over different tier objects: a slice's
    /// hash does not cover its tier. A download and a prefetch each place
    /// both tiers, and each slice file finds its own beside it, so a fold
    /// never reads one layer's best documents for another's.
    #[tokio::test]
    async fn one_slice_over_two_tiers_lands_both_tiers() {
        let store = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store.path()).expect("local"));
        let put = async |kind: &str, bytes: &[u8]| {
            put_content_addressed(local.as_ref(), kind, bytes.to_vec())
                .await
                .expect("put")
                .content_hash
        };
        let slice = put("slice", b"one slice").await;
        let tiers = [
            put("tier", b"first tier").await,
            put("tier", b"second tier").await,
        ];
        let layers: Vec<Layer> = tiers
            .iter()
            .map(|&tier| Layer {
                slices: vec![SliceRef {
                    first_key: Vec::new(),
                    last_key: Vec::new(),
                    content_hash: slice,
                    tier: Some(tier),
                    len: 0,
                    index_end: 0,
                }],
                ordinals: None,
                base: 0,
            })
            .collect();
        let dir = TempDir::new().expect("dir");
        let files = download_layers(&local, &layers, dir.path(), None)
            .await
            .expect("download");
        let read: Vec<Vec<u8>> = files
            .iter()
            .flatten()
            .map(|file| fs::read(tier_path(dir.path(), &file.tier.expect("tiered"))).expect("tier"))
            .collect();
        assert_eq!(read, [b"first tier".to_vec(), b"second tier".to_vec()]);
        let reuse = Arc::new(TempDir::new().expect("reuse"));
        let downloaded = Arc::new(Notify::new());
        downloaded.notify_one();
        prefetch_layers(
            Arc::clone(&local),
            layers,
            Arc::clone(&reuse),
            downloaded,
            Arc::new(AtomicU64::new(0)),
            0,
        )
        .await;
        for tier in &tiers {
            assert!(
                tier_path(reuse.path(), tier).exists(),
                "prefetched {tier:?}"
            );
        }
    }

    /// A prefetch fetches its layers into the reuse directory once the fold
    /// has downloaded, and nothing when the disk would not hold them beside
    /// what the fold keeps.
    #[tokio::test]
    async fn prefetch_fills_the_reuse_directory_only_when_the_disk_holds_it() {
        let dir = TempDir::new().expect("tempdir");
        let policy = BuildPolicy::default();
        let (_store_dir, local, base) = store_with_base(&dir, &policy).await;
        let root = commit_delta(&dir, &local, base, 2, false, &policy).await;
        for (kept_bytes, fetched) in [(0, true), (u64::MAX, false)] {
            let reuse = Arc::new(TempDir::new().expect("reuse"));
            let downloaded = Arc::new(Notify::new());
            downloaded.notify_one();
            prefetch_layers(
                Arc::clone(&local),
                root.layers.clone(),
                Arc::clone(&reuse),
                downloaded,
                Arc::new(AtomicU64::new(0)),
                kept_bytes,
            )
            .await;
            for slice in root.layers.iter().flat_map(|layer| &layer.slices) {
                let hash = &slice.content_hash;
                assert_eq!(slice_file_path(reuse.path(), hash).exists(), fetched);
                if let Some(tier) = &slice.tier {
                    assert_eq!(tier_path(reuse.path(), tier).exists(), fetched);
                }
            }
        }
    }

    /// Only an output a later fold reads is kept: a first fold of small
    /// layers is reread once the outputs beside it match it, a fold of every
    /// layer never; the sweep deletes what the root no longer names.
    #[test]
    fn only_an_output_a_later_fold_reads_is_kept() {
        let mut root = Root {
            superfiles: Vec::new(),
            id_mins: Vec::new(),
            layers: (0..FOLD_FAN_OUT * FOLD_FAN_OUT)
                .map(|i| stand_in(ContentHash::of(format!("layer {i}").as_bytes()), 1000))
                .collect(),
        };
        let live = HashSet::new();
        let narrow = budget_for(FOLD_FAN_OUT);
        let fold = plan_fold_at_optimize(&root, &live, u64::MAX, narrow, false, None)
            .expect("a fold is due");
        assert_eq!(fold.run(), 0..FOLD_FAN_OUT);
        assert!(output_reread(
            &root,
            &fold,
            &live,
            u64::MAX,
            narrow,
            false,
            None
        ));
        let wide = budget_for(root.layers.len());
        let whole = plan_fold_at_optimize(&root, &live, u64::MAX, wide, false, None)
            .expect("a fold is due");
        assert_eq!(whole.run(), 0..root.layers.len());
        assert!(!output_reread(
            &root,
            &whole,
            &live,
            u64::MAX,
            wide,
            false,
            None
        ));

        let dir = TempDir::new().expect("dir");
        let tier = ContentHash::of(b"tier 0");
        root.layers[0].slices[0].tier = Some(tier);
        let named = root.layers[0].slices[0].content_hash.to_hex();
        fs::write(dir.path().join(format!("{named}.slice")), b"kept").expect("write");
        fs::write(tier_path(dir.path(), &tier), b"kept").expect("write");
        fs::write(dir.path().join("00.slice"), b"read").expect("write");
        assert_eq!(retain_kept(dir.path(), &root), 8, "the named objects stay");
        assert_eq!(fs::read_dir(dir.path()).expect("read").count(), 2);
        assert!(
            !dir.path().join("00.slice").exists(),
            "the unnamed object goes"
        );
    }

    /// A fold that keeps what it uploads lets the next fold of the same call
    /// link those objects in place of fetching them: with every object of
    /// the folded layer gone from storage, folding it again still works.
    #[test]
    fn a_later_fold_links_what_an_earlier_fold_uploaded() {
        let dir = TempDir::new().expect("tempdir");
        let built = build(&[range_contribution(&dir, 1)], &BuildPolicy::default()).expect("build");
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reference = rt.block_on(write_built(&local, built)).expect("write");
        let root = rt
            .block_on(load_root(local.as_ref(), &reference))
            .expect("root");
        let scratch = TempDir::new().expect("scratch");
        let reuse = TempDir::new_in(scratch.path()).expect("reuse");
        let policy = BuildPolicy {
            spill_to_disk: true,
            scratch_root: Some(scratch.path().to_path_buf()),
            merge_ranges: Some(2),
            ..BuildPolicy::default()
        };
        let io = FoldIo {
            reuse_dir: Some(reuse.path().to_path_buf()),
            keep_uploads: true,
            ..FoldIo::default()
        };
        let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
        let first = rt
            .block_on(fold_layers(
                &local,
                &root.layers,
                &ordinals,
                &policy,
                &io,
                &HashSet::new(),
                None,
            ))
            .expect("first fold");
        for slice in &first.slices {
            let _ = fs::remove_file(store_dir.path().join(slice_uri(&slice.content_hash)));
            if let Some(tier) = &slice.tier {
                let _ = fs::remove_file(store_dir.path().join(tier_uri(tier)));
            }
        }
        let linking_only = FoldIo {
            keep_uploads: false,
            ..io.clone()
        };
        let kept: Vec<ContentHash> = first
            .slices
            .iter()
            .map(|slice| slice.content_hash)
            .collect();
        let kept_tiers: Vec<ContentHash> =
            first.slices.iter().filter_map(|slice| slice.tier).collect();
        assert!(!kept_tiers.is_empty(), "the folded layer has tier objects");
        assert!(
            kept_tiers
                .iter()
                .all(|tier| tier_path(reuse.path(), tier).exists()),
            "the first fold kept its tier objects"
        );
        let again = rt.block_on(fold_layers(
            &local,
            &[first],
            &ordinals,
            &policy,
            &linking_only,
            &HashSet::new(),
            None,
        ));
        assert!(
            again.is_ok(),
            "the kept objects stand in for the deleted ones: {again:?}"
        );
        assert!(
            kept.iter()
                .all(|hash| !slice_file_path(reuse.path(), hash).exists()),
            "a fold that keeps nothing still clears what it consumed"
        );
        assert!(
            kept_tiers
                .iter()
                .all(|tier| !tier_path(reuse.path(), tier).exists()),
            "a fold that keeps nothing still clears the tier objects it consumed"
        );
    }

    /// A fold that keeps its uploads and writes an output equal to one of
    /// its inputs keeps that object's copy: it is the output now.
    #[test]
    fn a_kept_output_equal_to_its_input_stays() {
        let dir = TempDir::new().expect("tempdir");
        let built = build(&[range_contribution(&dir, 1)], &BuildPolicy::default()).expect("build");
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reference = rt.block_on(write_built(&local, built)).expect("write");
        let root = rt
            .block_on(load_root(local.as_ref(), &reference))
            .expect("root");
        let scratch = TempDir::new().expect("scratch");
        let reuse = TempDir::new_in(scratch.path()).expect("reuse");
        let policy = BuildPolicy {
            spill_to_disk: true,
            scratch_root: Some(scratch.path().to_path_buf()),
            merge_ranges: Some(2),
            ..BuildPolicy::default()
        };
        let io = FoldIo {
            reuse_dir: Some(reuse.path().to_path_buf()),
            keep_uploads: true,
            ..FoldIo::default()
        };
        let ordinals: Vec<Option<u32>> = (0..root.superfiles.len() as u32).map(Some).collect();
        let fold = |layers: &[Layer]| {
            rt.block_on(fold_layers(
                &local,
                layers,
                &ordinals,
                &policy,
                &io,
                &HashSet::new(),
                None,
            ))
            .expect("fold")
        };
        let first = fold(&root.layers);
        let again = fold(std::slice::from_ref(&first));
        let hashes = |layer: &Layer| -> Vec<ContentHash> {
            layer
                .slices
                .iter()
                .map(|slice| slice.content_hash)
                .collect()
        };
        assert_eq!(
            hashes(&again),
            hashes(&first),
            "folding one layer rewrites it as is"
        );
        assert!(
            hashes(&again)
                .iter()
                .all(|hash| slice_file_path(reuse.path(), hash).exists()),
            "the kept copy of an output equal to its input stays"
        );
        let tiers: Vec<ContentHash> = again.slices.iter().filter_map(|slice| slice.tier).collect();
        assert!(!tiers.is_empty(), "the layer has tier objects");
        assert!(
            tiers
                .iter()
                .all(|tier| tier_path(reuse.path(), tier).exists()),
            "the kept copy of a tier object equal to its input's stays"
        );
    }

    /// A tier object a folded layer and a layer the fold leaves in place
    /// both name keeps its kept copy: the layer left in place reads it.
    #[test]
    fn a_fold_keeps_a_tier_a_layer_left_in_place_names() {
        let dir = TempDir::new().expect("tempdir");
        let built = build(&[range_contribution(&dir, 1)], &BuildPolicy::default()).expect("build");
        let store_dir = TempDir::new().expect("store");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("local"));
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let reference = rt.block_on(write_built(&local, built)).expect("write");
        let mut root = rt
            .block_on(load_root(local.as_ref(), &reference))
            .expect("root");
        let first = root.layers[0].slices[0].clone();
        let shared = first.tier.expect("the layer has tier objects");
        root.layers.push(Layer {
            slices: vec![SliceRef {
                content_hash: ContentHash::of(b"another slice"),
                ..first
            }],
            ordinals: None,
            base: 0,
        });
        let scratch = TempDir::new().expect("scratch");
        let reuse = TempDir::new_in(scratch.path()).expect("reuse");
        fs::copy(
            store_dir.path().join(tier_uri(&shared)),
            tier_path(reuse.path(), &shared),
        )
        .expect("keep the tier");
        let policy = BuildPolicy {
            spill_to_disk: true,
            scratch_root: Some(scratch.path().to_path_buf()),
            slice_target_bytes: usize::MAX,
            ..BuildPolicy::default()
        };
        let io = FoldIo {
            reuse_dir: Some(reuse.path().to_path_buf()),
            keep_uploads: false,
            ..FoldIo::default()
        };
        let fold = OptimizeFold {
            run: 0..1,
            ordinals: (0..root.superfiles.len() as u32).map(Some).collect(),
            superfiles: root.superfiles.clone(),
            id_mins: root.id_mins.clone(),
            renumbers: false,
            ranges: 1,
        };
        rt.block_on(fold_at_optimize(&local, &root, fold, &policy, &io, None))
            .expect("fold");
        assert!(
            tier_path(reuse.path(), &shared).exists(),
            "the tier the layer left in place names stays kept"
        );
    }
}
