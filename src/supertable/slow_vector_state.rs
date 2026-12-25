// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Slow-CAS vector-state blob: a table's superfile entries, verbatim, in one
//! content-addressed object.
//!
//! The manifest's fast CAS (pointer + list) churns on every commit of any
//! sort, and every rewritten part gets a fresh identity — so routing state
//! carried only by the parts is re-fetched whenever anything changes. This
//! blob gives the drain-owned slow state (per-superfile fp32 centroids +
//! offsets inside each [`SuperfileEntry`]) its own identity: drain / hidden
//! compaction publish it after membership settles, `ManifestSnapshot::update` clears
//! the reference on any membership change, and every other manifest
//! transition (deleted-id stamps, user commits) preserves it — so a loaded
//! consumer keeps its decoded entries in memory until the drainer actually
//! replaces them.
//!
//! Format: the blob IS a [`ManifestPart`] encoding (`part::encode` /
//! `part::decode`) with the nil part id — zero new entry serialization.
//! Same logical entries produce byte-identical blobs and therefore the same
//! content-addressed URI, so republishing unchanged state is a no-op PUT.
//! This module owns only the storage format and fetch/verify discipline; the
//! decoded entries live in the hydrated `ManifestSnapshot` (there is deliberately no
//! separate cache).

use std::{
    collections::{BTreeSet, HashMap},
    fs::{self, File, TryLockError},
    io,
    mem::size_of,
    ops::Range,
    os::unix::fs::FileExt,
    path::Path,
    sync::Arc,
};

use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream};
use tempfile::{Builder as TempFileBuilder, NamedTempFile};
use tokio::{fs as async_fs, task::spawn_blocking};
use uuid::Uuid;

#[cfg(feature = "graph-index")]
use crate::superfile::vector::adjacency;
use crate::{
    config,
    runtime_bridge::carry_span,
    storage::{StorageError, StorageProvider},
    superfile::vector::{flat, hnsw},
    supertable::{
        manifest::{
            SuperfileEntry, VectorSummary,
            disk_cache::{KeptWhole, MetadataDiskCache},
            encoding::SummaryWireMode,
            list::RoutingRef,
            part::{self, ContentHash, ManifestPart, PartId},
        },
        reader_cache::disk,
        schema::{FieldId, LegacyNames},
        writer::put_content_addressed,
    },
};

/// Versioned envelope used only while a drain checkpoint is active. Final
/// settled state keeps the legacy manifest-part-only encoding.
const CHECKPOINT_MAGIC: &[u8; 8] = b"INFSVS02";
const CHECKPOINT_HEADER_BYTES: usize = CHECKPOINT_MAGIC.len() + 3 * size_of::<u64>();
const CHECKPOINT_VISIBLE_LEN_OFF: usize = CHECKPOINT_MAGIC.len();
const CHECKPOINT_METADATA_LEN_OFF: usize = CHECKPOINT_VISIBLE_LEN_OFF + size_of::<u64>();
const CHECKPOINT_PENDING_LEN_OFF: usize = CHECKPOINT_METADATA_LEN_OFF + size_of::<u64>();

/// Object-storage prefix for content-addressed slow vector-state blobs,
/// relative to the owning table's storage provider (the hidden table's
/// provider is prefixed, so blobs land under the hidden subtree and request
/// metering attributes them to the hidden index automatically).
pub(crate) const STORAGE_PREFIX: &str = "slow-vector-state/";

/// Bytes per striped range-GET when fetching a large slow-state blob. One
/// HTTP stream tops out well under NIC line rate (~200–400 MB/s measured on
/// Azure), and at 100M docs the blob is multi-GiB — a single `get` put ~10 s
/// of pure transfer into every cold open. 64 MiB per range keeps the
/// request count negligible against GET pricing while letting the streams
/// aggregate toward line rate.
const STRIPED_FETCH_CHUNK_BYTES: u64 = 64 << 20;

/// Concurrent range-GETs per striped blob fetch. Matches the connection
/// count one host can productively drive against Azure/S3 before the
/// per-stream gain flattens.
const STRIPED_FETCH_MAX_IN_FLIGHT: usize = 16;
/// File-name prefix of a centroid-section spill, so a later fetch can find
/// the spills a crashed process left behind.
const SPILL_FILE_PREFIX: &str = "centroid-section-";

/// File-name prefix of a slow vector-state blob; the content hash follows.
const BLOB_NAME_PREFIX: &str = "state-";

/// File-name suffix of a slow vector-state blob.
const BLOB_NAME_SUFFIX: &str = ".bin";

/// Object-storage path for a content-addressed slow vector-state blob.
pub(crate) fn storage_path(hash: &ContentHash) -> String {
    format!(
        "{STORAGE_PREFIX}{BLOB_NAME_PREFIX}{}{BLOB_NAME_SUFFIX}",
        hash.to_hex()
    )
}

/// The content hash a [`storage_path`] names, or `None` for any other key.
pub(crate) fn content_hash_of_path(path: &str) -> Option<ContentHash> {
    let hex = path
        .strip_prefix(STORAGE_PREFIX)?
        .strip_prefix(BLOB_NAME_PREFIX)?
        .strip_suffix(BLOB_NAME_SUFFIX)?;
    ContentHash::from_hex(hex)
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum SlowVectorStateError {
    #[error("storage: {0}")]
    Storage(String),
    #[error("content hash mismatch")]
    HashMismatch,
    #[error("state parse: {0}")]
    Parse(String),
}

#[derive(Debug, Clone)]
pub(crate) struct PendingDrainState {
    /// Opaque drain-epoch metadata owned by `writer.rs`.
    pub metadata: Vec<u8>,
    /// Uploaded, not-yet-visible worker shard entries.
    pub entries: Vec<Arc<SuperfileEntry>>,
}

#[derive(Debug, Clone)]
pub(crate) struct SlowVectorState {
    /// Current manifest-visible hidden membership.
    pub entries: Vec<Arc<SuperfileEntry>>,
    /// In-progress drain completion state, absent after final publication.
    pub pending_drain: Option<PendingDrainState>,
}

/// Serialize `entries` through the manifest-part codec in ROUTING wire
/// form — cluster blocks as counts + 1-bit admit slab, no fp32. This is
/// the ONLY entry encoding the state blob uses: fp32 lives in exactly one
/// CAS object per generation (the centroid section), and every reader —
/// consumer or writer — hydrates entries from this routing-shaped blob
/// and reaches fp32 through the section. The part id is the nil UUID:
/// the blob is not a real part, and a constant id keeps the encoding
/// deterministic (same entries ⇒ same bytes ⇒ same [`ContentHash`]).
pub(crate) fn encode_entries(entries: &[Arc<SuperfileEntry>]) -> Vec<u8> {
    encode_entries_with_mode(entries, SummaryWireMode::RoutingOnly)
}

/// Full-wire encoding (fp32 inline) — ONLY for the drain checkpoint's
/// PENDING segment: pending entries are writer-only crash-resume state,
/// not consumer-visible membership, and the resume path needs their fp32
/// before any section covering them exists.
fn encode_entries_full(entries: &[Arc<SuperfileEntry>]) -> Vec<u8> {
    encode_entries_with_mode(entries, SummaryWireMode::Full)
}

fn encode_entries_with_mode(entries: &[Arc<SuperfileEntry>], mode: SummaryWireMode) -> Vec<u8> {
    let synthetic = ManifestPart {
        format_version: part::FORMAT_VERSION.into(),
        part_id: PartId(Uuid::nil()),
        superfiles: entries.to_vec(),
    };
    part::encode_with_mode(&synthetic, mode)
}

/// Decode a blob written by [`encode_entries`]. `legacy` resolves the column
/// names a blob written before field ids keyed its vector summaries by: this
/// blob IS the serving membership until the next drain republishes it, so
/// dropping a name-keyed summary here would leave every vector query on an
/// upgraded table failing on an entry with no summary, not merely rebuild
/// something later.
pub(crate) fn decode_entries(
    bytes: &[u8],
    legacy: &LegacyNames,
) -> Result<Vec<Arc<SuperfileEntry>>, SlowVectorStateError> {
    let decoded =
        part::decode(bytes, legacy).map_err(|e| SlowVectorStateError::Parse(e.to_string()))?;
    Ok(decoded.superfiles)
}

fn encode_checkpoint_state(
    entries: &[Arc<SuperfileEntry>],
    pending: &PendingDrainState,
) -> Vec<u8> {
    let visible = encode_entries(entries);
    // Pending entries keep fp32 inline: they are the crash-resume state a
    // restarted drain continues from, and the published section covers
    // only the VISIBLE membership.
    let pending_entries = encode_entries_full(&pending.entries);
    let mut bytes = Vec::with_capacity(
        CHECKPOINT_HEADER_BYTES + visible.len() + pending.metadata.len() + pending_entries.len(),
    );
    bytes.extend_from_slice(CHECKPOINT_MAGIC);
    bytes.extend_from_slice(&(visible.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(pending.metadata.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(pending_entries.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&visible);
    bytes.extend_from_slice(&pending.metadata);
    bytes.extend_from_slice(&pending_entries);
    bytes
}

pub(crate) fn decode_state(
    bytes: &[u8],
    legacy: &LegacyNames,
) -> Result<SlowVectorState, SlowVectorStateError> {
    if !bytes.starts_with(CHECKPOINT_MAGIC) {
        return Ok(SlowVectorState {
            entries: decode_entries(bytes, legacy)?,
            pending_drain: None,
        });
    }
    if bytes.len() < CHECKPOINT_HEADER_BYTES {
        return Err(SlowVectorStateError::Parse(
            "checkpoint header truncated".into(),
        ));
    }
    let visible_len = u64::from_le_bytes(
        bytes[CHECKPOINT_VISIBLE_LEN_OFF..CHECKPOINT_METADATA_LEN_OFF]
            .try_into()
            .expect("checkpoint visible length slice"),
    ) as usize;
    let metadata_len = u64::from_le_bytes(
        bytes[CHECKPOINT_METADATA_LEN_OFF..CHECKPOINT_PENDING_LEN_OFF]
            .try_into()
            .expect("checkpoint metadata length slice"),
    ) as usize;
    let pending_len = u64::from_le_bytes(
        bytes[CHECKPOINT_PENDING_LEN_OFF..CHECKPOINT_HEADER_BYTES]
            .try_into()
            .expect("checkpoint entries length slice"),
    ) as usize;
    let visible_end = CHECKPOINT_HEADER_BYTES
        .checked_add(visible_len)
        .ok_or_else(|| SlowVectorStateError::Parse("checkpoint length overflow".into()))?;
    let metadata_end = visible_end
        .checked_add(metadata_len)
        .ok_or_else(|| SlowVectorStateError::Parse("checkpoint length overflow".into()))?;
    let pending_end = metadata_end
        .checked_add(pending_len)
        .ok_or_else(|| SlowVectorStateError::Parse("checkpoint length overflow".into()))?;
    if pending_end != bytes.len() {
        return Err(SlowVectorStateError::Parse(
            "checkpoint envelope length mismatch".into(),
        ));
    }
    Ok(SlowVectorState {
        entries: decode_entries(&bytes[CHECKPOINT_HEADER_BYTES..visible_end], legacy)?,
        pending_drain: Some(PendingDrainState {
            metadata: bytes[visible_end..metadata_end].to_vec(),
            entries: decode_entries(&bytes[metadata_end..pending_end], legacy)?,
        }),
    })
}

async fn write_bytes(
    storage: &dyn StorageProvider,
    bytes: Bytes,
) -> Result<(String, ContentHash), SlowVectorStateError> {
    let reference = put_content_addressed(storage, storage_path, bytes)
        .await
        .map_err(|error| SlowVectorStateError::Storage(error.to_string()))?;
    Ok((reference.uri, reference.content_hash))
}

/// References to one published slow-state generation — exactly TWO
/// content-addressed objects, each byte stored once in the layout its
/// reader needs:
///
/// * the state blob (`uri`/`content_hash`) — routing-shaped entries
///   (counts + 1-bit admit slabs, no fp32) plus any drain checkpoint
///   state. Everyone hydrates from it: consumer opens and writer opens
///   alike.
/// * the centroid section (`centroids`) — every summary cell's fp32
///   fine centroids, raw and contiguous. Anyone needing exact centroid
///   scores (the admit rescore, grid bootstrap, maintenance) fetches it
///   once per generation and reads cells locally.
#[derive(Debug, Clone)]
pub(crate) struct PublishedState {
    pub uri: String,
    pub content_hash: ContentHash,
    pub centroids: RoutingRef,
}

/// Contiguous fp32 fine-centroid section for the stripped-summary admit
/// rescore: every visible entry's summary cells' centroids concatenated
/// in `(entry order, column name order, cell order)` — cluster-major
/// f32 LE per cell. No embedded index: the state blob carries each
/// cell's `n_cent`/`dim`, so a consumer walking the same order computes
/// identical offsets ([`section_len`] is the cross-check).
///
/// fp32 is stored ONCE per generation (here — entries hydrate stripped),
/// so a republish composes each cell from the first available source:
/// resident fp32 (entries built by this maintenance pass) or the
/// PREVIOUS generation's section (carried-forward entries — superfiles
/// are immutable, so their centroids never change between generations).
/// A cell reachable from neither is a caller bug: membership only ever
/// adds freshly-built entries or carries forward sectioned ones.
pub(crate) fn compose_centroid_section(
    entries: &[Arc<SuperfileEntry>],
    previous: Option<&CentroidSection>,
) -> Result<Vec<u8>, SlowVectorStateError> {
    let mut out = Vec::with_capacity(section_len(entries));
    for entry in entries {
        for (column, summary) in sorted_summaries(entry) {
            for cell in &summary.cells {
                let expected = cell.clusters.n_cent as usize * cell.clusters.dim as usize;
                if expected == 0 {
                    continue;
                }
                if cell.clusters.vectors_resident() {
                    for &v in &cell.clusters.centroids {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    continue;
                }
                let carried = previous
                    .map(|section| section.read_cell(entry.superfile_id, *column, cell.cell_id))
                    .transpose()
                    .map_err(|e| {
                        SlowVectorStateError::Storage(format!("previous section read: {e}"))
                    })?
                    .flatten()
                    .filter(|fp32| fp32.len() == expected);
                match carried {
                    Some(fp32) => {
                        for &v in &fp32 {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    None => {
                        return Err(SlowVectorStateError::Parse(format!(
                            "centroid section compose: no fp32 source for superfile {} column \
                             {column} cell {:?} (stripped entry and no covering previous \
                             section)",
                            entry.superfile_id, cell.cell_id
                        )));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Byte length [`encode_centroid_section`] produces for `entries`,
/// computable from stripped summaries (`n_cent`/`dim` survive the strip)
/// — consumers verify their walk against the published blob size.
pub(crate) fn section_len(entries: &[Arc<SuperfileEntry>]) -> usize {
    let mut total = 0usize;
    for entry in entries {
        for (_, summary) in sorted_summaries(entry) {
            for cell in &summary.cells {
                total += cell.clusters.n_cent as usize * cell.clusters.dim as usize * 4;
            }
        }
    }
    total
}

/// One entry's vector summaries in column-name order — the deterministic
/// iteration both the section encoder and the consumer offset walk share.
pub(crate) fn sorted_summaries(
    entry: &SuperfileEntry,
) -> impl Iterator<Item = (&FieldId, &VectorSummary)> {
    let mut summaries: Vec<_> = entry.vector_summary.iter().collect();
    summaries.sort_by(|a, b| a.0.cmp(b.0));
    summaries.into_iter()
}

/// One cell's slice inside a spilled centroid section.
struct SectionCell {
    cell_id: Option<u32>,
    offset: u64,
    n_cent: u32,
    dim: u32,
    has_rows: bool,
}

/// One hydrated centroid-section generation: the section bytes spilled to
/// a local temp file (served by `pread` — page-cache-backed, evictable,
/// no `unsafe`) plus the per-`(superfile, column)` cell offsets from the
/// shared deterministic walk. Content-addressed by `uri`; a new drain
/// generation publishes a new URI and replaces the cached instance.
pub(crate) struct CentroidSection {
    uri: String,
    spill: NamedTempFile,
    cells: HashMap<(Uuid, FieldId), Vec<SectionCell>>,
}

impl CentroidSection {
    /// Content-addressed URI this section was fetched from.
    pub(crate) fn uri(&self) -> &str {
        &self.uri
    }

    /// Raw fp32-le fine-centroid bytes for one cell (cluster-major,
    /// `n_cent × dim × 4`), exactly as they sit in the section. `Ok(None)`
    /// when the `(superfile, column, cell)` triple is absent; a spill-read
    /// fault is an error, never "absent". The global-fine router scores
    /// against these bytes directly through the SIMD `score_centroids`
    /// owner (which takes `&[u8]`), so no `Vec<f32>` round-trip.
    pub(crate) fn read_cell_bytes(
        &self,
        superfile_id: Uuid,
        column: FieldId,
        cell_id: Option<u32>,
    ) -> io::Result<Option<Vec<u8>>> {
        let Some(cells) = self.cells.get(&(superfile_id, column)) else {
            return Ok(None);
        };
        let Some(cell) = cells.iter().find(|c| c.cell_id == cell_id) else {
            return Ok(None);
        };
        let len = cell.n_cent as usize * cell.dim as usize * 4;
        let mut buf = vec![0u8; len];
        self.spill.as_file().read_exact_at(&mut buf, cell.offset)?;
        Ok(Some(buf))
    }

    /// The fine centroids of one superfile, each with its `flat` cluster id:
    /// its position across the superfile's cells, in the order the section and
    /// the superfile both list them. Leaves out the cells in `superseded`, cells
    /// without rows and cells of dimension 0, whose clusters still count toward
    /// later ids. Empty for a superfile that is not split into cells.
    pub(crate) fn fine_cluster_vectors(
        &self,
        superfile_id: Uuid,
        column: FieldId,
        superseded: Option<&BTreeSet<u32>>,
    ) -> io::Result<Vec<(u32, Vec<f32>)>> {
        let mut out = Vec::new();
        let mut base = 0u32;
        for cell in self
            .cells
            .get(&(superfile_id, column))
            .into_iter()
            .flatten()
        {
            let Some(cell_id) = cell.cell_id else {
                continue;
            };
            let first = base;
            base += cell.n_cent;
            if cell.dim == 0
                || !cell.has_rows
                || superseded.is_some_and(|cells| cells.contains(&cell_id))
            {
                continue;
            }
            let Some(centroids) = self.read_cell(superfile_id, column, cell.cell_id)? else {
                continue;
            };
            out.extend(
                (first..)
                    .zip(centroids.chunks_exact(cell.dim as usize))
                    .map(|(flat, centroid)| (flat, centroid.to_vec())),
            );
        }
        Ok(out)
    }

    /// Every fine centroid the section holds for `column`, each tagged with
    /// its owning `(superfile_id, cell_id)`. Reads the spilled section blob
    /// ONLY — no superfile is opened — so a router built from this touches no
    /// hidden-index data, keeping drain-time memory to the centroid set (small)
    /// rather than the whole resident index. Centroids are cluster-major within
    /// each cell (`n_cent × dim` fp32); an empty or unreadable cell is skipped.
    pub(crate) fn fine_centroids_for_column(
        &self,
        column: FieldId,
    ) -> Vec<(Uuid, Option<u32>, Vec<f32>)> {
        let mut out = Vec::new();
        for ((superfile_id, col), cells) in &self.cells {
            if *col != column {
                continue;
            }
            for cell in cells {
                let dim = cell.dim as usize;
                if dim == 0 || cell.n_cent == 0 {
                    continue;
                }
                let Ok(Some(bytes)) = self.read_cell_bytes(*superfile_id, column, cell.cell_id)
                else {
                    continue;
                };
                for chunk in bytes.chunks_exact(dim * 4) {
                    let v: Vec<f32> = chunk
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().expect("chunks_exact(4)")))
                        .collect();
                    out.push((*superfile_id, cell.cell_id, v));
                }
            }
        }
        out
    }

    /// Read one cell's fp32 fine centroids (cluster-major, `n_cent × dim`).
    /// `Ok(None)` when the `(superfile, column, cell)` triple is not in the
    /// section; a spill-read fault is an error, never "absent" — mapping it
    /// to `None` would silently reroute the caller to a fallback source.
    pub(crate) fn read_cell(
        &self,
        superfile_id: Uuid,
        column: FieldId,
        cell_id: Option<u32>,
    ) -> io::Result<Option<Vec<f32>>> {
        Ok(self
            .read_cell_bytes(superfile_id, column, cell_id)?
            .map(|buf| {
                buf.chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().expect("chunks_exact(4)")))
                    .collect()
            }))
    }
}

/// Create a spill file under `dir`, after deleting the spills there that no
/// live process holds. The spill is locked for as long as this handle is
/// open, so a process that dies without dropping it (killed, OOM) leaves a
/// file the next call can tell is orphaned.
fn create_spill(dir: &Path) -> io::Result<NamedTempFile> {
    fs::create_dir_all(dir)?;
    remove_orphaned_spills(dir);
    let spill = TempFileBuilder::new()
        .prefix(SPILL_FILE_PREFIX)
        .tempfile_in(dir)?;
    spill.as_file().try_lock().map_err(io::Error::from)?;
    Ok(spill)
}

/// Delete every centroid-section spill in `dir` whose lock is free, meaning
/// the process that wrote it is gone. Best-effort: a file that cannot be
/// opened, locked or removed is left for a later call.
fn remove_orphaned_spills(dir: &Path) {
    let Ok(listing) = fs::read_dir(dir) else {
        return;
    };
    for entry in listing.flatten() {
        if !entry
            .file_name()
            .to_string_lossy()
            .starts_with(SPILL_FILE_PREFIX)
        {
            continue;
        }
        let path = entry.path();
        let Ok(file) = File::open(&path) else {
            continue;
        };
        match file.try_lock() {
            Ok(()) => {
                drop(file);
                match fs::remove_file(&path) {
                    Ok(()) => tracing::info!(
                        path = %path.display(),
                        "removed a centroid-section spill left by an exited process"
                    ),
                    Err(error) => tracing::debug!(
                        path = %path.display(),
                        %error,
                        "could not remove an orphaned centroid-section spill"
                    ),
                }
            }
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(error)) => tracing::debug!(
                path = %path.display(),
                %error,
                "could not check a centroid-section spill's lock"
            ),
        }
    }
}

/// Fetch the centroid-section sibling, verify its hash, spill it to a
/// local file under `scratch_dir`, and index it with the shared offset walk
/// over `entries` (which must be the same visible membership, in the same
/// order, that [`write_state`] published — the size cross-check fails
/// loudly on any drift and callers fall back to per-superfile reads).
/// The section is read from `cache` when it holds it, and kept there
/// when fetched.
pub(crate) async fn fetch_centroid_section(
    storage: &dyn StorageProvider,
    cache: Option<&Arc<MetadataDiskCache>>,
    reference: &RoutingRef,
    entries: &[Arc<SuperfileEntry>],
    scratch_dir: &Path,
) -> Result<CentroidSection, SlowVectorStateError> {
    let io_err = |e: io::Error| SlowVectorStateError::Storage(format!("section spill: {e}"));
    let expected_len = section_len(entries) as u64;
    // Every open reads the whole section, so the cache keeps it whole.
    if let Some(cache) = cache {
        cache.keep_whole(KeptWhole::CentroidSection, expected_len);
    }
    let spill = create_spill(scratch_dir).map_err(|e| {
        SlowVectorStateError::Storage(format!(
            "centroid section spill under {}: {e}",
            scratch_dir.display()
        ))
    })?;
    let cached = match cache {
        Some(cache) => cache.get(&reference.content_hash).await,
        None => None,
    };
    match cached {
        Some(bytes) => {
            check_section_len(bytes.len() as u64, expected_len)?;
            spill.as_file().write_all_at(&bytes, 0).map_err(io_err)?;
        }
        None => {
            fetch_section_into(storage, reference, expected_len, &spill).await?;
            if let Some(cache) = cache
                && let Ok(bytes) = async_fs::read(spill.path()).await
            {
                cache.put(reference.content_hash, bytes.into()).await;
            }
        }
    }

    let mut cells: HashMap<(Uuid, FieldId), Vec<SectionCell>> = HashMap::new();
    let mut cursor = 0u64;
    for entry in entries {
        for (column, summary) in sorted_summaries(entry) {
            let mut list = Vec::with_capacity(summary.cells.len());
            for cell in &summary.cells {
                list.push(SectionCell {
                    cell_id: cell.cell_id,
                    offset: cursor,
                    n_cent: cell.clusters.n_cent,
                    dim: cell.clusters.dim,
                    has_rows: cell.clusters.counts.iter().any(|&count| count > 0),
                });
                cursor += cell.clusters.n_cent as u64 * cell.clusters.dim as u64 * 4;
            }
            cells.insert((entry.superfile_id, *column), list);
        }
    }
    Ok(CentroidSection {
        uri: reference.uri.clone(),
        spill,
        cells,
    })
}

/// Fail when a section of `len` bytes does not match the `expected_len` the
/// membership walk computes.
fn check_section_len(len: u64, expected_len: u64) -> Result<(), SlowVectorStateError> {
    if len != expected_len {
        return Err(SlowVectorStateError::Parse(format!(
            "centroid section is {len} bytes, membership walk expects {expected_len}"
        )));
    }
    Ok(())
}

/// Fetch the section at `reference` from storage into `spill`, verifying its
/// size and hash.
async fn fetch_section_into(
    storage: &dyn StorageProvider,
    reference: &RoutingRef,
    expected_len: u64,
    spill: &NamedTempFile,
) -> Result<(), SlowVectorStateError> {
    let store_err = |e: StorageError| SlowVectorStateError::Storage(e.to_string());
    let io_err = |e: io::Error| SlowVectorStateError::Storage(format!("section spill: {e}"));
    let meta = storage.head(&reference.uri).await.map_err(store_err)?;
    check_section_len(meta.size, expected_len)?;
    let mut hasher = blake3::Hasher::new();
    // Same striping policy as [`fetch_blob_striped`]: parallel range-GETs,
    // bounded in flight. `buffered` yields chunks in range order, so each
    // is hashed and written at its offset as it lands, then dropped —
    // peak memory stays at in-flight × chunk, never the whole section.
    let ranges = striped_ranges(meta.size, STRIPED_FETCH_CHUNK_BYTES);
    let mut chunks = stream::iter(ranges.into_iter().map(|range| {
        let uri = &reference.uri;
        async move {
            let offset = range.start;
            storage.get_range(uri, range).await.map(|b| (offset, b))
        }
    }))
    .buffered(STRIPED_FETCH_MAX_IN_FLIGHT);
    while let Some(chunk) = chunks.next().await {
        let (offset, bytes) = chunk.map_err(store_err)?;
        hasher.update(&bytes);
        spill
            .as_file()
            .write_all_at(&bytes, offset)
            .map_err(io_err)?;
    }
    if ContentHash(*hasher.finalize().as_bytes()) != reference.content_hash {
        return Err(SlowVectorStateError::HashMismatch);
    }
    Ok(())
}

/// Content-address and PUT the blob for `entries` plus its routing
/// sibling. Idempotent: URIs are hash-derived, so a key already held by a
/// raced identical PUT holds the same bytes. Visibility is decided by the manifest-list ref
/// stamp, not by these PUTs.
pub(crate) async fn write_state(
    storage: &dyn StorageProvider,
    cache: Option<&Arc<MetadataDiskCache>>,
    entries: &[Arc<SuperfileEntry>],
    previous_section: Option<&CentroidSection>,
) -> Result<PublishedState, SlowVectorStateError> {
    write_blob_and_section(
        storage,
        cache,
        encode_entries(entries),
        entries,
        previous_section,
        None,
    )
    .await
}

/// [`write_state`] for one attempt of a stamp. `pending` adds an in-progress
/// drain checkpoint to the blob; consumers ignore it, the drain-resume path
/// reads it. `published_before` is what an earlier attempt of the same stamp
/// published.
pub(crate) async fn write_state_for_stamp(
    storage: &dyn StorageProvider,
    cache: Option<&Arc<MetadataDiskCache>>,
    entries: &[Arc<SuperfileEntry>],
    pending: Option<&PendingDrainState>,
    previous_section: Option<&CentroidSection>,
    published_before: Option<&PublishedState>,
) -> Result<PublishedState, SlowVectorStateError> {
    let blob_bytes = match pending {
        Some(pending) => encode_checkpoint_state(entries, pending),
        None => encode_entries(entries),
    };
    write_blob_and_section(
        storage,
        cache,
        blob_bytes,
        entries,
        previous_section,
        published_before,
    )
    .await
}

/// PUT the routing-shaped state blob and the fp32 centroid section
/// concurrently — the two-object generation described on
/// [`PublishedState`]. Both are also kept in `cache`.
///
/// When both objects hash to what `published_before` names, they are already
/// stored and nothing is uploaded. This is safe while GC's `safety_gap` is
/// longer than the stamp's retries, as for reused term-index slices.
async fn write_blob_and_section(
    storage: &dyn StorageProvider,
    cache: Option<&Arc<MetadataDiskCache>>,
    blob_bytes: Vec<u8>,
    entries: &[Arc<SuperfileEntry>],
    previous_section: Option<&CentroidSection>,
    published_before: Option<&PublishedState>,
) -> Result<PublishedState, SlowVectorStateError> {
    let blob_bytes = Bytes::from(blob_bytes);
    let centroid_bytes = Bytes::from(compose_centroid_section(entries, previous_section)?);
    if let Some(before) = published_before
        && ContentHash::of(&blob_bytes) == before.content_hash
        && ContentHash::of(&centroid_bytes) == before.centroids.content_hash
    {
        return Ok(before.clone());
    }
    let (blob, centroids) = tokio::join!(
        write_bytes(storage, blob_bytes.clone()),
        write_bytes(storage, centroid_bytes.clone())
    );
    let (uri, content_hash) = blob?;
    let (centroids_uri, centroids_hash) = centroids?;
    if let Some(cache) = cache {
        cache.keep_whole(KeptWhole::VectorStateBlob, blob_bytes.len() as u64);
        cache.keep_whole(KeptWhole::CentroidSection, centroid_bytes.len() as u64);
        cache.put(content_hash, blob_bytes).await;
        cache.put(centroids_hash, centroid_bytes).await;
    }
    Ok(PublishedState {
        uri,
        content_hash,
        centroids: RoutingRef {
            uri: centroids_uri,
            content_hash: centroids_hash,
        },
    })
}

/// Content-address and PUT one `hnsw` graph section (the opaque
/// bytes produced by `hnsw::encode_hnsw` for the data graph, or
/// `Hnsw::to_bytes` for the centroid graph), returning its
/// [`RoutingRef`]. A separate content-addressed object per section,
/// exactly like the centroid section — the manifest carries the ref, GC
/// retains it while referenced, and an identical rebuild is a no-op PUT.
pub(crate) async fn write_resident_index_blob(
    storage: &dyn StorageProvider,
    bytes: Vec<u8>,
) -> Result<RoutingRef, SlowVectorStateError> {
    let (uri, content_hash) = write_bytes(storage, bytes.into()).await?;
    Ok(RoutingRef { uri, content_hash })
}

/// Fetch a graph section written by [`write_resident_index_blob`], verifying its
/// bytes hash to `reference.content_hash`. Returns the verified section bytes as
/// a [`Bytes`] handed straight to the decoder (no `to_vec` copy) plus whether
/// the backing is an `mmap` (the caller decodes with `hnsw::decode_hnsw` /
/// `Hnsw::from_bytes`).
///
/// A local bundle file is loaded as a zero-copy `mmap`-backed `Bytes` (one
/// faulted read for the hash check, then the mapping is what the resident
/// graph holds), so the multi-GiB open-time transient never touches heap and N
/// processes share one physical page-cache copy — the default serving path.
/// Every non-local backend (`local_path` is `None`, i.e. S3/Azure/GCS) keeps
/// the striped heap fetch, so remote correctness is unchanged. Callers fall
/// back to the lazy build / scan path on any error — a bad or missing graph
/// blob must never fail an open or a query.
///
/// The hash verification faults the whole (possibly multi-GiB, mmap-backed)
/// bundle in synchronously — a CPU/IO wave that must not run on a tokio worker
/// (the runtime anti-pattern). It runs on the blocking pool, mirroring
/// [`load_full_state`].
pub(crate) async fn fetch_resident_index_blob(
    storage: &dyn StorageProvider,
    reference: &RoutingRef,
) -> Result<(Bytes, bool), SlowVectorStateError> {
    let (bytes, is_mmap) = fetch_graph_bytes(storage, reference).await?;
    let expected = reference.content_hash;
    let bytes = spawn_blocking(move || {
        if ContentHash::of(bytes.as_ref()) != expected {
            return Err(SlowVectorStateError::HashMismatch);
        }
        Ok(bytes)
    })
    .await
    .map_err(|join_error| {
        SlowVectorStateError::Parse(format!("graph section hash task failed: {join_error}"))
    })??;
    Ok((bytes, is_mmap))
}

/// Whether an `mmap` failure signals resource exhaustion (`ENOMEM`: address
/// space, `vm.max_map_count`, or an `mmap` rlimit) rather than a benign,
/// per-file error. On such a failure the striped heap fallback would pull the
/// whole bundle into heap — strictly more memory than the mapping that just
/// failed — so the caller surfaces the error instead of masking the pressure.
fn is_mmap_resource_exhaustion(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::OutOfMemory
}

/// The bundle bytes for [`fetch_resident_index_blob`] plus whether the backing is an
/// `mmap`: `mmap`-backed for a local file (the default), else striped from
/// storage into a heap buffer for remote backends. A *benign* local mmap
/// failure (missing/moved file, permissions) is non-fatal — it falls through to
/// the striped fetch so an open never fails on it. A *resource-exhaustion*
/// failure (see [`is_mmap_resource_exhaustion`]) is surfaced instead: the
/// striped fallback would consume strictly more memory than the mapping that
/// just failed, so masking it would turn mapping pressure into a likely OOM;
/// the caller then degrades to the ivf scan (serving) or a full rebuild (drain).
/// The `exists` + `mmap` syscalls run on the blocking pool, off the tokio
/// workers (the striped remote fetch is async and yields on its own); only the
/// hash + decode over the map are the heavy CPU/IO wave, also on the pool.
async fn fetch_graph_bytes(
    storage: &dyn StorageProvider,
    reference: &RoutingRef,
) -> Result<(Bytes, bool), SlowVectorStateError> {
    if let Some(path) = storage.local_path(&reference.uri) {
        let mapped =
            spawn_blocking(move || path.exists().then(|| disk::mmap_readonly_bytes(&path)))
                .await
                .map_err(|join_error| {
                    SlowVectorStateError::Parse(format!("graph mmap task failed: {join_error}"))
                })?;
        match mapped {
            Some(Ok(bytes)) => return Ok((bytes, true)),
            Some(Err(error)) if is_mmap_resource_exhaustion(&error) => {
                return Err(SlowVectorStateError::Storage(format!(
                    "graph bundle mmap exhausted resources ({error}); \
                     refusing the heavier striped heap fetch"
                )));
            }
            Some(Err(error)) => tracing::warn!(
                uri = reference.uri,
                %error,
                "graph bundle mmap failed; falling back to striped heap fetch"
            ),
            None => {}
        }
    }
    let bytes = fetch_blob_striped(storage, &reference.uri, STRIPED_FETCH_CHUNK_BYTES).await?;
    Ok((bytes, false))
}

/// Which resident index one published generation carries.
///
/// A drain builds whichever `vector.search_mode` names, so the kinds are
/// mutually exclusive by construction — an enum rather than a struct of
/// `Option`s, so "both present" and "neither present" are not states the
/// serving path has to consider.
pub(crate) enum ResidentIndexKind {
    /// The self-contained per-row `hnsw` index: graph + Sq16 plane +
    /// node→doc-id map, plus whichever walk plane the bundle stored.
    Graph(hnsw::HnswIndex),
    /// The flat 4-bit index: a nibble plane + ruler + node→doc-id map, and
    /// deliberately no Sq16 plane.
    Flat(flat::Sq4FlatIndex),
    /// A knowledge graph's adjacency over an edge table: each node's table
    /// and `_id`, plus the single-level graph the walks read.
    #[cfg(feature = "graph-index")]
    Adjacency(adjacency::AdjacencyIndex),
}

impl ResidentIndexKind {
    /// The graph, or `None` when this generation published a flat index.
    ///
    /// Present so the graph's own paths — the walk, and the incremental drain
    /// that extends it — read as narrowly as they did before there was a
    /// second kind, instead of matching an enum they only have one arm for.
    pub(crate) fn graph(&self) -> Option<&hnsw::HnswIndex> {
        match self {
            ResidentIndexKind::Graph(g) => Some(g),
            ResidentIndexKind::Flat(_) => None,
            #[cfg(feature = "graph-index")]
            ResidentIndexKind::Adjacency(_) => None,
        }
    }

    /// The flat index, or `None` when this generation published a graph.
    pub(crate) fn flat(&self) -> Option<&flat::Sq4FlatIndex> {
        match self {
            ResidentIndexKind::Flat(f) => Some(f),
            ResidentIndexKind::Graph(_) => None,
            #[cfg(feature = "graph-index")]
            ResidentIndexKind::Adjacency(_) => None,
        }
    }

    /// The adjacency, or `None` when this generation published a vector
    /// index.
    #[cfg(feature = "graph-index")]
    pub(crate) fn adjacency(&self) -> Option<&adjacency::AdjacencyIndex> {
        match self {
            ResidentIndexKind::Adjacency(a) => Some(a),
            ResidentIndexKind::Graph(_) | ResidentIndexKind::Flat(_) => None,
        }
    }
}

/// The resident vector index of one published generation, decoded. Held on the
/// table handle behind a single-slot cache keyed by `uri` (a new drain
/// generation publishes a new URI and replaces it), mirroring
/// [`CentroidSection`].
///
/// `data` is absent when the drain declined to build one at all — above the
/// scale ceiling, below the register floor, or under `search_mode = ivf` —
/// and the query serves the ivf scan.
pub(crate) struct ResidentVectorIndex {
    pub uri: String,
    /// Largest stable doc id the index covers (the append-delta boundary an
    /// incremental drain inserts past).
    pub high_water_id: i128,
    pub data: Option<ResidentIndexKind>,
}

/// Why a caller is hydrating the graph — which decides what the walk section
/// decodes into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WalkPlaneRequest {
    /// A SERVING hydration: make resident the plane `vector.hnsw_plane` names.
    /// Free to ask for a narrower view than the bundle stores, because it only
    /// reads.
    Configured,
    /// A MAINTENANCE hydration: make resident the plane the bundle actually
    /// stored, whatever the running config says.
    ///
    /// An incremental drain re-encodes the bundle, so it must see the plane on
    /// disk in order to extend it. Asking for a narrower view here would hand
    /// the drain an index whose walk plane looks absent and make it rewrite the
    /// bundle without one — dropping a persisted section that, for the fitted
    /// 4-bit codecs, nothing can reconstruct afterwards.
    AsStored,
}

/// Fetch + decode the combined graph bundle for one generation. A decode
/// failure on a sub-section leaves that section `None` (the caller falls
/// back) rather than failing the whole fetch — only a bad bundle frame or a
/// hash mismatch is an error.
pub(crate) async fn hydrate_resident_index(
    storage: &dyn StorageProvider,
    reference: &RoutingRef,
    request: WalkPlaneRequest,
) -> Result<ResidentVectorIndex, SlowVectorStateError> {
    let (raw, mmap_backed) = fetch_resident_index_blob(storage, reference).await?;
    // A serving caller gets the configured walk plane and nothing else, so a
    // table configured for the Sq16 walk pays no plane residency at all. A
    // maintenance caller gets the stored plane (`None` = "as stored"); see
    // `WalkPlaneRequest`.
    let want = match request {
        WalkPlaneRequest::Configured => Some(hnsw::WalkCodec::from_config(
            config::global().vector.hnsw_plane,
        )),
        WalkPlaneRequest::AsStored => None,
    };
    // Decoding faults the (mmap-backed) plane pages in and parses the graph — a
    // CPU/IO wave that must stay off the tokio workers (the runtime
    // anti-pattern), so it runs on the blocking pool. On a mapped bundle the
    // Sq16/SQ8 planes are zero-copy slices of `raw` and the returned index keeps
    // the mapping alive; on the heap path the data section is copied out so
    // `raw` frees.
    let (high_water_id, data) = spawn_blocking(move || {
        let bundle = hnsw::decode_resident_envelope(&raw, mmap_backed)
            .ok_or_else(|| SlowVectorStateError::Parse("graph bundle frame".into()))?;
        // The envelope states which index its payload holds, so this is a
        // dispatch rather than a guess. A payload that fails to decode leaves
        // `data` absent and the query serves the ivf scan — the same fallback
        // an absent payload gets.
        let data = match bundle.data_bundle.as_ref() {
            None => None,
            Some((hnsw::PayloadKind::Graph, b)) => {
                hnsw::decode_hnsw(b, want).map(ResidentIndexKind::Graph)
            }
            Some((hnsw::PayloadKind::Flat, b)) => {
                flat::Sq4FlatIndex::decode(b).map(ResidentIndexKind::Flat)
            }
            // A build without the `graph-index` feature has no `Adjacency`
            // kind: an edge table's envelope reads as an unknown payload
            // there, and the generation serves no resident index, as a
            // payload that failed to decode would.
            #[cfg(feature = "graph-index")]
            Some((hnsw::PayloadKind::Adjacency, b)) => {
                adjacency::AdjacencyIndex::decode(b).map(ResidentIndexKind::Adjacency)
            }
        };
        Ok::<_, SlowVectorStateError>((bundle.high_water_id, data))
    })
    .await
    .map_err(|join_error| {
        SlowVectorStateError::Parse(format!("graph bundle decode task failed: {join_error}"))
    })??;
    // Surface what a table is actually running, every time it hydrates.
    match &data {
        Some(ResidentIndexKind::Graph(idx)) => tracing::debug!(
            nodes = idx.graph.len(),
            dim = idx.dim,
            base_degree = idx.graph.base_degree(),
            ef = idx.ef_search,
            "hnsw: resident graph hydrated (stamped)"
        ),
        Some(ResidentIndexKind::Flat(idx)) => tracing::debug!(
            rows = idx.len(),
            dim = idx.dim(),
            residual = idx.has_residual(),
            resident_mib = idx.resident_bytes() / (1024 * 1024),
            "flat: resident index hydrated"
        ),
        #[cfg(feature = "graph-index")]
        Some(ResidentIndexKind::Adjacency(idx)) => tracing::debug!(
            nodes = idx.len(),
            resident_graph_mib = idx.resident_graph_bytes() / (1024 * 1024),
            "adjacency: resident index hydrated"
        ),
        None => {}
    }
    Ok(ResidentVectorIndex {
        uri: reference.uri.clone(),
        high_water_id,
        data,
    })
}

/// Fetch the blob at `uri`, verify its bytes hash to `expected`, and decode.
/// Callers fall back to manifest-part loading on any error — a bad blob must
/// never fail a table open or a query.
pub(crate) async fn load_state(
    storage: &dyn StorageProvider,
    cache: Option<&Arc<MetadataDiskCache>>,
    uri: &str,
    expected: &ContentHash,
    legacy: &LegacyNames,
) -> Result<Vec<Arc<SuperfileEntry>>, SlowVectorStateError> {
    Ok(load_full_state(storage, cache, uri, expected, legacy)
        .await?
        .entries)
}

/// Whether the blob at `uri` holds a pending drain checkpoint, from its first bytes.
pub(crate) async fn has_pending_drain(
    storage: &dyn StorageProvider,
    uri: &str,
) -> Result<bool, SlowVectorStateError> {
    let head = storage
        .get_range(uri, 0..CHECKPOINT_MAGIC.len() as u64)
        .await
        .map_err(|error| SlowVectorStateError::Storage(error.to_string()))?;
    Ok(head.as_ref() == CHECKPOINT_MAGIC)
}

/// Load the blob at `uri` from `cache` when it holds it, else from storage,
/// keeping it in `cache` once it verifies.
pub(crate) async fn load_full_state(
    storage: &dyn StorageProvider,
    cache: Option<&Arc<MetadataDiskCache>>,
    uri: &str,
    expected: &ContentHash,
    legacy: &LegacyNames,
) -> Result<SlowVectorState, SlowVectorStateError> {
    let cached = match cache {
        Some(cache) => cache.get(expected).await,
        None => None,
    };
    let (bytes, fetched) = match cached {
        Some(bytes) => (Bytes::from(bytes), false),
        None => (
            fetch_blob_striped(storage, uri, STRIPED_FETCH_CHUNK_BYTES).await?,
            true,
        ),
    };
    if let Some(cache) = cache {
        cache.keep_whole(KeptWhole::VectorStateBlob, bytes.len() as u64);
    }
    let blob = bytes.clone();
    let expected = *expected;
    let legacy = legacy.clone();
    // blake3 over the whole blob plus the Avro parse is a CPU wave
    // (multi-GiB at 100M docs); run it on the blocking pool so the
    // runtime keeps driving I/O instead of stalling behind the decode.
    // The cache verified a hit, so only a fetched blob is hashed here.
    let state = match spawn_blocking(carry_span(move || {
        if fetched && ContentHash::of(bytes.as_ref()) != expected {
            return Err(SlowVectorStateError::HashMismatch);
        }
        decode_state(bytes.as_ref(), &legacy)
    }))
    .await
    {
        Ok(result) => result?,
        Err(join_error) => {
            return Err(SlowVectorStateError::Parse(format!(
                "slow-state decode task failed: {join_error}"
            )));
        }
    };
    if fetched && let Some(cache) = cache {
        cache.put(expected, blob).await;
    }
    Ok(state)
}

/// Fetch one object as bytes, striping objects larger than `chunk_bytes`
/// across parallel range-GETs ([`STRIPED_FETCH_MAX_IN_FLIGHT`] in flight).
/// Objects at or under one chunk keep the single-request `get` — requests
/// are the priced dimension, so small blobs must not fan out.
async fn fetch_blob_striped(
    storage: &dyn StorageProvider,
    uri: &str,
    chunk_bytes: u64,
) -> Result<Bytes, SlowVectorStateError> {
    let store_err = |e: StorageError| SlowVectorStateError::Storage(e.to_string());
    let meta = storage.head(uri).await.map_err(store_err)?;
    if meta.size <= chunk_bytes {
        let (bytes, _) = storage.get(uri).await.map_err(store_err)?;
        return Ok(bytes);
    }
    let ranges = striped_ranges(meta.size, chunk_bytes);
    // `buffered` preserves range order, so the concatenation below
    // reassembles the object byte-exactly; the content hash check in
    // the caller is the end-to-end integrity gate.
    let chunks: Vec<Bytes> = stream::iter(
        ranges
            .into_iter()
            .map(|range| async move { storage.get_range(uri, range).await }),
    )
    .buffered(STRIPED_FETCH_MAX_IN_FLIGHT)
    .try_collect()
    .await
    .map_err(store_err)?;
    let mut out = Vec::with_capacity(meta.size as usize);
    for chunk in &chunks {
        out.extend_from_slice(chunk);
    }
    Ok(Bytes::from(out))
}

/// Consecutive `chunk_bytes`-sized ranges covering `0..size` — the shared
/// stripe plan for [`fetch_blob_striped`] and [`fetch_centroid_section`].
fn striped_ranges(size: u64, chunk_bytes: u64) -> Vec<Range<u64>> {
    (0..size)
        .step_by(chunk_bytes.max(1) as usize)
        .map(|start| start..(start + chunk_bytes).min(size))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use tempfile::tempdir;

    use super::*;
    use crate::{
        storage::LocalFsStorageProvider,
        superfile::vector::{layout::VectorLayout, quant::BitQuantizer, rotation::RandomRotation},
        supertable::manifest::{
            CellVectorSummary, ClusterCentroids, ScalarStats, SuperfileUri, VectorSummary,
        },
        test_helpers::fid,
    };

    /// A cell of dimension 0 is left out, and the cell after it keeps its
    /// cluster id.
    #[test]
    fn fine_cluster_vectors_skips_a_cell_of_dimension_zero() {
        let superfile_id = Uuid::from_u128(1);
        let column = fid("emb");
        let centroid = [1.0f32, 2.0];
        let spill = NamedTempFile::new().expect("spill");
        let bytes: Vec<u8> = centroid.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(spill.path(), bytes).expect("write centroid");
        let cell = |cell_id, dim| SectionCell {
            cell_id: Some(cell_id),
            offset: 0,
            n_cent: 1,
            dim,
            has_rows: true,
        };
        let section = CentroidSection {
            uri: String::new(),
            spill,
            cells: HashMap::from([((superfile_id, column), vec![cell(0, 0), cell(1, 2)])]),
        };

        let vectors = section
            .fine_cluster_vectors(superfile_id, column, None)
            .expect("read section");

        assert_eq!(vectors, vec![(1, centroid.to_vec())]);
    }

    /// A spill whose lock is free was left by an exited process and is
    /// removed when the next spill is created; a spill a live handle holds,
    /// and files that are not spills, are kept.
    #[test]
    fn create_spill_removes_orphaned_spills_only() {
        let dir = tempdir().expect("tempdir");
        let orphan = dir.path().join(format!("{SPILL_FILE_PREFIX}orphan"));
        fs::write(&orphan, b"left by a killed process").expect("seed orphan");
        let other = dir.path().join("not-a-spill");
        fs::write(&other, b"unrelated").expect("seed unrelated file");
        let live = create_spill(dir.path()).expect("first spill");

        let second = create_spill(dir.path()).expect("second spill");

        assert!(!orphan.exists(), "an unlocked spill is removed");
        assert!(
            live.path().exists(),
            "a spill held by a live handle is kept"
        );
        assert!(other.exists(), "a file without the spill prefix is kept");
        assert!(second.path().starts_with(dir.path()));
    }

    /// The spill directory is created when it does not exist yet, as on a
    /// fresh cache.
    #[test]
    fn create_spill_creates_its_directory() {
        let dir = tempdir().expect("tempdir");
        let nested = dir.path().join("cache").join("scratch");
        let spill = create_spill(&nested).expect("spill under a missing directory");
        assert!(spill.path().starts_with(&nested));
    }

    /// Doc count for the first fixture entry; arbitrary but distinct from
    /// `SECOND_N_DOCS` so field mix-ups fail loudly.
    const FIRST_N_DOCS: u64 = 42;
    /// Doc count for the second fixture entry.
    const SECOND_N_DOCS: u64 = 7;
    /// Budget of the disk cache in the cache tests; holds every fixture.
    const CACHE_BUDGET_BYTES: u64 = 1 << 20;

    fn entry(n_docs: u64, cell: u32) -> Arc<SuperfileEntry> {
        let id = Uuid::new_v4();
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 3,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs,
            id_min: 10,
            id_max: 10 + n_docs.saturating_sub(1) as i128,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: cell.to_le_bytes().to_vec(),
            partition_hint: Some(cell),
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    #[test]
    fn mmap_resource_exhaustion_is_distinguished_from_benign_errors() {
        // Only resource exhaustion (ENOMEM: address space / vm.max_map_count /
        // rlimit) must be surfaced; the striped heap fallback would use more
        // memory than the mapping that failed.
        assert!(is_mmap_resource_exhaustion(&io::Error::from(
            io::ErrorKind::OutOfMemory
        )));
        // Benign per-file failures fall through to the striped fetch so an open
        // never fails on them.
        assert!(!is_mmap_resource_exhaustion(&io::Error::from(
            io::ErrorKind::NotFound
        )));
        assert!(!is_mmap_resource_exhaustion(&io::Error::from(
            io::ErrorKind::PermissionDenied
        )));
    }

    /// Dim for the routing-sibling fixture's vector summary.
    const ROUTING_FIXTURE_DIM: usize = 16;
    /// Rot seed for the routing-sibling fixture's admit slab.
    const ROUTING_FIXTURE_ROT_SEED: u64 = 9;

    /// [`entry`] plus a one-cell vector summary whose admit slab is built —
    /// the shape a real write path produces.
    fn entry_with_summary(n_docs: u64, cell: u32) -> Arc<SuperfileEntry> {
        let mut e = Arc::try_unwrap(entry(n_docs, cell)).expect("fresh arc");
        let mut flat = vec![0.0f32; 2 * ROUTING_FIXTURE_DIM];
        flat[0] = 1.0;
        flat[ROUTING_FIXTURE_DIM + 3] = -1.0;
        let clusters =
            ClusterCentroids::from_fp32(2, ROUTING_FIXTURE_DIM as u32, &flat, vec![3, 4]);
        clusters.prewarm_admit_codes(
            &RandomRotation::new(ROUTING_FIXTURE_DIM, ROUTING_FIXTURE_ROT_SEED),
            &BitQuantizer::new(ROUTING_FIXTURE_DIM),
            ROUTING_FIXTURE_ROT_SEED,
        );
        e.vector_summary.insert(
            fid("emb"),
            VectorSummary {
                centroid: vec![0.5; ROUTING_FIXTURE_DIM],
                cells: vec![CellVectorSummary {
                    cell_id: Some(cell),
                    clusters,
                }],
            },
        );
        Arc::new(e)
    }

    fn assert_entries_match(a: &SuperfileEntry, b: &SuperfileEntry) {
        assert_eq!(a.superfile_id, b.superfile_id);
        assert_eq!(a.uri, b.uri);
        assert_eq!(a.n_docs, b.n_docs);
        assert_eq!(a.id_min, b.id_min);
        assert_eq!(a.id_max, b.id_max);
        assert_eq!(a.partition_key, b.partition_key);
        assert_eq!(a.partition_hint, b.partition_hint);
        assert_eq!(a.birth_version, b.birth_version);
    }

    #[test]
    fn entries_roundtrip_and_deterministic() {
        let entries = vec![entry(FIRST_N_DOCS, 0), entry(SECOND_N_DOCS, 5)];
        let bytes = encode_entries(&entries);
        let decoded = decode_entries(&bytes, &LegacyNames::none()).expect("decode");
        assert_eq!(decoded.len(), entries.len());
        for (d, e) in decoded.iter().zip(entries.iter()) {
            assert_entries_match(d, e);
        }
        // Same logical entries ⇒ same bytes ⇒ same content hash ⇒ same URI —
        // the property the content-addressed republish-is-a-no-op rides on.
        let again = encode_entries(&entries);
        assert_eq!(bytes, again);
        assert_eq!(
            storage_path(&ContentHash::of(&bytes)),
            storage_path(&ContentHash::of(&again))
        );
    }

    #[test]
    fn decode_garbage_is_parse_error() {
        let err = decode_entries(&[0u8; 16], &LegacyNames::none()).expect_err("garbage");
        assert!(matches!(err, SlowVectorStateError::Parse(_)), "{err:?}");
    }

    /// The centroid section round-trips through publish + fetch: the walk
    /// length matches the encoded bytes, `write_state` publishes the
    /// sibling, and `fetch_centroid_section` serves each cell's fp32
    /// exactly as the summary carried it.
    #[tokio::test]
    async fn centroid_section_roundtrip_serves_cell_fp32() {
        let entries = vec![
            entry_with_summary(FIRST_N_DOCS, 1),
            entry_with_summary(SECOND_N_DOCS, 6),
        ];
        let section = compose_centroid_section(&entries, None).expect("compose from resident");
        assert_eq!(section.len(), section_len(&entries));
        assert!(!section.is_empty(), "fixture summaries carry fp32");

        let dir = tempdir().expect("tempdir");
        let scratch = tempdir().expect("scratch tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("storage");
        let published = write_state(&storage, None, &entries, None)
            .await
            .expect("publish");
        assert_eq!(published.centroids.content_hash, ContentHash::of(&section));

        let fetched = fetch_centroid_section(
            &storage,
            None,
            &published.centroids,
            &entries,
            scratch.path(),
        )
        .await
        .expect("fetch section");
        for entry in &entries {
            let cell = &entry.vector_summary[&fid("emb")].cells[0];
            let got = fetched
                .read_cell(entry.superfile_id, fid("emb"), cell.cell_id)
                .expect("spill read")
                .expect("cell served");
            assert_eq!(got, cell.clusters.centroids, "fp32 must round-trip");
        }
        // Unknown cells miss cleanly (caller falls back).
        assert!(
            fetched
                .read_cell(entries[0].superfile_id, fid("emb"), Some(999))
                .expect("spill read")
                .is_none()
        );
    }

    #[test]
    fn pending_drain_envelope_round_trips_visible_and_pending_entries() {
        let visible = vec![entry(FIRST_N_DOCS, 1)];
        let pending_entries = vec![entry(SECOND_N_DOCS, 2)];
        let pending = PendingDrainState {
            metadata: b"checkpoint metadata".to_vec(),
            entries: pending_entries.clone(),
        };
        let bytes = encode_checkpoint_state(&visible, &pending);
        let decoded =
            decode_state(&bytes, &LegacyNames::none()).expect("decode checkpoint envelope");
        assert_eq!(decoded.entries.len(), 1);
        assert_entries_match(&decoded.entries[0], &visible[0]);
        let decoded_pending = decoded.pending_drain.expect("pending drain");
        assert_eq!(decoded_pending.metadata, pending.metadata);
        assert_eq!(decoded_pending.entries.len(), 1);
        assert_entries_match(&decoded_pending.entries[0], &pending_entries[0]);
    }

    /// Chunk size that forces the striped path on a tiny fixture blob.
    const TINY_STRIPE_CHUNK_BYTES: u64 = 64;

    #[tokio::test]
    async fn striped_fetch_reassembles_byte_exact() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("localfs");
        let entries = vec![entry(FIRST_N_DOCS, 0), entry(SECOND_N_DOCS, 1)];
        let uri = write_state(&storage, None, &entries, None)
            .await
            .expect("write")
            .uri;
        let whole = storage.get(&uri).await.expect("whole get").0;
        assert!(
            whole.len() as u64 > TINY_STRIPE_CHUNK_BYTES,
            "fixture must exceed one stripe chunk"
        );
        let striped = fetch_blob_striped(&storage, &uri, TINY_STRIPE_CHUNK_BYTES)
            .await
            .expect("striped fetch");
        assert_eq!(striped, whole, "striped reassembly must be byte-exact");
    }

    /// A graph section round-trips through publish + fetch byte-exact, is a
    /// no-op PUT on republish (hash-derived URI), and a tampered ref hash is
    /// rejected so the caller falls back rather than trusting bad bytes.
    #[tokio::test]
    async fn graph_section_roundtrips_and_verifies_hash() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("storage");
        // Opaque section bytes stand in for an encoded graph; this layer is
        // format-agnostic (the encode/decode is tested in the hnsw module).
        let bytes: Vec<u8> = (0..4096u32).map(|i| (i * 31) as u8).collect();

        let reference = write_resident_index_blob(&storage, bytes.clone())
            .await
            .expect("write graph section");
        // Republish of identical bytes addresses the same object.
        let again = write_resident_index_blob(&storage, bytes.clone())
            .await
            .expect("republish");
        assert_eq!(reference, again);

        // LocalFs → `local_path` is `Some`, so this exercises the mmap serving
        // path; the bytes must round-trip byte-exact through the mapping.
        let (fetched, is_mmap) = fetch_resident_index_blob(&storage, &reference)
            .await
            .expect("fetch graph section");
        assert!(
            is_mmap,
            "LocalFs graph section must serve from the mmap path"
        );
        assert_eq!(
            fetched.as_ref(),
            bytes.as_slice(),
            "graph section must round-trip byte-exact"
        );

        let tampered = RoutingRef {
            uri: reference.uri.clone(),
            content_hash: ContentHash::of(b"different"),
        };
        let err = fetch_resident_index_blob(&storage, &tampered)
            .await
            .expect_err("hash mismatch");
        assert!(matches!(err, SlowVectorStateError::HashMismatch), "{err:?}");
    }

    #[tokio::test]
    async fn write_load_verifies_hash_and_is_idempotent() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("provider");
        let entries = vec![entry(FIRST_N_DOCS, 1)];

        let published = write_state(&storage, None, &entries, None)
            .await
            .expect("write");
        let (uri, hash) = (published.uri, published.content_hash);
        // Re-publishing identical content must succeed (a held
        // hash-derived URI is benign by construction).
        let republished = write_state(&storage, None, &entries, None)
            .await
            .expect("rewrite");
        assert_eq!(uri, republished.uri);
        assert_eq!(hash, republished.content_hash);
        assert_eq!(published.centroids, republished.centroids);

        let loaded = load_state(&storage, None, &uri, &hash, &LegacyNames::none())
            .await
            .expect("load");
        assert_eq!(loaded.len(), 1);
        assert_entries_match(&loaded[0], &entries[0]);

        let wrong = ContentHash::of(b"wrong");
        let err = load_state(&storage, None, &uri, &wrong, &LegacyNames::none())
            .await
            .expect_err("hash mismatch");
        assert!(matches!(err, SlowVectorStateError::HashMismatch), "{err:?}");

        let missing = load_state(
            &storage,
            None,
            "slow-vector-state/absent.bin",
            &hash,
            &LegacyNames::none(),
        )
        .await
        .expect_err("missing object");
        assert!(
            matches!(missing, SlowVectorStateError::Storage(_)),
            "{missing:?}"
        );
    }

    /// A stamp retry that builds the same bytes as its earlier attempt reuses
    /// that attempt's objects instead of uploading them again. The test
    /// deletes the earlier blob only to see an upload: one would bring it back.
    #[tokio::test]
    async fn a_retry_with_the_same_bytes_uploads_nothing() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("provider");
        let entries = vec![entry(FIRST_N_DOCS, 1)];

        let published = write_state_for_stamp(&storage, None, &entries, None, None, None)
            .await
            .expect("first attempt");
        storage.delete(&published.uri).await.expect("delete blob");

        let again = write_state_for_stamp(&storage, None, &entries, None, None, Some(&published))
            .await
            .expect("retry");
        assert_eq!(again.uri, published.uri);
        assert_eq!(again.content_hash, published.content_hash);
        assert_eq!(again.centroids, published.centroids);
        assert!(
            storage.head(&published.uri).await.is_err(),
            "the retry uploaded the blob again"
        );

        // Different entries are different bytes: those are uploaded.
        let other = vec![entry(FIRST_N_DOCS, 2)];
        let changed = write_state_for_stamp(&storage, None, &other, None, None, Some(&published))
            .await
            .expect("changed retry");
        assert_ne!(changed.content_hash, published.content_hash);
        storage
            .head(&changed.uri)
            .await
            .expect("changed bytes are uploaded");
    }

    /// The state blob is routing-shaped: entries decode straight into the
    /// stripped shape with the write-time admit slab intact, and fp32
    /// lives only in the section object next to it.
    #[tokio::test]
    async fn state_blob_decodes_stripped_entries_with_slab() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("provider");
        let entries = vec![entry_with_summary(FIRST_N_DOCS, 1)];
        let expected_slab = entries[0].vector_summary[&fid("emb")].cells[0]
            .clusters
            .admit_codes_built()
            .expect("write-time slab")
            .clone();

        let published = write_state(&storage, None, &entries, None)
            .await
            .expect("write");
        assert_ne!(
            published.uri, published.centroids.uri,
            "state blob and centroid section are distinct objects"
        );
        let blob_len = storage.get(&published.uri).await.expect("blob get").0.len();
        let section_len_bytes = storage
            .get(&published.centroids.uri)
            .await
            .expect("section get")
            .0
            .len();
        assert_eq!(
            section_len_bytes,
            section_len(&entries),
            "section carries exactly the summaries' fp32 bytes"
        );
        assert!(blob_len > 0, "state blob must be non-empty");

        let loaded = load_state(
            &storage,
            None,
            &published.uri,
            &published.content_hash,
            &LegacyNames::none(),
        )
        .await
        .expect("load blob");
        assert_eq!(loaded.len(), 1);
        assert_entries_match(&loaded[0], &entries[0]);
        let clusters = &loaded[0].vector_summary[&fid("emb")].cells[0].clusters;
        assert!(
            !clusters.vectors_resident(),
            "state-blob entries land in the stripped shape"
        );
        assert_eq!(
            *clusters.admit_codes_built().expect("slab seeded"),
            expected_slab,
            "slab survives the routing wire form"
        );

        // Checkpoint publications keep the same shape — consumers opening
        // mid-drain fetch only the routing layer; PENDING entries keep
        // fp32 inline (writer-only crash-resume state).
        let pending = PendingDrainState {
            metadata: b"epoch".to_vec(),
            entries: vec![entry_with_summary(SECOND_N_DOCS, 2)],
        };
        let checkpoint =
            write_state_for_stamp(&storage, None, &entries, Some(&pending), None, None)
                .await
                .expect("checkpoint write");
        let state = load_full_state(
            &storage,
            None,
            &checkpoint.uri,
            &checkpoint.content_hash,
            &LegacyNames::none(),
        )
        .await
        .expect("load checkpoint");
        assert_eq!(
            state.entries.len(),
            entries.len(),
            "checkpoint blob carries the visible entries"
        );
        assert!(
            !state.entries[0].vector_summary[&fid("emb")].cells[0]
                .clusters
                .vectors_resident(),
            "visible checkpoint entries are stripped"
        );
        let pending_loaded = state.pending_drain.expect("pending state rides the blob");
        assert!(
            pending_loaded.entries[0].vector_summary[&fid("emb")].cells[0]
                .clusters
                .vectors_resident(),
            "pending entries keep fp32 inline for drain resume"
        );
    }

    #[tokio::test]
    async fn has_pending_drain_reads_only_the_checkpoint_marker() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("provider");
        let entries = vec![entry_with_summary(FIRST_N_DOCS, 1)];
        let settled = write_state(&storage, None, &entries, None)
            .await
            .expect("write");
        assert!(
            !has_pending_drain(&storage, &settled.uri)
                .await
                .expect("settled")
        );
        let pending = PendingDrainState {
            metadata: b"epoch".to_vec(),
            entries: vec![entry_with_summary(SECOND_N_DOCS, 2)],
        };
        let checkpoint =
            write_state_for_stamp(&storage, None, &entries, Some(&pending), None, None)
                .await
                .expect("checkpoint write");
        assert!(
            has_pending_drain(&storage, &checkpoint.uri)
                .await
                .expect("checkpoint")
        );
    }

    /// A republish whose carried-forward entries are STRIPPED (the shape
    /// hydration produces) composes the new section from the previous
    /// generation's section — byte-identical to composing from resident
    /// fp32 — and fails loudly when no source covers a cell.
    #[tokio::test]
    async fn compose_section_from_previous_generation() {
        let dir = tempdir().expect("tempdir");
        let scratch = tempdir().expect("scratch tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("provider");
        let resident = vec![
            entry_with_summary(FIRST_N_DOCS, 1),
            entry_with_summary(SECOND_N_DOCS, 6),
        ];
        let published = write_state(&storage, None, &resident, None)
            .await
            .expect("first publish");
        let expected_section = compose_centroid_section(&resident, None).expect("resident bytes");

        // Round-trip the entries through the routing wire — the stripped
        // shape a writer's hydrated manifest carries at republish time.
        let stripped = load_state(
            &storage,
            None,
            &published.uri,
            &published.content_hash,
            &LegacyNames::none(),
        )
        .await
        .expect("hydrate stripped");
        assert!(
            stripped
                .iter()
                .all(|e| !e.vector_summary[&fid("emb")].cells[0]
                    .clusters
                    .vectors_resident()),
            "fixture must exercise the stripped path"
        );
        assert!(
            compose_centroid_section(&stripped, None).is_err(),
            "no fp32 source must fail loudly, never publish a hole"
        );

        let previous = fetch_centroid_section(
            &storage,
            None,
            &published.centroids,
            &resident,
            scratch.path(),
        )
        .await
        .expect("fetch previous section");
        let composed =
            compose_centroid_section(&stripped, Some(&previous)).expect("compose from previous");
        assert_eq!(
            composed, expected_section,
            "carried-forward cells must compose byte-identical fp32"
        );

        let republished = write_state(&storage, None, &stripped, Some(&previous))
            .await
            .expect("republish from stripped");
        assert_eq!(
            republished.centroids.content_hash,
            ContentHash::of(&expected_section),
            "republished section must address the same fp32 bytes"
        );
    }

    #[tokio::test]
    async fn published_state_is_read_back_from_the_cache() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path().join("store")).expect("storage");
        let cache = MetadataDiskCache::new(dir.path().join("cache"), CACHE_BUDGET_BYTES, None)
            .expect("cache");
        let entries = vec![
            entry_with_summary(FIRST_N_DOCS, 1),
            entry_with_summary(SECOND_N_DOCS, 6),
        ];
        let published = write_state(&storage, Some(&cache), &entries, None)
            .await
            .expect("publish");
        storage.delete(&published.uri).await.expect("delete blob");
        storage
            .delete(&published.centroids.uri)
            .await
            .expect("delete section");

        let loaded = load_state(
            &storage,
            Some(&cache),
            &published.uri,
            &published.content_hash,
            &LegacyNames::none(),
        )
        .await
        .expect("load from cache");
        assert_eq!(loaded.len(), entries.len());
        let section = fetch_centroid_section(
            &storage,
            Some(&cache),
            &published.centroids,
            &entries,
            &dir.path().join("scratch"),
        )
        .await
        .expect("section from cache");
        let cell = &entries[0].vector_summary[&fid("emb")].cells[0];
        let got = section
            .read_cell(entries[0].superfile_id, fid("emb"), cell.cell_id)
            .expect("spill read")
            .expect("cell served");
        assert_eq!(got, cell.clusters.centroids);
    }

    #[tokio::test]
    async fn fetched_state_is_kept_in_the_cache() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path().join("store")).expect("storage");
        let cache = MetadataDiskCache::new(dir.path().join("cache"), CACHE_BUDGET_BYTES, None)
            .expect("cache");
        let entries = vec![entry_with_summary(FIRST_N_DOCS, 1)];
        let published = write_state(&storage, None, &entries, None)
            .await
            .expect("publish");

        load_state(
            &storage,
            Some(&cache),
            &published.uri,
            &published.content_hash,
            &LegacyNames::none(),
        )
        .await
        .expect("load");
        fetch_centroid_section(
            &storage,
            Some(&cache),
            &published.centroids,
            &entries,
            &dir.path().join("scratch"),
        )
        .await
        .expect("section");

        assert!(cache.get(&published.content_hash).await.is_some());
        assert!(cache.get(&published.centroids.content_hash).await.is_some());
    }

    #[test]
    fn a_storage_path_names_its_content_hash() {
        let hash = ContentHash::of(b"state");
        assert_eq!(content_hash_of_path(&storage_path(&hash)), Some(hash));
        assert_eq!(content_hash_of_path("slow-vector-state/absent.bin"), None);
        assert_eq!(content_hash_of_path("data/state-00.bin"), None);
    }
}
