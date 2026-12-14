// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! mmap primitives: map a finished cache file read-only and hand it out as
//! shared [`Bytes`] that both the reader and the cache entry hold.

use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use bytes::Bytes;
use memmap2::{Advice, Mmap};
use tempfile::{NamedTempFile, TempPath};
use tracing::debug;

use crate::{
    superfile::{OpenOptions, RangeHint, ReadError, SuperfileReader},
    supertable::reader_cache::disk::ScratchCharge,
};

/// Newtype around `Arc<Mmap>` that delegates `AsRef<[u8]>`
/// to the underlying `Mmap`. Lets the cache's `mmap: Arc<Mmap>`
/// field and the reader's `Bytes::from_owner(...)` share the
/// same `Arc<Mmap>` — both refer to the same OS mapping, so
/// `madvise` on the cache's handle affects the reader's
/// resident pages (the idle-threshold sweep relies on this).
pub(crate) struct ArcMmapOwner(pub(crate) Arc<Mmap>);

impl AsRef<[u8]> for ArcMmapOwner {
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref()
    }
}

fn open_readonly_mmap(path: &Path) -> io::Result<Mmap> {
    let file = fs::File::open(path)?;
    // SAFETY: a mapping is only unsound if the file's bytes change or the
    // file shrinks under it, and every file mapped here is complete and
    // immutable once mapped. A cache file or a merge's temp output is
    // created, filled and fsync'd by this process before the map, and never
    // written again. A superfile or hidden-index file in a table's local
    // storage directory is written by the storage provider to a staged file
    // and renamed into place, so a reader only ever sees a finished file; a
    // later write to the same path is another rename, which leaves the
    // mapped inode as it was, and removal is an unlink. Unlinking or
    // renaming over a mapped file is safe under POSIX: the inode stays until
    // the last mapping drops, so eviction, publish and garbage collection
    // can all proceed while a reader holds the map. Nothing truncates or
    // writes a file in place.
    unsafe { Mmap::map(&file) }
}

/// Open a completed local file as zero-copy mmap-backed [`Bytes`].
///
/// For a finished file outside the cache: a superfile or hidden-index file in
/// a table's local storage directory, which compaction and the vector index
/// read where it lies rather than copying it into the cache first. Keeping
/// the unsafe mmap construction in this module preserves the repository's
/// documented mmap safety boundary; see [`open_readonly_mmap`] for why a file
/// there may be mapped.
pub(crate) fn mmap_readonly_bytes(path: &Path) -> io::Result<Bytes> {
    Ok(mmap_readonly_with_handle(path)?.1)
}

/// The pages of one read-only cache-file mapping, advised ahead of a reader's reads.
#[derive(Debug)]
pub(crate) struct MappedPages(Arc<Mmap>);

impl RangeHint for MappedPages {
    fn will_need(&self, bytes: &[u8]) {
        let Some(offset) = (bytes.as_ptr() as usize).checked_sub(self.0.as_ptr() as usize) else {
            return;
        };
        if bytes.is_empty() || offset.saturating_add(bytes.len()) > self.0.len() {
            return;
        }
        // A hint that fails leaves the read to the page fault, as without it.
        let _ = self.0.advise_range(Advice::WillNeed, offset, bytes.len());
    }
}

/// Open the superfile in `bytes`, a mapping of a whole cache file, with its vector reads advised
/// on `mmap` ahead of the scan.
pub(crate) fn open_mapped_reader(
    mmap: &Arc<Mmap>,
    bytes: Bytes,
    opts: OpenOptions,
) -> Result<SuperfileReader, ReadError> {
    let mut reader = SuperfileReader::open_with(bytes, opts)?;
    reader.set_range_hint(Arc::new(MappedPages(Arc::clone(mmap))));
    Ok(reader)
}

/// Read-only mmap `path`, returning both the mapping handle and `Bytes` that own a clone of it.
///
/// The promote path keeps the `Arc<Mmap>` for the entry's `mmap` field (so the idle sweep's
/// `madvise` reaches the reader's resident pages) and hands the `Bytes` to the reader. Both refer
/// to one OS mapping.
pub(crate) fn mmap_readonly_with_handle(path: &Path) -> io::Result<(Arc<Mmap>, Bytes)> {
    let mmap = Arc::new(open_readonly_mmap(path)?);
    let bytes = Bytes::from_owner(ArcMmapOwner(Arc::clone(&mmap)));
    Ok((mmap, bytes))
}

/// The sealed files behind live temp-backed [`Bytes`], keyed by the
/// mapping's address: the mapping's length and the file's name, while it
/// still has one. Where a publish to local-filesystem storage finds the file
/// to link into place instead of copying the bytes out again. An entry lives
/// exactly as long as the bytes do; its name goes earlier when
/// [`release_temp_file`] lets it go.
static TEMP_BACKED: OnceLock<Mutex<HashMap<usize, SealedFile>>> = OnceLock::new();

/// What [`TEMP_BACKED`] keeps of one sealed file: the mapping's length, the
/// file's name, and what the file is charged on a disk budget.
type SealedFile = (usize, SealedName, SealedCharge);

/// The name of a sealed file, shared by its bytes' owner and the
/// [`TEMP_BACKED`] entry. Emptying it unlinks the file; the mapping stays
/// valid, since an unlinked inode lives until its last mapping drops.
type SealedName = Arc<Mutex<Option<TempPath>>>;

/// What a sealed file is charged on its table's disk budget, shared by its
/// bytes' owner and the [`TEMP_BACKED`] entry. Emptied when a disk cache
/// takes the file over ([`give_back_temp_file_charge`]); otherwise the
/// charge is given back when the last clone of the bytes drops.
type SealedCharge = Arc<Mutex<Option<ScratchCharge>>>;

fn temp_backed() -> &'static Mutex<HashMap<usize, SealedFile>> {
    TEMP_BACKED.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Owner of temp-backed bytes: the mapping and the name of the file it
/// maps, which is unlinked when [`release_temp_file`] lets it go or, at the
/// latest, when the last clone of the bytes drops.
struct TempBackedOwner {
    mmap: Arc<Mmap>,
    name: SealedName,
    /// Declared last, so the charge is given back after the file is
    /// unlinked and unmapped.
    _charge: SealedCharge,
}

impl AsRef<[u8]> for TempBackedOwner {
    fn as_ref(&self) -> &[u8] {
        self.mmap.as_ref()
    }
}

impl Drop for TempBackedOwner {
    fn drop(&mut self) {
        if let Ok(mut map) = temp_backed().lock() {
            map.remove(&(self.mmap.as_ptr() as usize));
        }
        // Unlinks the file, if it still has one.
        if let Ok(mut name) = self.name.lock() {
            drop(name.take());
        }
    }
}

/// Map a finished temp file read-only as zero-copy [`Bytes`] that keep the
/// file alive, so a publish to local-filesystem storage can link that file
/// into place ([`temp_file_behind`]) rather than write its bytes a second
/// time. The ordinary [`mmap_readonly_bytes`] drops the file at once.
pub(crate) fn mmap_temp_file_bytes(file: NamedTempFile) -> io::Result<Bytes> {
    mmap_charged_temp_file_bytes(file, None)
}

/// [`mmap_temp_file_bytes`], keeping `charge`, what the file is charged on
/// its table's disk budget, for as long as the file is the bytes' own.
pub(crate) fn mmap_charged_temp_file_bytes(
    file: NamedTempFile,
    charge: Option<ScratchCharge>,
) -> io::Result<Bytes> {
    let mmap = Arc::new(open_readonly_mmap(file.path())?);
    let name: SealedName = Arc::new(Mutex::new(Some(file.into_temp_path())));
    let charge: SealedCharge = Arc::new(Mutex::new(charge));
    if let Ok(mut map) = temp_backed().lock() {
        map.insert(
            mmap.as_ptr() as usize,
            (mmap.len(), Arc::clone(&name), Arc::clone(&charge)),
        );
    }
    Ok(Bytes::from_owner(TempBackedOwner {
        mmap,
        name,
        _charge: charge,
    }))
}

/// The entry for the whole (unsliced) temp-backed `bytes`; `None` for any
/// other bytes, a slice of the mapping included: a prefix starts at the
/// same address, so the length is checked too.
fn sealed_name_of(bytes: &Bytes) -> Option<SealedName> {
    sealed_file_of(bytes).map(|(name, _)| name)
}

/// The name and charge of the sealed file behind the whole `bytes`.
fn sealed_file_of(bytes: &Bytes) -> Option<(SealedName, SealedCharge)> {
    let map = temp_backed().lock().ok()?;
    let (len, name, charge) = map.get(&(bytes.as_ptr() as usize))?;
    (*len == bytes.len()).then(|| (Arc::clone(name), Arc::clone(charge)))
}

/// Give back what the temp file behind `bytes` is charged on its table's
/// disk budget, and say whether it was charged. A disk cache calls this as
/// it takes the file over and charges it as its own, so the file is never
/// counted twice. A no-op for any other bytes.
pub(crate) fn give_back_temp_file_charge(bytes: &Bytes) -> bool {
    let Some((_, charge)) = sealed_file_of(bytes) else {
        return false;
    };
    let Ok(mut charge) = charge.lock() else {
        return false;
    };
    charge.take().is_some()
}

/// Charge the temp file behind `bytes` to `charge` again, for a disk cache
/// that gave the charge back and then could not take the file over: the file
/// is still on disk and still its build's. A no-op for any other bytes.
pub(crate) fn restore_temp_file_charge(bytes: &Bytes, charge: ScratchCharge) {
    if let Some((_, slot)) = sealed_file_of(bytes)
        && let Ok(mut slot) = slot.lock()
    {
        *slot = Some(charge);
    }
}

/// The still-present temp file `bytes` were mapped from by
/// [`mmap_temp_file_bytes`], for the whole (unsliced) bytes; `None` for any
/// other bytes, and once [`release_temp_file`] has let the file go.
pub(crate) fn temp_file_behind(bytes: &Bytes) -> Option<PathBuf> {
    let name = sealed_name_of(bytes)?;
    name.lock()
        .ok()
        .and_then(|name| name.as_ref().map(|path| path.to_path_buf()))
}

/// Unlink the temp file behind `bytes` now, leaving the bytes readable.
///
/// The file's name is only wanted until its bytes are published: a publish
/// or a cache fill links it into place. Bytes kept after that, for as long
/// as a table lives, would otherwise keep a scratch file per superfile in
/// the scratch directory with them, and a process that ends with the table
/// still referenced (a background task holding it, a caller that never
/// drops it) never unlinks it at all. A no-op for any other bytes.
pub(crate) fn release_temp_file(bytes: &Bytes) {
    // A mapped file cannot be unlinked where the platform refuses to remove
    // an open file; there it keeps its name and goes with its bytes.
    if !cfg!(unix) {
        return;
    }
    let Some(name) = sealed_name_of(bytes) else {
        return;
    };
    let taken = name.lock().ok().and_then(|mut name| name.take());
    if let Some(path) = taken
        && let Err(error) = path.close()
    {
        debug!(%error, "sealed temp file not removed; it goes with its bytes");
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::{NamedTempFile, TempDir};

    use super::*;

    /// The sealed file is found behind the whole mapping only — a slice
    /// of it would link the whole file for a part — and is forgotten with
    /// the bytes.
    #[test]
    fn temp_file_behind_the_whole_mapping_only_while_the_bytes_live() {
        let dir = TempDir::new().expect("tempdir");
        let mut file = NamedTempFile::new_in(dir.path()).expect("temp file");
        file.write_all(b"sealed superfile bytes").expect("write");
        file.flush().expect("flush");
        let path = file.path().to_path_buf();

        let bytes = mmap_temp_file_bytes(file).expect("map");
        assert_eq!(temp_file_behind(&bytes).as_deref(), Some(path.as_path()));
        assert!(
            temp_file_behind(&bytes.clone()).is_some(),
            "a clone is the same mapping"
        );
        assert!(
            temp_file_behind(&bytes.slice(1..)).is_none(),
            "an offset slice"
        );
        assert!(
            temp_file_behind(&bytes.slice(..bytes.len() - 1)).is_none(),
            "a prefix starts at the same address"
        );
        assert!(temp_file_behind(&Bytes::from_static(b"other")).is_none());

        drop(bytes);
        assert!(!path.exists(), "the temp file goes with the bytes");
    }

    /// Releasing the file unlinks it while its bytes stay readable, and no
    /// publish is pointed at it afterwards; slices and other bytes are left
    /// alone.
    #[cfg(unix)]
    #[test]
    fn a_released_temp_file_is_unlinked_while_its_bytes_live() {
        let dir = TempDir::new().expect("tempdir");
        let mut file = NamedTempFile::new_in(dir.path()).expect("temp file");
        file.write_all(b"sealed superfile bytes").expect("write");
        file.flush().expect("flush");
        let path = file.path().to_path_buf();
        let bytes = mmap_temp_file_bytes(file).expect("map");

        release_temp_file(&bytes.slice(1..));
        release_temp_file(&Bytes::from_static(b"other"));
        assert!(path.exists(), "a slice does not release the file");

        release_temp_file(&bytes);
        assert!(!path.exists(), "the released file is unlinked");
        assert!(
            temp_file_behind(&bytes).is_none(),
            "nothing to link any more"
        );
        assert_eq!(&bytes[..], b"sealed superfile bytes");
        release_temp_file(&bytes);
        drop(bytes);
    }
}
