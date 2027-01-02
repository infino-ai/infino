// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A [`StorageProvider`] wrapper whose reads take a while, and that counts
//! them.
//!
//! Each `get` and `get_range` sleeps before reaching the inner provider, so a
//! test sees reads issued together overlap, and can act while a read is in
//! flight: cancel a query mid-open, say, then check that no read starts after
//! it returned. [`SlowStorage::hold_reads`] parks every read until
//! [`SlowStorage::release_reads`], for a test that must act before a read
//! finishes, however slow the runner. `tail` and `get_if_none_match` are the trait's defaults built
//! from those, so a `tail` here is a HEAD plus a range read, whatever the
//! inner provider does natively. Writes, listing and deletes pass through
//! untouched.

use std::{
    collections::{HashMap, HashSet},
    fmt::{Debug, Formatter, Result as FmtResult},
    mem,
    ops::Range,
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use bytes::Bytes;
use object_store::MultipartUpload;
use tokio::{sync::watch, time::sleep};

use crate::{
    runtime_metrics::io::{UsageMeter, io_is_background},
    storage::{ObjectMeta, StorageError, StorageProvider},
};

/// Slow, counting reads over `inner`.
pub struct SlowStorage {
    inner: Arc<dyn StorageProvider>,
    delay: Duration,
    reads: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    /// Each read's start and finish, in order, by the object it read.
    read_log: Mutex<Vec<ReadEvent>>,
    /// Which reads are parked before they reach the inner provider: those of an object whose path
    /// contains this fragment (an empty one parks all), or none.
    held: watch::Sender<Option<String>>,
    /// Whether it reports the inner provider's local paths, as a local directory does; by
    /// default it reports none, as an object store does.
    local_paths: bool,
}

impl SlowStorage {
    /// Wrap `inner` so every read waits `delay` first.
    pub fn wrap(inner: Arc<dyn StorageProvider>, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            inner,
            delay,
            reads: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            read_log: Mutex::new(Vec::new()),
            held: watch::Sender::new(None),
            local_paths: false,
        })
    }

    /// [`Self::wrap`], reporting `inner`'s local paths, so a table over it reads as one over a
    /// local directory.
    pub fn wrap_local(inner: Arc<dyn StorageProvider>, delay: Duration) -> Arc<Self> {
        let mut slow = Arc::into_inner(Self::wrap(inner, delay)).expect("just made");
        slow.local_paths = true;
        Arc::new(slow)
    }

    /// Park reads, those in flight and those to come, until
    /// [`Self::release_reads`]. A parked read still counts as started.
    pub fn hold_reads(&self) {
        self.hold_reads_of("");
    }

    /// [`Self::hold_reads`] for reads of an object whose path contains `fragment` only; other reads
    /// go on.
    pub fn hold_reads_of(&self, fragment: &str) {
        self.held.send_replace(Some(fragment.to_owned()));
    }

    /// Let parked reads go on.
    pub fn release_reads(&self) {
        self.held.send_replace(None);
    }

    /// Reads started so far, finished or not.
    pub fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }

    /// Reads the queries started so far, leaving out background downloads.
    pub fn query_reads(&self) -> usize {
        self.log()
            .iter()
            .filter(|event| event.started && !event.background)
            .count()
    }

    /// The most background reads any one object had.
    pub fn most_background_reads_of_an_object(&self) -> usize {
        let mut reads: HashMap<String, usize> = HashMap::new();
        for event in self.log().iter().filter(|event| event.background) {
            *reads.entry(event.uri.clone()).or_default() += 1;
        }
        reads.into_values().max().unwrap_or(0)
    }

    /// Reads started so far on an object whose path contains `fragment`.
    pub fn reads_of(&self, fragment: &str) -> usize {
        self.log()
            .iter()
            .filter(|event| event.started && event.uri.contains(fragment))
            .count()
    }

    /// Read starts and finishes logged so far: a mark for [`Self::busy_periods_of_since`].
    pub fn log_mark(&self) -> usize {
        self.log().len()
    }

    /// The periods during which at least one read of an object whose path contains `fragment`
    /// was in flight, among the reads that started after `mark` (see [`Self::log_mark`]). With a
    /// read delay well above the work between reads, a read that waits on another starts a new
    /// period, so this counts the dependent rounds of those reads.
    pub fn busy_periods_of_since(&self, fragment: &str, mark: usize) -> usize {
        let mut in_flight = 0usize;
        let mut periods = 0;
        for event in self.log()[mark..]
            .iter()
            .filter(|e| e.uri.contains(fragment))
        {
            if event.started {
                if in_flight == 0 {
                    periods += 1;
                }
                in_flight += 1;
            } else {
                in_flight = in_flight.saturating_sub(1);
            }
        }
        periods
    }

    /// How many objects whose path contains `fragment` had a read start after `mark` (see
    /// [`Self::log_mark`]).
    pub fn objects_read_since(&self, fragment: &str, mark: usize) -> usize {
        self.log()[mark..]
            .iter()
            .filter(|event| event.started && event.uri.contains(fragment))
            .map(|event| event.uri.as_str())
            .collect::<HashSet<_>>()
            .len()
    }

    /// The reads of objects whose path contains `fragment` that started after `mark` (see
    /// [`Self::log_mark`]), each as its object and the bytes it read (`None` for a whole read),
    /// sorted: the same reads in any order compare equal.
    pub fn reads_of_since(&self, fragment: &str, mark: usize) -> Vec<(String, Option<Range<u64>>)> {
        let mut reads: Vec<(String, Option<Range<u64>>)> = self.log()[mark..]
            .iter()
            .filter(|event| event.started && event.uri.contains(fragment))
            .map(|event| (event.uri.clone(), event.range.clone()))
            .collect();
        reads.sort_by(|a, b| {
            (&a.0, a.1.as_ref().map(|r| (r.start, r.end)))
                .cmp(&(&b.0, b.1.as_ref().map(|r| (r.start, r.end))))
        });
        reads
    }

    /// How many reads each object whose path contains `fragment` had, fewest first.
    pub fn reads_per_object_of(&self, fragment: &str) -> Vec<usize> {
        let mut reads: HashMap<String, usize> = HashMap::new();
        for event in self
            .log()
            .iter()
            .filter(|event| event.started && event.uri.contains(fragment))
        {
            *reads.entry(event.uri.clone()).or_default() += 1;
        }
        let mut counts: Vec<usize> = reads.into_values().collect();
        counts.sort_unstable();
        counts
    }

    /// The most objects whose path contains `fragment` that ever had a read
    /// in flight at once, however many reads each had.
    pub fn max_objects_in_flight_of(&self, fragment: &str) -> usize {
        let mut reading: HashMap<&str, usize> = HashMap::new();
        let mut most = 0;
        for event in self.log().iter().filter(|e| e.uri.contains(fragment)) {
            let reads = reading.entry(&event.uri).or_default();
            if event.started {
                *reads += 1;
            } else {
                *reads -= 1;
                if *reads == 0 {
                    reading.remove(event.uri.as_str());
                }
            }
            most = most.max(reading.len());
        }
        most
    }

    /// The most reads of objects whose path contains `fragment` that were ever in flight at
    /// once, of one object or several.
    pub fn max_reads_in_flight_of(&self, fragment: &str) -> usize {
        let mut reading = 0usize;
        let mut most = 0;
        for event in self.log().iter().filter(|e| e.uri.contains(fragment)) {
            match event.started {
                true => reading += 1,
                false => reading = reading.saturating_sub(1),
            }
            most = most.max(reading);
        }
        most
    }

    fn log(&self) -> MutexGuard<'_, Vec<ReadEvent>> {
        self.read_log.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Reads started and not yet finished, counting one abandoned midway.
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    /// The most reads ever in flight at once.
    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight.load(Ordering::SeqCst)
    }

    /// What a read of `uri` waits for: the delay, then any hold on it.
    async fn wait(&self, uri: &str) {
        sleep(self.delay).await;
        let _ = self
            .held
            .subscribe()
            .wait_for(|held| !held.as_deref().is_some_and(|f| uri.contains(f)))
            .await;
    }

    /// Count a read in for as long as the returned guard lives, so a read
    /// whose future is dropped midway still counts out.
    fn start_read(&self, uri: &str, range: Option<Range<u64>>) -> InFlight<'_> {
        self.log().push(ReadEvent {
            uri: uri.to_owned(),
            started: true,
            background: io_is_background(),
            range,
        });
        self.reads.fetch_add(1, Ordering::SeqCst);
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(now, Ordering::SeqCst);
        InFlight {
            storage: self,
            uri: uri.to_owned(),
        }
    }
}

/// A read starting or finishing on `uri`.
struct ReadEvent {
    uri: String,
    started: bool,
    /// Whether the read that started is a background download's, by the engine's own mark.
    background: bool,
    /// The bytes a range read started for; `None` for a whole read and for a
    /// finish.
    range: Option<Range<u64>>,
}

/// One read in flight; see [`SlowStorage::start_read`].
struct InFlight<'a> {
    storage: &'a SlowStorage,
    uri: String,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.storage.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.storage.log().push(ReadEvent {
            uri: mem::take(&mut self.uri),
            started: false,
            background: false,
            range: None,
        });
    }
}

impl Debug for SlowStorage {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SlowStorage")
            .field("delay", &self.delay)
            .field("reads", &self.reads())
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl StorageProvider for SlowStorage {
    fn local_path(&self, uri: &str) -> Option<PathBuf> {
        self.local_paths
            .then(|| self.inner.local_path(uri))
            .flatten()
    }

    async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
        self.inner.head(uri).await
    }

    async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
        let _read = self.start_read(uri, None);
        self.wait(uri).await;
        self.inner.get(uri).await
    }

    async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
        let _read = self.start_read(uri, Some(range.clone()));
        self.wait(uri).await;
        self.inner.get_range(uri, range).await
    }

    async fn put_atomic(&self, uri: &str, bytes: Bytes) -> Result<Option<String>, StorageError> {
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

    async fn list_with_prefix_metadata(
        &self,
        prefix: &str,
    ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
        self.inner.list_with_prefix_metadata(prefix).await
    }

    // No `object_store_handle`: the raw handle would let reads bypass the
    // delay and the count.

    fn usage_meter(&self) -> Arc<UsageMeter> {
        self.inner.usage_meter()
    }
}
