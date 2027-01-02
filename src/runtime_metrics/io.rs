// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Object-store I/O metering — the **sole** connection-scoped I/O ledger,
//! plus background vs foreground attribution for that ledger.
//!
//! Parallel to [`super::cpu`] and [`super::rss`]: one resource family per
//! module (`io` / `cpu` / `rss`).
//!
//! Storage providers and counting wrappers `record_*` here. Benches and
//! `features = ["metering"]` consumers read [`UsageMeter::snapshot`];
//! they must not keep a parallel counter implementation.

use std::{
    array, fmt,
    future::Future,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Serialize};

tokio::task_local! {
    /// Set to `true` inside a background cache-fill task so its
    /// object-store reads are distinguishable from foreground
    /// query reads. Absent (→ foreground) on the query path.
    static IO_BACKGROUND: bool;
}

/// Whether the current task is a background cache-fill
/// (`false` unless the task-local flag is set).
pub fn io_is_background() -> bool {
    IO_BACKGROUND.try_with(|b| *b).unwrap_or(false)
}

/// Run `fut` with [`io_is_background`] true for the current task.
///
/// Background cache-fill GETs wrap their object-store calls in this
/// so meters and timelines can attribute them separately from
/// foreground query reads.
pub async fn scope_background<F>(fut: F) -> F::Output
where
    F: Future,
{
    IO_BACKGROUND.scope(true, fut).await
}

/// Path token of the hidden vector-index sibling's storage prefix
/// (`_infino_<uuid>_vector_index/...` under the table root).
const HIDDEN_INDEX_PATH_TOKEN: &str = "_vector_index";
/// Manifest-namespace path tokens on either table.
const MANIFEST_PATH_TOKENS: [&str; 4] = [
    "_supertable/",
    "manifest/",
    "manifest-parts/",
    "slow-vector-state/",
];

/// Number of [`UriClass`] variants (array-indexed counters).
pub const N_URI_CLASSES: usize = 4;

/// Which table + namespace a request URI belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UriClass {
    UserData,
    UserManifest,
    HiddenData,
    HiddenManifest,
}

impl UriClass {
    pub fn of(uri: &str) -> Self {
        let hidden = uri.contains(HIDDEN_INDEX_PATH_TOKEN);
        let manifest = MANIFEST_PATH_TOKENS.iter().any(|t| uri.contains(t));
        match (hidden, manifest) {
            (true, true) => Self::HiddenManifest,
            (true, false) => Self::HiddenData,
            (false, true) => Self::UserManifest,
            (false, false) => Self::UserData,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::UserData => "user data",
            Self::UserManifest => "user manifest",
            Self::HiddenData => "hidden data",
            Self::HiddenManifest => "hidden manifest",
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::UserData => 0,
            Self::UserManifest => 1,
            Self::HiddenData => 2,
            Self::HiddenManifest => 3,
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            0 => Self::UserData,
            1 => Self::UserManifest,
            2 => Self::HiddenData,
            _ => Self::HiddenManifest,
        }
    }

    pub fn is_hidden(self) -> bool {
        matches!(self, Self::HiddenData | Self::HiddenManifest)
    }
}

/// Per-[`UriClass`] GET counters inside one metering window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassIo {
    pub get_count: u64,
    pub get_bytes: u64,
}

/// One traced read request while a trace window is active.
#[derive(Debug, Clone)]
pub struct TraceEntry {
    pub uri: String,
    pub range: Option<(u64, u64)>,
    pub bytes: u64,
}

/// Request + byte counts observed in one metering window (or cumulative).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageSnapshot {
    pub head_count: u64,
    pub get_count: u64,
    pub get_bytes: u64,
    pub bg_get_count: u64,
    pub bg_get_bytes: u64,
    pub put_count: u64,
    pub put_bytes: u64,
    pub list_count: u64,
    pub delete_count: u64,
    /// Second requests sent beside a read whose headers were late. Kept
    /// separate from `get_count` so GET counts reflect logical reads while
    /// still surfacing the extra requests the object store bills.
    #[serde(default)]
    pub hedge_count: u64,
    pub get_by_class: [ClassIo; N_URI_CLASSES],
}

impl UsageSnapshot {
    /// Counts accrued since `earlier` (saturating).
    pub fn since(&self, earlier: &UsageSnapshot) -> UsageSnapshot {
        let mut get_by_class = [ClassIo::default(); N_URI_CLASSES];
        for (i, slot) in get_by_class.iter_mut().enumerate() {
            slot.get_count = self.get_by_class[i]
                .get_count
                .saturating_sub(earlier.get_by_class[i].get_count);
            slot.get_bytes = self.get_by_class[i]
                .get_bytes
                .saturating_sub(earlier.get_by_class[i].get_bytes);
        }
        UsageSnapshot {
            head_count: self.head_count.saturating_sub(earlier.head_count),
            get_count: self.get_count.saturating_sub(earlier.get_count),
            get_bytes: self.get_bytes.saturating_sub(earlier.get_bytes),
            bg_get_count: self.bg_get_count.saturating_sub(earlier.bg_get_count),
            bg_get_bytes: self.bg_get_bytes.saturating_sub(earlier.bg_get_bytes),
            put_count: self.put_count.saturating_sub(earlier.put_count),
            put_bytes: self.put_bytes.saturating_sub(earlier.put_bytes),
            list_count: self.list_count.saturating_sub(earlier.list_count),
            delete_count: self.delete_count.saturating_sub(earlier.delete_count),
            hedge_count: self.hedge_count.saturating_sub(earlier.hedge_count),
            get_by_class,
        }
    }

    /// Read-class requests (HEAD + foreground GET).
    pub fn read_requests(&self) -> u64 {
        self.head_count + self.get_count
    }

    pub fn class_io(&self, class: UriClass) -> ClassIo {
        self.get_by_class[class.index()]
    }

    /// Hidden-table GET count (data + manifest classes).
    #[cfg(test)]
    pub(crate) fn hidden_get_count(&self) -> u64 {
        self.class_io(UriClass::HiddenData).get_count
            + self.class_io(UriClass::HiddenManifest).get_count
    }

    /// Hidden-table GET bytes (data + manifest classes).
    #[cfg(test)]
    pub(crate) fn hidden_get_bytes(&self) -> u64 {
        self.class_io(UriClass::HiddenData).get_bytes
            + self.class_io(UriClass::HiddenManifest).get_bytes
    }

    /// True when every counter is zero.
    pub fn is_zero(&self) -> bool {
        *self == UsageSnapshot::default()
    }
}

/// Process-wide default meter for providers constructed outside a
/// [`crate::catalog::Connection`] (unit tests, ad-hoc LocalFs). Connection
/// paths inject their own [`Arc<UsageMeter>`] instead.
fn process_default_meter() -> Arc<UsageMeter> {
    static METER: OnceLock<Arc<UsageMeter>> = OnceLock::new();
    Arc::clone(METER.get_or_init(UsageMeter::new))
}

/// Connection-scoped (or process-default) object-store I/O ledger.
pub struct UsageMeter {
    head_count: AtomicU64,
    get_count: AtomicU64,
    get_bytes: AtomicU64,
    bg_get_count: AtomicU64,
    bg_get_bytes: AtomicU64,
    put_count: AtomicU64,
    put_bytes: AtomicU64,
    list_count: AtomicU64,
    delete_count: AtomicU64,
    /// Second requests sent beside a read whose headers were late. Kept
    /// separate from `get_count` so GET counts reflect logical reads and
    /// exported via [`UsageSnapshot::hedge_count`]; the store still bills each
    /// hedge as a request.
    hedge_count: AtomicU64,
    class_get_count: [AtomicU64; N_URI_CLASSES],
    class_get_bytes: [AtomicU64; N_URI_CLASSES],
    trace: Mutex<Option<Vec<TraceEntry>>>,
}

impl Default for UsageMeter {
    fn default() -> Self {
        Self {
            head_count: AtomicU64::new(0),
            get_count: AtomicU64::new(0),
            get_bytes: AtomicU64::new(0),
            bg_get_count: AtomicU64::new(0),
            bg_get_bytes: AtomicU64::new(0),
            put_count: AtomicU64::new(0),
            put_bytes: AtomicU64::new(0),
            list_count: AtomicU64::new(0),
            delete_count: AtomicU64::new(0),
            hedge_count: AtomicU64::new(0),
            class_get_count: array::from_fn(|_| AtomicU64::new(0)),
            class_get_bytes: array::from_fn(|_| AtomicU64::new(0)),
            trace: Mutex::new(None),
        }
    }
}

impl fmt::Debug for UsageMeter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UsageMeter")
            .field("snapshot", &self.snapshot())
            .finish()
    }
}

impl UsageMeter {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Meter used when a provider is built without an injected connection meter.
    pub fn process_default() -> Arc<Self> {
        process_default_meter()
    }

    pub fn snapshot(&self) -> UsageSnapshot {
        let mut get_by_class = [ClassIo::default(); N_URI_CLASSES];
        for (i, slot) in get_by_class.iter_mut().enumerate() {
            slot.get_count = self.class_get_count[i].load(Ordering::Relaxed);
            slot.get_bytes = self.class_get_bytes[i].load(Ordering::Relaxed);
        }
        UsageSnapshot {
            head_count: self.head_count.load(Ordering::Relaxed),
            get_count: self.get_count.load(Ordering::Relaxed),
            get_bytes: self.get_bytes.load(Ordering::Relaxed),
            bg_get_count: self.bg_get_count.load(Ordering::Relaxed),
            bg_get_bytes: self.bg_get_bytes.load(Ordering::Relaxed),
            put_count: self.put_count.load(Ordering::Relaxed),
            put_bytes: self.put_bytes.load(Ordering::Relaxed),
            list_count: self.list_count.load(Ordering::Relaxed),
            delete_count: self.delete_count.load(Ordering::Relaxed),
            hedge_count: self.hedge_count.load(Ordering::Relaxed),
            get_by_class,
        }
    }

    pub fn record_head(&self) {
        self.head_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a successful GET / range / tail. `uri` drives [`UriClass`];
    /// background tasks ([`scope_background`]) land in `bg_get_*`.
    pub fn record_get(&self, uri: &str, range: Option<(u64, u64)>, bytes: u64) {
        if io_is_background() {
            self.bg_get_count.fetch_add(1, Ordering::Relaxed);
            self.bg_get_bytes.fetch_add(bytes, Ordering::Relaxed);
            return;
        }
        self.get_count.fetch_add(1, Ordering::Relaxed);
        self.get_bytes.fetch_add(bytes, Ordering::Relaxed);
        let class = UriClass::of(uri).index();
        self.class_get_count[class].fetch_add(1, Ordering::Relaxed);
        self.class_get_bytes[class].fetch_add(bytes, Ordering::Relaxed);
        if let Ok(mut trace) = self.trace.lock()
            && let Some(entries) = trace.as_mut()
        {
            entries.push(TraceEntry {
                uri: uri.to_string(),
                range,
                bytes,
            });
        }
    }

    /// Record a second request sent beside a read whose headers were late. The read itself is
    /// recorded once, by [`Self::record_get`], with the bytes of the response that answered.
    pub(crate) fn record_hedge(&self) {
        self.hedge_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Second requests recorded by [`Self::record_hedge`].
    #[cfg(test)]
    pub(crate) fn hedge_count(&self) -> u64 {
        self.hedge_count.load(Ordering::Relaxed)
    }

    pub fn record_put(&self, bytes: u64) {
        self.put_count.fetch_add(1, Ordering::Relaxed);
        self.put_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn record_list(&self) {
        self.list_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_delete(&self) {
        self.delete_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Swap-out get-family counters for drain diagnostics (legacy `take` shape).
    /// Returns `(get_count, get_bytes, hidden_get_count, hidden_get_bytes)`.
    pub fn take_gets(&self) -> (u64, u64, u64, u64) {
        let get_count = self.get_count.swap(0, Ordering::Relaxed);
        let get_bytes = self.get_bytes.swap(0, Ordering::Relaxed);
        let mut hidden_count = 0u64;
        let mut hidden_bytes = 0u64;
        for i in [
            UriClass::HiddenData.index(),
            UriClass::HiddenManifest.index(),
        ] {
            hidden_count += self.class_get_count[i].swap(0, Ordering::Relaxed);
            hidden_bytes += self.class_get_bytes[i].swap(0, Ordering::Relaxed);
        }
        // Also clear user-class slots so class totals stay consistent with get_*.
        for i in [UriClass::UserData.index(), UriClass::UserManifest.index()] {
            let _ = self.class_get_count[i].swap(0, Ordering::Relaxed);
            let _ = self.class_get_bytes[i].swap(0, Ordering::Relaxed);
        }
        (get_count, get_bytes, hidden_count, hidden_bytes)
    }

    pub fn start_trace(&self) {
        if let Ok(mut t) = self.trace.lock() {
            *t = Some(Vec::new());
        }
    }

    pub fn take_trace(&self) -> Vec<TraceEntry> {
        self.trace
            .lock()
            .ok()
            .and_then(|mut t| t.take())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{from_str, to_string};

    use super::*;

    #[test]
    fn uri_class_covers_user_and_hidden() {
        assert_eq!(UriClass::of("superfiles/ab12.parquet"), UriClass::UserData);
        assert_eq!(UriClass::of("_supertable/current"), UriClass::UserManifest);
        let hidden = "_infino_0000-uuid_vector_index/";
        assert_eq!(
            UriClass::of(&format!("{hidden}superfiles/cd34.parquet")),
            UriClass::HiddenData
        );
        assert_eq!(
            UriClass::of(&format!("{hidden}_supertable/current")),
            UriClass::HiddenManifest
        );
    }

    /// Every class round-trips through its slot index (the `get_by_class`
    /// array layout), carries a distinct dashboard label, and splits
    /// user/hidden the way the COGS tables expect.
    #[test]
    fn uri_class_index_label_and_hidden_split_are_consistent() {
        let all = [
            UriClass::UserData,
            UriClass::UserManifest,
            UriClass::HiddenData,
            UriClass::HiddenManifest,
        ];
        for (slot, class) in all.into_iter().enumerate() {
            assert_eq!(class.index(), slot);
            assert_eq!(UriClass::from_index(slot), class);
            assert_eq!(
                class.is_hidden(),
                matches!(class, UriClass::HiddenData | UriClass::HiddenManifest)
            );
        }
        let mut labels: Vec<&str> = all.iter().map(|c| c.label()).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), all.len(), "labels must stay distinct");
    }

    /// A hedge increments `UsageSnapshot::hedge_count` without altering GET counts or bytes.
    #[test]
    fn a_hedge_increments_only_hedge_count_in_snapshot() {
        let m = UsageMeter::new();
        m.record_get("u", None, 1);
        let before = m.snapshot();
        m.record_hedge();
        assert_eq!(
            m.snapshot(),
            UsageSnapshot {
                hedge_count: before.hedge_count + 1,
                ..before
            }
        );
        assert_eq!(m.hedge_count(), 1);
    }

    /// `read_requests` is the billing-side read count: HEAD probes plus
    /// foreground GETs, background fills excluded.
    #[tokio::test]
    async fn read_requests_sums_heads_and_foreground_gets_only() {
        let m = UsageMeter::new();
        m.record_head();
        m.record_head();
        m.record_get("superfiles/a.parquet", None, 10);
        scope_background(async {
            m.record_get("superfiles/b.parquet", Some((0, 5)), 5);
        })
        .await;
        let s = m.snapshot();
        assert_eq!(s.read_requests(), 3, "2 HEAD + 1 foreground GET");
        assert_eq!(
            s.class_io(UriClass::UserData).get_count,
            1,
            "background fills stay out of the per-class (billing) counters"
        );
    }

    /// A trace window captures reads only while armed, drains exactly
    /// once, and an unarmed take yields nothing.
    #[test]
    fn trace_window_arms_captures_and_drains_once() {
        let m = UsageMeter::new();
        assert!(m.take_trace().is_empty(), "no window armed yet");

        m.record_get("superfiles/before.parquet", None, 1);
        m.start_trace();
        m.record_get("superfiles/traced.parquet", Some((4, 8)), 4);
        let trace = m.take_trace();
        assert_eq!(trace.len(), 1, "only reads inside the window are traced");
        assert_eq!(trace[0].uri, "superfiles/traced.parquet");
        assert_eq!(trace[0].range, Some((4, 8)));
        assert_eq!(trace[0].bytes, 4);

        assert!(m.take_trace().is_empty(), "take drains the window");
        m.record_get("superfiles/after.parquet", None, 2);
        assert!(
            m.take_trace().is_empty(),
            "window stays disarmed after take"
        );
    }

    #[test]
    fn since_subtracts_fieldwise() {
        let mut earlier = UsageSnapshot {
            get_count: 10,
            get_bytes: 100,
            hedge_count: 2,
            ..Default::default()
        };
        earlier.get_by_class[UriClass::HiddenData.index()] = ClassIo {
            get_count: 4,
            get_bytes: 40,
        };
        let mut later = UsageSnapshot {
            get_count: 25,
            get_bytes: 400,
            hedge_count: 5,
            ..Default::default()
        };
        later.get_by_class[UriClass::HiddenData.index()] = ClassIo {
            get_count: 9,
            get_bytes: 140,
        };
        let delta = later.since(&earlier);
        assert_eq!(delta.get_count, 15);
        assert_eq!(delta.get_bytes, 300);
        assert_eq!(delta.hedge_count, 3);
        assert_eq!(
            delta.get_by_class[UriClass::HiddenData.index()],
            ClassIo {
                get_count: 5,
                get_bytes: 100,
            }
        );
        assert_eq!(earlier.since(&later).hedge_count, 0);
    }

    #[test]
    fn usage_snapshot_serde_defaults_missing_hedge_count() {
        let snap = UsageSnapshot {
            hedge_count: 3,
            ..Default::default()
        };
        assert!(!snap.is_zero());
        let json = to_string(&snap).expect("serialize snapshot");
        let roundtrip: UsageSnapshot = from_str(&json).expect("deserialize snapshot");
        assert_eq!(roundtrip, snap);

        let legacy_json = r#"{
            "head_count": 0,
            "get_count": 0,
            "get_bytes": 0,
            "bg_get_count": 0,
            "bg_get_bytes": 0,
            "put_count": 0,
            "put_bytes": 0,
            "list_count": 0,
            "delete_count": 0,
            "get_by_class": [
                {"get_count": 0, "get_bytes": 0},
                {"get_count": 0, "get_bytes": 0},
                {"get_count": 0, "get_bytes": 0},
                {"get_count": 0, "get_bytes": 0}
            ]
        }"#;
        let legacy: UsageSnapshot = from_str(legacy_json).expect("deserialize legacy snapshot");
        assert_eq!(legacy.hedge_count, 0);
        assert!(legacy.is_zero());
    }

    #[tokio::test]
    async fn background_gets_are_split() {
        let m = UsageMeter::new();
        m.record_get("superfiles/a.parquet", None, 10);
        scope_background(async {
            m.record_get("superfiles/b.parquet", Some((0, 5)), 5);
        })
        .await;
        let s = m.snapshot();
        assert_eq!(s.get_count, 1);
        assert_eq!(s.get_bytes, 10);
        assert_eq!(s.bg_get_count, 1);
        assert_eq!(s.bg_get_bytes, 5);
    }
}
