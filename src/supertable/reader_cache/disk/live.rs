// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Which cached superfiles the tables on a store still name. Eviction takes the others first: no
//! new query reads a file a compaction replaced, however recently it was read.

use std::sync::{
    Arc, Mutex, PoisonError, Weak,
    atomic::{AtomicUsize, Ordering},
};

use rustc_hash::FxHashSet;

use crate::supertable::manifest::SuperfileUri;

/// A table whose superfiles a store caches.
pub(crate) trait LiveSuperfiles: Send + Sync {
    /// Every superfile the table's current manifest names, or `None` when it cannot name them
    /// all without I/O. The same set, by pointer, until the manifest changes.
    fn live_superfiles(&self) -> Option<Arc<FxHashSet<SuperfileUri>>>;
}

/// The tables that registered on one store: a user table, its vector index and its companions
/// share one. A companion that failed to open never registers, so its cached files count as
/// replaced until it opens; no query can read them meanwhile.
#[derive(Default)]
pub(super) struct LiveTables {
    tables: Mutex<Vec<Weak<dyn LiveSuperfiles>>>,
    /// Commits under way whose files are cached already, and tables opening: no table names
    /// those files yet.
    commits_cached_ahead: Arc<AtomicUsize>,
}

impl LiveTables {
    pub(super) fn register(&self, table: Weak<dyn LiveSuperfiles>) {
        let mut tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        tables.retain(|table| table.strong_count() > 0);
        tables.push(table);
    }

    pub(super) fn cache_ahead_of_commit(&self) -> CachedAheadOfCommit {
        self.commits_cached_ahead.fetch_add(1, Ordering::AcqRel);
        CachedAheadOfCommit(Arc::clone(&self.commits_cached_ahead))
    }

    /// What every open table on the store names. `None` when no file is known to be replaced: no
    /// table is open, one cannot name all its files, a commit's files are cached ahead of it, or
    /// a table is opening.
    /// Each table is asked outside the lock. Tables move on while an eviction scans the cache:
    /// check [`Self::unchanged_since`] after each scan.
    pub(super) fn live(&self) -> Option<LiveSets> {
        if self.commits_cached_ahead.load(Ordering::Acquire) > 0 {
            return None;
        }
        let tables: Vec<Arc<dyn LiveSuperfiles>> = {
            let tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
            tables.iter().filter_map(Weak::upgrade).collect()
        };
        if tables.is_empty() {
            return None;
        }
        tables
            .iter()
            .map(|table| table.live_superfiles())
            .collect::<Option<Vec<_>>>()
            .map(LiveSets)
    }

    /// Whether the tables would still answer `live`: none opened, closed or moved to a new
    /// manifest, and no commit is caching ahead. Check it after scanning the cache and before
    /// evicting what the scan took for replaced: a file cached since may be one no set names yet.
    pub(super) fn unchanged_since(&self, live: &LiveSets) -> bool {
        // A table hands out the same set until its manifest changes. A commit that cached ahead
        // moves its table's manifest before it lets go, or fails, and an opening table registers
        // before it lets go.
        self.live().is_some_and(|now| {
            now.0.len() == live.0.len()
                && now
                    .0
                    .iter()
                    .zip(&live.0)
                    .all(|(now, then)| Arc::ptr_eq(now, then))
        })
    }
}

/// Held by a writer from before it caches a commit's files until the commit names them, or
/// fails, and by a table from the start of its open until it registers. An eviction that starts
/// while one is held takes no file for replaced.
pub(crate) struct CachedAheadOfCommit(Arc<AtomicUsize>);

impl Drop for CachedAheadOfCommit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The live superfiles of every table on a store, one set per table.
pub(crate) struct LiveSets(Vec<Arc<FxHashSet<SuperfileUri>>>);

impl LiveSets {
    /// Whether no table names `uri` any more.
    pub(super) fn replaced(&self, uri: &SuperfileUri) -> bool {
        !self.0.iter().any(|live| live.contains(uri))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs::File,
        sync::{
            Arc, Barrier, Mutex, Weak,
            atomic::{AtomicBool, Ordering},
        },
        time::{Duration, SystemTime},
    };

    use rustc_hash::FxHashSet;
    use tempfile::TempDir;
    use tokio::{
        runtime::Handle,
        task::{JoinHandle, spawn_blocking},
        time::sleep,
    };

    use crate::supertable::{
        manifest::SuperfileUri,
        reader_cache::{
            block_source::CACHE_BLOCK_BYTES,
            disk::{
                DiskCacheError, DiskCacheStore, EntryAccounting, LiveSuperfiles, test_support::*,
            },
        },
    };

    /// How much earlier the older block file was last used.
    const OLDER_BY: Duration = Duration::from_secs(60);

    /// A table naming a set of files, or unable to name its files when `None`. Like a real
    /// table it hands out the same set until its manifest changes ([`Self::commit`]).
    struct Table(Mutex<Option<Arc<FxHashSet<SuperfileUri>>>>);

    impl Table {
        fn commit(&self, live: &[SuperfileUri]) {
            *self.0.lock().expect("lock") = Some(Arc::new(live.iter().copied().collect()));
        }
    }

    impl LiveSuperfiles for Table {
        fn live_superfiles(&self) -> Option<Arc<FxHashSet<SuperfileUri>>> {
            self.0.lock().expect("lock").clone()
        }
    }

    /// A [`Table`] that, the first time it is asked, waits there with its answer: once when
    /// asked, once to answer.
    struct PausingTable {
        table: Table,
        paused: AtomicBool,
        asked: Barrier,
        answer: Barrier,
    }

    impl PausingTable {
        fn naming(live: &[SuperfileUri]) -> Arc<Self> {
            let table = Table(Mutex::new(None));
            table.commit(live);
            Arc::new(Self {
                table,
                paused: AtomicBool::new(false),
                asked: Barrier::new(2),
                answer: Barrier::new(2),
            })
        }
    }

    impl LiveSuperfiles for PausingTable {
        fn live_superfiles(&self) -> Option<Arc<FxHashSet<SuperfileUri>>> {
            let live = self.table.live_superfiles();
            if !self.paused.swap(true, Ordering::AcqRel) {
                self.asked.wait();
                self.answer.wait();
            }
            live
        }
    }

    /// Start `evict_at_least(1)` on `store` and return once it is asking `table`, with the
    /// eviction and the way to let it answer.
    async fn evict_while_asking(
        store: &Arc<DiskCacheStore>,
        table: &Arc<PausingTable>,
    ) -> JoinHandle<Result<(), DiskCacheError>> {
        store.register_live_superfiles(Arc::downgrade(table) as Weak<dyn LiveSuperfiles>);
        let evicting = spawn_blocking({
            let store = Arc::clone(store);
            move || Handle::current().block_on(store.evict_at_least(1))
        });
        let asking = Arc::clone(table);
        spawn_blocking(move || asking.asked.wait())
            .await
            .expect("asked");
        evicting
    }

    /// Let `table`'s paused answer go, then wait for `evicting`.
    async fn answer_and_evict(
        table: &Arc<PausingTable>,
        evicting: JoinHandle<Result<(), DiskCacheError>>,
    ) {
        let answering = Arc::clone(table);
        spawn_blocking(move || answering.answer.wait())
            .await
            .expect("answer");
        evicting.await.expect("join").expect("evict");
    }

    /// Register a table on `store`. It stays registered while the returned handle lives.
    fn open_table(store: &DiskCacheStore, live: Option<&[SuperfileUri]>) -> Arc<Table> {
        let table = Arc::new(Table(Mutex::new(None)));
        if let Some(live) = live {
            table.commit(live);
        }
        store.register_live_superfiles(Arc::downgrade(&table) as Weak<dyn LiveSuperfiles>);
        table
    }

    /// A store holding two files queries read, the first before the second.
    async fn older_and_newer() -> (TempDir, Arc<DiskCacheStore>, SuperfileUri, SuperfileUri) {
        let (dir, store) = test_store();
        let older = SuperfileUri::new_v4();
        let newer = SuperfileUri::new_v4();
        for uri in [older, newer] {
            read_and_release(&store, &uri).await;
        }
        (dir, store, older, newer)
    }

    #[tokio::test]
    async fn a_replaced_file_goes_before_an_older_live_one() {
        let (_dir, store, older, newer) = older_and_newer().await;
        let _table = open_table(&store, Some(&[older]));

        store.evict_at_least(1).await.expect("evict");

        assert!(store.cached.contains_key(&older), "the live file stays");
        assert!(!store.cached.contains_key(&newer), "the replaced one went");
        assert!(!store.cache_path(&newer).exists(), "with its file");
        assert_eq!(store.stats().n_evictions, 1);
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn replaced_files_go_oldest_first_and_live_ones_follow() {
        let (_dir, store) = test_store();
        let live = SuperfileUri::new_v4();
        let older = SuperfileUri::new_v4();
        let newer = SuperfileUri::new_v4();
        for uri in [live, older, newer] {
            read_and_release(&store, &uri).await;
        }
        let _table = open_table(&store, Some(&[live]));

        for gone in [older, newer, live] {
            assert!(store.cached.contains_key(&gone), "not yet its turn");
            store.evict_at_least(1).await.expect("evict");
            assert!(!store.cached.contains_key(&gone));
        }
    }

    #[tokio::test]
    async fn a_table_that_cannot_name_its_files_keeps_the_order_by_last_use() {
        let (_dir, store, older, newer) = older_and_newer().await;
        let _complete = open_table(&store, Some(&[older]));
        let _incomplete = open_table(&store, None);

        store.evict_at_least(1).await.expect("evict");

        assert!(!store.cached.contains_key(&older), "least recently used");
        assert!(store.cached.contains_key(&newer));
    }

    #[tokio::test]
    async fn a_file_any_table_on_the_store_names_is_live() {
        let (_dir, store, older, newer) = older_and_newer().await;
        let _index = open_table(&store, Some(&[older]));
        let _user = open_table(&store, Some(&[]));

        store.evict_at_least(1).await.expect("evict");

        assert!(store.cached.contains_key(&older), "the index names it");
        assert!(!store.cached.contains_key(&newer), "no table does");
    }

    #[tokio::test]
    async fn a_closed_table_is_forgotten_when_another_opens() {
        let (_dir, store) = test_store();
        drop(open_table(&store, Some(&[])));
        let _open = open_table(&store, Some(&[]));

        assert_eq!(store.live_tables.tables.lock().expect("lock").len(), 1);
    }

    #[tokio::test]
    async fn a_closed_table_makes_nothing_replaced() {
        let (_dir, store, older, newer) = older_and_newer().await;
        drop(open_table(&store, Some(&[older])));

        store.evict_at_least(1).await.expect("evict");

        assert!(!store.cached.contains_key(&older), "least recently used");
        assert!(store.cached.contains_key(&newer));
    }

    #[tokio::test]
    async fn a_held_replaced_file_goes_first_once_the_query_lets_go() {
        let (_dir, store, older, newer) = older_and_newer().await;
        let latest = SuperfileUri::new_v4();
        read_and_release(&store, &latest).await;
        let _table = open_table(&store, Some(&[older, newer]));
        let held = store.reader(&latest).await.expect("reader");

        store.evict_at_least(1).await.expect("evict");
        assert!(store.cached.contains_key(&latest), "held");
        assert!(!store.cached.contains_key(&older), "last use decided");

        drop(held);
        store.evict_at_least(1).await.expect("evict");
        assert!(!store.cached.contains_key(&latest), "let go of, so it went");
        assert!(store.cached.contains_key(&newer));
    }

    #[tokio::test]
    async fn files_cached_ahead_of_a_commit_are_not_taken_for_replaced() {
        let (_dir, store) = test_store();
        let named = SuperfileUri::new_v4();
        read_and_release(&store, &named).await;
        let table = open_table(&store, Some(&[named]));
        let ahead = SuperfileUri::new_v4();

        // The writer caches the commit's file first. No table names it yet, and still the least
        // recently used file goes, not this one.
        let commit = store.cache_ahead_of_commit();
        store
            .insert_warm(&ahead, tiny_superfile_bytes())
            .await
            .expect("insert");
        sleep(CACHE_USE_STEP).await;
        store.evict_at_least(1).await.expect("evict");
        assert!(store.cached.contains_key(&ahead));
        assert!(!store.cached.contains_key(&named), "least recently used");

        // The commit lands and a later one replaces a file read since: that one goes first.
        table.commit(&[ahead]);
        drop(commit);
        let replaced = SuperfileUri::new_v4();
        read_and_release(&store, &replaced).await;
        store.evict_at_least(1).await.expect("evict");
        assert!(store.cached.contains_key(&ahead), "named by now");
        assert!(!store.cached.contains_key(&replaced));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn files_cached_ahead_of_a_commit_during_an_eviction_are_not_taken_for_replaced() {
        let (_dir, store) = test_store();
        let named = SuperfileUri::new_v4();
        read_and_release(&store, &named).await;
        let table = PausingTable::naming(&[named]);
        // The eviction checks no commit is caching ahead, then asks the table and waits there.
        let evicting = evict_while_asking(&store, &table).await;

        // Meanwhile a writer caches a commit's file, which the table's answer does not name.
        let ahead = SuperfileUri::new_v4();
        let _commit = store.cache_ahead_of_commit();
        store
            .insert_warm(&ahead, tiny_superfile_bytes())
            .await
            .expect("insert");
        answer_and_evict(&table, evicting).await;

        assert!(store.cached.contains_key(&ahead), "the commit's file stays");
        assert!(!store.cached.contains_key(&named), "least recently used");
        store.assert_budget_consistent();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_file_a_newer_manifest_names_cached_during_an_eviction_is_not_taken_for_replaced() {
        let (_dir, store) = test_store();
        let named = SuperfileUri::new_v4();
        read_and_release(&store, &named).await;
        let table = PausingTable::naming(&[named]);
        let evicting = evict_while_asking(&store, &table).await;

        // Meanwhile an append moves the table to a manifest naming its file, then caches it.
        let appended = SuperfileUri::new_v4();
        table.table.commit(&[named, appended]);
        store
            .insert_warm(&appended, tiny_superfile_bytes())
            .await
            .expect("insert");
        answer_and_evict(&table, evicting).await;

        assert!(
            store.cached.contains_key(&appended),
            "the appended file stays"
        );
        assert!(!store.cached.contains_key(&named), "least recently used");
        store.assert_budget_consistent();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_file_a_table_opened_during_an_eviction_names_is_not_taken_for_replaced() {
        let (_dir, store) = test_store();
        let named = SuperfileUri::new_v4();
        read_and_release(&store, &named).await;
        let table = PausingTable::naming(&[named]);
        let evicting = evict_while_asking(&store, &table).await;

        // Meanwhile another table opens on the store and a query caches one of its files.
        let opened_file = SuperfileUri::new_v4();
        let _opened = open_table(&store, Some(&[opened_file]));
        store
            .insert_warm(&opened_file, tiny_superfile_bytes())
            .await
            .expect("insert");
        answer_and_evict(&table, evicting).await;

        assert!(
            store.cached.contains_key(&opened_file),
            "the opened table's file stays"
        );
        assert!(!store.cached.contains_key(&named), "least recently used");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn a_replaced_file_read_in_blocks_counts_as_freed() {
        let (_dir, store) = test_store_with(lazy_streaming);
        let live = SuperfileUri::new_v4();
        let replaced = SuperfileUri::new_v4();
        for uri in [live, replaced] {
            put_superfile(&store, &uri, tiny_superfile_bytes()).await;
            open_and_fill_a_block(&store, &uri).await;
            sleep(CACHE_USE_STEP).await;
        }
        let entry = store.cached.get(&replaced).expect("cached");
        assert_eq!(entry.accounting, EntryAccounting::SourceOwned);
        let blocks = entry.size_bytes.load(Ordering::Acquire);
        assert!(blocks > 0, "the read filled a block");
        drop(entry);
        let _table = open_table(&store, Some(&[live]));

        // The blocks come back to the budget as the entry drops, and the eviction counts them:
        // it does not go on to the live file for room it already made.
        store.evict_at_least(blocks).await.expect("evict");

        assert!(!store.cached.contains_key(&replaced));
        assert!(store.cached.contains_key(&live), "one file was enough");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn live_files_make_up_what_replaced_ones_do_not_cover() {
        let (_dir, store) = test_store();
        let uris: [SuperfileUri; 3] = [(); 3].map(|()| SuperfileUri::new_v4());
        for uri in &uris {
            read_and_release(&store, uri).await;
        }
        let [older, newer, replaced] = uris;
        let _table = open_table(&store, Some(&[older, newer]));
        let one_file = store.stats().current_bytes / 3;

        // One byte more than the replaced file frees: one live file goes too, the older.
        store.evict_at_least(one_file + 1).await.expect("evict");

        assert!(!store.cached.contains_key(&replaced));
        assert!(!store.cached.contains_key(&older), "least recently used");
        assert!(store.cached.contains_key(&newer), "two files were enough");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn a_replaced_entry_goes_before_a_live_never_opened_file() {
        let bytes = tiny_superfile_bytes();
        let (_dir, before_restart) = test_store();
        let never_opened = SuperfileUri::new_v4();
        seed_cache_file(&before_restart, &never_opened, &bytes);
        let store = reopen_store(&before_restart, |_| {});
        let replaced = SuperfileUri::new_v4();
        read_and_release(&store, &replaced).await;
        let _table = open_table(&store, Some(&[never_opened]));

        store.evict_at_least(1).await.expect("evict");

        assert!(store.cache_path(&never_opened).is_file(), "live file stays");
        assert!(!store.cached.contains_key(&replaced));
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn replaced_entries_make_up_only_what_replaced_never_opened_files_do_not_cover() {
        let (_dir, before_restart) = test_store();
        let never_opened = SuperfileUri::new_v4();
        let freed_first = seed_cache_file(&before_restart, &never_opened, &tiny_superfile_bytes());
        let store = reopen_store(&before_restart, |_| {});
        let older = SuperfileUri::new_v4();
        let newer = SuperfileUri::new_v4();
        for uri in [older, newer] {
            read_and_release(&store, &uri).await;
        }
        let _table = open_table(&store, Some(&[]));

        store.evict_at_least(freed_first + 1).await.expect("evict");

        assert!(!store.cache_path(&never_opened).exists(), "went first");
        assert!(!store.cached.contains_key(&older));
        assert!(store.cached.contains_key(&newer), "the room was made");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn live_never_opened_files_make_up_only_what_replaced_entries_do_not_cover() {
        let (_dir, before_restart) = test_store();
        let never_opened = [SuperfileUri::new_v4(), SuperfileUri::new_v4()];
        for uri in &never_opened {
            seed_cache_file(&before_restart, uri, &tiny_superfile_bytes().slice(..1));
        }
        let store = reopen_store(&before_restart, |_| {});
        let replaced = SuperfileUri::new_v4();
        read_and_release(&store, &replaced).await;
        let freed_first = store.cached.get(&replaced).expect("cached").charged_bytes();
        let _table = open_table(&store, Some(&never_opened));

        store.evict_at_least(freed_first + 1).await.expect("evict");

        let left = never_opened
            .iter()
            .filter(|uri| store.cache_path(uri).is_file())
            .count();
        assert_eq!(left, 1, "one live file covers the last byte");
        store.assert_budget_consistent();
    }

    /// A pass over never-opened files or block files frees nothing when a table moved on since
    /// it was handed the sets: a file they took for replaced may be one the new manifest names.
    #[tokio::test]
    async fn a_pass_over_unopened_files_frees_nothing_when_a_table_moved_on() {
        let (_dir, before_restart) = test_store();
        let never_opened = SuperfileUri::new_v4();
        seed_cache_file(&before_restart, &never_opened, &tiny_superfile_bytes());
        let in_blocks = SuperfileUri::new_v4();
        seed_valid_block_file(&before_restart, &in_blocks, CACHE_BLOCK_BYTES, &[0]);
        let store = reopen_store(&before_restart, |_| {});
        let table = open_table(&store, Some(&[]));
        let live = store.live_tables.live().expect("the table names its files");

        // A commit moves the table to a manifest naming both.
        table.commit(&[never_opened, in_blocks]);

        assert_eq!(store.evict_unindexed(u64::MAX, None, Some(&live)), 0);
        assert_eq!(store.evict_block_files(u64::MAX, None, Some(&live)), 0);
        assert!(store.cache_path(&never_opened).is_file());
        assert!(store.blocks_path(&in_blocks).exists());
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn a_replaced_block_file_goes_before_an_older_live_one() {
        let (_dir, before_restart) = test_store();
        let older = SuperfileUri::new_v4();
        let newer = SuperfileUri::new_v4();
        for uri in [older, newer] {
            seed_valid_block_file(&before_restart, &uri, CACHE_BLOCK_BYTES, &[0]);
        }
        File::options()
            .write(true)
            .open(before_restart.blocks_path(&older))
            .expect("open blocks")
            .set_modified(SystemTime::now() - OLDER_BY)
            .expect("set mtime");
        let store = reopen_store(&before_restart, |_| {});
        let _table = open_table(&store, Some(&[older]));

        store.evict_at_least(1).await.expect("evict");

        assert!(store.blocks_path(&older).exists(), "live file stays");
        assert!(!store.blocks_path(&newer).exists(), "replaced one went");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn the_file_room_is_made_for_is_kept_even_when_replaced() {
        let (_dir, store, older, newer) = older_and_newer().await;
        let _table = open_table(&store, Some(&[older]));

        store.evict_except(1, Some(&newer)).await.expect("evict");

        assert!(store.cached.contains_key(&newer), "kept");
        assert!(!store.cached.contains_key(&older));
    }
}
