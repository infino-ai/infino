// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Built object stores, shared by every provider in the process that names
//! the same bucket with the same settings.
//!
//! A provider is made per table, and each table of a catalog lives under its
//! own prefix of one bucket. Building an `object_store` client loads the
//! system root certificates, and the client starts with no pooled
//! connections and, under ambient credentials, no token: its first request
//! fetches a token and opens a TCP and TLS connection. Providers that differ
//! only by prefix share one built store instead, which applies no prefix of
//! its own (the provider adds it to each path), so they share its connection
//! pool and its credential cache.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, LazyLock, Mutex, PoisonError, Weak},
};

use super::{StorageError, StorageOptions};

/// One backend's built stores, by [`key`]. Held weakly: a store lives as
/// long as a provider holds it, and the next provider after the last is
/// dropped builds a new one.
pub(crate) struct SharedStores<T> {
    stores: LazyLock<Mutex<HashMap<String, Weak<T>>>>,
}

impl<T> SharedStores<T> {
    pub(crate) const fn new() -> Self {
        Self {
            stores: LazyLock::new(Mutex::default),
        }
    }

    /// The store kept under `key`, else the one `build` makes, kept under it.
    /// `build` runs under the map's lock, so two providers asking at once
    /// build one store.
    pub(crate) fn get_or_build(
        &self,
        key: String,
        build: impl FnOnce() -> Result<T, StorageError>,
    ) -> Result<Arc<T>, StorageError> {
        let mut stores = self.stores.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(store) = stores.get(&key).and_then(Weak::upgrade) {
            return Ok(store);
        }
        Ok(keep(&mut stores, key, build()?))
    }

    /// [`Self::get_or_build`] for a store `build` may decline to make
    /// (`None`), which keeps nothing.
    pub(crate) fn get_or_build_some(
        &self,
        key: String,
        build: impl FnOnce() -> Result<Option<T>, StorageError>,
    ) -> Result<Option<Arc<T>>, StorageError> {
        let mut stores = self.stores.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(store) = stores.get(&key).and_then(Weak::upgrade) {
            return Ok(Some(store));
        }
        Ok(build()?.map(|store| keep(&mut stores, key, store)))
    }
}

/// Keep `store` under `key` in `stores`, dropping the entries no provider
/// holds any more.
fn keep<T>(stores: &mut HashMap<String, Weak<T>>, key: String, store: T) -> Arc<T> {
    let store = Arc::new(store);
    stores.retain(|_, kept| kept.strong_count() > 0);
    stores.insert(key, Arc::downgrade(&store));
    store
}

/// The key of the store for `bucket` under `opts`. The options choose the
/// account, region, endpoint and credentials behind a bucket name, so two
/// stores share only when all of them match. Each name and value is written
/// quoted and escaped, so no two different sets of options give one key,
/// whatever characters a value holds. The key holds credentials: it stays in
/// this process's memory and is never logged.
pub(crate) fn key(bucket: &str, opts: &StorageOptions) -> String {
    let sorted: BTreeMap<_, _> = opts.iter().collect();
    format!("{bucket:?} {sorted:?}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(pairs: &[(&str, &str)]) -> StorageOptions {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn one_key_shares_one_store_while_it_is_held() {
        let stores = SharedStores::<u32>::new();
        let mut builds = 0;
        let first = stores
            .get_or_build("k".to_string(), || {
                builds += 1;
                Ok(1)
            })
            .expect("build");
        let again = stores
            .get_or_build("k".to_string(), || {
                builds += 1;
                Ok(2)
            })
            .expect("kept");
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(builds, 1);

        drop((first, again));
        let rebuilt = stores
            .get_or_build("k".to_string(), || Ok(3))
            .expect("rebuild");
        assert_eq!(*rebuilt, 3, "a store no provider holds is built afresh");
    }

    #[test]
    fn a_failed_build_keeps_nothing() {
        let stores = SharedStores::<u32>::new();
        let err = stores.get_or_build("k".to_string(), || {
            Err(StorageError::Permanent {
                uri: "k".into(),
                source: "refused".into(),
            })
        });
        assert!(err.is_err());
        let built = stores
            .get_or_build("k".to_string(), || Ok(7))
            .expect("build");
        assert_eq!(*built, 7);
    }

    #[test]
    fn options_that_differ_never_share_a_key_whatever_their_values_hold() {
        let joined = opts(&[("account", "one\nkey=two")]);
        let split = opts(&[("account", "one"), ("key", "two")]);
        assert_ne!(key("bucket", &joined), key("bucket", &split));
        assert_ne!(key("a\nb", &opts(&[])), key("a", &opts(&[("b", "")])));
    }

    #[test]
    fn the_key_is_the_bucket_and_every_option_in_any_order() {
        let a = opts(&[("region", "us"), ("account", "one")]);
        let b = opts(&[("account", "one"), ("region", "us")]);
        assert_eq!(key("bucket", &a), key("bucket", &b));
        assert_ne!(key("bucket", &a), key("other", &a));
        assert_ne!(
            key("bucket", &a),
            key("bucket", &opts(&[("account", "two"), ("region", "us")]))
        );
    }
}
