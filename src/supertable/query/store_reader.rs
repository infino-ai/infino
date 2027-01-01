// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`StoreReader`]: a Parquet [`AsyncFileReader`] over one object in an
//! [`ObjectStore`].
//!
//! It reads byte ranges with the store's own range reads and parses the
//! footer with [`ParquetMetaDataReader`]: from a known file size when the
//! caller has one, else through a suffix read that learns the size from the
//! footer itself. The page indexes it loads follow the caller's reader
//! options when those ask for them, else its own preload settings.

use std::{ops::Range, sync::Arc};

use bytes::Bytes;
use futures::{FutureExt, future::BoxFuture};
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt, path::Path};
use parquet::{
    arrow::{
        arrow_reader::ArrowReaderOptions,
        async_reader::{AsyncFileReader, MetadataSuffixFetch},
    },
    errors::Result as ParquetResult,
    file::metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader},
};

/// Reads one Parquet object from `store`; see the module docs.
#[derive(Clone, Debug)]
pub(crate) struct StoreReader {
    store: Arc<dyn ObjectStore>,
    path: Path,
    /// The object's size, when known: the footer is then read without first
    /// asking the store for it.
    file_size: Option<u64>,
    /// Bytes read from the end in the first footer request.
    footer_size_hint: Option<usize>,
    /// Whether the footer read loads the offset index when the reader options
    /// don't ask for page indexes themselves.
    preload_offset_index: bool,
}

impl StoreReader {
    /// A reader for `path` in `store`, its size unknown.
    pub(crate) fn new(store: Arc<dyn ObjectStore>, path: Path) -> Self {
        Self {
            store,
            path,
            file_size: None,
            footer_size_hint: None,
            preload_offset_index: false,
        }
    }

    /// This reader, told the object's size.
    pub(crate) fn with_file_size(self, file_size: u64) -> Self {
        Self {
            file_size: Some(file_size),
            ..self
        }
    }

    /// This reader, reading `hint` bytes from the end in its first footer
    /// request.
    pub(crate) fn with_footer_size_hint(self, hint: usize) -> Self {
        Self {
            footer_size_hint: Some(hint),
            ..self
        }
    }

    /// This reader, loading the offset index with the footer.
    pub(crate) fn with_preload_offset_index(self, preload: bool) -> Self {
        Self {
            preload_offset_index: preload,
            ..self
        }
    }
}

impl MetadataSuffixFetch for &mut StoreReader {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, ParquetResult<Bytes>> {
        let options = GetOptions {
            range: Some(GetRange::Suffix(suffix as u64)),
            ..Default::default()
        };
        async move {
            let response = self.store.get_opts(&self.path, options).await?;
            Ok(response.bytes().await?)
        }
        .boxed()
    }
}

impl AsyncFileReader for StoreReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        async move { Ok(self.store.get_range(&self.path, range).await?) }.boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>>
    where
        Self: Send,
    {
        async move { Ok(self.store.get_ranges(&self.path, &ranges).await?) }.boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        async move {
            let mut metadata = ParquetMetaDataReader::new()
                .with_metadata_options(options.map(|o| o.metadata_options().clone()))
                .with_column_index_policy(PageIndexPolicy::Skip)
                .with_offset_index_policy(PageIndexPolicy::from(self.preload_offset_index))
                .with_prefetch_hint(self.footer_size_hint);
            // Reader options that ask for page indexes decide which load.
            if let Some(options) = options {
                if options.column_index_policy() != PageIndexPolicy::Skip
                    || options.offset_index_policy() != PageIndexPolicy::Skip
                {
                    metadata = metadata
                        .with_column_index_policy(options.column_index_policy())
                        .with_offset_index_policy(options.offset_index_policy());
                }
                if !options.column_index_mask().is_all() {
                    metadata = metadata.with_column_index_mask(options.column_index_mask().clone());
                }
                if !options.offset_index_mask().is_all() {
                    metadata = metadata.with_offset_index_mask(options.offset_index_mask().clone());
                }
            }
            let metadata = match self.file_size {
                Some(size) => metadata.load_and_finish(self, size).await?,
                None => metadata.load_via_suffix_and_finish(self).await?,
            };
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}
