// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The JSON paths a superfile does not type, as a scan reads them.
//!
//! The typed paths reach the scan as columns spliced into its footer
//! ([`super::json_paths_scan`]). A path past the cap is stored in the
//! region's overflow column instead, as a slice of `(row, value)` entries
//! sorted by row ([`super::json_paths`]), which no footer can splice: it
//! holds a value for some rows, not one per row. So for the paths a scan
//! calls a JSON function on, the reader builds a small typed file in
//! memory, one column per path holding its values in the body's row groups
//! and null elsewhere, with the path's route, and the scan splices it like
//! the region's own typed file. Its offsets start at [`VIRTUAL_BASE`], past
//! any superfile's end, and the scan's reader serves them from memory.
//!
//! The same file answers two more cases without any value: a path the
//! dictionary lists with a function no row reads (null), and a key path it
//! does not list when its absence is exact (every function null). Every
//! other path is left to parsing.

use std::{
    iter, mem,
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};

use arrow::compute::{concat, take};
use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array, cast::AsArray, new_null_array};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use bytes::Bytes;
use futures::{FutureExt, StreamExt, future::BoxFuture};
use parquet::{
    arrow::{
        ArrowWriter, ProjectionMask,
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, RowSelection},
        async_reader::{AsyncFileReader, ParquetRecordBatchStreamBuilder},
    },
    basic::Compression,
    errors::{ParquetError, Result as ParquetResult},
    file::{
        metadata::{KeyValue, PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader},
        properties::WriterProperties,
    },
};

use super::{
    LazyByteSource,
    json_paths::{
        Answer, ColumnTotals, Kind, OVERFLOW_ROW, OVERFLOW_VALUES, PathEntry, ROUTES_KEY, Route,
        encode_routes, is_key_path,
    },
    json_paths_scan::TypedPaths,
};

/// Where a superfile's built typed file starts, as the scan addresses it:
/// past the end of any superfile.
pub(crate) const VIRTUAL_BASE: u64 = 1 << 56;

/// How the built file answers one path.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Planned {
    /// From the values in this slice of the overflow column, of this type.
    Values {
        kind: Kind,
        slice: Range<u64>,
        answers: [Answer; 4],
    },
    /// With no value: every function the file does not parse is null.
    Answers([Answer; 4]),
}

/// How the built file answers `path` of a column whose totals are `column`,
/// from its dictionary entry, `None` when it is not listed. `None` when the
/// file has nothing to say: the path is typed (the region's own typed file
/// reads it), or every function on it parses.
pub(crate) fn plan(
    entry: Option<&PathEntry>,
    column: &ColumnTotals,
    path: &str,
) -> Option<Planned> {
    let Some(entry) = entry else {
        // A path the walk never reports, through an array, may be held all
        // the same; a key path missing from a whole listing of regular rows
        // is held by no row.
        return (is_key_path(path) && column.absence_is_exact())
            .then_some(Planned::Answers([Answer::Null; 4]));
    };
    if entry.typed.is_some() {
        return None;
    }
    let answers = [
        entry.int.answer,
        entry.float.answer,
        entry.bool.answer,
        entry.str.answer,
    ];
    match &entry.overflow {
        Some((kind, slice)) => Some(Planned::Values {
            kind: *kind,
            slice: slice.clone(),
            answers,
        }),
        // Not stored: each function is null or parses.
        None if answers.contains(&Answer::Null) => Some(Planned::Answers(answers)),
        None => None,
    }
}

/// A Parquet file read through a byte source, its footer already read, and
/// the ranges read.
struct SourceReader {
    source: Arc<dyn LazyByteSource>,
    meta: Arc<ParquetMetaData>,
    read: Arc<Mutex<Vec<Range<u64>>>>,
}

impl AsyncFileReader for SourceReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        let source = Arc::clone(&self.source);
        self.read
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(range.clone());
        async move {
            source
                .range(range.start, range.end - range.start)
                .await
                .map_err(|error| ParquetError::External(Box::new(error)))
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        _options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        let meta = Arc::clone(&self.meta);
        async move { Ok(meta) }.boxed()
    }
}

/// The entries in `slice` of the overflow column read through `source`,
/// whose footer is `meta`: each entry's row, its value of type `kind`, and
/// the ranges of `source` read for them. Reads only the pages the slice
/// falls in.
pub(crate) async fn read_slice(
    source: Arc<dyn LazyByteSource>,
    meta: Arc<ParquetMetaData>,
    kind: Kind,
    slice: Range<u64>,
) -> ParquetResult<(UInt32Array, ArrayRef, Vec<Range<u64>>)> {
    let entries = u64::try_from(meta.file_metadata().num_rows())
        .map_err(|_| ParquetError::General("overflow column: negative row count".into()))?;
    if slice.end > entries || slice.start > slice.end {
        return Err(ParquetError::General(
            "overflow column: a slice past its entries".into(),
        ));
    }
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let arrow = ArrowReaderMetadata::try_new(Arc::clone(&meta), options)?;
    let roots = [0, 1 + kind.index()];
    let mask = ProjectionMask::roots(arrow.parquet_schema(), roots);
    let selection = RowSelection::from_consecutive_ranges(
        iter::once(slice.start as usize..slice.end as usize),
        entries as usize,
    );
    let read = Arc::new(Mutex::new(Vec::new()));
    let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(
        SourceReader {
            source,
            meta,
            read: Arc::clone(&read),
        },
        arrow,
    )
    .with_projection(mask)
    .with_row_selection(selection)
    .build()?;
    let mut rows: Vec<ArrayRef> = Vec::new();
    let mut values: Vec<ArrayRef> = Vec::new();
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        let row = batch
            .column_by_name(OVERFLOW_ROW)
            .ok_or_else(|| ParquetError::General("overflow column: no rows".into()))?;
        let value = batch
            .column_by_name(OVERFLOW_VALUES[kind.index()])
            .ok_or_else(|| ParquetError::General("overflow column: no values".into()))?;
        rows.push(Arc::clone(row));
        values.push(Arc::clone(value));
    }
    let concat = |parts: &[ArrayRef], data_type: &DataType| -> ParquetResult<ArrayRef> {
        if parts.is_empty() {
            return Ok(new_null_array(data_type, 0));
        }
        let refs: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
        Ok(concat(&refs)?)
    };
    let rows = concat(&rows, &DataType::UInt32)?;
    let values = concat(&values, &kind.data_type())?;
    if rows.len() as u64 != slice.end - slice.start || rows.null_count() > 0 {
        return Err(ParquetError::General(
            "overflow column: a slice read short".into(),
        ));
    }
    let read = mem::take(&mut *read.lock().unwrap_or_else(PoisonError::into_inner));
    Ok((rows.as_primitive().clone(), values, read))
}

/// One column of a built typed file, before it is cut into row groups.
#[derive(Debug, Clone)]
pub(crate) enum VirtualColumn {
    /// Null on every row: the route answers each function without a value.
    Null,
    /// `values` on `rows`, ascending, and null on every other row.
    Entries { rows: UInt32Array, values: ArrayRef },
}

impl VirtualColumn {
    /// The entries `rows` holding `values`, checked to ascend strictly and
    /// to stay below `total`. `None` otherwise.
    pub(crate) fn entries(rows: UInt32Array, values: ArrayRef, total: usize) -> Option<Self> {
        let ascending = rows.values().windows(2).all(|pair| pair[0] < pair[1]);
        let inside = rows
            .values()
            .last()
            .is_none_or(|&last| (last as usize) < total);
        (ascending && inside && rows.len() == values.len())
            .then_some(Self::Entries { rows, values })
    }

    /// Its Arrow type.
    fn data_type(&self) -> DataType {
        match self {
            Self::Null => DataType::Int64,
            Self::Entries { values, .. } => values.data_type().clone(),
        }
    }

    /// Its rows `group` as an array over each of them: a value where an
    /// entry is, null elsewhere. Holds one index per row of the group, not
    /// of the file.
    fn group(&self, group: Range<usize>) -> Result<ArrayRef, ArrowError> {
        let Self::Entries { rows, values } = self else {
            return Ok(new_null_array(&DataType::Int64, group.len()));
        };
        let held = rows.values();
        let first = held.partition_point(|&row| (row as usize) < group.start);
        let end = held.partition_point(|&row| (row as usize) < group.end);
        let mut at: Vec<Option<u32>> = vec![None; group.len()];
        for (i, &row) in held[first..end].iter().enumerate() {
            at[row as usize - group.start] = Some((first + i) as u32);
        }
        take(values.as_ref(), &UInt32Array::from(at), None)
    }
}

/// A typed file built in memory for a scan: its footer as the splice reads
/// it, and its bytes, which the scan reads at [`VIRTUAL_BASE`].
#[derive(Debug)]
pub(crate) struct VirtualPaths {
    pub(crate) typed: TypedPaths,
    pub(crate) bytes: Bytes,
    /// The ranges of the overflow column read to build it, which a scan
    /// that reads it counts as its page reads.
    pub(crate) read: Vec<Range<u64>>,
}

impl VirtualPaths {
    /// The file over `columns`, each a route and its column, in row groups
    /// of `row_groups` rows (the body's), built from the overflow column's
    /// ranges `read`. Written a row group at a time, so it holds a row
    /// group's worth of each column at once and never the whole file's.
    pub(crate) fn build(
        row_groups: &[usize],
        columns: Vec<(Route, VirtualColumn)>,
        read: Vec<Range<u64>>,
    ) -> ParquetResult<Self> {
        let fields: Vec<Field> = columns
            .iter()
            .enumerate()
            .map(|(i, (_, column))| Field::new(format!("inf.v.{i}"), column.data_type(), true))
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let props = WriterProperties::builder()
            .set_compression(Compression::UNCOMPRESSED)
            .set_max_row_group_row_count(None)
            .build();
        let mut writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(props))?;
        let mut offset = 0usize;
        for &rows in row_groups.iter().filter(|&&n| n > 0) {
            let arrays = columns
                .iter()
                .map(|(_, column)| column.group(offset..offset + rows))
                .collect::<Result<Vec<ArrayRef>, ArrowError>>()?;
            writer.write(&RecordBatch::try_new(Arc::clone(&schema), arrays)?)?;
            writer.flush()?;
            offset += rows;
        }
        let routes: Vec<Route> = columns.into_iter().map(|(route, _)| route).collect();
        writer.append_key_value_metadata(KeyValue::new(
            ROUTES_KEY.to_string(),
            encode_routes(&routes),
        ));
        let bytes = Bytes::from(writer.into_inner()?);
        let meta = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(&bytes)?;
        Ok(Self {
            typed: TypedPaths::new(meta, VIRTUAL_BASE)?,
            bytes,
            read,
        })
    }

    /// The bytes at `range`, as the scan addresses them; `None` for a range
    /// outside the file.
    pub(crate) fn range(&self, range: &Range<u64>) -> Option<Bytes> {
        let start = usize::try_from(range.start.checked_sub(VIRTUAL_BASE)?).ok()?;
        let end = usize::try_from(range.end.checked_sub(VIRTUAL_BASE)?).ok()?;
        (start <= end && end <= self.bytes.len()).then(|| self.bytes.slice(start..end))
    }

    /// Bytes it holds, for the caches that keep it.
    pub(crate) fn memory_size(&self) -> usize {
        self.bytes.len() + self.typed.memory_size() + self.read.capacity() * size_of::<Range<u64>>()
    }
}

#[cfg(test)]
#[path = "json_paths_overflow_tests.rs"]
mod tests;
