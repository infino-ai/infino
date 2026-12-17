// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Reads of a few rows of a statistics group straight from its cached file: only the 4 KiB
//! blocks that hold those rows, each checked against a hash taken when the section was verified.
//!
//! ```text
//!   group bytes:  | schema | batch header | superfile | min | max | ... | hll | value tables |
//!   blocks:       |  0  |  1  |  2  |  3  |  4  |  5  | ... (4 KiB each, from the group start)
//!   rows [s, e):        read the blocks under each array's rows only, check each, build arrays
//! ```

use std::{fs::File, io, ops::Range, os::unix::fs::FileExt};

use arrow::{
    array::{ArrayData, ArrayDataBuilder},
    buffer::{Buffer, MutableBuffer},
    ipc::{Endianness, MetadataVersion, convert::fb_to_schema, root_as_message},
};
use arrow_schema::DataType;

/// Bytes per block a group is hashed and read in, counted from the group's start.
pub(crate) const BLOCK_BYTES: usize = 4096;

/// Groups smaller than this are always read whole.
pub(crate) const SLICE_FLOOR_BYTES: usize = 64 * 1024;

/// A slice read reads at most 1/8 of its group's bytes; past that the group is read whole.
pub(crate) const SLICE_DIVISOR: usize = 8;

/// The IPC stream's marker before each message's length.
const CONTINUATION: [u8; 4] = [0xff; 4];

/// The marker and the length before each message.
const PREFIX_BYTES: usize = 8;

/// The end-of-stream marker after a group's one batch.
const END_OF_STREAM_BYTES: usize = 8;

/// Why a slice read gave up. Each falls back to reading the whole group; a mismatch removes the
/// cache file first.
#[derive(Debug)]
pub(crate) enum SliceError {
    Io(io::Error),
    /// A block does not hash to what it held when the section was verified.
    Mismatch,
    /// The read would pass its share of the group's bytes.
    OverBudget,
    Malformed(String),
}

/// A block's hash: blake3, cut to 8 bytes, enough to see a change since the section was verified.
pub(crate) fn block_hash(block: &[u8]) -> u64 {
    let hash = blake3::hash(block);
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_le_bytes(first)
}

/// The hash of each block of a group's bytes.
pub(crate) fn block_hashes(group: &[u8]) -> Box<[u64]> {
    group.chunks(BLOCK_BYTES).map(block_hash).collect()
}

/// Where each array of a group's one batch lies in the group's bytes, parsed from its first
/// block. Any layout this does not read (a dictionary, compression, another version) is an error,
/// and the group is then always read whole.
#[derive(Debug)]
pub(crate) struct GroupLayout {
    pub(crate) rows: usize,
    arrays: Vec<(String, ArrayLayout)>,
}

/// One array of a batch: its rows and nulls, its buffers' ranges in the group, and its children.
#[derive(Debug)]
pub(crate) struct ArrayLayout {
    data_type: DataType,
    len: usize,
    null_count: usize,
    buffers: Vec<Range<usize>>,
    children: Vec<ArrayLayout>,
}

impl GroupLayout {
    /// The layout of a group of `group_len` bytes whose first bytes are `head`.
    pub(crate) fn parse(head: &[u8], group_len: usize) -> Result<Self, String> {
        let (schema_message, schema_end) = message(head, 0)?;
        let schema = schema_message
            .header_as_schema()
            .ok_or("a group's first message is not its schema")?;
        if schema_message.bodyLength() != 0 || schema.endianness() != Endianness::Little {
            return Err("a group's schema is not read by slices".to_string());
        }
        let fields = schema.fields().ok_or("a group's schema has no fields")?;
        if fields.iter().any(|field| has_dictionary(&field)) {
            return Err("a group with a dictionary is not read by slices".to_string());
        }
        let schema = fb_to_schema(schema);
        let (batch_message, body_start) = message(head, schema_end)?;
        let batch = batch_message
            .header_as_record_batch()
            .ok_or("a group's second message is not a batch")?;
        if batch.compression().is_some()
            || batch
                .variadicBufferCounts()
                .is_some_and(|counts| !counts.is_empty())
        {
            return Err("a compressed or variadic batch is not read by slices".to_string());
        }
        let body_len = to_usize(batch_message.bodyLength())?;
        // One batch, then the end-of-stream marker, and nothing else.
        if body_start + body_len + END_OF_STREAM_BYTES != group_len {
            return Err("a group is not one batch".to_string());
        }
        let rows = to_usize(batch.length())?;
        let nodes = batch.nodes().ok_or("a batch with no field nodes")?;
        let buffers = batch.buffers().ok_or("a batch with no buffers")?;
        let mut nodes = nodes.iter().map(|node| (node.length(), node.null_count()));
        let mut buffers = buffers
            .iter()
            .map(|buffer| (buffer.offset(), buffer.length()));
        let body = Body {
            start: body_start,
            len: body_len,
        };
        let arrays = schema
            .fields()
            .iter()
            .map(|field| {
                let array = ArrayLayout::parse(field.data_type(), &mut nodes, &mut buffers, &body)?;
                if array.len != rows {
                    return Err("an array's rows differ from its batch's".to_string());
                }
                Ok((field.name().clone(), array))
            })
            .collect::<Result<Vec<_>, String>>()?;
        if nodes.next().is_some() || buffers.next().is_some() {
            return Err("a batch with more field nodes or buffers than arrays".to_string());
        }
        Ok(Self { rows, arrays })
    }

    /// The top-level array named `name`.
    pub(crate) fn array(&self, name: &str) -> Option<&ArrayLayout> {
        self.arrays
            .iter()
            .find(|(array, _)| array == name)
            .map(|(_, layout)| layout)
    }

    /// The top-level arrays' names, in batch order.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.arrays.iter().map(|(name, _)| name.as_str())
    }

    /// About the bytes this layout holds.
    pub(crate) fn size(&self) -> usize {
        size_of::<Self>()
            + self
                .arrays
                .iter()
                .map(|(name, array)| name.len() + array.size())
                .sum::<usize>()
    }
}

/// Where a batch's body lies in its group.
struct Body {
    start: usize,
    len: usize,
}

impl ArrayLayout {
    fn parse(
        data_type: &DataType,
        nodes: &mut impl Iterator<Item = (i64, i64)>,
        buffers: &mut impl Iterator<Item = (i64, i64)>,
        body: &Body,
    ) -> Result<Self, String> {
        let (len, null_count) = nodes.next().ok_or("fewer field nodes than arrays")?;
        let buffer_count = match data_type {
            DataType::Boolean => 2,
            DataType::Utf8 | DataType::Binary | DataType::LargeUtf8 | DataType::LargeBinary => 3,
            DataType::List(_) => 2,
            DataType::Struct(_) => 1,
            other if other.primitive_width().is_some() => 2,
            other => return Err(format!("{other} is not read by slices")),
        };
        let ranges = (0..buffer_count)
            .map(|_| {
                let (offset, length) = buffers.next().ok_or("fewer buffers than arrays need")?;
                let (offset, length) = (to_usize(offset)?, to_usize(length)?);
                if offset.saturating_add(length) > body.len {
                    return Err("a buffer past its batch's body".to_string());
                }
                Ok(body.start + offset..body.start + offset + length)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let children = match data_type {
            DataType::List(item) => vec![Self::parse(item.data_type(), nodes, buffers, body)?],
            DataType::Struct(fields) => fields
                .iter()
                .map(|field| Self::parse(field.data_type(), nodes, buffers, body))
                .collect::<Result<Vec<_>, String>>()?,
            _ => Vec::new(),
        };
        Ok(Self {
            data_type: data_type.clone(),
            len: to_usize(len)?,
            null_count: to_usize(null_count)?,
            buffers: ranges,
            children,
        })
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.buffers.len() * size_of::<Range<usize>>()
            + self.children.iter().map(Self::size).sum::<usize>()
    }

    /// Buffer `index`'s range in the group.
    #[cfg(test)]
    pub(crate) fn buffer(&self, index: usize) -> Range<usize> {
        self.buffers[index].clone()
    }

    pub(crate) fn data_type(&self) -> &DataType {
        &self.data_type
    }

    /// The block bytes a read of rows `[start, end)` reads at least: the bitmap, and the values
    /// or offsets, not the data the offsets point at.
    pub(crate) fn least_block_bytes(&self, start: usize, end: usize) -> usize {
        let part = |buffer: &Range<usize>, range: Range<usize>| match range.end <= buffer.len() {
            true => covering(&(buffer.start + range.start..buffer.start + range.end)),
            false => usize::MAX / 4,
        };
        let bits = start / 8..end.div_ceil(8);
        let nulls = match self.buffers[0].is_empty() {
            true => 0,
            false => part(&self.buffers[0], bits.clone()),
        };
        let values = match &self.data_type {
            DataType::Boolean => part(&self.buffers[1], bits),
            DataType::Utf8 | DataType::Binary | DataType::List(_) => {
                part(&self.buffers[1], start * 4..(end + 1) * 4)
            }
            DataType::LargeUtf8 | DataType::LargeBinary => {
                part(&self.buffers[1], start * 8..(end + 1) * 8)
            }
            DataType::Struct(_) => self
                .children
                .iter()
                .map(|child| child.least_block_bytes(start, end))
                .sum(),
            data_type => {
                let width = data_type.primitive_width().unwrap_or(0);
                part(&self.buffers[1], start * width..end * width)
            }
        };
        nulls.saturating_add(values)
    }

    /// The block bytes a read of every row reads.
    pub(crate) fn block_bytes(&self) -> usize {
        self.buffers.iter().map(covering).sum::<usize>()
            + self.children.iter().map(Self::block_bytes).sum::<usize>()
    }

    /// Rows `[start, end)` as an array of their own, built from the blocks that hold them and
    /// checked as a decode checks them. `start` is a multiple of 8, so no bitmap is shifted.
    pub(crate) fn read_rows(
        &self,
        reader: &mut BlockReader<'_>,
        start: usize,
        end: usize,
    ) -> Result<ArrayData, SliceError> {
        debug_assert_eq!(start % 8, 0, "rows start on a bitmap byte");
        if start > end || end > self.len {
            return Err(malformed("rows past their array"));
        }
        let bits = start / 8..end.div_ceil(8);
        let validity = &self.buffers[0];
        let nulls = if validity.is_empty() {
            if self.null_count > 0 {
                return Err(malformed("nulls with no bitmap"));
            }
            None
        } else {
            Some(reader.bytes(within(validity, bits.clone())?)?)
        };
        let builder = ArrayDataBuilder::new(self.data_type.clone())
            .len(end - start)
            .null_bit_buffer(nulls);
        let builder = match &self.data_type {
            DataType::Boolean => builder.add_buffer(reader.bytes(within(&self.buffers[1], bits)?)?),
            DataType::Utf8 | DataType::Binary => {
                self.read_values(reader, builder, start, end, false)?
            }
            DataType::LargeUtf8 | DataType::LargeBinary => {
                self.read_values(reader, builder, start, end, true)?
            }
            DataType::List(_) => {
                let offsets = self.read_offsets(reader, start, end, false)?;
                // The child's rows start on a bitmap byte too; the offsets count from there.
                let child_start = offsets[0] as usize / 8 * 8;
                let child = self.children[0].read_rows(
                    reader,
                    child_start,
                    offsets[end - start] as usize,
                )?;
                builder
                    .add_buffer(offsets_buffer(&offsets, child_start as i64, false))
                    .add_child_data(child)
            }
            DataType::Struct(_) => self.children.iter().try_fold(builder, |builder, child| {
                Ok::<_, SliceError>(builder.add_child_data(child.read_rows(reader, start, end)?))
            })?,
            data_type => {
                let width = data_type
                    .primitive_width()
                    .ok_or_else(|| malformed("a type slices do not read"))?;
                builder.add_buffer(
                    reader.bytes(within(&self.buffers[1], start * width..end * width)?)?,
                )
            }
        };
        builder
            .build()
            .map_err(|error| malformed(&error.to_string()))
    }

    /// The offsets and data of a string or binary array's rows `[start, end)`.
    fn read_values(
        &self,
        reader: &mut BlockReader<'_>,
        builder: ArrayDataBuilder,
        start: usize,
        end: usize,
        large: bool,
    ) -> Result<ArrayDataBuilder, SliceError> {
        let offsets = self.read_offsets(reader, start, end, large)?;
        let data = offsets[0] as usize..offsets[end - start] as usize;
        let data = reader.bytes(within(&self.buffers[2], data)?)?;
        Ok(builder
            .add_buffer(offsets_buffer(&offsets, offsets[0], large))
            .add_buffer(data))
    }

    /// The offsets of rows `[start, end)`, `end - start + 1` of them, checked to cover a range.
    fn read_offsets(
        &self,
        reader: &mut BlockReader<'_>,
        start: usize,
        end: usize,
        large: bool,
    ) -> Result<Vec<i64>, SliceError> {
        let width = if large { 8 } else { 4 };
        let bytes = reader.bytes(within(&self.buffers[1], start * width..(end + 1) * width)?)?;
        let offsets: Vec<i64> = bytes
            .chunks_exact(width)
            .map(|offset| match large {
                true => i64::from_le_bytes(offset.try_into().expect("8 bytes")),
                false => i64::from(i32::from_le_bytes(offset.try_into().expect("4 bytes"))),
            })
            .collect();
        let (first, last) = (offsets[0], offsets[end - start]);
        if first < 0 || last < first {
            return Err(malformed("offsets that do not cover a range"));
        }
        Ok(offsets)
    }
}

/// Reads verified bytes of one group from its cached file.
pub(crate) struct BlockReader<'a> {
    file: &'a File,
    group_offset: u64,
    group_len: usize,
    hashes: &'a [u64],
    /// The block bytes this reader may read in all.
    room: usize,
    /// The block bytes it read.
    pub(crate) read: usize,
}

impl<'a> BlockReader<'a> {
    pub(crate) fn new(
        file: &'a File,
        group_offset: usize,
        group_len: usize,
        hashes: &'a [u64],
        room: usize,
    ) -> Self {
        Self {
            file,
            group_offset: group_offset as u64,
            group_len,
            hashes,
            room,
            read: 0,
        }
    }

    /// The group's bytes in `range`, read in whole blocks and each block checked.
    fn bytes(&mut self, range: Range<usize>) -> Result<Buffer, SliceError> {
        if range.is_empty() {
            // Empty, but aligned for any type, as a decoded empty buffer is.
            return Ok(Buffer::from(MutableBuffer::new(0)));
        }
        if range.end > self.group_len {
            return Err(malformed("a range past its group"));
        }
        let first = range.start / BLOCK_BYTES;
        let start = first * BLOCK_BYTES;
        let end = (range.end.div_ceil(BLOCK_BYTES) * BLOCK_BYTES).min(self.group_len);
        self.read += end - start;
        if self.read > self.room {
            return Err(SliceError::OverBudget);
        }
        let mut bytes = vec![0u8; end - start];
        self.file
            .read_exact_at(&mut bytes, self.group_offset + start as u64)
            .map_err(SliceError::Io)?;
        let expected = self
            .hashes
            .get(first..first + bytes.len().div_ceil(BLOCK_BYTES))
            .ok_or(SliceError::Mismatch)?;
        let checked = bytes
            .chunks(BLOCK_BYTES)
            .zip(expected)
            .all(|(block, expected)| block_hash(block) == *expected);
        if !checked {
            return Err(SliceError::Mismatch);
        }
        Ok(Buffer::from(&bytes[range.start - start..range.end - start]))
    }
}

/// Bytes `range` of `buffer`, as a range of the group.
fn within(buffer: &Range<usize>, range: Range<usize>) -> Result<Range<usize>, SliceError> {
    if range.end > buffer.len() {
        return Err(malformed("a range past its buffer"));
    }
    Ok(buffer.start + range.start..buffer.start + range.end)
}

/// The block bytes that hold `range`.
fn covering(range: &Range<usize>) -> usize {
    match range.is_empty() {
        true => 0,
        false => (range.end.div_ceil(BLOCK_BYTES) - range.start / BLOCK_BYTES) * BLOCK_BYTES,
    }
}

/// `offsets`, counted from `base`.
fn offsets_buffer(offsets: &[i64], base: i64, large: bool) -> Buffer {
    match large {
        true => Buffer::from_vec(
            offsets
                .iter()
                .map(|offset| offset - base)
                .collect::<Vec<i64>>(),
        ),
        false => Buffer::from_vec(
            offsets
                .iter()
                .map(|offset| (offset - base) as i32)
                .collect::<Vec<i32>>(),
        ),
    }
}

fn malformed(what: &str) -> SliceError {
    SliceError::Malformed(what.to_string())
}

/// The IPC message at `at` of `head`, and where its metadata ends.
fn message(head: &[u8], at: usize) -> Result<(arrow::ipc::Message<'_>, usize), String> {
    let prefix = head
        .get(at..at + PREFIX_BYTES)
        .ok_or("a group's head passes its first block")?;
    if prefix[..4] != CONTINUATION {
        return Err("a message without its marker".to_string());
    }
    let len = i32::from_le_bytes(prefix[4..].try_into().expect("4 bytes"));
    let start = at + PREFIX_BYTES;
    let end = start + to_usize(i64::from(len))?;
    let bytes = head
        .get(start..end)
        .ok_or("a group's head passes its first block")?;
    let message = root_as_message(bytes).map_err(|error| error.to_string())?;
    if message.version() != MetadataVersion::V5 {
        return Err("a group from another IPC version".to_string());
    }
    Ok((message, end))
}

/// Whether `field` or a field inside it is dictionary encoded.
fn has_dictionary(field: &arrow::ipc::Field<'_>) -> bool {
    field.dictionary().is_some()
        || field
            .children()
            .is_some_and(|children| children.iter().any(|child| has_dictionary(&child)))
}

fn to_usize(value: i64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("a negative length {value}"))
}

#[cfg(test)]
mod tests {
    use std::{fs::File, io::Write, sync::Arc};

    use arrow::{
        array::make_array,
        ipc::{
            MetadataVersion,
            writer::{IpcWriteOptions, StreamWriter},
        },
    };
    use arrow_array::{
        ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, Float32Array,
        Float64Array, Int8Array, Int32Array, Int64Array, LargeStringArray, RecordBatch,
        StringArray, StructArray, TimestampMicrosecondArray, UInt16Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema};

    use crate::supertable::manifest::summaries::{
        slices::{BLOCK_BYTES, BlockReader, GroupLayout, SliceError, block_hashes},
        value_table_fields, value_table_list,
    };

    /// Rows in the every-type batch.
    const ROWS: usize = 100;

    /// `batch` as a group's bytes: one batch in an IPC stream of `version`, as sections write it.
    fn group_bytes(batch: &RecordBatch, version: MetadataVersion) -> Vec<u8> {
        let options = IpcWriteOptions::try_new(8, false, version).expect("options");
        let mut out = Vec::new();
        let mut writer =
            StreamWriter::try_new_with_options(&mut out, &batch.schema(), options).expect("writer");
        writer.write(batch).expect("write");
        writer.finish().expect("finish");
        drop(writer);
        out
    }

    /// A file holding `bytes`.
    fn file_of(bytes: &[u8]) -> File {
        let mut file = tempfile::tempfile().expect("tempfile");
        file.write_all(bytes).expect("write");
        file
    }

    /// The layout of a group's `bytes`, from its first block.
    fn layout_of(bytes: &[u8]) -> Result<GroupLayout, String> {
        GroupLayout::parse(&bytes[..bytes.len().min(BLOCK_BYTES)], bytes.len())
    }

    /// `rows` rows of every type a statistics group holds, each with nulls.
    fn every_type_batch(rows: usize) -> RecordBatch {
        let null = |i: usize| i % 3 == 1;
        let ints = |i: usize| (!null(i)).then_some(i as i64 * 7 - 300);
        let texts: Vec<Option<String>> = (0..rows)
            .map(|i| (!null(i)).then(|| "x".repeat(i % 11)))
            .collect();
        let items: Vec<ArrayRef> = (0..rows)
            .map(|i| {
                let values: Vec<String> = (0..i % 4).map(|v| format!("v{i}-{v}")).collect();
                let counts: Vec<u64> = (0..i % 4).map(|v| v as u64 + 1).collect();
                Arc::new(StructArray::new(
                    value_table_fields(&DataType::Utf8),
                    vec![
                        Arc::new(StringArray::from(values)) as ArrayRef,
                        Arc::new(UInt64Array::from(counts)),
                    ],
                    None,
                )) as ArrayRef
            })
            .collect();
        let (table_field, tables) = value_table_list(
            &DataType::Utf8,
            &items,
            (0..rows).map(|i| i % 4).collect(),
            (0..rows).map(|i| i % 5 != 2).collect(),
        )
        .expect("value tables");
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "i8",
                Arc::new(Int8Array::from_iter(
                    (0..rows).map(|i| ints(i).map(|v| v as i8)),
                )),
            ),
            (
                "u16",
                Arc::new(UInt16Array::from_iter(
                    (0..rows).map(|i| ints(i).map(|v| v as u16)),
                )),
            ),
            (
                "i32",
                Arc::new(Int32Array::from_iter(
                    (0..rows).map(|i| ints(i).map(|v| v as i32)),
                )),
            ),
            ("i64", Arc::new(Int64Array::from_iter((0..rows).map(ints)))),
            (
                "u64",
                Arc::new(UInt64Array::from_iter(
                    (0..rows).map(|i| ints(i).map(|v| v as u64)),
                )),
            ),
            (
                "f32",
                Arc::new(Float32Array::from_iter(
                    (0..rows).map(|i| ints(i).map(|v| v as f32 / 3.0)),
                )),
            ),
            (
                "f64",
                Arc::new(Float64Array::from_iter(
                    (0..rows).map(|i| ints(i).map(|v| v as f64 / 3.0)),
                )),
            ),
            (
                "bool",
                Arc::new(BooleanArray::from_iter(
                    (0..rows).map(|i| (!null(i)).then_some(i % 5 < 2)),
                )),
            ),
            ("utf8", Arc::new(StringArray::from(texts.clone()))),
            ("large", Arc::new(LargeStringArray::from(texts.clone()))),
            (
                "binary",
                Arc::new(BinaryArray::from_iter(
                    texts.iter().map(|t| t.as_ref().map(|t| t.as_bytes())),
                )),
            ),
            (
                "decimal",
                Arc::new(
                    Decimal128Array::from_iter((0..rows).map(|i| ints(i).map(i128::from)))
                        .with_precision_and_scale(20, 3)
                        .expect("decimal"),
                ),
            ),
            (
                "date",
                Arc::new(Date32Array::from_iter(
                    (0..rows).map(|i| ints(i).map(|v| v as i32)),
                )),
            ),
            (
                "ts",
                Arc::new(
                    TimestampMicrosecondArray::from_iter((0..rows).map(ints)).with_timezone("UTC"),
                ),
            ),
            ("tables", tables),
        ];
        let fields: Vec<Field> = columns
            .iter()
            .map(|(name, array)| match *name {
                "tables" => Field::new(*name, table_field.data_type().clone(), true),
                _ => Field::new(*name, array.data_type().clone(), true),
            })
            .collect();
        RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns.into_iter().map(|(_, array)| array).collect(),
        )
        .expect("batch")
    }

    #[test]
    fn rows_read_by_blocks_equal_the_rows_decoded() {
        // A batch of every type a statistics group holds, with nulls, written as a group.
        //  - rows are read by blocks: one row, the edges, and ranges across bitmap bytes;
        //  - each read equals the same rows of the batch.
        // This test pins slice reads to the decode, array by array.
        let batch = every_type_batch(ROWS);
        let bytes = group_bytes(&batch, MetadataVersion::V5);
        let layout = layout_of(&bytes).expect("a layout slices read");
        let hashes = block_hashes(&bytes);
        let file = file_of(&bytes);
        let ranges = [
            (0, 1),
            (3, 4),
            (7, 9),
            (13, 57),
            (8, 16),
            (0, ROWS),
            (95, ROWS),
            (99, ROWS),
        ];
        for (start, end) in ranges {
            for (index, field) in batch.schema().fields().iter().enumerate() {
                let first = start / 8 * 8;
                let mut reader = BlockReader::new(&file, 0, bytes.len(), &hashes, usize::MAX);
                let read = layout.array(field.name()).expect("the array").read_rows(
                    &mut reader,
                    first,
                    end,
                );
                let error = format!("{:?}", read.as_ref().err());
                let read = read
                    .ok()
                    .map(|data| make_array(data).slice(start - first, end - start));
                let expected = batch.column(index).slice(start, end - start);
                assert_eq!(
                    read.as_ref(),
                    Some(&expected),
                    "{} rows {start}..{end}: {error}",
                    field.name()
                );
            }
        }
    }

    #[test]
    fn a_group_of_another_ipc_version_is_read_whole() {
        // The same batch written as a group in IPC version 5, which slices read, and version 4.
        let batch = every_type_batch(8);
        assert!(layout_of(&group_bytes(&batch, MetadataVersion::V5)).is_ok());
        assert!(layout_of(&group_bytes(&batch, MetadataVersion::V4)).is_err());
    }

    #[test]
    fn an_offset_out_of_order_is_refused_though_its_blocks_check() {
        // A text array written as a group, then one middle offset raised past the next, inside
        // the text, the block hashes taken over the changed bytes so every block checks.
        // This test pins the read to refuse what a decode refuses, past the first and last
        // offsets' checks.
        let texts: ArrayRef = Arc::new(StringArray::from(vec!["ab", "cd", "ef", "gh"]));
        let batch = RecordBatch::try_from_iter([("v", texts)]).expect("batch");
        let mut bytes = group_bytes(&batch, MetadataVersion::V5);
        let layout = layout_of(&bytes).expect("layout");
        let array = layout.array("v").expect("the array");
        let at = array.buffers[1].start + 2 * 4;
        bytes[at..at + 4].copy_from_slice(&7i32.to_le_bytes());
        let hashes = block_hashes(&bytes);
        let file = file_of(&bytes);
        let mut reader = BlockReader::new(&file, 0, bytes.len(), &hashes, usize::MAX);
        assert!(matches!(
            array.read_rows(&mut reader, 0, 4),
            Err(SliceError::Malformed(_))
        ));
    }
}
