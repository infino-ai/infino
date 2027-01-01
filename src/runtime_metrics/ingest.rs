// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Classify ingested [`RecordBatch`] bytes into text/scalar vs vector columns.
//!
//! Used by the platform worker when attributing write meters for Stripe.
//! Vector columns are Arrow [`DataType::FixedSizeList`] (the engine's vector
//! column shape); every other column counts as text/scalar.

use std::mem;

use arrow_array::{
    Array, BinaryViewArray, FixedSizeListArray, GenericListArray, OffsetSizeTrait, RecordBatch,
    StringViewArray, StructArray,
};
use arrow_schema::DataType;

/// Split `batch`'s visible column footprint into `(text_bytes, vector_bytes)`.
///
/// Sizes use Arrow's slice-aware array-data memory size so sliced arrays are
/// not billed for unused backing capacity (falls back to full array memory
/// size if slice sizing fails). This attributes the ingested payload, not the
/// on-storage superfile footprint after encode.
pub fn classify_batch_bytes(batch: &RecordBatch) -> (u64, u64) {
    let mut text_bytes = 0u64;
    let mut vector_bytes = 0u64;
    for column in batch.columns() {
        let size = visible_array_bytes(column.as_ref());
        if matches!(column.data_type(), DataType::FixedSizeList(_, _)) {
            vector_bytes = vector_bytes.saturating_add(held_vector_bytes(column.as_ref(), size));
        } else {
            text_bytes = text_bytes.saturating_add(size);
        }
    }
    (text_bytes, vector_bytes)
}

/// The share of a vector column's `size` bytes its rows with a vector hold.
/// A null row carries a filler slot it is not billed for: it holds no
/// vector, and nothing is embedded, indexed or stored for one.
fn held_vector_bytes(column: &dyn Array, size: u64) -> u64 {
    let rows = column.len() as u64;
    if rows == 0 {
        return 0;
    }
    let held = rows - column.null_count() as u64;
    ((u128::from(size) * u128::from(held)) / u128::from(rows)) as u64
}

/// One array's *visible* footprint: slice-aware, so an array that is a
/// zero-copy window into a larger buffer is billed for the rows it
/// actually carries rather than for its parent's whole allocation.
///
/// This is the right measure wherever bytes are *priced*, and wherever a
/// figure scales with the rows something will read — the build-scratch
/// reserve included, since the blobs and serialized file a build allocates
/// are sized by the rows it decodes, not by the parent allocation those
/// rows are a window into.
///
/// It is the wrong measure for held memory (the auto-flush threshold),
/// where a slice really does pin its parent's whole allocation and cannot
/// free it. Note that capacity is not right there either: summed across
/// arrays that share one allocation it counts the same bytes once per
/// array, so neither figure is the resident total.
///
/// Two families need handling of their own, because Arrow's slice-aware
/// sizing is not uniformly slice-aware:
///
/// - **View types.** `get_slice_memory_size` walks only the buffers a
///   type's layout declares, and the view layout declares one 16-byte
///   view buffer with the payload buffers marked variadic — those are
///   never visited. A `Utf8View` column would price at 16 bytes a row
///   whatever it carries, roughly 13x under a `LargeUtf8` column of the
///   same strings. The capacity-based size is the closer answer, so these
///   use it. This matters here and not only in theory: the SQL provider
///   retypes non-FTS string columns to `Utf8View` for the scan.
/// - **Offset-addressed children.** `ArrayData::slice` recurses into
///   children only for `Struct`, so a sliced `List` bills its whole shared
///   values array — the over-count this function exists to avoid. Lists
///   size the child window their offsets actually name.
/// - **Structs and fixed-size lists.** Arrow's sizing recurses into their
///   children on its own, so a view child inside one would be sized by the
///   inline stride again. They size each child with this function instead;
///   both already window their children to their own rows.
/// - **Any other nested type holding a view** (`Map`, `Dictionary`,
///   `Union`, run-end or list-view encodings) uses the capacity-based
///   size: an over-count, but never the inline-stride under-count.
///
/// `Dictionary` keeps the over-count for a slice (every chunk counts the
/// whole dictionary) and is left alone deliberately: its values are
/// content-shared — arbitrary keys reference arbitrary value rows, so no
/// per-chunk window exists and amortizing needs a policy rather than a
/// measurement. `Map` also keeps the over-count today, but for the other
/// reason: its entries child is offset-addressed exactly like a list, so
/// the same window measurement would apply — it is simply not wired, and
/// no Map ingest path exists to feed it.
pub(crate) fn visible_array_bytes(column: &dyn Array) -> u64 {
    match column.data_type() {
        DataType::Utf8View | DataType::BinaryView => view_visible_bytes(column),
        DataType::List(_) => list_window_bytes::<i32>(column),
        DataType::LargeList(_) => list_window_bytes::<i64>(column),
        DataType::Struct(_) => struct_visible_bytes(column),
        DataType::FixedSizeList(_, _) => fixed_size_list_visible_bytes(column),
        nested if holds_view(nested) => column.get_array_memory_size() as u64,
        _ => flat_visible_bytes(column),
    }
}

/// Whether `data_type` is a view type or has one anywhere among its
/// children.
fn holds_view(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::ListView(child)
        | DataType::LargeListView(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _) => holds_view(child.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| holds_view(f.data_type())),
        DataType::Union(fields, _) => fields.iter().any(|(_, f)| holds_view(f.data_type())),
        DataType::Dictionary(_, values) => holds_view(values),
        DataType::RunEndEncoded(_, values) => holds_view(values.data_type()),
        _ => false,
    }
}

/// A view column's visible footprint: the fixed 16-byte view per row plus
/// the payload of every value too long to live inline in it.
///
/// Neither of Arrow's two sizing calls works here. `get_slice_memory_size`
/// visits only the declared view buffer and reports 16 bytes a row however
/// much text the column carries; `get_array_memory_size` counts the
/// variadic buffers' whole *capacity*, and their allocator over-allocates
/// in large blocks — a four-row column of long strings measured 16,560
/// bytes against 196 for the same strings as `LargeUtf8`. Walking the
/// values is O(rows), which is affordable on a path that is about to
/// encode the batch anyway, and it is right for a slice as well as a whole
/// array.
fn view_visible_bytes(column: &dyn Array) -> u64 {
    /// Bytes each view occupies in the fixed-width buffer.
    const VIEW_STRIDE: usize = 16;
    /// Payload up to this length is stored inside the view itself.
    const INLINE_CAPACITY: usize = 12;

    let out_of_line = |lengths: &mut dyn Iterator<Item = usize>| -> u64 {
        lengths
            .filter(|len| *len > INLINE_CAPACITY)
            .map(|len| len as u64)
            .sum()
    };
    let payload = if let Some(view) = column.as_any().downcast_ref::<StringViewArray>() {
        out_of_line(&mut view.iter().flatten().map(str::len))
    } else if let Some(view) = column.as_any().downcast_ref::<BinaryViewArray>() {
        out_of_line(&mut view.iter().flatten().map(<[u8]>::len))
    } else {
        // Not a shape we can walk; the declared-buffer size is at least a
        // floor rather than a guess.
        return flat_visible_bytes(column);
    };
    ((column.len() * VIEW_STRIDE) as u64)
        .saturating_add(payload)
        .saturating_add(null_bitmap_visible_bytes(column))
}

/// Visible bytes of a column's null bitmap: one bit per visible row,
/// rounded up — never the backing buffer's length, which a slice shares
/// with its parent the same way it shares value buffers.
fn null_bitmap_visible_bytes(column: &dyn Array) -> u64 {
    if column.nulls().is_some() {
        column.len().div_ceil(8) as u64
    } else {
        0
    }
}

/// A struct column's null bitmap plus each child's visible footprint. A
/// struct has no value buffers of its own, and its children are already
/// windowed to the struct's rows.
fn struct_visible_bytes(column: &dyn Array) -> u64 {
    let Some(parent) = column.as_any().downcast_ref::<StructArray>() else {
        return flat_visible_bytes(column);
    };
    parent
        .columns()
        .iter()
        .map(|child| visible_array_bytes(child.as_ref()))
        .fold(null_bitmap_visible_bytes(column), u64::saturating_add)
}

/// A fixed-size list column's null bitmap plus its values' visible
/// footprint. The values are already windowed to the list's rows.
fn fixed_size_list_visible_bytes(column: &dyn Array) -> u64 {
    let Some(list) = column.as_any().downcast_ref::<FixedSizeListArray>() else {
        return flat_visible_bytes(column);
    };
    visible_array_bytes(list.values().as_ref()).saturating_add(null_bitmap_visible_bytes(column))
}

/// Slice-aware size for a type whose own layout describes it fully. A
/// string or binary column's offset past its last row is left out: Arrow's
/// sizing counts it from its release 59 on and not before, and a billed size
/// must not move with the Arrow release the engine is built on.
fn flat_visible_bytes(column: &dyn Array) -> u64 {
    match column.to_data().get_slice_memory_size() {
        Ok(size) => (size as u64).saturating_sub(trailing_offset_bytes(column.data_type())),
        Err(_) => column.get_array_memory_size() as u64,
    }
}

/// The width of the offset Arrow's sizing counts past a string or binary
/// column's last row; nothing for any other type.
fn trailing_offset_bytes(data_type: &DataType) -> u64 {
    match data_type {
        DataType::Utf8 | DataType::Binary => mem::size_of::<i32>() as u64,
        DataType::LargeUtf8 | DataType::LargeBinary => mem::size_of::<i64>() as u64,
        _ => 0,
    }
}

/// The first and last of a window's offsets: the range of child values, or
/// string bytes, its rows address.
pub(crate) fn offset_window<O: OffsetSizeTrait>(offsets: &[O]) -> (usize, usize) {
    match (offsets.first(), offsets.last()) {
        (Some(first), Some(last)) => (first.as_usize(), last.as_usize()),
        _ => (0, 0),
    }
}

/// A list column's own buffers plus only the slice of its values array
/// that this window addresses.
fn list_window_bytes<O: OffsetSizeTrait>(column: &dyn Array) -> u64 {
    let Some(list) = column.as_any().downcast_ref::<GenericListArray<O>>() else {
        return flat_visible_bytes(column);
    };
    let offsets = list.value_offsets();
    // An empty window addresses no child rows; its own offset buffer still
    // costs something, which `own` below covers.
    let (start, end) = offset_window(offsets);
    let own = mem::size_of_val(offsets) as u64 + null_bitmap_visible_bytes(column);
    let child = if end > start {
        visible_array_bytes(list.values().slice(start, end - start).as_ref())
    } else {
        0
    };
    own.saturating_add(child)
}

#[cfg(test)]
mod tests {
    use std::{ops::Range, sync::Arc};

    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, LargeStringArray, ListArray,
        RecordBatch, StringViewArray, StructArray,
        builder::{ListBuilder, StringBuilder},
    };
    use arrow_schema::{DataType, Field, Schema};

    use super::{classify_batch_bytes, visible_array_bytes};

    /// A string column is billed its rows' offsets and bytes, and an empty
    /// one nothing: the figures the engine billed before Arrow's sizing
    /// began counting the offset past the last row.
    #[test]
    fn a_string_column_is_billed_its_rows_offsets_and_bytes() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::LargeUtf8,
            false,
        )]));
        let empty = RecordBatch::new_empty(Arc::clone(&schema));
        assert_eq!(classify_batch_bytes(&empty), (0, 0));
        let two = RecordBatch::try_new(
            schema,
            vec![Arc::new(LargeStringArray::from(vec!["ab", "cde"])) as ArrayRef],
        )
        .expect("batch");
        // Two 8-byte offsets and five bytes of text.
        assert_eq!(classify_batch_bytes(&two), (2 * 8 + 5, 0));
    }

    /// Rows in the nested slice tests' full arrays.
    const LIST_ROWS: usize = 64;
    /// First row of the nested slice tests' window.
    const WINDOW_START: usize = 20;
    /// Rows in the nested slice tests' window.
    const WINDOW_ROWS: usize = 5;
    /// Strings in each list row of the nested slice tests.
    const ITEMS_PER_ROW: usize = 3;

    /// Strings long enough to live outside a view's inline 12-byte prefix,
    /// which is the only case where the view layout hides its payload.
    const OUT_OF_LINE: [&str; 4] = [
        "a string comfortably past the inline prefix",
        "another string comfortably past the prefix",
        "a third string that will not fit inline",
        "a fourth string that will not fit inline",
    ];
    /// Widest gap tolerated between the two encodings of the same strings.
    const VIEW_VS_LARGE_UTF8_TOLERANCE: u64 = 4;

    #[test]
    fn a_view_column_is_not_billed_at_its_inline_stride() {
        // Arrow's slice-aware sizing visits only the buffers a layout
        // declares, and the view layout declares one 16-byte view buffer
        // with the payload buffers variadic — so a view column priced that
        // way reports 16 bytes a row however much text it carries. The SQL
        // provider retypes non-FTS string columns to Utf8View, so this is
        // a shape the engine really sees.
        let view = StringViewArray::from(OUT_OF_LINE.to_vec());
        let large = LargeStringArray::from(OUT_OF_LINE.to_vec());
        let view_bytes = visible_array_bytes(&view);
        let large_bytes = visible_array_bytes(&large);
        let payload: u64 = OUT_OF_LINE.iter().map(|s| s.len() as u64).sum();
        assert!(
            view_bytes > payload,
            "the same strings must cost at least their payload: {view_bytes} vs {payload}"
        );
        assert!(
            view_bytes * VIEW_VS_LARGE_UTF8_TOLERANCE > large_bytes
                && large_bytes * VIEW_VS_LARGE_UTF8_TOLERANCE > view_bytes,
            "two encodings of the same strings must price within a small \
             factor: view={view_bytes} large_utf8={large_bytes}"
        );
    }

    #[test]
    fn a_sliced_list_bills_only_the_child_window_it_addresses() {
        // `ArrayData::slice` recurses into children only for structs, so a
        // sliced list would otherwise carry its whole shared values array
        // — the exact over-count this sizing exists to avoid, on the
        // nested column shape the engine ingests.
        let mut builder = ListBuilder::new(StringBuilder::new());
        for row in 0..64 {
            for item in 0..8 {
                builder
                    .values()
                    .append_value(format!("row {row} item {item}"));
            }
            builder.append(true);
        }
        let full = builder.finish();
        let window = full.slice(0, 2);
        let window = window
            .as_any()
            .downcast_ref::<ListArray>()
            .expect("still a list");
        let full_bytes = visible_array_bytes(&full);
        let window_bytes = visible_array_bytes(window);
        assert!(
            window_bytes * 4 < full_bytes,
            "two rows of sixty-four must cost a fraction of the whole: \
             window={window_bytes} full={full_bytes}"
        );
    }

    #[test]
    fn a_slice_taken_from_the_middle_is_billed_like_a_standalone_batch() {
        // Chunked ingest slices at 0, then at len, then at 2*len — every
        // chunk after the first carries a non-zero `ArrayData.offset`. A
        // sizing that honoured length but ignored offset would pass an
        // offset-zero test and still over-bill every later chunk.
        const OFFSET: usize = 200;
        const ROWS: usize = 10;
        let titles: Vec<String> = (0..1_000)
            .map(|i| format!("row {i} with some text"))
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        let middle = LargeStringArray::from(refs.clone()).slice(OFFSET, ROWS);
        let standalone = LargeStringArray::from(refs[OFFSET..OFFSET + ROWS].to_vec());
        assert_eq!(
            visible_array_bytes(&middle),
            visible_array_bytes(&standalone),
            "a mid-array window must price like the same rows standing alone"
        );
    }

    #[test]
    fn a_sliced_list_of_view_structs_counts_only_its_window() {
        // The window has to carry through two levels: the list's offsets
        // name a range of struct rows, and the struct's view child must be
        // walked over that range only.
        let full = list_of_view_structs(0..LIST_ROWS);
        let window = full.slice(WINDOW_START, WINDOW_ROWS);
        let standalone = list_of_view_structs(WINDOW_START..WINDOW_START + WINDOW_ROWS);
        assert_eq!(
            visible_array_bytes(&window),
            visible_array_bytes(&standalone),
            "a sliced List<Struct<Utf8View>> must count like the same rows standing alone"
        );
    }

    #[test]
    fn a_sliced_struct_of_lists_counts_only_its_window() {
        // A struct's slice reaches its list child, but the list's values
        // stay shared with the parent; Arrow's slice size counts all of them.
        let full = struct_of_lists(0..LIST_ROWS);
        let window = full.slice(WINDOW_START, WINDOW_ROWS);
        let standalone = struct_of_lists(WINDOW_START..WINDOW_START + WINDOW_ROWS);
        let window_bytes = visible_array_bytes(&window);
        assert_eq!(
            window_bytes,
            visible_array_bytes(&standalone),
            "a sliced Struct<List<Utf8>> must count like the same rows standing alone"
        );
        let arrow_slice_bytes = window
            .to_data()
            .get_slice_memory_size()
            .expect("slice size") as u64;
        assert!(
            window_bytes < arrow_slice_bytes,
            "the window must not count the list's whole values: \
             {window_bytes} vs Arrow's {arrow_slice_bytes}"
        );
    }

    #[test]
    fn a_struct_of_view_strings_bills_its_payload() {
        // The struct arm also prices ingest: a view child inside a struct
        // must bill its out-of-line payload, like a top-level view column.
        let strings = StringViewArray::from(OUT_OF_LINE.to_vec());
        let column = StructArray::from(vec![(
            Arc::new(Field::new("body", DataType::Utf8View, false)),
            Arc::new(strings) as ArrayRef,
        )]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "doc",
            column.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(column)]).expect("batch");
        let (text, vector) = classify_batch_bytes(&batch);
        let payload: u64 = OUT_OF_LINE.iter().map(|s| s.len() as u64).sum();
        assert!(
            text > payload,
            "a struct of view strings must bill its payload: {text} vs {payload}"
        );
        assert_eq!(vector, 0, "a struct is not a vector column");
    }

    /// A `List<Struct<Utf8View>>` with three out-of-line strings per row,
    /// one row for each value of `rows`.
    fn list_of_view_structs(rows: Range<usize>) -> ListArray {
        let field = Arc::new(Field::new("body", DataType::Utf8View, false));
        let strings: Vec<String> = rows
            .clone()
            .flat_map(|row| (0..ITEMS_PER_ROW).map(move |item| long_text(row, item)))
            .collect();
        let structs = StructArray::from(vec![(
            Arc::clone(&field),
            Arc::new(StringViewArray::from_iter_values(strings)) as ArrayRef,
        )]);
        let offsets = OffsetBuffer::from_lengths(rows.map(|_| ITEMS_PER_ROW));
        ListArray::new(
            Arc::new(Field::new("item", structs.data_type().clone(), false)),
            offsets,
            Arc::new(structs),
            None,
        )
    }

    /// A `Struct<List<Utf8>>` with three strings per list, one row for each
    /// value of `rows`.
    fn struct_of_lists(rows: Range<usize>) -> StructArray {
        let mut builder = ListBuilder::new(StringBuilder::new());
        for row in rows {
            for item in 0..ITEMS_PER_ROW {
                builder.values().append_value(long_text(row, item));
            }
            builder.append(true);
        }
        let lists = builder.finish();
        StructArray::from(vec![(
            Arc::new(Field::new("tags", lists.data_type().clone(), false)),
            Arc::new(lists) as ArrayRef,
        )])
    }

    /// A string long enough to live outside a view's inline prefix, unique
    /// to its row and item.
    fn long_text(row: usize, item: usize) -> String {
        format!("row {row:06} item {item} padded past the inline view prefix")
    }

    #[test]
    fn splits_text_and_vector_columns() {
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("body", DataType::LargeUtf8, false),
            Field::new("emb", DataType::FixedSizeList(Arc::clone(&item), 2), false),
        ]));
        let body = LargeStringArray::from(vec!["hello", "world"]);
        let flat = Float32Array::from(vec![1.0_f32, 2.0, 3.0, 4.0]);
        let emb = FixedSizeListArray::new(item, 2, Arc::new(flat), None);
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(body), Arc::new(emb)]).expect("batch");
        let (text, vector) = classify_batch_bytes(&batch);
        assert!(text > 0, "text columns must contribute bytes");
        assert!(vector > 0, "vector columns must contribute bytes");
    }

    /// A row without a vector is billed no vector bytes: half the rows null
    /// bills half the bytes, and every row null bills none.
    #[test]
    fn rows_without_a_vector_bill_no_vector_bytes() {
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(Arc::clone(&item), 2),
            true,
        )]));
        let emb = |nulls: Option<NullBuffer>| {
            let flat = Float32Array::from(vec![1.0_f32, 2.0, 3.0, 4.0]);
            let emb = FixedSizeListArray::new(Arc::clone(&item), 2, Arc::new(flat), nulls);
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(emb)]).expect("batch")
        };
        let (_, all) = classify_batch_bytes(&emb(Some(NullBuffer::from(vec![true, true]))));
        let (_, half) = classify_batch_bytes(&emb(Some(NullBuffer::from(vec![true, false]))));
        let (_, none) = classify_batch_bytes(&emb(Some(NullBuffer::from(vec![false, false]))));
        assert!(all > 0);
        assert_eq!(half, all / 2, "one of two rows holds a vector");
        assert_eq!(none, 0, "no row holds a vector");
    }

    #[test]
    fn sliced_column_does_not_bill_full_backing_capacity() {
        let full = LargeStringArray::from(vec!["aaaa", "bbbb", "cccc", "dddd"]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let full_batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(full.clone())]).expect("full");
        let sliced_batch =
            RecordBatch::try_new(schema, vec![Arc::new(full.slice(1, 1))]).expect("sliced");
        let (full_text, _) = classify_batch_bytes(&full_batch);
        let (sliced_text, _) = classify_batch_bytes(&sliced_batch);
        assert!(
            sliced_text < full_text,
            "slice should bill less than full array ({sliced_text} vs {full_text})"
        );
    }
}
