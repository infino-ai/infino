// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! How a body footer and a typed file's footer splice into one scan footer,
//! whole and narrowed to some paths.

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::DataType;
use bytes::Bytes;
use parquet::{
    arrow::ArrowWriter,
    file::{
        metadata::{PageIndexPolicy, ParquetMetaDataReader},
        properties::WriterProperties,
    },
};

use super::*;
use crate::superfile::json_paths::encode_routes;

/// Rows in each of the files' two row groups.
const GROUP_ROWS: usize = 4;
/// Where the typed file starts in the superfile.
const BASE: u64 = 10_000;
/// The table id of the JSON column the typed paths belong to.
const FIELD_ID: u32 = 3;
/// The paths the typed file types, one column each.
const PATHS: [&str; 3] = [".a", ".b", ".c"];

/// The footer of a Parquet file written in two row groups of
/// [`GROUP_ROWS`], with `kv` added to its key-value metadata.
fn footer(schema: Arc<Schema>, arrays: Vec<ArrayRef>, kv: Option<KeyValue>) -> ParquetMetaData {
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(GROUP_ROWS))
        .build();
    let mut writer =
        ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(props)).expect("a writer");
    writer
        .write(&RecordBatch::try_new(schema, arrays).expect("a batch"))
        .expect("written");
    if let Some(kv) = kv {
        writer.append_key_value_metadata(kv);
    }
    let bytes = Bytes::from(writer.into_inner().expect("closed"));
    ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .parse_and_finish(&bytes)
        .expect("a footer")
}

/// A body of `seq` and `doc`, and a typed file of [`PATHS`] at [`BASE`].
fn files() -> (ParquetMetaData, TypedPaths) {
    let rows = 2 * GROUP_ROWS;
    let body = footer(
        Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("doc", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(0..rows as i64)),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| format!("{{\"a\":{i}}}")),
            )),
        ],
        None,
    );
    let routes: Vec<Route> = PATHS
        .iter()
        .map(|path| Route {
            field_id: FIELD_ID,
            path: (*path).to_string(),
            answers: [Answer::Column, Answer::Cast, Answer::Null, Answer::Parse],
        })
        .collect();
    let typed = footer(
        Arc::new(Schema::new(
            (0..PATHS.len())
                .map(|i| Field::new(format!("inf.p.{i}"), DataType::Int64, true))
                .collect::<Vec<_>>(),
        )),
        (0..PATHS.len())
            .map(|i| {
                Arc::new(Int64Array::from_iter(
                    (0..rows as i64).map(|r| (r % 2 == 0).then_some(r * 10 + i as i64)),
                )) as ArrayRef
            })
            .collect(),
        Some(KeyValue::new(
            ROUTES_KEY.to_string(),
            encode_routes(&routes),
        )),
    );
    (body, TypedPaths::new(typed, BASE).expect("routed"))
}

/// The paths a scan footer's typed fields hold, in field order.
fn typed_paths_of(footer: &ParquetMetaData) -> Vec<String> {
    let file = footer.file_metadata();
    parquet_to_arrow_schema(file.schema_descr(), file.key_value_metadata())
        .expect("a schema")
        .fields()
        .iter()
        .filter_map(|field| {
            route_of(field).map(|(id, path, _)| {
                assert_eq!(id, FIELD_ID);
                path.to_string()
            })
        })
        .collect()
}

#[test]
fn a_typed_file_names_the_columns_of_the_paths_asked_for() {
    let (_, typed) = files();
    let want = |paths: &[&str]| -> Vec<(u32, String)> {
        paths.iter().map(|p| (FIELD_ID, (*p).to_string())).collect()
    };
    assert_eq!(typed.columns_of(&want(&[".c", ".a"])), vec![0, 2]);
    assert_eq!(typed.columns_of(&want(&[".b"])), vec![1]);
    assert!(typed.columns_of(&want(&[".missing"])).is_empty());
    // The same path of another JSON column is not one of these.
    assert!(
        typed
            .columns_of(&[(FIELD_ID + 1, ".a".to_string())])
            .is_empty()
    );
}

#[test]
fn a_narrowed_splice_holds_the_body_and_only_the_paths_asked_for() {
    let (body, typed) = files();
    let whole = splice(&body, &typed).expect("spliced");
    assert_eq!(typed_paths_of(&whole), vec![".a", ".b", ".c"]);

    let narrowed = splice_columns(&body, &typed, &[2]).expect("spliced");
    assert_eq!(typed_paths_of(&narrowed), vec![".c"]);
    let schema = narrowed.file_metadata().schema_descr();
    assert_eq!(schema.num_columns(), 3);
    assert_eq!(schema.column(0).name(), "seq");
    assert_eq!(schema.column(1).name(), "doc");
    assert_eq!(schema.column(2).name(), "inf.p.2");
    assert_eq!(narrowed.num_row_groups(), 2);
    for (g, group) in narrowed.row_groups().iter().enumerate() {
        assert_eq!(group.num_columns(), 3);
        assert_eq!(group.num_rows(), GROUP_ROWS as i64);
        // The body's chunks stay where they are; the typed chunk is the
        // typed file's third, moved to where the typed file starts.
        for c in 0..2 {
            assert_eq!(group.column(c), body.row_group(g).column(c));
        }
        let from = typed.meta.row_group(g).column(2);
        let chunk = group.column(2);
        assert_eq!(
            chunk.data_page_offset(),
            from.data_page_offset() + BASE as i64
        );
        assert_eq!(chunk.compressed_size(), from.compressed_size());
        assert_eq!(chunk.statistics(), from.statistics());
    }
    // The page indexes narrow with the columns, the typed pages moved too.
    let offsets = narrowed.page_index().expect("page index");
    let typed_offsets = typed.meta.page_index().expect("typed page index");
    for g in 0..narrowed.num_row_groups() {
        assert!(offsets.offset_index(g, 2).is_some());
        assert!(offsets.offset_index(g, 3).is_none());
        let moved: Vec<i64> = offsets
            .offset_index(g, 2)
            .expect("offset index")
            .page_locations()
            .iter()
            .map(|p| p.offset)
            .collect();
        let from: Vec<i64> = typed_offsets
            .offset_index(g, 2)
            .expect("typed offset index")
            .page_locations()
            .iter()
            .map(|p| p.offset + BASE as i64)
            .collect();
        assert_eq!(moved, from);
        assert!(offsets.column_index(g, 2).is_some());
        assert!(offsets.column_index(g, 3).is_none());
    }
    assert_eq!(
        narrowed.file_metadata().column_orders().map(Vec::len),
        Some(3)
    );

    // No paths: the body alone, with no typed field.
    let bare = splice_columns(&body, &typed, &[]).expect("spliced");
    assert!(typed_paths_of(&bare).is_empty());
    assert_eq!(bare.file_metadata().schema_descr().num_columns(), 2);

    // A column the typed file does not have is refused.
    assert!(splice_columns(&body, &typed, &[PATHS.len()]).is_err());
}
