// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A superfile's typed JSON paths, as the SQL scan reads them.
//!
//! The paths region ends in a Parquet file of its own whose row groups have
//! the body's row boundaries ([`super::json_paths`]). A scan reads its typed
//! columns as if they were the body's: [`splice`] appends the typed file's
//! column chunks to each of the body footer's row groups, every offset
//! moved to where the typed file starts in the superfile, and adds the
//! typed columns to the footer's `ARROW:schema`. Each typed field there
//! carries its route in its metadata ([`FIELD_ID_KEY`], [`PATH_KEY`],
//! [`ANSWERS_KEY`]): the JSON column and path it holds, and how the file
//! answers each JSON function on that path. The scan's expression adapter
//! reads the routes off the file's schema and replaces a function call with
//! the column wherever the file answers it from one.

use std::{collections::HashMap, sync::Arc};

use arrow_schema::{Field, FieldRef, Schema};
use datafusion::scalar::ScalarValue;
use parquet::{
    arrow::{encode_arrow_schema, parquet_to_arrow_schema},
    errors::{ParquetError, Result as ParquetResult},
    file::{
        metadata::{
            FileMetaData, KeyValue, ParquetMetaData, ParquetMetaDataBuilder, RowGroupMetaData,
        },
        page_index::offset_index::{OffsetIndexMetaData, PageLocation},
        statistics::Statistics,
    },
    schema::types::{SchemaDescriptor, Type},
};

use super::json_paths::{Answer, ROUTES_KEY, Route, decode_routes};

/// A typed field's metadata key for the table id of the JSON column whose
/// path it holds.
pub(crate) const FIELD_ID_KEY: &str = "inf.json.field_id";
/// A typed field's metadata key for the encoded path it holds.
pub(crate) const PATH_KEY: &str = "inf.json.path";
/// A typed field's metadata key for how the file answers `json_get_int`,
/// `json_get_float`, `json_get_bool` and `json_get_str` on its path, one
/// digit each ([`Answer`]), in that order.
pub(crate) const ANSWERS_KEY: &str = "inf.json.answers";

/// The `ARROW:schema` key of a Parquet footer.
const ARROW_SCHEMA_KEY: &str = "ARROW:schema";

/// The typed Parquet file of one superfile's paths region, read for
/// splicing into the superfile's scan footer.
#[derive(Debug)]
pub(crate) struct TypedPaths {
    /// Its footer, page indexes included, its offsets from its own start.
    meta: ParquetMetaData,
    /// Where it starts in the superfile.
    base: u64,
    /// Its columns as the scan footer's schema lists them, each carrying its
    /// route.
    fields: Vec<FieldRef>,
}

impl TypedPaths {
    /// The typed file whose footer is `meta`, starting at `base` in the
    /// superfile. Refused when its footer lacks the routes or they do not
    /// match its columns.
    pub(crate) fn new(meta: ParquetMetaData, base: u64) -> ParquetResult<Self> {
        let file = meta.file_metadata();
        let routes = file
            .key_value_metadata()
            .and_then(|kv| kv.iter().find(|e| e.key == ROUTES_KEY))
            .and_then(|e| e.value.as_deref())
            .and_then(decode_routes)
            .ok_or_else(|| ParquetError::General("typed paths: no routes".into()))?;
        let arrow = parquet_to_arrow_schema(file.schema_descr(), file.key_value_metadata())?;
        if routes.len() != arrow.fields().len()
            || arrow.fields().len() != file.schema_descr().num_columns()
        {
            return Err(ParquetError::General(
                "typed paths: routes do not match the columns".into(),
            ));
        }
        let fields = arrow
            .fields()
            .iter()
            .zip(routes)
            .map(|(field, route)| Arc::new(routed(field, &route)))
            .collect();
        Ok(Self { meta, base, fields })
    }

    /// Whether it holds `path` of the JSON column with table id
    /// `field_id`.
    pub(crate) fn routes(&self, field_id: u32, path: &str) -> bool {
        self.fields
            .iter()
            .any(|field| route_of(field).is_some_and(|(id, p, _)| id == field_id && p == path))
    }

    /// Its footer's in-memory size, for the cache that holds it.
    pub(crate) fn memory_size(&self) -> usize {
        self.meta.memory_size()
    }

    /// The indexes, ascending, of its columns that hold one of `paths`
    /// (`(table id of the JSON column, path)`), for [`splice_columns`].
    pub(crate) fn columns_of(&self, paths: &[(u32, String)]) -> Vec<usize> {
        self.fields
            .iter()
            .enumerate()
            .filter(|(_, field)| {
                route_of(field).is_some_and(|(id, path, _)| {
                    paths
                        .iter()
                        .any(|(want, wanted)| *want == id && wanted == path)
                })
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// What JSON function `function` (an index into `json_get_int`,
    /// `json_get_float`, `json_get_bool`, `json_get_str`) reads at `path` of
    /// the JSON column with table id `field_id` over every row of the file,
    /// from the column chunks' statistics alone: `None` when the file parses
    /// the path for it, does not type the path, or a row group's statistics
    /// do not say exactly (see [`PathStats`]).
    pub(crate) fn stats(&self, field_id: u32, path: &str, function: usize) -> Option<PathStats> {
        let index = self.fields.iter().position(|field| {
            route_of(field).is_some_and(|(id, p, _)| id == field_id && p == path)
        })?;
        let (_, _, answers) = route_of(&self.fields[index])?;
        let rows = u64::try_from(self.meta.file_metadata().num_rows()).ok()?;
        match answers.get(function)? {
            Answer::Null => return Some(PathStats::default()),
            Answer::Column => {}
            // Every row's float reading is its integer's: the bounds are the
            // integers' bounds, as floats.
            Answer::Cast if function == FLOAT_FUNCTION => {}
            Answer::Cast | Answer::Parse => return None,
        }
        let cast = answers[function] == Answer::Cast;
        let mut out = PathStats::default();
        for group in self.meta.row_groups() {
            let chunk = group.column(index);
            let stats = chunk.statistics()?;
            let nulls = stats.null_count_opt()?;
            let values = u64::try_from(group.num_rows()).ok()?.checked_sub(nulls)?;
            out.values += values;
            if values == 0 {
                continue;
            }
            if !stats.min_is_exact() || !stats.max_is_exact() {
                return None;
            }
            let (lo, hi) = match stats {
                Statistics::Int64(s) if cast => (
                    ScalarValue::Float64(Some(*s.min_opt()? as f64)),
                    ScalarValue::Float64(Some(*s.max_opt()? as f64)),
                ),
                Statistics::Int64(s) if function == INT_FUNCTION => (
                    ScalarValue::Int64(Some(*s.min_opt()?)),
                    ScalarValue::Int64(Some(*s.max_opt()?)),
                ),
                Statistics::Double(s) if function == FLOAT_FUNCTION && !cast => {
                    let (lo, hi) = (*s.min_opt()?, *s.max_opt()?);
                    // A zero's sign is not one the bounds keep.
                    if lo == 0.0 || hi == 0.0 || lo.is_nan() || hi.is_nan() {
                        return None;
                    }
                    // Parquet leaves NaN out of the bounds.
                    out.nan_unknown = true;
                    (
                        ScalarValue::Float64(Some(lo)),
                        ScalarValue::Float64(Some(hi)),
                    )
                }
                Statistics::Boolean(s) if function == BOOL_FUNCTION => (
                    ScalarValue::Boolean(Some(*s.min_opt()?)),
                    ScalarValue::Boolean(Some(*s.max_opt()?)),
                ),
                _ => return None,
            };
            out.min = Some(match out.min.take() {
                Some(min) if min.partial_cmp(&lo)?.is_le() => min,
                _ => lo,
            });
            out.max = Some(match out.max.take() {
                Some(max) if max.partial_cmp(&hi)?.is_ge() => max,
                _ => hi,
            });
        }
        (out.values <= rows).then_some(out)
    }
}

/// `json_get_int`'s place among the functions a route answers.
pub(crate) const INT_FUNCTION: usize = 0;
/// `json_get_float`'s.
pub(crate) const FLOAT_FUNCTION: usize = 1;
/// `json_get_bool`'s.
pub(crate) const BOOL_FUNCTION: usize = 2;

/// What one JSON function reads at one path over every row of a superfile:
/// how many rows it reads a value in, and the least and greatest value, as
/// the function returns them. `MIN`, `MAX` and `COUNT` of the function over
/// the file's rows, before any is deleted.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PathStats {
    /// Rows the function reads a value in.
    pub(crate) values: u64,
    /// The least value; `None` when there is none.
    pub(crate) min: Option<ScalarValue>,
    /// The greatest value; `None` when there is none.
    pub(crate) max: Option<ScalarValue>,
    /// Whether a NaN may be among the values: Parquet's bounds leave it out,
    /// so `max` is then not `MAX`, which returns NaN past every number.
    pub(crate) nan_unknown: bool,
}

/// `field` with `route` in its metadata.
fn routed(field: &Field, route: &Route) -> Field {
    let answers: String = route
        .answers
        .iter()
        .map(|a| char::from(b'0' + *a as u8))
        .collect();
    field.clone().with_metadata(HashMap::from([
        (FIELD_ID_KEY.to_string(), route.field_id.to_string()),
        (PATH_KEY.to_string(), route.path.clone()),
        (ANSWERS_KEY.to_string(), answers),
    ]))
}

/// The route a typed field of a scan footer's schema carries: the JSON
/// column's table id, the path, and the answers. `None` for any other field.
pub(crate) fn route_of(field: &Field) -> Option<(u32, &str, [Answer; 4])> {
    let meta = field.metadata();
    let field_id = meta.get(FIELD_ID_KEY)?.parse().ok()?;
    let path = meta.get(PATH_KEY)?;
    let mut tags = meta
        .get(ANSWERS_KEY)?
        .bytes()
        .map(|b| Answer::from_tag(b.checked_sub(b'0')?));
    let mut next = || tags.next().flatten();
    Some((
        field_id,
        path.as_str(),
        [next()?, next()?, next()?, next()?],
    ))
}

/// `body`, a superfile's footer, with `typed`'s columns appended to each of
/// its row groups and its `ARROW:schema`. The typed file's row groups must
/// hold the body's rows, group by group; any other shape is refused, and the
/// scan then reads the body's footer alone.
pub(crate) fn splice(body: &ParquetMetaData, typed: &TypedPaths) -> ParquetResult<ParquetMetaData> {
    let all: Vec<usize> = (0..typed.fields.len()).collect();
    splice_columns(body, typed, &all)
}

/// [`splice`] with only the typed columns at `picked` (ascending indexes
/// into the typed file's columns, [`TypedPaths::columns_of`]). A scan that
/// reads a few paths gets a footer the size of the body's and those paths,
/// so the Parquet reader's per-file schema conversion, which walks every
/// column of the footer it is handed, stays small however many paths the
/// file types.
pub(crate) fn splice_columns(
    body: &ParquetMetaData,
    typed: &TypedPaths,
    picked: &[usize],
) -> ParquetResult<ParquetMetaData> {
    let refuse = |why: &str| Err(ParquetError::General(format!("typed paths: {why}")));
    let extra = &typed.meta;
    if picked.iter().any(|&i| i >= typed.fields.len()) {
        return refuse("a column past the typed file's");
    }
    if body.num_row_groups() != extra.num_row_groups() {
        return refuse("row groups differ from the body's");
    }
    if body
        .row_groups()
        .iter()
        .zip(extra.row_groups())
        .any(|(b, t)| b.num_rows() != t.num_rows())
    {
        return refuse("row group rows differ from the body's");
    }
    let shift = i64::try_from(typed.base)
        .map_err(|_| ParquetError::General("typed paths: offset past i64".into()))?;
    let moved = |o: Option<i64>| o.map(|v| v + shift);

    let body_file = body.file_metadata();
    let mut leaves: Vec<Arc<Type>> = body_file.schema().get_fields().to_vec();
    let typed_leaves = extra.file_metadata().schema().get_fields();
    leaves.extend(picked.iter().map(|&i| Arc::clone(&typed_leaves[i])));
    let root = Type::group_type_builder(body_file.schema().name())
        .with_fields(leaves)
        .build()?;
    let schema = Arc::new(SchemaDescriptor::new(Arc::new(root)));

    let mut row_groups = Vec::with_capacity(body.num_row_groups());
    for (b, t) in body.row_groups().iter().zip(extra.row_groups()) {
        let mut columns = b.columns().to_vec();
        for c in picked.iter().map(|&i| t.column(i)) {
            columns.push(
                c.clone()
                    .into_builder()
                    .set_data_page_offset(c.data_page_offset() + shift)
                    .set_dictionary_page_offset(moved(c.dictionary_page_offset()))
                    .set_index_page_offset(moved(c.index_page_offset()))
                    .set_offset_index_offset(moved(c.offset_index_offset()))
                    .set_column_index_offset(moved(c.column_index_offset()))
                    .set_bloom_filter_offset(moved(c.bloom_filter_offset()))
                    .build()?,
            );
        }
        let mut group = RowGroupMetaData::builder(Arc::clone(&schema))
            .set_num_rows(b.num_rows())
            .set_total_byte_size(b.total_byte_size())
            .set_column_metadata(columns);
        if let Some(offset) = b.file_offset() {
            group = group.set_file_offset(offset);
        }
        if let Some(ordinal) = b.ordinal() {
            group = group.set_ordinal(ordinal);
        }
        if let Some(sorting) = b.sorting_columns() {
            group = group.set_sorting_columns(Some(sorting.clone()));
        }
        row_groups.push(group.build()?);
    }

    // Page indexes: kept where both files have them, the typed file's page
    // locations moved like its chunks.
    let offset_index = match (body.offset_index(), extra.offset_index()) {
        (Some(b), Some(t)) => Some(
            b.iter()
                .zip(t)
                .map(|(b, t)| {
                    let mut group = b.clone();
                    group.extend(picked.iter().map(|&i| &t[i]).map(|o| {
                        OffsetIndexMetaData {
                            page_locations: o
                                .page_locations()
                                .iter()
                                .map(|p| PageLocation {
                                    offset: p.offset + shift,
                                    compressed_page_size: p.compressed_page_size,
                                    first_row_index: p.first_row_index,
                                })
                                .collect(),
                            unencoded_byte_array_data_bytes: o
                                .unencoded_byte_array_data_bytes()
                                .cloned(),
                        }
                    }));
                    group
                })
                .collect(),
        ),
        (None, _) => None,
        (Some(_), None) => return refuse("no offset index"),
    };
    let column_index = match (body.column_index(), extra.column_index()) {
        (Some(b), Some(t)) => Some(
            b.iter()
                .zip(t)
                .map(|(b, t)| {
                    b.iter()
                        .chain(picked.iter().map(|&i| &t[i]))
                        .cloned()
                        .collect()
                })
                .collect(),
        ),
        (None, _) => None,
        (Some(_), None) => return refuse("no column index"),
    };

    // The schema the scan reads the file by: the body's, then the typed
    // fields with their routes.
    let body_arrow =
        parquet_to_arrow_schema(body_file.schema_descr(), body_file.key_value_metadata())?;
    let mut fields: Vec<FieldRef> = body_arrow.fields().iter().cloned().collect();
    fields.extend(picked.iter().map(|&i| Arc::clone(&typed.fields[i])));
    let arrow = Schema::new_with_metadata(fields, body_arrow.metadata().clone());
    let mut kv: Vec<KeyValue> = body_file
        .key_value_metadata()
        .map(|kv| {
            kv.iter()
                .filter(|e| e.key != ARROW_SCHEMA_KEY)
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    kv.push(KeyValue::new(
        ARROW_SCHEMA_KEY.to_string(),
        encode_arrow_schema(&arrow),
    ));
    let column_orders = match (
        body_file.column_orders(),
        extra.file_metadata().column_orders(),
    ) {
        (Some(b), Some(t)) => Some(
            b.iter()
                .chain(picked.iter().map(|&i| &t[i]))
                .copied()
                .collect(),
        ),
        _ => None,
    };
    let file = FileMetaData::new(
        body_file.version(),
        body_file.num_rows(),
        body_file.created_by().map(str::to_string),
        Some(kv),
        schema,
        column_orders,
    );
    Ok(ParquetMetaDataBuilder::new(file)
        .set_row_groups(row_groups)
        .set_offset_index(offset_index)
        .set_column_index(column_index)
        .build())
}

#[cfg(test)]
#[path = "json_paths_scan_tests.rs"]
mod tests;
