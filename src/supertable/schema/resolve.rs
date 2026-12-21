// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! How a batch meets the table's schema.
//!
//! A batch that matches the table — the same column names and types, in
//! any order — passes through with its arrays untouched. Otherwise the
//! schema grows from the data: a column the table does not have is added
//! with the batch's type (and with what the batch says it is, when it
//! says: [`IDENTITY_META_KEY`]), a nullable column the batch does not carry
//! is filled with nulls, and anything else is refused as a whole — a column
//! in another type, or one named for another thing than the one it was
//! added for. A type never changes from a batch; that takes a schema write.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use arrow_array::{ArrayRef, RecordBatch, cast::AsArray};
use arrow_schema::{DataType, Field, Schema};

use super::{
    ColumnIndex, IDENTITY_META_KEY, INDEX_META_KEY, TableSchema, change::SchemaChange,
    dictionary_choice, error::SchemaError, index_from_json, user_metadata,
};
use crate::{
    superfile::{
        builder::FLAGS_COLUMN,
        fts::{
            analysis::Analyzer,
            tokenize::{KEYWORD_TERM_MAX_BYTES, PATTERN_TERM_MAX_BYTES, longest_pattern_run},
        },
    },
    utils::{names::positions_by_name, nulls::SharedNulls},
};

/// A column a batch adds to the table.
#[derive(Debug, Clone, PartialEq)]
pub struct AddColumn {
    pub name: String,
    pub data_type: DataType,
    /// The index the batch asks for it, from the field's
    /// [`INDEX_META_KEY`] metadata.
    pub index: Option<ColumnIndex>,
    /// The rest of the field's metadata, which the column keeps so a
    /// consumer that stamped it reads its own key back.
    pub metadata: BTreeMap<String, String>,
}

/// The index a batch field asks its new column to carry, if it names one.
fn requested_index(field: &Field) -> Result<Option<ColumnIndex>, SchemaError> {
    let Some(text) = field.metadata().get(INDEX_META_KEY) else {
        return Ok(None);
    };
    serde_json::from_str::<serde_json::Value>(text)
        .map_err(|e| e.to_string())
        .and_then(|json| index_from_json(&json))
        .map(Some)
        .map_err(|reason| SchemaError::InvalidIndex {
            column: field.name().clone(),
            reason,
        })
}

/// Refuse `field` when it names the column it matched with an identity
/// other than `held`, the one the column was added with
/// ([`IDENTITY_META_KEY`]): another writer gave the name to another thing
/// first, and the batch's rows must not land in that column. A column or a
/// batch without an identity is held to nothing.
fn check_identity(field: &Field, held: Option<&String>) -> Result<(), SchemaError> {
    if let (Some(held), Some(offered)) = (held, field.metadata().get(IDENTITY_META_KEY))
        && held != offered
    {
        return Err(SchemaError::IdentityMismatch {
            column: field.name().clone(),
            held: held.clone(),
            offered: offered.clone(),
        });
    }
    Ok(())
}

/// A batch brought to the table's shape.
#[derive(Debug)]
pub struct ResolvedBatch {
    /// The table's columns in declared order, then the added columns in
    /// the order the batch carried them.
    pub batch: RecordBatch,
    /// The columns the batch adds, nullable, typed from the batch.
    pub added: Vec<AddColumn>,
}

/// Bring `batch` to `schema`'s shape, or refuse it whole.
pub fn resolve_batch(
    batch: &RecordBatch,
    schema: &TableSchema,
    id_column: &str,
) -> Result<ResolvedBatch, SchemaError> {
    let input = batch.schema();
    // The id column and the flag index's column are the engine's own; a
    // document's `{"inf": {"flags": ...}}` flattens to the second.
    if let Some(f) = input
        .fields()
        .iter()
        .find(|f| f.name() == id_column || f.name() == FLAGS_COLUMN)
    {
        return Err(SchemaError::NameTaken {
            name: f.name().clone(),
        });
    }
    // A nullable column the batch lacks is filled with the one null array
    // of its type, as [`try_conform`] fills them.
    let mut nulls = SharedNulls::new(batch.num_rows());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    let mut fields: Vec<Field> = Vec::with_capacity(schema.fields().len());
    let positions = positions_by_name(
        schema.fields().iter().map(|f| f.name.as_str()),
        input.fields().iter().map(|f| f.name().as_str()),
    );
    for (field, at) in schema.fields().iter().zip(positions.iter()) {
        match at {
            Some(i) => {
                let array = batch.column(i);
                if array.data_type() != &field.data_type {
                    return Err(SchemaError::TypeMismatch {
                        column: field.name.clone(),
                        frozen: field.data_type.clone(),
                        offered: array.data_type().clone(),
                    });
                }
                if !field.nullable && array.null_count() > 0 {
                    return Err(SchemaError::NullInNonNullable {
                        column: field.name.clone(),
                    });
                }
                check_identity(input.field(i), field.metadata.get(IDENTITY_META_KEY))?;
                check_term_lengths(&field.name, field.index.as_ref(), array)?;
                columns.push(Arc::clone(array));
            }
            None if field.nullable => {
                columns.push(nulls.of(&field.data_type));
            }
            None => {
                return Err(SchemaError::MissingColumn {
                    column: field.name.clone(),
                });
            }
        }
        fields.push(Field::new(
            &field.name,
            field.data_type.clone(),
            field.nullable,
        ));
    }
    let mut added = Vec::new();
    for (i, field) in input.fields().iter().enumerate() {
        if schema.id_of(field.name()).is_some() {
            continue;
        }
        let index = requested_index(field)?;
        dictionary_choice(field)?;
        check_term_lengths(field.name(), index.as_ref(), batch.column(i))?;
        added.push(AddColumn {
            name: field.name().clone(),
            data_type: field.data_type().clone(),
            index,
            metadata: user_metadata(field),
        });
        columns.push(Arc::clone(batch.column(i)));
        fields.push(
            Field::new(field.name(), field.data_type().clone(), true)
                .with_metadata(field.metadata().clone()),
        );
    }
    let current = schema.fields().len() as u32;
    if current + added.len() as u32 > schema.max_fields() {
        return Err(SchemaError::FieldCapExceeded {
            cap: schema.max_fields(),
            current,
            fields: added.into_iter().map(|a| a.name).collect(),
        });
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .expect("columns were taken from one batch and share its row count");
    Ok(ResolvedBatch { batch, added })
}

/// Refuses, before any of the batch is written, a term longer than its
/// column's analyzer takes: a `keyword` value longer than
/// [`KEYWORD_TERM_MAX_BYTES`], or a `pattern` value holding a run of word
/// characters longer than [`PATTERN_TERM_MAX_BYTES`]. Other columns and
/// nulls pass: `standard` and `split_by_non_alpha` cut a long run into
/// pieces of 255 characters instead.
fn check_term_lengths(
    column: &str,
    index: Option<&ColumnIndex>,
    array: &ArrayRef,
) -> Result<(), SchemaError> {
    let Some(ColumnIndex::Fts { analyzer, .. }) = index else {
        return Ok(());
    };
    let (term_len, max): (fn(&str) -> usize, usize) = match analyzer {
        Analyzer::Keyword => (str::len, KEYWORD_TERM_MAX_BYTES),
        Analyzer::Pattern => (longest_pattern_run, PATTERN_TERM_MAX_BYTES),
        // Both cut a long run into pieces instead of refusing it.
        Analyzer::Standard | Analyzer::SplitByNonAlpha => return Ok(()),
    };
    let longest = match array.data_type() {
        DataType::Utf8 => array
            .as_string::<i32>()
            .iter()
            .flatten()
            .map(term_len)
            .max(),
        DataType::LargeUtf8 => array
            .as_string::<i64>()
            .iter()
            .flatten()
            .map(term_len)
            .max(),
        DataType::Utf8View => array.as_string_view().iter().flatten().map(term_len).max(),
        _ => None,
    };
    match longest {
        Some(len) if len > max => Err(match analyzer {
            Analyzer::Pattern => SchemaError::PatternTermTooLong {
                column: column.to_owned(),
                len,
                max,
            },
            _ => SchemaError::KeywordTooLong {
                column: column.to_owned(),
                len,
                max,
            },
        }),
        _ => Ok(()),
    }
}

/// The schema a commit of `batches` publishes over `current`: `current`
/// plus a nullable column for every column a batch carries that the table
/// does not have, typed from the batch. `None` when nothing is added.
///
/// Each batch was resolved against the schema of its own append, so by the
/// time they commit together the table may have moved: a column one batch
/// adds may now exist (same type and identity: it is stored; another type,
/// or an identity other than the one it was added with: refused), and two
/// batches may add the same column (same type and identity, or refused).
/// Either way a term too long for the index the column now has is refused
/// (see [`check_term_lengths`]).
/// The id column is the batch's first column and is not a table field.
pub fn union_schema<'a>(
    current: &TableSchema,
    batches: impl IntoIterator<Item = &'a RecordBatch>,
    id_column: &str,
) -> Result<Option<TableSchema>, SchemaError> {
    let mut added: Vec<AddColumn> = Vec::new();
    let mut added_at: HashMap<String, usize> = HashMap::new();
    for batch in batches {
        for (i, field) in batch.schema().fields().iter().enumerate() {
            if field.name() == id_column {
                continue;
            }
            // The table's own lookup by name, which is a hash; `added`
            // carries the columns this commit is adding, which no schema
            // knows about yet. Either way the column's type, the identity
            // it was added with, and its index.
            let held = match current.field_named(field.name()) {
                Some(f) => Some((
                    &f.data_type,
                    f.metadata.get(IDENTITY_META_KEY),
                    f.index.as_ref(),
                )),
                None => added_at.get(field.name().as_str()).map(|&at| {
                    (
                        &added[at].data_type,
                        added[at].metadata.get(IDENTITY_META_KEY),
                        added[at].index.as_ref(),
                    )
                }),
            };
            match held {
                Some((frozen, _, _)) if frozen != field.data_type() => {
                    return Err(SchemaError::TypeMismatch {
                        column: field.name().clone(),
                        frozen: frozen.clone(),
                        offered: field.data_type().clone(),
                    });
                }
                // The batch's terms were checked against the index its
                // column had when it was resolved; the column may have
                // been indexed since, by a peer or by an earlier batch of
                // this commit, so they are checked against the index this
                // commit stores them under.
                Some((_, identity, index)) => {
                    check_identity(field, identity)?;
                    check_term_lengths(field.name(), index, batch.column(i))?;
                }
                None => {
                    added_at.insert(field.name().clone(), added.len());
                    dictionary_choice(field)?;
                    added.push(AddColumn {
                        name: field.name().clone(),
                        data_type: field.data_type().clone(),
                        index: requested_index(field)?,
                        metadata: user_metadata(field),
                    });
                }
            }
        }
    }
    if added.is_empty() {
        return Ok(None);
    }
    let changes: Vec<SchemaChange> = added
        .into_iter()
        .map(|a| SchemaChange::AddColumn {
            name: a.name,
            data_type: a.data_type,
            nullable: true,
            index: a.index,
            metadata: a.metadata,
        })
        .collect();
    current.apply(&changes).map(Some)
}

/// `batch` in `target`'s shape: `target`'s columns in its order, taken from
/// `batch` by name, null-filled where `batch` lacks them. Every column
/// `batch` has must be in `target` with its type; [`union_schema`] over
/// the batch guarantees that.
///
/// Nullability is not guaranteed that way, which is why this returns a
/// result. A batch is resolved when it is appended and shaped when it
/// commits, and the table's schema can tighten in between — a column the
/// batch leaves to the null fill, or carries nulls in, can by then be one
/// the table requires a value for. Building that batch anyway is a panic
/// inside Arrow, so the refusal is returned instead and the commit fails
/// with a message naming the column.
pub fn try_conform(batch: &RecordBatch, target: &Arc<Schema>) -> Result<RecordBatch, SchemaError> {
    // Identical fields carry identical nullability, and the batch was
    // already built against them, so its nulls are where they are allowed.
    if batch.schema().fields() == target.fields() {
        return Ok(batch.clone());
    }
    // Every column the batch lacks is the same null array of its type: on a
    // wide table a batch that carries a few of its columns would otherwise
    // be filled with an array of its rows for each of the rest.
    let mut nulls = SharedNulls::new(batch.num_rows());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(target.fields().len());
    let input = batch.schema();
    let positions = positions_by_name(
        target.fields().iter().map(|f| f.name().as_str()),
        input.fields().iter().map(|f| f.name().as_str()),
    );
    for (field, at) in target.fields().iter().zip(positions.iter()) {
        let array = match at {
            Some(i) => Arc::clone(batch.column(i)),
            None => nulls.of(field.data_type()),
        };
        if !field.is_nullable() && array.null_count() > 0 {
            return Err(SchemaError::NullInNonNullable {
                column: field.name().clone(),
            });
        }
        columns.push(array);
    }
    // Nullability is checked above and the types come from `target`, so
    // what is left for `try_new` to reject is a row-count disagreement,
    // which cannot happen: every column is this batch's or a null array
    // cut to this batch's row count.
    Ok(RecordBatch::try_new(Arc::clone(target), columns)
        .expect("every column is the batch's or a null array of the batch's row count"))
}

/// [`try_conform`] for a caller that has already proved `batch` can fill
/// every column `target` requires a value for — the rows were resolved
/// against the schema `target` is shaped from, in the same breath, so no
/// non-nullable column is absent or null there.
pub fn conform(batch: &RecordBatch, target: &Arc<Schema>) -> RecordBatch {
    try_conform(batch, target)
        .expect("the rows were resolved against the schema this target is shaped from")
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, Decimal128Array, Int64Array, LargeStringArray, StructArray};
    use arrow_schema::Fields;

    use super::{
        super::{
            DECIMAL128_PRECISION, DECIMAL128_SCALE, DICTIONARY_META_KEY, FieldId, index_to_json,
        },
        *,
    };
    use crate::superfile::builder::FtsConfig;

    fn table() -> TableSchema {
        TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("score", DataType::Int64, true),
        ]))
    }

    fn batch(fields: Vec<(&str, ArrayRef)>) -> RecordBatch {
        let schema = Schema::new(
            fields
                .iter()
                .map(|(n, a)| Field::new(*n, a.data_type().clone(), true))
                .collect::<Vec<_>>(),
        );
        RecordBatch::try_new(
            Arc::new(schema),
            fields.into_iter().map(|(_, a)| a).collect(),
        )
        .expect("batch")
    }

    fn titles() -> ArrayRef {
        Arc::new(LargeStringArray::from(vec!["a", "b"]))
    }

    fn ints(v: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(v))
    }

    fn ids() -> ArrayRef {
        Arc::new(
            Decimal128Array::from(vec![7i128, 8])
                .with_precision_and_scale(DECIMAL128_PRECISION, DECIMAL128_SCALE)
                .expect("id type"),
        )
    }

    #[test]
    fn conforming_a_null_into_a_column_that_admits_none_is_refused_not_panicked() {
        // `title` admits no nulls. A batch that reaches the commit without
        // it — or with a null in it — can only happen when the schema
        // tightened after the batch was resolved, and shaping it to the
        // table would otherwise build a batch Arrow refuses from inside
        // the commit.
        let target = table().scalar_schema("_id");
        let absent = batch(vec![("_id", ids()), ("score", ints(vec![Some(1), None]))]);
        assert!(matches!(
            try_conform(&absent, &target),
            Err(SchemaError::NullInNonNullable { column }) if column == "title"
        ));
        let nulls: ArrayRef = Arc::new(LargeStringArray::from(vec![Some("a"), None]));
        let carried = batch(vec![("_id", ids()), ("title", nulls)]);
        assert!(matches!(
            try_conform(&carried, &target),
            Err(SchemaError::NullInNonNullable { column }) if column == "title"
        ));
        // The column is there with a value in every row: shaping succeeds.
        let whole = batch(vec![("_id", ids()), ("title", titles())]);
        let shaped = try_conform(&whole, &target).expect("conform");
        assert_eq!(shaped.schema().fields(), target.fields());
    }

    /// A batch whose columns are in another order than the table's, and
    /// that lacks one, is shaped by name: each column from where the batch
    /// holds it, the missing one null.
    #[test]
    fn conforming_takes_each_column_by_name_whatever_its_place() {
        let target = table().scalar_schema("_id");
        let reordered = batch(vec![("title", titles()), ("_id", ids())]);
        let shaped = try_conform(&reordered, &target).expect("conform");
        assert_eq!(shaped.schema().fields(), target.fields());
        for field in target.fields() {
            let column = shaped.column_by_name(field.name()).expect("column");
            match reordered.column_by_name(field.name()) {
                Some(offered) => assert_eq!(column.as_ref(), offered.as_ref(), "{}", field.name()),
                None => assert_eq!(column.null_count(), column.len(), "{}", field.name()),
            }
        }
    }

    /// Nullable columns a table of [`WIDE_COLUMNS`] has beside `title`.
    const WIDE_COLUMNS: usize = 200;

    /// `title`, then [`WIDE_COLUMNS`] nullable string and integer columns.
    fn wide_table() -> TableSchema {
        let mut fields = vec![Field::new("title", DataType::LargeUtf8, false)];
        for i in 0..WIDE_COLUMNS {
            let data_type = match i % 2 {
                0 => DataType::LargeUtf8,
                _ => DataType::Int64,
            };
            fields.push(Field::new(format!("c{i}"), data_type, true));
        }
        TableSchema::from_user_schema(&Schema::new(fields))
    }

    /// A batch that carries one column of a wide table is filled with one
    /// null array per type for the rest, at append and at commit alike:
    /// one array per column would cost its rows over again for every one.
    #[test]
    fn a_narrow_batch_is_null_filled_with_one_array_per_type() {
        let t = wide_table();
        let filled_with_shared_nulls = |shaped: &RecordBatch| {
            let columns = &shaped.columns()[shaped.num_columns() - WIDE_COLUMNS..];
            for (i, column) in columns.iter().enumerate() {
                assert_eq!(column.null_count(), column.len(), "c{i} is null");
                let first_of_type = &columns[i % 2];
                assert!(Arc::ptr_eq(column, first_of_type), "c{i} shares its type's");
            }
        };
        let narrow = batch(vec![("title", titles())]);
        let resolved = resolve_batch(&narrow, &t, "_id").expect("resolve");
        assert_eq!(resolved.batch.num_columns(), WIDE_COLUMNS + 1);
        filled_with_shared_nulls(&resolved.batch);

        let target = t.scalar_schema("_id");
        let with_id = batch(vec![("_id", ids()), ("title", titles())]);
        let shaped = try_conform(&with_id, &target).expect("conform");
        assert_eq!(shaped.schema().fields(), target.fields());
        filled_with_shared_nulls(&shaped);
    }

    /// A batch carrying the table's columns in another order, a struct among them and one
    /// missing, conforms to the table's order with its own arrays and the missing one null.
    #[test]
    fn a_reordered_batch_conforms_to_table_order_with_its_own_arrays() {
        let inner = Fields::from(vec![Field::new("a", DataType::Int64, true)]);
        let t = TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("score", DataType::Int64, true),
            Field::new("nested", DataType::Struct(inner.clone()), true),
            Field::new("gone", DataType::Int64, true),
        ]));
        let target = t.scalar_schema("_id");
        let nested: ArrayRef = Arc::new(StructArray::new(
            inner,
            vec![ints(vec![Some(3), None])],
            None,
        ));
        let (title, score) = (titles(), ints(vec![Some(1), Some(2)]));
        let b = batch(vec![
            ("nested", Arc::clone(&nested)),
            ("score", Arc::clone(&score)),
            ("title", Arc::clone(&title)),
            ("_id", ids()),
        ]);
        let shaped = try_conform(&b, &target).expect("conform");
        assert_eq!(shaped.schema().fields(), target.fields());
        let at = |name: &str| shaped.column(target.index_of(name).expect("column"));
        assert!(Arc::ptr_eq(at("title"), &title));
        assert!(Arc::ptr_eq(at("score"), &score));
        assert!(Arc::ptr_eq(at("nested"), &nested));
        assert_eq!(at("gone").null_count(), 2);
        let resolved =
            resolve_batch(&b.project(&[0, 1, 2]).expect("no id"), &t, "_id").expect("resolve");
        assert!(Arc::ptr_eq(resolved.batch.column(2), &nested));
        assert_eq!(resolved.batch.column(3).null_count(), 2);
    }

    #[test]
    fn a_matching_batch_passes_through_with_its_arrays_in_table_order() {
        let t = table();
        let scores = ints(vec![Some(1), Some(2)]);
        let b = batch(vec![("score", Arc::clone(&scores)), ("title", titles())]);
        let resolved = resolve_batch(&b, &t, "_id").expect("resolve");
        assert!(resolved.added.is_empty());
        let names: Vec<String> = resolved
            .batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, ["title", "score"]);
        assert!(Arc::ptr_eq(resolved.batch.column(1), &scores), "no copy");
    }

    #[test]
    fn an_unknown_column_is_added_and_an_absent_nullable_one_is_null_filled() {
        let t = table();
        let b = batch(vec![("title", titles()), ("tag", titles())]);
        let resolved = resolve_batch(&b, &t, "_id").expect("resolve");
        assert_eq!(
            resolved.added,
            vec![AddColumn {
                name: "tag".into(),
                data_type: DataType::LargeUtf8,
                index: None,
                metadata: BTreeMap::new(),
            }]
        );
        let names: Vec<String> = resolved
            .batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, ["title", "score", "tag"]);
        assert_eq!(
            resolved.batch.column(1).null_count(),
            2,
            "score is null-filled"
        );
    }

    /// A column a batch adds keeps a valid dictionary choice and is refused,
    /// with its batch, for any other value, by both resolve paths.
    #[test]
    fn a_column_added_with_an_unknown_dictionary_choice_is_refused() {
        let t = table();
        let with_choice = |choice: &str| {
            let tag = Field::new("tag", DataType::LargeUtf8, true)
                .with_metadata([(DICTIONARY_META_KEY.to_string(), choice.to_string())].into());
            let schema = Schema::new(vec![Field::new("title", DataType::LargeUtf8, true), tag]);
            RecordBatch::try_new(Arc::new(schema), vec![titles(), titles()]).expect("batch")
        };
        let plain = resolve_batch(&with_choice("off"), &t, "_id").expect("resolve");
        assert_eq!(
            plain.added[0]
                .metadata
                .get(DICTIONARY_META_KEY)
                .map(String::as_str),
            Some("off")
        );
        let bad = with_choice("plain");
        assert!(matches!(
            resolve_batch(&bad, &t, "_id"),
            Err(SchemaError::Invalid { reason }) if reason.contains("`tag`")
        ));
        assert!(matches!(
            union_schema(&t, [&bad], "_id"),
            Err(SchemaError::Invalid { reason }) if reason.contains("`tag`")
        ));
    }

    #[test]
    fn a_different_type_a_missing_required_column_and_a_null_in_it_are_refused() {
        let t = table();
        let wrong = batch(vec![("title", titles()), ("score", titles())]);
        assert!(matches!(
            resolve_batch(&wrong, &t, "_id"),
            Err(SchemaError::TypeMismatch { column, frozen: DataType::Int64, offered: DataType::LargeUtf8 }) if column == "score"
        ));
        let missing = batch(vec![("score", ints(vec![Some(1), Some(2)]))]);
        assert!(matches!(
            resolve_batch(&missing, &t, "_id"),
            Err(SchemaError::MissingColumn { column }) if column == "title"
        ));
        let nulls: ArrayRef = Arc::new(LargeStringArray::from(vec![Some("a"), None]));
        let with_null = batch(vec![("title", nulls)]);
        assert!(matches!(
            resolve_batch(&with_null, &t, "_id"),
            Err(SchemaError::NullInNonNullable { column }) if column == "title"
        ));
        // A mismatch alongside an unknown column refuses the whole batch.
        let both = batch(vec![
            ("title", titles()),
            ("score", titles()),
            ("tag", titles()),
        ]);
        assert!(matches!(
            resolve_batch(&both, &t, "_id"),
            Err(SchemaError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn the_id_column_and_the_field_cap_are_enforced() {
        let t = table();
        let with_id = batch(vec![
            ("title", titles()),
            ("_id", ints(vec![Some(1), Some(2)])),
        ]);
        assert!(matches!(
            resolve_batch(&with_id, &t, "_id"),
            Err(SchemaError::NameTaken { name }) if name == "_id"
        ));
        let mut capped = table();
        capped.max_fields = 2;
        let over = batch(vec![("title", titles()), ("tag", titles())]);
        assert!(matches!(
            resolve_batch(&over, &capped, "_id"),
            Err(SchemaError::FieldCapExceeded { cap: 2, current: 2, fields }) if fields == vec!["tag".to_string()]
        ));
    }

    #[test]
    fn the_union_adds_once_and_refuses_a_type_that_disagrees() {
        let t = table();
        let a = batch(vec![
            ("title", titles()),
            ("tag", ints(vec![Some(1), None])),
        ]);
        let b = batch(vec![
            ("title", titles()),
            ("tag", ints(vec![None, Some(2)])),
        ]);
        let union = union_schema(&t, [&a, &b], "_id")
            .expect("union")
            .expect("tag is new");
        assert_eq!(union.id_of("tag"), Some(FieldId(3)));
        assert_eq!(union.schema_id(), t.schema_id() + 1);
        assert!(
            union_schema(&t, [&batch(vec![("title", titles())])], "_id")
                .expect("nothing new")
                .is_none()
        );
        let other = batch(vec![(
            "tag",
            Arc::new(LargeStringArray::from(vec!["x", "y"])) as ArrayRef,
        )]);
        assert!(matches!(
            union_schema(&t, [&a, &other], "_id"),
            Err(SchemaError::TypeMismatch { column, .. }) if column == "tag"
        ));
        assert!(matches!(
            union_schema(&t, [&batch(vec![("score", Arc::new(LargeStringArray::from(vec!["x", "y"])) as ArrayRef)])], "_id"),
            Err(SchemaError::TypeMismatch { column, .. }) if column == "score"
        ));

        let target = union.scalar_schema("_id");
        let ids: ArrayRef = Arc::new(
            Decimal128Array::from(vec![7i128, 8])
                .with_precision_and_scale(DECIMAL128_PRECISION, DECIMAL128_SCALE)
                .expect("id type"),
        );
        let shaped = conform(&batch(vec![("_id", ids), ("title", titles())]), &target);
        assert_eq!(shaped.schema().fields(), target.fields());
        assert_eq!(shaped.column(3).null_count(), 2, "tag is null-filled");
        assert_eq!(shaped.column(2).null_count(), 2, "score is null-filled");
        assert_eq!(shaped.column(1).null_count(), 0, "title is the batch's");
    }

    /// A field called `name`, nullable, of `array`'s type, saying it is
    /// `identity`.
    fn identified(name: &str, identity: &str, array: &ArrayRef) -> Field {
        Field::new(name, array.data_type().clone(), true).with_metadata(HashMap::from([(
            IDENTITY_META_KEY.to_string(),
            identity.to_string(),
        )]))
    }

    /// A batch of `fields`, each with its array.
    fn batch_of(fields: Vec<(Field, ArrayRef)>) -> RecordBatch {
        let schema = Schema::new(fields.iter().map(|(f, _)| f.clone()).collect::<Vec<_>>());
        RecordBatch::try_new(
            Arc::new(schema),
            fields.into_iter().map(|(_, a)| a).collect(),
        )
        .expect("batch")
    }

    /// Two writers adding a column of one name for two different things are
    /// told apart by the identity each stamps on it. A column keeps the
    /// identity it was added with; a batch naming it with the same one, or
    /// with none, passes, and one naming it with another is refused whole,
    /// whether the column is the table's or another batch of the same
    /// commit adds it.
    #[test]
    fn a_column_named_for_another_thing_is_refused_by_its_identity() {
        let tags = titles();
        let title = || (Field::new("title", DataType::LargeUtf8, true), titles());
        let same = batch_of(vec![
            (identified("tag", "a.tag", &tags), Arc::clone(&tags)),
            title(),
        ]);
        let plain = batch_of(vec![
            (
                Field::new("tag", DataType::LargeUtf8, true),
                Arc::clone(&tags),
            ),
            title(),
        ]);
        let other = batch_of(vec![
            (identified("tag", "b.tag", &tags), Arc::clone(&tags)),
            title(),
        ]);

        // A table whose `tag` column was added for `a.tag`.
        let t = TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            identified("tag", "a.tag", &tags),
        ]));
        assert!(resolve_batch(&same, &t, "_id").is_ok());
        assert!(resolve_batch(&plain, &t, "_id").is_ok());
        assert!(matches!(
            resolve_batch(&other, &t, "_id"),
            Err(SchemaError::IdentityMismatch { column, held, offered })
                if column == "tag" && held == "a.tag" && offered == "b.tag"
        ));
        assert!(
            union_schema(&t, [&same, &plain], "_id")
                .expect("nothing new")
                .is_none()
        );
        assert!(matches!(
            union_schema(&t, [&other], "_id"),
            Err(SchemaError::IdentityMismatch { column, .. }) if column == "tag"
        ));

        // A column added by a batch keeps the identity the batch gave it,
        // and the next batch is held to it.
        let bare = table();
        let resolved = resolve_batch(&same, &bare, "_id").expect("resolve");
        assert_eq!(
            resolved.added[0]
                .metadata
                .get(IDENTITY_META_KEY)
                .map(String::as_str),
            Some("a.tag")
        );
        let grown = union_schema(&bare, [&same], "_id")
            .expect("union")
            .expect("tag is new");
        assert_eq!(
            grown
                .field_named("tag")
                .and_then(|f| f.metadata.get(IDENTITY_META_KEY))
                .map(String::as_str),
            Some("a.tag")
        );
        assert!(matches!(
            resolve_batch(&other, &grown, "_id"),
            Err(SchemaError::IdentityMismatch { .. })
        ));
        // Two batches of one commit adding the name for two things: the
        // second is refused by the first's identity.
        assert!(matches!(
            union_schema(&bare, [&same, &other], "_id"),
            Err(SchemaError::IdentityMismatch { column, held, offered })
                if column == "tag" && held == "a.tag" && offered == "b.tag"
        ));
    }

    /// A run of word characters as long as a `pattern` column takes.
    fn pattern_run(len: usize) -> ArrayRef {
        Arc::new(LargeStringArray::from(vec![
            format!("www.{}.com", "a".repeat(len)),
            "short".to_string(),
        ]))
    }

    /// A batch resolved before its column was indexed `pattern` is checked
    /// against that index when it commits: by a peer's schema, or by an
    /// earlier batch of the same commit that adds the column indexed. A run
    /// at the cap, and the same run in a column the commit leaves unindexed,
    /// are stored.
    #[test]
    fn a_term_too_long_for_the_index_a_column_gained_since_resolve_is_refused() {
        let user = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("kw", DataType::LargeUtf8, true),
        ]);
        let indexed = TableSchema::from_options(
            &user,
            &[FtsConfig::new("kw").analyzer(Analyzer::Pattern)],
            &[],
        );
        let bare = table();
        let past = batch(vec![
            ("title", titles()),
            ("kw", pattern_run(PATTERN_TERM_MAX_BYTES + 1)),
        ]);
        let at_cap = batch(vec![
            ("title", titles()),
            ("kw", pattern_run(PATTERN_TERM_MAX_BYTES)),
        ]);
        let resolved = resolve_batch(&past, &bare, "_id").expect("unindexed when resolved");
        assert!(matches!(
            union_schema(&indexed, [&resolved.batch], "_id"),
            Err(SchemaError::PatternTermTooLong { column, len, max })
                if column == "kw" && len == PATTERN_TERM_MAX_BYTES + 1
                    && max == PATTERN_TERM_MAX_BYTES
        ));
        assert!(
            union_schema(&indexed, [&at_cap], "_id")
                .expect("a run at the cap")
                .is_none()
        );
        assert!(
            union_schema(&bare, [&past], "_id")
                .expect("an unindexed column")
                .is_some()
        );

        let index = indexed
            .field_named("kw")
            .and_then(|f| f.index.as_ref())
            .expect("kw is indexed");
        let first = batch_of(vec![
            (Field::new("title", DataType::LargeUtf8, true), titles()),
            (
                Field::new("kw", DataType::LargeUtf8, true).with_metadata(HashMap::from([(
                    INDEX_META_KEY.to_string(),
                    index_to_json(index).to_string(),
                )])),
                pattern_run(1),
            ),
        ]);
        assert!(matches!(
            union_schema(&bare, [&first, &past], "_id"),
            Err(SchemaError::PatternTermTooLong { column, .. }) if column == "kw"
        ));
        assert!(union_schema(&bare, [&first, &at_cap], "_id").is_ok());
    }
}
