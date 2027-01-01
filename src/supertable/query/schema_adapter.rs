// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The SQL scan's view of one file.
//!
//! DataFusion plans a scan against the table's schema and, per file, asks
//! an adapter to rewrite each predicate and projection expression against
//! the file's own schema. The default adapter resolves a column by name,
//! which is wrong once a column has been renamed and casts with options the
//! engine does not control. This one resolves each column an expression
//! reads as the file's [`FileSchemaMap`] would: by field id, by creation
//! name for a file written before ids, to a typed null when the file
//! predates the column, and through the engine's one cast kernel when the
//! file holds the column in another type. A file matching the table
//! rewrites nothing.
//!
//! A file that stores a JSON column's paths typed (`superfile::json_paths`)
//! lists each typed path as a field of its own, with the path's route in the
//! field's metadata. A call `json_get_int`, `json_get_float`,
//! `json_get_bool` or `json_get_str` on that column, every step a literal
//! key, reads that field where the route says the file answers the call
//! from it: the field itself, the field cast to `Float64`, or null where no
//! row holds a value the call reads. Every other call is left to parse the
//! text, so each file answers in its own way and every answer is the
//! function's.
//!
//! [`FileSchemaMap`]: crate::supertable::schema::map::FileSchemaMap

use std::{
    collections::HashMap,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use arrow_schema::{Field, SchemaRef};
use datafusion::{
    common::{
        Result, ScalarValue,
        metadata::FieldMetadata,
        tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    },
    error::DataFusionError,
    physical_expr::{
        PhysicalExpr, ScalarFunctionExpr,
        expressions::{CastExpr, Column, Literal},
    },
    physical_expr_adapter::{PhysicalExprAdapter, PhysicalExprAdapterFactory},
};

use crate::{
    superfile::{
        fts::json_path::{PathStep, encode_path},
        json_paths::Answer,
        json_paths_scan::route_of,
    },
    supertable::{
        manifest::ManifestSnapshot,
        query::json_index::spells_position,
        schema::{FieldId, LegacyNames, TableSchema, cast::CAST_OPTIONS, field_id_of},
    },
};

/// Builds one [`TableExprAdapter`] per scanned file, against the table
/// schema of the snapshot the scan was planned on.
#[derive(Debug)]
pub(crate) struct TableExprAdapterFactory {
    names: Arc<TableNames>,
}

/// What resolves a table column in a file: the table schema, its id
/// column's name, and the names files written before ids use.
#[derive(Debug)]
struct TableNames {
    table: Arc<TableSchema>,
    id_column: String,
    legacy: LegacyNames,
}

impl TableExprAdapterFactory {
    pub(crate) fn new(manifest: &ManifestSnapshot) -> Self {
        Self {
            names: Arc::new(TableNames {
                table: manifest.table_schema(),
                id_column: manifest.options.id_column.clone(),
                legacy: manifest.options.legacy_names(),
            }),
        }
    }
}

impl TableNames {
    /// The id of the table column `name`, as [`FileSchemaMap`] resolves it:
    /// the id column, else the table column so named. `None` when the table
    /// has no such column.
    ///
    /// [`FileSchemaMap`]: crate::supertable::schema::map::FileSchemaMap
    fn id_of(&self, name: &str) -> Option<FieldId> {
        if name == self.id_column {
            Some(FieldId::ID_COLUMN)
        } else {
            self.table.id_of(name)
        }
    }

    /// The id of a file's `field`: its stamped id, or for a file written before ids the id its
    /// creation name resolves to.
    fn field_id(&self, field: &Field) -> Option<FieldId> {
        field_id_of(field).or_else(|| self.legacy.resolve(field.name()))
    }

    /// Where each field id first sits in `physical`.
    fn locate(&self, physical: &SchemaRef) -> HashMap<FieldId, usize> {
        let mut at = HashMap::with_capacity(physical.fields().len());
        for (index, field) in physical.fields().iter().enumerate() {
            if let Some(id) = self.field_id(field) {
                at.entry(id).or_insert(index);
            }
        }
        at
    }
}

impl PhysicalExprAdapterFactory for TableExprAdapterFactory {
    fn create(
        &self,
        logical_file_schema: SchemaRef,
        physical_file_schema: SchemaRef,
    ) -> Result<Arc<dyn PhysicalExprAdapter>> {
        let typed = TypedFields::of(&physical_file_schema);
        Ok(Arc::new(TableExprAdapter {
            logical: logical_file_schema,
            physical: physical_file_schema,
            names: Arc::clone(&self.names),
            passed: AtomicUsize::new(0),
            located: OnceLock::new(),
            typed,
        }))
    }
}

/// Rewrites expressions planned on the table schema (`logical`) to run on
/// one file's schema (`physical`).
#[derive(Debug)]
struct TableExprAdapter {
    logical: SchemaRef,
    physical: SchemaRef,
    names: Arc<TableNames>,
    /// Fields of `physical` passed over so far in finding columns by name.
    passed: AtomicUsize,
    /// Where each field id sits in `physical`, built once finding columns by name has cost as
    /// much, or fails: a statement that names few columns of a wide file never builds it.
    located: OnceLock<HashMap<FieldId, usize>>,
    typed: TypedFields,
}

/// The typed JSON path fields of one file's schema, by the JSON column's
/// table id and the encoded path: each field's index and its answers.
#[derive(Debug, Default)]
struct TypedFields(HashMap<(u32, String), (usize, [Answer; 4])>);

impl TypedFields {
    /// Read from the last field back to the first that is not one: a file lists its typed paths
    /// after its columns, so a file with none reads one field.
    fn of(physical: &SchemaRef) -> Self {
        Self(
            physical
                .fields()
                .iter()
                .enumerate()
                .rev()
                .map_while(|(index, field)| {
                    let (field_id, path, answers) = route_of(field)?;
                    Some(((field_id, path.to_string()), (index, answers)))
                })
                .collect(),
        )
    }
}

/// The JSON functions a typed path answers, in the order of a route's
/// answers.
const JSON_FUNCTIONS: [&str; 4] = [
    "json_get_int",
    "json_get_float",
    "json_get_bool",
    "json_get_str",
];

impl PhysicalExprAdapter for TableExprAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        if self.typed.0.is_empty() {
            return expr
                .transform(|expr| {
                    let Some(column) = expr.downcast_ref::<Column>().cloned() else {
                        return Ok(Transformed::no(expr));
                    };
                    self.rewrite_column(expr, &column)
                })
                .data();
        }
        // A JSON function call is matched before its arguments are
        // rewritten, so the call is replaced whole.
        expr.transform_down(|expr| {
            if let Some(typed) = self.typed_call(&expr)? {
                // The call is the file's column now: nothing under it is read.
                return Ok(Transformed::new(typed, true, TreeNodeRecursion::Jump));
            }
            let Some(column) = expr.downcast_ref::<Column>().cloned() else {
                return Ok(Transformed::no(expr));
            };
            // What replaces a column reads the file whole: a cast of the
            // column it wraps is not to be cast again.
            let rewritten = self.rewrite_column(expr, &column)?;
            Ok(if rewritten.transformed {
                Transformed::new(rewritten.data, true, TreeNodeRecursion::Jump)
            } else {
                rewritten
            })
        })
        .data()
    }
}

impl TableExprAdapter {
    /// What reads `expr` in this file when it is a JSON function call this
    /// file answers from a typed path: the path's field, that field cast to
    /// the call's type, or a null of it. `None` for any other expression,
    /// which is rewritten as usual.
    fn typed_call(&self, expr: &Arc<dyn PhysicalExpr>) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        if self.typed.0.is_empty() {
            return Ok(None);
        }
        let Some(call) = expr.downcast_ref::<ScalarFunctionExpr>() else {
            return Ok(None);
        };
        let Some(function) = JSON_FUNCTIONS.iter().position(|f| *f == call.name()) else {
            return Ok(None);
        };
        let [document, keys @ ..] = call.args() else {
            return Ok(None);
        };
        if keys.is_empty() {
            return Ok(None);
        }
        let Some(column) = document.downcast_ref::<Column>() else {
            return Ok(None);
        };
        let Some(field) = self.names.table.field_named(column.name()) else {
            return Ok(None);
        };
        let Some(keys) = keys
            .iter()
            .map(|key| match key.downcast_ref::<Literal>()?.value() {
                ScalarValue::Utf8(Some(k))
                | ScalarValue::LargeUtf8(Some(k))
                | ScalarValue::Utf8View(Some(k))
                    if !spells_position(k) =>
                {
                    Some(k.as_str())
                }
                _ => None,
            })
            .collect::<Option<Vec<&str>>>()
        else {
            return Ok(None);
        };
        let steps: Vec<PathStep<'_>> = keys.into_iter().map(PathStep::Key).collect();
        let Some(&(index, answers)) = self.typed.0.get(&(field.id.0, encode_path(&steps))) else {
            return Ok(None);
        };
        let return_type = call.return_type();
        let leaf = self.physical.field(index);
        let read: Arc<dyn PhysicalExpr> = Arc::new(Column::new(leaf.name(), index));
        Ok(match answers[function] {
            Answer::Parse => None,
            Answer::Null => Some(Arc::new(Literal::new(
                ScalarValue::Null.cast_to(return_type)?,
            ))),
            Answer::Column | Answer::Cast if leaf.data_type() == return_type => Some(read),
            Answer::Column | Answer::Cast => Some(Arc::new(CastExpr::new(
                read,
                return_type.clone(),
                Some(CAST_OPTIONS),
            ))),
        })
    }

    /// The file column holding the table column `name`, and where it sits:
    /// the one [`FileSchemaMap`] resolves it to. `None` when the table has no
    /// such column or the file predates it.
    ///
    /// [`FileSchemaMap`]: crate::supertable::schema::map::FileSchemaMap
    fn stored(&self, name: &str) -> Option<(usize, &Field)> {
        let id = self.names.id_of(name)?;
        if let Some(at) = self.stored_under(name, id) {
            return Some((at, self.physical.field(at)));
        }
        let located = self
            .located
            .get_or_init(|| self.names.locate(&self.physical));
        let at = *located.get(&id)?;
        Some((at, self.physical.field(at)))
    }

    /// Where `physical` holds the column `id` under the table's own `name` for it. `None` when it
    /// does not, or once such searches have passed over as many fields as the file has. No two
    /// fields of a written file share an id, so the one found is the one the map holds.
    fn stored_under(&self, name: &str, id: FieldId) -> Option<usize> {
        let fields = self.physical.fields();
        if self.passed.load(Ordering::Relaxed) >= fields.len() {
            return None;
        }
        let at = fields.iter().position(|field| field.name() == name);
        self.passed
            .fetch_add(at.unwrap_or(fields.len()), Ordering::Relaxed);
        at.filter(|&at| self.names.field_id(&fields[at]) == Some(id))
    }

    /// The plan's field for `column`: the one at the column's index when its
    /// name matches, as it does for every column the plan built, else by name.
    fn logical_field(&self, column: &Column) -> Option<&Field> {
        match self.logical.fields().get(column.index()) {
            Some(field) if field.name() == column.name() => Some(field),
            _ => self
                .logical
                .column_with_name(column.name())
                .map(|(_, field)| field),
        }
    }

    fn rewrite_column(
        &self,
        expr: Arc<dyn PhysicalExpr>,
        column: &Column,
    ) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
        // A column the plan does not know is not the table's to resolve.
        let Some(logical_field) = self.logical_field(column) else {
            return Ok(Transformed::no(expr));
        };
        let Some((at, stored)) = self.stored(column.name()) else {
            if !logical_field.is_nullable() {
                return Err(DataFusionError::Execution(format!(
                    "column `{}` is not nullable but the file does not hold it",
                    column.name()
                )));
            }
            let null = ScalarValue::Null.cast_to(logical_field.data_type())?;
            return Ok(Transformed::yes(Arc::new(Literal::new_with_metadata(
                null,
                Some(FieldMetadata::from(logical_field)),
            ))));
        };
        let resolved = Column::new(stored.name(), at);
        if stored.data_type() == logical_field.data_type() {
            if resolved.index() == column.index() && resolved.name() == column.name() {
                return Ok(Transformed::no(expr));
            }
            return Ok(Transformed::yes(Arc::new(resolved)));
        }
        Ok(Transformed::yes(Arc::new(CastExpr::new_with_target_field(
            Arc::new(resolved),
            Arc::new(logical_field.clone()),
            Some(CAST_OPTIONS),
        ))))
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::{DataType, Field, Schema};

    use super::*;
    use crate::supertable::schema::{
        FieldId, PhysicalKind, PhysicalSchema, map::FileSchemaMap, with_field_id,
    };

    fn table() -> Arc<TableSchema> {
        Arc::new(TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("score", DataType::Int64, true),
        ])))
    }

    fn factory() -> TableExprAdapterFactory {
        let table = table();
        TableExprAdapterFactory {
            names: Arc::new(TableNames {
                legacy: LegacyNames::new(Arc::clone(&table), "_id"),
                table,
                id_column: "_id".into(),
            }),
        }
    }

    fn logical() -> SchemaRef {
        table().stored_schema("_id")
    }

    fn stamped(name: &str, id: u32, data_type: DataType) -> Field {
        with_field_id(&Field::new(name, data_type, true), FieldId(id))
    }

    #[test]
    fn a_matching_file_leaves_columns_alone() {
        let logical = logical();
        let adapter = factory()
            .create(Arc::clone(&logical), Arc::clone(&logical))
            .expect("adapter");
        let expr: Arc<dyn PhysicalExpr> = Arc::new(Column::new("score", 2));
        let out = adapter.rewrite(Arc::clone(&expr)).expect("rewrite");
        assert!(out.downcast_ref::<Column>().is_some_and(|c| c.index() == 2));
    }

    #[test]
    fn a_renamed_column_resolves_by_id_and_a_missing_one_becomes_a_null_literal() {
        let physical: SchemaRef = Arc::new(Schema::new(vec![
            stamped("_id", 0, DataType::Decimal128(38, 0)),
            stamped("points", 2, DataType::Int64),
        ]));
        let adapter = factory().create(logical(), physical).expect("adapter");
        let score = adapter
            .rewrite(Arc::new(Column::new("score", 2)))
            .expect("rewrite");
        let score = score.downcast_ref::<Column>().expect("column");
        assert_eq!((score.name(), score.index()), ("points", 1));

        let title = adapter
            .rewrite(Arc::new(Column::new("title", 1)))
            .expect("rewrite");
        let title = title.downcast_ref::<Literal>().expect("null literal");
        assert_eq!(*title.value(), ScalarValue::LargeUtf8(None));

        // The id column is never nullable and every file holds it; a file
        // without it is refused rather than read as null.
        let no_id: SchemaRef = Arc::new(Schema::new(vec![stamped("points", 2, DataType::Int64)]));
        let adapter = factory().create(logical(), no_id).expect("adapter");
        assert!(adapter.rewrite(Arc::new(Column::new("_id", 0))).is_err());
    }

    /// A column whose index points at another field of the plan is found by
    /// name, and resolves as it does at its own index.
    #[test]
    fn a_column_resolves_the_same_whatever_its_index() {
        let physical: SchemaRef = Arc::new(Schema::new(vec![
            stamped("_id", 0, DataType::Decimal128(38, 0)),
            stamped("points", 2, DataType::Int64),
        ]));
        let adapter = factory().create(logical(), physical).expect("adapter");
        for index in [2, 0, 9] {
            let score = adapter
                .rewrite(Arc::new(Column::new("score", index)))
                .expect("rewrite");
            let score = score.downcast_ref::<Column>().expect("column");
            assert_eq!(
                (score.name(), score.index()),
                ("points", 1),
                "index {index}"
            );
        }
    }

    #[test]
    fn a_column_in_another_type_is_cast_with_the_engine_kernel() {
        let physical: SchemaRef = Arc::new(Schema::new(vec![
            stamped("_id", 0, DataType::Decimal128(38, 0)),
            stamped("title", 1, DataType::LargeUtf8),
            stamped("score", 2, DataType::Int32),
        ]));
        let adapter = factory().create(logical(), physical).expect("adapter");
        let score = adapter
            .rewrite(Arc::new(Column::new("score", 2)))
            .expect("rewrite");
        let cast = score.downcast_ref::<CastExpr>().expect("cast");
        assert_eq!(cast.cast_type(), &DataType::Int64);
        assert!(
            cast.cast_options().safe,
            "a value that does not fit is null, not an error"
        );
    }

    /// A table column is found in a file where [`FileSchemaMap`] finds it,
    /// for every shape of file the adapter meets: ids stamped, written before
    /// ids, renamed, missing a column, a column in another type, two file
    /// columns holding one id (the first, under the table's name, wins),
    /// columns that traded names, names differing in case alone, and a column
    /// of another id under the table's name.
    /// The same whether it is searched by name or through the map of ids.
    #[test]
    fn a_column_is_found_where_the_file_schema_map_finds_it() {
        let id = || stamped("_id", 0, DataType::Decimal128(38, 0));
        let files: [Vec<Field>; 9] = [
            vec![
                id(),
                stamped("title", 1, DataType::LargeUtf8),
                stamped("score", 2, DataType::Int64),
            ],
            vec![
                Field::new("_id", DataType::Decimal128(38, 0), true),
                Field::new("title", DataType::LargeUtf8, true),
                Field::new("score", DataType::Int64, true),
            ],
            vec![id(), stamped("points", 2, DataType::Int64)],
            vec![id()],
            vec![id(), stamped("score", 2, DataType::Int32)],
            vec![
                id(),
                stamped("score", 2, DataType::Int64),
                stamped("again", 2, DataType::Int64),
            ],
            vec![
                id(),
                stamped("score", 1, DataType::LargeUtf8),
                stamped("title", 2, DataType::Int64),
            ],
            vec![
                id(),
                stamped("Title", 1, DataType::LargeUtf8),
                stamped("SCORE", 2, DataType::Int64),
            ],
            vec![id(), stamped("score", 7, DataType::Int64)],
        ];
        let table = table();
        let legacy = LegacyNames::new(Arc::clone(&table), "_id");
        for fields in files {
            let physical: SchemaRef = Arc::new(Schema::new(fields));
            let map = FileSchemaMap::new(
                &table,
                "_id",
                &PhysicalSchema::of_stored_schema(&physical).resolved(&legacy),
            );
            let adapter = |passed| TableExprAdapter {
                logical: logical(),
                physical: Arc::clone(&physical),
                names: Arc::clone(&factory().names),
                passed: AtomicUsize::new(passed),
                located: OnceLock::new(),
                typed: TypedFields::default(),
            };
            for name in ["_id", "title", "score", "nothing"] {
                let expected = map
                    .resolve(name)
                    .and_then(|resolution| resolution.physical.as_ref())
                    .filter(|column| column.kind == PhysicalKind::Stored)
                    .map(|column| (column.name.clone(), column.data_type.clone()));
                for passed in [0, physical.fields().len()] {
                    let found = adapter(passed)
                        .stored(name)
                        .map(|(_, field)| (field.name().clone(), field.data_type().clone()));
                    assert_eq!(found, expected, "`{name}` in {physical:?}");
                }
            }
        }
    }
}
