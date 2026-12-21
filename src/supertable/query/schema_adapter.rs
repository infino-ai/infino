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
//! [`FileSchemaMap`]: crate::supertable::schema::map::FileSchemaMap

use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
};

use arrow_schema::{Field, SchemaRef};
use datafusion::{
    common::{
        Result, ScalarValue,
        metadata::FieldMetadata,
        tree_node::{Transformed, TransformedResult, TreeNode},
    },
    error::DataFusionError,
    physical_expr::{
        PhysicalExpr,
        expressions::{CastExpr, Column, Literal},
    },
    physical_expr_adapter::{PhysicalExprAdapter, PhysicalExprAdapterFactory},
};

use crate::supertable::{
    manifest::ManifestSnapshot,
    schema::{FieldId, LegacyNames, TableSchema, cast::CAST_OPTIONS, field_id_of},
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

    /// Where each field id first sits in `physical`: a field's stamped id, or
    /// for a file written before ids the id its creation name resolves to.
    fn locate(&self, physical: &SchemaRef) -> HashMap<FieldId, usize> {
        let mut at = HashMap::with_capacity(physical.fields().len());
        for (index, field) in physical.fields().iter().enumerate() {
            if let Some(id) = field_id_of(field).or_else(|| self.legacy.resolve(field.name())) {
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
        Ok(Arc::new(TableExprAdapter {
            logical: logical_file_schema,
            physical: physical_file_schema,
            names: Arc::clone(&self.names),
            located: OnceLock::new(),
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
    /// Where each field id sits in `physical`, built when the first column
    /// is looked up. A statement over a wide table reads many columns of
    /// every file, so each lookup is one hash probe, not a scan of the file.
    located: OnceLock<HashMap<FieldId, usize>>,
}

impl PhysicalExprAdapter for TableExprAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        expr.transform(|expr| {
            let Some(column) = expr.downcast_ref::<Column>().cloned() else {
                return Ok(Transformed::no(expr));
            };
            self.rewrite_column(expr, &column)
        })
        .data()
    }
}

impl TableExprAdapter {
    /// The file column holding the table column `name`, and where it sits:
    /// the one [`FileSchemaMap`] resolves it to. `None` when the table has no
    /// such column or the file predates it.
    ///
    /// [`FileSchemaMap`]: crate::supertable::schema::map::FileSchemaMap
    fn stored(&self, name: &str) -> Option<(usize, &Field)> {
        let id = self.names.id_of(name)?;
        let located = self
            .located
            .get_or_init(|| self.names.locate(&self.physical));
        let at = *located.get(&id)?;
        Some((at, self.physical.field(at)))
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
    /// ids, renamed, missing a column, a column in another type, and two file
    /// columns holding one id (the first wins).
    #[test]
    fn a_column_is_found_where_the_file_schema_map_finds_it() {
        let id = || stamped("_id", 0, DataType::Decimal128(38, 0));
        let files: [Vec<Field>; 6] = [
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
            let adapter = TableExprAdapter {
                logical: logical(),
                physical: Arc::clone(&physical),
                names: Arc::clone(&factory().names),
                located: OnceLock::new(),
            };
            for name in ["_id", "title", "score", "nothing"] {
                let expected = map
                    .resolve(name)
                    .and_then(|resolution| resolution.physical.as_ref())
                    .filter(|column| column.kind == PhysicalKind::Stored)
                    .map(|column| (column.name.clone(), column.data_type.clone()));
                let found = adapter
                    .stored(name)
                    .map(|(_, field)| (field.name().clone(), field.data_type().clone()));
                assert_eq!(found, expected, "`{name}` in {physical:?}");
            }
        }
    }
}
