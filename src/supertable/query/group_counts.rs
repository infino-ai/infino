// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The groups of a `GROUP BY` of `keyword` columns with `COUNT(*)` over a
//! selection the scan answers exactly, counted from the postings: each group's
//! count is the rows the selection and its values share, with no column read
//! (see [`SupertableProvider::group_counts`]).
//!
//! The covered-aggregate rewrite plans the grouping as a projection over this
//! table, one row per group.

use std::sync::Arc;

use arrow::compute::cast;
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::{
    catalog::{Session, TableProvider},
    datasource::memory::MemorySourceConfig,
    error::{DataFusionError, Result as DfResult},
    logical_expr::{Expr, TableType},
    physical_plan::ExecutionPlan,
};

use crate::supertable::query::provider::SupertableProvider;

/// The column holding each group's count.
pub(crate) const GROUP_COUNTS_COUNT: &str = "__group_count";

/// A table of one row per group: each key's value (NULL for a row holding none),
/// then the group's count.
#[derive(Debug)]
pub(crate) struct GroupCounts {
    table: SupertableProvider,
    /// Each key column and its values as the statistics list them.
    keys: Vec<(String, Vec<String>)>,
    /// The `WHERE`'s conjuncts, every one answered exactly by the scan.
    filters: Vec<Expr>,
    schema: SchemaRef,
}

impl GroupCounts {
    /// The groups of `keys` over the rows `filters` hold in `table`'s snapshot;
    /// `key_fields` are the keys' columns as the table types them, nullability
    /// included (a column that holds no NULL has no NULL group).
    pub(crate) fn new(
        table: SupertableProvider,
        keys: Vec<(String, Vec<String>)>,
        key_fields: Vec<Field>,
        filters: Vec<Expr>,
    ) -> Self {
        let mut fields = key_fields;
        fields.push(Field::new(GROUP_COUNTS_COUNT, DataType::Int64, false));
        Self {
            table,
            keys,
            filters,
            schema: Arc::new(Schema::new(fields)),
        }
    }
}

#[async_trait]
impl TableProvider for GroupCounts {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Each superfile's deleted rows as the first read found them, for the
        // whole count.
        let table = self.table.reading_tombstones_once();
        let groups = table
            .group_counts(&self.keys, &self.filters, state.config().batch_size())
            .await?;
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(self.keys.len() + 1);
        for (at, field) in self
            .schema
            .fields()
            .iter()
            .take(self.keys.len())
            .enumerate()
        {
            let values: StringArray = groups.iter().map(|(group, _)| group[at].clone()).collect();
            columns.push(cast(&values, field.data_type())?);
        }
        let counts = groups
            .iter()
            .map(|(_, count)| {
                i64::try_from(*count).map_err(|e| DataFusionError::External(e.into()))
            })
            .collect::<DfResult<Vec<i64>>>()?;
        columns.push(Arc::new(Int64Array::from(counts)));
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), columns)?;
        let exec: Arc<dyn ExecutionPlan> = MemorySourceConfig::try_new_exec(
            &[vec![batch]],
            Arc::clone(&self.schema),
            projection.map(<[usize]>::to_vec),
        )?;
        Ok(exec)
    }
}
