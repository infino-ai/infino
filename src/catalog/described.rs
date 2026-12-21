// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A catalog table registered into a statement only so `information_schema`
//! can describe it (see [`Connection::query_sql`](crate::Connection::query_sql)).

use std::sync::Arc;

use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::{
    catalog::{Session, TableProvider},
    error::{DataFusionError, Result as DfResult},
    logical_expr::{Expr, TableType},
    physical_plan::ExecutionPlan,
};

/// A table's declared columns, read from its schema document without
/// opening it: what the `information_schema` views list for a table the
/// statement does not name, registered under the name an unquoted reference
/// folds to. It holds no rows: a statement that names the table is given
/// the opened table instead, so a scan here means the statement read a
/// mixed-case table by its unquoted name, and fails asking for the quotes.
#[derive(Debug)]
pub(crate) struct DescribedTable {
    name: String,
    schema: SchemaRef,
}

impl DescribedTable {
    pub(crate) fn new(name: String, schema: SchemaRef) -> Self {
        Self { name, schema }
    }
}

#[async_trait]
impl TableProvider for DescribedTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    /// What a table opened for the statement reports, so the views read the
    /// same either way.
    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        _projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let quoted = format!("\"{}\"", self.name.replace('"', "\"\""));
        Err(DataFusionError::Plan(format!(
            "table {quoted} must be quoted to be read: SELECT ... FROM {quoted}"
        )))
    }
}
