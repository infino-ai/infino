// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A catalog table registered into a statement only so `information_schema`
//! can describe it (see [`Connection::query_sql`](crate::Connection::query_sql)).

use std::sync::Arc;

use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::{
    catalog::{Session, TableProvider},
    error::Result as DfResult,
    logical_expr::{Expr, TableType},
    physical_plan::ExecutionPlan,
};

use crate::supertable::error::QueryError;

/// A table's declared columns, read from its schema document without
/// opening it: what the `information_schema` views list for a table the
/// statement does not name, registered under the name an unquoted reference
/// folds to. It holds no rows. A statement that reads the
/// table's rows names it, and a named table is opened and registered in
/// full in its place, so a scan of this one fails.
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
        Err(QueryError::internal(format!(
            "table `{}` was registered only to be described by information_schema; \
             a statement that reads its rows names it and opens it",
            self.name
        ))
        .into())
    }
}
