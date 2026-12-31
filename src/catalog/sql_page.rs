// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! An unordered page of one table's rows, read without planning its
//! statement.
//!
//! `SELECT a, b FROM t WHERE p LIMIT k`, with no `ORDER BY`, asks for the
//! first `k` live rows `p` keeps, in the order the table's scan lists them:
//! its files in order, each in row order. For a small table, planning that
//! statement (the analyzer and optimizer passes over the table's schema, then
//! the physical plan) costs more than reading the rows. [`read_page`] walks
//! the table's files instead ([`rows_where`](crate::supertable::Supertable::rows_where)) and returns
//! the rows the statement would, typed as the statement types them. A
//! statement of any other shape, and any page the walk declines, is planned
//! as before.

#[cfg(test)]
use std::cell::Cell;
use std::{collections::HashSet, ops::ControlFlow, sync::Arc};

use arrow::{compute::cast, record_batch::RecordBatch};
use arrow_schema::{DataType, Schema, SchemaRef};
use datafusion::{
    common::{DFSchema, tree_node::TreeNode},
    execution::session_state::SessionState,
    logical_expr::{Expr, ExprSchemable, Volatility, lit},
    sql::{
        parser::Statement as DFStatement,
        planner::IdentNormalizer,
        sqlparser::ast::{
            Expr as SqlExpr, ExprWithAlias, GroupByExpr, LimitClause, ObjectNamePart, Query,
            Select, SelectFlavor, SelectItem, SetExpr, Statement as SqlStatement, TableFactor,
            TableWithJoins, Value as SqlValue, ValueWithSpan, Visit, Visitor,
            WildcardAdditionalOptions,
        },
    },
};
use tracing::debug;

use crate::{
    InfinoError, QueryCancel,
    catalog::OpenedTable,
    error::datafusion_error,
    memory::{process_limit, recent_anon_rss_bytes},
    runtime_metrics::op_stats,
    supertable::query::{
        exec::common::run_within_process_limit,
        sql::{NamedColumns, SqlSchemas},
    },
};

/// Most expressions one inside another in a statement read without a plan. Its
/// condition is copied by recursion on the caller's stack, which in a debug build
/// takes about 4.4 KiB for each: 64 take 280 KiB, about a quarter of the 1 MiB a
/// caller's thread may have.
const MAX_NESTED_EXPRS: usize = 64;

#[cfg(test)]
thread_local! {
    /// Whether this thread's statements skip the walk, so a test can read
    /// the planned statement's answer to compare the walk's against.
    static STATEMENT_ONLY: Cell<bool> = const { Cell::new(false) };
    /// The pages this thread's statements read by walking, so a test can
    /// tell which way a statement was answered.
    static PAGES_WALKED: Cell<u64> = const { Cell::new(0) };
}

/// Stops at an expression inside more than [`MAX_NESTED_EXPRS`] others.
#[derive(Default)]
struct NestedExprs {
    depth: usize,
}

impl Visitor for NestedExprs {
    type Break = ();

    fn pre_visit_expr(&mut self, _: &SqlExpr) -> ControlFlow<()> {
        self.depth += 1;
        match self.depth > MAX_NESTED_EXPRS {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        }
    }

    fn post_visit_expr(&mut self, _: &SqlExpr) -> ControlFlow<()> {
        self.depth -= 1;
        ControlFlow::Continue(())
    }
}

/// What `SELECT columns FROM table [WHERE predicate] LIMIT limit` asks for:
/// the one statement shape [`read_page`] answers.
#[derive(Debug)]
pub(crate) struct UnorderedPage {
    /// The table the statement reads, normalized as the planner names it.
    pub(crate) table: String,
    /// The columns it selects, normalized, in order; `None` for `*`.
    columns: Option<Vec<String>>,
    /// Its `WHERE`, if it has one.
    predicate: Option<SqlExpr>,
    /// Its `LIMIT`.
    limit: usize,
}

/// `statement` as an [`UnorderedPage`], when it is one: a single `SELECT` of
/// plain column names or a bare `*`, from one table named by a single plain
/// name, with an optional `WHERE` and a literal `LIMIT`. Anything more (an
/// order, offset, grouping, `DISTINCT`, alias, join, table function, CTE,
/// set operation or any clause beyond these) is `None`, and so is a
/// condition that nests more than [`MAX_NESTED_EXPRS`].
///
/// The structs are matched field by field, with no `..`, so a clause a
/// later parser adds fails to compile here instead of being ignored.
/// `normalize` is the session's identifier normalization, which the
/// planner applies to the same names.
pub(crate) fn unordered_page(statement: &DFStatement, normalize: bool) -> Option<UnorderedPage> {
    let DFStatement::Statement(statement) = statement else {
        return None;
    };
    let SqlStatement::Query(query) = statement.as_ref() else {
        return None;
    };
    let Query {
        with: None,
        body,
        order_by: None,
        limit_clause:
            Some(LimitClause::LimitOffset {
                limit: Some(limit),
                offset: None,
                limit_by,
            }),
        fetch: None,
        locks,
        for_clause: None,
        settings: None,
        format_clause: None,
        pipe_operators,
    } = query.as_ref()
    else {
        return None;
    };
    if !limit_by.is_empty() || !locks.is_empty() || !pipe_operators.is_empty() {
        return None;
    }
    let SetExpr::Select(select) = body.as_ref() else {
        return None;
    };
    let Select {
        select_token: _,
        optimizer_hints,
        distinct: None,
        select_modifiers: None,
        top: None,
        top_before_distinct: _,
        projection,
        exclude: None,
        into: None,
        from,
        lateral_views,
        prewhere: None,
        selection,
        connect_by,
        group_by: GroupByExpr::Expressions(group_by, group_by_modifiers),
        cluster_by,
        distribute_by,
        sort_by,
        having: None,
        named_window,
        qualify: None,
        window_before_qualify: _,
        value_table_mode: None,
        flavor: SelectFlavor::Standard,
    } = select.as_ref()
    else {
        return None;
    };
    let no_more_clauses = optimizer_hints.is_empty()
        && lateral_views.is_empty()
        && connect_by.is_empty()
        && group_by.is_empty()
        && group_by_modifiers.is_empty()
        && cluster_by.is_empty()
        && distribute_by.is_empty()
        && sort_by.is_empty()
        && named_window.is_empty();
    if !no_more_clauses {
        return None;
    }
    let [TableWithJoins { relation, joins }] = from.as_slice() else {
        return None;
    };
    if !joins.is_empty() {
        return None;
    }
    let TableFactor::Table {
        name,
        alias: None,
        args: None,
        with_hints,
        version: None,
        with_ordinality: false,
        partitions,
        json_path: None,
        sample: None,
        index_hints,
    } = relation
    else {
        return None;
    };
    if !with_hints.is_empty() || !partitions.is_empty() || !index_hints.is_empty() {
        return None;
    }
    let [ObjectNamePart::Identifier(table)] = name.0.as_slice() else {
        return None;
    };
    let normalizer = IdentNormalizer::new(normalize);
    let columns = match projection.as_slice() {
        [SelectItem::Wildcard(options)] if *options == plain_wildcard(options) => None,
        items => {
            let columns: Vec<String> = items
                .iter()
                .map(|item| match item {
                    SelectItem::UnnamedExpr(SqlExpr::Identifier(column)) => {
                        Some(normalizer.normalize(column.clone()))
                    }
                    _ => None,
                })
                .collect::<Option<_>>()?;
            // The planner refuses a column selected twice; it reports that.
            let distinct: HashSet<&String> = columns.iter().collect();
            if columns.is_empty() || distinct.len() != columns.len() {
                return None;
            }
            Some(columns)
        }
    };
    let SqlExpr::Value(ValueWithSpan {
        value: SqlValue::Number(limit, false),
        ..
    }) = limit
    else {
        return None;
    };
    if query.visit(&mut NestedExprs::default()).is_break() {
        return None;
    }
    Some(UnorderedPage {
        table: normalizer.normalize(table.clone()),
        columns,
        predicate: selection.clone(),
        // The planner refuses a count past an `i64`.
        limit: usize::try_from(limit.parse::<i64>().ok()?).ok()?,
    })
}

/// `options` with every option of a `*` unset: what a bare `*` parses to,
/// its token aside.
fn plain_wildcard(options: &WildcardAdditionalOptions) -> WildcardAdditionalOptions {
    WildcardAdditionalOptions {
        wildcard_token: options.wildcard_token.clone(),
        ..WildcardAdditionalOptions::default()
    }
}

/// The rows `page` asks of `table`, as the planned statement returns them,
/// or `None` when the walk does not answer and the statement should.
///
/// `table` is opened for the statement, so the walk reads the snapshot the
/// statement would. `named` is the columns the statement may name, when it names
/// only some ([`NamedColumns`]): the predicate is read against those alone,
/// as the planner reads it against the table registered with only those.
///
/// `None` (and the statement runs, reporting its own answer or error) when:
/// - the process is over its SQL memory limit, which the statement refuses;
/// - a selected column is not one the statement sees (a vector column, an
///   index-only text column, a misspelt name), or is typed as a view the
///   statement's output does not turn back into its declared type;
/// - the predicate does not plan against the table's columns, is not a
///   boolean, or holds an aggregate, window function, subquery, placeholder
///   or a function whose value is not fixed by its arguments (`now()`);
/// - the walk declines ([`rows_where`](crate::supertable::Supertable::rows_where)), fails, passes the
///   memory limit or is cancelled: the statement then reports that as it
///   reports its own.
pub(crate) fn read_page(
    state: &SessionState,
    table: &OpenedTable,
    page: &UnorderedPage,
    named: Option<&NamedColumns>,
    cancel: &QueryCancel,
) -> Option<Vec<RecordBatch>> {
    #[cfg(test)]
    if STATEMENT_ONLY.get() {
        return None;
    }
    // A recent reading will do: `run_within_process_limit` reads the process
    // again before the walk starts.
    if process_limit()
        .zip(recent_anon_rss_bytes())
        .is_some_and(|(limit, anon)| anon > limit)
    {
        return None;
    }
    let OpenedTable { handle, reader, .. } = table;
    let schemas = reader.sql_schemas();
    let scan = schemas.scan();
    let columns: Vec<String> = match &page.columns {
        Some(columns) => columns.clone(),
        None => scan.fields().iter().map(|f| f.name().clone()).collect(),
    };
    let fields = columns
        .iter()
        .map(|name| {
            let field = scan.field(schemas.scan_column(name)?);
            let data_type = output_type(field.data_type())?;
            Some(Arc::new(field.clone().with_data_type(data_type)))
        })
        .collect::<Option<Vec<_>>>()?;
    let output: SchemaRef = Arc::new(Schema::new(fields));
    let predicate = match &page.predicate {
        Some(predicate) => page_predicate(state, &schemas, named, predicate)?,
        None => lit(true),
    };
    // Under the cancel and the memory watch a planned statement runs under.
    let (walked, reader, limit) = (handle.clone(), reader.clone(), page.limit);
    let walk = run_within_process_limit(op_stats::current(), async move {
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        walked
            .rows_where(&reader, &predicate, limit, &columns)
            .await
            .map_err(InfinoError::from)
    });
    let walk = async { walk.await.map_err(|e| datafusion_error(&e))? };
    let batches = match handle.block_on_query(cancel.unless_cancelled(walk)) {
        Ok(batches) => batches?,
        Err(error) => {
            debug!(%error, "the page walk failed; the statement reads the page");
            return None;
        }
    };
    let batches = typed_as(&output, batches)?;
    #[cfg(test)]
    PAGES_WALKED.set(PAGES_WALKED.get() + 1);
    Some(batches)
}

/// The type the planned statement returns a column of `data_type` as: its
/// scan reads non-text strings as `Utf8View`, and the session's
/// `expand_views_at_output` hands them back as `LargeUtf8`. `None` for any
/// other view type, which the scan never reads and this does not map.
fn output_type(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Utf8View => Some(DataType::LargeUtf8),
        DataType::BinaryView | DataType::ListView(_) | DataType::LargeListView(_) => None,
        other => Some(other.clone()),
    }
}

/// `predicate` planned as the statement's `WHERE` is, against the scan's
/// columns the statement may name. `None` when it does not plan, is not a
/// boolean, or holds anything only a planned statement runs.
fn page_predicate(
    state: &SessionState,
    schemas: &SqlSchemas,
    named: Option<&NamedColumns>,
    predicate: &SqlExpr,
) -> Option<Expr> {
    // Only the columns the statement may name: building the schema of every
    // column of a wide table, for each statement, costs more than the page.
    let scan = schemas.scan();
    let columns = match named {
        Some(named) => scan
            .project(&schemas.scan_columns_named(named.iter()))
            .ok()?,
        None => scan.as_ref().clone(),
    };
    let schema = DFSchema::try_from(columns).ok()?;
    let predicate = state
        .create_logical_expr_from_sql_expr(
            ExprWithAlias {
                expr: predicate.clone(),
                alias: None,
            },
            &schema,
        )
        .ok()?;
    let boolean = matches!(
        predicate.get_type(&schema).ok()?,
        DataType::Boolean | DataType::Null
    );
    let statement_only = predicate
        .exists(|e| {
            Ok(matches!(
                e,
                Expr::AggregateFunction(_)
                    | Expr::WindowFunction(_)
                    | Expr::ScalarSubquery(_)
                    | Expr::Exists(_)
                    | Expr::InSubquery(_)
                    | Expr::OuterReferenceColumn(..)
                    | Expr::Placeholder(_)
                    | Expr::GroupingSet(_)
                    | Expr::Unnest(_)
            ) || matches!(
                e,
                Expr::ScalarFunction(call)
                    if call.func.signature().volatility != Volatility::Immutable
            ))
        })
        .unwrap_or(true);
    (boolean && !statement_only).then_some(predicate)
}

/// `batches` cast to `output`, the planned statement's types, and held as
/// it holds them: the batches with rows, or one empty batch to carry the
/// schema when there are none. `None` when a column does not cast.
fn typed_as(output: &SchemaRef, batches: Vec<RecordBatch>) -> Option<Vec<RecordBatch>> {
    let typed = batches
        .into_iter()
        .filter(|batch| batch.num_rows() > 0)
        .map(|batch| {
            let columns = batch
                .columns()
                .iter()
                .zip(output.fields())
                .map(
                    |(column, field)| match column.data_type() == field.data_type() {
                        true => Ok(Arc::clone(column)),
                        false => cast(column, field.data_type()),
                    },
                )
                .collect::<Result<Vec<_>, _>>()
                .ok()?;
            RecordBatch::try_new(Arc::clone(output), columns).ok()
        })
        .collect::<Option<Vec<_>>>()?;
    Some(match typed.is_empty() {
        true => vec![RecordBatch::new_empty(Arc::clone(output))],
        false => typed,
    })
}

/// `f` run with this thread's statements planned, never walked.
#[cfg(test)]
pub(crate) fn statement_only<T>(f: impl FnOnce() -> T) -> T {
    let before = STATEMENT_ONLY.replace(true);
    let result = f();
    STATEMENT_ONLY.set(before);
    result
}

/// The pages this thread's statements have read by walking so far.
#[cfg(test)]
pub(crate) fn pages_walked() -> u64 {
    PAGES_WALKED.get()
}

#[cfg(test)]
mod tests {
    use std::{mem, thread};

    use arrow::compute::{SortColumn, concat_batches, lexsort_to_indices, take_record_batch};
    use arrow_array::{
        ArrayRef, BooleanArray, Float64Array, Int64Array, LargeStringArray, StringArray,
    };
    use arrow_schema::Field;
    use datafusion::{common::Column, prelude::col};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        Consistency,
        catalog::{
            ConnectOptions, Connection, IndexSpec, MAX_PREDICATE_CONNECTIVES, Supertable, connect,
            connect_with,
        },
        runtime_metrics::op_stats::with_op_stats,
        supertable::{
            query::provider::walk_probe,
            schema::change::{FieldPatch, SchemaPatch},
        },
    };

    /// Rows in each of the walked table's appends, one superfile each.
    const ROWS_PER_APPEND: i64 = 300;
    /// Appends before the walked table gains a column.
    const APPENDS: i64 = 3;
    /// Every row whose `n` is a multiple of this is deleted.
    const DELETED_EVERY: i64 = 7;
    /// Every row whose `n` is a multiple of this has no `s` and no `f`: the
    /// nulls the predicates test.
    const NULL_EVERY: i64 = 5;
    /// Rows of the table too large to walk under a filter: past
    /// `MAX_WALKED_ROWS` in one superfile.
    const BIG_ROWS: i64 = 5000;

    /// The walked table's columns before `late` is added.
    fn base_fields() -> Vec<Field> {
        vec![
            Field::new("n", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("ls", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
            Field::new("f", DataType::Float64, true),
            Field::new("b", DataType::Boolean, true),
        ]
    }

    /// The rows `start..start + ROWS_PER_APPEND` in `schema`, with `late`
    /// when `schema` holds it.
    fn rows(schema: &SchemaRef, start: i64) -> RecordBatch {
        let ns: Vec<i64> = (start..start + ROWS_PER_APPEND).collect();
        let present = |n: &i64| n % NULL_EVERY != 0;
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(ns.clone())),
            Arc::new(StringArray::from_iter(
                ns.iter()
                    .map(|n| present(n).then(|| format!("v{}", n % 13))),
            )),
            Arc::new(LargeStringArray::from_iter_values(
                ns.iter().map(|n| format!("l{n}")),
            )),
            Arc::new(LargeStringArray::from_iter_values(
                ns.iter().map(|n| format!("word{} common", n % 11)),
            )),
            Arc::new(Float64Array::from_iter(
                ns.iter().map(|n| present(n).then(|| (*n as f64) / 100.0)),
            )),
            Arc::new(BooleanArray::from_iter(
                ns.iter().map(|n| (n % 3 != 0).then_some(n % 2 == 0)),
            )),
        ];
        if schema.fields().len() > columns.len() {
            columns.push(Arc::new(Int64Array::from_iter_values(
                ns.iter().map(|n| n % 10),
            )));
        }
        RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
    }

    /// A table `t` of several superfiles with deleted rows, nulls, a text
    /// index and a column added after its first rows; `u`, a small table to
    /// join; and `big`, one superfile past what a filtered walk reads.
    fn catalog() -> (Connection, TempDir) {
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema: SchemaRef = Arc::new(Schema::new(base_fields()));
        let t: Supertable = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new().fts("body"))
            .expect("create t");
        for i in 0..APPENDS {
            t.append(&rows(&schema, i * ROWS_PER_APPEND), None)
                .expect("append");
        }
        t.delete((col("n") % lit(DELETED_EVERY)).eq(lit(0_i64)))
            .expect("delete");
        conn.apply_schema(
            "t",
            &SchemaPatch::new(vec![FieldPatch::named("late").with_type(DataType::Int64)]),
            None,
        )
        .expect("add late");
        let mut fields = base_fields();
        fields.push(Field::new("late", DataType::Int64, true));
        let widened: SchemaRef = Arc::new(Schema::new(fields));
        t.append(&rows(&widened, APPENDS * ROWS_PER_APPEND), None)
            .expect("append with late");
        let u = conn
            .create_table("u", Arc::clone(&schema), IndexSpec::new())
            .expect("create u");
        u.append(&rows(&schema, 0), None).expect("append u");
        let big_schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let big = conn
            .create_table("big", Arc::clone(&big_schema), IndexSpec::new())
            .expect("create big");
        big.append(
            &RecordBatch::try_new(
                big_schema,
                vec![Arc::new(Int64Array::from_iter_values(0..BIG_ROWS))],
            )
            .expect("big batch"),
            None,
        )
        .expect("append big");
        (conn, dir)
    }

    /// `sql` through `query_sql`, then planned with the walk off, the two
    /// answers held equal (rows, order, schema; or the same kind of error).
    /// Whether the first was walked.
    fn walked_as_planned(conn: &Connection, sql: &str) -> bool {
        walked_as_planned_in(conn, sql, true)
    }

    /// `rows` in the order of their columns' values, for comparing the rows
    /// of statements that leave their order to the plan.
    fn in_value_order(rows: &RecordBatch) -> RecordBatch {
        let keys: Vec<SortColumn> = rows
            .columns()
            .iter()
            .map(|values| SortColumn {
                values: Arc::clone(values),
                options: None,
            })
            .collect();
        let order = lexsort_to_indices(&keys, None).expect("sort");
        take_record_batch(rows, &order).expect("take")
    }

    /// [`walked_as_planned`], with rows compared in value order unless
    /// `ordered`.
    fn walked_as_planned_in(conn: &Connection, sql: &str, ordered: bool) -> bool {
        let before = pages_walked();
        let got = conn.query_sql(sql);
        let walked = pages_walked() > before;
        let want = statement_only(|| conn.query_sql(sql));
        match (got, want) {
            (Ok(got), Ok(want)) => {
                let mut got = concat_batches(&got[0].schema(), &got).expect("concat");
                let mut want = concat_batches(&want[0].schema(), &want).expect("concat");
                if !ordered {
                    got = in_value_order(&got);
                    want = in_value_order(&want);
                }
                assert_eq!(got.schema(), want.schema(), "{sql}: schema");
                assert_eq!(got, want, "{sql}: rows");
            }
            (Err(got), Err(want)) => assert_eq!(
                mem::discriminant::<InfinoError>(&got),
                mem::discriminant(&want),
                "{sql}: {got} / {want}"
            ),
            (got, want) => panic!("{sql}: walked {got:?}, planned {want:?}"),
        }
        walked
    }

    /// Plain pages of `t` are walked and answer as the planned statement
    /// does: every column or some, nulls, `NOT` and `OR`, a string compared
    /// with a number and back, deleted rows, a column added after the first
    /// superfiles, an empty page and `LIMIT 0`.
    #[test]
    fn a_plain_page_is_walked_and_answers_as_the_statement() {
        let (conn, _dir) = catalog();
        for sql in [
            "SELECT * FROM t LIMIT 10",
            "SELECT * FROM t LIMIT 2000",
            "SELECT _id, n FROM t LIMIT 5",
            "SELECT n, s FROM t WHERE n > 100 LIMIT 10",
            "SELECT n, s, f FROM t WHERE s IS NULL LIMIT 10",
            "SELECT n FROM t WHERE f IS NOT NULL AND n < 40 LIMIT 50",
            "SELECT n, s FROM t WHERE NOT (n > 50) OR s = 'v3' LIMIT 20",
            "SELECT ls, n FROM t WHERE s LIKE 'v1%' LIMIT 7",
            "SELECT n FROM t WHERE s <> 'v2' LIMIT 30",
            "SELECT n FROM t WHERE n = '12' LIMIT 5",
            "SELECT n, late FROM t WHERE late IS NOT NULL LIMIT 10",
            "SELECT late FROM t WHERE late > 3 OR late IS NULL LIMIT 10",
            "SELECT n, b FROM t WHERE b LIMIT 10",
            "SELECT n FROM t WHERE NOT b LIMIT 10",
            "SELECT n FROM t WHERE f < 0.5 AND b = false LIMIT 3",
            "SELECT n FROM t WHERE n IN (1, 2, 3, 14) LIMIT 10",
            "SELECT body, n FROM t WHERE n BETWEEN 3 AND 9 LIMIT 10",
            "SELECT N FROM T WHERE N < 3 LIMIT 3",
            "SELECT n FROM t WHERE n > 1000000 LIMIT 5",
            "SELECT n FROM t LIMIT 0",
            "SELECT n FROM t WHERE NULL LIMIT 5",
        ] {
            assert!(walked_as_planned(&conn, sql), "{sql}: walked");
        }
    }

    /// A page the walk cannot answer is the statement's, with the statement's
    /// answer or error: a string column compared with a number, a column the
    /// table lacks, a vector-free table's missing column in the projection.
    #[test]
    fn a_page_the_walk_cannot_plan_is_the_statements() {
        let (conn, _dir) = catalog();
        for sql in [
            "SELECT n FROM t WHERE s = 5 LIMIT 5",
            "SELECT nope FROM t LIMIT 1",
            "SELECT n FROM t WHERE nope = 1 LIMIT 1",
            "SELECT n FROM t WHERE n LIMIT 1",
            "SELECT n FROM nope LIMIT 1",
        ] {
            assert!(!walked_as_planned(&conn, sql), "{sql}: not walked");
        }
    }

    /// Every other shape is planned: an order, an offset, an aggregate,
    /// `DISTINCT`, an alias, a function in the projection, a join, a
    /// subquery, a CTE, a union, `text_match`, a volatile function, and a
    /// filtered page over more rows than the walk reads.
    #[test]
    fn other_shapes_are_planned() {
        let (conn, _dir) = catalog();
        for sql in [
            "SELECT n FROM t ORDER BY n LIMIT 5",
            "SELECT n FROM t LIMIT 5 OFFSET 2",
            "SELECT n FROM t LIMIT 5 OFFSET 0",
            "SELECT n FROM t",
            "SELECT count(*) FROM t LIMIT 1",
            "SELECT DISTINCT b FROM t LIMIT 10",
            "SELECT n AS m FROM t LIMIT 3",
            "SELECT abs(n) FROM t LIMIT 3",
            "SELECT t.n FROM t LIMIT 3",
            "SELECT x.n FROM t x LIMIT 3",
            "SELECT t.n FROM t JOIN u ON t.n = u.n ORDER BY t.n LIMIT 5",
            "SELECT n FROM t WHERE n IN (SELECT n FROM u WHERE n < 5) LIMIT 100",
            "WITH c AS (SELECT n FROM t) SELECT n FROM c LIMIT 5",
            "SELECT n FROM t UNION ALL SELECT n FROM u ORDER BY n LIMIT 5",
            "SELECT n FROM t WHERE text_match(body, 'word3') LIMIT 2000",
            "SELECT n FROM big WHERE n > 4900 LIMIT 200",
            "SELECT n FROM t WHERE now() > TIMESTAMP '2020-01-01' AND n < 5 LIMIT 5",
        ] {
            // A statement with no order may return its rows in any order.
            assert!(
                !walked_as_planned_in(&conn, sql, false),
                "{sql}: not walked"
            );
        }
        // Rows differ run to run; only the way it is answered is checked.
        conn.query_sql("SELECT n FROM t WHERE random() < 2.0 LIMIT 5")
            .expect("volatile");
        let before = pages_walked();
        conn.query_sql("SELECT n FROM t WHERE random() < 2.0 LIMIT 6")
            .expect("volatile");
        assert_eq!(pages_walked(), before, "a volatile filter is planned");
    }

    /// A page the first file fills checks no other file's rows, one it leaves
    /// short goes on to the rest, and one larger than the table checks every
    /// file at once.
    #[test]
    fn a_page_reads_only_the_files_it_needs() {
        let (conn, _dir) = catalog();
        let table = conn.open_table_handle("t").expect("open t");
        let superfile = table.pinned_reader().manifest().superfiles[0].superfile_id;
        walk_probe::watch(superfile);
        let mut read = Vec::new();
        for page in [
            "s IS NOT NULL LIMIT 1",
            "s = 'v2' LIMIT 40",
            "s IS NOT NULL LIMIT 2000",
        ] {
            let sql = format!("SELECT n FROM t WHERE {page}");
            assert!(walked_as_planned(&conn, &sql), "{sql}: walked");
            read.push(walk_probe::windows(superfile));
        }
        let live = |rows: i64| (0..rows).filter(|n| n % DELETED_EVERY != 0).count();
        let first = live(ROWS_PER_APPEND);
        // The last append came after the delete, so all its rows are live.
        let every = live(APPENDS * ROWS_PER_APPEND) + ROWS_PER_APPEND as usize;
        assert_eq!(
            read,
            [(1, first), (3, first + every), (4, first + 2 * every)]
        );
    }

    /// A page finds each column by its exact name, before and after a rename,
    /// a drop and an added column over the same files, and in a new table of
    /// the same name whose columns lie in another order. Names that differ in
    /// case alone or by a suffix are different columns, and a name the table
    /// lacks is the statement's error. A reader pinned before the changes
    /// keeps the names it had.
    #[test]
    fn a_page_finds_columns_by_exact_name_through_schema_changes() {
        const NAMES: [&str; 7] = ["rank", "Rank", "tag", "tag[]", "tagCnt", "before", "gone"];
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let make = |names: &[&str]| {
            let fields: Vec<Field> = names
                .iter()
                .map(|name| Field::new(*name, DataType::Int64, true))
                .collect();
            let schema: SchemaRef = Arc::new(Schema::new(fields));
            let columns = (0..names.len() as i64)
                .map(|c| Arc::new(Int64Array::from_iter_values(c * 10..c * 10 + 5)) as ArrayRef)
                .collect();
            let table = conn
                .create_table("t", Arc::clone(&schema), IndexSpec::new())
                .expect("create");
            table
                .append(&RecordBatch::try_new(schema, columns).expect("batch"), None)
                .expect("append");
            table
        };
        // Each round has its own `limit`: a text planned before is not walked again.
        let check = |limit: usize, known: &[&str], unknown: &[&str]| {
            for name in known {
                for sql in [
                    format!("SELECT \"{name}\" FROM t WHERE \"{name}\" % 2 = 0 LIMIT {limit}"),
                    format!(
                        "SELECT rank, \"{name}\" AS x FROM t WHERE \"{name}\" >= 0 LIMIT {limit}"
                    ),
                    format!("SELECT _id, \"{name}\" FROM t WHERE RANK >= 0 LIMIT {limit}"),
                ] {
                    assert_eq!(
                        walked_as_planned(&conn, &sql),
                        !sql.contains(" AS "),
                        "{sql}"
                    );
                }
            }
            for name in unknown {
                for sql in [
                    format!("SELECT \"{name}\" FROM t LIMIT {limit}"),
                    format!("SELECT rank FROM t WHERE \"{name}\" >= 0 LIMIT {limit}"),
                ] {
                    assert!(!walked_as_planned(&conn, &sql), "{sql}");
                    assert!(conn.query_sql(&sql).is_err(), "{sql}");
                }
            }
            assert!(walked_as_planned(
                &conn,
                &format!("SELECT * FROM t LIMIT {limit}")
            ));
        };

        let table = make(&NAMES);
        check(7, &NAMES, &["after", "late", "RANK", "Tag"]);
        let handle = table.local_handle();
        let pinned = handle.pinned_reader();
        let known = table
            .apply_schema(&SchemaPatch::new(vec![]), None)
            .expect("schema");
        let id_of = |name: &str| {
            let field = known.fields().iter().find(|field| field.name == name);
            field.expect("column").id
        };
        table
            .apply_schema(
                &SchemaPatch::new(vec![
                    FieldPatch::named("after").with_id(id_of("before")),
                    FieldPatch::named("gone").dropped(),
                    FieldPatch::named("late").with_type(DataType::Int64),
                ]),
                None,
            )
            .expect("rename, drop and add");
        check(
            8,
            &["rank", "Rank", "tag", "tag[]", "tagCnt", "after", "late"],
            &["before", "gone"],
        );
        let through_pinned = |name: &str| {
            let keep = col(Column::from_name(name)).gt_eq(lit(0_i64));
            handle.block_on_query(handle.rows_where(&pinned, &keep, 9, &[name]))
        };
        for name in ["before", "gone"] {
            let rows = through_pinned(name).expect("rows").expect("walked");
            assert_eq!(rows[0].num_rows(), 5, "{name}");
        }
        for name in ["after", "late"] {
            assert!(!matches!(through_pinned(name), Ok(Some(_))), "{name}");
        }

        conn.drop_table("t", true).expect("drop");
        let reversed: Vec<&str> = NAMES.iter().rev().copied().collect();
        make(&reversed);
        check(9, &NAMES, &["after", "late"]);
    }

    /// A page of an open table reads what another connection committed since,
    /// when the connection checks before every read, and the snapshot it
    /// opened when it never checks.
    #[test]
    fn a_page_is_as_fresh_as_its_connection_asks() {
        let (writer, dir) = catalog();
        let table = writer.open_table("u").expect("open u");
        let schema: SchemaRef = Arc::new(Schema::new(base_fields()));
        let read_by = |consistency| {
            let options = ConnectOptions::new().with_read_consistency(consistency);
            connect_with(dir.path().to_str().expect("utf8 path"), options).expect("connect")
        };
        let (strong, snapshot) = (read_by(Consistency::Strong), read_by(Consistency::Snapshot));
        let walked = |conn: &Connection, limit: i64| {
            let before = pages_walked();
            let page = conn.query_sql(&format!("SELECT n FROM u LIMIT {limit}"));
            assert_eq!(pages_walked(), before + 1, "walked");
            page.expect("page")
                .iter()
                .map(|b| b.num_rows() as i64)
                .sum::<i64>()
        };
        for append in 1..4 {
            let limit = 2000 + append;
            assert_eq!(walked(&strong, limit), append * ROWS_PER_APPEND);
            assert_eq!(walked(&snapshot, limit), ROWS_PER_APPEND);
            table
                .append(&rows(&schema, append * ROWS_PER_APPEND), None)
                .expect("append");
        }
    }

    /// A page read while another thread commits holds whole commits, and
    /// never fewer than the page before it.
    #[test]
    fn a_page_read_while_commits_land_is_one_snapshot() {
        const COMMITS: usize = 30;
        const ROWS: usize = 20;
        let dir = TempDir::new().expect("tempdir");
        let strong = ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let conn = connect_with(dir.path().to_str().expect("utf8 path"), strong).expect("connect");
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from_iter_values(0..ROWS as i64))],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
        let (mut pages, mut seen) = (0_i64, 0);
        let mut page = || {
            pages += 1;
            let sql = format!("SELECT n FROM t WHERE n > {} LIMIT 4000", -pages);
            let walked = pages_walked();
            let rows: usize = conn
                .query_sql(&sql)
                .expect("page")
                .iter()
                .map(RecordBatch::num_rows)
                .sum();
            assert_eq!(pages_walked(), walked + 1, "{sql}: walked");
            assert_eq!(rows % ROWS, 0, "{sql}: whole commits");
            assert!(rows >= seen, "{sql}: {rows} rows after {seen}");
            seen = rows;
        };
        thread::scope(|scope| {
            let writer = scope.spawn(|| {
                for _ in 1..COMMITS {
                    table.append(&batch, None).expect("append");
                }
            });
            while !writer.is_finished() {
                page();
            }
        });
        page();
        page();
        assert_eq!(seen, COMMITS * ROWS, "every commit is read");
    }

    /// A connection that checks for newer commits before every read makes that
    /// check once for a page: walked, declined and planned, or planned again
    /// over every column to name the one it lacks.
    #[test]
    fn a_page_checks_for_newer_commits_once() {
        let (_writer, dir) = catalog();
        let options = ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let conn = connect_with(dir.path().to_str().expect("utf8 path"), options).expect("connect");
        let gets = |sql: &str| {
            let (pages, before) = (pages_walked(), conn.usage_meter().snapshot());
            let answered = conn.query_sql(sql).is_ok();
            let after = conn.usage_meter().snapshot();
            (
                answered,
                pages_walked() > pages,
                after.get_count - before.get_count,
            )
        };
        for warm in [
            "SELECT n FROM u LIMIT 1",
            "SELECT n FROM big WHERE n > 4900 LIMIT 1",
        ] {
            conn.query_sql(warm).expect("warm");
        }
        assert_eq!(gets("SELECT n FROM u LIMIT 2"), (true, true, 1));
        assert_eq!(
            gets("SELECT n FROM big WHERE n > 4900 LIMIT 2"),
            (true, false, 1)
        );
        assert_eq!(gets("SELECT nope FROM u LIMIT 2"), (false, false, 1));
    }

    /// A page the walk declines counts its files once, as the statement alone
    /// does.
    #[test]
    fn a_declined_page_counts_its_files_once() {
        let (conn, _dir) = catalog();
        let sql = |limit| format!("SELECT n FROM big WHERE n > 4900 LIMIT {limit}");
        let (_, declined) = with_op_stats(|| conn.query_sql(&sql(200)).expect("page"));
        let (_, planned) =
            with_op_stats(|| statement_only(|| conn.query_sql(&sql(201)).expect("page")));
        assert!(planned.superfiles_considered > 0);
        assert_eq!(
            declined.superfiles_considered,
            planned.superfiles_considered
        );
        assert_eq!(
            declined.presence_pruning_survived,
            planned.presence_pruning_survived
        );
    }

    /// A superfile of more rows than a walk reads is the statement's, even
    /// with no filter.
    #[test]
    fn a_page_of_a_superfile_past_the_walk_is_planned() {
        let (conn, _dir) = catalog();
        assert!(!walked_as_planned(&conn, "SELECT n FROM big LIMIT 10"));
    }

    /// A condition of up to as many parts as a statement may have, and past it, is
    /// answered as its statement is, on a thread of 1 MiB. A page is read without a
    /// plan up to [`MAX_NESTED_EXPRS`].
    #[test]
    fn a_condition_of_very_many_parts_fits_the_callers_stack() {
        const STACK_BYTES: usize = 1024 * 1024;
        let (conn, _dir) = catalog();
        for (parts, walked) in [
            (10, true),
            (MAX_NESTED_EXPRS - 1, true),
            (MAX_NESTED_EXPRS, false),
            (1000, false),
            (MAX_PREDICATE_CONNECTIVES + 1, false),
        ] {
            let condition: Vec<String> = (0..parts)
                .map(|n| match n % 2 {
                    0 => format!("n < {n}"),
                    _ => format!("f > {n}"),
                })
                .collect();
            let sql = format!("SELECT n FROM u WHERE {} LIMIT 9", condition.join(" OR "));
            let direct = thread::scope(|scope| {
                thread::Builder::new()
                    .stack_size(STACK_BYTES)
                    .spawn_scoped(scope, || walked_as_planned(&conn, &sql))
                    .expect("spawn")
                    .join()
                    .expect("answered")
            });
            assert_eq!(direct, walked, "{parts} parts");
        }
    }
}
